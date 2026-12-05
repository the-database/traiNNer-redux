import math
from typing import Literal

import antialiased_cnns
import torch
import torchvision
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torchvision.models import ResNet34_Weights, ResNet50_Weights

from traiNNer.utils.registry import LOSS_REGISTRY

ResNetBackboneName = Literal["resnet34", "resnet50"]

RESNET_TAP_ORDER = ("conv1", "layer1", "layer2", "layer3", "layer4")

DEFAULT_LAYER_WEIGHTS: dict[str, float] = {
    "conv1": 0.25,
    "layer1": 1.0,
    "layer2": 1.0,
    "layer3": 1.0,
    "layer4": 0.5,
}


class ResNetFeatureExtractor(nn.Module):
    """Frozen multi-scale (anti-aliased) ResNet feature extractor.

    Uses BlurPool shift-invariant ResNet (``antialiased_cnns``) by default so
    every stride-2 downsample and max-pool is low-pass filtered, eliminating
    VGG19's max-pooling grid aliasing and crunchy ReLU artifacts while retaining
    classic pre-Mixup fine-texture and local-contrast sensitivity.

    Stays permanently in ``eval()`` mode so BatchNorm running statistics never
    mutate during training, and switches ``conv1`` to replicate padding to avoid
    dark crop-border artifacts.
    """

    def __init__(
        self,
        backbone: ResNetBackboneName,
        tap_names: list[str],
        antialiased: bool = True,
        dense_stem: bool = False,
    ) -> None:
        super().__init__()
        unknown = [t for t in tap_names if t not in RESNET_TAP_ORDER]
        if unknown:
            raise ValueError(
                f"Unknown ResNet tap(s): {unknown}. "
                f"Supported taps: {list(RESNET_TAP_ORDER)}"
            )

        if antialiased:
            if backbone == "resnet34":
                net = antialiased_cnns.resnet34(pretrained=True, filter_size=4)
            elif backbone == "resnet50":
                net = antialiased_cnns.resnet50(pretrained=True, filter_size=4)
            else:
                raise ValueError(f"Unsupported ResNet backbone: {backbone}")
        elif backbone == "resnet34":
            net = torchvision.models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        elif backbone == "resnet50":
            net = torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unsupported ResNet backbone: {backbone}")

        orig_conv1 = net.conv1
        assert isinstance(orig_conv1, nn.Conv2d)
        stem_stride = (1, 1) if dense_stem else orig_conv1.stride
        conv1 = nn.Conv2d(
            orig_conv1.in_channels,
            orig_conv1.out_channels,
            kernel_size=orig_conv1.kernel_size,  # pyright: ignore[reportArgumentType]
            stride=stem_stride,  # pyright: ignore[reportArgumentType]
            padding=orig_conv1.padding,  # pyright: ignore[reportArgumentType]
            bias=orig_conv1.bias is not None,
            padding_mode="replicate",
        )
        with torch.no_grad():
            conv1.weight.copy_(orig_conv1.weight)
            if conv1.bias is not None and orig_conv1.bias is not None:
                conv1.bias.copy_(orig_conv1.bias)

        self.conv1: nn.Module = conv1
        self.bn1: nn.Module = net.bn1
        self.relu: nn.Module = net.relu
        self.maxpool: nn.Module = net.maxpool
        self.requested_taps = set(tap_names)
        self.antialiased = antialiased
        self.dense_stem = dense_stem

        max_pos = max(RESNET_TAP_ORDER.index(t) for t in tap_names)
        self.layer_names = list(RESNET_TAP_ORDER[1 : max_pos + 1])
        all_layers: dict[str, nn.Module] = {
            "layer1": net.layer1,
            "layer2": net.layer2,
            "layer3": net.layer3,
            "layer4": net.layer4,
        }
        self.layers = nn.ModuleDict(
            {name: all_layers[name] for name in self.layer_names}
        )

        for p in self.parameters():
            p.requires_grad = False
        super().eval()

        self.mean = nn.Buffer(
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.std = nn.Buffer(
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def train(self, mode: bool = True) -> "ResNetFeatureExtractor":
        # Keep frozen backbone permanently in eval mode (freezes BatchNorm stats).
        return super().train(False)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h = (x - self.mean) / self.std
        feats: dict[str, Tensor] = {}

        if h.shape[-2] < 7 or h.shape[-1] < 7:
            return feats

        raw_conv1 = self.conv1(h)
        if "conv1" in self.requested_taps:
            feats["conv1"] = raw_conv1

        if not self.layer_names:
            return feats

        min_hw = 3 if self.antialiased else 2
        if raw_conv1.shape[-2] < min_hw or raw_conv1.shape[-1] < min_hw:
            return feats

        h = self.maxpool(self.relu(self.bn1(raw_conv1)))
        for idx, name in enumerate(self.layer_names):
            # layer2..layer4 downsample by 2x (BlurPool filter_size=4 reflect-pads
            # by 2, requiring dim >= 3); guard tiny inputs cleanly.
            if idx > 0 and (h.shape[-2] < min_hw or h.shape[-1] < min_hw):
                break
            h = self.layers[name](h)
            if name in self.requested_taps:
                feats[name] = h
        return feats


@LOSS_REGISTRY.register()
class ResNetPerceptualLoss(nn.Module):
    """Shift-invariant anti-aliased ResNet perceptual loss (VGG-free).

    Replaces VGG19's aliased max-pooling perceptual loss with a BlurPool
    anti-aliased ResNet (``resnet50`` by default, ~1.7x faster than VGG19)
    evaluated in float32 for clean gradients without FP16 cancellation noise.
    Defaults to shift-invariant DISTS-style channel structure & texture
    matching (``dists_weight=1.0, feature_weight=0.0``), which avoids the
    4x4 subpixel grid artifacts that pointwise feature losses can reinforce on
    ``PixelShuffle(4)`` generators, with optional pointwise Charbonnier feature
    matching, ``dense_stem=True`` (stride-1 ``conv1``), and full-resolution
    Haar wavelet high-frequency supervision.

    Args:
        loss_weight: Overall weight of the loss.
        backbone: Pretrained ResNet variant: ``'resnet34'`` or ``'resnet50'``.
            Default: ``'resnet50'``.
        antialiased: Use BlurPool anti-aliased weights from
            ``antialiased_cnns`` instead of standard torchvision ResNet.
            Default: True.
        dense_stem: Run ``conv1`` at ``stride=1`` instead of ``stride=2`` for
            full-resolution ``conv1`` features and 2x denser deeper taps.
            Default: False.
        layer_weights: Optional mapping of tap names (``'conv1'``, ``'layer1'``,
            ``'layer2'``, ``'layer3'``, ``'layer4'``) to weights.
        feature_weight: Weight of optional pointwise Charbonnier feature loss
            across taps. Default: 0.0.
        dists_weight: Weight of DISTS-style per-channel structure & texture
            similarity across taps (shift-invariant and grid-free).
            Default: 1.0.
        wavelet_weight: Weight of optional full-resolution stride-1 Haar SWT
            high-frequency (LH/HL/HH) Charbonnier term. Default: 0.0.
        verbose_logging: If True, return individual component losses as a dict.
            Default: False.
    """

    def __init__(
        self,
        loss_weight: float,
        backbone: ResNetBackboneName = "resnet50",
        antialiased: bool = True,
        dense_stem: bool = False,
        layer_weights: dict[str, float] | None = None,
        feature_weight: float = 0.0,
        dists_weight: float = 1.0,
        wavelet_weight: float = 0.0,
        verbose_logging: bool = False,
    ) -> None:
        super().__init__()
        if feature_weight < 0 or dists_weight < 0 or wavelet_weight < 0:
            raise ValueError(
                "feature_weight, dists_weight, and wavelet_weight must be >= 0"
            )
        self.loss_weight = loss_weight
        self.backbone_name = backbone
        self.antialiased = antialiased
        self.dense_stem = dense_stem
        self.feature_weight = feature_weight
        self.dists_weight = dists_weight
        self.wavelet_weight = wavelet_weight
        self.verbose_logging = verbose_logging

        weights = (
            dict(DEFAULT_LAYER_WEIGHTS)
            if layer_weights is None
            else dict(layer_weights)
        )
        if not weights:
            raise ValueError("layer_weights must specify at least one tap.")
        unknown = [t for t in weights if t not in RESNET_TAP_ORDER]
        if unknown:
            raise ValueError(
                f"Unknown ResNet tap(s) in layer_weights: {unknown}. "
                f"Supported taps: {list(RESNET_TAP_ORDER)}"
            )
        self.layer_weights = weights
        self.tap_names = [t for t in RESNET_TAP_ORDER if t in weights]
        self.extractor = ResNetFeatureExtractor(
            backbone, self.tap_names, antialiased=antialiased, dense_stem=dense_stem
        )

        self.c1 = 1e-6
        self.c2 = 1e-6
        self.charb_eps = 1e-12
        self._sqrt_charb_eps = math.sqrt(self.charb_eps)

        haar_hf = (
            torch.tensor(
                [
                    [[1.0, 1.0], [-1.0, -1.0]],
                    [[1.0, -1.0], [1.0, -1.0]],
                    [[1.0, -1.0], [-1.0, 1.0]],
                ],
                dtype=torch.float32,
            ).unsqueeze(1)
            * 0.5
        )
        self.haar_hf = nn.Buffer(haar_hf)

    def _charbonnier(self, diff: Tensor) -> Tensor:
        return (
            torch.sqrt(diff.square() + self.charb_eps) - self._sqrt_charb_eps
        ).mean()

    def _dists_loss(self, fx: Tensor, fy: Tensor) -> Tensor:
        mx = fx.mean(dim=(-2, -1), keepdim=True)
        my = fy.mean(dim=(-2, -1), keepdim=True)
        dx = fx - mx
        dy = fy - my
        vx = dx.square().mean(dim=(-2, -1), keepdim=True)
        vy = dy.square().mean(dim=(-2, -1), keepdim=True)
        cxy = (dx * dy).mean(dim=(-2, -1), keepdim=True)

        l_struct = (2.0 * mx * my + self.c1) / (mx.square() + my.square() + self.c1)
        l_tex = (2.0 * cxy + self.c2) / (vx + vy + self.c2)
        return (1.0 - 0.5 * (l_struct + l_tex)).mean()

    def _wavelet_hf_loss(self, pred: Tensor, gt: Tensor) -> Tensor:
        diff = pred - gt
        b, c, h, w = diff.shape
        d_pad = F.pad(diff.reshape(b * c, 1, h, w), (0, 1, 0, 1), mode="replicate")
        hf_diff = F.conv2d(d_pad, self.haar_hf)
        return self._charbonnier(hf_diff)

    def forward(self, pred: Tensor, gt: Tensor) -> Tensor | dict[str, Tensor]:
        with torch.autocast(pred.device.type, enabled=False):
            pred_f = pred.float()
            gt_f = gt.detach().float()

            pred_feats = self.extractor(pred_f)
            with torch.no_grad():
                gt_feats = self.extractor(gt_f)

            losses: dict[str, Tensor] = {}
            total = pred_f.new_zeros(())

            for name in self.tap_names:
                if name not in pred_feats:
                    continue
                fx = pred_feats[name]
                fy = gt_feats[name]
                tap_loss = pred_f.new_zeros(())
                if self.feature_weight > 0:
                    tap_loss = tap_loss + self.feature_weight * self._charbonnier(
                        fx - fy
                    )
                if self.dists_weight > 0:
                    tap_loss = tap_loss + self.dists_weight * self._dists_loss(fx, fy)
                tap_loss = tap_loss * self.layer_weights[name]
                if self.verbose_logging:
                    losses[name] = tap_loss
                else:
                    total = total + tap_loss

            if self.wavelet_weight > 0:
                l_wav = self.wavelet_weight * self._wavelet_hf_loss(pred_f, gt_f)
                if self.verbose_logging:
                    losses["wavelet_hf"] = l_wav
                else:
                    total = total + l_wav

            if self.verbose_logging:
                return losses
            return total
