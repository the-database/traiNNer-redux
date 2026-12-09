import math
from typing import Literal

import antialiased_cnns
import torch
import torchvision
from antialiased_cnns.blurpool import BlurPool
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torchvision.models import ResNet34_Weights, ResNet50_Weights

from traiNNer.losses.loss_util import (
    dists_statistics_loss,
    float32_features,
    fp16_autocast_active,
)
from traiNNer.utils import get_root_logger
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

    Uses the BlurPool ResNet from ``antialiased_cnns`` by default, whose max-pool
    and strided block convs are low-pass filtered before they subsample. Its
    pretrained stem is still a plain stride-2 ``conv1`` (``pool_only=True``), so
    here ``conv1`` runs at stride 1 and a BlurPool does the stride-2 step after
    the ReLU (the library's ``pool_only=False`` layout, with the same weights).
    With that, every stride-2 step in the network is low-pass filtered first.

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
        # stride 1 with dense_stem, and for the anti-aliased net, where the
        # BlurPool below takes over the stride
        stem_stride = (1, 1) if dense_stem or antialiased else orig_conv1.stride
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
        # not in place: the conv1 tap is read after it
        self.relu: nn.Module = nn.ReLU()
        self.stem_blur: nn.Module | None = (
            BlurPool(orig_conv1.out_channels, filt_size=4, stride=2)
            if antialiased and not dense_stem
            else None
        )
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
        """Features of the requested taps. A tap whose input is too small for the
        network's next downsampling step is left out, with every tap after it."""
        h = (x - self.mean) / self.std
        feats: dict[str, Tensor] = {}
        # a BlurPool (filter 4) reflect-pads by 2, which needs at least 3 px
        min_hw = 3 if self.antialiased else 2

        if min(h.shape[-2:]) < min_hw:
            return feats

        # The conv1 tap is read after BatchNorm and the ReLU (and the BlurPool):
        # like every other tap it is then non-negative, so a channel's mean can't
        # change sign between prediction and target.
        h = self.relu(self.bn1(self.conv1(h)))
        if self.stem_blur is not None:
            h = self.stem_blur(h)
        if "conv1" in self.requested_taps:
            feats["conv1"] = h

        if not self.layer_names:
            return feats

        # the anti-aliased max-pool is MaxPool(2, stride 1) then a BlurPool
        if min(h.shape[-2:]) < (min_hw + 1 if self.antialiased else min_hw):
            return feats

        h = self.maxpool(h)
        for idx, name in enumerate(self.layer_names):
            # layer2..layer4 downsample by 2x
            if idx > 0 and min(h.shape[-2:]) < min_hw:
                break
            h = self.layers[name](h)
            if name in self.requested_taps:
                feats[name] = h
        return feats


@LOSS_REGISTRY.register()
class ResNetPerceptualLoss(nn.Module):
    """Anti-aliased ResNet perceptual loss on feature statistics (VGG-free).

    Compares prediction and target in the features of a BlurPool anti-aliased
    ResNet (``resnet50`` by default) in which every stride-2 step, including the
    stem's, is low-pass filtered first. The default
    (``dists_weight=1.0, feature_weight=0.0``) is a DISTS-style statistics loss
    per tap and channel: a mean term, which doesn't depend on position, and a
    covariance term, which compares prediction and target position by position.
    So it is not shift-invariant: it tolerates small shifts better than the
    pointwise ``feature_weight`` loss (a 1 px shift of a real 128 px crop scores
    about 0.2x a 3x3 box blur; see ``structure_blur`` to lower that further),
    and, because nothing is subsampled without a low-pass, its gradient is
    close to uniform over the 4x4 pixel phases that a ``PixelShuffle(4)``
    generator can turn into a grid.

    On flat content the statistics weigh tiny differences heavily. The covariance
    term's gradient scales with one over the feature variance, and a nearly blank
    target has 5-10x less variance at the deep taps than a textured one. On a
    near-white crop whose prediction was one 8-bit level off at 1.4% of the
    pixels, the input gradient was about 5x that of textured crops ten or more
    times farther from their targets (VGG19 ``perceptualloss`` and DISTS: under
    0.5x). Datasets with large flat areas, such as illustrations, put more of
    the gradient into matching flat areas exactly.

    The backbone follows fp16 AMP and runs in float32 otherwise (bf16 included);
    the statistics are always computed in float32. Like ``perceptualloss``, it
    is compiled by default on CUDA (``compile_losses``), where it costs about
    as much as VGG19 ``perceptualloss``. ``aux_crop_size`` applies to it.

    Args:
        loss_weight: Overall weight of the loss.
        backbone: Pretrained ResNet variant: ``'resnet34'`` or ``'resnet50'``.
            Default: ``'resnet50'``.
        antialiased: Use BlurPool anti-aliased weights from
            ``antialiased_cnns`` instead of standard torchvision ResNet, and
            anti-alias the stem as described above. Default: True.
        dense_stem: Run ``conv1`` at stride 1 without the stride-2 step after
            it, so every tap is 2x denser. Every layer then holds 4x the
            activations (about 4x the memory and time). Default: False.
        layer_weights: Optional mapping of tap names (``'conv1'``, ``'layer1'``,
            ``'layer2'``, ``'layer3'``, ``'layer4'``) to weights. ``'conv1'`` is
            read after BatchNorm and the ReLU.
        feature_weight: Weight of optional pointwise Charbonnier feature loss
            across taps. Default: 0.0.
        dists_weight: Weight of the DISTS-style per-channel mean and covariance
            statistics across taps. Default: 1.0.
        structure_blur: 0, 3 or 5. Above 0, the covariance term compares
            low-passed features (a binomial filter of that size on each tap), so
            it tolerates small shifts, and a standard-deviation term keeps the
            fine-detail energy matched. This loosens how tightly the loss ties
            detail to its position. Default: 0.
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
        structure_blur: int = 0,
        wavelet_weight: float = 0.0,
        verbose_logging: bool = False,
    ) -> None:
        super().__init__()
        if feature_weight < 0 or dists_weight < 0 or wavelet_weight < 0:
            raise ValueError(
                "feature_weight, dists_weight, and wavelet_weight must be >= 0"
            )
        if structure_blur not in (0, 3, 5):
            raise ValueError(f"structure_blur must be 0, 3 or 5, got {structure_blur}")
        self.loss_weight = loss_weight
        self.backbone_name = backbone
        self.antialiased = antialiased
        self.dense_stem = dense_stem
        self.feature_weight = feature_weight
        self.dists_weight = dists_weight
        self.structure_blur = structure_blur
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
        # input sizes already warned about (see _check_taps)
        self._warned_sizes: set[tuple[int, int]] = set()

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

    def _wavelet_hf_loss(self, pred: Tensor, gt: Tensor) -> Tensor:
        diff = pred - gt
        b, c, h, w = diff.shape
        d_pad = F.pad(diff.reshape(b * c, 1, h, w), (0, 1, 0, 1), mode="replicate")
        hf_diff = F.conv2d(d_pad, self.haar_hf)
        return self._charbonnier(hf_diff)

    def _check_taps(self, hw: tuple[int, int], feats: dict[str, Tensor]) -> float:
        """Warn once per input size when configured taps are missing or too small
        for their statistics, and return the factor that keeps the loss on the
        scale of the full tap set when some are missing."""
        missing = [t for t in self.tap_names if t not in feats]
        if not feats and self.wavelet_weight <= 0:
            raise ValueError(
                f"ResNetPerceptualLoss: a {hw[1]}x{hw[0]} (width x height) input is "
                "too small for every configured tap, so the loss would be a constant "
                "0. Use larger patches (or a larger aux_crop_size)."
            )
        tiny = [
            t for t, f in feats.items() if self.dists_weight > 0 and f[0, 0].numel() < 4
        ]
        if (missing or tiny) and hw not in self._warned_sizes:
            self._warned_sizes.add(hw)
            parts = []
            if missing:
                parts.append(
                    f"tap(s) {missing} are skipped (the input is too small for them) "
                    "and the remaining taps are weighted up to make up for them"
                )
            if tiny:
                parts.append(
                    f"tap(s) {tiny} have fewer than 4 positions, so their variance "
                    "and covariance statistics carry little or no signal"
                )
            get_root_logger().warning(
                "ResNetPerceptualLoss on a %dx%d (width x height) input: %s. Use "
                "larger patches (or a larger aux_crop_size), or drop those taps "
                "from layer_weights.",
                hw[1],
                hw[0],
                "; ".join(parts),
            )
        if not missing or not feats:
            return 1.0
        total = sum(abs(w) for w in self.layer_weights.values())
        present = sum(abs(self.layer_weights[t]) for t in feats)
        return total / present if present > 0 else 1.0

    def forward(self, pred: Tensor, gt: Tensor) -> Tensor | dict[str, Tensor]:
        # The backbone follows fp16 autocast, which halves its saved activations,
        # and runs in float32 otherwise (bf16 included: see fp16_autocast_active).
        # The statistics, which subtract nearly equal numbers, are always float32.
        gt_det = gt.detach()
        device_type = pred.device.type
        if fp16_autocast_active(device_type):
            pred_feats = self.extractor(pred)
            with torch.no_grad():
                gt_feats = self.extractor(gt_det)
        else:
            pred_feats, gt_feats = float32_features(self.extractor, pred, gt_det)
        hw = (pred.shape[-2], pred.shape[-1])
        tap_scale = self._check_taps(hw, pred_feats)

        with torch.autocast(pred.device.type, enabled=False):
            pred_f = pred.float()
            gt_f = gt_det.float()

            losses: dict[str, Tensor] = {}
            total = pred_f.new_zeros(())

            for name in self.tap_names:
                if name not in pred_feats:
                    continue
                fx = pred_feats[name].float()
                fy = gt_feats[name].float()
                tap_loss = pred_f.new_zeros(())
                if self.feature_weight > 0:
                    tap_loss = tap_loss + self.feature_weight * self._charbonnier(
                        fx - fy
                    )
                if self.dists_weight > 0:
                    tap_loss = tap_loss + self.dists_weight * dists_statistics_loss(
                        fx, fy, self.structure_blur
                    )
                tap_loss = tap_loss * (self.layer_weights[name] * tap_scale)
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
