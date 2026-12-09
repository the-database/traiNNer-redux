import math
from typing import Literal

import torch
import torchvision
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torchvision.models import (
    ConvNeXt_Base_Weights,
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
)

from traiNNer.losses.loss_util import (
    dists_statistics_loss,
    fp16_autocast_active,
)
from traiNNer.utils import get_root_logger
from traiNNer.utils.registry import LOSS_REGISTRY

ConvNeXtBackboneName = Literal["convnext_tiny", "convnext_small", "convnext_base"]

CONVNEXT_TAP_ORDER = ("stem", "stage0", "stage1", "stage2", "stage3")

DEFAULT_LAYER_WEIGHTS: dict[str, float] = {
    "stem": 0.5,
    "stage0": 1.0,
    "stage1": 1.0,
    "stage2": 1.0,
    "stage3": 0.5,
}


def conv2d_as_matmul(conv: nn.Conv2d, x: Tensor) -> Tensor:
    """``conv(x)`` as unfold + matmul, for the 3-channel stem.

    In float32, cuDNN convolutions use TF32 by default, also inside
    ``torch.compile``, while float32 matmuls don't. The later stages amplify
    the stem's rounding error on flat content: on a nearly blank crop, with pred
    a few 1/255 steps from gt as late in a GAN fine-tune, the compiled loss's
    input gradient was 27% off a float32 reference with a TF32 stem, and 0.5%
    with this one. With 3 input channels the unfolded input is small.
    """
    n, _, h, w = x.shape
    kh, kw = conv.kernel_size
    sh, sw = conv.stride
    assert not isinstance(conv.padding, str)
    ph, pw = conv.padding
    ho = (h + 2 * ph - kh) // sh + 1
    wo = (w + 2 * pw - kw) // sw + 1
    cols = F.unfold(x, (kh, kw), padding=(ph, pw), stride=(sh, sw))
    out = conv.weight.flatten(1) @ cols
    if conv.bias is not None:
        # Cast so fp16 autocast keeps the output fp16, as the conv did.
        out = out + conv.bias[:, None].to(out.dtype)
    return out.view(n, -1, ho, wo)


class DenseConvNeXtExtractor(nn.Module):
    """Frozen multi-scale ConvNeXt extractor adapted for low-level vision.

    Two key adaptations over raw classification ConvNeXt:
    1. Optional ``dense_stem=True`` runs the pretrained 4x4 patchify stem at
       ``stride=2, padding=1`` instead of non-overlapping ``stride=4``. This
       eliminates 4px patch-grid seams and maps 128x128 crops to 64/32/16/8
       feature grids (matching ConvNeXt's native ImageNet 224px scale and
       VGG19's conv2..conv5 resolutions).
    2. Exposes the raw pre-LayerNorm stem output (``"stem"``) so absolute local
       contrast and intensity cues are preserved alongside normalized semantic
       stages (``"stage0"``..``"stage3"``).
    """

    def __init__(
        self,
        backbone: ConvNeXtBackboneName,
        tap_names: list[str],
        dense_stem: bool = True,
    ) -> None:
        super().__init__()
        unknown = [t for t in tap_names if t not in CONVNEXT_TAP_ORDER]
        if unknown:
            raise ValueError(
                f"Unknown ConvNeXt tap(s): {unknown}. "
                f"Supported taps: {list(CONVNEXT_TAP_ORDER)}"
            )

        if backbone == "convnext_tiny":
            features = torchvision.models.convnext_tiny(
                weights=ConvNeXt_Tiny_Weights.DEFAULT
            ).features
        elif backbone == "convnext_small":
            features = torchvision.models.convnext_small(
                weights=ConvNeXt_Small_Weights.DEFAULT
            ).features
        elif backbone == "convnext_base":
            features = torchvision.models.convnext_base(
                weights=ConvNeXt_Base_Weights.DEFAULT
            ).features
        else:
            raise ValueError(f"Unsupported ConvNeXt backbone: {backbone}")

        stem_block = features[0]
        assert isinstance(stem_block, nn.Sequential)
        stem_conv = stem_block[0]
        assert isinstance(stem_conv, nn.Conv2d)
        if dense_stem:
            stem_conv.stride = (2, 2)
            stem_conv.padding = (1, 1)

        self.stem_conv: nn.Conv2d = stem_conv
        self.stem_norm: nn.Module = stem_block[1]
        self.requested_taps = set(tap_names)
        self.dense_stem = dense_stem

        max_pos = max(CONVNEXT_TAP_ORDER.index(t) for t in tap_names)
        self.stage_names = list(CONVNEXT_TAP_ORDER[1 : max_pos + 1])
        stage_slices: dict[str, tuple[int, int]] = {
            "stage0": (1, 2),
            "stage1": (2, 4),
            "stage2": (4, 6),
            "stage3": (6, 8),
        }
        self.stages = nn.ModuleDict()
        for name in self.stage_names:
            start, end = stage_slices[name]
            self.stages[name] = nn.Sequential(*[features[i] for i in range(start, end)])

        for p in self.parameters():
            p.requires_grad = False
        super().eval()

        self.mean = nn.Buffer(
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.std = nn.Buffer(
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def train(self, mode: bool = True) -> "DenseConvNeXtExtractor":
        # Keep frozen backbone permanently in eval mode (disables StochasticDepth).
        return super().train(False)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h = (x - self.mean) / self.std
        feats: dict[str, Tensor] = {}

        if h.shape[-2] < 4 or h.shape[-1] < 4:
            return feats

        raw_stem = conv2d_as_matmul(self.stem_conv, h)
        if "stem" in self.requested_taps:
            feats["stem"] = raw_stem

        if not self.stage_names:
            return feats

        h = self.stem_norm(raw_stem)
        for idx, name in enumerate(self.stage_names):
            # stage1..stage3 begin with a 2x2 stride-2 downsample conv.
            if idx > 0 and (h.shape[-2] < 2 or h.shape[-1] < 2):
                break
            h = self.stages[name](h)
            if name in self.requested_taps:
                feats[name] = h
        return feats


@LOSS_REGISTRY.register()
class ConvNeXtPerceptualLoss(nn.Module):
    """Dense-stem ConvNeXt structure-texture + wavelet perceptual loss.

    Combines three complementary perceptual signals without relying on VGG:

    1. **Dense-stem ConvNeXt features** (``stem`` pre-LayerNorm + ``stage0..3``
       with overlapping ``stride=2`` stem by default), preserving contrast cues
       and matching VGG's multi-scale spatial resolutions (64/32/16/8 on 128px
       crops).
    2. **DISTS-style structure & texture similarity** (per-channel spatial mean,
       variance, and covariance, with a stabilizing constant relative to the
       feature energy, since these features are signed) + **smooth spatial
       cosine alignment** across
       every ConvNeXt tap, enforcing sharp localized structure and natural
       texture contrast simultaneously.
    3. **Full-resolution stride-1 undecimated Haar wavelet high-frequency loss**
       (``LH, HL, HH`` subbands) to supervise 1-2px micro-edges and detail below
       the ConvNeXt stem stride.

    On flat content it weighs tiny differences heavily, as ``resnetperceptualloss``
    does, for two reasons: the statistics' gradient scales with one over the
    feature variance, which is small on a nearly blank target, and the ConvNeXt
    stages themselves react 2-6x more to the same one-level pixel changes on flat
    content than on texture. On a near-white crop whose prediction was one 8-bit
    level off at 1.4% of the pixels, the input gradient was about 5x that of
    textured crops ten or more times farther from their targets (VGG19
    ``perceptualloss`` and DISTS: under 0.5x). Datasets with large flat areas,
    such as illustrations, put more of the gradient into matching flat areas
    exactly.

    Args:
        loss_weight: Overall weight of the loss.
        backbone: Pretrained ConvNeXt variant: ``'convnext_tiny'``,
            ``'convnext_small'``, or ``'convnext_base'``. Default:
            ``'convnext_tiny'``.
        layer_weights: Optional mapping of tap names (``'stem'``, ``'stage0'``,
            ``'stage1'``, ``'stage2'``, ``'stage3'``) to weights.
        dense_stem: Run the 4x4 ConvNeXt stem at ``stride=2, padding=1`` instead
            of non-overlapping ``stride=4``. Default: True.
        dists_weight: Weight of the DISTS-style channel structure+texture term.
            Default: 1.0.
        cosine_weight: Weight of the spatial channel-cosine alignment term.
            Default: 1.0.
        feature_weight: Weight of the RMS-normalized pointwise Charbonnier
            feature anchor across each ConvNeXt tap (anchors localized feature
            contrast without VGG MaxPool/ReLU artifacts). Default: 0.0.
        wavelet_weight: Weight of the full-resolution stride-1 Haar SWT
            high-frequency (LH/HL/HH) Charbonnier term. Default: 2.0.
        verbose_logging: If True, return individual component losses as a dict.
            Default: False.
    """

    def __init__(
        self,
        loss_weight: float,
        backbone: ConvNeXtBackboneName = "convnext_tiny",
        layer_weights: dict[str, float] | None = None,
        dense_stem: bool = True,
        dists_weight: float = 1.0,
        cosine_weight: float = 1.0,
        feature_weight: float = 0.0,
        wavelet_weight: float = 2.0,
        verbose_logging: bool = False,
    ) -> None:
        super().__init__()
        if (
            dists_weight < 0
            or cosine_weight < 0
            or feature_weight < 0
            or wavelet_weight < 0
        ):
            raise ValueError(
                "dists_weight, cosine_weight, feature_weight, and wavelet_weight must be >= 0"
            )
        self.loss_weight = loss_weight
        self.backbone_name = backbone
        self.dense_stem = dense_stem
        self.dists_weight = dists_weight
        self.cosine_weight = cosine_weight
        self.feature_weight = feature_weight
        self.wavelet_weight = wavelet_weight
        self.verbose_logging = verbose_logging

        weights = (
            dict(DEFAULT_LAYER_WEIGHTS)
            if layer_weights is None
            else dict(layer_weights)
        )
        if not weights:
            raise ValueError("layer_weights must specify at least one tap.")
        unknown = [t for t in weights if t not in CONVNEXT_TAP_ORDER]
        if unknown:
            raise ValueError(
                f"Unknown ConvNeXt tap(s) in layer_weights: {unknown}. "
                f"Supported taps: {list(CONVNEXT_TAP_ORDER)}"
            )
        self.layer_weights = weights
        self.tap_names = [t for t in CONVNEXT_TAP_ORDER if t in weights]
        self.extractor = DenseConvNeXtExtractor(
            backbone, self.tap_names, dense_stem=dense_stem
        )

        # input sizes already warned about (see _check_taps)
        self._warned_sizes: set[tuple[int, int]] = set()
        self.cos_eps = 1e-6
        self.charb_eps = 1e-12
        self._sqrt_charb_eps = math.sqrt(self.charb_eps)

        # High-frequency 2x2 undecimated Haar wavelet filters (LH, HL, HH).
        haar_hf = (
            torch.tensor(
                [
                    [[1.0, 1.0], [-1.0, -1.0]],  # LH: horizontal edges
                    [[1.0, -1.0], [1.0, -1.0]],  # HL: vertical edges
                    [[1.0, -1.0], [-1.0, 1.0]],  # HH: diagonal micro-texture
                ],
                dtype=torch.float32,
            ).unsqueeze(1)
            * 0.5
        )
        self.haar_hf = nn.Buffer(haar_hf)

    def _check_taps(self, hw: tuple[int, int], feats: dict[str, Tensor]) -> float:
        """Warn once per input size when configured taps are missing or too small
        for their statistics, and return the factor that keeps the loss on the
        scale of the full tap set when some are missing."""
        missing = [t for t in self.tap_names if t not in feats]
        if not feats and self.wavelet_weight <= 0:
            raise ValueError(
                f"ConvNeXtPerceptualLoss: a {hw[1]}x{hw[0]} (width x height) input "
                "is too small for every configured tap, so the loss would be a "
                "constant 0. Use larger patches (or a larger aux_crop_size)."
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
                "ConvNeXtPerceptualLoss on a %dx%d (width x height) input: %s. Use "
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

    def _smooth_cosine_loss(self, fx: Tensor, fy: Tensor) -> Tensor:
        # Smoothly equals 1.0 when fx == fy (including all-zero tensors), avoiding
        # the 1 - 0 = 1 discontinuity of standard F.cosine_similarity(0, 0).
        dot = (fx * fy).sum(dim=1)
        nx = torch.sqrt(fx.square().sum(dim=1) + self.cos_eps)
        ny = torch.sqrt(fy.square().sum(dim=1) + self.cos_eps)
        sim = (dot + self.cos_eps) / (nx * ny)
        return (1.0 - sim).mean()

    def _feature_charbonnier_loss(self, fx: Tensor, fy: Tensor) -> Tensor:
        # Per-sample RMS normalization keeps pre-LN stem and deep post-LN stages
        # on a consistent unit scale while preserving batch-size invariance and
        # capturing localized contrast/magnitude shifts that cosine ignores.
        rms = torch.sqrt(
            fy.square().mean(dim=(-3, -2, -1), keepdim=True) + self.cos_eps
        )
        diff = (fx - fy) / rms
        return (
            torch.sqrt(diff.square() + self.charb_eps) - self._sqrt_charb_eps
        ).mean()

    def _wavelet_hf_loss(self, pred: Tensor, gt: Tensor) -> Tensor:
        diff = pred - gt
        b, c, h, w = diff.shape
        d_pad = F.pad(diff.reshape(b * c, 1, h, w), (0, 1, 0, 1), mode="replicate")
        hf_diff = F.conv2d(d_pad, self.haar_hf)
        return (
            torch.sqrt(hf_diff.square() + self.charb_eps) - self._sqrt_charb_eps
        ).mean()

    def forward(self, pred: Tensor, gt: Tensor) -> Tensor | dict[str, Tensor]:
        # The backbone follows fp16 autocast, which halves its saved activations,
        # and runs in float32 otherwise (bf16 included: see fp16_autocast_active).
        # The statistics, which subtract nearly equal numbers, are always float32.
        # Unlike the ResNet loss, the float32 path keeps cuDNN's TF32 and stays
        # compiled, except for the stem, which runs as a matmul (see
        # conv2d_as_matmul). That alone brings the input gradient within 1% of a
        # float32 reference; running the whole backbone without TF32 means
        # running it outside torch.compile, about 28% slower.
        gt_det = gt.detach()
        device_type = pred.device.type
        if fp16_autocast_active(device_type):
            pred_feats = self.extractor(pred)
            with torch.no_grad():
                gt_feats = self.extractor(gt_det)
        else:
            with torch.autocast(device_type, enabled=False):
                pred_feats = self.extractor(pred.float())
                with torch.no_grad():
                    gt_feats = self.extractor(gt_det.float())
        tap_scale = self._check_taps((pred.shape[-2], pred.shape[-1]), pred_feats)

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
                if self.dists_weight > 0:
                    tap_loss = tap_loss + self.dists_weight * dists_statistics_loss(
                        fx, fy
                    )
                if self.cosine_weight > 0:
                    tap_loss = tap_loss + self.cosine_weight * self._smooth_cosine_loss(
                        fx, fy
                    )
                if self.feature_weight > 0:
                    tap_loss = (
                        tap_loss
                        + self.feature_weight * self._feature_charbonnier_loss(fx, fy)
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
