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

from traiNNer.losses.perceptual_loss import VGG
from traiNNer.utils.registry import LOSS_REGISTRY

BackboneName = Literal["convnext_tiny", "convnext_small", "convnext_base", "vgg19"]

CONVNEXT_STAGE_INDICES: dict[str, tuple[int, int]] = {
    "stage0": (0, 2),  # stem (stride 4) + stage 0 blocks
    "stage1": (2, 4),  # downsample (stride 8) + stage 1 blocks
    "stage2": (4, 6),  # downsample (stride 16) + stage 2 blocks
    "stage3": (6, 8),  # downsample (stride 32) + stage 3 blocks
}

CONVNEXT_STAGE_ORDER = ("stage0", "stage1", "stage2", "stage3")

CONVNEXT_CHANNELS: dict[str, dict[str, int]] = {
    "convnext_tiny": {"stage0": 96, "stage1": 192, "stage2": 384, "stage3": 768},
    "convnext_small": {"stage0": 96, "stage1": 192, "stage2": 384, "stage3": 768},
    "convnext_base": {"stage0": 128, "stage1": 256, "stage2": 512, "stage3": 1024},
}

CONVNEXT_DEFAULT_LAYER_WEIGHTS: dict[str, float] = {
    "stage0": 1.0,
    "stage1": 1.0,
    "stage2": 1.0,
    "stage3": 0.5,
}

VGG19_DEFAULT_LAYER_WEIGHTS: dict[str, float] = {
    "relu1_2": 0.1,
    "relu2_2": 0.1,
    "relu3_4": 1.0,
    "relu4_4": 1.0,
    "relu5_4": 1.0,
}

VGG19_LAYER_CHANNELS: dict[str, int] = {
    "conv1_1": 64,
    "relu1_1": 64,
    "conv1_2": 64,
    "relu1_2": 64,
    "pool1": 64,
    "conv2_1": 128,
    "relu2_1": 128,
    "conv2_2": 128,
    "relu2_2": 128,
    "pool2": 128,
    "conv3_1": 256,
    "relu3_1": 256,
    "conv3_2": 256,
    "relu3_2": 256,
    "conv3_3": 256,
    "relu3_3": 256,
    "conv3_4": 256,
    "relu3_4": 256,
    "pool3": 256,
    "conv4_1": 512,
    "relu4_1": 512,
    "conv4_2": 512,
    "relu4_2": 512,
    "conv4_3": 512,
    "relu4_3": 512,
    "conv4_4": 512,
    "relu4_4": 512,
    "pool4": 512,
    "conv5_1": 512,
    "relu5_1": 512,
    "conv5_2": 512,
    "relu5_2": 512,
    "conv5_3": 512,
    "relu5_3": 512,
    "conv5_4": 512,
    "relu5_4": 512,
    "pool5": 512,
}


class ConvNeXtFeatureExtractor(nn.Module):
    """Frozen multi-scale ConvNeXt feature extractor for perceptual/FDL losses.

    Uses torchvision's pretrained ConvNeXt stages (7x7 depthwise convolutions,
    LayerNorm, GELU, no max-pooling aliasing) and stays permanently in eval mode
    so stochastic depth never activates during training.
    """

    def __init__(
        self,
        backbone: Literal["convnext_tiny", "convnext_small", "convnext_base"],
        stage_names: list[str],
    ) -> None:
        super().__init__()
        unknown = [s for s in stage_names if s not in CONVNEXT_STAGE_INDICES]
        if unknown:
            raise ValueError(
                f"Unknown ConvNeXt stage(s): {unknown}. "
                f"Supported stages are: {list(CONVNEXT_STAGE_ORDER)}"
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

        # Keep stages up to the deepest requested one so unused trailing stages
        # don't consume VRAM or compute.
        max_stage_pos = max(CONVNEXT_STAGE_ORDER.index(s) for s in stage_names)
        self.active_stages = list(CONVNEXT_STAGE_ORDER[: max_stage_pos + 1])
        self.requested_stages = set(stage_names)

        self.stages = nn.ModuleDict()
        for name in self.active_stages:
            start, end = CONVNEXT_STAGE_INDICES[name]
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

    def train(self, mode: bool = True) -> "ConvNeXtFeatureExtractor":
        # Keep frozen backbone permanently in eval mode (disables StochasticDepth).
        return super().train(False)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h = (x - self.mean) / self.std
        feats: dict[str, Tensor] = {}
        for idx, name in enumerate(self.active_stages):
            # Guard against tiny inputs where a stride-2 (or stride-4 stem) conv
            # would fail with kernel_size > spatial_size.
            min_hw = 4 if idx == 0 else 2
            if h.shape[-2] < min_hw or h.shape[-1] < min_hw:
                break
            h = self.stages[name](h)
            if name in self.requested_stages:
                feats[name] = h
        return feats


@LOSS_REGISTRY.register()
class FDLLoss(nn.Module):
    """Feature-Space Frequency Distribution Loss (FDL) with modern backbones.

    Extracts multi-scale deep features (ConvNeXt-Tiny by default, or
    ConvNeXt-Small/Base / VGG19), transforms them via 2D real FFT, separates
    amplitude (texture energy) and continuous unit-circle phase ``(Re/|z|, Im/|z|)``,
    and compares their distributions using 1D Sliced Wasserstein Distance (SWD).

    Unlike pointwise feature or pixel FFT losses, distribution matching lets the
    generator synthesize crisp stochastic textures (grain, foliage, hair, fabric)
    without being penalized for exact subpixel phase alignment, and avoids the
    ``atan2(0, 0)`` NaN gradients and ±pi wraparound discontinuities of raw phase
    angles.

    Args:
        loss_weight: Overall weight of the loss.
        backbone: Frozen feature extractor backbone. One of
            ``'convnext_tiny'``, ``'convnext_small'``, ``'convnext_base'``, or
            ``'vgg19'``. Default: ``'convnext_tiny'``.
        layer_weights: Optional mapping of stage/layer names to scalar weights.
            Defaults to multi-scale weights appropriate for ``backbone``.
        num_proj: Number of random unit-norm projection directions for 1D Sliced
            Wasserstein matching. Default: 256.
        patch_size: Spatial kernel size for projection convolutions. ``1`` gives
            fast channel-wise projections that work at any feature map size.
            Default: 1.
        phase_weight: Relative weight of the continuous phase distribution term
            versus the amplitude distribution term. Default: 1.0.
        spatial_weight: Optional direct Charbonnier feature-space anchor weight
            on the same extracted features (0.0 disables it). Default: 0.0.
        seed: Deterministic seed for the fixed random projection matrices.
            Default: 42.
        verbose_logging: If True, return per-stage losses as a dictionary.
            Default: False.
    """

    def __init__(
        self,
        loss_weight: float,
        backbone: BackboneName = "convnext_tiny",
        layer_weights: dict[str, float] | None = None,
        num_proj: int = 256,
        patch_size: int = 1,
        phase_weight: float = 1.0,
        spatial_weight: float = 0.0,
        seed: int = 42,
        verbose_logging: bool = False,
    ) -> None:
        super().__init__()
        if num_proj < 1:
            raise ValueError(f"num_proj must be >= 1, got {num_proj}")
        if patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, got {patch_size}")
        if phase_weight < 0 or spatial_weight < 0:
            raise ValueError("phase_weight and spatial_weight must be >= 0")

        self.loss_weight = loss_weight
        self.backbone_name = backbone
        self.num_proj = num_proj
        self.patch_size = patch_size
        self.phase_weight = phase_weight
        self.spatial_weight = spatial_weight
        self.verbose_logging = verbose_logging
        self.amp_eps = 1e-12
        self.phase_eps = 1e-4

        if backbone == "vgg19":
            weights = (
                dict(VGG19_DEFAULT_LAYER_WEIGHTS)
                if layer_weights is None
                else dict(layer_weights)
            )
            unknown_vgg = [k for k in weights if k not in VGG19_LAYER_CHANNELS]
            if unknown_vgg:
                raise ValueError(
                    f"Unknown VGG19 layer(s) in layer_weights: {unknown_vgg}"
                )
            self.extractor: nn.Module = VGG(list(weights.keys()))
            channels_map = VGG19_LAYER_CHANNELS
            self.layer_names = list(self.extractor.stages.keys())
        elif backbone in CONVNEXT_CHANNELS:
            weights = (
                dict(CONVNEXT_DEFAULT_LAYER_WEIGHTS)
                if layer_weights is None
                else dict(layer_weights)
            )
            self.extractor = ConvNeXtFeatureExtractor(backbone, list(weights.keys()))
            channels_map = CONVNEXT_CHANNELS[backbone]
            self.layer_names = [s for s in CONVNEXT_STAGE_ORDER if s in weights]
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. "
                "Supported backbones: 'convnext_tiny', 'convnext_small', "
                "'convnext_base', 'vgg19'."
            )

        if not self.layer_names:
            raise ValueError("layer_weights must specify at least one valid layer.")

        self.layer_weights = weights

        # Deterministic unit-norm random projection filters for Sliced Wasserstein.
        gen = torch.Generator()
        gen.manual_seed(seed)
        for idx, name in enumerate(self.layer_names):
            ch = channels_map[name]
            amp_proj = self._make_unit_projections(ch, num_proj, patch_size, gen)
            self.register_buffer(f"proj_amp_{idx}", amp_proj)
            if phase_weight > 0:
                phase_proj = self._make_unit_projections(
                    2 * ch, num_proj, patch_size, gen
                )
                self.register_buffer(f"proj_phase_{idx}", phase_proj)

    @staticmethod
    def _make_unit_projections(
        in_channels: int,
        num_proj: int,
        patch_size: int,
        generator: torch.Generator,
    ) -> Tensor:
        proj = torch.randn(
            num_proj, in_channels, patch_size, patch_size, generator=generator
        )
        norms = proj.view(num_proj, -1).norm(dim=1).clamp_min(1e-12)
        return proj / norms.view(num_proj, 1, 1, 1)

    def _sliced_wasserstein(self, x: Tensor, y: Tensor, proj: Tensor) -> Tensor:
        if self.patch_size > 1:
            pad_h = max(self.patch_size - x.shape[-2], 0)
            pad_w = max(self.patch_size - x.shape[-1], 0)
            if pad_h > 0 or pad_w > 0:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
                y = F.pad(y, (0, pad_w, 0, pad_h), mode="replicate")

        px = F.conv2d(x, proj).flatten(2)
        py = F.conv2d(y, proj).flatten(2)
        px_sorted, _ = torch.sort(px, dim=-1)
        py_sorted, _ = torch.sort(py, dim=-1)
        return (px_sorted - py_sorted).abs().mean()

    def _fdl_stage(self, x_feat: Tensor, y_feat: Tensor, idx: int) -> Tensor:
        fx = torch.fft.rfft2(x_feat, norm="ortho")
        fy = torch.fft.rfft2(y_feat, norm="ortho")

        x_sq = fx.real.square() + fx.imag.square()
        y_sq = fy.real.square() + fy.imag.square()

        # Smooth magnitude (avoids NaN gradients of complex torch.abs at 0).
        mag_x = torch.sqrt(x_sq + self.amp_eps)
        mag_y = torch.sqrt(y_sq + self.amp_eps)

        proj_amp = self.get_buffer(f"proj_amp_{idx}")
        loss = self._sliced_wasserstein(mag_x, mag_y, proj_amp)

        if self.phase_weight > 0:
            # Continuous unit-circle phase (Re/|z|, Im/|z|) avoids atan2 NaNs at
            # zero and ±pi wraparound jumps.
            denom_x = torch.sqrt(x_sq + self.phase_eps)
            denom_y = torch.sqrt(y_sq + self.phase_eps)
            phase_x = torch.cat([fx.real / denom_x, fx.imag / denom_x], dim=1)
            phase_y = torch.cat([fy.real / denom_y, fy.imag / denom_y], dim=1)
            proj_phase = self.get_buffer(f"proj_phase_{idx}")
            loss = loss + self.phase_weight * self._sliced_wasserstein(
                phase_x, phase_y, proj_phase
            )

        if self.spatial_weight > 0:
            diff = x_feat - y_feat
            spatial = (
                torch.sqrt(diff.square() + self.amp_eps) - self.amp_eps**0.5
            ).mean()
            loss = loss + self.spatial_weight * spatial

        return loss

    def forward(self, pred: Tensor, gt: Tensor) -> Tensor | dict[str, Tensor]:
        with torch.autocast(pred.device.type, enabled=False):
            pred_f = pred.float()
            gt_f = gt.detach().float()

            pred_feats: dict[str, Tensor] = self.extractor(pred_f)
            with torch.no_grad():
                gt_feats: dict[str, Tensor] = self.extractor(gt_f)

            losses: dict[str, Tensor] = {}
            total = pred_f.new_zeros(())

            for idx, name in enumerate(self.layer_names):
                if name not in pred_feats:
                    continue
                stage_loss = (
                    self._fdl_stage(pred_feats[name], gt_feats[name], idx)
                    * self.layer_weights[name]
                )
                if self.verbose_logging:
                    losses[name] = stage_loss
                else:
                    total = total + stage_loss

            if self.verbose_logging:
                return losses
            return total
