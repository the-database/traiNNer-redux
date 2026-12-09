import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from traiNNer.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class OklabWaveletLoss(nn.Module):
    """Full-patch multi-scale undecimated Haar wavelet loss in Oklab + halo guard.

    Designed as a fast, zero-backbone full-patch companion (or replacement for
    ``HSLuvLoss``) that stays active across 100% of every HR patch even when
    ``aux_crop_size`` crops perceptual/GAN losses:

    1. Converts sRGB to **Oklab** (``L, a, b``) via a smooth, NaN-free cube-root
       formulation, avoiding the cylindrical hue wraparound and gray-axis
       gradient singularities of HSLuv. Both the sRGB toe and the cube-root
       toe continue linearly below 0, so out-of-range (negative) predictions
       still get a gradient back toward the valid range.
    2. Runs a shift-invariant multi-level à-trous undecimated Haar wavelet
       transform (dilations ``1, 2, 4, ...``) in Oklab space, supervising
       multi-scale directional edges and micro-texture (``LH, HL, HH``) on both
       lightness and chroma plus coarse tone/color on final ``LL``. The
       low-pass filter has unit DC gain, so every band is on the scale of the
       Oklab residual and ``base_weight`` means the same at any ``levels``.
    3. Applies a lightweight local-envelope **halo / overshoot penalty** on
       Oklab lightness ``L`` (two ``max_pool2d`` ops), suppressing dark/bright
       GAN ringing fringes without blurring genuine edges.

    Args:
        loss_weight: Overall weight of the loss.
        levels: Number of undecimated à-trous Haar wavelet scales (dilations
            ``2**0 .. 2**(levels-1)``). Default: 3.
        pixel_weight: Weight of direct full-resolution Oklab Charbonnier fidelity
            term (anchors PSNR/SSIM across the full patch). Default: 0.5.
        base_weight: Weight of the coarsest ``LL`` Oklab reconstruction term
            (the residual averaged over ``2**levels`` px squares). Default: 8.0.
        detail_weight: Weight of the multi-scale ``(LH, HL, HH)`` edge/texture
            terms, averaged across levels with weights ``2**level``, so each
            coarser band counts twice as much as the one below it. Default: 3.5.
        chroma_weight: Multiplier on Oklab ``(a, b)`` chroma channels relative
            to lightness ``L``. Default: 2.0.
        halo_weight: Weight of the local-envelope overshoot/ringing penalty on
            lightness ``L`` (0.0 disables it). Default: 0.5.
        halo_kernel_size: Odd spatial neighborhood size for the local GT
            min/max envelope. Default: 3.
        halo_margin: Small tolerance beyond the local GT min/max envelope before
            ringing penalty activates. Default: 0.005.
        eps: Charbonnier numerical stability constant. Default: 1e-12.
        verbose_logging: If True, return individual component losses as a dict.
            Default: False.
    """

    def __init__(
        self,
        loss_weight: float,
        levels: int = 3,
        pixel_weight: float = 0.5,
        base_weight: float = 8.0,
        detail_weight: float = 3.5,
        chroma_weight: float = 2.0,
        halo_weight: float = 0.5,
        halo_kernel_size: int = 3,
        halo_margin: float = 0.005,
        eps: float = 1e-12,
        verbose_logging: bool = False,
    ) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}")
        if halo_kernel_size < 1 or halo_kernel_size % 2 == 0:
            raise ValueError(
                f"halo_kernel_size must be a positive odd integer, got {halo_kernel_size}"
            )
        if halo_margin < 0:
            raise ValueError(f"halo_margin must be >= 0, got {halo_margin}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if (
            pixel_weight < 0
            or base_weight < 0
            or detail_weight < 0
            or chroma_weight < 0
            or halo_weight < 0
        ):
            raise ValueError("OklabWaveletLoss component weights must be >= 0")

        self.loss_weight = loss_weight
        self.levels = levels
        self.pixel_weight = pixel_weight
        self.base_weight = base_weight
        self.detail_weight = detail_weight
        self.chroma_weight = chroma_weight
        self.halo_weight = halo_weight
        self.halo_kernel_size = halo_kernel_size
        self.halo_margin = halo_margin
        self.eps = eps
        self._sqrt_eps = math.sqrt(eps)
        # C^1 linear toe below cbrt_thresh (analogous to CIELAB's 0.008856 toe)
        # caps the cube-root derivative at ~33.3 instead of spiking to >3000 on
        # near-black pixels.
        self.cbrt_thresh = 1e-3
        self._cbrt_slope = (1.0 / 3.0) * (self.cbrt_thresh ** (-2.0 / 3.0))
        self._cbrt_offset = (2.0 / 3.0) * (self.cbrt_thresh ** (1.0 / 3.0))
        self.verbose_logging = verbose_logging

        # Björn Ottosson sRGB (linear) -> LMS and LMS^(1/3) -> Oklab matrices.
        self.rgb_to_lms = nn.Buffer(
            torch.tensor(
                [
                    [0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005],
                ],
                dtype=torch.float32,
            )
        )
        self.lms_to_oklab = nn.Buffer(
            torch.tensor(
                [
                    [0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660],
                ],
                dtype=torch.float32,
            )
        )
        self.channel_scale = nn.Buffer(
            torch.tensor([1.0, chroma_weight, chroma_weight], dtype=torch.float32).view(
                1, 3, 1, 1
            )
        )

        # Shift-invariant 2x2 undecimated Haar filters: LL, LH, HL, HH. LL is a
        # plain 2x2 mean (DC gain 1): with the orthonormal 0.5 scaling it had
        # gain 2 per level in the undecimated transform, which made the base
        # term (and every coarser detail band) grow as 2**level.
        haar = torch.tensor(
            [
                [[0.25, 0.25], [0.25, 0.25]],  # LL
                [[0.5, 0.5], [-0.5, -0.5]],  # LH
                [[0.5, -0.5], [0.5, -0.5]],  # HL
                [[0.5, -0.5], [-0.5, 0.5]],  # HH
            ],
            dtype=torch.float32,
        ).unsqueeze(1)
        self.haar_filters = nn.Buffer(haar)

    def _srgb_to_oklab(self, rgb: Tensor) -> Tensor:
        # sRGB -> linear RGB. The toe is linear, so it simply continues below 0:
        # generator output isn't clamped, and clamping it here would leave dark
        # undershoot without any gradient. The pow branch only ever sees values
        # above the threshold, so the backward stays NaN-free.
        lin = torch.where(
            rgb <= 0.04045,
            rgb / 12.92,
            torch.pow((rgb.clamp_min(0.04045) + 0.055) / 1.055, 2.4),
        )
        lms = torch.einsum("ij,bjhw->bihw", self.rgb_to_lms, lin)
        # C^1 smooth cube-root with linear toe below cbrt_thresh: exact Oklab
        # above threshold and bounded slope on dark/black pixels. The toe also
        # continues linearly below 0 (negative LMS only comes from negative RGB).
        lms_c = torch.where(
            lms > self.cbrt_thresh,
            torch.pow(lms.clamp_min(self.cbrt_thresh), 1.0 / 3.0),
            self._cbrt_slope * lms + self._cbrt_offset,
        )
        return torch.einsum("ij,bjhw->bihw", self.lms_to_oklab, lms_c)

    def _charbonnier(self, diff: Tensor) -> Tensor:
        return (torch.sqrt(diff.square() + self.eps) - self._sqrt_eps).mean()

    def _swt_step(self, x: Tensor, dilation: int) -> tuple[Tensor, Tensor]:
        b, c, h, w = x.shape
        x_flat = x.reshape(b * c, 1, h, w)
        x_pad = F.pad(x_flat, (0, dilation, 0, dilation), mode="replicate")
        sub = F.conv2d(x_pad, self.haar_filters, dilation=dilation)
        sub = sub.reshape(b, c, 4, h, w)
        ll = sub[:, :, 0]
        hf = sub[:, :, 1:].reshape(b, 3 * c, h, w)
        return ll, hf

    def _halo_penalty(self, pred_l: Tensor, gt_l: Tensor) -> Tensor:
        pad = self.halo_kernel_size // 2
        gt_pad = F.pad(gt_l, (pad, pad, pad, pad), mode="replicate")
        l_max = F.max_pool2d(gt_pad, self.halo_kernel_size, stride=1)
        l_min = -F.max_pool2d(-gt_pad, self.halo_kernel_size, stride=1)
        over = F.relu(pred_l - l_max - self.halo_margin)
        under = F.relu(l_min - pred_l - self.halo_margin)
        return (over + under).mean()

    def forward(self, pred: Tensor, gt: Tensor) -> Tensor | dict[str, Tensor]:
        if pred.shape[1] != 3 or gt.shape[1] != 3:
            raise ValueError(
                f"OklabWaveletLoss expects 3-channel RGB tensors, got "
                f"pred={tuple(pred.shape)} and gt={tuple(gt.shape)}"
            )
        with torch.autocast(pred.device.type, enabled=False):
            pred_lab = self._srgb_to_oklab(pred.float())
            with torch.no_grad():
                gt_lab = self._srgb_to_oklab(gt.detach().float())

            # Scale chroma channels for balanced perceptual gradient.
            diff_lab = (pred_lab - gt_lab) * self.channel_scale

            losses: dict[str, Tensor] = {}
            total = pred_lab.new_zeros(())

            if self.pixel_weight > 0:
                l_pix = self.pixel_weight * self._charbonnier(diff_lab)
                if self.verbose_logging:
                    losses["pixel"] = l_pix
                else:
                    total = total + l_pix

            # Multi-level à-trous undecimated Haar SWT on the linear residual.
            if self.detail_weight > 0 or self.base_weight > 0:
                ll = diff_lab
                detail_sum = pred_lab.new_zeros(())
                for lvl in range(self.levels):
                    ll, hf = self._swt_step(ll, dilation=1 << lvl)
                    if self.detail_weight > 0:
                        detail_sum = detail_sum + (1 << lvl) * self._charbonnier(hf)

                if self.detail_weight > 0:
                    # weighted mean over the bands, weights 2**level
                    l_detail = self.detail_weight * (
                        detail_sum / ((1 << self.levels) - 1)
                    )
                    if self.verbose_logging:
                        losses["detail"] = l_detail
                    else:
                        total = total + l_detail

                if self.base_weight > 0:
                    l_base = self.base_weight * self._charbonnier(ll)
                    if self.verbose_logging:
                        losses["base"] = l_base
                    else:
                        total = total + l_base

            if self.halo_weight > 0:
                l_halo = self.halo_weight * self._halo_penalty(
                    pred_lab[:, 0:1], gt_lab[:, 0:1]
                )
                if self.verbose_logging:
                    losses["halo"] = l_halo
                else:
                    total = total + l_halo

            if self.verbose_logging:
                return losses
            return total
