import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from traiNNer.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class SpatioTemporalLoss(nn.Module):
    """Frequency-decoupled spatio-temporal consistency loss for video SR.

    Operates on 5D clip predictions ``(B, T, C, H, W)`` with ``T >= 2`` (``T >= 3``
    recommended) without requiring optical flow:

    1. Decomposes every frame with a shift-invariant 1-level undecimated Haar
       wavelet transform into structure/edge subbands ``(LL, LH, HL)`` and the
       fine diagonal micro-texture/grain subband ``(HH)``.
    2. Enforces 1st-order temporal velocity (``Δt``) and 2nd-order temporal
       acceleration/jerk (``Δ²t``, when ``T >= 3``) consistency on ``(LL, LH, HL)``.
       Smooth linear motion has ``Δ²t ≈ 0`` while 1-frame GAN shimmer/flicker
       produces large ``Δ²t`` spikes, suppressing boiling without smearing motion.
    3. Applies a 3D spatio-temporal FFT penalty on non-DC temporal frequencies
       (``ω_t != 0``) of ``(LL, LH, HL)`` when ``T >= 3`` to catch temporal
       aliasing and alternating-frame oscillation.
    4. Decouples the ``HH`` band by matching local RMS energy and temporal energy
       stability rather than exact pixels, preserving natural film grain instead
       of freezing it into a "dirty-window" artifact.

    Args:
        loss_weight: Overall weight of the loss.
        velocity_weight: Weight of 1st-order temporal difference loss on
            ``(LL, LH, HL)``. Default: 1.0.
        accel_weight: Weight of 2nd-order temporal acceleration loss on
            ``(LL, LH, HL)`` (active when ``T >= 3``). Default: 1.0.
        fft_weight: Weight of 3D spatio-temporal FFT residual loss on non-DC
            temporal frequencies (active when ``T >= 3``). Default: 0.25.
        hf_energy_weight: Weight of local RMS energy + temporal energy stability
            on the ``HH`` high-frequency subband. Default: 0.5.
        hf_kernel_size: Odd spatial kernel size for local ``HH`` RMS energy.
            Default: 7.
        eps: Charbonnier numerical stability constant. Default: 1e-12.
        verbose_logging: If True, return individual component losses as a dict.
            Default: False.
    """

    is_temporal: bool = True

    def __init__(
        self,
        loss_weight: float,
        velocity_weight: float = 1.0,
        accel_weight: float = 1.0,
        fft_weight: float = 0.25,
        hf_energy_weight: float = 0.5,
        hf_kernel_size: int = 7,
        eps: float = 1e-12,
        verbose_logging: bool = False,
    ) -> None:
        super().__init__()
        if hf_kernel_size < 1 or hf_kernel_size % 2 == 0:
            raise ValueError(
                f"hf_kernel_size must be a positive odd integer, got {hf_kernel_size}"
            )
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if (
            velocity_weight < 0
            or accel_weight < 0
            or fft_weight < 0
            or hf_energy_weight < 0
        ):
            raise ValueError("SpatioTemporalLoss component weights must be >= 0")

        self.loss_weight = loss_weight
        self.velocity_weight = velocity_weight
        self.accel_weight = accel_weight
        self.fft_weight = fft_weight
        self.hf_energy_weight = hf_energy_weight
        self.hf_kernel_size = hf_kernel_size
        self.eps = eps
        self._sqrt_eps = math.sqrt(eps)
        self.energy_eps = 1e-8
        self.verbose_logging = verbose_logging

        # Shift-invariant 2x2 undecimated Haar wavelet filters: LL, LH, HL, HH.
        haar = (
            torch.tensor(
                [
                    [[1.0, 1.0], [1.0, 1.0]],  # LL: coarse structure
                    [[1.0, 1.0], [-1.0, -1.0]],  # LH: horizontal edges
                    [[1.0, -1.0], [1.0, -1.0]],  # HL: vertical edges
                    [[1.0, -1.0], [-1.0, 1.0]],  # HH: diagonal micro-texture / grain
                ],
                dtype=torch.float32,
            ).unsqueeze(1)
            * 0.5
        )
        self.haar_filters = nn.Buffer(haar)

    def _charbonnier(self, diff: Tensor) -> Tensor:
        return (torch.sqrt(diff.square() + self.eps) - self._sqrt_eps).mean()

    def _swt_decompose(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Apply shift-invariant 1-level Haar SWT to a 5D clip ``(B, T, C, H, W)``.

        Returns:
            struct: ``(B, T, 3*C, H, W)`` containing ``(LL, LH, HL)``.
            hh: ``(B, T, C, H, W)`` containing the ``HH`` micro-texture band.
        """
        b, t, c, h, w = x.shape
        x_flat = x.reshape(b * t * c, 1, h, w)
        x_pad = F.pad(x_flat, (0, 1, 0, 1), mode="replicate")
        subbands = F.conv2d(x_pad, self.haar_filters)  # (B*T*C, 4, H, W)
        subbands = subbands.reshape(b, t, c, 4, h, w)
        struct = subbands[:, :, :, :3].reshape(b, t, 3 * c, h, w)
        hh = subbands[:, :, :, 3]
        return struct, hh

    def _local_rms(self, x: Tensor) -> Tensor:
        b, t, c, h, w = x.shape
        x_sq = x.reshape(b * t, c, h, w).square()
        pad = self.hf_kernel_size // 2
        if pad > 0:
            x_sq = F.pad(x_sq, (pad, pad, pad, pad), mode="replicate")
        local_var = F.avg_pool2d(x_sq, kernel_size=self.hf_kernel_size, stride=1)
        return torch.sqrt(local_var + self.energy_eps).reshape(b, t, c, h, w)

    def forward(self, pred: Tensor, target: Tensor) -> Tensor | dict[str, Tensor]:
        if pred.ndim != 5 or target.ndim != 5:
            raise ValueError(
                "SpatioTemporalLoss expects 5D tensors of shape (B, T, C, H, W), "
                f"got pred={tuple(pred.shape)} and target={tuple(target.shape)}. "
                "For PairedVideoDataset, set `temporal_window: 3` (or >= 2) in "
                "datasets.train."
            )
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target shapes must match, got {tuple(pred.shape)} vs "
                f"{tuple(target.shape)}"
            )
        num_frames = pred.shape[1]
        if num_frames < 2:
            raise ValueError(
                f"SpatioTemporalLoss requires at least 2 frames (T >= 2), got T={num_frames}"
            )

        with torch.autocast(pred.device.type, enabled=False):
            pred_f = pred.float()
            target_f = target.detach().float()

            struct_p, hh_p = self._swt_decompose(pred_f)
            with torch.no_grad():
                struct_t, hh_t = self._swt_decompose(target_f)

            losses: dict[str, Tensor] = {}
            total = pred_f.new_zeros(())

            # 1. 1st-order temporal velocity consistency on (LL, LH, HL).
            if self.velocity_weight > 0:
                d1_p = struct_p[:, 1:] - struct_p[:, :-1]
                d1_t = struct_t[:, 1:] - struct_t[:, :-1]
                l_vel = self.velocity_weight * self._charbonnier(d1_p - d1_t)
                if self.verbose_logging:
                    losses["vel"] = l_vel
                else:
                    total = total + l_vel

            # 2. 2nd-order temporal acceleration/jerk consistency (flicker killer).
            if self.accel_weight > 0 and num_frames >= 3:
                d2_p = struct_p[:, 2:] - 2.0 * struct_p[:, 1:-1] + struct_p[:, :-2]
                d2_t = struct_t[:, 2:] - 2.0 * struct_t[:, 1:-1] + struct_t[:, :-2]
                l_accel = self.accel_weight * self._charbonnier(d2_p - d2_t)
                if self.verbose_logging:
                    losses["accel"] = l_accel
                else:
                    total = total + l_accel

            # 3. 3D spatio-temporal FFT residual on non-DC temporal frequencies.
            if self.fft_weight > 0 and num_frames >= 3:
                diff_struct = struct_p - struct_t
                fft_diff = torch.fft.rfftn(diff_struct, dim=(1, 3, 4), norm="ortho")
                fft_temp = fft_diff[:, 1:]  # exclude temporal DC (ω_t = 0)
                mag_res = (
                    torch.sqrt(
                        fft_temp.real.square() + fft_temp.imag.square() + self.eps
                    )
                    - self._sqrt_eps
                ).mean()
                l_fft = self.fft_weight * mag_res
                if self.verbose_logging:
                    losses["fft3d"] = l_fft
                else:
                    total = total + l_fft

            # 4. High-frequency HH grain/texture energy & temporal energy stability.
            if self.hf_energy_weight > 0:
                e_p = self._local_rms(hh_p)
                with torch.no_grad():
                    e_t = self._local_rms(hh_t)
                l_hf_spatial = self._charbonnier(e_p - e_t)
                de_p = e_p[:, 1:] - e_p[:, :-1]
                de_t = e_t[:, 1:] - e_t[:, :-1]
                l_hf_temp = self._charbonnier(de_p - de_t)
                l_hf = self.hf_energy_weight * 0.5 * (l_hf_spatial + l_hf_temp)
                if self.verbose_logging:
                    losses["hf_energy"] = l_hf
                else:
                    total = total + l_hf

            if self.verbose_logging:
                return losses
            return total
