"""FlashRelay: dual-origin bifocal super-resolution Transformer with contour reconstruction.

RGB input (B, 3, H, W) produces (B, 3, 2*H, 2*W) for scale=2. The model packs 2x2
input neighborhoods into two half-resolution PixelUnshuffle-2 (PU2) streams at origins
(0, 0) and (1, 1), combines W8+W32 bifocal attention with stationary 2D Fourier bias,
adds nine tile-routed Flash-IET blocks and one regional Flash-ATD block, refines the
joint synthesis state through two serial refinement blocks, and decodes directly on the
native image lattice with an affine-locked luminance and chroma-anchored transport head.

Model geometry:
    Width           128 channels (4 heads: d_qk=24 + 8 Fourier dims, d_v=32; FFN 128)
    Trunk (G0-G4)   33 blocks across 5 groups: depths (7, 6, 7, 6, 7)
    Synthesis (G5)  13 blocks with a 3-tap residual readout
    Refinement      2 serial BifocalBlocks on the joint synthesis state
    Reconstruction  Single native-lattice ContourHead (direct affine-locked luma +
                    signed opponent-chroma transport anchored to local input color)
    Total           48 active blocks (8,527,745 raw trainable / 8,512,385 folded params)

Training and export:
    Low-fan-in structural weights (3x3 depthwise convs, far Fourier amplitudes, and
    stem_full) use SlowGain x4 reparameterization during training (exact identity at
    step 0), paired with smooth strictly positive (0.1, 2.5) gain bounds and Schatten-8
    spectral caps. Before inference or export, call `prepare_for_export()` on a private
    eval copy to fold all SlowGain factors, gain bounds, spectral caps, and weight norms
    losslessly into plain tensors. Keep the raw unfused checkpoint for training.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
import math
from pathlib import Path
import re
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

_SDPA_OPS = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
)


def _selective_checkpoint_policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> CheckpointPolicy:
    del ctx, args, kwargs
    # Recompute SDPA forward inside backward so (Q, K_c, V_c, O, LSE) always
    # come from one numerically identical execution; saving forward O/LSE with
    # recomputed centered keys can overflow exp(S_recomp - LSE_saved) under compile.
    if op in _SDPA_OPS:
        return CheckpointPolicy.MUST_RECOMPUTE
    return CheckpointPolicy.PREFER_RECOMPUTE


_private_checkpoint_policy = _selective_checkpoint_policy


def _run_selective_ckpt(fn: Any, *args: Any, policy: Any = _selective_checkpoint_policy) -> Any:
    first = args[0]
    ctx_mgr: Any = nullcontext()
    if not torch.compiler.is_compiling() and torch.is_autocast_enabled(first.device.type):
        ctx_mgr = torch.autocast(
            first.device.type,
            dtype=torch.get_autocast_dtype(first.device.type),
            cache_enabled=False,
        )
    with ctx_mgr:
        return checkpoint(
            fn,
            *args,
            use_reentrant=False,
            context_fn=partial(create_selective_checkpoint_contexts, policy),
        )


def _load_cuda_accel() -> Any:
    """Import optional `traiNNer.ops.flashrelay_accel` if installed alongside FlashRelay."""
    try:
        from traiNNer.ops import flashrelay_accel

        return flashrelay_accel
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    if (here / "traiNNer" / "ops" / "flashrelay_accel.py").is_file():
        here_str = str(here)
        if here_str not in sys.path:
            sys.path.insert(0, here_str)
        try:
            from traiNNer.ops import flashrelay_accel

            return flashrelay_accel
        except Exception:
            pass
    return None


_CUDA_ACCEL: Any = _load_cuda_accel()


def prewarm_device_tables(device: torch.device, max_th: int = 8, max_tw: int = 8) -> None:
    """Pre-populate static coordinate/offset tables on CUDA before CUDA Graph capture."""
    if _CUDA_ACCEL is not None and _CUDA_ACCEL.ensure_loaded(allow_jit=True):
        _CUDA_ACCEL.prewarm_device_tables(device, _SEED_OFFSETS, max_th=max_th, max_tw=max_tw)

_RGB_MEAN = (0.4488, 0.4371, 0.4040)
_AMP_BOUND = 2.0
_SQRT_2 = math.sqrt(2.0)
_SQRT_7_8 = math.sqrt(7.0 / 8.0)
_SQRT_1_8 = math.sqrt(1.0 / 8.0)
_SLOW_GAIN = 4.0
_DEFAULT_GAIN_SPAN = 1.5
_RESIDUAL_SPECTRAL_CAP = 2.0
_TAIL_SPECTRAL_CAP = 4.0
_GAIN_LO = 0.1
_GAIN_HI = 2.5
_GAIN_SPAN = _GAIN_HI - _GAIN_LO
_GAIN_INV_SLOPE = 1.0 / 0.5625
_GAIN_BIAS = math.log(0.6)
_CHART_SPECTRAL_CAP = 8.0
_ATD_GATE_BOUND = 3.0
_ATD_TAU_MAX = 16.0
_ATD_TAU_INIT = math.log(4.0 / (_ATD_TAU_MAX - 4.0))
_TAIL_LINEAR_BLEND = 0.25
_SMOOTH_Q_SPECS: dict[tuple[int, int], int] = {(1, 2): 0}

# Trunk groups G0-G4: per-block (n_near, near_shift, far_shift); 33 blocks total.
_TRUNK_SPECS: tuple[tuple[tuple[int, int, bool], ...], ...] = (
    ((4, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False), (2, 0, True)),
    ((2, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False)),
    ((2, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False), (2, 0, True)),
    ((2, 0, False), (2, 4, True), (2, 0, False), (2, 4, False), (2, 0, True), (2, 4, False)),
    ((2, 0, False), (2, 4, True), (1, 0, False), (1, 0, True), (2, 4, False), (1, 0, True), (2, 4, False)),
)
_TRUNK_MID_CONV = {0, 2}
_TRUNK_IET_ROLES: dict[int, dict[int, str]] = {
    2: {2: "seed", 3: "reuse", 5: "explore"},
    4: {4: "seed", 6: "explore"},
}

# Synthesis stage G5: 13 blocks with residual taps at indices 3, 7, 11, and 12.
_G5_SPEC: tuple[tuple[int, int, bool], ...] = (
    (2, 0, False), (2, 4, False), (1, 0, True), (1, 4, False),
    (2, 0, False), (2, 4, False), (1, 0, True), (1, 4, False),
    (2, 0, False), (2, 4, False), (2, 0, True), (1, 4, False),
    (2, 0, False),
)
_G5_IET_ROLES: dict[int, str] = {0: "seed", 1: "reuse", 4: "explore", 5: "reuse"}

# Fixed 16-neighbor seed pool for Flash-IET (8 immediate + 8 dilated tile probes).
_SEED_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
    (-2, 0),  (2, 0),  (0, -2), (0, 2),
    (-3, -3), (-3, 3), (3, -3), (3, 3),
)
_SEED_LOC_LAMBDA = 0.12
_EXPLORE_LOC_LAMBDA = 0.04


# ---------------------------------------------------------------------------
# 1. Input Padding and Dual-Origin Grid Packing
# ---------------------------------------------------------------------------


def _mirror_pad_bhwc(x: Tensor, top: int, bottom: int, left: int, right: int) -> Tensor:
    """Deterministic NHWC reflection padding."""
    h, w = x.shape[1], x.shape[2]
    if top > 0 or bottom > 0:
        parts: list[Tensor] = []
        if top > 0:
            parts.append(x[:, 1 : top + 1, :, :].flip(1) if h > top else x[:, :1, :, :].expand(-1, top, -1, -1))
        parts.append(x)
        if bottom > 0:
            parts.append(
                x[:, h - 1 - bottom : h - 1, :, :].flip(1)
                if h > bottom
                else x[:, -1:, :, :].expand(-1, bottom, -1, -1)
            )
        x = torch.cat(parts, dim=1)
    if left > 0 or right > 0:
        parts = []
        if left > 0:
            parts.append(x[:, :, 1 : left + 1, :].flip(2) if w > left else x[:, :, :1, :].expand(-1, -1, left, -1))
        parts.append(x)
        if right > 0:
            parts.append(
                x[:, :, w - 1 - right : w - 1, :].flip(2)
                if w > right
                else x[:, :, -1:, :].expand(-1, -1, right, -1)
            )
        x = torch.cat(parts, dim=2)
    return x


def _window_pad(size: int, ws: int, shift: int) -> tuple[int, int]:
    """Symmetric shift and tail padding so a spatial axis divides evenly by `ws`."""
    if shift == 0:
        return 0, (-size) % ws
    total = ((size + shift + ws - 1) // ws) * ws
    return shift, total - size - shift


def _pack_origin11_nchw(lr_nchw: Tensor) -> Tensor:
    """Shift an LR map by (+1, +1) with 1-px border reflection, then PixelUnshuffle(2)."""
    h, w = lr_nchw.shape[-2:]
    mode = "reflect" if (h > 1 and w > 1) else "replicate"
    shifted = F.pad(lr_nchw, (0, 1, 0, 1), mode=mode)[:, :, 1:, 1:]
    return F.pixel_unshuffle(shifted, 2)


def _unpack_origin11_fill(s_nchw: Tensor, fallback_lr: Tensor) -> Tensor:
    """Unpack origin-(1,1) tokens onto LR [1:, 1:], filling top row and left col from `fallback_lr`."""
    raw = F.pixel_shuffle(s_nchw, 2)
    h, w = raw.shape[-2:]
    top = fallback_lr[:, :, :1, :]
    body = torch.cat((fallback_lr[:, :, 1:, :1], raw[:, :, : h - 1, : w - 1]), dim=3)
    return torch.cat((top, body), dim=2)


def _unpack_origin11_zero(s_nchw: Tensor) -> Tensor:
    """Unpack origin-(1,1) tokens onto LR [1:, 1:], zero-padded on top row and left col."""
    raw = F.pixel_shuffle(s_nchw, 2)
    h, w = raw.shape[-2:]
    return F.pad(raw[:, :, : h - 1, : w - 1], (1, 0, 1, 0), mode="constant", value=0.0)


# ---------------------------------------------------------------------------
# 2. Normalization, Relative Fourier Bias, and Spatial-Gated FFN
# ---------------------------------------------------------------------------


def _ln_noaffine_fp32(x: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x.float(), (x.shape[-1],), None, None, 1e-5)


def _rms_cond_nhwc(x: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + a * mean(x^2)) in FP32 (NHWC)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=-1, keepdim=True)
        if alpha is not None:
            m2 = m2 * alpha.to(device=xf.device, dtype=torch.float32)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _rms_cond_nchw(x: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + a * mean(x^2)) in FP32 (NCHW)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=1, keepdim=True)
        if alpha is not None:
            m2 = m2 * alpha.to(device=xf.device, dtype=torch.float32)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _qk_bound_norm(qkvg: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Per-token, per-head bounded Q/K content normalization before Fourier concat and IET routing."""
    qk = qkvg[..., :192]
    vg = qkvg[..., 192:]
    with torch.amp.autocast(device_type=qkvg.device.type, enabled=False):
        qkf = qk.float().view(*qk.shape[:-1], 8, 24)
        m2 = qkf.square().mean(dim=-1, keepdim=True)
        if alpha is not None:
            a = alpha.to(device=qkf.device, dtype=torch.float32)
            inv = torch.sqrt(1.0 + a) * torch.rsqrt(1.0 + a * m2)
        else:
            inv = _SQRT_2 * torch.rsqrt(1.0 + m2)
        qk_hat = (qkf * inv).reshape_as(qk).to(qkvg.dtype)
    return torch.cat((qk_hat, vg), dim=-1)


def _pos_bound_gain(g: Tensor, hi: Tensor | None = None) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, hi) with exact f(1)=1, f'(1)=1."""
    if hi is None:
        return _GAIN_LO + _GAIN_SPAN * torch.sigmoid((g - 1.0) * _GAIN_INV_SLOPE + _GAIN_BIAS)
    hi_f = hi.to(device=g.device, dtype=torch.float32)
    span = hi_f - _GAIN_LO
    p = (1.0 - _GAIN_LO) / span
    bias = torch.log(p / (1.0 - p))
    inv_slope = 1.0 / (span * p * (1.0 - p))
    return _GAIN_LO + span * torch.sigmoid((g - 1.0) * inv_slope + bias)


def _pos_bound_gain_inv(w_eff: Tensor, hi: float = _GAIN_HI) -> Tensor:
    """Exact closed-form inverse of `_pos_bound_gain` for `w_eff` in `(0.1, hi)`."""
    span = float(hi) - _GAIN_LO
    p = (1.0 - _GAIN_LO) / span
    bias = math.log(p / (1.0 - p))
    slope = span * p * (1.0 - p)
    u = ((w_eff.float() - _GAIN_LO) / span).clamp(1e-6, 1.0 - 1e-6)
    return 1.0 + slope * (torch.logit(u) - bias)


def _tail_act(x: Tensor, linear_blend: float | Tensor) -> Tensor:
    if isinstance(linear_blend, Tensor):
        lb = linear_blend.to(device=x.device, dtype=x.dtype)
        return (1.0 - lb) * F.gelu(x) + lb * x
    if linear_blend == 0.0:
        return F.gelu(x)
    return (1.0 - linear_blend) * F.gelu(x) + linear_blend * x


def _apply_smooth_q_w32(
    qkvg: Tensor,
    y: Tensor,
    gate_lin: nn.Linear,
    head_idx: int,
    gate_scale: Tensor | None = None,
) -> Tensor:
    """Blend one non-shifted W32 head's queries with its mirror-padded 32x32 window mean."""
    bsz, h, w, _ = qkvg.shape
    c0 = head_idx * 24
    c1 = c0 + 24
    q_h = qkvg[..., c0:c1]
    pb = (-h) % 32
    pr = (-w) % 32
    q_pad = _mirror_pad_bhwc(q_h, 0, pb, 0, pr) if (pb or pr) else q_h
    hp, wp = q_pad.shape[1], q_pad.shape[2]
    nh, nw = hp // 32, wp // 32
    with torch.amp.autocast(device_type=qkvg.device.type, enabled=False):
        q_bar = q_pad.float().view(bsz, nh, 32, nw, 32, 24).mean(dim=(2, 4))
        q_bar_full = (
            q_bar.unsqueeze(2)
            .unsqueeze(4)
            .expand(bsz, nh, 32, nw, 32, 24)
            .reshape(bsz, hp, wp, 24)[:, :h, :w, :]
        )
        lam = torch.sigmoid(
            F.linear(
                y.float(),
                gate_lin.weight.float(),
                gate_lin.bias.float() if gate_lin.bias is not None else None,
            )
        )
        if gate_scale is not None:
            lam = lam * gate_scale.to(device=lam.device, dtype=torch.float32)
        q_new = ((1.0 - lam) * q_h.float() + lam * q_bar_full).to(qkvg.dtype)
    return torch.cat((qkvg[..., :c0], q_new, qkvg[..., c1:]), dim=-1)


def _schatten8_conv_norm(w: Tensor) -> Tensor:
    """Overflow-proof Schatten-8 operator norm upper bound U(W) = sqrt(kh*kw) * ||W||_{S8}."""
    wf = w.float()
    k = math.sqrt(float(wf.shape[2] * wf.shape[3]))
    mat = wf.reshape(wf.shape[0], -1)
    scale = mat.abs().amax().clamp_min(1e-12)
    ms = mat / scale
    gram = ms @ ms.t()
    g2 = gram @ gram
    return (k * scale) * g2.square().sum().clamp_min(1e-30).pow(0.125)


def _schatten8_linear_norm(w: Tensor) -> Tensor:
    """Overflow-proof Schatten-8 norm ||W||_{S8} for 2D linear weights."""
    wf = w.float()
    scale = wf.abs().amax().clamp_min(1e-12)
    ms = wf / scale
    gram = (ms.t() @ ms) if ms.shape[0] > ms.shape[1] else (ms @ ms.t())
    g2 = gram @ gram
    return scale * g2.square().sum().clamp_min(1e-30).pow(0.125)


def _spectral_bound_weight(w_raw: Tensor, rho: float | Tensor) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||Conv_W||_{2->2} <= rho (folded at export)."""
    with torch.amp.autocast(device_type=w_raw.device.type, enabled=False):
        wf = w_raw.float()
        u = _schatten8_conv_norm(wf)
        rho_f = rho.to(device=wf.device, dtype=torch.float32) if isinstance(rho, Tensor) else float(rho)
        r = u / rho_f
        m = torch.maximum(torch.ones_like(r), r)
        denom = m * ((1.0 / m).pow(8) + (r / m).pow(8)).pow(0.125)
        w_eff = wf / denom
    return w_eff.to(w_raw.dtype)


def _spectral_bound_linear_weight(w_raw: Tensor, rho: float | Tensor) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||W||_2 <= rho for 2D linear weights."""
    with torch.amp.autocast(device_type=w_raw.device.type, enabled=False):
        wf = w_raw.float()
        u = _schatten8_linear_norm(wf)
        rho_f = rho.to(device=wf.device, dtype=torch.float32) if isinstance(rho, Tensor) else float(rho)
        r = u / rho_f
        m = torch.maximum(torch.ones_like(r), r)
        denom = m * ((1.0 / m).pow(8) + (r / m).pow(8)).pow(0.125)
        w_eff = wf / denom
    return w_eff.to(w_raw.dtype)


def _spectral_bound_weight_inv(w_eff: Tensor, rho: float) -> Tensor:
    """Exact closed-form inverse of `_spectral_bound_weight` for `U(w_eff) < rho`."""
    wf = w_eff.float()
    u = _schatten8_conv_norm(wf)
    r = (u / float(rho)).clamp(0.0, 0.999)
    return (wf / (1.0 - r.pow(8)).clamp_min(1e-12).pow(0.125)).to(w_eff.dtype)


def _spectral_bound_linear_weight_inv(w_eff: Tensor, rho: float) -> Tensor:
    """Exact closed-form inverse of `_spectral_bound_linear_weight` for `U(w_eff) < rho`."""
    wf = w_eff.float()
    u = _schatten8_linear_norm(wf)
    r = (u / float(rho)).clamp(0.0, 0.999)
    return (wf / (1.0 - r.pow(8)).clamp_min(1e-12).pow(0.125)).to(w_eff.dtype)


class LayerNorm32(nn.LayerNorm):
    """Channel LayerNorm computed in FP32 and returned in the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__(dim, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                self.weight.float() if self.weight is not None else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class StationaryFourierPos2D(nn.Module):
    """Stationary 2D relative Fourier bias factorized into 8 query/key lanes."""

    def __init__(
        self,
        heads: int,
        wh: int,
        ww: int,
        rank: int = 8,
        content: int = 24,
        init_low_amp: float = 0.42,
    ) -> None:
        super().__init__()
        if rank != 8:
            raise ValueError(f"Expected Fourier rank 8, got {rank}")
        self.heads = heads
        self.wh = wh
        self.ww = ww
        self.rank = rank
        self.content = content

        wy = math.pi / max(wh, 2)
        wx = math.pi / max(ww, 2)
        diag = math.pi / 8.0
        freq = torch.zeros(heads, 4, 2)
        init_cos = torch.zeros(heads, 4)
        for h in range(heads):
            rot = (h - 0.5 * (heads - 1)) * (math.pi / (6.0 * max(heads, 2)))
            cr, sr = math.cos(rot), math.sin(rot)
            freq[h, 0, 0], freq[h, 0, 1] = wy * cr, wx * sr
            freq[h, 1, 0], freq[h, 1, 1] = -wy * sr, wx * cr
            freq[h, 2, 0], freq[h, 2, 1] = diag * (cr - sr), diag * (sr + cr)
            freq[h, 3, 0], freq[h, 3, 1] = diag * (cr + sr), diag * (sr - cr)
            init_cos[h, :2] = init_low_amp
            init_cos[h, 2:] = 0.20 * init_low_amp

        self.frequency = nn.Parameter(freq)
        self.amplitude_cos = nn.Parameter(init_cos)
        self.amplitude_sin = nn.Parameter(torch.zeros(heads, 4))

    def _eval(self, q_coords: Tensor, k_coords: Tensor) -> tuple[Tensor, Tensor]:
        device = self.frequency.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            freq = self.frequency.float()
            a = (_AMP_BOUND * torch.tanh(self.amplitude_cos.float() / _AMP_BOUND))[:, None, :]
            b = (_AMP_BOUND * torch.tanh(self.amplitude_sin.float() / _AMP_BOUND))[:, None, :]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk

    def factors_rect(self, wh: int | None = None, ww: int | None = None) -> tuple[Tensor, Tensor]:
        gh = self.wh if wh is None else wh
        gw = self.ww if ww is None else ww
        dev = self.frequency.device
        gy = torch.arange(gh, device=dev, dtype=torch.float32) - (gh - 1) * 0.5
        gx = torch.arange(gw, device=dev, dtype=torch.float32) - (gw - 1) * 0.5
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        coords = torch.stack((yy, xx), dim=-1).reshape(-1, 2)
        return self._eval(coords, coords)


class SpatialGatedFFN(nn.Module):
    """Spatial-gated feed-forward network with FP32 inner gate normalization and DW3x3."""

    def __init__(self, dim: int = 128, ffn_dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.fc1 = nn.Linear(dim, 2 * ffn_dim)
        self.norm_g = LayerNorm32(ffn_dim)
        self.dw = nn.Conv2d(ffn_dim, ffn_dim, 3, padding=1, groups=ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        a, g = F.gelu(self.fc1(x)).split((self.ffn_dim, self.ffn_dim), dim=-1)
        gn = self.norm_g(g).permute(0, 3, 1, 2)
        g = self.dw(gn).permute(0, 2, 3, 1)
        return self.fc2(a * g)


# ---------------------------------------------------------------------------
# 3. Bifocal Attention Block (W8 Near + W32 Far)
# ---------------------------------------------------------------------------


class BifocalBlock(nn.Module):
    """Split-head attention block combining W8 near heads and W32 (or Flash-IET) far heads."""

    def __init__(
        self,
        dim: int = 128,
        ffn_dim: int = 128,
        n_near: int = 2,
        near_shift: int = 0,
        far_shift: bool = False,
        far_window: int = 32,
        qk_norm: bool = False,
        bounded_wn: bool = False,
        pos_bound: bool = False,
        smooth_q_far_head: int | None = None,
    ) -> None:
        super().__init__()
        if dim != 128 or n_near not in (1, 2, 4):
            raise ValueError(f"Unsupported BifocalBlock geometry dim={dim}, n_near={n_near}")
        self.dim = dim
        self.n_near = n_near
        self.n_far = 4 - n_near
        self.qk_dim = 24
        self.v_dim = 32
        self.near_shift = near_shift
        self.far_shift = far_shift
        self.scale = 1.0 / math.sqrt(self.qk_dim)
        self.qk_norm = bool(qk_norm)
        self.bounded_wn = bool(bounded_wn)
        self.pos_bound = bool(pos_bound)
        self.wn_span = float(_DEFAULT_GAIN_SPAN)
        if smooth_q_far_head is not None:
            sqh = int(smooth_q_far_head)
            if self.n_far <= 0 or self.far_shift or not (0 <= sqh < self.n_far):
                raise ValueError(
                    f"smooth_q_far_head={sqh} requires non-shifted far heads (n_far={self.n_far}, far_shift={self.far_shift})"
                )
            self.smooth_q_far_head: int | None = sqh
            self.smooth_q_gate: nn.Linear | None = nn.Linear(dim, 1)
        else:
            self.smooth_q_far_head = None
            self.smooth_q_gate = None

        self.norm1 = LayerNorm32(dim)
        self.qkvg = nn.Linear(dim, 448)
        self.wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(320))
        self.proj = nn.Linear(dim, dim)

        self.near_pos = StationaryFourierPos2D(n_near, 8, 8, rank=8, content=24, init_low_amp=0.42)
        if self.n_far > 0:
            self.far_pos: StationaryFourierPos2D | None = StationaryFourierPos2D(
                self.n_far, far_window, far_window, rank=8, content=24, init_low_amp=0.08
            )
        else:
            self.far_pos = None

        self.norm2 = LayerNorm32(dim)
        self.ffn = SpatialGatedFFN(dim, ffn_dim)

    def effective_wn_gain(self) -> Tensor | None:
        if self.wn_gain is None:
            return None
        g = self.wn_gain.float()
        if self.bounded_wn:
            if self.pos_bound:
                return _pos_bound_gain(g, getattr(self, "_bridge_wn_hi", None))
            span = float(self.wn_span)
            return 1.0 + span * torch.tanh((g - 1.0) / span)
        wn_scale = float(getattr(self, "wn_scale", 1.0))
        return g * wn_scale if wn_scale != 1.0 else g

    def _project_qkvg(self, y: Tensor) -> Tensor:
        if self.wn_gain is None:
            qkvg = self.qkvg(y)
        else:
            w = self.qkvg.weight
            wf = w.float()
            g = self.effective_wn_gain()
            assert g is not None
            w_qk = wf[:192] * (g[:192] / torch.linalg.vector_norm(wf[:192], dim=1).clamp_min(1e-6)).unsqueeze(1)
            w_gate = wf[320:448] * (g[192:320] / torch.linalg.vector_norm(wf[320:448], dim=1).clamp_min(1e-6)).unsqueeze(1)
            w_eff = torch.cat((w_qk, wf[192:320], w_gate), dim=0).to(w.dtype)
            qkvg = F.linear(y, w_eff, self.qkvg.bias)
        return _qk_bound_norm(qkvg, getattr(self, "_bridge_qk_a", None)) if self.qk_norm else qkvg

    def attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if not self.training:
            return F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        # A shared key offset cancels in softmax. Large common K and V offsets
        # amplify roundoff in SDPA backward, even with finite outputs. Center
        # each head over its keys and restore the value mean after attention.
        dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
        k_mean = k.mean(dim=-2, keepdim=True, dtype=dtype)
        v_mean = v.mean(dim=-2, keepdim=True, dtype=dtype)
        centered = F.scaled_dot_product_attention(
            q, (k - k_mean).to(k.dtype), (v - v_mean).to(v.dtype), scale=self.scale
        )
        return (centered + v_mean).to(centered.dtype)

    def _attend_near(self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int) -> Tensor:
        bsz = q_c.shape[0]
        nn_h = self.n_near
        pt, pb = _window_pad(h, 8, self.near_shift)
        pl, pr = _window_pad(w, 8, self.near_shift)
        if pt or pb or pl or pr:
            packed = _mirror_pad_bhwc(torch.cat((q_c, k_c, v), dim=-1), pt, pb, pl, pr)
            q_c, k_c, v = packed.split((nn_h * 24, nn_h * 24, nn_h * 32), dim=-1)
        hp, wp = q_c.shape[1], q_c.shape[2]
        nh, nw = hp // 8, wp // 8
        nwin = bsz * nh * nw

        q_w = q_c.view(bsz, nh, 8, nw, 8, nn_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nn_h, 64, 24)
        k_w = k_c.view(bsz, nh, 8, nw, 8, nn_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nn_h, 64, 24)
        v_w = v.view(bsz, nh, 8, nw, 8, nn_h, 32).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nn_h, 64, 32)

        pq, pk = self.near_pos.factors_rect(8, 8)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = out.view(bsz, nh, nw, nn_h, 8, 8, 32).permute(0, 1, 4, 2, 5, 3, 6).reshape(bsz, hp, wp, nn_h * 32)
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def _attend_far(self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int) -> Tensor:
        bsz = q_c.shape[0]
        nf_h = self.n_far
        sh = 16 if self.far_shift else 0
        pt, pb = _window_pad(h, 32, sh)
        pl, pr = _window_pad(w, 32, sh)
        if pt or pb or pl or pr:
            packed = _mirror_pad_bhwc(torch.cat((q_c, k_c, v), dim=-1), pt, pb, pl, pr)
            q_c, k_c, v = packed.split((nf_h * 24, nf_h * 24, nf_h * 32), dim=-1)
        hp, wp = q_c.shape[1], q_c.shape[2]
        nh, nw = hp // 32, wp // 32
        nwin = bsz * nh * nw

        q_w = q_c.view(bsz, nh, 32, nw, 32, nf_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nf_h, 1024, 24)
        k_w = k_c.view(bsz, nh, 32, nw, 32, nf_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nf_h, 1024, 24)
        v_w = v.view(bsz, nh, 32, nw, 32, nf_h, 32).permute(0, 1, 3, 5, 2, 4, 6).reshape(nwin, nf_h, 1024, 32)

        assert self.far_pos is not None
        pq, pk = self.far_pos.factors_rect(32, 32)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = out.view(bsz, nh, nw, nf_h, 32, 32, 32).permute(0, 1, 4, 2, 5, 3, 6).reshape(bsz, hp, wp, nf_h * 32)
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[1], x.shape[2]
        y = self.norm1(x)
        qkvg = self._project_qkvg(y)
        if self.smooth_q_gate is not None and self.smooth_q_far_head is not None:
            qkvg = _apply_smooth_q_w32(
                qkvg,
                y,
                self.smooth_q_gate,
                self.n_near + self.smooth_q_far_head,
                getattr(self, "_bridge_sq_scale", None),
            )
        q_all, k_all, v_all, gate = qkvg.split((96, 96, 128, 128), dim=-1)
        if self.n_far == 0:
            o = self._attend_near(q_all, k_all, v_all, h, w)
        else:
            qn_d, qf_d = self.n_near * 24, self.n_far * 24
            vn_d, vf_d = self.n_near * 32, self.n_far * 32
            q_n, q_f = q_all.split((qn_d, qf_d), dim=-1)
            k_n, k_f = k_all.split((qn_d, qf_d), dim=-1)
            v_n, v_f = v_all.split((vn_d, vf_d), dim=-1)
            o_near = self._attend_near(q_n, k_n, v_n, h, w)
            o_far = self._attend_far(q_f, k_f, v_f, h, w)
            o = torch.cat((o_near, o_far), dim=-1)
        z = x + self.proj(o * torch.sigmoid(gate))
        return z + self.ffn(self.norm2(z))


# ---------------------------------------------------------------------------
# 4. Tile-Routed Sparse Attention (Flash-IET)
# ---------------------------------------------------------------------------


def _iet_pad_to_16(h: int, w: int) -> tuple[int, int, int, int]:
    return 0, (16 - (h % 16)) % 16, 0, (16 - (w % 16)) % 16


def _fourier_local_and_axis(
    far_pos: StationaryFourierPos2D, max_th: int, max_tw: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute intra-tile Fourier factors and per-axis tile-displacement rotation tables."""
    dev = far_pos.frequency.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        freq = far_pos.frequency.float()
        amp_bound = float(_AMP_BOUND)
        a_raw = far_pos.amplitude_cos.float()
        b_raw = far_pos.amplitude_sin.float()
        if isinstance(far_pos, GainFarFourierPos2D):
            g = float(far_pos.amp_gain)
            a_raw = a_raw * g
            b_raw = b_raw * g
        a = (amp_bound * torch.tanh(a_raw / amp_bound))[:, None, :]
        b = (amp_bound * torch.tanh(b_raw / amp_bound))[:, None, :]

        g16 = torch.arange(16, device=dev, dtype=torch.float32) - 7.5
        yy, xx = torch.meshgrid(g16, g16, indexing="ij")
        loc = torch.stack((yy, xx), dim=-1).reshape(256, 2)
        ph = torch.einsum("nd,hcd->hnc", loc, freq)
        cl, sl = ph.cos(), ph.sin()
        sc = math.sqrt(float(far_pos.content))
        pq_loc = torch.cat((a * cl + b * sl, a * sl - b * cl), dim=-1) * sc
        pk_loc = torch.cat((cl, sl), dim=-1)

        dy_vals = torch.arange(-(max_th - 1), max_th, device=dev, dtype=torch.float32) * 16.0
        dx_vals = torch.arange(-(max_tw - 1), max_tw, device=dev, dtype=torch.float32) * 16.0
        phy = dy_vals[None, :, None] * freq[:, None, :, 0]
        phx = dx_vals[None, :, None] * freq[:, None, :, 1]
        return pq_loc, pk_loc, phy.cos(), phy.sin(), phx.cos(), phx.sin()


def _rotate_pk_tiles(
    pk_loc: Tensor,
    cy: Tensor,
    sy: Tensor,
    cx: Tensor,
    sx: Tensor,
    tile_ids: Tensor,
    th: int,
    tw: int,
) -> Tensor:
    """Rotate intra-tile key Fourier factors by exact tile offset Delta = 16 * (t_k - t_q)."""
    _, nf, nt, _ = tile_ids.shape
    dev = tile_ids.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).view(1, 1, nt, 1)
    qx = (q_idx % tw).view(1, 1, nt, 1)
    dy_idx = (tile_ids // tw - qy) + (th - 1)
    dx_idx = (tile_ids % tw - qx) + (tw - 1)

    h_idx = torch.arange(nf, device=dev, dtype=torch.long).view(1, nf, 1, 1)
    cy_t, sy_t = cy[h_idx, dy_idx], sy[h_idx, dy_idx]
    cx_t, sx_t = cx[h_idx, dx_idx], sx[h_idx, dx_idx]
    rc = (cy_t * cx_t - sy_t * sx_t).unsqueeze(-2)
    rs = (sy_t * cx_t + cy_t * sx_t).unsqueeze(-2)

    c_loc = pk_loc[..., :4].view(1, nf, 1, 1, 256, 4)
    s_loc = pk_loc[..., 4:].view(1, nf, 1, 1, 256, 4)
    return torch.cat((c_loc * rc - s_loc * rs, s_loc * rc + c_loc * rs), dim=-1)


@torch.no_grad()
def _pool_tile_descriptors(q_t: Tensor, k_t: Tensor) -> tuple[Tensor, Tensor]:
    dq = q_t.float().mean(dim=3)
    dk = k_t.float().mean(dim=3)
    dq = dq / dq.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dk = dk / dk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return dq, dk


@torch.no_grad()
def _fp32_lex_key(score: Tensor, tile_id: Tensor) -> Tensor:
    """Order-preserving int64 key for exact lexicographic `(score_fp32 DESC, tile_id ASC)`."""
    sf = (score.float() + 0.0).contiguous()
    bits = sf.view(torch.int32)
    ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    return (ordered.to(torch.int64) << 31) - tile_id.to(torch.int64)


@torch.no_grad()
def _select_top3_lex(
    dq: Tensor,
    dk: Tensor,
    cand_ids: Tensor,
    tw: int,
    loc_lambda: float,
    *,
    exact_ties: bool = True,
) -> Tensor:
    """Deterministic top-3 donor tile selection with exact lexicographic tie-breaking plus self."""
    del exact_ties
    bsz, nf, nt, n_cand = cand_ids.shape
    dev = cand_ids.device
    valid = cand_ids >= 0
    safe_ids = cand_ids.clamp_min(0)

    eq_prev = safe_ids.unsqueeze(-1) == safe_ids.unsqueeze(-2)
    tri = torch.tril(torch.ones(n_cand, n_cand, device=dev, dtype=torch.bool), diagonal=-1)
    is_dup = (eq_prev & tri & valid.unsqueeze(-2)).any(dim=-1)
    q_self = torch.arange(nt, device=dev, dtype=torch.long).view(1, 1, nt, 1)
    valid = valid & (~is_dup) & (safe_ids != q_self)

    flat_dk = dk.reshape(bsz * nf, nt, 24)
    flat_ids = safe_ids.reshape(bsz * nf, nt * n_cand)
    cand_dk = torch.gather(flat_dk, 1, flat_ids.unsqueeze(-1).expand(-1, -1, 24)).reshape(
        bsz, nf, nt, n_cand, 24
    )

    dots = (dq.unsqueeze(3) * cand_dk).sum(dim=-1)
    qy, qx = (q_self // tw).float(), (q_self % tw).float()
    ky, kx = (safe_ids // tw).float(), (safe_ids % tw).float()
    dist = torch.sqrt((ky - qy).square() + (kx - qx).square() + 1e-12) * (1.0 / 16.0)
    score = (dots - loc_lambda * dist).float()
    key = _fp32_lex_key(score, safe_ids).masked_fill(~valid, -(1 << 62))

    top_idx = torch.topk(key, k=3, dim=-1, largest=True, sorted=True).indices
    chosen = torch.gather(safe_ids, -1, top_idx)
    chosen_valid = torch.gather(valid, -1, top_idx)
    chosen = torch.where(chosen_valid, chosen, q_self.expand_as(chosen))
    return torch.cat((q_self.expand(bsz, nf, nt, 1), chosen), dim=-1)


_SEED_OFFSETS_CACHE: dict[torch.device, Tensor] = {}


def _get_seed_offsets(dev: torch.device) -> Tensor:
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    t = _SEED_OFFSETS_CACHE.get(dev)
    if t is None:
        t = torch.tensor(_SEED_OFFSETS, device=dev, dtype=torch.long)
        _SEED_OFFSETS_CACHE[dev] = t
    return t


@torch.no_grad()
def _route_seed_tiles(
    dq: Tensor, dk: Tensor, th: int, tw: int, *, exact_ties: bool = False
) -> Tensor:
    bsz, nf, nt, _ = dq.shape
    dev = dq.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).unsqueeze(-1)
    qx = (q_idx % tw).unsqueeze(-1)
    offs = _get_seed_offsets(dev)
    cy = qy + offs[:, 0].unsqueeze(0)
    cx = qx + offs[:, 1].unsqueeze(0)
    in_bounds = (cy >= 0) & (cy < th) & (cx >= 0) & (cx < tw)
    cids = torch.where(in_bounds, cy * tw + cx, cy.clamp(0, th - 1) * tw + cx.clamp(0, tw - 1))
    cand_ids = cids.view(1, 1, nt, 16).expand(bsz, nf, nt, 16)
    return _select_top3_lex(dq, dk, cand_ids, tw, _SEED_LOC_LAMBDA, exact_ties=exact_ties)


@torch.no_grad()
def _route_explore_tiles(
    dq: Tensor,
    dk: Tensor,
    seed_ids: Tensor,
    seed_mass: Tensor,
    tw: int,
    *,
    exact_ties: bool = True,
) -> Tensor:
    del exact_ties
    bsz, nf, nt, _ = dq.shape
    m_key = _fp32_lex_key(seed_mass[..., 1:4].float(), seed_ids[..., 1:4])
    top2_slot = torch.topk(m_key, k=2, dim=-1, largest=True, sorted=True).indices + 1
    n12 = torch.gather(seed_ids, -1, top2_slot)

    flat_seed = seed_ids.reshape(bsz * nf, nt, 4)
    n1_list = torch.gather(
        flat_seed, 1, n12[..., 0].reshape(bsz * nf, nt, 1).expand(-1, -1, 4)
    ).reshape(bsz, nf, nt, 4)
    n2_list = torch.gather(
        flat_seed, 1, n12[..., 1].reshape(bsz * nf, nt, 1).expand(-1, -1, 4)
    ).reshape(bsz, nf, nt, 4)
    cand_ids = torch.cat((seed_ids[..., 1:4], n1_list, n2_list), dim=-1)
    return _select_top3_lex(dq, dk, cand_ids, tw, _EXPLORE_LOC_LAMBDA, exact_ties=True)


@torch.no_grad()
def _compute_tile_masses(q_full: Tensor, k_full: Tensor, scale: float, chunk_tiles: int = 128) -> Tensor:
    m_tot = q_full.shape[0]
    dev = q_full.device
    masses = torch.empty((m_tot, 4), device=dev, dtype=torch.float32)
    for s in range(0, m_tot, chunk_tiles):
        e = min(s + chunk_tiles, m_tot)
        qc = q_full[s:e].float() * scale
        kc = k_full[s:e].float()
        lse = torch.empty((e - s, 4, 256), device=dev, dtype=torch.float32)
        for slot in range(4):
            lse[:, slot] = torch.logsumexp(torch.bmm(qc, kc[:, slot].transpose(1, 2)), dim=-1)
        masses[s:e] = torch.softmax(lse, dim=1).mean(dim=-1)
    return masses


def _attend_far_iet(
    blk: BifocalBlock,
    q_c: Tensor,
    k_c: Tensor,
    v: Tensor,
    h: int,
    w: int,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None = None,
    reuse_ids: Tensor | None = None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    bsz = q_c.shape[0]
    nf = blk.n_far
    pt, pb, pl, pr = _iet_pad_to_16(h, w)
    if pt or pb or pl or pr:
        packed = _mirror_pad_bhwc(torch.cat((q_c, k_c, v), dim=-1), pt, pb, pl, pr)
        q_c, k_c, v = packed.split((nf * 24, nf * 24, nf * 32), dim=-1)
    hp, wp = q_c.shape[1], q_c.shape[2]
    th, tw = hp // 16, wp // 16
    nt = th * tw

    q_t = q_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    k_t = k_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    v_t = v.view(bsz, th, 16, tw, 16, nf, 32).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 32)

    if role == "reuse":
        assert reuse_ids is not None
        tile_ids = reuse_ids
    else:
        dq, dk = _pool_tile_descriptors(q_t, k_t)
        if role == "seed":
            tile_ids = _route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        elif role == "explore":
            assert seed_state is not None
            tile_ids = _route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training)
        else:
            raise ValueError(f"Unknown Flash-IET role: {role}")

    bn = bsz * nf
    flat_ids = tile_ids.reshape(bn, nt * 4)
    k_sel = torch.gather(
        k_t.reshape(bn, nt, 256 * 24), 1, flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24)
    ).reshape(bsz, nf, nt, 4, 256, 24)
    v_sel = torch.gather(
        v_t.reshape(bn, nt, 256 * 32), 1, flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 32)
    ).reshape(bsz, nf, nt, 4, 256, 32)

    assert blk.far_pos is not None
    pq_loc, pk_loc, cy, sy, cx, sx = _fourier_local_and_axis(blk.far_pos, th, tw)
    pq_exp = pq_loc.to(q_t.dtype).view(1, nf, 1, 256, 8).expand(bsz, nf, nt, 256, 8)
    pk_rot = _rotate_pk_tiles(pk_loc, cy, sy, cx, sx, tile_ids, th, tw).to(k_sel.dtype)

    q_full = torch.cat((q_t, pq_exp), dim=-1).reshape(bn * nt, 1, 256, 32)
    k_full = torch.cat((k_sel, pk_rot), dim=-1).reshape(bn * nt, 1, 1024, 32)
    v_full = v_sel.reshape(bn * nt, 1, 1024, 32)
    out = blk.attention(q_full, k_full, v_full)

    out_seed_state = seed_state
    if role == "seed":
        # Validation can inherit training AMP. Keep its route scores finite too.
        stable = blk.training or torch.is_autocast_enabled(q_full.device.type)
        with torch.autocast(device_type=q_full.device.type, enabled=False) if stable else nullcontext():
            keys = k_full.squeeze(1)
            if stable:
                # Use one offset across all four donors to preserve their relative scores.
                keys = keys.float()
                keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(
                q_full.squeeze(1), keys.view(bn * nt, 4, 256, 32), blk.scale
            ).reshape(bsz, nf, nt, 4)
        out_seed_state = (tile_ids, masses)

    out = out.view(bsz, nf, th, tw, 16, 16, 32).permute(0, 2, 4, 3, 5, 1, 6).reshape(bsz, hp, wp, nf * 32)
    if pt or pb or pl or pr:
        out = out[:, pt : pt + h, pl : pl + w, :]
    return out, out_seed_state, tile_ids


def _run_iet_block(
    blk: BifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    h, w = x.shape[1], x.shape[2]
    y = blk.norm1(x)
    qkvg = blk._project_qkvg(y)
    q_all, k_all, v_all, gate = qkvg.split((96, 96, 128, 128), dim=-1)
    qn_d, qf_d = blk.n_near * 24, blk.n_far * 24
    vn_d, vf_d = blk.n_near * 32, blk.n_far * 32
    q_n, q_f = q_all.split((qn_d, qf_d), dim=-1)
    k_n, k_f = k_all.split((qn_d, qf_d), dim=-1)
    v_n, v_f = v_all.split((vn_d, vf_d), dim=-1)
    o_near = blk._attend_near(q_n, k_n, v_n, h, w)
    o_far, out_seed_state, out_ids = _attend_far_iet(
        blk, q_f, k_f, v_f, h, w, role=role, seed_state=seed_state, reuse_ids=reuse_ids
    )
    z = x + blk.proj(torch.cat((o_near, o_far), dim=-1) * torch.sigmoid(gate))
    return z + blk.ffn(blk.norm2(z)), out_seed_state, out_ids


def _run_iet_block_reuse_only(blk: BifocalBlock, x: Tensor, tile_ids: Tensor) -> Tensor:
    out, _, _ = _run_iet_block(blk, x, "reuse", None, tile_ids)
    return out


@torch.no_grad()
def _route_iet_no_grad(
    blk: BifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
) -> tuple[tuple[Tensor, Tensor] | None, Tensor]:
    """Compute IET tile IDs (and seed donor masses) without running full block attention/FFN."""
    bsz, h, w, _ = x.shape
    nf = blk.n_far
    y = blk.norm1(x)
    qkvg = blk._project_qkvg(y)
    qn_d, qf_d = blk.n_near * 24, nf * 24
    q_c = qkvg[..., qn_d : qn_d + qf_d]
    k_c = qkvg[..., 96 + qn_d : 96 + qn_d + qf_d]

    pt, pb, pl, pr = _iet_pad_to_16(h, w)
    if pt or pb or pl or pr:
        packed = _mirror_pad_bhwc(torch.cat((q_c, k_c), dim=-1), pt, pb, pl, pr)
        q_c, k_c = packed.split((qf_d, qf_d), dim=-1)
    hp, wp = q_c.shape[1], q_c.shape[2]
    th, tw = hp // 16, wp // 16
    nt = th * tw

    q_t = q_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    k_t = k_c.view(bsz, th, 16, tw, 16, nf, 24).permute(0, 5, 1, 3, 2, 4, 6).reshape(bsz, nf, nt, 256, 24)
    dq, dk = _pool_tile_descriptors(q_t, k_t)

    if role == "seed":
        tile_ids = _route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        bn = bsz * nf
        flat_ids = tile_ids.reshape(bn, nt * 4)
        k_sel = torch.gather(
            k_t.reshape(bn, nt, 256 * 24), 1, flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24)
        ).reshape(bsz, nf, nt, 4, 256, 24)
        assert blk.far_pos is not None
        pq_loc, pk_loc, cy, sy, cx, sx = _fourier_local_and_axis(blk.far_pos, th, tw)
        pq_exp = pq_loc.to(q_t.dtype).view(1, nf, 1, 256, 8).expand(bsz, nf, nt, 256, 8)
        pk_rot = _rotate_pk_tiles(pk_loc, cy, sy, cx, sx, tile_ids, th, tw).to(k_sel.dtype)
        q_full = torch.cat((q_t, pq_exp), dim=-1).reshape(bn * nt, 256, 32)
        k_full = torch.cat((k_sel, pk_rot), dim=-1).reshape(bn * nt, 1024, 32)
        with torch.autocast(device_type=q_full.device.type, enabled=False):
            keys = k_full.float()
            keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(q_full.float(), keys.view(bn * nt, 4, 256, 32), blk.scale).reshape(
                bsz, nf, nt, 4
            )
        return (tile_ids, masses), tile_ids
    if role == "explore":
        assert seed_state is not None
        tile_ids = _route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training)
        return seed_state, tile_ids
    raise ValueError(f"Unknown Flash-IET role: {role}")


def _run_iet_block_ckpt(
    blk: BifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    if role == "reuse":
        assert reuse_ids is not None
        return _run_selective_ckpt(partial(_run_iet_block_reuse_only, blk), x, reuse_ids), seed_state, reuse_ids
    out_seed_state, tile_ids = _route_iet_no_grad(blk, x, role, seed_state)
    out = _run_selective_ckpt(partial(_run_iet_block_reuse_only, blk), x, tile_ids)
    return out, out_seed_state, tile_ids


# ---------------------------------------------------------------------------
# 5. Residual Trunk Groups and Dual-Origin Crossing
# ---------------------------------------------------------------------------


class FlashRelayGroup(nn.Module):
    """Residual group combining dense bifocal blocks, Flash-IET chains, and 3x3 conv residuals."""

    def __init__(
        self,
        block_specs: Sequence[tuple[int, int, bool]],
        dim: int = 128,
        ffn_dim: int = 128,
        mid_conv: bool = False,
        iet_roles: Mapping[int, str] | None = None,
        qk_norm: bool = False,
        bounded_wn: bool = False,
        pos_bound: bool = False,
        rms_cond: bool = False,
        smooth_q_blocks: Mapping[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.iet_roles = {int(k): str(v) for k, v in (iet_roles or {}).items()}
        self.rms_cond = bool(rms_cond)
        sq_map = {int(k): int(v) for k, v in (smooth_q_blocks or {}).items()}
        blocks: list[BifocalBlock] = []
        for idx, (n_near, near_shift, far_shift) in enumerate(block_specs):
            far_window = 64 if idx in self.iet_roles else 32
            blocks.append(
                BifocalBlock(
                    dim=dim,
                    ffn_dim=ffn_dim,
                    n_near=n_near,
                    near_shift=near_shift,
                    far_shift=far_shift,
                    far_window=far_window,
                    qk_norm=qk_norm,
                    bounded_wn=bounded_wn,
                    pos_bound=pos_bound,
                    smooth_q_far_head=sq_map.get(idx),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.mid_idx = 3 if mid_conv else -1
        self.mid_conv: nn.Conv2d | None = nn.Conv2d(dim, dim, 3, padding=1) if mid_conv else None
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(
        self,
        x: Tensor,
        use_check: bool = False,
        *,
        fp32_blocks: frozenset[int] = frozenset(),
        fp32_conv: bool = False,
        lowp_dtype: torch.dtype | None = None,
    ) -> Tensor:
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        for i, blk in enumerate(self.blocks):
            role = self.iet_roles.get(i, "std")
            if i in fp32_blocks:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    xf = x.float()
                    if role != "std" and isinstance(blk, BifocalBlock):
                        if use_check:
                            x, seed_state, cur_ids = _run_iet_block_ckpt(blk, xf, role, seed_state, reuse_ids)
                        else:
                            x, seed_state, cur_ids = _run_iet_block(blk, xf, role, seed_state, reuse_ids)
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        x = _run_selective_ckpt(blk, xf) if use_check else blk(xf)
            else:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                if role != "std" and isinstance(blk, BifocalBlock):
                    if use_check:
                        x, seed_state, cur_ids = _run_iet_block_ckpt(blk, x, role, seed_state, reuse_ids)
                    else:
                        x, seed_state, cur_ids = _run_iet_block(blk, x, role, seed_state, reuse_ids)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    x = _run_selective_ckpt(blk, x) if use_check else blk(x)
            if self.mid_conv is not None and i + 1 == self.mid_idx:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                xc = _rms_cond_nhwc(x, getattr(self, "_bridge_rms_a_mid", None)) if self.rms_cond else x
                x = x + self.mid_conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if fp32_conv:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.float()
                xc = _rms_cond_nhwc(xf, getattr(self, "_bridge_rms_a_end", None)) if self.rms_cond else xf
                return xf + self.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if lowp_dtype is not None and x.dtype != lowp_dtype:
            x = x.to(lowp_dtype)
        xc = _rms_cond_nhwc(x, getattr(self, "_bridge_rms_a_end", None)) if self.rms_cond else x
        return x + self.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class PhaseCrossing(nn.Module):
    """Project (0,0) trunk features onto the (1,1) auxiliary grid and apply a 3x3 update."""

    def __init__(self, dim: int = 128, rms_cond: bool = False) -> None:
        super().__init__()
        self.rms_cond = bool(rms_cond)
        self.norm_x = LayerNorm32(dim)
        self.proj_x = nn.Linear(dim, dim)
        self.conv_s = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, s: Tensor, x_primary: Tensor) -> Tensor:
        j_nchw = self.proj_x(self.norm_x(x_primary)).permute(0, 3, 1, 2)
        j_lr = F.pixel_shuffle(j_nchw, 2)
        j_11 = _pack_origin11_nchw(j_lr).permute(0, 2, 3, 1)
        b_s = s + j_11
        g_s = F.gelu(b_s)
        if self.rms_cond:
            g_s = _rms_cond_nhwc(g_s, getattr(self, "_bridge_rms_a", None))
        return b_s + self.conv_s(g_s.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# 6. Regional Adaptive Token Dictionary (Flash-ATD)
# ---------------------------------------------------------------------------


class RegionalFlashATD(nn.Module):
    """Zero-sort 64-atom soft-clustering dictionary aggregated over 3x3 of 32x32 tiles."""

    def __init__(
        self,
        dim: int = 128,
        n_slots: int = 64,
        dict_gain: float = 1.0,
        tau_gain: float = 1.0,
        gate_gain: float = _SLOW_GAIN,
        tau_max: float = 8.0,
        gate_bound: float | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        self.dict_gain = float(dict_gain)
        self.tau_gain = float(tau_gain)
        self.gate_gain = float(gate_gain)
        self.tau_max = float(tau_max)
        self.gate_bound: float | None = None if gate_bound is None else float(gate_bound)

        d_init = torch.randn(n_slots, dim)
        d_init = d_init / d_init.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("dict_key_init", d_init)
        self.dict_key_delta = nn.Parameter(torch.zeros(n_slots, dim))

        self.register_buffer("dict_val_init", torch.randn(n_slots, dim) * 0.02)
        self.dict_val_delta = nn.Parameter(torch.zeros(n_slots, dim))

        tau_init = 0.0 if self.tau_max <= 8.0 else math.log(4.0 / (self.tau_max - 4.0))
        self.tau_pool_raw = nn.Parameter(torch.full((1,), tau_init))
        self.tau_read_raw = nn.Parameter(torch.full((1,), tau_init))
        self.gate = nn.Parameter(torch.zeros(dim))

    def effective_params(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dk = self.dict_key_init.float() + self.dict_gain * self.dict_key_delta.float()
        dk_hat = dk / dk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dv = self.dict_val_init.float() + self.dict_gain * self.dict_val_delta.float()
        s_pool = self.tau_max * torch.sigmoid(self.tau_gain * self.tau_pool_raw.float())
        s_read = self.tau_max * torch.sigmoid(self.tau_gain * self.tau_read_raw.float())
        g_eff = self.gate.float() * self.gate_gain
        bridge_gb: Tensor | None = getattr(self, "_bridge_atd_gb", None)
        if bridge_gb is not None:
            gb_t = bridge_gb.to(device=g_eff.device, dtype=torch.float32)
            g_eff = gb_t * torch.tanh(g_eff / gb_t)
        elif self.gate_bound is not None:
            gb = float(self.gate_bound)
            g_eff = gb * torch.tanh(g_eff / gb)
        return dk_hat, dv, s_pool, s_read, g_eff

    @torch.no_grad()
    def fold_all_gains(self) -> None:
        if self.dict_gain != 1.0:
            self.dict_key_init.data.add_(self.dict_key_delta.data, alpha=self.dict_gain)
            self.dict_key_delta.data.zero_()
            self.dict_val_init.data.add_(self.dict_val_delta.data, alpha=self.dict_gain)
            self.dict_val_delta.data.zero_()
            self.dict_gain = 1.0
        if self.tau_gain != 1.0:
            self.tau_pool_raw.data.mul_(self.tau_gain)
            self.tau_read_raw.data.mul_(self.tau_gain)
            self.tau_gain = 1.0
        bridge_gb: Tensor | None = getattr(self, "_bridge_atd_gb", None)
        if self.gate_gain != 1.0 or self.gate_bound is not None or bridge_gb is not None:
            gf = self.gate.data.float() * self.gate_gain
            if bridge_gb is not None:
                gb_t = bridge_gb.to(device=gf.device, dtype=torch.float32)
                gf = gb_t * torch.tanh(gf / gb_t)
            elif self.gate_bound is not None:
                gb = float(self.gate_bound)
                gf = gb * torch.tanh(gf / gb)
            self.gate.data.copy_(gf.to(self.gate.dtype))
            self.gate_gain = 1.0
            self.gate_bound = None

    def forward(self, x: Tensor) -> Tensor:
        bsz, h, w, c = x.shape
        pb = (32 - (h % 32)) % 32
        pr = (32 - (w % 32)) % 32
        xp = _mirror_pad_bhwc(x, 0, pb, 0, pr) if (pb or pr) else x
        hp, wp = xp.shape[1], xp.shape[2]
        th, tw = hp // 32, wp // 32

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = xp.float()
            x_hat = xf / xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dk_hat, dv, s_pool, s_read, g_eff = self.effective_params()

            x_t = xf.view(bsz, th, 32, tw, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, th, tw, 1024, c)
            xh_t = x_hat.view(bsz, th, 32, tw, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, th, tw, 1024, c)

            cos_sim = torch.matmul(xh_t, dk_hat.t())
            w_pool = torch.exp(s_pool * (cos_sim - 1.0))
            num = torch.matmul(w_pool.transpose(-1, -2), x_t)
            den = w_pool.sum(dim=-2)

            num_2d = num.reshape(bsz, th, tw, self.n_slots * c).permute(0, 3, 1, 2)
            den_2d = den.permute(0, 3, 1, 2)
            num_reg = F.avg_pool2d(num_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
            den_reg = F.avg_pool2d(den_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
            num_reg = num_reg.permute(0, 2, 3, 1).reshape(bsz, th, tw, self.n_slots, c)
            den_reg = den_reg.permute(0, 2, 3, 1).unsqueeze(-1)
            atoms = num_reg / den_reg.clamp_min(1e-6) + dv.view(1, 1, 1, self.n_slots, c)

            w_read = torch.exp(s_read * (cos_sim - 1.0))
            w_read = w_read / w_read.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            y = x_t + torch.matmul(w_read, atoms) * g_eff.view(1, 1, 1, 1, c)
            y = y.view(bsz, th, tw, 32, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, hp, wp, c)
            if pb or pr:
                y = y[:, :h, :w, :]
        return y.to(x.dtype)


# ---------------------------------------------------------------------------
# 7. Native-Lattice Contour Sampling & Reconstruction Geometry
# ---------------------------------------------------------------------------

# Stencil order is shared with the TensorRT contour packing and output operators.
SITES = ((0, 0),) + tuple(
    (y, x) for r in (1, 3) for y in (-r, 0, r) for x in (-r, 0, r) if y or x
)
PHASE = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _orthonormal(columns: Tensor) -> Tensor:
    """Complete a fixed ordered basis with no QR sign ambiguity."""
    frame = torch.eye(len(columns), dtype=columns.dtype, device=columns.device)
    for j, z in enumerate(columns.T):
        z = z - frame[:, :j] @ (frame[:, :j].T @ z)
        z = z / z.norm()
        v = frame[:, j] - z
        if v.dot(v) > 1.0e-18:
            frame = frame - 2.0 * torch.outer(v, v @ frame) / v.dot(v)
    return frame


def _planes(delta: Tensor) -> Tensor:
    return _orthonormal(torch.cat((torch.ones_like(delta[:, :1]), delta), 1))


def affine_frame() -> Tensor:
    """Orthonormal 27 x 36 filter coefficients (F.conv2d uses correlation)."""
    xy = torch.tensor(
        [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=torch.float64
    )
    phase = torch.tensor(PHASE, dtype=xy.dtype)
    h = (
        torch.stack(
            (torch.ones_like(phase[:, 0]), phase[:, 1], phase[:, 0], phase.prod(1)), 1
        )
        * 0.5
    )
    b = _planes(xy)
    frame = torch.kron(h.T.contiguous(), b.T.contiguous())
    # For common responses with nonzero DC, compensate the phase-dependent
    # centroid. Other rows have zero spatial DC and require no compensation.
    v = frame[0].reshape(4, 9) + (0.25 * phase @ xy.T) * (1.5 / 6.0)
    frame[0] = v.flatten() / v.norm()
    return frame[[i for i in range(36) if i < 9 or i % 9 >= 3]].float()


def transport_frame() -> Tensor:
    """Two native slopes, six local curvatures, and eight wider curvatures.

    Local slopes do not need outer samples. The 14 curvature modes are
    mutually orthonormal, each orthogonal to the three full affine fields.
    """
    xy = torch.tensor(SITES, dtype=torch.float64)
    # Keep two symmetric color-contrast cues immediately after y/x.
    y, x = xy[:9].T
    priority = torch.stack(
        (
            torch.ones_like(x),
            y,
            x,
            y * y + x * x,
            y * y - x * x,
            x * y,
            x * y * y,
            y * x * x,
            x * x * y * y,
        ),
        1,
    )
    inner = F.pad(_orthonormal(priority), (0, 0, 0, 8))
    curv = inner[:, 3:]
    columns = torch.cat((_planes(xy)[:, :3], curv, xy.pow(3)), dim=1)
    full = _orthonormal(columns)
    return torch.cat((inner[:, 1:3], curv, full[:, 9:]), 1).float()


class AffineConv(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.coeff = nn.Parameter(torch.empty(outputs, inputs, 27))
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.register_buffer("frame", affine_frame(), persistent=False)
        bound = (9 * inputs) ** -0.5
        nn.init.uniform_(self.coeff, -bound, bound)

    def kernel(self) -> tuple[Tensor, Tensor]:
        with torch.autocast(self.coeff.device.type, enabled=False):
            out, c, _ = self.coeff.shape
            w = (self.coeff @ self.frame).reshape(out, c, 4, 3, 3)
            return w.transpose(1, 2).reshape(
                4 * out, c, 3, 3
            ), self.bias.repeat_interleave(4)

    def forward(self, x: Tensor) -> Tensor:
        w, b = self.kernel()
        return F.pixel_shuffle(F.conv2d(F.pad(x, (1,) * 4, mode="replicate"), w, b), 2)


class BalanceRead(nn.Module):
    """Two coefficients per phase. Flat features give zero; planes give no phase AC."""

    def __init__(self) -> None:
        super().__init__()
        self.coeff = nn.Parameter(torch.empty(2, 64, 26))
        self.register_buffer("frame", affine_frame()[1:].contiguous(), persistent=False)
        bound = 0.15 / 24 * (32 / 26) ** 0.5
        nn.init.uniform_(self.coeff, -bound, bound)

    def kernel(self) -> Tensor:
        with torch.autocast(self.coeff.device.type, enabled=False):
            w = (self.coeff @ self.frame).reshape(2, 64, 4, 3, 3)
            return w.permute(2, 0, 1, 3, 4).reshape(8, 64, 3, 3)


class NativeTransport(nn.Module):
    """Signed native differences plus a bounded correction along the pixel's own color axes."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("basis", transport_frame(), persistent=False)
        self.register_buffer(
            "slope_fix",
            torch.tensor(PHASE, dtype=torch.float32) * (-0.046875 / (6.0**0.5)),
            persistent=False,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> NativeTransport:
        super()._apply(fn, recurse)
        # Sampling (including its constants) stays FP32 even on .half() and .double().
        if self.basis.dtype != torch.float32:
            self.basis = transport_frame().to(device=self.basis.device)
            self.slope_fix = torch.tensor(
                PHASE, device=self.basis.device, dtype=torch.float32
            ) * (-0.046875 / (6.0**0.5))
        return self

    def analyse(self, rgb: Tensor) -> Tensor:
        with torch.autocast(rgb.device.type, enabled=False):
            r, g, b = rgb.float().unbind(1)
            z = torch.stack((0.299 * r + 0.587 * g + 0.114 * b, r - g, b - g), 1)
            h, w = z.shape[-2:]
            p = F.pad(z, (3,) * 4, mode="replicate")
            offsets = torch.stack(
                [
                    p[:, :, 3 + y : 3 + y + h, 3 + x : 3 + x + w] - z
                    for y, x in SITES[1:]
                ],
                2,
            )
            return torch.einsum("bcnhw,nk->bckhw", offsets, self.basis[1:])

    @staticmethod
    def extra_y(rgb: Tensor, z: Tensor) -> Tensor:
        # For each ring, o_r = sum(sign(offset) * (Y_r-Y_0))/sqrt(6).
        # Cubic mode z8:10=(o3-3*o1)/sqrt(10). Add the independent even-radius
        # pair (5*o2 - o1 - 3*o3)/sqrt(35), orthogonal to affine and all 14.
        with torch.autocast(rgb.device.type, enabled=False):
            r, g, b = rgb.float().unbind(1)
            y = 0.299 * r + 0.587 * g + 0.114 * b
            h, w = y.shape[-2:]
            # Equivalent replicated two-pixel halo. Avoid a second indexed
            # replication_pad2d fused with the outer halo; Inductor's stride
            # reordering failed on an unevaluated Max at LQ192.
            rows = torch.cat(
                (y[:, :1].expand(-1, 2, -1), y, y[:, -1:].expand(-1, 2, -1)), 1
            )
            p = torch.cat(
                (
                    rows[:, :, :1].expand(-1, -1, 2),
                    rows,
                    rows[:, :, -1:].expand(-1, -1, 2),
                ),
                2,
            )
            tl, tc, tr, ml, mr, bl, bc, br = (
                p[:, 2 + 2 * i : 2 + 2 * i + h, 2 + 2 * j : 2 + 2 * j + w]
                for i, j in SITES[1:9]
            )
            d = torch.stack(
                ((bl - tl) + (bc - tc) + (br - tr), (tr - tl) + (mr - ml) + (br - bl)),
                1,
            )
            return (
                d * (5.0 / 6.0**0.5)
                - 10.0 * z[:, 0, :2]
                - (3.0 * 10.0**0.5) * z[:, 0, 8:10]
            ) * (35.0**-0.5)

    @staticmethod
    def features(z: Tensor) -> Tensor:
        # Native contrast hints. Keep the sign, including on isoluminant ink.
        # Curvature 7, not 3: the controller sees all 24 nonconstant 5x5 directions.
        ink = torch.cat((z[:, 1:, :3], z[:, 1:, 7:8]), 2).flatten(1, 2)
        return torch.cat((z[:, 0, :8], ink), 1)

    @staticmethod
    def select(code: Tensor, domain: Tensor, gate: Tensor, radius2: float) -> Tensor:
        # First six Y vectors use only the inner 3x3; the other ten
        # share the same aperture. All sixteen pay one radius.
        # Use pre-aperture energy. This tempers the command derivative at
        # high contrast without changing the asymptotic reachable set.
        energy = domain.square().sum(2, keepdim=True)
        base = torch.sqrt(1.0 + 16.0 * energy.square())
        scale = torch.rsqrt(base + code.square().sum(2, keepdim=True) / radius2)
        short, long = code.split((6, code.size(2) - 6), 2)
        code = torch.cat((short, long * gate[:, None]), 2) * scale
        return (domain[:, :, None] * code[:, None]).sum(3)

    def forward(self, z: Tensor, extra_y: Tensor, control: Tensor, rgb: Tensor) -> Tensor:
        # Channel map is shared by PyTorch and the TensorRT epilogue.
        with torch.autocast(z.device.type, enabled=False):
            b, _, h, w = control.shape
            direct, lum, flow, aperture, ink, turn = control.float().split(
                [4, 64, 2, 2, 56, 8], 1
            )
            wide_y, wide_c = torch.sigmoid(aperture).split(1, 1)
            lum = lum.reshape(b, 4, 16, h, w)
            ink = ink.reshape(b, 4, 14, h, w)

            local_y = self.select(
                lum, torch.cat((z[:, :1, 2:], extra_y[:, None]), 2), wide_y, 12.0
            )
            # One signed spatial kernel shared by both opponent channels.
            # Its outer samples can recover a second ink, but not by
            # inventing an orthogonal hue from a single direction.
            r0, g0, b0 = rgb.float().unbind(1)
            r, s = r0 - g0, b0 - g0
            tint = r.square() + s.square()
            left, right = z[:, 1:, 8:].unbind(1)
            tau = 12.0 * wide_c[:, 0].square()
            xx = tau * left.square().sum(1)
            xy = tau * (left * right).sum(1)
            yy = tau * right.square().sum(1)
            total = xx + yy
            eps = 1.0e-12
            # Bound the weaker direction's gain below 2. Reduce it when
            # the harmonic scale of the two eigenvalues is near rounding noise.
            # ||adj(A) W||_F^2 = trace(A) det(A), A = W W^T. This
            # regularized form remains accurate on nearly collinear inks.
            rx = yy[:, None] * left - xy[:, None] * right
            ry = xx[:, None] * right - xy[:, None] * left
            det = tau * (rx.square() + ry.square()).sum(1) / (total + eps)
            confidence = det / (det + (16.0 * total + eps) / 65025.0)
            boost = (confidence / (1.01 * total + 0.25 * tint + eps))[:, None]
            energy = z[:, 1:, 2:].square().sum((1, 2), keepdim=True)
            base = torch.sqrt(1.0 + 16.0 * energy.square())
            norm = ink * torch.rsqrt(base + ink.square().sum(2, keepdim=True) / 12.0)
            inner, outer = norm.split((6, 8), 2)
            local = (z[:, 1:, None, 2:8] * inner[:, None]).sum(3)
            wide = (z[:, 1:, None, 8:] * outer[:, None]).sum(3) * wide_c[:, None]
            x, y = wide.unbind(1)
            x, y = (
                x + boost * (yy[:, None] * x - xy[:, None] * y),
                y + boost * (xx[:, None] * y - xy[:, None] * x),
            )

            # The second axis gets its sign from local color, not a fixed
            # handed rotation. Both axes close on constant color.
            gain = total * torch.rsqrt((total + eps) * (tint + total + eps))
            q = 1.0 / (total + 0.32 * tint + eps)
            pr, ps = (xx * r + xy * s) * q, (xy * r + yy * s) * q
            tangent = 2.0 * gain * (r * ps - s * pr) / (tint + eps)
            a, k = turn.reshape(b, 4, 2, h, w).unbind(2)
            radius = torch.rsqrt(1.0 + a.square() + k.square())
            a = (radius * a) * gain[:, None]
            k = (radius * k) * tangent[:, None]
            local_c = local + torch.stack(
                (
                    x + a * r[:, None] - k * s[:, None],
                    y + a * s[:, None] + k * r[:, None],
                ),
                1,
            )
            # A common shift in color may realign 4:2:0. It cannot
            # independently write the four output phases on a linear ramp.
            # The slope basis returns sqrt(6) times the gradient. Cap displacement at 0.5 LR.
            slope = flow * torch.rsqrt(1.0 + 24.0 * flow.square().sum(1, keepdim=True))
            move = (slope[:, None] * z[:, 1:, :2]).sum(2, keepdim=True)
            ramp = torch.einsum("pj,bcjhw->bcphw", self.slope_fix, z[:, :, :2])
            dy = direct + local_y[:, 0] + ramp[:, 0]
            dr, db = (local_c + move + ramp[:, 1:]).unbind(1)
            dg = dy - 0.299 * dr - 0.114 * db
            return F.pixel_shuffle(torch.cat((dg + dr, dg, dg + db), 1), 2)


# ---------------------------------------------------------------------------
# 8. Inference-Folded SlowGain & Bounded Conditioning
# ---------------------------------------------------------------------------


class GainDWConv2d(nn.Conv2d):
    dw_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(input, self.weight * self.dw_gain, self.bias, self.stride, self.padding, self.dilation, self.groups)


class GainConv2d(nn.Conv2d):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(input, self.weight * self.w_gain, self.bias, self.stride, self.padding, self.dilation, self.groups)


class BoundedLayerNorm32(LayerNorm32):
    """Smoothly bounded LayerNorm scale (folded into plain LayerNorm32 on export)."""

    w_span: float = _DEFAULT_GAIN_SPAN
    pos_bound: bool = True

    def effective_weight(self) -> Tensor | None:
        if self.weight is None:
            return None
        wf = self.weight.float()
        if bool(getattr(self, "pos_bound", True)):
            return _pos_bound_gain(wf)
        span = float(self.w_span)
        return 1.0 + span * torch.tanh((wf - 1.0) / span)

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            w_eff = self.effective_weight()
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                w_eff,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class SpectralConv2d(nn.Conv2d):
    """Training-only Schatten-8 spectral-bounded Conv2d (folded losslessly into nn.Conv2d on export)."""

    spectral_rho: float = _RESIDUAL_SPECTRAL_CAP

    def effective_weight(self) -> Tensor:
        return _spectral_bound_weight(self.weight, float(self.spectral_rho))

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input, self.effective_weight(), self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class SpectralLinear(nn.Linear):
    """Training-only Schatten-8 spectral-bounded Linear (folded losslessly into nn.Linear on export)."""

    spectral_rho: float = _CHART_SPECTRAL_CAP

    def effective_weight(self) -> Tensor:
        return _spectral_bound_linear_weight(self.weight, float(self.spectral_rho))

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.effective_weight(), self.bias)


class GainFarFourierPos2D(StationaryFourierPos2D):
    amp_gain: float = _SLOW_GAIN

    def _eval(self, q_coords: Tensor, k_coords: Tensor) -> tuple[Tensor, Tensor]:
        device = self.frequency.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            freq = self.frequency.float()
            a = (_AMP_BOUND * torch.tanh((self.amplitude_cos.float() * self.amp_gain) / _AMP_BOUND))[:, None, :]
            b = (_AMP_BOUND * torch.tanh((self.amplitude_sin.float() * self.amp_gain) / _AMP_BOUND))[:, None, :]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk


class _CommandRead(SpectralConv2d):
    """Reparameterize ink DC attenuation before the spectral map. Export folds both."""

    def effective_weight(self) -> Tensor:
        other, ink = self.weight.split((68, 56))
        ink = ink - 0.875 * ink.mean((-2, -1), keepdim=True)
        return _spectral_bound_weight(torch.cat((other, ink)), self.spectral_rho)


class PixelAttention(nn.Module):
    """Per-pixel gate before a pixel shuffle."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(self.gate(x))


class ChromaPath(nn.Module):
    """Free colour residual from the body features: R-G and B-G with zero luma, so it can't put a pattern
    into the luma. `NativeTransport` can only move or scale colour differences of the LR.
    With `rgb` it writes R, G and B, as upstream Details' `plus.up` does."""

    def __init__(self, rgb: bool = False) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(128, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 128, 3, padding=1),
            PixelAttention(128),
            nn.PixelShuffle(2),
            nn.Conv2d(32, 128, 3, padding=1),
            PixelAttention(128),
            nn.PixelShuffle(2),
        )
        self.rgb = rgb
        self.out = nn.Conv2d(32, 3 if rgb else 2, 3, padding=1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, body: Tensor, h: int, w: int) -> Tensor:
        x = self.out(self.up(body))[..., :h, :w].float()
        if self.rgb:
            return x
        dr, db = x.unbind(1)
        dg = -0.299 * dr - 0.114 * db
        return torch.stack((dg + dr, dg, dg + db), 1)


class TransposeHead(nn.Module):
    """FDAT's "transpose+conv" upsampler from the half-size body: it draws the whole RGB image, with no
    bicubic under it. The last two layers run in FP32, since bf16 can't hold 8-bit steps near white.
    With `nearest` each transposed conv is a nearest 2x and a 3x3 conv, at the same cost (`NearestConvUp`)."""

    def __init__(self, dim: int = 128, nearest: bool = False) -> None:
        super().__init__()
        self.up = NearestConvUp(dim, dim) if nearest else nn.ConvTranspose2d(dim, dim, 4, 2, 1)
        self.to_rgb = NearestConvUp(dim, 3) if nearest else nn.ConvTranspose2d(dim, 3, 4, 2, 1)
        self.out = nn.Conv2d(3, 3, 3, padding=1)
        nn.init.trunc_normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    def forward(self, body: Tensor, h: int, w: int) -> Tensor:
        x = F.gelu(self.up(body))
        with torch.autocast(x.device.type, enabled=False):
            return self.out(self.to_rgb(x.to(self.out.weight.dtype)))[..., :h, :w]


class NearestConvUp(nn.Module):
    """Nearest 2x and a 3x3 conv, run as the one 4x4 transposed conv they are equal to. Flat input gives
    flat output, which a free transposed conv doesn't guarantee."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, inputs, 3, 3))
        self.bias = nn.Parameter(torch.zeros(outputs))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def kernel(self) -> Tensor:
        """The `conv_transpose2d` weight: the flipped 3x3 kernel, summed over each nearest 2x2 cell."""
        w = self.weight.flip(2, 3).transpose(0, 1)
        return F.pad(w, (0, 1, 0, 1)) + F.pad(w, (1, 0, 0, 1)) + F.pad(w, (0, 1, 1, 0)) + F.pad(w, (1, 0, 1, 0))

    def forward(self, x: Tensor) -> Tensor:
        return F.conv_transpose2d(x, self.kernel(), self.bias, stride=2, padding=1)


class ContourHead(nn.Module):
    """Single native-lattice reconstruction head; attention steers local color transport."""

    def __init__(self) -> None:
        super().__init__()
        self.context = AffineConv(128, 32)
        self.sample = NativeTransport()
        self.mix = SpectralConv2d(64, 96, 3, padding=0)
        self.mix.spectral_rho = 4.0
        self.light = AffineConv(64, 1)
        self.balance = BalanceRead()
        self.commands = _CommandRead(64, 124, 3, padding=0)
        self.commands.spectral_rho = 6.0
        with torch.no_grad():
            assert self.mix.bias is not None and self.commands.bias is not None
            self.mix.bias.zero_()
            self.light.coeff.mul_(0.05)
            self.commands.weight.mul_(0.15)
            self.commands.bias.zero_()
            # Both outer apertures start at sigmoid(1).
            self.commands.bias[66:68].fill_(1.0)

    def control_kernel(self) -> tuple[Tensor, Tensor]:
        mod = self.commands
        coeff = mod.effective_weight() if isinstance(mod, SpectralConv2d) else mod.weight
        assert mod.bias is not None
        # The DC slowdown is already included in either weight above.
        bias = torch.cat((mod.bias[:68], 0.125 * mod.bias[68:]))
        return torch.cat((coeff, self.balance.kernel())), F.pad(bias, (0, 8))

    def kernels(self) -> tuple[Tensor, Tensor]:
        light, bias = self.light.kernel()
        coeff, command_bias = self.control_kernel()
        return torch.cat((light, coeff)), torch.cat((bias, command_bias))

    def forward(self, body: Tensor, full: Tensor, rgb: Tensor) -> Tensor:
        # Accumulate the affine lift with the original FP32 weights in AMP.
        with torch.autocast(body.device.type, enabled=False):
            c = self.context(body.to(self.context.coeff.dtype))
        h, w = rgb.shape[-2:]
        if c.shape[-2:] != (h, w):
            c, full = c[..., :h, :w], full[..., :h, :w]
        z = self.sample.analyse(rgb)
        lanes = self.sample.features(z).to(c.dtype)
        source = torch.cat((c, full, lanes), 1)
        p, t, k = self.mix(F.pad(source, (1,) * 4, mode="replicate")).split((32, 32, 32), 1)
        hidden = c + _tail_act(p, 0.25) * (1.0 + torch.tanh(t))
        a, b = k.chunk(2, 1)
        guide = _tail_act(a, 0.25) * (1.0 + torch.tanh(b))
        x = F.pad(torch.cat((hidden, full, guide), 1), (1,) * 4, mode="replicate")
        # Native command read stays FP32 under autocast. The TensorRT
        # graph uses this same effective 136-row filter with FP16 weights.
        w_eff, bias = self.kernels()
        with torch.autocast(x.device.type, enabled=False):
            q = F.conv2d(x.float(), w_eff.float(), bias.float())
        return self.sample(z, self.sample.extra_y(rgb, z), q, rgb)


def _apply_bounded_conditioning(
    model: nn.Module, gain: float = _SLOW_GAIN, *, pos_bound: bool = True, scale_weights: bool = True
) -> dict[str, int]:
    """Apply bounded conditioning: safe SlowGain classes + bounded LN + Schatten-8 spectral caps."""
    counts = {
        "dw3x3": 0,
        "far_pos_amp": 0,
        "boundary": 0,
        "bounded_ln": 0,
        "spectral_conv": 0,
        "spectral_linear": 0,
    }
    for mod in model.modules():
        if (
            isinstance(mod, nn.Conv2d)
            and not isinstance(mod, (GainDWConv2d, SpectralConv2d))
            and mod.kernel_size == (3, 3)
            and mod.groups == mod.in_channels
            and mod.in_channels > 1
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainDWConv2d
            mod.dw_gain = float(gain)
            counts["dw3x3"] += 1
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(mod, BifocalBlock):
            if mod.far_pos is not None and not isinstance(mod.far_pos, GainFarFourierPos2D):
                if scale_weights:
                    with torch.no_grad():
                        mod.far_pos.amplitude_cos.data.div_(gain)
                        mod.far_pos.amplitude_sin.data.div_(gain)
                mod.far_pos.__class__ = GainFarFourierPos2D
                mod.far_pos.amp_gain = float(gain)
                counts["far_pos_amp"] += 1
        elif isinstance(mod, LayerNorm32) and not isinstance(mod, BoundedLayerNorm32) and mod.weight is not None:
            mod.__class__ = BoundedLayerNorm32
            mod.w_span = float(_DEFAULT_GAIN_SPAN)
            mod.pos_bound = bool(pos_bound)
            counts["bounded_ln"] += 1
        elif leaf == "stem_full" and isinstance(mod, nn.Conv2d) and not isinstance(mod, GainConv2d):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainConv2d
            mod.w_gain = float(gain)
            counts["boundary"] += 1
        elif leaf == "chart_e" and isinstance(mod, nn.Linear) and not isinstance(mod, SpectralLinear):
            mod.__class__ = SpectralLinear
            mod.spectral_rho = float(_CHART_SPECTRAL_CAP)
            counts["spectral_linear"] += 1
        elif (
            isinstance(mod, nn.Conv2d)
            and not isinstance(mod, (GainDWConv2d, GainConv2d, SpectralConv2d))
            and leaf in ("mid_conv", "conv", "conv_s", "mid_conv_g5", "conv_g5", "conv_after")
        ):
            rho = _TAIL_SPECTRAL_CAP if leaf == "conv_after" else _RESIDUAL_SPECTRAL_CAP
            mod.__class__ = SpectralConv2d
            mod.spectral_rho = float(rho)
            counts["spectral_conv"] += 1
    return counts


def _fold_slow_gain_wrappers(model: nn.Module) -> None:
    """Fold SlowGain, bounded LayerNorm, and spectral Conv2d/Linear wrappers into plain modules."""
    for mod in model.modules():
        if isinstance(mod, GainDWConv2d):
            g = float(getattr(mod, "dw_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.weight.data.mul_(g)
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("dw_gain", None)
        elif isinstance(mod, SpectralConv2d):
            with torch.no_grad():
                mod.weight.data.copy_(mod.effective_weight())
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, SpectralLinear):
            with torch.no_grad():
                mod.weight.data.copy_(mod.effective_weight())
            mod.__class__ = nn.Linear
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, GainFarFourierPos2D):
            g = float(getattr(mod, "amp_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.amplitude_cos.data.mul_(g)
                mod.amplitude_sin.data.mul_(g)
            mod.__class__ = StationaryFourierPos2D
            mod.__dict__.pop("amp_gain", None)
        elif isinstance(mod, BoundedLayerNorm32):
            if mod.weight is not None:
                with torch.no_grad():
                    w_eff = mod.effective_weight()
                    assert w_eff is not None
                    mod.weight.data.copy_(w_eff.to(mod.weight.dtype))
            mod.__class__ = LayerNorm32
            mod.__dict__.pop("w_span", None)
            mod.__dict__.pop("pos_bound", None)
        elif isinstance(mod, GainConv2d):
            g = float(getattr(mod, "w_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.weight.data.mul_(g)
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("w_gain", None)


def fold_slow_gains(model: nn.Module) -> None:
    """Fold SlowGain, bounded LayerNorm, spectral caps, and model metadata atomically."""
    if isinstance(model, FlashRelay):
        model.fold_for_export()
        return
    _fold_slow_gain_wrappers(model)


# ---------------------------------------------------------------------------
# 9. State Dict Helpers & FlashRelay Top-Level Architecture
# ---------------------------------------------------------------------------


def normalize_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip compiler/DDP wrapper prefixes (`_orig_mod.`, `module.`) into flat FlashRelay keys."""
    out: dict[str, Any] = {}
    for raw_key, val in state_dict.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"State dict key must be a string, got {type(raw_key).__name__}.")
        key = raw_key
        while True:
            changed = False
            for wrap in ("_orig_mod.", "module."):
                if key.startswith(wrap):
                    key = key[len(wrap) :]
                    changed = True
            if not changed:
                break
        if key in out:
            raise ValueError(f"Duplicate parameter key after normalization: {key!r}.")
        out[key] = val
    return out


def _init_linear_and_ln(mod: nn.Module) -> None:
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def _cross(mod: PhaseCrossing, side: Tensor, state: Tensor, fast: bool) -> Tensor:
    if fast and _CUDA_ACCEL is not None:
        return _CUDA_ACCEL._fast_phase_crossing(mod, side, state, sys.modules[__name__])
    return mod(side, state)


def _conv_skip(mod: nn.Module, state: Tensor, fast: bool) -> Tensor:
    if fast and _CUDA_ACCEL is not None:
        x = _CUDA_ACCEL._fast_rms_cond(state, 3, sys.modules[__name__])
        return state + _CUDA_ACCEL._fast_conv2d_nhwc(mod, x)
    x = _rms_cond_nhwc(state)
    return state + mod(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def _block(mod: BifocalBlock, x: Tensor, fast: bool, check: bool) -> Tensor:
    if not fast or _CUDA_ACCEL is None:
        return _run_selective_ckpt(mod, x) if check else mod(x)
    if not check:
        return _CUDA_ACCEL._fast_bifocal_block(mod, x, _AMP_BOUND, sys.modules[__name__])
    fn = partial(_CUDA_ACCEL._fast_bifocal_block, mod, amp_bound=_AMP_BOUND, helpers=sys.modules[__name__])
    return _CUDA_ACCEL._run_selective_ckpt(fn, x)


def _from_side(x: Tensor) -> Tensor:
    return F.pixel_unshuffle(_unpack_origin11_zero(x.permute(0, 3, 1, 2)), 2).permute(0, 2, 3, 1)


def resolve_checkpoint_schema(state_dict: Mapping[str, Any]) -> tuple[bool, bool]:
    """Validate the internal `_flashrelay_schema` marker and return `(slow_gains_folded, wn_folded)`."""
    raw = state_dict.get("_flashrelay_schema")
    if (
        not isinstance(raw, Tensor)
        or raw.ndim != 1
        or raw.numel() != 3
        or raw.dtype != torch.int32
    ):
        raise ValueError(
            "Checkpoint is missing the FlashRelay format marker; "
            "only checkpoints saved by this FlashRelay architecture are supported."
        )
    vals = [int(v) for v in raw.detach().cpu().tolist()]
    marker_id, sg_i, wn_i = vals[0], vals[1], vals[2]
    if marker_id != 12 or sg_i not in (0, 1) or wn_i not in (0, 1):
        raise ValueError(
            "Unsupported FlashRelay checkpoint format; "
            "only raw unfused checkpoints from this architecture are supported."
        )
    return bool(sg_i), bool(wn_i)


class FlashRelay(nn.Module):
    """FlashRelay 2x super-resolution Transformer with native-lattice contour reconstruction."""

    scale = 2
    unit = 4
    dim = 128
    compile_fullgraph = True
    compile_dynamic = False

    @property
    def compile_cache_key_tag(self) -> str:
        return "flashrelay-" + ("check" if self.use_check else "full")

    def __init__(
        self,
        scale: int = 2,
        use_check: bool = False,
        chroma_path: str = "",
        chroma_detach: bool = False,
        head: str = "contour",
    ) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError("FlashRelay supports scale=2 only")

        self.g5_roles = dict(_G5_IET_ROLES)
        self._cuda_accel_ready = bool(_CUDA_ACCEL is not None and _CUDA_ACCEL.is_available())
        self._check = False
        self.use_check = use_check
        self._slow_gains_folded = False
        self._wn_folded = False

        self.mean: Tensor
        self.register_buffer("mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False)
        self._flashrelay_schema: Tensor
        self.register_buffer("_flashrelay_schema", torch.tensor([12, 0, 0], dtype=torch.int32), persistent=True)

        # Dual-origin stem
        self.stem_full = nn.Conv2d(3, 16, 3, padding=1)
        self.stem_pack = nn.Conv2d((3 + 16) * 4, 128, 3, padding=1)

        # 33-block trunk (G0-G4)
        self.groups = nn.ModuleList(
            [
                FlashRelayGroup(
                    specs,
                    dim=128,
                    ffn_dim=128,
                    mid_conv=(gi in _TRUNK_MID_CONV),
                    iet_roles=_TRUNK_IET_ROLES.get(gi),
                    qk_norm=True,
                    bounded_wn=True,
                    pos_bound=True,
                    rms_cond=True,
                    smooth_q_blocks={bi: fh for (g_i, bi), fh in _SMOOTH_Q_SPECS.items() if g_i == gi},
                )
                for gi, specs in enumerate(_TRUNK_SPECS)
            ]
        )

        # Origin-(1,1) side stream and regional Flash-ATD at G4
        self.cross_g0 = PhaseCrossing(128, rms_cond=True)
        self.cross_g2 = PhaseCrossing(128, rms_cond=True)
        self.side_norm_g4 = LayerNorm32(128)
        self.side_ffn_g4 = SpatialGatedFFN(128, 128)
        self.cross_g4 = PhaseCrossing(128, rms_cond=True)
        self.rev_proj_g2 = nn.Linear(128, 128)
        self.rev_proj_g4 = nn.Linear(128, 128)
        self.atd_g4 = RegionalFlashATD(
            128,
            n_slots=64,
            dict_gain=1.0,
            tau_gain=1.0,
            gate_gain=1.0,
            tau_max=_ATD_TAU_MAX,
            gate_bound=_ATD_GATE_BOUND,
        )

        # 13-block synthesis stage (G5) with LR feature-chart bridge and 3-tap readout
        self.mid_conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.chart_d = nn.Linear(128, 128, bias=False)
        self.chart_e = nn.Linear(16, 32, bias=False)
        self.g5_blocks = nn.ModuleList(
            [
                BifocalBlock(
                    dim=128,
                    ffn_dim=128,
                    n_near=n_near,
                    near_shift=near_shift,
                    far_shift=far_shift,
                    far_window=64 if idx in _G5_IET_ROLES else 32,
                    qk_norm=True,
                    bounded_wn=True,
                    pos_bound=True,
                )
                for idx, (n_near, near_shift, far_shift) in enumerate(_G5_SPEC)
            ]
        )
        self.synth_0 = nn.Linear(128, 128, bias=False)
        self.synth_1 = nn.Linear(128, 128, bias=False)
        self.g5_proj13 = nn.Linear(128, 128, bias=False)
        self.cell2_theta = nn.Parameter(torch.zeros(1))
        self.conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.conv_after = nn.Conv2d(128, 128, 3, padding=1)

        # Serial refinement pair on the joint synthesis state (no separate RGB write)
        self.refine = nn.ModuleList(
            [
                BifocalBlock(
                    dim=128, ffn_dim=128, n_near=2, near_shift=0, far_shift=False,
                    qk_norm=True, bounded_wn=True, pos_bound=True,
                ),
                BifocalBlock(
                    dim=128, ffn_dim=128, n_near=2, near_shift=4, far_shift=True,
                    qk_norm=True, bounded_wn=True, pos_bound=True,
                ),
            ]
        )

        self._init_trunk_weights()
        self.gain_counts = _apply_bounded_conditioning(self, gain=_SLOW_GAIN, pos_bound=True, scale_weights=True)

        # Native-lattice reconstruction head (constructed after trunk conditioning)
        if head not in ("contour", "transpose", "nearest"):
            raise ValueError(f"head must be 'contour', 'transpose' or 'nearest', got {head!r}")
        if head != "contour" and chroma_path:
            raise ValueError("chroma_path needs the contour head")
        self.finish = ContourHead() if head == "contour" else TransposeHead(nearest=head == "nearest")
        if chroma_path not in ("", "add", "only", "rgb"):
            raise ValueError(f"chroma_path must be '', 'add', 'only' or 'rgb', got {chroma_path!r}")
        self.chroma_only = chroma_path == "only"  # drop the transport's colour, keep its luma
        self.chroma_detach = chroma_detach  # the colour path learns, but doesn't train the body

        # Keep both side-to-primary returns and regional ATD gate open on the first backward.
        with torch.no_grad():
            for proj in (self.rev_proj_g2, self.rev_proj_g4):
                nn.init.eye_(proj.weight)
                proj.weight.mul_(1.0 / 32.0)
            self.atd_g4.gate.fill_(1.0 / 32.0)
        # Last, so that it keeps PyTorch's default initialisation
        self.chroma = ChromaPath(rgb=chroma_path == "rgb") if chroma_path else None

    def _init_trunk_weights(self) -> None:
        _init_linear_and_ln(self)
        for mod in self.modules():
            if isinstance(mod, BifocalBlock) and mod.smooth_q_gate is not None:
                nn.init.zeros_(mod.smooth_q_gate.weight)
                if mod.smooth_q_gate.bias is not None:
                    nn.init.zeros_(mod.smooth_q_gate.bias)

        for proj in (self.chart_d, self.synth_0, self.synth_1, self.g5_proj13):
            nn.init.eye_(proj.weight)
        with torch.no_grad():
            eye16 = torch.eye(16, dtype=self.chart_e.weight.dtype, device=self.chart_e.weight.device)
            self.chart_e.weight.copy_(torch.cat((eye16, -eye16), dim=0) * (1.0 / math.sqrt(2.0)))

        for g in self.groups:
            assert isinstance(g, FlashRelayGroup)
            nn.init.zeros_(g.conv.weight)
            if g.conv.bias is not None:
                nn.init.zeros_(g.conv.bias)
            if g.mid_conv is not None:
                nn.init.zeros_(g.mid_conv.weight)
                if g.mid_conv.bias is not None:
                    nn.init.zeros_(g.mid_conv.bias)

        for mod in (self.mid_conv_g5, self.conv_g5, self.rev_proj_g2, self.rev_proj_g4):
            nn.init.zeros_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    @property
    def use_check(self) -> bool:
        return self._check

    @use_check.setter
    def use_check(self, value: bool) -> None:
        if value and _CUDA_ACCEL is not None:
            _CUDA_ACCEL.enable_checkpoint_compile()
        self._check = bool(value)

    def _require_coherent_weights(self) -> None:
        folded = self._slow_gains_folded
        if isinstance(self.finish, ContourHead) and isinstance(self.finish.commands, SpectralConv2d) == folded:
            raise RuntimeError("Partially folded FlashRelay model. Reload raw weights.")
        if folded != self._wn_folded:
            raise RuntimeError("Partially folded FlashRelay model. Reload raw weights.")

    def _save_to_state_dict(self, destination: dict[str, Any], prefix: str, keep_vars: bool) -> None:
        self._require_coherent_weights()
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        marker = state_dict.get(prefix + "_flashrelay_schema")
        if (
            not isinstance(marker, Tensor)
            or marker.dtype != torch.int32
            or marker.tolist() != [12, 0, 0]
            or self._slow_gains_folded
        ):
            raise ValueError(
                "Load only raw unfused FlashRelay checkpoints into an unfused model"
            )
        # Enforce exact raw key, shape, and dtype set even when caller passes strict=False.
        expected = self.state_dict(prefix=prefix)
        if expected.keys() != state_dict.keys():
            raise ValueError("Expected the complete raw FlashRelay parameter set")
        for key, tensor in expected.items():
            src = state_dict[key]
            if (
                not isinstance(src, Tensor)
                or src.shape != tensor.shape
                or src.dtype != tensor.dtype
            ):
                raise ValueError(f"Incompatible tensor for {key}")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, Any],
        *,
        scale: int = 2,
        use_check: bool = False,
    ) -> FlashRelay:
        """Instantiate FlashRelay and strictly load a raw unfused state dict."""
        norm = normalize_state_dict(state_dict)
        resolve_checkpoint_schema(norm)
        model = cls(scale=scale, use_check=use_check)
        model.load_state_dict(norm, strict=True)
        return model

    def _apply(self, fn: Any, recurse: bool = True) -> FlashRelay:
        super()._apply(fn, recurse)
        if self.training and self.mean.is_cuda and _CUDA_ACCEL is not None:
            self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))
        return self

    def train(self, mode: bool = True) -> FlashRelay:
        if mode and self._slow_gains_folded:
            raise RuntimeError("Use raw weights to train; prepare_for_export is irreversible")
        super().train(mode)
        if (
            mode
            and self.mean.is_cuda
            and _CUDA_ACCEL is not None
            and not self._cuda_accel_ready
        ):
            self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))
        return self

    def prepare_for_compile(
        self,
        input_shape: tuple[int, ...] | None = None,
        input_dtype: torch.dtype | None = None,
    ) -> None:
        del input_shape, input_dtype
        if self.use_check and _CUDA_ACCEL is not None:
            _CUDA_ACCEL.enable_checkpoint_compile()
        if self.mean.is_cuda:
            _get_seed_offsets(self.mean.device)
            if _CUDA_ACCEL is not None:
                self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))
                if self._cuda_accel_ready:
                    _CUDA_ACCEL.prewarm_device_tables(self.mean.device, _SEED_OFFSETS)

    @torch.no_grad()
    def fold_for_export(self) -> FlashRelay:
        """Fold SlowGain, bounded LayerNorm, and spectral Conv2d/Linear factors into plain weights."""
        _fold_slow_gain_wrappers(self)
        self.atd_g4.fold_all_gains()
        for m in self.modules():
            if isinstance(m, BifocalBlock) and m.wn_gain is not None and m.bounded_wn:
                g_eff = m.effective_wn_gain()
                assert g_eff is not None
                m.wn_gain.data.copy_(g_eff.to(m.wn_gain.dtype))
                m.bounded_wn = False
        self.gain_counts = {}
        self._slow_gains_folded = True
        self._flashrelay_schema[1] = 1
        return self

    @torch.no_grad()
    def fold_weight_norms(self) -> FlashRelay:
        """Fold per-row Q/K/Gate weight norms into `qkvg.weight`."""
        for m in self.modules():
            if isinstance(m, BifocalBlock) and m.wn_gain is not None:
                w = m.qkvg.weight
                wf = w.float()
                g = m.effective_wn_gain()
                assert g is not None
                wf[:192] = wf[:192] * (g[:192] / torch.linalg.vector_norm(wf[:192], dim=1).clamp_min(1e-6)).unsqueeze(1)
                wf[320:448] = wf[320:448] * (
                    g[192:320] / torch.linalg.vector_norm(wf[320:448], dim=1).clamp_min(1e-6)
                ).unsqueeze(1)
                w.copy_(wf.to(w.dtype))
                m.wn_gain = None
                m.bounded_wn = False
        self._wn_folded = True
        self._flashrelay_schema[2] = 1
        return self

    @torch.no_grad()
    def prepare_for_export(self) -> FlashRelay:
        """Fold all training parameterizations in-place on a private eval copy (idempotent)."""
        if self.training:
            raise RuntimeError("Prepare a private eval copy for export")
        self._require_coherent_weights()
        if not self._slow_gains_folded:
            self.fold_for_export()
            self.fold_weight_norms()
        self._require_coherent_weights()
        return self

    def _features(self, xp: Tensor, fast: bool, check: bool) -> tuple[Tensor, Tensor, Tensor]:
        feat = xp - self.mean.to(xp.dtype)
        full = F.gelu(self.stem_full(feat))
        both = torch.cat((feat, full), 1)
        first = self.stem_pack(F.pixel_unshuffle(both, 2))
        state = first.permute(0, 2, 3, 1).contiguous()
        side = self.stem_pack(_pack_origin11_nchw(both)).permute(0, 2, 3, 1).contiguous()
        helpers = sys.modules[__name__]
        for i, group in enumerate(self.groups):
            state = (
                _CUDA_ACCEL._run_group(group, state, check, helpers)
                if fast and _CUDA_ACCEL is not None
                else group(state, use_check=check)
            )
            if i == 0:
                side = _cross(self.cross_g0, side, state, fast)
            elif i == 2:
                side = _cross(self.cross_g2, side, state, fast)
                state = state + self.rev_proj_g2(_from_side(side))
            elif i == 4:
                if fast and _CUDA_ACCEL is not None:
                    side = side + _CUDA_ACCEL._fast_ffn(
                        self.side_ffn_g4, _CUDA_ACCEL._fast_ln128(self.side_norm_g4, side)
                    )
                else:
                    side = side + self.side_ffn_g4(self.side_norm_g4(side))
                side = _cross(self.cross_g4, side, state, fast)
                state = state + self.rev_proj_g4(_from_side(side))
                state = (
                    _CUDA_ACCEL._fast_atd_forward(self.atd_g4, state, helpers)
                    if fast and _CUDA_ACCEL is not None
                    else self.atd_g4(state)
                )
        y = _conv_skip(self.mid_conv_g5, state, fast)
        dy = F.pixel_shuffle(self.chart_d(y).permute(0, 3, 1, 2), 2)
        ef = self.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z = F.pixel_unshuffle(dy + ef, 2).permute(0, 2, 3, 1).contiguous()
        cur = z
        h1 = h2 = u = z
        seed = reuse = None
        chained = fast and not check and _CUDA_ACCEL is not None
        if chained:
            cur, (h1, h2, u) = _CUDA_ACCEL._run_blocks(self.g5_blocks, self.g5_roles, z, (3, 7, 11), helpers)
        for i, blk in enumerate(() if chained else self.g5_blocks):
            assert isinstance(blk, BifocalBlock)
            role = self.g5_roles.get(i, "std")
            if role == "std":
                cur = _block(blk, cur, fast, check)
            else:
                if fast and _CUDA_ACCEL is not None:
                    cur, seed, ids = _CUDA_ACCEL._fast_iet_block(
                        blk, cur, role, seed, reuse, check, helpers
                    )
                else:
                    fn = _run_iet_block_ckpt if check else _run_iet_block
                    cur, seed, ids = fn(blk, cur, role, seed, reuse)
                if role in ("seed", "explore"):
                    reuse = ids
            if i == 3:
                h1 = cur
            elif i == 7:
                h2 = cur
            elif i == 11:
                u = cur
        a = (0.5 * torch.tanh(self.cell2_theta)).to(u.dtype)
        d = 0.5 * (h2 + u) - z + (0.5 * a) * (u - h2)
        g = (
            y
            + 0.5 * (self.synth_0(h1 - z) + self.synth_1(d))
            + 0.25 * self.g5_proj13(cur - u)
        )
        g = _conv_skip(self.conv_g5, g, fast)
        return g, full, first

    def forward(self, x: Tensor) -> Tensor:
        grad = self.training and torch.is_grad_enabled()
        fast = (
            self._cuda_accel_ready
            and _CUDA_ACCEL is not None
            and grad
            and x.is_cuda
            and self.stem_full.weight.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        h, w = x.shape[-2:]
        dh, dw = (-h) % 4, (-w) % 4
        xp = x
        if dh or dw:
            xp = F.pad(
                x,
                (0, dw, 0, dh),
                mode="reflect" if min(h - dh, w - dw) > 0 else "replicate",
            )
        g, full, first = self._features(xp, fast, grad and self.use_check)
        rms = (
            partial(_CUDA_ACCEL._fast_rms_cond, cdim=3, helpers=sys.modules[__name__])
            if fast and _CUDA_ACCEL is not None
            else _rms_cond_nhwc
        )
        body = self.conv_after(rms(g).permute(0, 3, 1, 2)) + first
        colour = None if self.chroma is None else self.chroma(body.detach() if self.chroma_detach else body, h * 2, w * 2)
        body = body.permute(0, 2, 3, 1).contiguous()
        chained = fast and not (grad and self.use_check) and _CUDA_ACCEL is not None
        if chained:
            body, _ = _CUDA_ACCEL._run_blocks(self.refine, {}, body, (), sys.modules[__name__])
        for blk in () if chained else self.refine:
            assert isinstance(blk, BifocalBlock)
            body = _block(blk, body, fast, grad and self.use_check)
        body = rms(body).permute(0, 3, 1, 2)
        if isinstance(self.finish, TransposeHead):
            return self.finish(body, h * 2, w * 2).to(x.dtype)
        detail = self.finish(body, full, x)
        with torch.autocast(x.device.type, enabled=False):
            base = F.interpolate(x.float(), scale_factor=2, mode="bicubic", align_corners=False)
            detail = detail.float()
            if colour is not None:
                if self.chroma_only:
                    luma = 0.299 * detail[:, :1] + 0.587 * detail[:, 1:2] + 0.114 * detail[:, 2:]
                    detail = luma.expand(-1, 3, -1, -1)
                detail = detail + colour
            return (base + detail).to(x.dtype)


# ---------------------------------------------------------------------------
# 10. Public Factory and Optional traiNNer Registration
# ---------------------------------------------------------------------------


def flashrelay(
    scale: int = 2,
    use_check: bool = False,
    chroma_path: str = "",
    chroma_detach: bool = False,
    head: str = "contour",
) -> FlashRelay:
    """FlashRelay 2x super-resolution model."""
    return FlashRelay(
        scale=scale, use_check=use_check, chroma_path=chroma_path, chroma_detach=chroma_detach, head=head
    )


try:
    from traiNNer.utils.registry import ARCH_REGISTRY
except ModuleNotFoundError as error:
    if error.name not in {"traiNNer", "traiNNer.utils", "traiNNer.utils.registry"}:
        raise
else:
    if not callable(getattr(ARCH_REGISTRY, "_obj_map", {}).get("flashrelay")):
        ARCH_REGISTRY.register(flashrelay)
