"""FlashRelay: dual-origin bifocal super-resolution Transformer with tile-routed context.

RGB input (B, 3, H, W) produces (B, 3, 2*H, 2*W) for scale=2. The model packs 2x2
input neighborhoods into two half-resolution PixelUnshuffle-2 (PU2) streams at origins
(0, 0) and (1, 1), combines W8+W32 bifocal attention with stationary 2D Fourier bias,
adds nine tile-routed Flash-IET blocks and one regional Flash-ATD block, and refines
high-frequency structure through a two-block exit tower and Haar phase head.

Model geometry:
    Width           128 channels (4 heads: d_qk=24 + 8 Fourier dims, d_v=32; FFN 128)
    Trunk (G0-G4)   33 blocks across 5 groups: depths (7, 6, 7, 6, 7)
    Synthesis (G5)  13 blocks with a 3-tap residual readout
    Exit tower      2 blocks feeding a luma/chroma-separated Haar sub-pixel detail head
    Total           48 active blocks (8.763M folded parameters; 8.765M legacy v1)

Training and export:
    Low-fan-in structural weights (3x3 depthwise convs, far Fourier amplitudes, and
    stem_full) use SlowGain x4 reparameterization during training (exact identity at
    step 0), paired with smooth positive gain bounds and Schatten-8 spectral caps.
    Before inference or export, call `prepare_for_export()` on an eval copy to fold
    all SlowGain factors, gain bounds, spectral caps, weight norms, and detail-head
    branches losslessly into plain tensors. Keep the unfolded checkpoint for training.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
_V2_GAIN_SPAN = 1.5
_V2_RESIDUAL_RHO = 2.0
_V2_TAIL_RHO = 4.0
_V3_GAIN_LO = 0.1
_V3_GAIN_HI = 2.5
_V3_GAIN_SPAN = _V3_GAIN_HI - _V3_GAIN_LO
_V3_GAIN_INV_SLOPE = 1.0 / 0.5625
_V3_GAIN_BIAS = math.log(0.6)
_V3_CHART_E_RHO = 8.0
_V3_ATD_GATE_BOUND = 3.0
_V3_ATD_TAU_MAX = 16.0
_V3_ATD_TAU_INIT = math.log(4.0 / (_V3_ATD_TAU_MAX - 4.0))
_V3_TAIL_LINEAR_BLEND = 0.25
_V3_SMOOTH_Q_SPECS: dict[tuple[int, int], int] = {(1, 2): 0}

# High-gain legacy v1 blocks protected in full FP32 during low-precision training (train-only).
_FP32_G0_BLOCKS: frozenset[int] = frozenset((0, 1, 2))
_FP32_G5_BLOCKS: frozenset[int] = frozenset((0,))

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


def _rms_cond_nhwc(x: Tensor) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) in FP32 (NHWC)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        y = xf * torch.rsqrt(1.0 + xf.square().mean(dim=-1, keepdim=True))
    return y.to(x.dtype)


def _rms_cond_nchw(x: Tensor) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) in FP32 (NCHW)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        y = xf * torch.rsqrt(1.0 + xf.square().mean(dim=1, keepdim=True))
    return y.to(x.dtype)


def _qk_bound_norm(qkvg: Tensor) -> Tensor:
    """Per-token, per-head bounded Q/K content normalization before Fourier concat and IET routing."""
    qk = qkvg[..., :192]
    vg = qkvg[..., 192:]
    with torch.amp.autocast(device_type=qkvg.device.type, enabled=False):
        qkf = qk.float().view(*qk.shape[:-1], 8, 24)
        inv = _SQRT_2 * torch.rsqrt(1.0 + qkf.square().mean(dim=-1, keepdim=True))
        qk_hat = (qkf * inv).reshape_as(qk).to(qkvg.dtype)
    return torch.cat((qk_hat, vg), dim=-1)


def _apply_q_gain(qkvg: Tensor, p: Tensor) -> Tensor:
    """Experimental: scale each head's normalized Q (the first 96 channels, 4 heads of 24) by
    4**tanh(p), in (1/4, 4) and 1 at init."""
    q, rest = qkvg[..., :96], qkvg[..., 96:]
    g = torch.pow(4.0, torch.tanh(p.float())).to(q.dtype)
    q = (q.unflatten(-1, (4, 24)) * g[:, None]).flatten(-2)
    return torch.cat((q, rest), dim=-1)


def _q_gain_load_pre_hook(module: nn.Module, state_dict: dict[str, Any], prefix: str, *_args: Any) -> None:
    """Keep `qk_gain` checkpoints and models matched on every load path, strict or not, also when
    this model is a submodule (e.g. an RVSR backbone). A checkpoint with per-head Q gains is refused
    by a model without them (dropping them would silently change the function); a checkpoint
    without them loads into a model with them as gain 1 (q_gain = 0), which is the same function."""
    own = {n: p for n, p in module.named_parameters() if n.endswith("q_gain")}
    theirs = [k for k in state_dict if k.startswith(prefix) and k.endswith(".q_gain")]
    if theirs and not own:
        raise ValueError(
            f"{type(module).__name__}: the checkpoint was trained with qk_gain ({len(theirs)} per-head Q "
            "gains) but this model has none; build it with `qk_gain: true`."
        )
    if own and not theirs:
        for n, p in own.items():
            state_dict[prefix + n] = torch.zeros_like(p)


def _chan_attn_load_pre_hook(module: nn.Module, state_dict: dict[str, Any], prefix: str, *_args: Any) -> None:
    """A checkpoint without channel attention loads into a model with it at its zero-output init (the same
    function). The reverse fails the strict load on the extra keys."""
    new = re.compile(r"chan_attn\.|groups\.\d+\.chan\.")
    own = {n: p for n, p in module.named_parameters() if new.match(n)}
    if own and not any(k.startswith(prefix) and new.match(k[len(prefix):]) for k in state_dict):
        if any(isinstance(m, ChannelBlock) and m.gate_init for m in module.modules()):
            raise ValueError("chan_gate_init > 0 is for training from scratch; this checkpoint has no channel blocks.")
        for n, p in own.items():
            state_dict[prefix + n] = p.detach().clone()


def _pos_bound_gain(g: Tensor) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, 2.5) with exact f(1)=1, f'(1)=1."""
    return _V3_GAIN_LO + _V3_GAIN_SPAN * torch.sigmoid((g - 1.0) * _V3_GAIN_INV_SLOPE + _V3_GAIN_BIAS)


def _tail_act(x: Tensor, linear_blend: float) -> Tensor:
    if linear_blend == 0.0:
        return F.gelu(x)
    return (1.0 - linear_blend) * F.gelu(x) + linear_blend * x


def _apply_smooth_q_w32(qkvg: Tensor, y: Tensor, gate_lin: nn.Linear, head_idx: int) -> Tensor:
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
        q_new = ((1.0 - lam) * q_h.float() + lam * q_bar_full).to(qkvg.dtype)
    return torch.cat((qkvg[..., :c0], q_new, qkvg[..., c1:]), dim=-1)


def _spectral_bound_weight(w_raw: Tensor, rho: float) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||Conv_W||_{2->2} <= rho (folded at export)."""
    with torch.amp.autocast(device_type=w_raw.device.type, enabled=False):
        wf = w_raw.float()
        k = math.sqrt(float(wf.shape[2] * wf.shape[3]))
        mat = wf.reshape(wf.shape[0], -1)
        scale = mat.abs().amax().clamp_min(1e-12)
        ms = mat / scale
        gram = ms @ ms.t()
        g2 = gram @ gram
        u = (k * scale) * g2.square().sum().clamp_min(1e-30).pow(0.125)
        r = u / float(rho)
        m = torch.maximum(torch.ones_like(r), r)
        denom = m * ((1.0 / m).pow(8) + (r / m).pow(8)).pow(0.125)
        w_eff = wf / denom
    return w_eff.to(w_raw.dtype)


def _spectral_bound_linear_weight(w_raw: Tensor, rho: float) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||W||_2 <= rho for 2D linear weights."""
    with torch.amp.autocast(device_type=w_raw.device.type, enabled=False):
        wf = w_raw.float()
        scale = wf.abs().amax().clamp_min(1e-12)
        ms = wf / scale
        gram = (ms.t() @ ms) if ms.shape[0] > ms.shape[1] else (ms @ ms.t())
        g2 = gram @ gram
        u = scale * g2.square().sum().clamp_min(1e-30).pow(0.125)
        r = u / float(rho)
        m = torch.maximum(torch.ones_like(r), r)
        denom = m * ((1.0 / m).pow(8) + (r / m).pow(8)).pow(0.125)
        w_eff = wf / denom
    return w_eff.to(w_raw.dtype)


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
        self.q_gain: nn.Parameter | None = None
        self.bounded_wn = bool(bounded_wn)
        self.pos_bound = bool(pos_bound)
        self.wn_span = float(_V2_GAIN_SPAN)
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
                return _pos_bound_gain(g)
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
        out = _qk_bound_norm(qkvg) if self.qk_norm else qkvg
        return _apply_q_gain(out, self.q_gain) if self.q_gain is not None else out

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
            qkvg = _apply_smooth_q_w32(qkvg, y, self.smooth_q_gate, self.n_near + self.smooth_q_far_head)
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
def _select_top3_lex(
    dq: Tensor,
    dk: Tensor,
    cand_ids: Tensor,
    tw: int,
    loc_lambda: float,
    *,
    exact_ties: bool = False,
) -> Tensor:
    """Deterministic top-3 donor tile selection with lexicographic tie-breaking plus self."""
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
    if exact_ties:
        # In FP32, 1e-6 / nt can fall below ULP(1.0) on tied unit-cosine donors.
        score = dots.double() - loc_lambda * dist.double() - safe_ids.double() * (1e-6 / max(nt, 1))
    else:
        score = dots - loc_lambda * dist - safe_ids.float() * (1e-6 / max(nt, 1))
    score = score.masked_fill(~valid, -1e9)

    top_idx = torch.topk(score, k=3, dim=-1, largest=True, sorted=True).indices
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
    exact_ties: bool = False,
) -> Tensor:
    bsz, nf, nt, _ = dq.shape
    if exact_ties:
        m_non = seed_mass[..., 1:4].double() - seed_ids[..., 1:4].double() * (1e-6 / max(nt, 1))
    else:
        m_non = seed_mass[..., 1:4].float() - seed_ids[..., 1:4].float() * (1e-6 / max(nt, 1))
    top2_slot = torch.topk(m_non, k=2, dim=-1, largest=True, sorted=True).indices + 1
    n12 = torch.gather(seed_ids, -1, top2_slot)

    flat_seed = seed_ids.reshape(bsz * nf, nt, 4)
    n1_list = torch.gather(
        flat_seed, 1, n12[..., 0].reshape(bsz * nf, nt, 1).expand(-1, -1, 4)
    ).reshape(bsz, nf, nt, 4)
    n2_list = torch.gather(
        flat_seed, 1, n12[..., 1].reshape(bsz * nf, nt, 1).expand(-1, -1, 4)
    ).reshape(bsz, nf, nt, 4)
    cand_ids = torch.cat((seed_ids[..., 1:4], n1_list, n2_list), dim=-1)
    return _select_top3_lex(dq, dk, cand_ids, tw, _EXPLORE_LOC_LAMBDA, exact_ties=exact_ties)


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


def _trunk_layout(
    keep: Sequence[Sequence[int]],
) -> tuple[
    tuple[tuple[tuple[int, int, bool], ...], ...], dict[int, dict[int, str]], dict[tuple[int, int], int]
]:
    """Trunk block specs, Flash-IET roles and smooth-Q heads of the kept blocks, renumbered; empty = all."""
    if not keep:
        return _TRUNK_SPECS, _TRUNK_IET_ROLES, _V3_SMOOTH_Q_SPECS
    if len(keep) != len(_TRUNK_SPECS):
        raise ValueError(f"FlashRelay: trunk_keep needs {len(_TRUNK_SPECS)} groups, got {len(keep)}")
    specs: list[tuple[tuple[int, int, bool], ...]] = []
    roles: dict[int, dict[int, str]] = {}
    smooth_q: dict[tuple[int, int], int] = {}
    for gi, (group, full) in enumerate(zip(keep, _TRUNK_SPECS, strict=True)):
        ids = [int(i) for i in group]
        if not ids or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= len(full):
            raise ValueError(f"FlashRelay: trunk_keep[{gi}] must be increasing indices in 0-{len(full) - 1}, got {ids}")
        if gi in _TRUNK_MID_CONV and len(ids) < 3:
            raise ValueError(f"FlashRelay: trunk_keep[{gi}] needs at least 3 blocks (the group's middle conv)")
        got = {new: _TRUNK_IET_ROLES.get(gi, {})[old] for new, old in enumerate(ids) if old in _TRUNK_IET_ROLES.get(gi, {})}
        if got and next(iter(got.values())) != "seed":
            raise ValueError(f"FlashRelay: trunk_keep[{gi}] keeps tile-routed blocks without their seed block")
        specs.append(tuple(full[i] for i in ids))
        roles[gi] = got
        smooth_q.update({(gi, new): _V3_SMOOTH_Q_SPECS[gi, old] for new, old in enumerate(ids) if (gi, old) in _V3_SMOOTH_Q_SPECS})
    return tuple(specs), roles, smooth_q


# ---------------------------------------------------------------------------
# 5. Residual Trunk Groups and Dual-Origin Crossing
# ---------------------------------------------------------------------------


class ImageChannelAttention(nn.Module):
    """Residual channel self-attention over the whole image (as in DAT): each head's channel-by-channel
    attention comes from the features' covariance over all tokens, the image-wide context the windowed
    blocks lack. NHWC; zero-output init. The covariance is accumulated in FP32."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.nh = num_heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.temp = nn.Parameter(torch.full((num_heads, 1, 1), 2.0))
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        b, h, w, c = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, h * w, 3, self.nh, c // self.nh).permute(2, 0, 3, 4, 1).unbind(0)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
            attn = F.softmax((q @ k.transpose(-2, -1)) * self.temp.float(), dim=-1)
        y = (attn.to(v.dtype) @ v).permute(0, 3, 1, 2).reshape(b, h, w, c)
        return x + self.proj(y).to(x.dtype)


class _GramF32(torch.autograd.Function):
    """q @ k for half-precision q, k with FP32 accumulation and result, without FP32 copies of q and k. The
    FP32 gradient goes back as two half-precision products (its high and low halves)."""

    @staticmethod
    def forward(ctx: Any, q: Tensor, k: Tensor) -> Tensor:
        ctx.save_for_backward(q, k)
        return torch.bmm(q, k, out_dtype=torch.float32)

    @staticmethod
    def backward(ctx: Any, dg: Tensor) -> tuple[Tensor, Tensor]:
        q, k = ctx.saved_tensors
        hi = dg.to(q.dtype)
        lo = (dg - hi.float()).to(q.dtype)
        kt, qt = k.transpose(1, 2), q.transpose(1, 2)
        f32 = torch.float32
        dq = torch.bmm(hi, kt, out_dtype=f32) + torch.bmm(lo, kt, out_dtype=f32)
        dk = torch.bmm(qt, hi, out_dtype=f32) + torch.bmm(qt, lo, out_dtype=f32)
        return dq.to(q.dtype), dk.to(k.dtype)


class ChannelBlock(nn.Module):
    """DAT-style channel block (NHWC): channel self-attention over the whole image on its own q, k, v plus a
    depthwise-conv branch gated by the attention output, then an FFN. Both residuals go through
    per-channel gates that start at `gate_init`. At 0 the block loads into a trained model as the identity,
    and a gain on the gates and the attention temperature lets Adam move them at fine-tune learning rates.
    From scratch, start them open: a trained trunk hardly recruits blocks that start closed."""

    def __init__(self, dim: int, num_heads: int = 4, gate_init: float = 0.0) -> None:
        super().__init__()
        self.nh = num_heads
        self.gate_init = float(gate_init)
        self.gain = 1.0 if gate_init else 10.0
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.temp = nn.Parameter(torch.full((num_heads, 1, 1), 3.0 / self.gain))
        self.proj = nn.Linear(dim, dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.sg = nn.Linear(dim, 1)
        self.gate1 = nn.Parameter(torch.full((dim,), self.gate_init))
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SpatialGatedFFN(dim, dim)
        self.gate2 = nn.Parameter(torch.full((dim,), self.gate_init))

    def attend(self, y: Tensor) -> Tensor:
        b, h, w, c = y.shape
        n, nh, d = h * w, self.nh, c // self.nh
        q, k, v = self.qkv(y).view(b, n, 3, nh, d).unbind(2)
        q = q.permute(0, 2, 3, 1).reshape(b * nh, d, n)
        k = k.transpose(1, 2).reshape(b * nh, n, d)
        v = v.transpose(1, 2).reshape(b * nh, n, d)
        f32 = torch.float32
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            # cosine similarity of the channels, with the norms and products accumulated in FP32
            qn = torch.linalg.vector_norm(q, dim=2, keepdim=True, dtype=f32).clamp_min(1e-12)
            kn = torch.linalg.vector_norm(k, dim=1, keepdim=True, dtype=f32).clamp_min(1e-12)
            half = q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
            gram = _GramF32.apply(q, k) if half else torch.bmm(q.float(), k.float())
            sim = (gram / (qn * kn)).view(b, nh, d, d) * (self.temp.float() * self.gain)
            attn = F.softmax(sim, dim=-1).view(b * nh, d, d)
            out = torch.bmm(v, attn.transpose(1, 2).to(v.dtype))
        return out.view(b, nh, n, d).transpose(1, 2).reshape(b, h, w, c)

    def forward(self, x: Tensor) -> Tensor:
        y = self.norm1(x)
        a = self.attend(y)
        conv = F.gelu(self.dw(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)) * torch.sigmoid(self.sg(a))
        x = x + ((self.proj(a) + conv) * (self.gate1 * self.gain)).to(x.dtype)
        return x + (self.ffn(self.norm2(x)) * (self.gate2 * self.gain)).to(x.dtype)


class RestoreBlock(nn.Module):
    """NAFNet's block (NCHW): depthwise conv, SimpleGate and channel weights from the image-wide mean, then a gated FFN."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, 1)
        self.dw = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)
        self.sca = nn.Conv2d(dim, dim, 1)
        self.pw2 = nn.Conv2d(dim, dim, 1)
        self.gate1 = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.norm2 = nn.LayerNorm(dim)
        self.pw3 = nn.Conv2d(dim, dim * 2, 1)
        self.pw4 = nn.Conv2d(dim, dim, 1)
        self.gate2 = nn.Parameter(torch.ones(1, dim, 1, 1))

    @staticmethod
    def _norm(norm: nn.LayerNorm, x: Tensor) -> Tensor:
        return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.dw(self.pw1(self._norm(self.norm1, x))).chunk(2, dim=1)
        y = a * b
        y = y * self.sca(y.float().mean((2, 3), keepdim=True).to(y.dtype))  # FP32 accumulation of the image-wide mean
        x = x + (self.pw2(y) * self.gate1).to(x.dtype)
        a, b = self.pw3(self._norm(self.norm2, x)).chunk(2, dim=1)
        return x + (self.pw4(a * b) * self.gate2).to(x.dtype)


class RestoreUNet(nn.Module):
    """A small U-shaped branch beside the trunk (as GateR sets one beside its SR path), on the PU2 tokens' 1/2 and 1/4
    grids (1/4 and 1/8 of the input), where noise averages out and context is cheap. NHWC in and out; its output is
    added to the trunk state. Upsampling is bilinear, so stationary features can't stamp a fixed pattern."""

    def __init__(self, dim: int, blocks: Sequence[int], deep_dim: int = 256) -> None:
        super().__init__()
        if len(blocks) != 3 or min(blocks) < 1:
            raise ValueError(f"FlashRelay: restore_blocks needs 3 counts >= 1 (encoder, middle, decoder), got {list(blocks)}")
        enc, mid, dec = (int(n) for n in blocks)
        self.norm_in = nn.LayerNorm(dim)
        self.down1 = nn.Conv2d(dim, dim, 2, stride=2)
        self.enc = nn.Sequential(*(RestoreBlock(dim) for _ in range(enc)))
        self.down2 = nn.Conv2d(dim, deep_dim, 2, stride=2)
        self.mid = nn.Sequential(*(RestoreBlock(deep_dim) for _ in range(mid)))
        self.up2 = nn.Conv2d(deep_dim, dim, 1)
        self.dec = nn.Sequential(*(RestoreBlock(dim) for _ in range(dec)))
        self.up1 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[1:3]
        y = self.norm_in(x).permute(0, 3, 1, 2)
        if h % 4 or w % 4:
            y = F.pad(y, (0, -w % 4, 0, -h % 4), mode="replicate")
        skip = self.enc(self.down1(y))
        y = self.up2(self.mid(self.down2(skip)))
        y = self.dec(skip + F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = F.interpolate(self.up1(y), scale_factor=2, mode="bilinear", align_corners=False)
        return x + y[:, :, :h, :w].permute(0, 2, 3, 1).to(x.dtype)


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
        self.chan: nn.ModuleDict | None = None  # channel blocks by the index of the block they follow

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
                xc = _rms_cond_nhwc(x) if self.rms_cond else x
                x = x + self.mid_conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            if self.chan is not None and str(i) in self.chan:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                cb = self.chan[str(i)]
                x = _run_selective_ckpt(cb, x) if use_check else cb(x)
        if fp32_conv:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.float()
                xc = _rms_cond_nhwc(xf) if self.rms_cond else xf
                return xf + self.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if lowp_dtype is not None and x.dtype != lowp_dtype:
            x = x.to(lowp_dtype)
        xc = _rms_cond_nhwc(x) if self.rms_cond else x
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
            g_s = _rms_cond_nhwc(g_s)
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
        if self.gate_bound is not None:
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
        if self.gate_gain != 1.0 or self.gate_bound is not None:
            gf = self.gate.data.float() * self.gate_gain
            if self.gate_bound is not None:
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
# 7. Haar Sub-Pixel Detail Head
# ---------------------------------------------------------------------------


def _zero_sum_subpixel_detail(w: Tensor, b: Tensor | None) -> tuple[Tensor, Tensor | None]:
    """Project a conv feeding a 2x2 pixel_shuffle (out channel = rgb * 4 + sub-pixel) so the part that
    differs between the 4 sub-pixels has zero-sum 3x3 kernels and no bias: a locally constant input then
    gives the same value at all 4 sub-pixels (no fixed sub-pixel pattern). The block mean is unconstrained."""
    co, ci, kh, kw = w.shape
    w5 = w.view(co // 4, 4, ci, kh, kw)
    dc = w5.mean(1, keepdim=True)
    det = w5 - dc
    w_out = (dc + det - det.mean((3, 4), keepdim=True)).reshape(co, ci, kh, kw)
    b_out = None if b is None else b.view(co // 4, 4).mean(1, keepdim=True).expand(co // 4, 4).reshape(co)
    return w_out, b_out


def _box_mean(x: Tensor, k: int) -> Tensor:
    m = F.avg_pool2d(x, (1, k), 1, (0, k // 2), count_include_pad=False)
    return F.avg_pool2d(m, (k, 1), 1, (k // 2, 0), count_include_pad=False)


def _local_mean_removed(x: Tensor, k: int, tent: bool = False) -> Tensor:
    """x minus its k x k local mean (borders: mean over the pixels inside the image). Separable, so the
    cost grows with k, not k^2. `tent`: the mean is two box passes (a non-negative frequency response,
    so no period is amplified)."""
    m = _box_mean(x, k)
    return x - (_box_mean(m, k) if tent else m)


def _pu_detail_highpass(x: Tensor, k: int = 3, tent: bool = False) -> Tensor:
    """For an NCHW tensor about to be pixel-shuffled by 2 (channel = c * 4 + position): remove the local
    (3x3) mean of the part that differs between the 4 positions, so locally stationary features unpack
    to flat 2x2 blocks instead of a fixed lattice pattern. The 2x2 block mean is untouched."""
    b, c, h, w = x.shape
    x5 = x.reshape(b, c // 4, 4, h, w)
    dc = x5.mean(2, keepdim=True)
    det = (x5 - dc).reshape(b, c, h, w)
    det = _local_mean_removed(det, k, tent)
    return (dc + det.view(b, c // 4, 4, h, w)).reshape(b, c, h, w)


def _output_detail_highpass(r: Tensor, k: int) -> Tensor:
    """Grid fix on the x2 residual itself (NCHW output pixels): in each 4x4 cell (one PU2 token) the part
    that differs between the 16 positions loses its k x k (cells) local mean, so no path inside the
    network can leave a fixed output period-2 or period-4 pattern. The cell mean is untouched."""
    _, _, h, w = r.shape
    u = F.pixel_unshuffle(F.pad(r, (0, -w % 4, 0, -h % 4), mode="replicate"), 4)
    b, c, hh, ww = u.shape
    u5 = u.reshape(b, c // 16, 16, hh, ww)
    det = (u5 - u5.mean(2, keepdim=True)).reshape(b, c, hh, ww)
    return F.pixel_shuffle(u - _box_mean(det, k), 4)[:, :, :h, :w]


class SideTappedPhaseHead(nn.Module):
    """Sub-pixel detail head combining dual-origin side taps and exit-tower features.

    For v1/v2 (`split_chroma=False`), predicts 9 zero-DC RGB Haar AC channels.
    For v3 (`split_chroma=True`), partitions the 48 hidden channels into:
      - 32 luma Haar AC channels with learned 3x3 depthwise gate
      - 8 binomial-smoothed zero-luma chroma DC channels with binomial-smoothed gate
      - 8 smooth-gated zero-luma chroma Haar AC channels with binomial-smoothed gate
    All three branches fold algebraically into the exact same (48, 1, 3, 3) gate and
    (12, 48, 3, 3) output conv at TRT export (+0.000 ms overhead).
    """

    def __init__(
        self,
        dim: int = 128,
        tail_mid_ch: int = 32,
        stem_ch: int = 16,
        hid: int = 48,
        split_chroma: bool = False,
    ) -> None:
        super().__init__()
        self.hid = hid
        self.split_chroma = bool(split_chroma)
        # experimental: zero-sum 3x3 kernels and no bias on the Haar detail outputs, so a locally constant
        # input (the mean of the non-negative gated features) cannot stamp a fixed sub-pixel pattern
        self.zero_sum = False
        # grid fix (`grid_fix`): the Haar detail outputs see the gated features minus their k x k local
        # mean and have no bias, so stationary texture can't stamp a fixed 2x2 pattern (0 = off)
        self.mean_window = 0
        self.pu_window = 0  # PU2 side taps (in PU2 tokens); 0 = mean_window
        self.tent = False
        self.pu_zero_sum = False  # experimental: _pu_detail_highpass on the side taps
        self.side_tap = nn.Conv2d(dim, 64, 3, padding=1)
        self.in_conv = nn.Conv2d(tail_mid_ch + stem_ch + 16, 2 * hid, 3, padding=1)
        self.gate_norm = LayerNorm32(hid)
        if self.split_chroma:
            if hid != 48:
                raise ValueError(f"split_chroma SideTappedPhaseHead expects hid=48, got {hid}")
            self.gate_dw_luma = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.gate_smooth_scale = nn.Parameter(torch.ones(16))
            self.gate_smooth_bias = nn.Parameter(torch.zeros(16))
            self.out_y = nn.Conv2d(32, 3, 3, padding=1)
            self.out_cdc = nn.Conv2d(8, 2, 1, bias=True)
            self.out_cac = nn.Conv2d(8, 6, 3, padding=1)
            binom = torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
            ) * (1.0 / 16.0)
            haar_inv = torch.tensor(
                [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]],
                dtype=torch.float32,
            ) * 0.5
            chroma_basis = torch.tensor(
                [[1.0, 0.0], [-0.299 / 0.587, -0.114 / 0.587], [0.0, 1.0]],
                dtype=torch.float32,
            )
            self._binom_k: Tensor
            self._haar_inv: Tensor
            self._chroma_basis: Tensor
            self.register_buffer("_binom_k", binom.view(1, 1, 3, 3), persistent=False)
            self.register_buffer("_haar_inv", haar_inv, persistent=False)
            self.register_buffer("_chroma_basis", chroma_basis, persistent=False)
        else:
            self.gate_dw = nn.Conv2d(hid, hid, 3, padding=1, groups=hid)
            self.out_conv = nn.Conv2d(hid, 9, 3, padding=1)

    def tap_origin0(self, x_bhwc: Tensor) -> Tensor:
        p = self.side_tap(x_bhwc.permute(0, 3, 1, 2))
        return F.pixel_shuffle(self._pu(p), 2)

    def tap_origin11_fill(self, s_bhwc: Tensor, p0_lr: Tensor) -> Tensor:
        p = self.side_tap(s_bhwc.permute(0, 3, 1, 2))
        return _unpack_origin11_fill(self._pu(p), p0_lr)

    def _pu(self, p: Tensor) -> Tensor:
        if self.mean_window:
            return _pu_detail_highpass(p, self.pu_window or self.mean_window, self.tent)
        return _pu_detail_highpass(p) if self.pu_zero_sum else p

    def effective_gate_dw(self) -> tuple[Tensor, Tensor]:
        if not self.split_chroma:
            g = float(getattr(self.gate_dw, "dw_gain", 1.0))
            w = self.gate_dw.weight * g if g != 1.0 else self.gate_dw.weight
            assert self.gate_dw.bias is not None
            return w, self.gate_dw.bias
        g = float(getattr(self.gate_dw_luma, "dw_gain", 1.0))
        w_luma = self.gate_dw_luma.weight.float() * g if g != 1.0 else self.gate_dw_luma.weight.float()
        w_smooth = self.gate_smooth_scale.float().view(16, 1, 1, 1) * self._binom_k.to(
            device=self.gate_smooth_scale.device, dtype=torch.float32
        )
        assert self.gate_dw_luma.bias is not None
        return (
            torch.cat((w_luma, w_smooth), dim=0),
            torch.cat((self.gate_dw_luma.bias.float(), self.gate_smooth_bias.float()), dim=0),
        )

    def effective_haar_out(self) -> tuple[Tensor, Tensor]:
        if not self.split_chroma:
            w9 = self.out_conv.weight.float()
            if self.zero_sum:
                w9 = w9 - w9.mean((2, 3), keepdim=True)
            w9 = w9.view(3, 3, self.hid, 3, 3)
            assert self.out_conv.bias is not None
            b9 = self.out_conv.bias.float().view(3, 3) * (0.0 if self.zero_sum or self.mean_window else 1.0)
            wH, wV, wD = w9[:, 0], w9[:, 1], w9[:, 2]
            bH, bV, bD = b9[:, 0], b9[:, 1], b9[:, 2]
            w12 = 0.5 * torch.stack(
                (wH + wV + wD, -wH + wV - wD, wH - wV - wD, -wH - wV + wD), dim=1
            ).reshape(12, self.hid, 3, 3)
            b12 = 0.5 * torch.stack(
                (bH + bV + bD, -bH + bV - bD, bH - bV - bD, -bH - bV + bD), dim=1
            ).reshape(12)
            return w12, b12
        dev = self.out_y.weight.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_inv = self._haar_inv.to(device=dev, dtype=torch.float32)
            b_mat = self._chroma_basis.to(device=dev, dtype=torch.float32)
            k_bin = self._binom_k.to(device=dev, dtype=torch.float32)

            wy = self.out_y.weight.float()
            assert self.out_y.bias is not None
            by = self.out_y.bias.float()
            if self.zero_sum:  # luma Haar detail only; the chroma DC branch keeps its low-pass kernel
                wy = wy - wy.mean((2, 3), keepdim=True)
            if self.zero_sum or self.mean_window:
                by = by * 0.0
            w_y_rgb = torch.einsum("pb,bikj->pikj", h_inv, wy).unsqueeze(0).expand(3, 4, 32, 3, 3)
            b_y_rgb = (h_inv @ by).unsqueeze(0).expand(3, 4)

            wdc = self.out_cdc.weight.float() * k_bin
            assert self.out_cdc.bias is not None
            bdc = self.out_cdc.bias.float()
            w_cdc_rgb = torch.einsum("cj,jikx->cikx", b_mat, wdc).unsqueeze(1).expand(3, 4, 8, 3, 3)
            b_cdc_rgb = (b_mat @ bdc).unsqueeze(1).expand(3, 4)

            wac = self.out_cac.weight.float()
            if self.zero_sum:
                wac = wac - wac.mean((2, 3), keepdim=True)
            wac = wac.view(2, 3, 8, 3, 3)
            assert self.out_cac.bias is not None
            bac = self.out_cac.bias.float().view(2, 3) * (0.0 if self.zero_sum or self.mean_window else 1.0)
            w_cac_rgb = torch.einsum("cj,pb,jbikx->cpikx", b_mat, h_inv, wac)
            b_cac_rgb = torch.einsum("cj,pb,jb->cp", b_mat, h_inv, bac)

            w12 = torch.cat((w_y_rgb, w_cdc_rgb, w_cac_rgb), dim=2).reshape(12, 48, 3, 3)
            b12 = (b_y_rgb + b_cdc_rgb + b_cac_rgb).reshape(12)
        return w12, b12

    def forward(self, t_act: Tensor, f_stem: Tensor, p_lr: Tensor) -> Tensor:
        ab = self.in_conv(torch.cat((t_act, f_stem, p_lr), dim=1))
        a, b = ab.split((self.hid, self.hid), dim=1)
        b_ln = self.gate_norm(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if not self.split_chroma:
            v = F.gelu(a) * torch.sigmoid(self.gate_dw(b_ln))
            if self.mean_window:
                w9 = self.out_conv.weight * float(getattr(self.out_conv, "w_gain", 1.0))
                d = F.conv2d(_local_mean_removed(v, self.mean_window, self.tent), w9, None, padding=1)
            elif self.zero_sum:
                w9 = self.out_conv.weight * float(getattr(self.out_conv, "w_gain", 1.0))
                d = F.conv2d(v, w9 - w9.mean((2, 3), keepdim=True), None, padding=1)
            else:
                d = self.out_conv(v)
            bsz, _, h, w = d.shape
            d = d.view(bsz, 3, 3, h, w)
            dh, dv, dd = d[:, :, 0], d[:, :, 1], d[:, :, 2]
            p00 = 0.5 * (dh + dv + dd)
            p01 = 0.5 * (-dh + dv - dd)
            p10 = 0.5 * (dh - dv - dd)
            p11 = 0.5 * (-dh - dv + dd)
            return torch.stack((p00, p01, p10, p11), dim=2).reshape(bsz, 12, h, w)
        w_dw, b_dw = self.effective_gate_dw()
        v = F.gelu(a) * torch.sigmoid(
            F.conv2d(b_ln, w_dw.to(b_ln.dtype), b_dw.to(b_ln.dtype), padding=1, groups=self.hid)
        )
        if self.mean_window:  # luma and chroma Haar detail inputs; the chroma DC inputs (32:40) stay raw
            k = self.mean_window
            t = self.tent
            v = torch.cat((_local_mean_removed(v[:, :32], k, t), v[:, 32:40], _local_mean_removed(v[:, 40:], k, t)), dim=1)
        w12, b12 = self.effective_haar_out()
        return F.conv2d(v, w12.to(v.dtype), b12.to(v.dtype), padding=1)


# ---------------------------------------------------------------------------
# 8. Inference-Folded SlowGain Conditioning
# ---------------------------------------------------------------------------


class GainDWConv2d(nn.Conv2d):
    dw_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(input, self.weight * self.dw_gain, self.bias, self.stride, self.padding, self.dilation, self.groups)


class GainConv2d(nn.Conv2d):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(input, self.weight * self.w_gain, self.bias, self.stride, self.padding, self.dilation, self.groups)


class GainLinear(nn.Linear):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight * self.w_gain, self.bias)


class GainLayerNorm32(LayerNorm32):
    w_gain: float = _SLOW_GAIN

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                (self.weight.float() * self.w_gain) if self.weight is not None else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class BoundedLayerNorm32(LayerNorm32):
    """Smoothly bounded LayerNorm scale (folded into plain LayerNorm32 on export)."""

    w_span: float = _V2_GAIN_SPAN
    pos_bound: bool = False

    def effective_weight(self) -> Tensor | None:
        if self.weight is None:
            return None
        wf = self.weight.float()
        if bool(getattr(self, "pos_bound", False)):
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

    spectral_rho: float = _V2_RESIDUAL_RHO

    def effective_weight(self) -> Tensor:
        return _spectral_bound_weight(self.weight, float(self.spectral_rho))

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input, self.effective_weight(), self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class SpectralLinear(nn.Linear):
    """Training-only Schatten-8 spectral-bounded Linear (folded losslessly into nn.Linear on export)."""

    spectral_rho: float = _V3_CHART_E_RHO

    def effective_weight(self) -> Tensor:
        return _spectral_bound_linear_weight(self.weight, float(self.spectral_rho))

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.effective_weight(), self.bias)


class GainBifocalBlock(BifocalBlock):
    wn_scale: float = _SLOW_GAIN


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


def _strip_conditioning_classes(model: nn.Module) -> None:
    """Restore all dynamic wrapper subclasses to plain base modules without mutating weights."""
    for mod in model.modules():
        if isinstance(mod, (GainDWConv2d, GainConv2d, SpectralConv2d)):
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("dw_gain", None)
            mod.__dict__.pop("w_gain", None)
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, (GainLinear, SpectralLinear)):
            mod.__class__ = nn.Linear
            mod.__dict__.pop("w_gain", None)
            mod.__dict__.pop("spectral_rho", None)
        elif isinstance(mod, (GainLayerNorm32, BoundedLayerNorm32)):
            mod.__class__ = LayerNorm32
            mod.__dict__.pop("w_gain", None)
            mod.__dict__.pop("w_span", None)
            mod.__dict__.pop("pos_bound", None)
        elif isinstance(mod, GainBifocalBlock):
            mod.__class__ = BifocalBlock
            mod.__dict__.pop("wn_scale", None)
        elif isinstance(mod, GainFarFourierPos2D):
            mod.__class__ = StationaryFourierPos2D
            mod.__dict__.pop("amp_gain", None)


def _apply_slow_gains(model: nn.Module, gain: float = _SLOW_GAIN, *, scale_weights: bool = True) -> dict[str, int]:
    """Reparameterize the five low-fan-in structural weight classes by power-of-two `gain`."""
    counts = {"dw3x3": 0, "wn_gain": 0, "ln_weight": 0, "far_pos_amp": 0, "boundary": 0}
    for mod in model.modules():
        if (
            isinstance(mod, nn.Conv2d)
            and not isinstance(mod, GainDWConv2d)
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
        if isinstance(mod, BifocalBlock) and not isinstance(mod, GainBifocalBlock):
            if mod.wn_gain is not None:
                if scale_weights:
                    with torch.no_grad():
                        mod.wn_gain.data.div_(gain)
                mod.__class__ = GainBifocalBlock
                mod.wn_scale = float(gain)
                counts["wn_gain"] += 1
            if mod.far_pos is not None and not isinstance(mod.far_pos, GainFarFourierPos2D):
                if scale_weights:
                    with torch.no_grad():
                        mod.far_pos.amplitude_cos.data.div_(gain)
                        mod.far_pos.amplitude_sin.data.div_(gain)
                mod.far_pos.__class__ = GainFarFourierPos2D
                mod.far_pos.amp_gain = float(gain)
                counts["far_pos_amp"] += 1
        elif isinstance(mod, LayerNorm32) and not isinstance(mod, GainLayerNorm32) and mod.weight is not None:
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLayerNorm32
            mod.w_gain = float(gain)
            counts["ln_weight"] += 1
        elif leaf in ("stem_full", "tail_mix") and isinstance(mod, nn.Conv2d) and not isinstance(mod, GainConv2d):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainConv2d
            mod.w_gain = float(gain)
            counts["boundary"] += 1
        elif leaf == "chart_e" and isinstance(mod, nn.Linear) and not isinstance(mod, GainLinear):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLinear
            mod.w_gain = float(gain)
            counts["boundary"] += 1
    return counts


def _apply_v2_conditioning(
    model: nn.Module, gain: float = _SLOW_GAIN, *, pos_bound: bool = False, scale_weights: bool = True
) -> dict[str, int]:
    """Apply v2/v3 bounded conditioning: safe SlowGain classes + bounded LN + Schatten-8 spectral caps."""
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
        elif isinstance(mod, LayerNorm32) and not isinstance(mod, (GainLayerNorm32, BoundedLayerNorm32)) and mod.weight is not None:
            mod.__class__ = BoundedLayerNorm32
            mod.w_span = float(_V2_GAIN_SPAN)
            mod.pos_bound = bool(pos_bound)
            counts["bounded_ln"] += 1
        elif leaf == "stem_full" and isinstance(mod, nn.Conv2d) and not isinstance(mod, GainConv2d):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainConv2d
            mod.w_gain = float(gain)
            counts["boundary"] += 1
        elif leaf == "chart_e" and isinstance(mod, nn.Linear) and not isinstance(mod, (GainLinear, SpectralLinear)):
            if pos_bound:
                mod.__class__ = SpectralLinear
                mod.spectral_rho = float(_V3_CHART_E_RHO)
                counts["spectral_linear"] += 1
            else:
                if scale_weights:
                    with torch.no_grad():
                        mod.weight.data.div_(gain)
                mod.__class__ = GainLinear
                mod.w_gain = float(gain)
                counts["boundary"] += 1
        elif (
            isinstance(mod, nn.Conv2d)
            and not isinstance(mod, (GainDWConv2d, GainConv2d, SpectralConv2d))
            and leaf in ("mid_conv", "conv", "conv_s", "mid_conv_g5", "conv_g5", "conv_after", "tail_unpack", "tail_mix")
        ):
            rho = _V2_TAIL_RHO if leaf in ("conv_after", "tail_unpack", "tail_mix") else _V2_RESIDUAL_RHO
            mod.__class__ = SpectralConv2d
            mod.spectral_rho = float(rho)
            counts["spectral_conv"] += 1
    return counts


def fold_slow_gains(model: nn.Module) -> None:
    """Fold SlowGain, bounded LayerNorm, and spectral Conv2d/Linear reparameterizations into plain modules."""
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
        elif isinstance(mod, GainBifocalBlock):
            g = float(getattr(mod, "wn_scale", _SLOW_GAIN))
            if mod.wn_gain is not None:
                with torch.no_grad():
                    mod.wn_gain.data.mul_(g)
            mod.__class__ = BifocalBlock
            mod.__dict__.pop("wn_scale", None)
        elif isinstance(mod, GainFarFourierPos2D):
            g = float(getattr(mod, "amp_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.amplitude_cos.data.mul_(g)
                mod.amplitude_sin.data.mul_(g)
            mod.__class__ = StationaryFourierPos2D
            mod.__dict__.pop("amp_gain", None)
        elif isinstance(mod, GainLayerNorm32):
            g = float(getattr(mod, "w_gain", _SLOW_GAIN))
            if mod.weight is not None:
                with torch.no_grad():
                    mod.weight.data.mul_(g)
            mod.__class__ = LayerNorm32
            mod.__dict__.pop("w_gain", None)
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
        elif isinstance(mod, GainLinear):
            g = float(getattr(mod, "w_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.weight.data.mul_(g)
            mod.__class__ = nn.Linear
            mod.__dict__.pop("w_gain", None)


# ---------------------------------------------------------------------------
# 9. FlashRelay Top-Level Architecture
# ---------------------------------------------------------------------------

_COMPAT_PREFIXES = ("inner.r10.base.core.", "inner.r10.base.", "inner.r10.", "inner.")
_G4_SHIFT_RE = re.compile(r"^groups\.4\.blocks\.([4-7])\.(.+)$")
_G5_C0_RE = re.compile(r"^g5_cell_0\.blocks\.([0-3])\.(.+)$")
_G5_C1_RE = re.compile(r"^g5_cell_1\.blocks\.([0-3])\.(.+)$")
_G5_EXT_RE = re.compile(r"^g5_ext\.([0-3])\.(.+)$")


def normalize_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize wrapper prefixes and legacy checkpoint keys into flat FlashRelay keys."""
    stripped: list[tuple[str, Any]] = []
    for raw_key, val in state_dict.items():
        if not isinstance(raw_key, str):
            raise ValueError(f"State dict key must be a string, got {type(raw_key).__name__}.")
        key = raw_key
        for wrap in ("_orig_mod.", "module."):
            if key.startswith(wrap):
                key = key[len(wrap) :]
        for pref in _COMPAT_PREFIXES:
            if key.startswith(pref):
                key = key[len(pref) :]
                break
        stripped.append((key, val))

    # Legacy 7-block G4 layout had an excised block 3 and blocks numbered 0..2, 4..7.
    # Never renumber native 7-block checkpoints that already use contiguous 0..6 indices.
    keys_set = {k for k, _ in stripped}
    legacy_g4 = (
        any(k.startswith("groups.4.blocks.7.") for k in keys_set)
        and not any(k.startswith("groups.4.blocks.3.") for k in keys_set)
    )

    out: dict[str, Any] = {}
    for key, val in stripped:
        if legacy_g4 and (m := _G4_SHIFT_RE.match(key)) is not None:
            key = f"groups.4.blocks.{int(m.group(1)) - 1}.{m.group(2)}"
        elif (m := _G5_C0_RE.match(key)) is not None:
            key = f"g5_blocks.{m.group(1)}.{m.group(2)}"
        elif (m := _G5_C1_RE.match(key)) is not None:
            key = f"g5_blocks.{int(m.group(1)) + 4}.{m.group(2)}"
        elif (m := _G5_EXT_RE.match(key)) is not None:
            key = f"g5_blocks.{int(m.group(1)) + 8}.{m.group(2)}"
        elif key.startswith("g5_blk13."):
            key = "g5_blocks.12." + key[len("g5_blk13.") :]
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


def detect_checkpoint_schema(state_dict: Mapping[str, Any]) -> tuple[int, bool, bool]:
    """Return `(arch_version, slow_gains_folded, wn_folded)` for a normalized FlashRelay state dict."""
    if "_flashrelay_schema" in state_dict:
        raw = state_dict["_flashrelay_schema"]
        if not torch.is_tensor(raw) or raw.numel() < 3:
            raise ValueError("Corrupted _flashrelay_schema marker in checkpoint.")
        vals = [int(x) for x in raw.detach().cpu().reshape(-1).tolist()]
        ver, sg_f, wn_f = vals[0], bool(vals[1]), bool(vals[2])
        if ver not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported FlashRelay checkpoint arch_version={ver}.")
        has_wn = any(k.endswith(".wn_gain") for k in state_dict)
        if wn_f == has_wn:
            raise ValueError(
                f"Inconsistent FlashRelay v{ver} schema: wn_folded={wn_f} but wn_gain keys present={has_wn}."
            )
        return ver, sg_f, wn_f

    if "tail_origin_bias" in state_dict or "phase_head.out_y.weight" in state_dict:
        raise ValueError("Corrupted FlashRelay v3 checkpoint: missing _flashrelay_schema marker.")

    wn_folded = not any(k.endswith(".wn_gain") for k in state_dict)
    ln_weights = [
        v.detach().float().abs().median().item()
        for k, v in state_dict.items()
        if (k.endswith(".norm1.weight") or k.endswith(".norm2.weight"))
        and torch.is_tensor(v)
        and v.is_floating_point()
    ]
    if not ln_weights:
        raise ValueError("State dict is missing FlashRelay LayerNorm weights.")
    ln_med = float(torch.tensor(ln_weights).median().item())
    slow_gains_folded = ln_med >= 0.55
    return 1, slow_gains_folded, wn_folded


class FlashRelay(nn.Module):
    """FlashRelay x2 super-resolution Transformer (C=128, 48 blocks, 8.765M folded params)."""

    def __init__(
        self,
        scale: int = 2,
        use_check: bool = False,
        arch_version: int | None = None,
        v2_ablate: Sequence[str] = (),
        qk_gain: bool = False,
        head_zero_sum: bool = False,
        tail_zero_sum: bool = False,
        pu_zero_sum: bool = False,
        grid_fix: int = 0,
        grid_fix_pu: int = 0,
        grid_fix_tent: bool = False,
        grid_fix_out: int = 0,
        chan_attn: bool = False,
        chan_blocks: int = 0,
        chan_gate_init: float = 0.0,
        trunk_keep: Sequence[Sequence[int]] = (),
        base_blur: float = 0.0,
        restore_blocks: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError(f"FlashRelay currently supports scale=2, got {scale}.")
        self._arch_version_locked = arch_version is not None
        ver = 2 if arch_version is None else int(arch_version)
        if ver not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported FlashRelay arch_version={ver}; expected 1, 2, 3, or 4.")
        self.scale = scale
        self.dim = 128
        self.unit = 4
        self.arch_version = ver
        self.use_check = bool(use_check)
        self.g5_roles = dict(_G5_IET_ROLES)
        self.compile_cache_key_tag = f"flashrelay-v{self.arch_version}-coherent-fp32bridge-v3"
        self._cuda_accel_ready = bool(_CUDA_ACCEL is not None and _CUDA_ACCEL.is_available())
        if self.use_check and _CUDA_ACCEL is not None:
            _CUDA_ACCEL.enable_checkpoint_compile()

        is_v2 = self.arch_version >= 2
        is_v3 = self.arch_version >= 3
        # v4 = v3 plus the exit tower on both PU2 origins (same parameters; v3 weights warm-start it)
        self.dual_tower = self.arch_version >= 4
        self.tail_linear_blend = float(_V3_TAIL_LINEAR_BLEND) if is_v3 else 0.0
        self.rms_tail = is_v2  # RMS conditioning at the trunk/G5/tail sites of the top-level forward
        if is_v2:
            self._flashrelay_schema: Tensor
            self.register_buffer("_flashrelay_schema", torch.tensor([self.arch_version, 0, 0], dtype=torch.int32), persistent=True)

        self.mean: Tensor
        self.register_buffer("mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False)

        # Dual-origin stem
        self.stem_full = nn.Conv2d(3, 16, 3, padding=1)
        self.stem_pack = nn.Conv2d((3 + 16) * 4, 128, 3, padding=1)

        # 33-block trunk (G0-G4), or the blocks of it that `trunk_keep` lists
        trunk_specs, trunk_roles, smooth_q = _trunk_layout(trunk_keep)
        self.groups = nn.ModuleList(
            [
                FlashRelayGroup(
                    specs,
                    dim=128,
                    ffn_dim=128,
                    mid_conv=(gi in _TRUNK_MID_CONV),
                    iet_roles=trunk_roles.get(gi),
                    qk_norm=is_v2,
                    bounded_wn=is_v2,
                    pos_bound=is_v3,
                    rms_cond=is_v2,
                    smooth_q_blocks=(
                        {bi: fh for (g_i, bi), fh in smooth_q.items() if g_i == gi} if is_v3 else None
                    ),
                )
                for gi, specs in enumerate(trunk_specs)
            ]
        )

        # Origin-(1,1) delay stream and regional Flash-ATD at G4
        self.cross_g0 = PhaseCrossing(128, rms_cond=is_v2)
        self.cross_g2 = PhaseCrossing(128, rms_cond=is_v2)
        self.side_norm_g4 = LayerNorm32(128)
        self.side_ffn_g4 = SpatialGatedFFN(128, 128)
        self.cross_g4 = PhaseCrossing(128, rms_cond=is_v2)
        self.rev_proj_g2 = nn.Linear(128, 128)
        self.rev_proj_g4 = nn.Linear(128, 128)
        self.atd_g4 = RegionalFlashATD(
            128,
            n_slots=64,
            dict_gain=1.0,
            tau_gain=1.0,
            gate_gain=1.0 if is_v3 else _SLOW_GAIN,
            tau_max=_V3_ATD_TAU_MAX if is_v3 else 8.0,
            gate_bound=_V3_ATD_GATE_BOUND if is_v3 else None,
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
                    qk_norm=is_v2,
                    bounded_wn=is_v2,
                    pos_bound=is_v3,
                )
                for idx, (n_near, near_shift, far_shift) in enumerate(_G5_SPEC)
            ]
        )
        self.synth_0 = nn.Linear(128, 128, bias=False)
        self.synth_1 = nn.Linear(128, 128, bias=False)
        self.g5_proj13 = nn.Linear(128, 128, bias=False)
        self.cell2_theta = nn.Parameter(torch.zeros(1))
        self.conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.cross_g5 = PhaseCrossing(128, rms_cond=is_v2)

        # Dual-origin tail, 2-block exit refinement tower, and Haar detail head
        self.conv_after = nn.Conv2d(128, 128, 3, padding=1)
        self.tail_unpack = nn.Conv2d(128, 128, 3, padding=1)
        self.side_unpack = nn.Linear(128, 128)
        self.tail_mix = nn.Conv2d(32 + 16, 32, 3, padding=1)
        if is_v3:
            self.tail_origin_bias: nn.Parameter | None = nn.Parameter(torch.zeros(2, 32))
        else:
            self.register_parameter("tail_origin_bias", None)
        self.tail_last = nn.Conv2d(32, 12, 3, padding=1)
        self.phase_head = SideTappedPhaseHead(dim=128, tail_mid_ch=32, stem_ch=16, hid=48, split_chroma=is_v3)

        self.priv_block = BifocalBlock(
            dim=128, ffn_dim=128, n_near=2, near_shift=0, far_shift=False, qk_norm=is_v2, bounded_wn=is_v2, pos_bound=is_v3
        )
        self.priv_block_2 = BifocalBlock(
            dim=128, ffn_dim=128, n_near=2, near_shift=4, far_shift=True, qk_norm=is_v2, bounded_wn=is_v2, pos_bound=is_v3
        )
        self.priv_proj = nn.Linear(128, 128, bias=False)

        perm_idx = torch.tensor([(73 * i + 19) % 128 for i in range(128)], dtype=torch.long)
        perm_sgn = torch.tensor(
            [-1.0 if (bin(i & 85).count("1") & 1) else 1.0 for i in range(128)], dtype=torch.float32
        )
        self.perm_idx: Tensor
        self.perm_sgn: Tensor
        self.register_buffer("perm_idx", perm_idx, persistent=False)
        self.register_buffer("perm_sgn", perm_sgn, persistent=False)

        self._init_weights()
        if is_v2:
            self.gain_counts = _apply_v2_conditioning(self, gain=_SLOW_GAIN, pos_bound=is_v3, scale_weights=True)
            if v2_ablate:
                self._ablate_v2(v2_ablate)
            if qk_gain:  # experimental: bounded learnable per-head logit gain after the Q/K norm
                for m in self.modules():
                    if isinstance(m, BifocalBlock) and m.qk_norm:
                        m.q_gain = nn.Parameter(torch.zeros(4))
        else:
            self.gain_counts = _apply_slow_gains(self, gain=_SLOW_GAIN, scale_weights=True)
        self.phase_head.zero_sum = bool(head_zero_sum)
        self.tail_zero_sum = bool(tail_zero_sum)
        self.pu_zero_sum = bool(pu_zero_sum)
        self.phase_head.pu_zero_sum = self.pu_zero_sum
        for k in (grid_fix, grid_fix_pu, grid_fix_out):
            if k and (k < 3 or k % 2 == 0):
                raise ValueError(f"FlashRelay: grid_fix windows must be 0 or odd >= 3, got {k}")
        self.grid_fix = int(grid_fix)
        self.grid_fix_pu = int(grid_fix_pu) or self.grid_fix
        self.grid_fix_tent = bool(grid_fix_tent)
        self.phase_head.mean_window = self.grid_fix
        self.phase_head.pu_window = self.grid_fix_pu
        self.phase_head.tent = self.grid_fix_tent
        self.grid_fix_out = int(grid_fix_out)
        # one after each trunk group, on the PU2 tokens
        self.chan_attn = nn.ModuleList(ImageChannelAttention(self.dim) for _ in self.groups) if chan_attn else None
        if chan_blocks:  # spread over each group, the last one after its last block
            for group in self.groups:
                n = len(group.blocks)
                group.chan = nn.ModuleDict(
                    {str(n * (i + 1) // int(chan_blocks) - 1): ChannelBlock(self.dim, gate_init=chan_gate_init) for i in range(int(chan_blocks))}
                )
        self.base_blur = float(base_blur)
        # after trunk group 0, so the rest of the trunk and the side stream read the cleaned state
        self.restore = RestoreUNet(self.dim, restore_blocks) if restore_blocks else None
        self._init_args = (
            scale, use_check, tuple(v2_ablate), qk_gain, bool(head_zero_sum), bool(tail_zero_sum), self.pu_zero_sum,
            self.grid_fix, int(grid_fix_pu), self.grid_fix_tent, self.grid_fix_out, bool(chan_attn),
            int(chan_blocks), float(chan_gate_init), tuple(tuple(int(i) for i in g) for g in trunk_keep), self.base_blur,
            tuple(int(n) for n in restore_blocks),
        )
        self.register_load_state_dict_pre_hook(_q_gain_load_pre_hook)
        self.register_load_state_dict_pre_hook(_chan_attn_load_pre_hook)
        self.rvsr_ctx: dict[str, Any] = {}  # RVSR: the stem's per-frame context

    _V2_PARTS = ("qk_norm", "rms_cond", "spectral", "ln", "wn")

    @torch.no_grad()
    def _ablate_v2(self, parts: Sequence[str], gain: float = _SLOW_GAIN) -> None:
        """Experiment only: revert the named v2 pieces of a freshly initialised v2 model to their v1
        form (qk_norm, rms_cond, spectral: spectral convs and tail_mix, ln: LayerNorm scales,
        wn: Q/K/gate weight-norm gains). Not loadable as v2 checkpoints for deployment."""
        bad = set(parts) - set(self._V2_PARTS)
        if bad:
            raise ValueError(f"FlashRelay: unknown v2_ablate parts {sorted(bad)}")
        if "rms_cond" in parts:
            self.rms_tail = False
        for name, mod in self.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if isinstance(mod, BifocalBlock):
                if "qk_norm" in parts:
                    mod.qk_norm = False
                if "wn" in parts and mod.wn_gain is not None and not isinstance(mod, GainBifocalBlock):
                    mod.bounded_wn = False
                    mod.wn_gain.data.div_(gain)
                    mod.__class__ = GainBifocalBlock
                    mod.wn_scale = float(gain)
            elif isinstance(mod, FlashRelayGroup | PhaseCrossing) and "rms_cond" in parts:
                mod.rms_cond = False
            elif isinstance(mod, BoundedLayerNorm32) and "ln" in parts:
                mod.__dict__.pop("w_span", None)
                mod.weight.data.div_(gain)
                mod.__class__ = GainLayerNorm32
                mod.w_gain = float(gain)
            elif isinstance(mod, SpectralConv2d) and "spectral" in parts:
                mod.__dict__.pop("spectral_rho", None)
                if leaf == "tail_mix":
                    mod.weight.data.div_(gain)
                    mod.__class__ = GainConv2d
                    mod.w_gain = float(gain)
                else:
                    mod.__class__ = nn.Conv2d

    def _init_weights(self) -> None:
        _init_linear_and_ln(self)
        if self.phase_head.split_chroma:
            self.phase_head.gate_dw_luma.reset_parameters()
            nn.init.ones_(self.phase_head.gate_smooth_scale)
            nn.init.zeros_(self.phase_head.gate_smooth_bias)
            for conv in (self.phase_head.out_y, self.phase_head.out_cdc, self.phase_head.out_cac):
                nn.init.zeros_(conv.weight)
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        else:
            self.phase_head.gate_dw.reset_parameters()
            nn.init.zeros_(self.phase_head.out_conv.weight)
            if self.phase_head.out_conv.bias is not None:
                nn.init.zeros_(self.phase_head.out_conv.bias)

        for mod in self.modules():
            if isinstance(mod, BifocalBlock) and mod.smooth_q_gate is not None:
                nn.init.zeros_(mod.smooth_q_gate.weight)
                if mod.smooth_q_gate.bias is not None:
                    nn.init.zeros_(mod.smooth_q_gate.bias)

        if self.tail_origin_bias is not None:
            nn.init.zeros_(self.tail_origin_bias)

        for proj in (self.chart_d, self.synth_0, self.synth_1, self.g5_proj13, self.priv_proj):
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

        for mod in (self.mid_conv_g5, self.conv_g5, self.rev_proj_g2, self.rev_proj_g4, self.tail_last):
            nn.init.zeros_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, Any],
        arch_version: int | str = "auto",
        use_check: bool = False,
        scale: int = 2,
    ) -> FlashRelay:
        """Instantiate the matching FlashRelay version (v1, v2, or v3) and strictly load `state_dict`."""
        norm_state = normalize_state_dict(state_dict)
        det_ver, sg_folded, wn_folded = detect_checkpoint_schema(norm_state)
        if arch_version != "auto":
            req_ver = int(arch_version)
            if req_ver != det_ver:
                raise ValueError(
                    f"Checkpoint arch_version={det_ver} does not match requested arch_version={req_ver}."
                )
        model = cls(scale=scale, use_check=use_check, arch_version=det_ver)
        if sg_folded:
            model.fold_for_export()
        if wn_folded:
            model.fold_weight_norms()
        model.load_state_dict(norm_state, strict=True)
        return model

    def _adapt_to_legacy_v1(self, slow_gains_folded: bool, wn_folded: bool) -> None:
        """Reconfigure an unlocked FlashRelay instance in-place to load a legacy v1 checkpoint."""
        self.arch_version = 1
        self.rms_tail = False
        self._buffers.pop("_flashrelay_schema", None)
        for mod in self.modules():
            if isinstance(mod, FlashRelayGroup):
                mod.rms_cond = False
            elif isinstance(mod, PhaseCrossing):
                mod.rms_cond = False
            elif isinstance(mod, BifocalBlock):
                mod.qk_norm = False
                mod.bounded_wn = False
                if wn_folded:
                    mod.wn_gain = None
                elif not slow_gains_folded:
                    mod.__class__ = GainBifocalBlock
                    mod.wn_scale = float(_SLOW_GAIN)
            elif isinstance(mod, BoundedLayerNorm32):
                if slow_gains_folded:
                    mod.__class__ = LayerNorm32
                else:
                    mod.__class__ = GainLayerNorm32
                    mod.w_gain = float(_SLOW_GAIN)
            elif isinstance(mod, SpectralConv2d):
                mod.__class__ = nn.Conv2d
        if not slow_gains_folded and not isinstance(self.tail_mix, GainConv2d):
            self.tail_mix.__class__ = GainConv2d
            self.tail_mix.w_gain = float(_SLOW_GAIN)
        if slow_gains_folded:
            self.fold_for_export()
        if wn_folded:
            self.fold_weight_norms()

    def _match_checkpoint(self, state_dict: Mapping[str, Any], strict: bool = True) -> None:
        """Reconfigure this model to the checkpoint's version (unlocked models only) and fold state (always)."""
        ckpt_ver, sg_folded, wn_folded = detect_checkpoint_schema(state_dict)
        if ckpt_ver == 3 and self.arch_version == 4 and self._arch_version_locked:
            pass  # warm start: v3 and v4 share the state dict layout; load_state_dict re-marks it as v4
        elif ckpt_ver != self.arch_version:
            if self._arch_version_locked:
                if strict:
                    raise ValueError(
                        f"Cannot load FlashRelay v{ckpt_ver} checkpoint into locked FlashRelay arch_version="
                        f"{self.arch_version} (use flashrelay(arch_version={ckpt_ver}) or FlashRelay.from_state_dict())."
                    )
                return
            if ckpt_ver == 1 and self.arch_version == 2:
                self._adapt_to_legacy_v1(slow_gains_folded=sg_folded, wn_folded=wn_folded)
                return
            # other version changes (to or from v3) rebuild the modules; traiNNer builds optimizers after loading
            (
                scale, use_check, v2_ablate, qk_gain, head_zero_sum, tail_zero_sum, pu_zero_sum, grid_fix, grid_fix_pu,
                grid_fix_tent, grid_fix_out, chan_attn, chan_blocks, chan_gate_init, trunk_keep, base_blur,
                restore_blocks,
            ) = self._init_args
            dev = self.mean.device
            FlashRelay.__init__(self, scale=scale, use_check=use_check, arch_version=ckpt_ver, v2_ablate=v2_ablate, qk_gain=qk_gain, head_zero_sum=head_zero_sum, tail_zero_sum=tail_zero_sum, pu_zero_sum=pu_zero_sum, grid_fix=grid_fix, grid_fix_pu=grid_fix_pu, grid_fix_tent=grid_fix_tent, grid_fix_out=grid_fix_out, chan_attn=chan_attn, chan_blocks=chan_blocks, chan_gate_init=chan_gate_init, trunk_keep=trunk_keep, base_blur=base_blur, restore_blocks=restore_blocks)
            self._arch_version_locked = False
            self.to(dev)
        if sg_folded:  # both folds are idempotent
            self.fold_for_export()
        if wn_folded:
            self.fold_weight_norms()

    def map_state_dict(self, state_dict: Mapping[str, Any]) -> dict[str, Any]:
        """traiNNer load hook, run before the checkpoint's keys are compared with this model's.

        A config-built model (no explicit `arch_version`) reconfigures itself here to match the
        checkpoint (v1 checkpoints switch it to v1; folded checkpoints fold it), so the key check
        and the strict load both see matching layouts and v1 weights keep their v1 behaviour.
        Parameters are reused in place, so optimizer state built afterwards maps unchanged.
        """
        if any(
            isinstance(k, str)
            and k.startswith(
                ("_orig_mod.", "module.", "inner.", "g5_cell_0.", "g5_cell_1.", "g5_ext.", "g5_blk13.", "groups.4.blocks.7.")
            )
            for k in state_dict
        ):
            state_dict = normalize_state_dict(state_dict)
        self._match_checkpoint(state_dict)
        sd = dict(state_dict)
        _chan_attn_load_pre_hook(self, sd, "")
        _q_gain_load_pre_hook(self, sd, "")  # so traiNNer's strict key check sees the same keys
        return sd

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        if any(
            isinstance(k, str)
            and k.startswith(
                ("_orig_mod.", "module.", "inner.", "g5_cell_0.", "g5_cell_1.", "g5_ext.", "g5_blk13.", "groups.4.blocks.7.")
            )
            for k in state_dict
        ):
            state_dict = normalize_state_dict(state_dict)
        can_detect = ("_flashrelay_schema" in state_dict) or any(
            isinstance(k, str) and (k.endswith(".norm1.weight") or k.endswith(".norm2.weight")) for k in state_dict
        )
        if strict or can_detect:
            self._match_checkpoint(state_dict, strict=strict)
        out = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if hasattr(self, "_flashrelay_schema"):
            self._flashrelay_schema[0] = self.arch_version  # a v3 checkpoint loaded into v4 saves as v4
        return out

    @torch.no_grad()
    def fold_for_export(self) -> FlashRelay:
        """Fold SlowGain, bounded LayerNorm, and spectral Conv2d factors into plain weights (idempotent)."""
        fold_slow_gains(self)
        self.atd_g4.fold_all_gains()
        for m in self.modules():
            if isinstance(m, BifocalBlock) and m.wn_gain is not None and m.bounded_wn:
                g_eff = m.effective_wn_gain()
                assert g_eff is not None
                m.wn_gain.data.copy_(g_eff.to(m.wn_gain.dtype))
                m.bounded_wn = False
        self.gain_counts = {}
        if hasattr(self, "_flashrelay_schema"):
            self._flashrelay_schema[1] = 1
        return self

    @torch.no_grad()
    def fold_weight_norms(self) -> FlashRelay:
        """Fold per-row Q/K/Gate weight norms into `qkvg.weight` (idempotent)."""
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
                if isinstance(m, GainBifocalBlock):
                    m.__class__ = BifocalBlock
                    m.__dict__.pop("wn_scale", None)
        if hasattr(self, "_flashrelay_schema"):
            self._flashrelay_schema[2] = 1
        return self

    @torch.no_grad()
    def prepare_for_export(self) -> FlashRelay:
        """Fold SlowGain x4 and Q/K/Gate weight norms in-place on an eval copy."""
        self.fold_for_export()
        self.fold_weight_norms()
        return self

    def _ensure_cuda_accel(self) -> None:
        if _CUDA_ACCEL is not None and not self._cuda_accel_ready:
            self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))

    def to(self, *args: Any, **kwargs: Any) -> FlashRelay:
        res = super().to(*args, **kwargs)
        if res.training and res.mean.is_cuda:
            res._ensure_cuda_accel()
        return res

    def train(self, mode: bool = True) -> FlashRelay:
        res = super().train(mode)
        if mode and res.mean.is_cuda:
            res._ensure_cuda_accel()
        return res

    def cuda(self, device: int | torch.device | None = None) -> FlashRelay:
        res = super().cuda(device)
        if res.training:
            res._ensure_cuda_accel()
        return res

    def prepare_for_compile(
        self,
        input_shape: tuple[int, ...] | None = None,
        input_dtype: torch.dtype | None = None,
    ) -> None:
        """Load CUDA training kernels and prewarm static tables before compile or CUDA Graph capture."""
        del input_shape, input_dtype
        if self.mean.is_cuda:
            _get_seed_offsets(self.mean.device)
            self._ensure_cuda_accel()
            if self._cuda_accel_ready and _CUDA_ACCEL is not None:
                _CUDA_ACCEL.prewarm_device_tables(self.mean.device, _SEED_OFFSETS)
                _CUDA_ACCEL._get_inv_perm(self.perm_idx)

    def _use_accel(self, x: Tensor) -> bool:
        """Training on CUDA in fp16/bf16 (or under such autocast): the fused 5-SM path."""
        in_lowp = x.dtype in (torch.bfloat16, torch.float16) or (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
        )
        return bool(
            self._cuda_accel_ready
            and _CUDA_ACCEL is not None
            and self.training
            and torch.is_grad_enabled()
            and x.is_cuda
            and in_lowp
            and not torch.onnx.is_in_onnx_export()
        )

    def _check(self) -> bool:
        return bool(self.use_check and self.training and torch.is_grad_enabled())

    def forward(self, x: Tensor) -> Tensor:
        first, ctx = self._stem(x)
        return self._tail(self._trunk(first, ctx), first, ctx)

    def _stem(self, x: Tensor) -> tuple[Tensor, dict[str, Any]]:
        """Shallow trunk features (NCHW, half resolution, 128 channels) and the context the
        trunk and tail read: the input, its size, the full-resolution stem and the (1,1)-phase
        side stream. A legacy v1 model in low-precision training runs its high-gain parts in
        FP32 (`protect`, upstream's selective FP32 protection); the trunk and tail read that
        from the context."""
        if self._use_accel(x):
            return _CUDA_ACCEL.stem(self, x, sys.modules[__name__])
        in_lowp = x.dtype in (torch.bfloat16, torch.float16) or (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
        )
        protect = (
            self.training
            and torch.is_grad_enabled()
            and in_lowp
            and self.arch_version < 2
            and not torch.onnx.is_in_onnx_export()
        )
        lowp_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        _, _, h, w = x.shape
        pad_h = (self.unit - h % self.unit) % self.unit
        pad_w = (self.unit - w % self.unit) % self.unit
        if pad_h or pad_w:
            mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
            xp = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        else:
            xp = x

        full_f: Tensor | None = None
        if protect:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                feat = xp.float() - self.mean.float()
                full_f = F.gelu(self.stem_full(feat))
                x_full_f = torch.cat((feat, full_f), dim=1)
                first = self.stem_pack(F.pixel_unshuffle(x_full_f, 2)).to(lowp_dtype)
                s_state = (
                    self.stem_pack(_pack_origin11_nchw(x_full_f)).permute(0, 2, 3, 1).contiguous().to(lowp_dtype)
                )
                full = full_f.to(lowp_dtype)
        else:
            feat = xp - self.mean.to(xp.dtype)
            full = F.gelu(self.stem_full(feat))
            x_full = torch.cat((feat, full), dim=1)
            first = self.stem_pack(F.pixel_unshuffle(x_full, 2))
            s_state = self.stem_pack(_pack_origin11_nchw(x_full)).permute(0, 2, 3, 1).contiguous()
        ctx: dict[str, Any] = {"x": x, "h": h, "w": w, "full": full, "s": s_state, "protect": protect, "lowp": lowp_dtype}
        if full_f is not None:
            ctx["full_f"] = full_f
        return first, ctx

    def _trunk(self, first: Tensor, ctx: dict[str, Any]) -> Tensor:
        """Groups 0-4 and the G5 synthesis from (possibly fused) shallow features; NHWC out.
        Leaves the side stream and the G2 taps in ctx for the tail."""
        check = self._check()
        if self._use_accel(first):
            return _CUDA_ACCEL.trunk(self, first, ctx, check, sys.modules[__name__])
        full, s_state = ctx["full"], ctx["s"]
        protect: bool = ctx.get("protect", False)
        lowp_dtype: torch.dtype = ctx.get("lowp", first.dtype)
        dev = first.device.type
        state = first.permute(0, 2, 3, 1).contiguous()
        x_g2: Tensor | None = None
        s_g2: Tensor | None = None
        for g_idx, group in enumerate(self.groups):
            if protect:
                state = group(
                    state,
                    use_check=check,
                    fp32_blocks=_FP32_G0_BLOCKS if g_idx == 0 else frozenset(),
                    fp32_conv=(g_idx == 4),
                    lowp_dtype=lowp_dtype,
                )
            else:
                state = group(state, use_check=check)
            if self.chan_attn is not None:
                state = self.chan_attn[g_idx](state)
            if g_idx == 0 and self.restore is not None:
                state = self.restore(state)
            if g_idx == 0:
                s_state = self.cross_g0(s_state, state.to(lowp_dtype) if protect else state)
            elif g_idx == 2:
                s_state = self.cross_g2(s_state, state)
                s_g2 = s_state
                s_00 = F.pixel_unshuffle(
                    _unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
                ).permute(0, 2, 3, 1)
                state = state + self.rev_proj_g2(s_00)
                x_g2 = state
            elif g_idx == 4:
                s_state = s_state + self.side_ffn_g4(self.side_norm_g4(s_state))
                s_state = self.cross_g4(s_state, state.to(lowp_dtype) if protect else state)
                s_00_4 = F.pixel_unshuffle(
                    _unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
                ).permute(0, 2, 3, 1)
                if protect:
                    with torch.amp.autocast(device_type=dev, enabled=False):
                        state = state.float() + self.rev_proj_g4(s_00_4.float())
                        state = self.atd_g4(state)
                else:
                    state = state + self.rev_proj_g4(s_00_4)
                    state = self.atd_g4(state)

        # G5 LR feature-chart bridge and 13-block multi-tap synthesis
        is_v2 = self.rms_tail
        if protect:
            full_f = ctx["full_f"]
            with torch.amp.autocast(device_type=dev, enabled=False):
                sf = state.float()
                y_state = sf + self.mid_conv_g5(sf.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                dy_lr = F.pixel_shuffle(self.chart_d(y_state).permute(0, 3, 1, 2), 2)
                ef_lr = self.chart_e(full_f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                z0 = F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()
        else:
            st_in = _rms_cond_nhwc(state) if is_v2 else state
            y_state = state + self.mid_conv_g5(st_in.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            dy_lr = F.pixel_shuffle(self.chart_d(y_state).permute(0, 3, 1, 2), 2)
            ef_lr = self.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            z0 = F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()

        cur = z0
        h1 = h2 = u = z0
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        for idx, blk in enumerate(self.g5_blocks):
            role = self.g5_roles.get(idx, "std")
            if protect and idx in _FP32_G5_BLOCKS:
                with torch.amp.autocast(device_type=dev, enabled=False):
                    cf = cur.float()
                    if role != "std" and isinstance(blk, BifocalBlock):
                        if check:
                            cur, seed_state, cur_ids = _run_iet_block_ckpt(blk, cf, role, seed_state, reuse_ids)
                        else:
                            cur, seed_state, cur_ids = _run_iet_block(blk, cf, role, seed_state, reuse_ids)
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        cur = _run_selective_ckpt(blk, cf) if check else blk(cf)
            else:
                if protect and cur.dtype != lowp_dtype:
                    cur = cur.to(lowp_dtype)
                if role != "std" and isinstance(blk, BifocalBlock):
                    if check:
                        cur, seed_state, cur_ids = _run_iet_block_ckpt(blk, cur, role, seed_state, reuse_ids)
                    else:
                        cur, seed_state, cur_ids = _run_iet_block(blk, cur, role, seed_state, reuse_ids)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    cur = _run_selective_ckpt(blk, cur) if check else blk(cur)
            if idx == 3:
                h1 = cur
            elif idx == 7:
                h2 = cur
            elif idx == 11:
                u = cur
        h13 = cur

        g_state_f: Tensor | None = None
        if protect:
            with torch.amp.autocast(device_type=dev, enabled=False):
                a_minus_1 = 0.5 * torch.tanh(self.cell2_theta.float())
                h2_f, u_f, z0_f = h2.float(), u.float(), z0.float()
                d1 = 0.5 * (h2_f + u_f) - z0_f + (0.5 * a_minus_1) * (u_f - h2_f)
                x5_prime = (
                    y_state.float()
                    + 0.5 * (self.synth_0(h1.float() - z0_f) + self.synth_1(d1))
                    + 0.25 * self.g5_proj13(h13.float() - u_f)
                )
                g_state_f = x5_prime + self.conv_g5(x5_prime.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                g_state = g_state_f.to(lowp_dtype)
        else:
            a_minus_1 = (0.5 * torch.tanh(self.cell2_theta)).to(u.dtype)
            d1 = 0.5 * (h2 + u) - z0 + (0.5 * a_minus_1) * (u - h2)
            x5_prime = y_state + 0.5 * (self.synth_0(h1 - z0) + self.synth_1(d1)) + 0.25 * self.g5_proj13(h13 - u)
            x5_in = _rms_cond_nhwc(x5_prime) if is_v2 else x5_prime
            g_state = x5_prime + self.conv_g5(x5_in.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        s_state = self.cross_g5(s_state, g_state)
        ctx.update(s=s_state, x_g2=x_g2, s_g2=s_g2)
        if g_state_f is not None:
            ctx["g_f"] = g_state_f  # FP32 copy for the tail; RVSR passes the trunk output on unchanged
        return g_state

    def _exit_tower(
        self, ng: Tensor, k_32: Tensor, protect: bool, check: bool, lowp_dtype: torch.dtype, dtype: torch.dtype
    ) -> Tensor:
        """Exit refinement tower on one PixelUnshuffle-2 lattice: Haar of `k_32` mixed into `ng` -> 2 blocks."""
        k00 = k_32[:, :, 0::2, 0::2]
        k01 = k_32[:, :, 0::2, 1::2]
        k10 = k_32[:, :, 1::2, 0::2]
        k11 = k_32[:, :, 1::2, 1::2]
        h_lr = 0.5 * torch.cat(
            (k00 + k01 + k10 + k11, k00 - k01 + k10 - k11, k00 + k01 - k10 - k11, k00 - k01 - k10 + k11),
            dim=1,
        ).permute(0, 2, 3, 1)
        nh = _ln_noaffine_fp32(h_lr)
        pi_nh = nh[..., self.perm_idx] * self.perm_sgn
        src_f = _SQRT_7_8 * ng + _SQRT_1_8 * pi_nh

        if protect:
            with torch.amp.autocast(device_type=k_32.device.type, enabled=False):
                p1 = _run_selective_ckpt(self.priv_block, src_f) if check else self.priv_block(src_f)
            p1_lowp = p1.to(lowp_dtype)
            p_out = _run_selective_ckpt(self.priv_block_2, p1_lowp) if check else self.priv_block_2(p1_lowp)
            return self.priv_proj(p_out - src_f.to(lowp_dtype))
        src = src_f.to(dtype)
        if check:
            p1 = _run_selective_ckpt(self.priv_block, src)
            p_out = _run_selective_ckpt(self.priv_block_2, p1)
        else:
            p_out = self.priv_block_2(self.priv_block(src))
        return self.priv_proj(p_out - src)

    def _tail(self, g_state: Tensor, first: Tensor, ctx: dict[str, Any]) -> Tensor:
        """Dual-origin tail, 2-block exit refinement tower, and Haar detail head."""
        check = self._check()
        if self._use_accel(g_state):
            return _CUDA_ACCEL.tail(self, g_state, first, ctx, check, sys.modules[__name__])
        x, h, w, full = ctx["x"], ctx["h"], ctx["w"], ctx["full"]
        s_state, x_g2, s_g2 = ctx["s"], ctx["x_g2"], ctx["s_g2"]
        protect: bool = ctx.get("protect", False)
        lowp_dtype: torch.dtype = ctx.get("lowp", g_state.dtype)
        g_state_f: Tensor | None = ctx.get("g_f")
        if g_state_f is not None and g_state_f.shape != g_state.shape:
            g_state_f = None
        is_v2 = self.rms_tail
        g_in = _rms_cond_nhwc(g_state) if is_v2 else g_state
        body = self.conv_after(g_in.permute(0, 3, 1, 2)) + first
        body_in = _rms_cond_nchw(body) if is_v2 else body
        up_0 = F.pixel_shuffle(self.pu_hp(self.tail_unpack(body_in)), 2)
        s_in = _rms_cond_nhwc(s_state) if is_v2 else s_state
        up_1 = _unpack_origin11_fill(self.pu_hp(self.side_unpack(s_in).permute(0, 3, 1, 2)), up_0)
        raw_0 = self.tail_mix(torch.cat((up_0, full), dim=1))
        raw_1 = self.tail_mix(torch.cat((up_1, full), dim=1))
        if self.tail_origin_bias is not None:
            raw_0 = raw_0 + self.tail_origin_bias[0].to(raw_0.dtype).view(1, 32, 1, 1)
            raw_1 = raw_1 + self.tail_origin_bias[1].to(raw_1.dtype).view(1, 32, 1, 1)
        t_0 = _tail_act(raw_0, self.tail_linear_blend)
        t_1 = _tail_act(raw_1, self.tail_linear_blend)
        t_act = 0.5 * (t_0 + t_1)

        assert x_g2 is not None and s_g2 is not None
        p_0 = self.phase_head.tap_origin0(x_g2)
        p_1 = self.phase_head.tap_origin11_fill(s_g2, p_0)
        p_bar = 0.5 * (p_0 + p_1)

        ng = _ln_noaffine_fp32(g_state_f if g_state_f is not None else g_state)
        k_32 = torch.cat((t_act[:, :16], p_bar[:, :8], full[:, :8]), dim=1)
        dv_pu = self._exit_tower(ng, k_32, protect, check, lowp_dtype, g_state.dtype)
        d_0 = F.pixel_shuffle(self.pu_hp(dv_pu.permute(0, 3, 1, 2)), 2)
        if self.dual_tower:
            # v4: the tower also runs on the origin-(1,1) lattice (side stream + shifted Haar), and the two are
            # averaged like the main tail, so its detail is not tied to one PixelUnshuffle phase.
            ns = _ln_noaffine_fp32(s_state)
            k_32_11 = F.pad(k_32[:, :, 1:, 1:], (0, 1, 0, 1), mode="replicate")
            dv_11 = self._exit_tower(ns, k_32_11, protect, check, lowp_dtype, g_state.dtype)
            d_1 = _unpack_origin11_fill(self.pu_hp(dv_11.permute(0, 3, 1, 2)), d_0)
            d_0 = 0.5 * (d_0 + d_1)
        t_prime = t_act + 0.125 * d_0
        out = self.tail_out(t_act) + self.phase_head(t_prime, full, p_bar)

        out = F.pixel_shuffle(out, self.scale)[:, :, : h * self.scale, : w * self.scale]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return (self.out_hp(out.float()) + self.output_base(x.float())).to(x.dtype)

    def output_base(self, x: Tensor) -> Tensor:
        """The bicubic upscale the network's output is added to (FP32), of the blurred input with `base_blur`."""
        if self.base_blur:
            r = math.ceil(3 * self.base_blur)
            t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
            k = torch.exp(-0.5 * (t / self.base_blur) ** 2)
            k = (k / k.sum()).expand(3, 1, -1)
            x = F.conv2d(F.pad(x, (r, r, r, r), mode="replicate"), k.unsqueeze(2), groups=3)
            x = F.conv2d(x, k.unsqueeze(3), groups=3)
        return F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)

    def out_hp(self, r: Tensor) -> Tensor:
        return _output_detail_highpass(r, self.grid_fix_out) if self.grid_fix_out else r

    def pu_hp(self, x: Tensor) -> Tensor:
        if self.grid_fix:
            return _pu_detail_highpass(x, self.grid_fix_pu, self.grid_fix_tent)
        return _pu_detail_highpass(x) if self.pu_zero_sum else x

    def tail_out(self, t_act: Tensor) -> Tensor:
        if self.grid_fix:
            # block mean from t_act, per-sub-pixel detail from t_act minus its local mean (no detail bias)
            w = self.tail_last.weight
            co, ci, kh, kw = w.shape
            w5 = w.view(co // 4, 4, ci, kh, kw)
            w_dc = w5.mean(1, keepdim=True)
            b = self.tail_last.bias
            assert b is not None
            b_dc = b.view(co // 4, 4).mean(1, keepdim=True).expand(co // 4, 4).reshape(co)
            out = F.conv2d(t_act, w_dc.expand_as(w5).reshape(co, ci, kh, kw), b_dc, padding=1)
            det = (w5 - w_dc).reshape(co, ci, kh, kw)
            return out + F.conv2d(_local_mean_removed(t_act, self.grid_fix, self.grid_fix_tent), det, None, padding=1)
        if not self.tail_zero_sum:
            return self.tail_last(t_act)
        w, b = _zero_sum_subpixel_detail(self.tail_last.weight, self.tail_last.bias)
        return F.conv2d(t_act, w, b, padding=1)

    # RVSR backbone interface: the recurrent memory is fused into the shallow trunk features.
    @property
    def embed_dim(self) -> int:
        return self.dim

    trunk_stride = 2

    def extract_features(self, x: Tensor) -> Tensor:
        first, self.rvsr_ctx = self._stem(x)
        return first

    def forward_body(self, feat: Tensor) -> Tensor:
        self.rvsr_ctx["first"] = feat
        return self._trunk(feat, self.rvsr_ctx).permute(0, 3, 1, 2)

    def forward_tail(self, feat_deep: Tensor, x: Tensor) -> Tensor:
        ctx = self.rvsr_ctx
        return self._tail(feat_deep.permute(0, 2, 3, 1), ctx["first"], ctx)


# ---------------------------------------------------------------------------
# 10. Public Factory and Optional traiNNer Registration
# ---------------------------------------------------------------------------


def flashrelay(
    scale: int = 2,
    use_check: bool = False,
    arch_version: int | None = None,
    v2_ablate: Sequence[str] = (),
    qk_gain: bool = False,
    head_zero_sum: bool = False,
    tail_zero_sum: bool = False,
    pu_zero_sum: bool = False,
    grid_fix: int = 0,
    grid_fix_pu: int = 0,
    grid_fix_tent: bool = False,
    grid_fix_out: int = 0,
    chan_attn: bool = False,
    chan_blocks: int = 0,
    chan_gate_init: float = 0.0,
    trunk_keep: Sequence[Sequence[int]] = (),
    base_blur: float = 0.0,
    restore_blocks: Sequence[int] = (),
) -> FlashRelay:
    """FlashRelay x2 super-resolution model (C=128, 48 blocks, PU2 dual-origin trunk).

    `arch_version`: None builds v2 and follows the checkpoint's version on load; 1-4 fixes it. v4 is v3
    with the exit refinement tower run on both PU2 origins and averaged (v3 runs it on origin (0,0)
    only, which leaves a period-2/4 grid on GAN-trained textures). v4 has v3's state dict layout and
    a locked v4 model warm-starts from v3 weights.

    `head_zero_sum` (experiment): zero-sum, bias-free Haar detail output kernels in the sub-pixel head, so
    the mean of its non-negative gated features can't stamp a fixed 2x2 pattern (the GAN grid). Same
    state dict layout; a checkpoint must be loaded with the flag it was trained with.

    `tail_zero_sum` (experiment): the same constraint on the main tail output conv (its per-sub-pixel
    detail; the 2x2 block mean stays free), the other path into the final pixel_shuffle.

    `pu_zero_sum` (experiment): the same idea one lattice down, on every PU2-to-LR unpack in the tail
    (main and side unpack, side taps, exit tower): the per-position part loses its local mean, so
    stationary features can't stamp a fixed period-2 LR (period-4 output) pattern.

    `grid_fix` (experiment; an odd window, 0 = off): the milder form of all three. The sub-pixel
    detail outputs (head and tail conv) and the per-position part of every PU2 unpack see their input
    minus its `grid_fix` x `grid_fix` local mean and have no bias, so stationary texture can't stamp a
    fixed pattern, while per-pixel structure inside the window still drives detail. Overrides the
    three zero-sum flags. `grid_fix_pu`: the PU2 unpacks' window in PU2 tokens (one token = 2 LR px;
    0 = the same number as `grid_fix`). `grid_fix_tent`: the local mean is two box passes.

    `grid_fix_out` (experiment; an odd window in 4x4 output cells, 0 = off): one constraint on the output
    residual instead of on every path: the part that differs between a cell's 16 positions loses its
    local mean, so no fixed output period-2 or period-4 pattern can come from any path.

    `chan_attn` (experiment): DAT-style channel self-attention over the whole image after each of the five
    trunk groups, with zero-output init (checkpoints without it load as the same function). It makes the
    output depend on the whole image, so tiled inference can differ from whole-image inference.

    `chan_blocks` (experiment): that many full DAT-style channel blocks (attention, conv branch, FFN) in each
    of the five trunk groups, between the window blocks. Same loading and tiling notes as `chan_attn`. `chan_gate_init`: the blocks'
    starting residual gain, 0 to fine-tune a checkpoint without them, 1 to train from scratch.

    `trunk_keep` (experiment): per trunk group, the indices of the standard blocks to build (empty = all 33), to
    pay for channel blocks with window blocks. Kept blocks are renumbered, so checkpoints only load into the same
    layout. `chan_blocks` are then spread over the kept blocks.

    `base_blur` (experiment): Gaussian sigma in LR pixels applied to the input of the bicubic upscale that the output
    is added to (0 = off). Without it the network must cancel the input's noise exactly in that upscale; with it
    the upscale only carries colours and gradients (which `grid_fix` outputs can't draw alone). Same state dict
    layout; a checkpoint must be loaded with the value it was trained with.

    `restore_blocks` (experiment): [encoder, middle, decoder] block counts of a small NAFNet-style U-shaped branch at 1/4
    and 1/8 of the input resolution, added to the trunk state after group 0 (empty = off). For training from scratch.

    `v2_ablate` (experiments only) reverts the named v2 parts of a new v2 model to their v1 form:
    qk_norm, rms_cond, spectral, ln, wn.
    """
    return FlashRelay(
        scale=scale,
        use_check=use_check,
        arch_version=arch_version,
        v2_ablate=v2_ablate,
        qk_gain=qk_gain,
        head_zero_sum=head_zero_sum,
        tail_zero_sum=tail_zero_sum,
        pu_zero_sum=pu_zero_sum,
        grid_fix=grid_fix,
        grid_fix_pu=grid_fix_pu,
        grid_fix_tent=grid_fix_tent,
        grid_fix_out=grid_fix_out,
        chan_attn=chan_attn,
        chan_blocks=chan_blocks,
        chan_gate_init=chan_gate_init,
        trunk_keep=trunk_keep,
        base_blur=base_blur,
        restore_blocks=restore_blocks,
    )


try:
    from traiNNer.utils.registry import ARCH_REGISTRY
except ModuleNotFoundError as error:
    if error.name not in {"traiNNer", "traiNNer.utils", "traiNNer.utils.registry"}:
        raise
else:
    if not callable(getattr(ARCH_REGISTRY, "_obj_map", {}).get("flashrelay")):
        ARCH_REGISTRY.register(flashrelay)
