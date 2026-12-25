"""FlashRelay: dual-origin bifocal super-resolution Transformer with chroma-anchored reconstruction.

RGB input `(B, 3, H, W)` produces `(B, 3, 2*H, 2*W)` for `scale=2`. The model packs
2x2 input neighborhoods into two half-resolution PixelUnshuffle-2 (PU2) streams at
origins `(0, 0)` and `(1, 1)`, combines W8+W32 bifocal attention with stationary 2D
Fourier bias, adds nine tile-routed Flash-IET blocks and one regional Flash-ATD block,
refines the paired dual-origin tail through two private exit blocks and a gated Haar
luma head, and reconstructs color strictly through signed chroma-anchored transport
driven by local input color differences.

Model geometry:
    Width           128 channels (4 heads: d_qk=24 + 8 Fourier dims, d_v=32; FFN 128)
    Trunk (G0-G4)   33 blocks across 5 groups: depths (7, 6, 7, 6, 7)
    Synthesis (G5)  13 blocks with a 3-tap residual readout
    Exit tower      2 private refinement blocks feeding a paired dual-origin luma head
    Color readout   Primary-origin chroma-anchored transport driven by input color cues
    Total           48 active blocks (8,813,327 trainable parameters)

Training and export:
    Low-fan-in structural weights (3x3 depthwise convs, far Fourier amplitudes, and
    `stem_full`) use SlowGain x4 reparameterization during training (exact identity at
    step 0), paired with strictly positive `(0.1, 2.5)` gain bounds and Schatten-8
    spectral caps. During deterministic CUDA BF16 training on calibrated tile shapes,
    the four-donor far-attention gather uses an exact Triton backward reduction that
    matches ATen's deterministic order word-for-word without altering forward math or
    checkpoint keys. Before inference or TensorRT export, call `prepare_for_export()`
    on a CPU FP32 eval model to fold all gains, norms, and static output kernels into a
    frozen inference copy. Keep the raw `[312, 0, 0]` checkpoint for training.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import copy
from functools import partial
from importlib.util import find_spec
import math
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

# ---------------------------------------------------------------------------
# 0. Selective Checkpointing & Exact Deterministic Tile-Gather Derivative
# ---------------------------------------------------------------------------

_SDPA_OPS = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
)


try:  # fused training kernels (traiNNer/csrc/flashrelay); plain PyTorch without them
    from traiNNer.ops import flashrelay_accel as _CUDA_ACCEL
except Exception:
    _CUDA_ACCEL = None


def _selective_checkpoint_policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> CheckpointPolicy:
    del ctx, args, kwargs
    # Recompute SDPA forward inside backward so (Q, K_c, V_c, O, LSE) always
    # come from one numerically identical execution; saving forward O/LSE with
    # recomputed centered keys can overflow exp(S_recomp - LSE_saved) under compile.
    if op in _SDPA_OPS:
        return CheckpointPolicy.MUST_RECOMPUTE
    return CheckpointPolicy.PREFER_RECOMPUTE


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


_HAS_TRITON_TILE_GATHER = (
    torch.version.cuda is not None
    and hasattr(torch.library, "triton_op")
    and find_spec("triton") is not None
)

if _HAS_TRITON_TILE_GATHER:
    import triton
    import triton.language as tl

    @triton.jit
    def _inverse(IDs, Inverse, N: tl.constexpr, P: tl.constexpr):
        # One CTA for each (batch, head, donor); compact in original occurrence order.
        row = tl.program_id(0)
        i = tl.arange(0, P)
        sel = tl.load(IDs + (row // N) * (4 * N) + i, i < 4 * N, -1) == row % N
        rank = tl.cumsum(sel.to(tl.int32), 0)
        dest = Inverse + row * (4 * N + 1)
        tl.store(dest + rank, i, sel)
        tl.store(dest, tl.sum(sel.to(tl.int32), 0))

    @triton.jit
    def _halves(x, H: tl.constexpr, C: tl.constexpr):
        a, b = tl.split(tl.permute(tl.reshape(x, (2, H, C)), (1, 2, 0)))
        return a + b

    @triton.jit
    def _sum_rows(Grad, Inverse, Out, N: tl.constexpr, D: tl.constexpr, C: tl.constexpr):
        row = tl.program_id(1)
        cols = tl.program_id(0) * C + tl.arange(0, C)
        grad = Grad + (row // N) * (4 * N * D)
        meta = Inverse + row * (4 * N + 1)
        count = tl.load(meta)
        acc = tl.full((C,), 0.0, tl.float32)
        start = 0
        # CUDA ATen deterministic indexing is serial for <32 and uses a 32-lane
        # striped sum/tree then a serial suffix for >=32.
        if count >= 32:
            start = (count // 32) * 32
            sums = tl.full((32, C), 0.0, tl.float32)
            for base in range(0, start, 32):
                rows = tl.load(meta + 1 + base + tl.arange(0, 32))
                sums += tl.load(grad + rows[:, None] * D + cols[None, :]).to(tl.float32)
            s16 = _halves(sums, 16, C)
            s8 = _halves(s16, 8, C)
            s4 = _halves(s8, 4, C)
            s2 = _halves(s4, 2, C)
            acc = tl.reshape(_halves(s2, 1, C), (C,))
        for k in range(start, count):
            src = tl.load(meta + 1 + k)
            acc += tl.load(grad + src * D + cols).to(tl.float32)
        tl.store(Out + row * D + cols, acc)

    if not hasattr(getattr(torch.ops, "flashrelay_train", None), "tile_vjp"):

        @torch.library.triton_op("flashrelay_train::tile_vjp", mutates_args={})
        def _tile_vjp_impl(g: Tensor, ids: Tensor) -> Tensor:
            b, size, d = g.shape
            n = size // 4
            # Storage compacted by occurrences, never expanded over the channel payload.
            inverse = torch.empty((b * n, size + 1), device=g.device, dtype=torch.int32)
            out = torch.empty((b, n, d), device=g.device, dtype=g.dtype)
            torch.library.wrap_triton(_inverse)[(b * n,)](
                ids.contiguous(), inverse, n, triton.next_power_of_2(size), num_warps=1
            )
            c_tile = 128
            torch.library.wrap_triton(_sum_rows)[(d // c_tile, b * n)](
                g.contiguous(), inverse, out, n, d, c_tile, num_warps=4
            )
            return out

    _TILE_VJP_OP: Any = torch.ops.flashrelay_train.tile_vjp

    class _TileGather(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Tensor, ids: Tensor) -> Tensor:
            ctx.save_for_backward(ids)
            return torch.gather(x, 1, ids.unsqueeze(-1).expand(-1, -1, x.shape[2]))

        @staticmethod
        def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, None]:
            (ids,) = ctx.saved_tensors
            return _TILE_VJP_OP(dy, ids), None


def tile_gather(x: Tensor, ids: Tensor) -> Tensor:
    """Exact first derivative for FlashRelay's BF16 four-donor tile gather on CUDA."""
    if (
        _HAS_TRITON_TILE_GATHER
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.requires_grad
        and torch.is_grad_enabled()
        and x.shape[1] in (16, 36)
        and x.shape[2] in (6144, 8192)
        and ids.shape == (x.shape[0], 4 * x.shape[1])
        and ids.dtype == torch.int64
    ):
        return _TileGather.apply(x, ids)
    return torch.gather(x, 1, ids.unsqueeze(-1).expand(-1, -1, x.shape[2]))


def _tile_gather(x: Tensor, ids: Tensor) -> Tensor:
    if (
        _HAS_TRITON_TILE_GATHER
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and torch.is_grad_enabled()
        and x.requires_grad
        and torch.are_deterministic_algorithms_enabled()
        and x.shape[0] <= 32
    ):
        return tile_gather(x, ids)
    return torch.gather(x, 1, ids.unsqueeze(-1).expand(-1, -1, x.shape[2]))


# ---------------------------------------------------------------------------
# 1. Architecture Constants & Dual-Origin Grid Helpers
# ---------------------------------------------------------------------------

_SCHEMA_ID = 312
_PHASE_LOCK_SCHEMA_ID = 1312  # ours: 312 with phase-locked unpacking layers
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
# 2. Normalization, Relative Fourier Bias, Spectral Bounds, and Spatial FFN
# ---------------------------------------------------------------------------


def _ln_noaffine_fp32(x: Tensor) -> Tensor:
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x.float(), (x.shape[-1],), None, None, 1e-5)


def _rms_cond_nhwc(x: Tensor) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) in FP32 (NHWC)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _rms_cond_nchw(x: Tensor) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) in FP32 (NCHW)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=1, keepdim=True)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _qk_bound_norm(qkvg: Tensor) -> Tensor:
    """Per-token, per-head bounded Q/K content normalization before Fourier concat and IET routing."""
    qk = qkvg[..., :192]
    vg = qkvg[..., 192:]
    with torch.amp.autocast(device_type=qkvg.device.type, enabled=False):
        qkf = qk.float().view(*qk.shape[:-1], 8, 24)
        m2 = qkf.square().mean(dim=-1, keepdim=True)
        inv = _SQRT_2 * torch.rsqrt(1.0 + m2)
        qk_hat = (qkf * inv).reshape_as(qk).to(qkvg.dtype)
    return torch.cat((qk_hat, vg), dim=-1)


def _pos_bound_gain(g: Tensor) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, 2.5) with exact f(1)=1, f'(1)=1."""
    return _GAIN_LO + _GAIN_SPAN * torch.sigmoid((g - 1.0) * _GAIN_INV_SLOPE + _GAIN_BIAS)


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
        qk_norm: bool = True,
        bounded_wn: bool = True,
        pos_bound: bool = True,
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
                    f"smooth_q_far_head={sqh} requires non-shifted far heads "
                    f"(n_far={self.n_far}, far_shift={self.far_shift})"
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
        return g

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
        return _qk_bound_norm(qkvg) if self.qk_norm else qkvg

    def attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if not self.training:
            return F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        # Center keys and values per head over each window to keep SDPA backward well-conditioned.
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
        out = self.attention(torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w)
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
        out = self.attention(torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w)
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
    k_sel = _tile_gather(k_t.reshape(bn, nt, 256 * 24), flat_ids).reshape(bsz, nf, nt, 4, 256, 24)
    v_sel = _tile_gather(v_t.reshape(bn, nt, 256 * 32), flat_ids).reshape(bsz, nf, nt, 4, 256, 32)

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
        stable = blk.training or torch.is_autocast_enabled(q_full.device.type)
        with torch.autocast(device_type=q_full.device.type, enabled=False) if stable else nullcontext():
            keys = k_full.squeeze(1)
            if stable:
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
# 5. Residual Trunk Groups, Dual-Origin Crossing, and Regional Flash-ATD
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
        qk_norm: bool = True,
        bounded_wn: bool = True,
        pos_bound: bool = True,
        rms_cond: bool = True,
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

    def forward(self, x: Tensor, use_check: bool = False) -> Tensor:
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        for i, blk in enumerate(self.blocks):
            role = self.iet_roles.get(i, "std")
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
                xc = _rms_cond_nhwc(x) if self.rms_cond else x
                x = x + self.mid_conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        xc = _rms_cond_nhwc(x) if self.rms_cond else x
        return x + self.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class PhaseCrossing(nn.Module):
    """Project (0,0) trunk features onto the (1,1) auxiliary grid and apply a 3x3 update."""

    def __init__(self, dim: int = 128, rms_cond: bool = True) -> None:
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


class RegionalFlashATD(nn.Module):
    """Zero-sort 64-atom soft-clustering dictionary aggregated over 3x3 of 32x32 tiles."""

    def __init__(
        self,
        dim: int = 128,
        n_slots: int = 64,
        dict_gain: float = 1.0,
        tau_gain: float = 1.0,
        gate_gain: float = 1.0,
        tau_max: float = _ATD_TAU_MAX,
        gate_bound: float | None = _ATD_GATE_BOUND,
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
# 6. Paired Haar Luma Head & Chroma-Anchored Native Color Transport
# ---------------------------------------------------------------------------


class SideTappedPhaseHead(nn.Module):
    """Sub-pixel luma detail head combining dual-origin side taps and exit-tower features."""

    def __init__(self, dim: int = 128, tail_mid_ch: int = 32, stem_ch: int = 16, hid: int = 48) -> None:
        super().__init__()
        if hid != 48:
            raise ValueError(f"SideTappedPhaseHead expects hid=48, got {hid}")
        self.hid = hid
        self.split_chroma = True
        self.side_tap = nn.Conv2d(dim, 64, 3, padding=1)
        self.in_conv = nn.Conv2d(tail_mid_ch + stem_ch + 16, 2 * hid, 3, padding=1)
        self.gate_norm = LayerNorm32(hid)
        self.gate_dw_luma = nn.Conv2d(32, 32, 3, padding=1, groups=32)
        self.gate_smooth_scale = nn.Parameter(torch.ones(16))
        self.gate_smooth_bias = nn.Parameter(torch.zeros(16))
        # Match historical initialization RNG sequence before replacing out_y for luma-only readout.
        self.out_y = nn.Conv2d(32, 3, 3, padding=1)
        self._init_out_cdc = nn.Conv2d(8, 2, 1, bias=True)
        self._init_out_cac = nn.Conv2d(8, 6, 3, padding=1)
        binom = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ) * (1.0 / 16.0)
        haar_inv = torch.tensor(
            [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]],
            dtype=torch.float32,
        ) * 0.5
        self._binom_k: Tensor
        self._haar_inv: Tensor
        self.register_buffer("_binom_k", binom.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("_haar_inv", haar_inv, persistent=False)

    def tap_origin0(self, x_bhwc: Tensor) -> Tensor:
        return F.pixel_shuffle(self.side_tap(x_bhwc.permute(0, 3, 1, 2)), 2)

    def tap_origin11_fill(self, s_bhwc: Tensor, p0_lr: Tensor) -> Tensor:
        return _unpack_origin11_fill(self.side_tap(s_bhwc.permute(0, 3, 1, 2)), p0_lr)

    def effective_gate_dw(self) -> tuple[Tensor, Tensor]:
        g = float(getattr(self.gate_dw_luma, "dw_gain", 1.0))
        w_luma = self.gate_dw_luma.weight.float() * g if g != 1.0 else self.gate_dw_luma.weight.float()
        w_smooth = self.gate_smooth_scale.float().view(16, 1, 1, 1) * self._binom_k.to(
            device=self.gate_smooth_scale.device, dtype=torch.float32
        )
        assert self.gate_dw_luma.bias is not None
        w_dw = torch.cat((w_luma, w_smooth), dim=0)
        b_dw = torch.cat((self.gate_dw_luma.bias.float(), self.gate_smooth_bias.float()), dim=0)
        return w_dw, b_dw


# Stencil order is shared with the TensorRT color-transport and output operators.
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
    xy = torch.tensor([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=torch.float64)
    phase = torch.tensor(PHASE, dtype=xy.dtype)
    h = torch.stack((torch.ones_like(phase[:, 0]), phase[:, 1], phase[:, 0], phase.prod(1)), 1) * 0.5
    b = _planes(xy)
    frame = torch.kron(h.T.contiguous(), b.T.contiguous())
    v = frame[0].reshape(4, 9) + (0.25 * phase @ xy.T) * (1.5 / 6.0)
    frame[0] = v.flatten() / v.norm()
    return frame[[i for i in range(36) if i < 9 or i % 9 >= 3]].float()


def transport_frame() -> Tensor:
    """Two native slopes, six local curvatures, and eight wider curvatures."""
    xy = torch.tensor(SITES, dtype=torch.float64)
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
    """Fixed FP32 native-lattice analyzer providing local slope and curvature coordinates."""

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
                [p[:, :, 3 + y : 3 + y + h, 3 + x : 3 + x + w] - z for y, x in SITES[1:]],
                2,
            )
            return torch.einsum("bcnhw,nk->bckhw", offsets, self.basis[1:])

    @staticmethod
    def features(z: Tensor) -> Tensor:
        ink = torch.cat((z[:, 1:, :3], z[:, 1:, 7:8]), 2).flatten(1, 2)
        return torch.cat((z[:, 0, :8], ink), 1)


class InkRead(nn.Module):
    """Primary-origin color transport command readout with spectral bound and affine balance."""

    def __init__(self) -> None:
        super().__init__()
        self.balance = BalanceRead()
        self.read = nn.Conv2d(64, 59, 3, padding=0)
        with torch.no_grad():
            self.read.bias.zero_()
            self.read.bias[2].fill_(1.0)
            self.read.weight.mul_(0.15)

    def kernels(self) -> tuple[Tensor, Tensor]:
        base, ink = self.read.weight.split((3, 56))
        ink = ink - 0.875 * ink.mean((-2, -1), keepdim=True)
        coeff = _spectral_bound_weight(torch.cat((base, ink)), 6.0)
        b = self.read.bias
        assert b is not None
        bias = F.pad(torch.cat((b[:3], b[3:] * 0.125)), (0, 8))
        return torch.cat((coeff, self.balance.kernel())), bias

    def forward(self, t0: Tensor, full: Tensor, geometry: Tensor) -> Tensor:
        with torch.autocast(t0.device.type, enabled=False):
            source = torch.cat((t0.float(), full.float(), geometry.float()), 1)
            return F.conv2d(F.pad(source, (1,) * 4, mode="replicate"), *self.kernels())


class InferenceInk(nn.Module):
    """Materialized export-only color command convolution produced by `prepare_for_export()`."""

    def __init__(self, raw: InkRead) -> None:
        super().__init__()
        kernel, bias = raw.kernels()
        self.register_buffer("weight", kernel.detach().clone())
        self.register_buffer("bias", bias.detach().clone())

    def forward(self, t0: Tensor, full: Tensor, geometry: Tensor) -> Tensor:
        source = torch.cat((t0, full, geometry), dim=1)
        return F.conv2d(F.pad(source, (1,) * 4, mode="replicate"), self.weight, self.bias)


# ---------------------------------------------------------------------------
# 7. Inference-Folded SlowGain & Bounded Conditioning Wrappers
# ---------------------------------------------------------------------------


class GainDWConv2d(nn.Conv2d):
    dw_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input, self.weight * self.dw_gain, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class GainConv2d(nn.Conv2d):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input, self.weight * self.w_gain, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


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


class PhaseLockedConv2d(nn.Conv2d):
    """3x3 convolution whose response to flat features is the same in the four phases of each 2x2 cell.

    Without this, a layer that writes a 2x2 cell can learn a fixed offset per phase, and GAN training
    turns it into a grid. `zero_sum` drops the flat response altogether (for Haar detail bands).
    """

    spectral_rho: float | None = None
    zero_sum: bool = False
    nhwc: bool = False

    @classmethod
    def replacing(cls, mod: nn.Conv2d | nn.Linear, *, zero_sum: bool = False) -> PhaseLockedConv2d:
        """The locked version of an unpacking layer; a Linear becomes the centre tap of an NHWC 3x3 convolution."""
        w = mod.weight.detach()
        new = cls(w.shape[1], w.shape[0], 3, padding=1, bias=mod.bias is not None, padding_mode="replicate")
        new.zero_sum = zero_sum
        new.nhwc = isinstance(mod, nn.Linear)
        new.spectral_rho = getattr(mod, "spectral_rho", None)
        with torch.no_grad():
            new.weight.copy_(F.pad(w[:, :, None, None], (1,) * 4) if new.nhwc else w)
            if mod.bias is not None and new.bias is not None:
                new.bias.copy_(mod.bias)
        return new

    def effective(self) -> tuple[Tensor, Tensor | None]:
        with torch.autocast(self.weight.device.type, enabled=False):
            w, b = self.weight.float(), self.bias
            flat = w.mean((-2, -1), keepdim=True)
            w = w - flat
            if not self.zero_sum:
                w = w + flat.unflatten(0, (-1, 4)).mean(1).repeat_interleave(4, 0)
            if b is not None:
                b = b.float().unflatten(0, (-1, 4)).mean(1).repeat_interleave(4, 0)
            if self.spectral_rho is not None:
                w = _spectral_bound_weight(w, self.spectral_rho)
            return w, b

    @torch.no_grad()
    def fold(self) -> None:
        w, b = self.effective()
        self.weight.copy_(w)
        if self.bias is not None and b is not None:
            self.bias.copy_(b)
        self.spectral_rho = None

    def forward(self, input: Tensor) -> Tensor:
        if self.nhwc:
            return self._conv_forward(input.permute(0, 3, 1, 2), *self.effective()).permute(0, 2, 3, 1)
        return self._conv_forward(input, *self.effective())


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


def _apply_bounded_conditioning(
    model: nn.Module, gain: float = _SLOW_GAIN, *, scale_weights: bool = True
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
            mod.pos_bound = True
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
            and leaf in ("mid_conv", "conv", "conv_s", "mid_conv_g5", "conv_g5", "conv_after", "tail_unpack", "tail_mix")
        ):
            rho = _TAIL_SPECTRAL_CAP if leaf in ("conv_after", "tail_unpack", "tail_mix") else _RESIDUAL_SPECTRAL_CAP
            mod.__class__ = SpectralConv2d
            mod.spectral_rho = float(rho)
            counts["spectral_conv"] += 1
    return counts


def _fold_conditioning_wrappers(model: nn.Module) -> None:
    """Fold SlowGain, bounded LayerNorm, and spectral Conv2d/Linear wrappers into plain modules."""
    for mod in model.modules():
        if isinstance(mod, GainDWConv2d):
            g = float(getattr(mod, "dw_gain", _SLOW_GAIN))
            with torch.no_grad():
                mod.weight.data.mul_(g)
            mod.__class__ = nn.Conv2d
            mod.__dict__.pop("dw_gain", None)
        elif isinstance(mod, PhaseLockedConv2d):
            mod.fold()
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


def normalize_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip compile/DDP wrapper prefixes (`_orig_mod.`, `module.`) from checkpoint keys."""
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


# ---------------------------------------------------------------------------
# 8. FlashRelay Top-Level Architecture & Inference Folding
# ---------------------------------------------------------------------------


class FlashRelay(nn.Module):
    """FlashRelay 2x super-resolution Transformer (C=128, 48 blocks, 8,813,327 params)."""

    compile_fullgraph = True
    compile_dynamic = False
    _cuda_accel_ready = False
    arch_version = 3  # flashrelay_accel: no FP32-protected blocks, RMS-conditioned tail
    scale = 2
    unit = 4

    def __init__(self, scale: int = 2, use_check: bool = False, phase_lock: bool = False) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError(f"FlashRelay currently supports scale=2, got {scale}.")
        self.scale = 2
        self.dim = 128
        self.unit = 4
        self.phase_lock = bool(phase_lock)
        self.schema = _PHASE_LOCK_SCHEMA_ID if phase_lock else _SCHEMA_ID
        self.use_check = bool(use_check)
        self.g5_roles = dict(_G5_IET_ROLES)
        self.tail_linear_blend = float(_TAIL_LINEAR_BLEND)

        self._flashrelay_schema: Tensor
        self.register_buffer(
            "_flashrelay_schema",
            torch.tensor([self.schema, 0, 0], dtype=torch.int32),
            persistent=True,
        )
        self.mean: Tensor
        self.register_buffer("mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False)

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

        # Origin-(1,1) delay stream and regional Flash-ATD at G4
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
        self.cross_g5 = PhaseCrossing(128, rms_cond=True)

        # Paired dual-origin tail, 2-block private exit tower, and Haar luma detail head
        self.conv_after = nn.Conv2d(128, 128, 3, padding=1)
        self.tail_unpack = nn.Conv2d(128, 128, 3, padding=1)
        self.side_unpack = nn.Linear(128, 128)
        self.tail_mix = nn.Conv2d(32 + 16, 32, 3, padding=1)
        self.tail_origin_bias = nn.Parameter(torch.zeros(2, 32))
        # Preserve trunk initialization RNG ordering for paired comparisons.
        _ = nn.Conv2d(32, 12, 3, padding=1)
        self.phase_head = SideTappedPhaseHead(dim=128, tail_mid_ch=32, stem_ch=16, hid=48)

        self.priv_block = BifocalBlock(
            dim=128, ffn_dim=128, n_near=2, near_shift=0, far_shift=False,
            qk_norm=True, bounded_wn=True, pos_bound=True,
        )
        self.priv_block_2 = BifocalBlock(
            dim=128, ffn_dim=128, n_near=2, near_shift=4, far_shift=True,
            qk_norm=True, bounded_wn=True, pos_bound=True,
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

        self._init_core_weights()
        self.gain_counts = _apply_bounded_conditioning(self, gain=_SLOW_GAIN, scale_weights=True)

        # Convert detail readout to paired luma + primary-origin chroma-anchored transport.
        del self.phase_head._init_out_cdc, self.phase_head._init_out_cac
        self.phase_head.out_y = nn.Conv2d(48, 3, 3, padding=1, bias=False)
        self.tail_y = nn.Conv2d(32, 4, 3, padding=1, bias=False)
        nn.init.zeros_(self.phase_head.out_y.weight)
        nn.init.zeros_(self.tail_y.weight)
        self.native = NativeTransport()
        self.ink = InkRead()
        with torch.no_grad():
            self.ink.read.weight.zero_()
            self.ink.balance.coeff.zero_()

        if phase_lock:
            lock = PhaseLockedConv2d.replacing
            self.tail_unpack = lock(self.tail_unpack)
            self.side_unpack = lock(self.side_unpack)
            self.priv_proj = lock(self.priv_proj)
            self.phase_head.side_tap = lock(self.phase_head.side_tap)
            self.phase_head.out_y = lock(self.phase_head.out_y, zero_sum=True)
            self.tail_y = lock(self.tail_y)

    def _init_core_weights(self) -> None:
        _init_linear_and_ln(self)
        self.phase_head.gate_dw_luma.reset_parameters()
        nn.init.ones_(self.phase_head.gate_smooth_scale)
        nn.init.zeros_(self.phase_head.gate_smooth_bias)
        for conv in (self.phase_head.out_y, self.phase_head._init_out_cdc, self.phase_head._init_out_cac):
            nn.init.zeros_(conv.weight)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

        for mod in self.modules():
            if isinstance(mod, BifocalBlock) and mod.smooth_q_gate is not None:
                nn.init.zeros_(mod.smooth_q_gate.weight)
                if mod.smooth_q_gate.bias is not None:
                    nn.init.zeros_(mod.smooth_q_gate.bias)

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

        for mod in (self.mid_conv_g5, self.conv_g5, self.rev_proj_g2, self.rev_proj_g4):
            nn.init.zeros_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    @property
    def compile_cache_key_tag(self) -> str:
        suffix = "triton-" if _HAS_TRITON_TILE_GATHER else ""
        return f"flashrelay-{self.schema}-{suffix}" + ("check" if self.use_check else "full")

    def prepare_for_compile(
        self,
        *,
        input_shape: tuple[int, ...] | None = None,
        input_dtype: torch.dtype | None = None,
    ) -> None:
        """Prewarm static device tables before torch.compile or CUDA Graph capture."""
        del input_shape, input_dtype
        if self.use_check and _CUDA_ACCEL is not None:
            _CUDA_ACCEL.enable_checkpoint_compile()
        if self.mean.is_cuda:
            _get_seed_offsets(self.mean.device)
            self._load_kernels()
            if self._cuda_accel_ready and _CUDA_ACCEL is not None:
                _CUDA_ACCEL.prewarm_device_tables(self.mean.device, _SEED_OFFSETS)

    def _load_kernels(self) -> None:
        if self.training and self.mean.is_cuda and _CUDA_ACCEL is not None and not self._cuda_accel_ready:
            self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))

    def _apply(self, fn: Any, recurse: bool = True) -> FlashRelay:
        super()._apply(fn, recurse)
        self._load_kernels()
        return self

    def train(self, mode: bool = True) -> FlashRelay:
        super().train(mode)
        self._load_kernels()
        return self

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
        if prefix:
            matched_keys = [k for k in state_dict if isinstance(k, str) and k.startswith(prefix)]
            sub_sd = {k[len(prefix) :]: state_dict[k] for k in matched_keys}
        else:
            matched_keys = list(state_dict.keys())
            sub_sd = dict(state_dict)

        if any(isinstance(k, str) and k.startswith(("_orig_mod.", "module.")) for k in sub_sd):
            norm_sub = normalize_state_dict(sub_sd)
            for old_k in matched_keys:
                state_dict.pop(old_k, None)
            for new_k, val in norm_sub.items():
                state_dict[prefix + new_k] = val
        else:
            norm_sub = sub_sd

        marker = norm_sub.get("_flashrelay_schema")
        if not isinstance(marker, Tensor) or marker.dtype != torch.int32 or marker.numel() != 3:
            raise ValueError(
                f"Expected a raw FlashRelay checkpoint with int32 _flashrelay_schema [{self.schema}, 0, 0]."
            )
        vals = marker.detach().cpu().tolist()
        if vals == [self.schema, 1, 1]:
            raise ValueError("Folded FlashRelay inference weights cannot be loaded into a trainable model.")
        if vals != [self.schema, 0, 0]:
            raise ValueError(
                f"Incompatible FlashRelay checkpoint schema {vals}; expected [{self.schema}, 0, 0]."
            )

        expected = self.state_dict(prefix="")
        if expected.keys() != norm_sub.keys():
            missing = len(expected.keys() - norm_sub.keys())
            extra = len(norm_sub.keys() - expected.keys())
            raise ValueError(
                f"Incomplete or unexpected FlashRelay checkpoint keys (missing={missing}, unexpected={extra})."
            )
        for key, tensor in expected.items():
            value = norm_sub[key]
            if not isinstance(value, Tensor) or value.shape != tensor.shape or value.dtype != tensor.dtype:
                raise ValueError(
                    f"Invalid dtype or shape for {key}: got "
                    f"{getattr(value, 'shape', None)}/{getattr(value, 'dtype', None)}, "
                    f"expected {tuple(tensor.shape)}/{tensor.dtype}."
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def fold_for_export(self) -> FlashRelay:
        """Fold SlowGain, bounded LayerNorm, spectral caps, and ATD gains in-place."""
        _fold_conditioning_wrappers(self)
        self.atd_g4.fold_all_gains()
        for m in self.modules():
            if isinstance(m, BifocalBlock) and m.wn_gain is not None and m.bounded_wn:
                g_eff = m.effective_wn_gain()
                assert g_eff is not None
                m.wn_gain.data.copy_(g_eff.to(m.wn_gain.dtype))
                m.bounded_wn = False
        self.gain_counts = {}
        self._flashrelay_schema[1] = 1
        return self

    @torch.no_grad()
    def fold_weight_norms(self) -> FlashRelay:
        """Fold per-row Q/K/Gate weight norms into `qkvg.weight` in-place."""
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
        self._flashrelay_schema[2] = 1
        return self

    @torch.no_grad()
    def prepare_for_export(self) -> FoldedFlashRelay:
        """Return a deep-copied, frozen CPU FP32 inference model with all gains and heads folded."""
        if type(self) is not FlashRelay or self.training or self._flashrelay_schema.tolist() != [self.schema, 0, 0]:
            raise ValueError(f"Expected an unfused eval FlashRelay [{self.schema}, 0, 0] model.")
        if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in self.parameters()):
            raise ValueError("prepare_for_export() requires canonical FP32 parameters on CPU.")
        m = copy.deepcopy(self)
        m.fold_for_export()
        m.fold_weight_norms()
        if m._flashrelay_schema.tolist() != [m.schema, 1, 1]:
            raise RuntimeError(f"Unexpected folded schema marker: {m._flashrelay_schema.tolist()}")
        m.ink = InferenceInk(m.ink)
        ph = m.phase_head
        gw, gb = ph.effective_gate_dw()
        m.register_buffer("gate_w", gw)
        m.register_buffer("gate_b", gb)
        if m.tail_y.bias is not None or ph.out_y.bias is not None:
            raise ValueError("Luma output convolutions must be bias-free before merging.")
        lifted = torch.einsum("pq,qchw->pchw", ph._haar_inv, ph.out_y.weight)
        m.register_buffer("luma_w", torch.cat((m.tail_y.weight, lifted), dim=1))
        del m.tail_y, ph.out_y, ph.gate_dw_luma, ph.gate_smooth_scale, ph.gate_smooth_bias
        m.__class__ = FoldedFlashRelay
        m.requires_grad_(False)
        return m.eval()

    @staticmethod
    def reverse(side: Tensor) -> Tensor:
        a = _unpack_origin11_zero(side.permute(0, 3, 1, 2))
        return F.pixel_unshuffle(a, 2).permute(0, 2, 3, 1)

    def trunk(
        self, x: Tensor, check: bool
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[Tensor, Tensor]]:
        h, w = x.shape[-2:]
        dh, dw = (-h) % 4, (-w) % 4
        xp = x
        if dh or dw:
            mode = "reflect" if h > dh and w > dw else "replicate"
            xp = F.pad(x, (0, dw, 0, dh), mode=mode)
        feat = xp - self.mean.to(xp.dtype)
        full = F.gelu(self.stem_full(feat))
        x_full = torch.cat((feat, full), 1)
        first = self.stem_pack(F.pixel_unshuffle(x_full, 2))
        state = first.permute(0, 2, 3, 1).contiguous()
        side = self.stem_pack(_pack_origin11_nchw(x_full)).permute(0, 2, 3, 1).contiguous()
        g2_pair: tuple[Tensor, Tensor] | None = None
        for i, group in enumerate(self.groups):
            state = group(state, use_check=check)
            if i == 0:
                side = self.cross_g0(side, state)
            elif i == 2:
                side = self.cross_g2(side, state)
                state = state + self.rev_proj_g2(self.reverse(side))
                g2_pair = (state, side)
            elif i == 4:
                side = side + self.side_ffn_g4(self.side_norm_g4(side))
                side = self.cross_g4(side, state)
                state = state + self.rev_proj_g4(self.reverse(side))
                state = self.atd_g4(state)
        assert g2_pair is not None
        state = self.synthesis(state, full, check)
        side = self.cross_g5(side, state)
        return state, side, first, full, g2_pair

    def synthesis(self, state: Tensor, full: Tensor, check: bool) -> Tensor:
        y = state + self.mid_conv_g5(_rms_cond_nhwc(state).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        dy = F.pixel_shuffle(self.chart_d(y).permute(0, 3, 1, 2), 2)
        ef = self.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z = F.pixel_unshuffle(dy + ef, 2).permute(0, 2, 3, 1).contiguous()
        cur = h1 = h2 = u = z
        seed: tuple[Tensor, Tensor] | None = None
        reuse: Tensor | None = None
        for i, blk in enumerate(self.g5_blocks):
            role = self.g5_roles.get(i, "std")
            if role == "std":
                cur = _run_selective_ckpt(blk, cur) if check else blk(cur)
            else:
                assert isinstance(blk, BifocalBlock)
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
        x5 = y + 0.5 * (self.synth_0(h1 - z) + self.synth_1(d)) + 0.25 * self.g5_proj13(cur - u)
        return x5 + self.conv_g5(_rms_cond_nhwc(x5).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    def reads(
        self,
        g: Tensor,
        side: Tensor,
        first: Tensor,
        full: Tensor,
        g2_pair: tuple[Tensor, Tensor],
        check: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        body = self.conv_after(_rms_cond_nhwc(g).permute(0, 3, 1, 2)) + first
        u0 = F.pixel_shuffle(self.tail_unpack(_rms_cond_nchw(body)), 2)
        u1 = _unpack_origin11_fill(self.side_unpack(_rms_cond_nhwc(side)).permute(0, 3, 1, 2), u0)

        def _mix(u_in: Tensor, idx: int) -> Tensor:
            a = self.tail_mix(torch.cat((u_in, full), 1))
            return _tail_act(a + self.tail_origin_bias[idx].to(a.dtype).view(1, 32, 1, 1), self.tail_linear_blend)

        t0 = _mix(u0, 0)
        t = 0.5 * (t0 + _mix(u1, 1))
        p0 = self.phase_head.tap_origin0(g2_pair[0])
        p = 0.5 * (p0 + self.phase_head.tap_origin11_fill(g2_pair[1], p0))
        k = torch.cat((t[:, :16], p[:, :8], full[:, :8]), 1)
        a, b, c, d = k[:, :, ::2, ::2], k[:, :, ::2, 1::2], k[:, :, 1::2, ::2], k[:, :, 1::2, 1::2]
        h = 0.5 * torch.cat((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), 1).permute(0, 2, 3, 1)
        nh = _ln_noaffine_fp32(h)
        src = (_SQRT_7_8 * _ln_noaffine_fp32(g) + _SQRT_1_8 * (nh[..., self.perm_idx] * self.perm_sgn)).to(g.dtype)
        if check:
            mid = _run_selective_ckpt(self.priv_block, src)
            end = _run_selective_ckpt(self.priv_block_2, mid)
        else:
            end = self.priv_block_2(self.priv_block(src))
        dv = F.pixel_shuffle(self.priv_proj(end - src).permute(0, 3, 1, 2), 2)
        return t0, t, t + 0.125 * dv, p, full

    def predict_y(self, t: Tensor, prime: Tensor, p: Tensor, full: Tensor) -> Tensor:
        head = self.phase_head
        a, b = head.in_conv(torch.cat((prime, full, p), 1)).chunk(2, 1)
        g = head.gate_norm(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        w, bias = head.effective_gate_dw()
        gate = F.conv2d(g, w.to(g.dtype), bias.to(g.dtype), padding=1, groups=48)
        ac = head.out_y(F.gelu(a) * torch.sigmoid(gate))
        direct = self.tail_y(t)
        with torch.autocast(t.device.type, enabled=False):
            phase = F.conv2d(ac.float(), head._haar_inv.float()[:, :, None, None])
            return direct.float() + phase

    def geometry(self, z: Tensor) -> Tensor:
        # Eight absolute luma cues followed by eight signed chroma-only orientation hints.
        with torch.autocast(z.device.type, enabled=False):
            signed = self.native.features(z.float())
            u, v = signed[:, 8:].chunk(2, 1)
            a, b = u[:, 2:3], v[:, 2:3]
            c, d = u[:, 3:4], v[:, 3:4]
            eps = 2.0 / 255.0
            inv = torch.rsqrt(a * a + b * b + c * c + d * d + eps**2)
            first = (u * a + v * b) * inv
            other = (u * c + v * d) * inv
            energy = (u[:, :2].square() + v[:, :2].square()).sum(1, keepdim=True)
            slope = 0.5 * energy / (torch.sqrt(energy + eps**2) + eps)
            return torch.cat((signed[:, :8].abs(), first, other[:, :2], slope, other[:, 3:]), 1)

    def project(self, rgb: Tensor, z: Tensor, dy: Tensor, control: Tensor) -> Tensor:
        with torch.autocast(z.device.type, enabled=False):
            b, _, h, w = control.shape
            flow, aperture, ink, turn = control.float().split((2, 1, 56, 8), 1)
            wide_c = torch.sigmoid(aperture)
            ink = ink.reshape(b, 4, 14, h, w)
            e = z[:, 0, 2:].square().sum(1, keepdim=True)
            strength = e / (e + 1.0 / 255**2)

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

            slope = flow * torch.rsqrt(1.0 + 24.0 * flow.square().sum(1, keepdim=True))
            move = (slope[:, None] * z[:, 1:, :2]).sum(2, keepdim=True)
            ramp = torch.einsum("pj,bcjhw->bcphw", self.native.slope_fix, z[:, :, :2])
            dy = strength * (dy - ramp[:, 0]) + ramp[:, 0]
            dr, db = (local_c + move + ramp[:, 1:]).unbind(1)
            dg = dy - 0.299 * dr - 0.114 * db
            return F.pixel_shuffle(torch.cat((dg + dr, dg, dg + db), 1), 2)

    def forward(self, x: Tensor) -> Tensor:
        check = self.use_check and self.training and torch.is_grad_enabled()
        fast = (
            self._cuda_accel_ready
            and _CUDA_ACCEL is not None
            and self.training
            and torch.is_grad_enabled()
            and x.is_cuda
            and self.stem_full.weight.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        if fast and _CUDA_ACCEL is not None:
            t0, t, prime, p, full = _CUDA_ACCEL.features312(self, x, check, sys.modules[__name__])
        else:
            t0, t, prime, p, full = self.reads(*self.trunk(x, check), check)
        h, w = x.shape[-2:]
        dy = self.predict_y(t, prime, p, full)[..., :h, :w]
        z = self.native.analyse(x)
        ink = self.ink(t0[..., :h, :w], full[..., :h, :w], self.geometry(z))
        with torch.autocast(x.device.type, enabled=False):
            base = F.interpolate(x.float(), scale_factor=2, mode="bicubic", align_corners=False)
            detail = self.project(x, z, dy, ink)
            return (base + detail.float()).to(x.dtype)


class FoldedFlashRelay(FlashRelay):
    """Frozen FP32 inference-only FlashRelay returned by `prepare_for_export()`."""

    gate_w: Tensor
    gate_b: Tensor
    luma_w: Tensor

    def forward(self, x: Tensor) -> Tensor:
        if torch.is_autocast_enabled(x.device.type) or x.dtype != torch.float32 or self.luma_w.dtype != torch.float32:
            raise ValueError("FoldedFlashRelay is a canonical FP32 inference/export model.")
        return super().forward(x)

    def train(self, mode: bool = True) -> FoldedFlashRelay:
        if mode:
            raise RuntimeError("Folded FlashRelay model is inference-only.")
        return super().train(False)

    def predict_y(self, t: Tensor, prime: Tensor, p: Tensor, full: Tensor) -> Tensor:
        phase = self.phase_head
        a, b = phase.in_conv(torch.cat((prime, full, p), dim=1)).chunk(2, 1)
        raw = phase.gate_norm(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        gate = F.conv2d(raw, self.gate_w, self.gate_b, padding=1, groups=48)
        detail = F.gelu(a) * torch.sigmoid(gate)
        source = torch.cat((t, detail), dim=1)
        if self.phase_lock:
            return F.conv2d(F.pad(source, (1,) * 4, mode="replicate"), self.luma_w)
        return F.conv2d(source, self.luma_w, padding=1)


# ---------------------------------------------------------------------------
# 9. Public Factory and Optional traiNNer Registration
# ---------------------------------------------------------------------------


def flashrelay(scale: int = 2, use_check: bool = False, phase_lock: bool = False) -> FlashRelay:
    """FlashRelay 2x super-resolution model. `phase_lock` keeps flat areas free of a per-phase grid."""
    return FlashRelay(scale=scale, use_check=use_check, phase_lock=phase_lock)


try:
    from traiNNer.utils.registry import ARCH_REGISTRY
except ModuleNotFoundError as error:
    if error.name not in {"traiNNer", "traiNNer.utils", "traiNNer.utils.registry"}:
        raise
else:
    if not callable(getattr(ARCH_REGISTRY, "_obj_map", {}).get("flashrelay")):
        ARCH_REGISTRY.register(flashrelay)
