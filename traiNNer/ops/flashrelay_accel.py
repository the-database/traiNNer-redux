"""CUDA-accelerated training forward path for FlashRelay (SM75-SM120, BF16 & FP16).

Follows traiNNer's layout (`traiNNer/ops/flashrelay_accel.py`). Imported automatically by
`flashrelay_arch.py` during CUDA mixed-precision training; falls back cleanly to pure
PyTorch if the extension in `traiNNer/csrc/flashrelay/` cannot be loaded.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

from . import flashrelay_ops as fops

_SDPA_OPS = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
    torch.ops.flashrelay_train.w8_flash_fwd.default,
)

_COORD_CACHE: dict[tuple[torch.device, int, int], Tensor] = {}
_AXIS_CACHE: dict[tuple[torch.device, int], Tensor] = {}
_SEED_OFF_CACHE: dict[torch.device, Tensor] = {}
_EMPTY_POS_CACHE: dict[torch.device, Tensor] = {}
_INV_PERM_CACHE: dict[tuple[torch.device, int], Tensor] = {}
_SM_MAJOR_CACHE: dict[int, int] = {}


def is_available() -> bool:
    return fops.is_available()


def ensure_loaded(*, allow_jit: bool = True) -> bool:
    return fops.ensure_loaded(allow_jit=allow_jit)


def enable_checkpoint_compile() -> None:
    """Allow AOTAutograd min-cut partitioner to recompute tuple-returning custom ops."""
    import torch._functorch.config as _fc

    _fc.ban_recompute_not_in_allowlist = False
    _fc.ban_recompute_materialized_backward = False


def _selective_checkpoint_policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> CheckpointPolicy:
    del ctx, args, kwargs
    # Recompute SDPA in backward so (Q, K, V, O, LSE) come from one identical execution.
    # Saving forward (O, LSE) while recomputing FP32-centered BF16 keys can cause a 1-ULP
    # score drift between forward and backward Inductor kernels, overflowing FlashAttention
    # exp(S_recomp - LSE_saved) into Inf/NaN when Q/K norms are large.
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


class _FastLinearFn(torch.autograd.Function):
    """Linear using fused cuBLASLt BGRADB (dw + db in one GEMM) in both eager and torch.compile."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        w_t = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        b_t = bias if bias.dtype == x.dtype else bias.to(x.dtype)
        out = F.linear(x, w_t, b_t)
        ctx.save_for_backward(x, w_t)
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype
        return out

    @staticmethod
    def backward(ctx: Any, dout: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        x, w_t = ctx.saved_tensors
        x2 = x.reshape(-1, x.shape[-1])
        dy2 = dout.reshape(-1, dout.shape[-1])
        dx = torch.matmul(dy2, w_t).reshape(x.shape) if ctx.needs_input_grad[0] else None
        dw = None
        db = None
        if ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
            out_fp32 = (ctx.w_dtype == torch.float32 and ctx.b_dtype == torch.float32)
            dw_t, db_t = fops.linear_bwd_dw_db(dy2, x2, out_fp32)
            dw = dw_t.to(ctx.w_dtype) if dw_t.dtype != ctx.w_dtype else dw_t
            db = db_t.to(ctx.b_dtype) if db_t.dtype != ctx.b_dtype else db_t
        else:
            if ctx.needs_input_grad[1]:
                dw_t = torch.matmul(dy2.t(), x2)
                dw = dw_t.to(ctx.w_dtype) if dw_t.dtype != ctx.w_dtype else dw_t
            if ctx.needs_input_grad[2]:
                db = fops.bias_sum_bwd(dy2)
                if db.dtype != ctx.b_dtype:
                    db = db.to(ctx.b_dtype)
        return dx, dw, db


def _fast_linear(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    if (
        torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and bias is not None
        and (bias.shape[0] % 32 == 0)
    ):
        return _FastLinearFn.apply(x, weight, bias)
    return F.linear(x, weight, bias)


def _sm_major(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    val = _SM_MAJOR_CACHE.get(idx)
    if val is None:
        val = int(torch.cuda.get_device_capability(idx)[0])
        if not torch.compiler.is_compiling():
            _SM_MAJOR_CACHE[idx] = val
    return val


def _fused_tokens(x: Tensor) -> bool:
    """Whether the token-mean kernels take x [N, heads, L, D]."""
    return (
        x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.shape[-1] == 32 and x.shape[-2] % 64 == 0
    )


def _add_v_mean(out: Tensor, v_mean: Tensor | None) -> Tensor:
    if v_mean is None:
        return out
    if _fused_tokens(out) and v_mean.dtype == torch.float32:
        return fops.add_token_mean(out, v_mean)
    return (out + v_mean).to(out.dtype)


def _packed_sdpa(q: Tensor, k: Tensor, v: Tensor, blk: Any) -> Tensor:
    """Flatten multi-head SDPA [N, H, L, D] -> [N*H, 1, L, D] and pick optimal backend.

    `blk` is the attention block (K and V are centred while it trains) or a bare scale, as
    FlashRelay tiny's accel passes it (no centring, its numerics unchanged)."""
    n, h, lq, d = q.shape
    lk = k.shape[2]
    if isinstance(blk, (int, float)):
        scale, centre = float(blk), False
    else:
        scale, centre = float(blk.scale), bool(blk.training)

    v_mean: Tensor | None = None
    if centre:
        # Center K and V per head in higher precision to eliminate shared-offset cancellation
        # roundoff in attention backward across all backends (FA2, cuDNN, CUTLASS, W8 CUDA).
        if _fused_tokens(k):
            k, v, v_mean = fops.center_kv(k, v)
        else:
            calc_dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
            k_mean = k.mean(dim=-2, keepdim=True, dtype=calc_dtype)
            v_mean = v.mean(dim=-2, keepdim=True, dtype=calc_dtype)
            k = (k - k_mean).to(k.dtype)
            v = (v - v_mean).to(v.dtype)

    if q.is_cuda and lq == 64 and lk == 64 and d == 32 and q.dtype in (torch.bfloat16, torch.float16):
        major = _sm_major(q.device)
        if 8 <= major < 10:
            # Custom FlashAttention-style 64x64x32 mma.m16n8k16 fwd+bwd (zero atomics, ~2.2-3.4x faster than CUTLASS/FA2!)
            out = fops.w8_flash_attn(
                q.reshape(n * h, 64, 32), k.reshape(n * h, 64, 32), v.reshape(n * h, 64, 32), scale
            ).reshape(n, h, 64, 32)
            return _add_v_mean(out, v_mean)
        if major < 8:
            # Turing (SM75): CUTLASS EFFICIENT_ATTENTION avoids FA2 unavailability / slow fallback
            if h == 1 or (n * h) > 65535:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    out = F.scaled_dot_product_attention(q, k, v, scale=scale)
            else:
                q2 = q.reshape(n * h, 1, lq, d)
                k2 = k.reshape(n * h, 1, lk, d)
                v2 = v.reshape(n * h, 1, lk, d)
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    out = F.scaled_dot_product_attention(q2, k2, v2, scale=scale).reshape(n, h, lq, d)
            return _add_v_mean(out, v_mean)

    if h == 1 or (n * h) > 65535:
        out = F.scaled_dot_product_attention(q, k, v, scale=scale)
    else:
        q2 = q.reshape(n * h, 1, lq, d)
        k2 = k.reshape(n * h, 1, lk, d)
        v2 = v.reshape(n * h, 1, lk, d)
        out = F.scaled_dot_product_attention(q2, k2, v2, scale=scale).reshape(n, h, lq, d)
    return _add_v_mean(out, v_mean)


def _fast_conv2d_nhwc(conv: nn.Conv2d, x_nhwc: Tensor) -> Tensor:
    """Zero-copy NHWC Conv2d keeping activations in channels_last without mutating parameters."""
    if (
        x_nhwc.is_cuda
        and x_nhwc.dtype in (torch.bfloat16, torch.float16)
        and conv.groups == 1
        and not hasattr(conv, "w_gain")
        and not hasattr(conv, "dw_gain")
        and (type(conv) is nn.Conv2d or hasattr(conv, "effective_weight"))
    ):
        w_src = conv.effective_weight() if hasattr(conv, "effective_weight") else conv.weight
        w = w_src.to(dtype=x_nhwc.dtype, memory_format=torch.channels_last)
        b = conv.bias.to(dtype=x_nhwc.dtype) if conv.bias is not None else None
        return F.conv2d(
            x_nhwc.permute(0, 3, 1, 2), w, b, conv.stride, conv.padding, conv.dilation, conv.groups
        ).permute(0, 2, 3, 1)
    return conv(x_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def _get_inv_perm(perm_idx: Tensor) -> Tensor:
    dev = _norm_dev(perm_idx.device)
    key = (dev, id(perm_idx))
    inv = _INV_PERM_CACHE.get(key)
    if inv is None or inv.shape != perm_idx.shape:
        inv = torch.argsort(perm_idx).contiguous()
        if not torch.compiler.is_compiling():
            _INV_PERM_CACHE[key] = inv
    return inv


def _norm_dev(dev: torch.device) -> torch.device:
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _get_rect_coords(dev: torch.device, gh: int, gw: int) -> Tensor:
    dev = _norm_dev(dev)
    key = (dev, gh, gw)
    t = _COORD_CACHE.get(key)
    if t is None:
        gy = torch.arange(gh, device=dev, dtype=torch.float32) - (gh - 1) * 0.5
        gx = torch.arange(gw, device=dev, dtype=torch.float32) - (gw - 1) * 0.5
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        t = torch.stack((yy, xx), dim=-1).reshape(-1, 2).contiguous()
        _COORD_CACHE[key] = t
    return t


def _get_axis_vals(dev: torch.device, max_t: int) -> Tensor:
    dev = _norm_dev(dev)
    key = (dev, max_t)
    t = _AXIS_CACHE.get(key)
    if t is None:
        t = torch.arange(-(max_t - 1), max_t, device=dev, dtype=torch.float32) * 16.0
        _AXIS_CACHE[key] = t
    return t


def _get_seed_offsets(dev: torch.device, offsets: tuple[tuple[int, int], ...]) -> Tensor:
    dev = _norm_dev(dev)
    t = _SEED_OFF_CACHE.get(dev)
    if t is None:
        t = torch.tensor(offsets, device=dev, dtype=torch.long)
        _SEED_OFF_CACHE[dev] = t
    return t


def _get_empty_pos(dev: torch.device) -> Tensor:
    dev = _norm_dev(dev)
    t = _EMPTY_POS_CACHE.get(dev)
    if t is None:
        t = torch.empty((0, 1024, 8), device=dev, dtype=torch.float32)
        _EMPTY_POS_CACHE[dev] = t
    return t


def prewarm_device_tables(
    dev: torch.device,
    seed_offsets: tuple[tuple[int, int], ...],
    max_th: int = 8,
    max_tw: int = 8,
) -> None:
    """Populate static coordinate/offset tables on device before CUDA Graph capture."""
    if dev.type == "cuda":
        _sm_major(dev)
    _get_rect_coords(dev, 8, 8)
    _get_rect_coords(dev, 32, 32)
    _get_rect_coords(dev, 16, 16)
    for m in range(1, max(max_th, max_tw) + 1):
        _get_axis_vals(dev, m)
    _get_seed_offsets(dev, seed_offsets)
    _get_empty_pos(dev)


def _fast_factors_rect(pos: Any, wh: int, ww: int, amp_bound: float) -> tuple[Tensor, Tensor]:
    coords = _get_rect_coords(pos.frequency.device, wh, ww)
    amp_gain = float(getattr(pos, "amp_gain", 1.0))
    return fops.fourier_factors_rect(
        coords, pos.frequency, pos.amplitude_cos, pos.amplitude_sin,
        amp_gain, float(getattr(pos, "content", 24)), amp_bound,
    )


def _fast_fourier_local_and_axis(
    far_pos: Any, max_th: int, max_tw: int, amp_bound: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    dev = far_pos.frequency.device
    loc = _get_rect_coords(dev, 16, 16)
    dy_vals = _get_axis_vals(dev, max_th)
    dx_vals = _get_axis_vals(dev, max_tw)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        freq = far_pos.frequency.float()
        a_raw = far_pos.amplitude_cos.float()
        b_raw = far_pos.amplitude_sin.float()
        amp_gain = float(getattr(far_pos, "amp_gain", 1.0))
        if amp_gain != 1.0:
            a_raw = a_raw * amp_gain
            b_raw = b_raw * amp_gain
        a = (amp_bound * torch.tanh(a_raw / amp_bound))[:, None, :]
        b = (amp_bound * torch.tanh(b_raw / amp_bound))[:, None, :]
        ph = torch.einsum("nd,hcd->hnc", loc, freq)
        cl, sl = ph.cos(), ph.sin()
        sc = math.sqrt(float(far_pos.content))
        pq_loc = torch.cat((a * cl + b * sl, a * sl - b * cl), dim=-1) * sc
        pk_loc = torch.cat((cl, sl), dim=-1)
        phy = dy_vals[None, :, None] * freq[:, None, :, 0]
        phx = dx_vals[None, :, None] * freq[:, None, :, 1]
        return pq_loc, pk_loc, phy.cos(), phy.sin(), phx.cos(), phx.sin()


def _pos_bound_gain(g: Tensor) -> Tensor:
    """The arches' `_pos_bound_gain` in (0.1, 2.5), as one kernel."""
    return fops.pos_bound_gain(g.float(), 0.1, 2.4, 1.0 / 0.5625, math.log(0.6))


def _ln_weight_and_gain(mod: nn.LayerNorm) -> tuple[Tensor, float]:
    if hasattr(mod, "effective_weight"):
        if mod.weight is not None and mod.weight.is_cuda and getattr(mod, "pos_bound", True):
            return _pos_bound_gain(mod.weight), 1.0
        w = mod.effective_weight()
        assert w is not None
        return w, 1.0
    assert mod.weight is not None
    return mod.weight, float(getattr(mod, "w_gain", 1.0))


def _fast_ln128(mod: nn.LayerNorm, x: Tensor) -> Tensor:
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] in (64, 128, 192)
        and mod.weight is not None
        and mod.bias is not None
    ):
        w, w_gain = _ln_weight_and_gain(mod)
        return fops.ln128_gain(x, w, mod.bias, w_gain, float(mod.eps))
    return mod(x)


def _fast_ffn(ffn: Any, x: Tensor) -> Tensor:
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and ffn.ffn_dim in (64, 128, 192):
        fc1_out = _fast_linear(x, ffn.fc1.weight, ffn.fc1.bias)
        w_g, w_gain = _ln_weight_and_gain(ffn.norm_g)
        a, gn = fops.gelu_split_ln128(fc1_out, w_g, ffn.norm_g.bias, w_gain, float(ffn.norm_g.eps))
        dw_gain = float(getattr(ffn.dw, "dw_gain", getattr(ffn.dw, "w_gain", 1.0)))
        ag = fops.dw3x3_mul_nhwc(gn, a, ffn.dw.weight, ffn.dw.bias, dw_gain)
        return _fast_linear(ag, ffn.fc2.weight, ffn.fc2.bias)
    return ffn(x)


# v2: bounded RMS conditioning as one fused kernel per direction (False: the PyTorch `_rms_cond_*`).
FUSE_RMS_COND = True


def _fast_rms_cond(x: Tensor, cdim: int, helpers: Any) -> Tensor:
    """v2 RMS conditioning over channel dim `cdim` (3: NHWC, 1: NCHW); fused where the layout allows."""
    if (
        FUSE_RMS_COND
        and x.is_cuda
        and x.dim() == 4
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[cdim] in (64, 128, 192)
        and x.is_contiguous(memory_format=torch.contiguous_format if cdim == 3 else torch.channels_last)
    ):
        return fops.rms_cond(x, cdim)
    return helpers._rms_cond_nhwc(x) if cdim == 3 else helpers._rms_cond_nchw(x)


# v2: fuse the per-head Q/K bound norm into the kernels (bifocal packs; a one-pass op before IET routing).
# False: the PyTorch `_qk_bound_norm`.
FUSE_QK_NORM = True


def _fast_project_qkvg(blk: Any, y: Tensor, helpers: Any, packed_norm: bool = False) -> Tensor:
    """qkvg projection, Q/K bound-normalized (v2) unless `packed_norm` (the pack kernel normalizes)."""
    if blk.wn_gain is None:
        qkvg = _fast_linear(y, blk.qkvg.weight, blk.qkvg.bias)
    elif getattr(blk, "bounded_wn", False):
        if blk.wn_gain.is_cuda and getattr(blk, "pos_bound", True) and getattr(blk, "_bridge_wn_hi", None) is None:
            g_eff = _pos_bound_gain(blk.wn_gain)
        else:
            g_eff = blk.effective_wn_gain()
        assert g_eff is not None
        code = 0 if y.dtype == torch.bfloat16 else 1
        w_eff = fops.qkvg_wn(blk.qkvg.weight, g_eff, 1.0, code)
        qkvg = _fast_linear(y, w_eff, blk.qkvg.bias)
    else:
        wn_scale = float(getattr(blk, "wn_scale", 1.0))
        code = 0 if y.dtype == torch.bfloat16 else 1
        w_eff = fops.qkvg_wn(blk.qkvg.weight, blk.wn_gain, wn_scale, code)
        qkvg = _fast_linear(y, w_eff, blk.qkvg.bias)
    q_gain = getattr(blk, "q_gain", None)  # per-head Q gain 4**tanh(p), after the norm
    if getattr(blk, "qk_norm", False) and not packed_norm:
        if FUSE_QK_NORM:
            qkvg = fops.qk_bound_norm(qkvg) if q_gain is None else fops.qk_bound_norm_gain(qkvg, q_gain)
        else:
            qkvg = helpers._qk_bound_norm(qkvg)
            if q_gain is not None:
                qkvg = helpers._apply_q_gain(qkvg, q_gain)
    elif q_gain is not None and not packed_norm:
        qkvg = helpers._apply_q_gain(qkvg, q_gain)
    return qkvg


def _fast_bifocal_block_body(blk: Any, x: Tensor, y: Tensor, amp_bound: float, helpers: Any) -> tuple[Tensor, Tensor]:
    """Run BifocalBlock given precomputed y = norm1(x); returns (z, ffn_out) for inter-block res_ln fusion."""
    _, h, w, _ = x.shape
    sq = getattr(blk, "smooth_q_gate", None) is not None and getattr(blk, "smooth_q_far_head", None) is not None
    # v3 smooth-query blends the normalized queries, so its blocks normalize before the pack kernel
    qkn = bool(getattr(blk, "qk_norm", False)) and FUSE_QK_NORM and not sq
    qkvg = _fast_project_qkvg(blk, y, helpers, packed_norm=qkn)
    if sq:
        qkvg = helpers._apply_smooth_q_w32(qkvg, y, blk.smooth_q_gate, blk.n_near + blk.smooth_q_far_head)
    qg = getattr(blk, "q_gain", None) if qkn else None  # fused into the pack kernels with the norm

    pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
    if blk.n_far == 0:
        empty = _get_empty_pos(x.device)
        q_n, k_n, v_n, q_f, _kf, _vf, gate = fops.bifocal_pack_std(
            qkvg, pq_n, pk_n, empty, empty, blk.n_near, blk.near_shift, 0, qkn, qg
        )
        o_n = _packed_sdpa(q_n, k_n, v_n, blk)
        o_gated = fops.bifocal_unpack_gate_std(o_n, q_f, gate, blk.n_near, blk.near_shift, 0)
    else:
        pq_f, pk_f = _fast_factors_rect(blk.far_pos, 32, 32, amp_bound)
        use_compact = blk.far_shift and (h >= 64) and (w >= 64) and (h % 32 == 0) and (w % 32 == 0)
        if use_compact:
            q_n, k_n, v_n, q_c, k_c, v_c, q_e, k_e, v_e, q_i, k_i, v_i, gate = fops.bifocal_pack_w32compact(
                qkvg, pq_n, pk_n, pq_f, pk_f, blk.n_near, blk.near_shift, qkn, qg
            )
            o_n = _packed_sdpa(q_n, k_n, v_n, blk)
            o_c = _packed_sdpa(q_c, k_c, v_c, blk)
            o_e = _packed_sdpa(q_e, k_e, v_e, blk)
            o_i = _packed_sdpa(q_i, k_i, v_i, blk)
            o_gated = fops.bifocal_unpack_gate_w32compact(o_n, o_c, o_e, o_i, gate, blk.n_near, blk.near_shift)
        else:
            fsh = 16 if blk.far_shift else 0
            q_n, k_n, v_n, q_f, k_f, v_f, gate = fops.bifocal_pack_std(
                qkvg, pq_n, pk_n, pq_f, pk_f, blk.n_near, blk.near_shift, fsh, qkn, qg
            )
            o_n = _packed_sdpa(q_n, k_n, v_n, blk)
            o_f = _packed_sdpa(q_f, k_f, v_f, blk)
            o_gated = fops.bifocal_unpack_gate_std(o_n, o_f, gate, blk.n_near, blk.near_shift, fsh)

    proj_out = _fast_linear(o_gated, blk.proj.weight, blk.proj.bias)
    w2, w_gain2 = _ln_weight_and_gain(blk.norm2)
    z, y2 = fops.res_ln128_gain(x, proj_out, w2, blk.norm2.bias, w_gain2, float(blk.norm2.eps))
    return z, _fast_ffn(blk.ffn, y2)


def _fast_bifocal_block(blk: Any, x: Tensor, amp_bound: float, helpers: Any) -> Tensor:
    y = _fast_ln128(blk.norm1, x)
    z, ffn_out = _fast_bifocal_block_body(blk, x, y, amp_bound, helpers)
    return z + ffn_out


@torch.no_grad()
def _fast_pool_descriptors_from_qkvg(qkvg: Tensor, n_near: int, n_far: int, helpers: Any) -> tuple[Tensor, Tensor, int, int]:
    bsz, h, w, _ = qkvg.shape
    pt, pb, pl, pr = helpers._iet_pad_to_16(h, w)
    qk_all = (n_near + n_far) * 24
    q_f = qkvg[..., n_near * 24 : qk_all]
    k_f = qkvg[..., qk_all + n_near * 24 : 2 * qk_all]
    if pb or pr:
        qk = helpers._mirror_pad_bhwc(torch.cat((q_f, k_f), dim=-1), pt, pb, pl, pr)
        q_f, k_f = qk.split((n_far * 24, n_far * 24), dim=-1)
    hp, wp = q_f.shape[1], q_f.shape[2]
    th, tw = hp // 16, wp // 16
    nt = th * tw
    dq = q_f.float().view(bsz, th, 16, tw, 16, n_far, 24).mean(dim=(2, 4)).permute(0, 3, 1, 2, 4).reshape(bsz, n_far, nt, 24)
    dk = k_f.float().view(bsz, th, 16, tw, 16, n_far, 24).mean(dim=(2, 4)).permute(0, 3, 1, 2, 4).reshape(bsz, n_far, nt, 24)
    dq = dq / dq.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dk = dk / dk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return dq, dk, th, tw


@torch.no_grad()
def _fast_route_seed_tiles(dq: Tensor, dk: Tensor, th: int, tw: int, helpers: Any) -> Tensor:
    bsz, nf, nt, _ = dq.shape
    dev = dq.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).unsqueeze(-1)
    qx = (q_idx % tw).unsqueeze(-1)
    offs = _get_seed_offsets(dev, helpers._SEED_OFFSETS)
    cy = qy + offs[:, 0].unsqueeze(0)
    cx = qx + offs[:, 1].unsqueeze(0)
    in_bounds = (cy >= 0) & (cy < th) & (cx >= 0) & (cx < tw)
    cids = torch.where(in_bounds, cy * tw + cx, cy.clamp(0, th - 1) * tw + cx.clamp(0, tw - 1))
    cand_ids = cids.view(1, 1, nt, 16).expand(bsz, nf, nt, 16)
    return helpers._select_top3_lex(dq, dk, cand_ids, tw, helpers._SEED_LOC_LAMBDA, exact_ties=True)


@torch.no_grad()
def _fast_compute_tile_masses(q_full: Tensor, k_full: Tensor, scale: float, chunk_tiles: int = 128) -> Tensor:
    m_tot = q_full.shape[0]
    masses = torch.empty((m_tot, 4), device=q_full.device, dtype=torch.float32)
    for s in range(0, m_tot, chunk_tiles):
        e = min(s + chunk_tiles, m_tot)
        # All four donor tiles compete in one softmax. A reduced-precision
        # score matrix can erase their differences or overflow before logsumexp.
        with torch.autocast(device_type=q_full.device.type, enabled=False):
            qc = q_full[s:e].float() * scale
            kc = k_full[s:e].float()
            kc = kc - kc.mean(dim=1, keepdim=True)
            scores = torch.bmm(qc, kc.transpose(1, 2)).view(e - s, 256, 4, 256)
        masses[s:e] = fops.iet_scores_to_masses(scores)
    return masses


def _fast_iet_block_inner(blk: Any, x: Tensor, tile_ids: Tensor, amp_bound: float, helpers: Any) -> Tensor:
    _, h, w, _ = x.shape
    th = (h + (16 - h % 16) % 16) // 16
    tw = (w + (16 - w % 16) % 16) // 16
    y = _fast_ln128(blk.norm1, x)
    qkvg = _fast_project_qkvg(blk, y, helpers)
    pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
    pq_loc, pk_loc, cy, sy, cx, sx = _fast_fourier_local_and_axis(blk.far_pos, th, tw, amp_bound)
    q_n, k_n, v_n, q_iet, k_iet, v_iet, gate = fops.iet_pack_rot(
        qkvg, tile_ids, pq_n, pk_n, pq_loc, pk_loc, cy, sy, cx, sx, blk.n_near, blk.near_shift
    )
    o_n = _packed_sdpa(q_n, k_n, v_n, blk)
    o_i = _packed_sdpa(q_iet, k_iet, v_iet, blk)
    o_gated = fops.iet_unpack_gate(o_n, o_i, gate, blk.n_near, blk.near_shift)
    proj_out = _fast_linear(o_gated, blk.proj.weight, blk.proj.bias)
    w2, w_gain2 = _ln_weight_and_gain(blk.norm2)
    z, y2 = fops.res_ln128_gain(x, proj_out, w2, blk.norm2.bias, w_gain2, float(blk.norm2.eps))
    return z + _fast_ffn(blk.ffn, y2)


def _fast_iet_block_body(
    blk: Any,
    x: Tensor,
    y: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
    helpers: Any,
) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    """Unchecked IET block given precomputed y = norm1(x); returns (z, ffn_out, seed_state, tile_ids)."""
    bsz, h, w, _ = x.shape
    th = (h + (16 - h % 16) % 16) // 16
    tw = (w + (16 - w % 16) % 16) // 16
    nt = th * tw
    amp_bound = float(helpers._AMP_BOUND)

    qkvg = _fast_project_qkvg(blk, y, helpers)
    if role == "reuse":
        assert reuse_ids is not None
        tile_ids = reuse_ids
    else:
        dq, dk, _, _ = _fast_pool_descriptors_from_qkvg(qkvg, blk.n_near, blk.n_far, helpers)
        if role == "seed":
            tile_ids = _fast_route_seed_tiles(dq, dk, th, tw, helpers)
        elif role == "explore":
            assert seed_state is not None
            tile_ids = helpers._route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw, exact_ties=True)
        else:
            raise ValueError(f"Unknown Flash-IET role: {role}")

    pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
    pq_loc, pk_loc, cy, sy, cx, sx = _fast_fourier_local_and_axis(blk.far_pos, th, tw, amp_bound)
    q_n, k_n, v_n, q_iet, k_iet, v_iet, gate = fops.iet_pack_rot(
        qkvg, tile_ids, pq_n, pk_n, pq_loc, pk_loc, cy, sy, cx, sx, blk.n_near, blk.near_shift
    )
    o_n = _packed_sdpa(q_n, k_n, v_n, blk)
    o_i = _packed_sdpa(q_iet, k_iet, v_iet, blk)

    out_seed_state = seed_state
    if role == "seed":
        masses = _fast_compute_tile_masses(q_iet.squeeze(1), k_iet.squeeze(1), blk.scale).reshape(
            bsz, blk.n_far, nt, 4
        )
        out_seed_state = (tile_ids, masses)

    o_gated = fops.iet_unpack_gate(o_n, o_i, gate, blk.n_near, blk.near_shift)
    proj_out = _fast_linear(o_gated, blk.proj.weight, blk.proj.bias)
    w2, w_gain2 = _ln_weight_and_gain(blk.norm2)
    z, y2 = fops.res_ln128_gain(x, proj_out, w2, blk.norm2.bias, w_gain2, float(blk.norm2.eps))
    return z, _fast_ffn(blk.ffn, y2), out_seed_state, tile_ids


def _fast_iet_block(
    blk: Any,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
    check: bool,
    helpers: Any,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    bsz, h, w, _ = x.shape
    th = (h + (16 - h % 16) % 16) // 16
    tw = (w + (16 - w % 16) % 16) // 16
    nt = th * tw
    amp_bound = float(helpers._AMP_BOUND)

    if check:
        if role == "reuse":
            assert reuse_ids is not None
            tile_ids = reuse_ids
            out_seed_state = seed_state
            out = _run_selective_ckpt(
                partial(_fast_iet_block_inner, blk, amp_bound=amp_bound, helpers=helpers), x, tile_ids
            )
            return out, out_seed_state, tile_ids
        if not torch.compiler.is_compiling():
            # Eager zero-duplicate selective checkpointing: compute routing & masses ONCE inside
            # the forward run of checkpoint (instead of running ln128+qkvg+pack twice in forward!),
            # cache non-differentiable tile_ids for backward recomputation.
            box: list[Any] = [None, seed_state]

            def _ckpt_route_fn(inp: Tensor) -> Tensor:
                y = _fast_ln128(blk.norm1, inp)
                qkvg = _fast_project_qkvg(blk, y, helpers)
                if box[0] is None:
                    with torch.no_grad():
                        dq, dk, _, _ = _fast_pool_descriptors_from_qkvg(qkvg, blk.n_near, blk.n_far, helpers)
                        if role == "seed":
                            t_ids = _fast_route_seed_tiles(dq, dk, th, tw, helpers)
                        else:
                            assert seed_state is not None
                            t_ids = helpers._route_explore_tiles(
                                dq, dk, seed_state[0], seed_state[1], tw, exact_ties=True
                            )
                        box[0] = t_ids
                else:
                    t_ids = box[0]
                pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
                pq_loc, pk_loc, cy, sy, cx, sx = _fast_fourier_local_and_axis(blk.far_pos, th, tw, amp_bound)
                q_n, k_n, v_n, q_iet, k_iet, v_iet, gate = fops.iet_pack_rot(
                    qkvg, t_ids, pq_n, pk_n, pq_loc, pk_loc, cy, sy, cx, sx, blk.n_near, blk.near_shift
                )
                o_n = _packed_sdpa(q_n, k_n, v_n, blk)
                o_i = _packed_sdpa(q_iet, k_iet, v_iet, blk)
                if role == "seed" and box[1] is seed_state:
                    with torch.no_grad():
                        masses = _fast_compute_tile_masses(q_iet.squeeze(1), k_iet.squeeze(1), blk.scale).reshape(
                            bsz, blk.n_far, nt, 4
                        )
                        box[1] = (t_ids, masses)
                o_gated = fops.iet_unpack_gate(o_n, o_i, gate, blk.n_near, blk.near_shift)
                proj_out = _fast_linear(o_gated, blk.proj.weight, blk.proj.bias)
                w2, w_gain2 = _ln_weight_and_gain(blk.norm2)
                z, y2 = fops.res_ln128_gain(inp, proj_out, w2, blk.norm2.bias, w_gain2, float(blk.norm2.eps))
                return z + _fast_ffn(blk.ffn, y2)

            out = _run_selective_ckpt(_ckpt_route_fn, x)
            assert box[0] is not None
            return out, box[1], box[0]

        with torch.no_grad():
            y_ng = _fast_ln128(blk.norm1, x)
            qkvg_ng = _fast_project_qkvg(blk, y_ng, helpers)
            dq, dk, _, _ = _fast_pool_descriptors_from_qkvg(qkvg_ng, blk.n_near, blk.n_far, helpers)
            if role == "seed":
                tile_ids = _fast_route_seed_tiles(dq, dk, th, tw, helpers)
                pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
                pq_loc, pk_loc, cy, sy, cx, sx = _fast_fourier_local_and_axis(blk.far_pos, th, tw, amp_bound)
                _, _, _, q_iet, k_iet, _, _ = fops.iet_pack_rot(
                    qkvg_ng, tile_ids, pq_n, pk_n, pq_loc, pk_loc, cy, sy, cx, sx, blk.n_near, blk.near_shift
                )
                masses = _fast_compute_tile_masses(q_iet.squeeze(1), k_iet.squeeze(1), blk.scale).reshape(
                    bsz, blk.n_far, nt, 4
                )
                out_seed_state = (tile_ids, masses)
            else:
                assert seed_state is not None
                tile_ids = helpers._route_explore_tiles(
                    dq, dk, seed_state[0], seed_state[1], tw, exact_ties=True
                )
                out_seed_state = seed_state
        out = _run_selective_ckpt(
            partial(_fast_iet_block_inner, blk, amp_bound=amp_bound, helpers=helpers), x, tile_ids
        )
        return out, out_seed_state, tile_ids

    y = _fast_ln128(blk.norm1, x)
    z, ffn_out, out_seed_state, tile_ids = _fast_iet_block_body(blk, x, y, role, seed_state, reuse_ids, helpers)
    return z + ffn_out, out_seed_state, tile_ids


def _fast_phase_crossing(cross: Any, s: Tensor, x_primary: Tensor, helpers: Any) -> Tensor:
    j_nchw = cross.proj_x(_fast_ln128(cross.norm_x, x_primary)).permute(0, 3, 1, 2)
    j_lr = F.pixel_shuffle(j_nchw, 2)
    j_11 = helpers._pack_origin11_nchw(j_lr).permute(0, 2, 3, 1)
    b_s = s + j_11
    g_s = F.gelu(b_s)
    if getattr(cross, "rms_cond", False):
        g_s = _fast_rms_cond(g_s, 3, helpers)
    return b_s + _fast_conv2d_nhwc(cross.conv_s, g_s)


def _fast_atd_forward(atd: Any, x: Tensor, helpers: Any) -> Tensor:
    bsz, h, w, c = x.shape
    pb = (32 - (h % 32)) % 32
    pr = (32 - (w % 32)) % 32
    xp = helpers._mirror_pad_bhwc(x, 0, pb, 0, pr) if (pb or pr) else x
    hp, wp = xp.shape[1], xp.shape[2]
    th, tw = hp // 32, wp // 32

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = xp.float()
        x_hat = xf / xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dk_hat, dv, s_pool, s_read, g_eff = atd.effective_params()

        x_t = xf.view(bsz, th, 32, tw, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, th, tw, 1024, c)
        xh_t = x_hat.view(bsz, th, 32, tw, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, th, tw, 1024, c)

        cos_sim = torch.matmul(xh_t, dk_hat.t())
        w_pool = torch.exp(s_pool * (cos_sim - 1.0))
        num = torch.matmul(w_pool.transpose(-1, -2), x_t)
        den = w_pool.sum(dim=-2)

        if th <= 2 and tw <= 2:
            num_reg = num.sum(dim=(1, 2), keepdim=True).expand_as(num)
            den_reg = den.sum(dim=(1, 2), keepdim=True).unsqueeze(-1).expand(bsz, th, tw, atd.n_slots, 1)
        else:
            num_2d = num.reshape(bsz, th, tw, atd.n_slots * c).permute(0, 3, 1, 2)
            den_2d = den.permute(0, 3, 1, 2)
            num_reg = F.avg_pool2d(num_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
            den_reg = F.avg_pool2d(den_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
            num_reg = num_reg.permute(0, 2, 3, 1).reshape(bsz, th, tw, atd.n_slots, c)
            den_reg = den_reg.permute(0, 2, 3, 1).unsqueeze(-1)

        atoms = num_reg / den_reg.clamp_min(1e-6) + dv.view(1, 1, 1, atd.n_slots, c)
        w_read = torch.exp(s_read * (cos_sim - 1.0))
        w_read = w_read / w_read.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        y = x_t + torch.matmul(w_read, atoms) * g_eff.view(1, 1, 1, 1, c)
        y = y.view(bsz, th, tw, 32, 32, c).permute(0, 1, 3, 2, 4, 5).reshape(bsz, hp, wp, c)
        if pb or pr:
            y = y[:, :h, :w, :]
    return y.to(x.dtype)


def _fp32_bifocal_block(blk: Any, x: Tensor, check: bool) -> Tensor:
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        return _run_selective_ckpt(blk, xf) if check else blk(xf)


def _fp32_iet_block(
    blk: Any,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
    check: bool,
    helpers: Any,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        if check:
            return helpers._run_iet_block_ckpt(blk, xf, role, seed_state, reuse_ids)
        return helpers._run_iet_block(blk, xf, role, seed_state, reuse_ids)


# DAT-style channel blocks (`chan_blocks`) on the fused kernels. False: `ChannelBlock.forward`.
FUSE_CHAN_BLOCK = True


def _fast_channel_block(cb: Any, x: Tensor) -> Tensor:
    """`ChannelBlock.forward` on the fused LayerNorm, depthwise, FFN and linear-backward kernels."""
    if not (
        FUSE_CHAN_BLOCK and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.shape[-1] in (64, 128)
    ):
        return cb(x)
    y = _fast_ln128(cb.norm1, x)
    a = cb.attend(y)
    conv = F.gelu(fops.dw3x3_mul_nhwc(y, torch.ones_like(y), cb.dw.weight, cb.dw.bias, 1.0))
    conv = conv * torch.sigmoid(cb.sg(a))
    x = x + ((_fast_linear(a, cb.proj.weight, cb.proj.bias) + conv) * (cb.gate1 * cb.gain)).to(x.dtype)
    d = _fast_ffn(cb.ffn, _fast_ln128(cb.norm2, x))
    return x + (d * (cb.gate2 * cb.gain)).to(x.dtype)


def _run_group(
    group: Any,
    x: Tensor,
    check: bool,
    helpers: Any,
    *,
    fp32_blocks: frozenset[int] = frozenset(),
    fp32_conv: bool = False,
    lowp_dtype: torch.dtype | None = None,
) -> Tensor:
    amp_bound = float(helpers._AMP_BOUND)
    rms_cond = bool(getattr(group, "rms_cond", False))
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    if check:
        for i, blk in enumerate(group.blocks):
            role = group.iet_roles.get(i, "std")
            if i in fp32_blocks:
                if role != "std":
                    x, seed_state, cur_ids = _fp32_iet_block(blk, x, role, seed_state, reuse_ids, True, helpers)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    x = _fp32_bifocal_block(blk, x, True)
            else:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                if role != "std":
                    x, seed_state, cur_ids = _fast_iet_block(blk, x, role, seed_state, reuse_ids, True, helpers)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    x = _run_selective_ckpt(partial(_fast_bifocal_block, blk, amp_bound=amp_bound, helpers=helpers), x)
            if group.mid_conv is not None and i + 1 == group.mid_idx:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                xc = _fast_rms_cond(x, 3, helpers) if rms_cond else x
                x = x + _fast_conv2d_nhwc(group.mid_conv, xc)
            if getattr(group, "chan", None) is not None and str(i) in group.chan:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                x = _run_selective_ckpt(partial(_fast_channel_block, group.chan[str(i)]), x)
        if fp32_conv:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.float()
                xc = helpers._rms_cond_nhwc(xf) if rms_cond else xf
                return xf + group.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if lowp_dtype is not None and x.dtype != lowp_dtype:
            x = x.to(lowp_dtype)
        xc = _fast_rms_cond(x, 3, helpers) if rms_cond else x
        return x + _fast_conv2d_nhwc(group.conv, xc)

    # Unchecked: chain (z, ffn_out) directly into the next lowp block's res_ln128_gain
    prev_z: Tensor | None = None
    prev_d: Tensor | None = None
    for i, blk in enumerate(group.blocks):
        role = group.iet_roles.get(i, "std")
        if i in fp32_blocks:
            if prev_z is not None:
                assert prev_d is not None
                x = prev_z + prev_d
                prev_z = prev_d = None
            if role != "std":
                x, seed_state, cur_ids = _fp32_iet_block(blk, x, role, seed_state, reuse_ids, False, helpers)
                if role in ("seed", "explore"):
                    reuse_ids = cur_ids
            else:
                x = _fp32_bifocal_block(blk, x, False)
        else:
            if prev_z is not None:
                assert prev_d is not None
                w1, w_gain1 = _ln_weight_and_gain(blk.norm1)
                x, y = fops.res_ln128_gain(prev_z, prev_d, w1, blk.norm1.bias, w_gain1, float(blk.norm1.eps))
                prev_z = prev_d = None
            else:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                y = _fast_ln128(blk.norm1, x)
            if role != "std":
                prev_z, prev_d, seed_state, cur_ids = _fast_iet_block_body(
                    blk, x, y, role, seed_state, reuse_ids, helpers
                )
                if role in ("seed", "explore"):
                    reuse_ids = cur_ids
            else:
                prev_z, prev_d = _fast_bifocal_block_body(blk, x, y, amp_bound, helpers)
        if group.mid_conv is not None and i + 1 == group.mid_idx:
            if prev_z is not None:
                assert prev_d is not None
                x = prev_z + prev_d
                prev_z = prev_d = None
            if lowp_dtype is not None and x.dtype != lowp_dtype:
                x = x.to(lowp_dtype)
            xc = _fast_rms_cond(x, 3, helpers) if rms_cond else x
            x = x + _fast_conv2d_nhwc(group.mid_conv, xc)
        if getattr(group, "chan", None) is not None and str(i) in group.chan:
            if prev_z is not None:
                assert prev_d is not None
                x = prev_z + prev_d
                prev_z = prev_d = None
            if lowp_dtype is not None and x.dtype != lowp_dtype:
                x = x.to(lowp_dtype)
            x = _fast_channel_block(group.chan[str(i)], x)
    if prev_z is not None:
        assert prev_d is not None
        x = prev_z + prev_d
    if fp32_conv:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            xc = helpers._rms_cond_nhwc(xf) if rms_cond else xf
            return xf + group.conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    if lowp_dtype is not None and x.dtype != lowp_dtype:
        x = x.to(lowp_dtype)
    xc = _fast_rms_cond(x, 3, helpers) if rms_cond else x
    return x + _fast_conv2d_nhwc(group.conv, xc)


def _run_details_group(
    group: Any,
    x: Tensor,
    check: bool,
    helpers: Any,
    fp32_blocks: frozenset[int],
    fp32_exit: bool,
    lowp_dtype: torch.dtype,
    local: Any,
) -> Tensor:
    """`DetailsGroup.forward`: the blocks with local branches beside blocks 0, 2 and 4, and an exit that
    reads every block's output. Without checkpointing each block's residual sum is fused into the next
    one's LayerNorm, as in `_run_group`."""
    amp_bound = float(helpers._AMP_BOUND)
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    reads: list[Tensor] = []
    prev_d: Tensor | None = None  # the last block's FFN output (and local detail), not yet added to x
    for i, blk in enumerate(group.blocks):
        role = group.iet_roles.get(i, "std")
        y: Tensor | None = None
        if prev_d is not None:
            if i in fp32_blocks:
                x = x + prev_d
            else:
                w1, w_gain1 = _ln_weight_and_gain(blk.norm1)
                x, y = fops.res_ln128_gain(x, prev_d, w1, blk.norm1.bias, w_gain1, float(blk.norm1.eps))
            prev_d = None
            reads.append(x)
        block_input = x
        if i in fp32_blocks:
            if role != "std":
                x, seed_state, ids = _fp32_iet_block(blk, x, role, seed_state, reuse_ids, check, helpers)
                reuse_ids = ids
            else:
                x = _fp32_bifocal_block(blk, x, check)
        else:
            x = x.to(lowp_dtype)
            if check:
                if role != "std":
                    x, seed_state, reuse_ids = _fast_iet_block(blk, x, role, seed_state, reuse_ids, True, helpers)
                else:
                    x = _run_selective_ckpt(partial(_fast_bifocal_block, blk, amp_bound=amp_bound, helpers=helpers), x)
            else:
                if y is None:
                    y = _fast_ln128(blk.norm1, x)
                if role != "std":
                    x, prev_d, seed_state, reuse_ids = _fast_iet_block_body(
                        blk, x, y, role, seed_state, reuse_ids, helpers
                    )
                else:
                    x, prev_d = _fast_bifocal_block_body(blk, x, y, amp_bound, helpers)
        if local is not None and i in (0, 2, 4):
            if i in fp32_blocks:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    detail = local[i // 2](block_input.float())
            else:
                detail = local[i // 2](block_input.to(lowp_dtype))
            if prev_d is None:
                x = x + detail.to(x.dtype)
            else:
                prev_d = prev_d + detail.to(prev_d.dtype)
        mid = group.mid_conv is not None and i + 1 == group.mid_idx
        if prev_d is not None and (mid or i + 1 == len(group.blocks)):
            x, prev_d = x + prev_d, None
        if prev_d is None:
            reads.append(x)
        if mid:
            x = x.to(lowp_dtype)
            x = x + _fast_conv2d_nhwc(group.mid_conv, x)
    if fp32_exit:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return group.six([tap.float() for tap in reads], x.float(), use_check=check)
    return group.six([tap.to(lowp_dtype) for tap in reads], x.to(lowp_dtype), use_check=check)


def _run_blocks(blocks: Any, roles: Any, x: Tensor, taps: tuple[int, ...], helpers: Any) -> tuple[Tensor, list[Tensor]]:
    """A chain of blocks without checkpointing, each block's residual sum fused into the next one's LayerNorm
    (as `_run_group`); also the outputs of the blocks in `taps`."""
    amp_bound = float(helpers._AMP_BOUND)
    prev_z: Tensor | None = None
    prev_d: Tensor | None = None
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    out: list[Tensor] = []
    for i, blk in enumerate(blocks):
        if prev_z is not None:
            assert prev_d is not None
            w1, w_gain1 = _ln_weight_and_gain(blk.norm1)
            x, y = fops.res_ln128_gain(prev_z, prev_d, w1, blk.norm1.bias, w_gain1, float(blk.norm1.eps))
        else:
            y = _fast_ln128(blk.norm1, x)
        if i - 1 in taps:
            out.append(x)
        role = roles.get(i, "std")
        if role != "std":
            prev_z, prev_d, seed_state, cur_ids = _fast_iet_block_body(blk, x, y, role, seed_state, reuse_ids, helpers)
            if role in ("seed", "explore"):
                reuse_ids = cur_ids
        else:
            prev_z, prev_d = _fast_bifocal_block_body(blk, x, y, amp_bound, helpers)
    assert prev_z is not None and prev_d is not None
    return prev_z + prev_d, out


def _conv_skip(conv: nn.Conv2d, x: Tensor, helpers: Any) -> Tensor:
    return x + _fast_conv2d_nhwc(conv, _fast_rms_cond(x, 3, helpers))


def run_chain(chain: Any, x: Tensor, taps: Any, check: bool, helpers: Any) -> list[Tensor]:
    """FlashRelayFull's `BlockChain.tapped` on the fused kernels: the outputs of the blocks at `taps`.
    Without checkpointing each block's residual sum is fused into the next one's LayerNorm."""
    amp_bound = float(helpers._AMP_BOUND)
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    prev_d: Tensor | None = None  # the last block's FFN output, not yet added to x
    last = len(chain.blocks) - 1
    out: list[Tensor] = []
    for i, (blk, role) in enumerate(zip(chain.blocks, chain.roles, strict=True)):
        if check:
            if role:
                x, seed_state, reuse_ids = _fast_iet_block(blk, x, role, seed_state, reuse_ids, True, helpers)
            else:
                x = _run_selective_ckpt(partial(_fast_bifocal_block, blk, amp_bound=amp_bound, helpers=helpers), x)
        else:
            if prev_d is None:
                y = _fast_ln128(blk.norm1, x)
            else:
                w1, w_gain1 = _ln_weight_and_gain(blk.norm1)
                x, y = fops.res_ln128_gain(x, prev_d, w1, blk.norm1.bias, w_gain1, float(blk.norm1.eps))
                if i - 1 in taps:
                    out.append(x)
            if role:
                x, prev_d, seed_state, reuse_ids = _fast_iet_block_body(
                    blk, x, y, role, seed_state, reuse_ids, helpers
                )
            else:
                x, prev_d = _fast_bifocal_block_body(blk, x, y, amp_bound, helpers)
        mid = chain.mid_conv is not None and i == 2
        if prev_d is not None and (mid or i == last):
            x, prev_d = x + prev_d, None
        if mid:
            x = _conv_skip(chain.mid_conv, x, helpers)
        if prev_d is None and i in taps:
            out.append(x)
    return out


def forward_train(model: Any, x: Tensor, check: bool, helpers: Any) -> Tensor:
    """Fused 5-SM CUDA training forward pass matching `FlashRelay.forward()`."""
    first, ctx = stem(model, x, helpers)
    return tail(model, trunk(model, first, ctx, check, helpers), first, ctx, check, helpers)


def stem(model: Any, x: Tensor, helpers: Any) -> tuple[Tensor, dict[str, Any]]:
    """`FlashRelay._stem`: the shallow trunk features (NCHW) and the context. A legacy v1 model
    runs its high-gain parts in FP32 (`protect`); the trunk and tail read that from the context."""
    protect = int(getattr(model, "arch_version", 1)) < 2
    lowp_dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
    _, _, h, w = x.shape
    pad_h = (model.unit - h % model.unit) % model.unit
    pad_w = (model.unit - w % model.unit) % model.unit
    if pad_h or pad_w:
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    else:
        xp = x

    full_f: Tensor | None = None
    if protect:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            feat = xp.float() - model.mean.float()
            full_f = F.gelu(model.stem_full(feat))
            x_full_f = torch.cat((feat, full_f), dim=1)
            first_f = model.stem_pack(F.pixel_unshuffle(x_full_f, 2))
            first = first_f.to(lowp_dtype)
            s_state = (
                model.stem_pack(helpers._pack_origin11_nchw(x_full_f))
                .permute(0, 2, 3, 1)
                .contiguous()
                .to(lowp_dtype)
            )
            full = full_f.to(lowp_dtype)
    else:
        feat = xp - model.mean.to(xp.dtype)
        full = F.gelu(model.stem_full(feat))
        x_full = torch.cat((feat, full), dim=1)
        first = model.stem_pack(F.pixel_unshuffle(x_full, 2))
        s_state = model.stem_pack(helpers._pack_origin11_nchw(x_full)).permute(0, 2, 3, 1).contiguous()
    ctx = {"x": x, "h": h, "w": w, "full": full, "s": s_state, "protect": protect, "lowp": lowp_dtype}
    if full_f is not None:
        ctx["full_f"] = full_f
        if hasattr(model, "plus"):  # details: G0 starts from the FP32 stem
            ctx["first_f"] = first_f
    return first, ctx


def trunk(model: Any, first: Tensor, ctx: dict[str, Any], check: bool, helpers: Any) -> Tensor:
    """`FlashRelay._trunk`: groups 0-4 and the G5 synthesis from (possibly fused) shallow
    features; NHWC out. Leaves the side stream and the G2 taps in ctx for the tail."""
    full, s_state = ctx["full"], ctx["s"]
    protect: bool = ctx.get("protect", False)
    lowp_dtype: torch.dtype = ctx.get("lowp", first.dtype)
    fp32_g0 = getattr(helpers, "_FP32_G0_BLOCKS", frozenset((0, 1, 2))) if protect else frozenset()
    fp32_g5 = getattr(helpers, "_FP32_G5_BLOCKS", frozenset((0,))) if protect else frozenset()
    dev = first.device.type
    state = ctx.get("first_f", first).permute(0, 2, 3, 1).contiguous()
    plus = getattr(model, "plus", None)
    x_g2: Tensor | None = None
    s_g2: Tensor | None = None
    for g_idx, group in enumerate(model.groups):
        fp32_blocks = fp32_g0 if g_idx == 0 else frozenset()
        if plus is not None:
            group_input = state
            local = plus.local[3 * g_idx : 3 * g_idx + 3] if g_idx < 2 else None
            state = _run_details_group(group, state, check, helpers, fp32_blocks, g_idx == 4, lowp_dtype, local)
            state = (state.float() + group_input.float() * plus.group_gain[g_idx]).to(state)
        else:
            state = _run_group(
                group,
                state,
                check,
                helpers,
                fp32_blocks=fp32_blocks,
                fp32_conv=(protect and g_idx == 4),
                lowp_dtype=lowp_dtype if protect else None,
            )
        if getattr(model, "chan_attn", None) is not None:
            state = model.chan_attn[g_idx](state)
        if g_idx == 0 and getattr(model, "restore", None) is not None:
            state = model.restore(state)
        if g_idx == 0:
            s_state = _fast_phase_crossing(model.cross_g0, s_state, state.to(lowp_dtype) if protect else state, helpers)
        elif g_idx == 2:
            s_state = _fast_phase_crossing(model.cross_g2, s_state, state, helpers)
            s_g2 = s_state
            s_00 = F.pixel_unshuffle(
                helpers._unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
            ).permute(0, 2, 3, 1)
            state = state + model.rev_proj_g2(s_00)
            x_g2 = state
        elif g_idx == 4:
            s_state = s_state + _fast_ffn(model.side_ffn_g4, _fast_ln128(model.side_norm_g4, s_state))
            s_state = _fast_phase_crossing(model.cross_g4, s_state, state.to(lowp_dtype) if protect else state, helpers)
            s_00_4 = F.pixel_unshuffle(
                helpers._unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
            ).permute(0, 2, 3, 1)
            if protect:
                with torch.amp.autocast(device_type=dev, enabled=False):
                    state = state.float() + model.rev_proj_g4(s_00_4.float())
                    state = _fast_atd_forward(model.atd_g4, state, helpers)
            else:
                state = state + model.rev_proj_g4(s_00_4)
                state = _fast_atd_forward(model.atd_g4, state, helpers)

    is_v2 = bool(getattr(model, "rms_tail", int(getattr(model, "arch_version", 1)) >= 2))
    if protect:
        full_f = ctx["full_f"]
        with torch.amp.autocast(device_type=dev, enabled=False):
            sf = state.float()
            y_state = sf + model.mid_conv_g5(sf.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            dy_lr = F.pixel_shuffle(model.chart_d(y_state).permute(0, 3, 1, 2), 2)
            ef_lr = model.chart_e(full_f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            z0 = F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()
    else:
        st_in = _fast_rms_cond(state, 3, helpers) if is_v2 else state
        y_state = state + _fast_conv2d_nhwc(model.mid_conv_g5, st_in)
        dy_lr = F.pixel_shuffle(model.chart_d(y_state).permute(0, 3, 1, 2), 2)
        ef_lr = model.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z0 = F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()

    amp_bound = float(helpers._AMP_BOUND)
    cur = z0
    h1 = h2 = u = z0
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    if check:
        for idx, blk in enumerate(model.g5_blocks):
            role = model.g5_roles.get(idx, "std")
            if idx in fp32_g5:
                if role != "std":
                    cur, seed_state, cur_ids = _fp32_iet_block(blk, cur, role, seed_state, reuse_ids, True, helpers)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    cur = _fp32_bifocal_block(blk, cur, True)
            else:
                if protect and cur.dtype != lowp_dtype:
                    cur = cur.to(lowp_dtype)
                if role != "std":
                    cur, seed_state, cur_ids = _fast_iet_block(blk, cur, role, seed_state, reuse_ids, True, helpers)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    cur = _run_selective_ckpt(partial(_fast_bifocal_block, blk, amp_bound=amp_bound, helpers=helpers), cur)
            if idx == 3:
                h1 = cur
            elif idx == 7:
                h2 = cur
            elif idx == 11:
                u = cur
        h13 = cur
    else:
        prev_z: Tensor | None = None
        prev_d: Tensor | None = None
        for idx, blk in enumerate(model.g5_blocks):
            role = model.g5_roles.get(idx, "std")
            if idx in fp32_g5:
                if prev_z is not None:
                    assert prev_d is not None
                    cur = prev_z + prev_d
                    if idx == 4:
                        h1 = cur
                    elif idx == 8:
                        h2 = cur
                    elif idx == 12:
                        u = cur
                    prev_z = prev_d = None
                if role != "std":
                    cur, seed_state, cur_ids = _fp32_iet_block(blk, cur, role, seed_state, reuse_ids, False, helpers)
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    cur = _fp32_bifocal_block(blk, cur, False)
                if idx == 3:
                    h1 = cur
                elif idx == 7:
                    h2 = cur
                elif idx == 11:
                    u = cur
            else:
                if prev_z is not None:
                    assert prev_d is not None
                    w1, w_gain1 = _ln_weight_and_gain(blk.norm1)
                    cur, y = fops.res_ln128_gain(prev_z, prev_d, w1, blk.norm1.bias, w_gain1, float(blk.norm1.eps))
                    if idx == 4:
                        h1 = cur
                    elif idx == 8:
                        h2 = cur
                    elif idx == 12:
                        u = cur
                    prev_z = prev_d = None
                else:
                    if protect and cur.dtype != lowp_dtype:
                        cur = cur.to(lowp_dtype)
                    y = _fast_ln128(blk.norm1, cur)
                if role != "std":
                    prev_z, prev_d, seed_state, cur_ids = _fast_iet_block_body(
                        blk, cur, y, role, seed_state, reuse_ids, helpers
                    )
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    prev_z, prev_d = _fast_bifocal_block_body(blk, cur, y, amp_bound, helpers)
        if prev_z is not None:
            assert prev_d is not None
            h13 = prev_z + prev_d
        else:
            h13 = cur

    g_state_f: Tensor | None = None
    if protect:
        with torch.amp.autocast(device_type=dev, enabled=False):
            a_minus_1 = 0.5 * torch.tanh(model.cell2_theta.float())
            h2_f, u_f, z0_f = h2.float(), u.float(), z0.float()
            d1 = 0.5 * (h2_f + u_f) - z0_f + (0.5 * a_minus_1) * (u_f - h2_f)
            x5_prime = (
                y_state.float()
                + 0.5 * (model.synth_0(h1.float() - z0_f) + model.synth_1(d1))
                + 0.25 * model.g5_proj13(h13.float() - u_f)
            )
            g_state_f = x5_prime + model.conv_g5(x5_prime.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            g_state = g_state_f.to(lowp_dtype)
    else:
        a_minus_1 = (0.5 * torch.tanh(model.cell2_theta)).to(u.dtype)
        d1 = 0.5 * (h2 + u) - z0 + (0.5 * a_minus_1) * (u - h2)
        x5_prime = y_state + 0.5 * (model.synth_0(h1 - z0) + model.synth_1(d1)) + 0.25 * model.g5_proj13(h13 - u)
        x5_in = _fast_rms_cond(x5_prime, 3, helpers) if is_v2 else x5_prime
        g_state = x5_prime + _fast_conv2d_nhwc(model.conv_g5, x5_in)
    s_state = _fast_phase_crossing(model.cross_g5, s_state, g_state, helpers)
    ctx.update(s=s_state, x_g2=x_g2, s_g2=s_g2)
    if g_state_f is not None:
        # FP32 copy for the tail's no-affine LN; RVSR passes this trunk output to the tail unchanged.
        ctx["g_f"] = g_state_f
    return g_state


def _exit_tower(
    model: Any, ng: Tensor, k_32: Tensor, protect: bool, check: bool, lowp_dtype: torch.dtype, dtype: torch.dtype, helpers: Any
) -> Tensor:
    """`FlashRelay._exit_tower`: the 2-block exit refinement tower on one PixelUnshuffle-2 lattice."""
    amp_bound = float(helpers._AMP_BOUND)
    k00 = k_32[:, :, 0::2, 0::2]
    k01 = k_32[:, :, 0::2, 1::2]
    k10 = k_32[:, :, 1::2, 0::2]
    k11 = k_32[:, :, 1::2, 1::2]
    h_lr = 0.5 * torch.cat(
        (k00 + k01 + k10 + k11, k00 - k01 + k10 - k11, k00 + k01 - k10 - k11, k00 - k01 - k10 + k11),
        dim=1,
    ).permute(0, 2, 3, 1)
    nh = helpers._ln_noaffine_fp32(h_lr)
    if nh.is_cuda and nh.dtype == torch.float32 and nh.shape[-1] == 128:
        pi_nh = fops.signed_permute128(nh, model.perm_idx, _get_inv_perm(model.perm_idx), model.perm_sgn.float())
    else:
        pi_nh = nh[..., model.perm_idx] * model.perm_sgn
    src_f = helpers._SQRT_7_8 * ng + helpers._SQRT_1_8 * pi_nh

    if protect:
        p1 = _fp32_bifocal_block(model.priv_block, src_f, check)
        p1_lowp = p1.to(lowp_dtype)
        if check:
            p_out = _run_selective_ckpt(
                partial(_fast_bifocal_block, model.priv_block_2, amp_bound=amp_bound, helpers=helpers), p1_lowp
            )
        else:
            p_out = _fast_bifocal_block(model.priv_block_2, p1_lowp, amp_bound, helpers)
        return model.priv_proj(p_out - src_f.to(lowp_dtype))
    else:
        src = src_f.to(dtype)
        if check:
            p1 = _run_selective_ckpt(
                partial(_fast_bifocal_block, model.priv_block, amp_bound=amp_bound, helpers=helpers), src
            )
            p_out = _run_selective_ckpt(
                partial(_fast_bifocal_block, model.priv_block_2, amp_bound=amp_bound, helpers=helpers), p1
            )
        else:
            z1, f1 = _fast_bifocal_block_body(
                model.priv_block, src, _fast_ln128(model.priv_block.norm1, src), amp_bound, helpers
            )
            w_p2, w_gain_p2 = _ln_weight_and_gain(model.priv_block_2.norm1)
            p1, y2 = fops.res_ln128_gain(
                z1, f1, w_p2, model.priv_block_2.norm1.bias, w_gain_p2, float(model.priv_block_2.norm1.eps)
            )
            z2, f2 = _fast_bifocal_block_body(model.priv_block_2, p1, y2, amp_bound, helpers)
            p_out = z2 + f2
        return model.priv_proj(p_out - src)


def tail(model: Any, g_state: Tensor, first: Tensor, ctx: dict[str, Any], check: bool, helpers: Any) -> Tensor:
    """`FlashRelay._tail`: the dual-origin tail, exit tower and Haar head."""
    x, h, w, full = ctx["x"], ctx["h"], ctx["w"], ctx["full"]
    s_state, x_g2, s_g2 = ctx["s"], ctx["x_g2"], ctx["s_g2"]
    protect: bool = ctx.get("protect", False)
    lowp_dtype: torch.dtype = ctx.get("lowp", g_state.dtype)
    g_state_f: Tensor | None = ctx.get("g_f")
    if g_state_f is not None and g_state_f.shape != g_state.shape:
        g_state_f = None
    is_v2 = bool(getattr(model, "rms_tail", int(getattr(model, "arch_version", 1)) >= 2))
    amp_bound = float(helpers._AMP_BOUND)
    g_in = _fast_rms_cond(g_state, 3, helpers) if is_v2 else g_state
    body = _fast_conv2d_nhwc(model.conv_after, g_in).permute(0, 3, 1, 2) + first
    body_in = _fast_rms_cond(body, 1, helpers) if is_v2 else body
    up_0 = F.pixel_shuffle(model.pu_hp(model.tail_unpack(body_in)), 2)
    s_in = _fast_rms_cond(s_state, 3, helpers) if is_v2 else s_state
    up_1 = helpers._unpack_origin11_fill(model.pu_hp(model.side_unpack(s_in).permute(0, 3, 1, 2)), up_0)
    raw_0 = model.tail_mix(torch.cat((up_0, full), dim=1))
    raw_1 = model.tail_mix(torch.cat((up_1, full), dim=1))
    ob = getattr(model, "tail_origin_bias", None)
    if ob is not None:
        raw_0 = raw_0 + ob[0].to(raw_0.dtype).view(1, 32, 1, 1)
        raw_1 = raw_1 + ob[1].to(raw_1.dtype).view(1, 32, 1, 1)
    tlb = float(getattr(model, "tail_linear_blend", 0.0))
    t_0 = helpers._tail_act(raw_0, tlb)
    t_1 = helpers._tail_act(raw_1, tlb)
    t_act = 0.5 * (t_0 + t_1)

    assert x_g2 is not None and s_g2 is not None
    p_0 = model.phase_head.tap_origin0(x_g2)
    p_1 = model.phase_head.tap_origin11_fill(s_g2, p_0)
    p_bar = 0.5 * (p_0 + p_1)

    ng = helpers._ln_noaffine_fp32(g_state_f if g_state_f is not None else g_state)
    k_32 = torch.cat((t_act[:, :16], p_bar[:, :8], full[:, :8]), dim=1)
    dv_pu = _exit_tower(model, ng, k_32, protect, check, lowp_dtype, g_state.dtype, helpers)
    d_0 = F.pixel_shuffle(model.pu_hp(dv_pu.permute(0, 3, 1, 2)), 2)
    if getattr(model, "dual_tower", False):
        ns = helpers._ln_noaffine_fp32(s_state)
        k_32_11 = F.pad(k_32[:, :, 1:, 1:], (0, 1, 0, 1), mode="replicate")
        dv_11 = _exit_tower(model, ns, k_32_11, protect, check, lowp_dtype, g_state.dtype, helpers)
        d_0 = 0.5 * (d_0 + helpers._unpack_origin11_fill(model.pu_hp(dv_11.permute(0, 3, 1, 2)), d_0))
    t_prime = t_act + 0.125 * d_0
    out = model.tail_out(t_act) + model.phase_head(t_prime, full, p_bar)

    out = F.pixel_shuffle(out, model.scale)[:, :, : h * model.scale, : w * model.scale]
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        return (model.out_hp(out.float()) + model.output_base(x.float())).to(x.dtype)
