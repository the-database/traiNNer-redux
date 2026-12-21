# ruff: noqa: SLF001  (the fused path reads the arch module's private helpers by design)
"""CUDA-accelerated training forward path for FlashRelay tiny (dim 64 or 128, BF16 & FP16).

Imported by `flashrelay_tiny_arch.py` during CUDA mixed-precision training. Bifocal blocks,
their LayerNorms, spatial-gated FFNs and crossings run on the fused kernels in
`traiNNer/csrc/flashrelay/` (shared with FlashRelay); everything else matches
`FlashRelayTiny.forward()`. Falls back to that pure PyTorch path when the extension cannot
be loaded or the width is not 64 or 128.
"""

from __future__ import annotations

import weakref
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from . import flashrelay_ops as fops
from .flashrelay_accel import (
    _fast_factors_rect,
    _fast_linear,
    _fast_ln128,
    _fast_rms_cond,
    _get_empty_pos,
    _get_rect_coords,
    _ln_weight_and_gain,
    _packed_sdpa,
    ensure_loaded,
    is_available,
)
from .flashrelay_ops import _require_ext

__all__ = [
    "ensure_loaded",
    "forward_train",
    "is_available",
    "prewarm_device_tables",
    "supports",
]


def prewarm_device_tables(dev: torch.device) -> None:
    """Populate the static coordinate tables on `dev` before CUDA Graph capture."""
    _get_rect_coords(dev, 8, 8)
    _get_rect_coords(dev, 32, 32)
    _get_empty_pos(dev)


def supports(model: Any) -> bool:
    """Whether `forward_train` covers this model's widths."""
    ffn_dims = {blk.ffn.ffn_dim for g in model.groups for blk in g.blocks}
    return (
        model.dim in (64, 128)
        and ffn_dims <= {64, 128}
        and model.side_ffn.ffn_dim in (64, 128)
    )


class _TinyLinearFn(torch.autograd.Function):
    """y = x W^T (+ b) (+ res) on the extension's fused skinny-GEMM kernels (K = 64, SM80+).

    The weight is read in FP32 (or the activations' dtype) and converted in shared memory, so no per-step cast
    kernels; the backward produces dx, FP32 dW and FP32 db in one pass over dy and x.
    """

    @staticmethod
    def forward(
        ctx: Any, x: Tensor, w: Tensor, b: Tensor | None, res: Tensor | None
    ) -> Tensor:
        ctx.save_for_backward(x, w)
        ctx.has_b = b is not None
        ctx.has_res = res is not None
        return _require_ext().fused_linear_fwd(x, w, b, res)

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, dy: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        x, w = ctx.saved_tensors
        dy = dy.contiguous()
        dx, dw, db = _require_ext().fused_linear_bwd(
            dy,
            x,
            w,
            bool(ctx.needs_input_grad[0]),
            ctx.has_b and bool(ctx.needs_input_grad[2]),
        )
        if dw.dtype != w.dtype:
            dw = dw.to(w.dtype)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            db if ctx.has_b and ctx.needs_input_grad[2] else None,
            dy if ctx.has_res and ctx.needs_input_grad[3] else None,
        )


# v2: fuse the per-head Q/K bound norm into the pack kernels (False: the PyTorch `_qk_bound_norm`).
FUSE_QK_NORM = True

_SM80: dict[int, bool] = {}


def _fused_linear_ok(x: Tensor, w: Tensor) -> bool:
    if not (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] == 64
        and w.dim() == 2
    ):
        return False
    if w.shape[0] not in (64, 128, 224) or w.dtype not in (torch.float32, x.dtype):
        return False
    return _sm80(x) and hasattr(_require_ext(), "fused_linear_fwd")


def _sm80(x: Tensor) -> bool:
    """The tensor-core kernels (mma.sync bf16, ldmatrix, cp.async) need SM80+; older GPUs keep the PyTorch path."""
    if not x.is_cuda:
        return False
    dev = x.get_device()
    ok = _SM80.get(dev)
    if ok is None:
        ok = torch.cuda.get_device_capability(dev) >= (8, 0)
        _SM80[dev] = ok
    return ok


def _tlin(
    x: Tensor, w: Tensor, b: Tensor | None = None, res: Tensor | None = None
) -> Tensor:
    """x W^T (+ b) (+ res), fused where the extension covers the shape, else PyTorch."""
    if _fused_linear_ok(x, w):
        bf = None if b is None else (b if b.dtype == torch.float32 else b.float())
        rc = None if res is None else res.to(x.dtype).contiguous()
        return _TinyLinearFn.apply(x.contiguous(), w.contiguous(), bf, rc)
    y = _fast_linear(x, w, b) if b is not None else F.linear(x, w)
    return y if res is None else res + y


def _linear(lin: Any, x: Tensor, res: Tensor | None = None) -> Tensor:
    return _tlin(x, lin.weight, lin.bias, res)


class _Win64AttnFn(torch.autograd.Function):
    """Softmax attention over 64-token windows at head dim 32 (the 8x8 near windows), one CTA per window."""

    @staticmethod
    def forward(ctx: Any, q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
        o, lse = _require_ext().win64_attn_fwd(q, k, v, scale)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx: Any, do: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:  # pyright: ignore[reportIncompatibleMethodOverride]
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = _require_ext().win64_attn_bwd(
            do.contiguous(), q, k, v, o, lse, ctx.scale
        )
        return dq, dk, dv, None


def _tiny_sdpa(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """Packed SDPA; 64-token windows at head dim 32 go to the window kernel (SM80+)."""
    if (
        q.shape[-2:] == (64, 32)
        and k.shape == q.shape
        and v.shape == q.shape
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and _sm80(q)
        and hasattr(_require_ext(), "win64_attn_fwd")
    ):
        return _Win64AttnFn.apply(q, k, v, float(scale))
    return _packed_sdpa(q, k, v, scale)


class _UniqueGatherFn(torch.autograd.Function):
    """x[..., idx] for indices without repeats: the backward is a plain index_copy (no sort-based accumulation)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, idx: Tensor) -> Tensor:
        ctx.save_for_backward(idx)
        ctx.n = x.shape[-1]
        return x.index_select(-1, idx)

    @staticmethod
    def backward(ctx: Any, g: Tensor) -> tuple[Tensor, None]:  # pyright: ignore[reportIncompatibleMethodOverride]
        (idx,) = ctx.saved_tensors
        gx = g.new_zeros((*g.shape[:-1], ctx.n))
        return gx.index_copy_(-1, idx, g.contiguous()), None


_PERM_UNIQUE: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def _perm_gather(model: Any, x: Tensor) -> Tensor:
    idx = model.perm_idx
    uniq = _PERM_UNIQUE.get(model)
    if uniq is None:
        if torch.cuda.is_current_stream_capturing():
            return x[..., idx]
        uniq = bool(
            idx.unique().numel() == idx.numel()
        )  # one sync, during the eager warmup steps
        _PERM_UNIQUE[model] = uniq
    return _UniqueGatherFn.apply(x, idx) if uniq else x[..., idx]


def _tiny_ffn(ffn: Any, x: Tensor, res: Tensor | None = None) -> Tensor:
    """SpatialGatedFFN (+ res): fc1, GELU-split + LayerNorm, depthwise 3x3 gate, fc2 with the residual fused."""
    if not (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and ffn.ffn_dim in (64, 128)
    ):
        y = ffn(x)
        return y if res is None else res + y
    fc1_out = _tlin(x, ffn.fc1.weight, ffn.fc1.bias)
    w_g, w_gain = _ln_weight_and_gain(ffn.norm_g)
    a, gn = fops.gelu_split_ln128(
        fc1_out, w_g, ffn.norm_g.bias, w_gain, float(ffn.norm_g.eps)
    )
    dw_gain = float(getattr(ffn.dw, "dw_gain", getattr(ffn.dw, "w_gain", 1.0)))
    ag = fops.dw3x3_mul_nhwc(gn, a, ffn.dw.weight, ffn.dw.bias, dw_gain)
    return _tlin(ag, ffn.fc2.weight, ffn.fc2.bias, res)


def _tiny_block(blk: Any, x: Tensor, amp_bound: float, helpers: Any) -> Tensor:
    """BifocalBlock on the fused kernels (FlashRelay's `_fast_bifocal_block` with the fused linears)."""
    _, h, w, _ = x.shape
    y = _fast_ln128(blk.norm1, x)
    if blk.wn_gain is None:
        qkvg = _tlin(y, blk.qkvg.weight, blk.qkvg.bias)
    else:
        code = 0 if y.dtype == torch.bfloat16 else 1
        if (
            blk.bounded_wn
        ):  # v2: the bounded gain enters the weight-norm kernel unscaled
            g, scale = blk.effective_wn_gain(), 1.0
        else:
            g, scale = blk.wn_gain, float(getattr(blk, "wn_scale", 1.0))
        w_eff = fops.qkvg_wn(blk.qkvg.weight, g, scale, code)
        qkvg = _tlin(y, w_eff, blk.qkvg.bias)
    # v2 Q/K bound norm: fused into the pack kernels (forward and backward) unless switched off.
    qkn = bool(blk.qk_norm) and FUSE_QK_NORM
    # Q/K gain: fused into the pack kernels with the norm (they take the raw p and apply 4**tanh(p)).
    qg = None
    if blk.qk_norm and not qkn:
        qkvg = helpers._qk_bound_norm(qkvg, blk.qd)
        if blk.q_gain is not None:
            qkvg = helpers._apply_q_gain(qkvg, blk.q_gain, blk.qd)
    elif qkn and blk.q_gain is not None:
        qg = blk.q_gain

    pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
    if blk.n_far == 0:
        empty = _get_empty_pos(x.device)
        q_n, k_n, v_n, q_f, _kf, _vf, gate = fops.bifocal_pack_std(
            qkvg, pq_n, pk_n, empty, empty, blk.n_near, blk.near_shift, 0, qkn, qg
        )
        o_n = _tiny_sdpa(q_n, k_n, v_n, blk.scale)
        o_gated = fops.bifocal_unpack_gate_std(
            o_n, q_f, gate, blk.n_near, blk.near_shift, 0
        )
    else:
        pq_f, pk_f = _fast_factors_rect(blk.far_pos, 32, 32, amp_bound)
        use_compact = (
            blk.far_shift
            and (h >= 64)
            and (w >= 64)
            and (h % 32 == 0)
            and (w % 32 == 0)
        )
        if use_compact:
            q_n, k_n, v_n, q_c, k_c, v_c, q_e, k_e, v_e, q_i, k_i, v_i, gate = (
                fops.bifocal_pack_w32compact(
                    qkvg, pq_n, pk_n, pq_f, pk_f, blk.n_near, blk.near_shift, qkn, qg
                )
            )
            o_n = _tiny_sdpa(q_n, k_n, v_n, blk.scale)
            o_c = _tiny_sdpa(q_c, k_c, v_c, blk.scale)
            o_e = _tiny_sdpa(q_e, k_e, v_e, blk.scale)
            o_i = _tiny_sdpa(q_i, k_i, v_i, blk.scale)
            o_gated = fops.bifocal_unpack_gate_w32compact(
                o_n, o_c, o_e, o_i, gate, blk.n_near, blk.near_shift
            )
        else:
            fsh = 16 if blk.far_shift else 0
            q_n, k_n, v_n, q_f, k_f, v_f, gate = fops.bifocal_pack_std(
                qkvg, pq_n, pk_n, pq_f, pk_f, blk.n_near, blk.near_shift, fsh, qkn, qg
            )
            o_n = _tiny_sdpa(q_n, k_n, v_n, blk.scale)
            o_f = _tiny_sdpa(q_f, k_f, v_f, blk.scale)
            o_gated = fops.bifocal_unpack_gate_std(
                o_n, o_f, gate, blk.n_near, blk.near_shift, fsh
            )

    proj_out = _tlin(o_gated, blk.proj.weight, blk.proj.bias)
    w2, w_gain2 = _ln_weight_and_gain(blk.norm2)
    z, y2 = fops.res_ln128_gain(
        x, proj_out, w2, blk.norm2.bias, w_gain2, float(blk.norm2.eps)
    )
    return _tiny_ffn(blk.ffn, y2, res=z)


def _nhwc_conv(conv: Any, x: Tensor) -> Tensor:
    return conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def _crossing(cross: Any, s: Tensor, x: Tensor, helpers: Any) -> Tensor:
    j = F.pixel_shuffle(
        _linear(cross.proj_x, _fast_ln128(cross.norm_x, x)).permute(0, 3, 1, 2), 2
    )
    b_s = s + helpers._pack_origin11_nchw(j).permute(0, 2, 3, 1)
    g_s = F.gelu(b_s)
    if cross.rms_cond:
        g_s = _fast_rms_cond(g_s, 3, helpers)
    return b_s + _nhwc_conv(cross.conv_s, g_s)


def _blocks(blocks: Any, x: Tensor, amp_bound: float, helpers: Any) -> Tensor:
    for blk in blocks:
        x = _tiny_block(blk, x, amp_bound, helpers)
    return x


def forward_train(model: Any, x: Tensor, helpers: Any) -> Tensor:
    """Fused CUDA training forward matching `FlashRelayTiny.forward()`."""
    first, ctx = stem(model, x, helpers)
    return tail(model, trunk(model, first, ctx, helpers), first, ctx, helpers)


def stem(model: Any, x: Tensor, helpers: Any) -> tuple[Tensor, dict[str, Any]]:
    _, _, h, w = x.shape
    ph, pw = (-h) % 4, (-w) % 4
    xp = (
        F.pad(x, (0, pw, 0, ph), mode="reflect" if (h > ph and w > pw) else "replicate")
        if (ph or pw)
        else x
    )
    feat = xp - model.mean.to(xp.dtype)
    full = F.gelu(model.stem_full(feat))
    x_full = torch.cat((feat, full), dim=1)
    first = model.stem_pack(F.pixel_unshuffle(x_full, 2))
    s = (
        model.stem_pack(helpers._pack_origin11_nchw(x_full))
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    return first, {"x": x, "h": h, "w": w, "full": full, "s": s}


def trunk(model: Any, first: Tensor, ctx: dict[str, Any], helpers: Any) -> Tensor:
    amp_bound = float(helpers._AMP_BOUND)
    full, s = ctx["full"], ctx["s"]
    state = first.permute(0, 2, 3, 1).contiguous()

    def back(s: Tensor) -> Tensor:
        return F.pixel_unshuffle(
            helpers._unpack_origin11_zero(s.permute(0, 3, 1, 2)), 2
        ).permute(0, 2, 3, 1)

    last = len(model.groups) - 1
    x_mid = s_mid = state
    for gi, group in enumerate(model.groups):
        state = _blocks(group.blocks, state, amp_bound, helpers)
        state = state + _nhwc_conv(
            group.conv, _fast_rms_cond(state, 3, helpers) if group.rms_cond else state
        )
        if gi == last:
            s = _tiny_ffn(model.side_ffn, _fast_ln128(model.side_norm, s), res=s)
            s = _crossing(model.cross_last, s, state, helpers)
            state = _linear(model.rev_proj_last, back(s), res=state)
            if model.atd is not None:
                state = model.atd(state)
            continue
        if gi == 0:
            s = _crossing(model.cross_first, s, state, helpers)
        if gi == model.mid:
            if model.cross_mid is not None:
                s = _crossing(model.cross_mid, s, state, helpers)
            state = _linear(model.rev_proj_mid, back(s), res=state)
            x_mid, s_mid = state, s

    v2 = model.rms_tail

    def rms(t: Tensor) -> Tensor:
        return _fast_rms_cond(t, 3, helpers)

    y = state + _nhwc_conv(model.mid_conv_synth, rms(state) if v2 else state)
    if model.synth_blocks:
        dy = F.pixel_shuffle(_tlin(y, model.chart_d.weight).permute(0, 3, 1, 2), 2)
        ef = model.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z0 = F.pixel_unshuffle(dy + ef, 2).permute(0, 2, 3, 1).contiguous()
        cur = _blocks(model.synth_blocks, z0, amp_bound, helpers)
        y = _tlin(cur - z0, model.synth_proj.weight, res=y)
    g = y + _nhwc_conv(model.conv_synth, rms(y) if v2 else y)
    ctx.update(s=s, x_mid=x_mid, s_mid=s_mid)
    return g


def tail(
    model: Any, g: Tensor, first: Tensor, ctx: dict[str, Any], helpers: Any
) -> Tensor:
    amp_bound = float(helpers._AMP_BOUND)
    x, h, w, full, s = ctx["x"], ctx["h"], ctx["w"], ctx["full"], ctx["s"]
    x_mid, s_mid, v2 = ctx["x_mid"], ctx["s_mid"], model.rms_tail

    def rms(t: Tensor) -> Tensor:
        return _fast_rms_cond(t, 3, helpers)

    s = _crossing(model.cross_synth, s, g, helpers)

    body = model.conv_after((rms(g) if v2 else g).permute(0, 3, 1, 2)) + first
    body_in = _fast_rms_cond(body, 1, helpers) if v2 else body
    up_0 = F.pixel_shuffle(model.pu_hp(model.tail_unpack(body_in)), 2)
    t_0 = F.gelu(model.tail_mix(torch.cat((up_0, full), dim=1)))
    up_1 = helpers._unpack_origin11_fill(
        model.pu_hp(_linear(model.side_unpack, rms(s) if v2 else s).permute(0, 3, 1, 2)), up_0
    )
    t_1 = F.gelu(model.tail_mix(torch.cat((up_1, full), dim=1)))
    t_act = 0.5 * (t_0 + t_1)

    p_0 = F.pixel_shuffle(model.pu_hp(model.phase_head.side_tap(x_mid.permute(0, 3, 1, 2))), 2)
    p_1 = helpers._unpack_origin11_fill(
        model.pu_hp(model.phase_head.side_tap(s_mid.permute(0, 3, 1, 2))), p_0
    )
    p_bar = 0.5 * (p_0 + p_1)

    t_prime = t_act
    if model.exit_blocks:
        k = torch.cat((t_act[:, :16], p_bar[:, :8], full[:, :8]), dim=1)
        k00, k01, k10, k11 = (
            k[:, :, 0::2, 0::2],
            k[:, :, 0::2, 1::2],
            k[:, :, 1::2, 0::2],
            k[:, :, 1::2, 1::2],
        )
        haar = (
            k00 + k01 + k10 + k11,
            k00 - k01 + k10 - k11,
            k00 + k01 - k10 - k11,
            k00 - k01 - k10 + k11,
        )
        nh = helpers._ln_noaffine_fp32(0.5 * torch.cat(haar, dim=1).permute(0, 2, 3, 1))
        src = (
            helpers._SQRT_7_8 * helpers._ln_noaffine_fp32(g)
            + helpers._SQRT_1_8 * _perm_gather(model, nh) * model.perm_sgn
        ).to(g.dtype)
        p_out = _blocks(model.exit_blocks, src, amp_bound, helpers)
        dv = _tlin(p_out - src, model.exit_proj.weight)
        t_prime = t_act + 0.125 * F.pixel_shuffle(model.pu_hp(dv.permute(0, 3, 1, 2)), 2)
    out = model.tail_out(t_act) + model.phase_head(t_prime, full, p_bar)
    out = F.pixel_shuffle(out, 2)[:, :, : 2 * h, : 2 * w]
    with torch.autocast(device_type=x.device.type, enabled=False):
        base = F.interpolate(
            x.float(), scale_factor=2, mode="bicubic", align_corners=False
        )
    return (out.float() + base).to(x.dtype)
