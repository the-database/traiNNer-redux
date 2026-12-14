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
)

_COORD_CACHE: dict[tuple[torch.device, int, int], Tensor] = {}
_AXIS_CACHE: dict[tuple[torch.device, int], Tensor] = {}
_SEED_OFF_CACHE: dict[torch.device, Tensor] = {}
_EMPTY_POS_CACHE: dict[torch.device, Tensor] = {}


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
    if op in _SDPA_OPS:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _run_selective_ckpt(fn: Any, *args: Any) -> Any:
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
            context_fn=partial(create_selective_checkpoint_contexts, _selective_checkpoint_policy),
        )


class _EagerFastLinearFn(torch.autograd.Function):
    """Eager-only linear replacing PyTorch's uncoalesced BF16/FP16 bias backward reduction."""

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
        if ctx.needs_input_grad[1]:
            dw_t = torch.matmul(dy2.t(), x2)
            dw = dw_t.to(ctx.w_dtype) if dw_t.dtype != ctx.w_dtype else dw_t
        db = None
        if ctx.needs_input_grad[2]:
            db = fops.bias_sum_bwd(dy2)
            if db.dtype != ctx.b_dtype:
                db = db.to(ctx.b_dtype)
        return dx, dw, db


def _fast_linear(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    if (
        (not torch.compiler.is_compiling())
        and torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and bias is not None
        and (bias.shape[0] % 32 == 0)
    ):
        return _EagerFastLinearFn.apply(x, weight, bias)
    return F.linear(x, weight, bias)


def _packed_sdpa(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """Flatten multi-head SDPA [N, H, L, D] -> [N*H, 1, L, D] to avoid strided backward copies."""
    n, h, lq, d = q.shape
    if h == 1 or (n * h) > 65535:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    lk = k.shape[2]
    out = F.scaled_dot_product_attention(
        q.reshape(n * h, 1, lq, d),
        k.reshape(n * h, 1, lk, d),
        v.reshape(n * h, 1, lk, d),
        scale=scale,
    )
    return out.reshape(n, h, lq, d)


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
        amp_gain, float(pos.content), amp_bound,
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


def _fast_ln128(mod: nn.LayerNorm, x: Tensor) -> Tensor:
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] == 128
        and mod.weight is not None
        and mod.bias is not None
    ):
        return fops.ln128_gain(x, mod.weight, mod.bias, float(getattr(mod, "w_gain", 1.0)), float(mod.eps))
    return mod(x)


def _fast_ffn(ffn: Any, x: Tensor) -> Tensor:
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and ffn.ffn_dim == 128:
        fc1_out = _fast_linear(x, ffn.fc1.weight, ffn.fc1.bias)
        w_gain = float(getattr(ffn.norm_g, "w_gain", 1.0))
        a, gn = fops.gelu_split_ln128(fc1_out, ffn.norm_g.weight, ffn.norm_g.bias, w_gain, float(ffn.norm_g.eps))
        dw_gain = float(getattr(ffn.dw, "dw_gain", 1.0))
        ag = fops.dw3x3_mul_nhwc(gn, a, ffn.dw.weight, ffn.dw.bias, dw_gain)
        return _fast_linear(ag, ffn.fc2.weight, ffn.fc2.bias)
    return ffn(x)


def _fast_project_qkvg(blk: Any, y: Tensor) -> Tensor:
    if blk.wn_gain is None:
        return _fast_linear(y, blk.qkvg.weight, blk.qkvg.bias)
    wn_scale = float(getattr(blk, "wn_scale", 1.0))
    code = 0 if y.dtype == torch.bfloat16 else 1
    w_eff = fops.qkvg_wn(blk.qkvg.weight, blk.wn_gain, wn_scale, code)
    return _fast_linear(y, w_eff, blk.qkvg.bias)


def _fast_bifocal_block(blk: Any, x: Tensor, amp_bound: float) -> Tensor:
    _, h, w, _ = x.shape
    y = _fast_ln128(blk.norm1, x)
    qkvg = _fast_project_qkvg(blk, y)

    pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
    if blk.n_far == 0:
        empty = _get_empty_pos(x.device)
        q_n, k_n, v_n, q_f, _kf, _vf, gate = fops.bifocal_pack_std(
            qkvg, pq_n, pk_n, empty, empty, blk.n_near, blk.near_shift, 0
        )
        o_n = _packed_sdpa(q_n, k_n, v_n, blk.scale)
        o_gated = fops.bifocal_unpack_gate_std(o_n, q_f, gate, blk.n_near, blk.near_shift, 0)
    else:
        pq_f, pk_f = _fast_factors_rect(blk.far_pos, 32, 32, amp_bound)
        use_compact = blk.far_shift and (h >= 64) and (w >= 64) and (h % 32 == 0) and (w % 32 == 0)
        if use_compact:
            q_n, k_n, v_n, q_c, k_c, v_c, q_e, k_e, v_e, q_i, k_i, v_i, gate = fops.bifocal_pack_w32compact(
                qkvg, pq_n, pk_n, pq_f, pk_f, blk.n_near, blk.near_shift
            )
            o_n = _packed_sdpa(q_n, k_n, v_n, blk.scale)
            o_c = _packed_sdpa(q_c, k_c, v_c, blk.scale)
            o_e = _packed_sdpa(q_e, k_e, v_e, blk.scale)
            o_i = _packed_sdpa(q_i, k_i, v_i, blk.scale)
            o_gated = fops.bifocal_unpack_gate_w32compact(o_n, o_c, o_e, o_i, gate, blk.n_near, blk.near_shift)
        else:
            fsh = 16 if blk.far_shift else 0
            q_n, k_n, v_n, q_f, k_f, v_f, gate = fops.bifocal_pack_std(
                qkvg, pq_n, pk_n, pq_f, pk_f, blk.n_near, blk.near_shift, fsh
            )
            o_n = _packed_sdpa(q_n, k_n, v_n, blk.scale)
            o_f = _packed_sdpa(q_f, k_f, v_f, blk.scale)
            o_gated = fops.bifocal_unpack_gate_std(o_n, o_f, gate, blk.n_near, blk.near_shift, fsh)

    proj_out = _fast_linear(o_gated, blk.proj.weight, blk.proj.bias)
    w_gain2 = float(getattr(blk.norm2, "w_gain", 1.0))
    z, y2 = fops.res_ln128_gain(x, proj_out, blk.norm2.weight, blk.norm2.bias, w_gain2, float(blk.norm2.eps))
    return z + _fast_ffn(blk.ffn, y2)


@torch.no_grad()
def _fast_pool_descriptors_from_qkvg(qkvg: Tensor, n_near: int, n_far: int, helpers: Any) -> tuple[Tensor, Tensor, int, int]:
    bsz, h, w, _ = qkvg.shape
    pt, pb, pl, pr = helpers._iet_pad_to_16(h, w)
    q_f = qkvg[..., n_near * 24 : 96]
    k_f = qkvg[..., 96 + n_near * 24 : 192]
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
    return helpers._select_top3_lex(dq, dk, cand_ids, tw, helpers._SEED_LOC_LAMBDA)


@torch.no_grad()
def _fast_compute_tile_masses(q_full: Tensor, k_full: Tensor, scale: float, chunk_tiles: int = 256) -> Tensor:
    m_tot = q_full.shape[0]
    masses = torch.empty((m_tot, 4), device=q_full.device, dtype=torch.float32)
    for s in range(0, m_tot, chunk_tiles):
        e = min(s + chunk_tiles, m_tot)
        qc = q_full[s:e] * scale
        kc = k_full[s:e]
        scores = torch.bmm(qc, kc.transpose(1, 2)).view(e - s, 256, 4, 256)
        masses[s:e] = fops.iet_scores_to_masses(scores)
    return masses


def _fast_iet_block_inner(blk: Any, x: Tensor, tile_ids: Tensor, amp_bound: float) -> Tensor:
    _, h, w, _ = x.shape
    th = (h + (16 - h % 16) % 16) // 16
    tw = (w + (16 - w % 16) % 16) // 16
    y = _fast_ln128(blk.norm1, x)
    qkvg = _fast_project_qkvg(blk, y)
    pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
    pq_loc, pk_loc, cy, sy, cx, sx = _fast_fourier_local_and_axis(blk.far_pos, th, tw, amp_bound)
    q_n, k_n, v_n, q_iet, k_iet, v_iet, gate = fops.iet_pack_rot(
        qkvg, tile_ids, pq_n, pk_n, pq_loc, pk_loc, cy, sy, cx, sx, blk.n_near, blk.near_shift
    )
    o_n = _packed_sdpa(q_n, k_n, v_n, blk.scale)
    o_i = _packed_sdpa(q_iet, k_iet, v_iet, blk.scale)
    o_gated = fops.iet_unpack_gate(o_n, o_i, gate, blk.n_near, blk.near_shift)
    proj_out = _fast_linear(o_gated, blk.proj.weight, blk.proj.bias)
    w_gain2 = float(getattr(blk.norm2, "w_gain", 1.0))
    z, y2 = fops.res_ln128_gain(x, proj_out, blk.norm2.weight, blk.norm2.bias, w_gain2, float(blk.norm2.eps))
    return z + _fast_ffn(blk.ffn, y2)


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
        else:
            with torch.no_grad():
                y_ng = _fast_ln128(blk.norm1, x)
                qkvg_ng = _fast_project_qkvg(blk, y_ng)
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
                    tile_ids = helpers._route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw)
                    out_seed_state = seed_state
        out = _run_selective_ckpt(partial(_fast_iet_block_inner, blk, amp_bound=amp_bound), x, tile_ids)
        return out, out_seed_state, tile_ids

    y = _fast_ln128(blk.norm1, x)
    qkvg = _fast_project_qkvg(blk, y)
    if role == "reuse":
        assert reuse_ids is not None
        tile_ids = reuse_ids
    else:
        dq, dk, _, _ = _fast_pool_descriptors_from_qkvg(qkvg, blk.n_near, blk.n_far, helpers)
        if role == "seed":
            tile_ids = _fast_route_seed_tiles(dq, dk, th, tw, helpers)
        elif role == "explore":
            assert seed_state is not None
            tile_ids = helpers._route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw)
        else:
            raise ValueError(f"Unknown Flash-IET role: {role}")

    pq_n, pk_n = _fast_factors_rect(blk.near_pos, 8, 8, amp_bound)
    pq_loc, pk_loc, cy, sy, cx, sx = _fast_fourier_local_and_axis(blk.far_pos, th, tw, amp_bound)
    q_n, k_n, v_n, q_iet, k_iet, v_iet, gate = fops.iet_pack_rot(
        qkvg, tile_ids, pq_n, pk_n, pq_loc, pk_loc, cy, sy, cx, sx, blk.n_near, blk.near_shift
    )
    o_n = _packed_sdpa(q_n, k_n, v_n, blk.scale)
    o_i = _packed_sdpa(q_iet, k_iet, v_iet, blk.scale)

    out_seed_state = seed_state
    if role == "seed":
        masses = _fast_compute_tile_masses(q_iet.squeeze(1), k_iet.squeeze(1), blk.scale).reshape(
            bsz, blk.n_far, nt, 4
        )
        out_seed_state = (tile_ids, masses)

    o_gated = fops.iet_unpack_gate(o_n, o_i, gate, blk.n_near, blk.near_shift)
    proj_out = _fast_linear(o_gated, blk.proj.weight, blk.proj.bias)
    w_gain2 = float(getattr(blk.norm2, "w_gain", 1.0))
    z, y2 = fops.res_ln128_gain(x, proj_out, blk.norm2.weight, blk.norm2.bias, w_gain2, float(blk.norm2.eps))
    return z + _fast_ffn(blk.ffn, y2), out_seed_state, tile_ids


def _fast_phase_crossing(cross: Any, s: Tensor, x_primary: Tensor, helpers: Any) -> Tensor:
    j_nchw = cross.proj_x(_fast_ln128(cross.norm_x, x_primary)).permute(0, 3, 1, 2)
    j_lr = F.pixel_shuffle(j_nchw, 2)
    j_11 = helpers._pack_origin11_nchw(j_lr).permute(0, 2, 3, 1)
    b_s = s + j_11
    return b_s + cross.conv_s(F.gelu(b_s).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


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


def _run_group(group: Any, x: Tensor, check: bool, helpers: Any) -> Tensor:
    amp_bound = float(helpers._AMP_BOUND)
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    for i, blk in enumerate(group.blocks):
        role = group.iet_roles.get(i, "std")
        if role != "std":
            x, seed_state, cur_ids = _fast_iet_block(blk, x, role, seed_state, reuse_ids, check, helpers)
            if role in ("seed", "explore"):
                reuse_ids = cur_ids
        elif check:
            x = _run_selective_ckpt(partial(_fast_bifocal_block, blk, amp_bound=amp_bound), x)
        else:
            x = _fast_bifocal_block(blk, x, amp_bound)
        if group.mid_conv is not None and i + 1 == group.mid_idx:
            x = x + group.mid_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    return x + group.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def forward_train(model: Any, x: Tensor, check: bool, helpers: Any) -> Tensor:
    """Fused 5-SM CUDA training forward pass matching `FlashRelay.forward()`."""
    _, _, h, w = x.shape
    pad_h = (model.unit - h % model.unit) % model.unit
    pad_w = (model.unit - w % model.unit) % model.unit
    if pad_h or pad_w:
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    else:
        xp = x

    feat = xp - model.mean.to(xp.dtype)
    full = F.gelu(model.stem_full(feat))
    x_full = torch.cat((feat, full), dim=1)
    first = model.stem_pack(F.pixel_unshuffle(x_full, 2))
    state = first.permute(0, 2, 3, 1).contiguous()
    s_state = model.stem_pack(helpers._pack_origin11_nchw(x_full)).permute(0, 2, 3, 1).contiguous()

    x_g2: Tensor | None = None
    s_g2: Tensor | None = None
    for g_idx, group in enumerate(model.groups):
        state = _run_group(group, state, check, helpers)
        if g_idx == 0:
            s_state = _fast_phase_crossing(model.cross_g0, s_state, state, helpers)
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
            s_state = _fast_phase_crossing(model.cross_g4, s_state, state, helpers)
            s_00_4 = F.pixel_unshuffle(
                helpers._unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
            ).permute(0, 2, 3, 1)
            state = state + model.rev_proj_g4(s_00_4)
            state = _fast_atd_forward(model.atd_g4, state, helpers)

    y_state = state + model.mid_conv_g5(state.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    dy_lr = F.pixel_shuffle(model.chart_d(y_state).permute(0, 3, 1, 2), 2)
    ef_lr = model.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    z0 = F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()

    amp_bound = float(helpers._AMP_BOUND)
    cur = z0
    h1 = h2 = u = z0
    seed_state: tuple[Tensor, Tensor] | None = None
    reuse_ids: Tensor | None = None
    for idx, blk in enumerate(model.g5_blocks):
        role = model.g5_roles.get(idx, "std")
        if role != "std":
            cur, seed_state, cur_ids = _fast_iet_block(blk, cur, role, seed_state, reuse_ids, check, helpers)
            if role in ("seed", "explore"):
                reuse_ids = cur_ids
        elif check:
            cur = _run_selective_ckpt(partial(_fast_bifocal_block, blk, amp_bound=amp_bound), cur)
        else:
            cur = _fast_bifocal_block(blk, cur, amp_bound)
        if idx == 3:
            h1 = cur
        elif idx == 7:
            h2 = cur
        elif idx == 11:
            u = cur
    h13 = cur

    a_minus_1 = (0.5 * torch.tanh(model.cell2_theta)).to(u.dtype)
    d1 = 0.5 * (h2 + u) - z0 + (0.5 * a_minus_1) * (u - h2)
    x5_prime = y_state + 0.5 * (model.synth_0(h1 - z0) + model.synth_1(d1)) + 0.25 * model.g5_proj13(h13 - u)

    g_state = x5_prime + model.conv_g5(x5_prime.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    s_state = _fast_phase_crossing(model.cross_g5, s_state, g_state, helpers)

    body = model.conv_after(g_state.permute(0, 3, 1, 2)) + first
    up_0 = F.pixel_shuffle(model.tail_unpack(body), 2)
    t_0 = F.gelu(model.tail_mix(torch.cat((up_0, full), dim=1)))
    up_1 = helpers._unpack_origin11_fill(model.side_unpack(s_state).permute(0, 3, 1, 2), up_0)
    t_1 = F.gelu(model.tail_mix(torch.cat((up_1, full), dim=1)))
    t_act = 0.5 * (t_0 + t_1)

    assert x_g2 is not None and s_g2 is not None
    p_0 = model.phase_head.tap_origin0(x_g2)
    p_1 = model.phase_head.tap_origin11_fill(s_g2, p_0)
    p_bar = 0.5 * (p_0 + p_1)

    ng = helpers._ln_noaffine_fp32(g_state)
    k_32 = torch.cat((t_act[:, :16], p_bar[:, :8], full[:, :8]), dim=1)
    k00 = k_32[:, :, 0::2, 0::2]
    k01 = k_32[:, :, 0::2, 1::2]
    k10 = k_32[:, :, 1::2, 0::2]
    k11 = k_32[:, :, 1::2, 1::2]
    h_lr = 0.5 * torch.cat(
        (k00 + k01 + k10 + k11, k00 - k01 + k10 - k11, k00 + k01 - k10 - k11, k00 - k01 - k10 + k11),
        dim=1,
    ).permute(0, 2, 3, 1)
    nh = helpers._ln_noaffine_fp32(h_lr)
    pi_nh = nh[..., model.perm_idx] * model.perm_sgn
    src = (helpers._SQRT_7_8 * ng + helpers._SQRT_1_8 * pi_nh).to(g_state.dtype)

    if check:
        p1 = _run_selective_ckpt(partial(_fast_bifocal_block, model.priv_block, amp_bound=amp_bound), src)
        p_out = _run_selective_ckpt(partial(_fast_bifocal_block, model.priv_block_2, amp_bound=amp_bound), p1)
    else:
        p_out = _fast_bifocal_block(
            model.priv_block_2, _fast_bifocal_block(model.priv_block, src, amp_bound), amp_bound
        )
    dv_pu = model.priv_proj(p_out - src)
    t_prime = t_act + 0.125 * F.pixel_shuffle(dv_pu.permute(0, 3, 1, 2), 2)
    out = model.tail_last(t_act) + model.phase_head(t_prime, full, p_bar)

    out = F.pixel_shuffle(out, model.scale)[:, :, : h * model.scale, : w * model.scale]
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        base = F.interpolate(x.float(), scale_factor=model.scale, mode="bicubic", align_corners=False)
    return (out.float() + base.float()).to(x.dtype)
