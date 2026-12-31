"""FlashRelay 2x super-resolution for RGB tensors, with optional traiNNer registration.

Details uses W8 near attention, dense edge-enhanced group exits, six early
local branches and parallel high-resolution reconstruction.
Denoise retains the native-lattice contour decoder and its original schema.
Denoise W8 (upstream 61374ff, `flashrelay_denoise` there) is Details followed by `LumaGuard`.
Use from_state_dict for automatic revision checks and prepare_for_export on
an FP32 CPU eval model for a frozen copy. Save raw training weights only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import copy
from functools import partial
from importlib.util import find_spec
import math
from types import SimpleNamespace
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

_BF16_TRITON_CAP_CACHE: dict[int, bool] = {}


def _cuda_bf16_triton_ok(device: torch.device) -> bool:
    if not _HAS_TRITON_TILE_GATHER or device.type != "cuda":
        return False
    idx = torch.cuda.current_device() if device.index is None else int(device.index)
    ok = _BF16_TRITON_CAP_CACHE.get(idx)
    if ok is None:
        ok = torch.cuda.get_device_capability(idx)[0] >= 8
        _BF16_TRITON_CAP_CACHE[idx] = ok
    return ok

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

    _LOG2_E = 1.4426950408889634

    @triton.jit
    def _sum_rows_fast(Grad, Inverse, Out, N: tl.constexpr, D: tl.constexpr, C: tl.constexpr):
        row = tl.program_id(1)
        cols = tl.program_id(0) * C + tl.arange(0, C)
        grad = Grad + (row // N) * (4 * N * D)
        meta = Inverse + row * (4 * N + 1)
        count = tl.load(meta)
        acc = tl.zeros((C,), dtype=tl.float32)
        for k in range(0, count):
            src = tl.load(meta + 1 + k)
            acc += tl.load(grad + src * D + cols).to(tl.float32)
        tl.store(Out + row * D + cols, acc.to(tl.bfloat16))

    @triton.jit
    def _w8_attn_fwd_kernel(Q, K, V, Out, Oc, LSE, scale_log2, stride_m, CENTER: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = tl.arange(0, 64)
        offs_d = tl.arange(0, 32)
        ptrs = pid * stride_m + offs_m[:, None] * 32 + offs_d[None, :]

        q = tl.load(Q + ptrs)
        k = tl.load(K + ptrs)
        v = tl.load(V + ptrs)

        if CENTER:
            kf = k.to(tl.float32)
            vf = v.to(tl.float32)
            k_mean = tl.sum(kf, axis=0) * (1.0 / 64.0)
            v_mean = tl.sum(vf, axis=0) * (1.0 / 64.0)
            kc = (kf - k_mean[None, :]).to(tl.bfloat16)
            vc = (vf - v_mean[None, :]).to(tl.bfloat16)
        else:
            kc = k
            vc = v

        s = tl.dot(q, tl.trans(kc), out_dtype=tl.float32) * scale_log2
        m = tl.max(s, axis=1)
        p = tl.math.exp2(s - m[:, None])
        l = tl.sum(p, axis=1)
        lse = m + tl.math.log2(l)
        p_norm = (p / l[:, None]).to(tl.bfloat16)

        oc = tl.dot(p_norm, vc, out_dtype=tl.float32)
        oc_bf16 = oc.to(tl.bfloat16)
        if CENTER:
            tl.store(Oc + ptrs, oc_bf16)
            tl.store(Out + ptrs, (oc_bf16.to(tl.float32) + v_mean[None, :]).to(tl.bfloat16))
        else:
            tl.store(Out + ptrs, oc_bf16)
        tl.store(LSE + pid * 64 + offs_m, lse)

    @triton.jit
    def _w8_attn_bwd_kernel(Q, K, V, Oc, dO, LSE, dQ, dK, dV, scale, scale_log2, stride_m, CENTER: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs_m = tl.arange(0, 64)
        offs_d = tl.arange(0, 32)
        ptrs = pid * stride_m + offs_m[:, None] * 32 + offs_d[None, :]

        q = tl.load(Q + ptrs)
        k = tl.load(K + ptrs)
        v = tl.load(V + ptrs)
        oc = tl.load(Oc + ptrs).to(tl.float32)
        do = tl.load(dO + ptrs)
        lse = tl.load(LSE + pid * 64 + offs_m)

        if CENTER:
            kf = k.to(tl.float32)
            vf = v.to(tl.float32)
            k_mean = tl.sum(kf, axis=0) * (1.0 / 64.0)
            v_mean = tl.sum(vf, axis=0) * (1.0 / 64.0)
            kc = (kf - k_mean[None, :]).to(tl.bfloat16)
            vc = (vf - v_mean[None, :]).to(tl.bfloat16)
        else:
            kc = k
            vc = v

        dof = do.to(tl.float32)
        D = tl.sum(dof * oc, axis=1)

        s = tl.dot(q, tl.trans(kc), out_dtype=tl.float32) * scale_log2
        p = tl.math.exp2(s - lse[:, None])
        p_bf16 = p.to(tl.bfloat16)

        dvc = tl.dot(tl.trans(p_bf16), do, out_dtype=tl.float32)
        if CENTER:
            dvc_m = tl.sum(dvc, axis=0) * (1.0 / 64.0)
            do_m = tl.sum(dof, axis=0) * (1.0 / 64.0)
            dv = dvc - dvc_m[None, :] + do_m[None, :]
        else:
            dv = dvc
        tl.store(dV + ptrs, dv.to(tl.bfloat16))

        dp = tl.dot(do, tl.trans(vc), out_dtype=tl.float32)
        ds = (p * (dp - D[:, None]) * scale).to(tl.bfloat16)

        dq = tl.dot(ds, kc, out_dtype=tl.float32)
        tl.store(dQ + ptrs, dq.to(tl.bfloat16))

        dkc = tl.dot(tl.trans(ds), q, out_dtype=tl.float32)
        if CENTER:
            dkc_m = tl.sum(dkc, axis=0) * (1.0 / 64.0)
            dk = dkc - dkc_m[None, :]
        else:
            dk = dkc
        tl.store(dK + ptrs, dk.to(tl.bfloat16))

    @triton.jit
    def _tile_masses_kernel(
        Q, K, Out, scale_log2,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        CENTER_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, 32)
        q_base = Q + pid * (256 * 32)
        k_base = K + pid * (1024 * 32)

        k_mean = tl.zeros((32,), dtype=tl.float32)
        if CENTER_K:
            for k0 in range(0, 1024, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                kv = tl.load(k_base + offs_k[:, None] * 32 + offs_d[None, :]).to(tl.float32)
                k_mean += tl.sum(kv, axis=0)
            k_mean = k_mean * (1.0 / 1024.0)

        acc0 = 0.0
        acc1 = 0.0
        acc2 = 0.0
        acc3 = 0.0

        for q0 in range(0, 256, BLOCK_Q):
            offs_q = q0 + tl.arange(0, BLOCK_Q)
            qv = tl.load(q_base + offs_q[:, None] * 32 + offs_d[None, :]).to(tl.float32)

            m0 = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
            l0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            for k0 in range(0, 256, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                kv = tl.load(k_base + offs_k[:, None] * 32 + offs_d[None, :]).to(tl.float32) - k_mean[None, :]
                s = tl.dot(qv, tl.trans(kv), out_dtype=tl.float32, input_precision="tf32") * scale_log2
                mn = tl.maximum(m0, tl.max(s, axis=1))
                l0 = l0 * tl.math.exp2(m0 - mn) + tl.sum(tl.math.exp2(s - mn[:, None]), axis=1)
                m0 = mn
            lse0 = m0 + tl.math.log2(l0)

            m1 = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
            l1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            for k0 in range(256, 512, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                kv = tl.load(k_base + offs_k[:, None] * 32 + offs_d[None, :]).to(tl.float32) - k_mean[None, :]
                s = tl.dot(qv, tl.trans(kv), out_dtype=tl.float32, input_precision="tf32") * scale_log2
                mn = tl.maximum(m1, tl.max(s, axis=1))
                l1 = l1 * tl.math.exp2(m1 - mn) + tl.sum(tl.math.exp2(s - mn[:, None]), axis=1)
                m1 = mn
            lse1 = m1 + tl.math.log2(l1)

            m2 = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
            l2 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            for k0 in range(512, 768, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                kv = tl.load(k_base + offs_k[:, None] * 32 + offs_d[None, :]).to(tl.float32) - k_mean[None, :]
                s = tl.dot(qv, tl.trans(kv), out_dtype=tl.float32, input_precision="tf32") * scale_log2
                mn = tl.maximum(m2, tl.max(s, axis=1))
                l2 = l2 * tl.math.exp2(m2 - mn) + tl.sum(tl.math.exp2(s - mn[:, None]), axis=1)
                m2 = mn
            lse2 = m2 + tl.math.log2(l2)

            m3 = tl.full((BLOCK_Q,), -float("inf"), dtype=tl.float32)
            l3 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            for k0 in range(768, 1024, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                kv = tl.load(k_base + offs_k[:, None] * 32 + offs_d[None, :]).to(tl.float32) - k_mean[None, :]
                s = tl.dot(qv, tl.trans(kv), out_dtype=tl.float32, input_precision="tf32") * scale_log2
                mn = tl.maximum(m3, tl.max(s, axis=1))
                l3 = l3 * tl.math.exp2(m3 - mn) + tl.sum(tl.math.exp2(s - mn[:, None]), axis=1)
                m3 = mn
            lse3 = m3 + tl.math.log2(l3)

            mmax = tl.maximum(tl.maximum(lse0, lse1), tl.maximum(lse2, lse3))
            e0 = tl.math.exp2(lse0 - mmax)
            e1 = tl.math.exp2(lse1 - mmax)
            e2 = tl.math.exp2(lse2 - mmax)
            e3 = tl.math.exp2(lse3 - mmax)
            inv = 1.0 / (e0 + e1 + e2 + e3)
            acc0 += tl.sum(e0 * inv, axis=0)
            acc1 += tl.sum(e1 * inv, axis=0)
            acc2 += tl.sum(e2 * inv, axis=0)
            acc3 += tl.sum(e3 * inv, axis=0)

        tl.store(Out + pid * 4 + 0, acc0 * (1.0 / 256.0))
        tl.store(Out + pid * 4 + 1, acc1 * (1.0 / 256.0))
        tl.store(Out + pid * 4 + 2, acc2 * (1.0 / 256.0))
        tl.store(Out + pid * 4 + 3, acc3 * (1.0 / 256.0))

    @triton.jit
    def _ln32_bwd_1pass_kernel(
        DY, X, W, DX, DW, DB, eps,
        M, rows_per_cta,
        C: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r_start = pid * rows_per_cta
        r_end = tl.minimum(r_start + rows_per_cta, M)
        offs_c = tl.arange(0, C)
        w = tl.load(W + offs_c).to(tl.float32)

        acc_dw = tl.zeros((C,), dtype=tl.float32)
        acc_db = tl.zeros((C,), dtype=tl.float32)

        for r0 in range(r_start, r_end, BLOCK_M):
            offs_r = r0 + tl.arange(0, BLOCK_M)
            m_mask = offs_r < r_end
            ptrs = offs_r.to(tl.int64)[:, None] * C + offs_c[None, :]
            x = tl.load(X + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
            dy = tl.load(DY + ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

            mean = tl.sum(x, axis=1) * (1.0 / C)
            xc = x - mean[:, None]
            var = tl.sum(xc * xc, axis=1) * (1.0 / C)
            rstd = tl.rsqrt(var + eps)
            u = xc * rstd[:, None]

            p = dy * w[None, :]
            c1 = tl.sum(p, axis=1) * (1.0 / C)
            c2 = tl.sum(p * u, axis=1) * (1.0 / C)
            dx = rstd[:, None] * (p - c1[:, None] - u * c2[:, None])
            tl.store(DX + ptrs, dx.to(tl.bfloat16), mask=m_mask[:, None])

            dy_m = tl.where(m_mask[:, None], dy, 0.0)
            acc_dw += tl.sum(dy_m * u, axis=0)
            acc_db += tl.sum(dy_m, axis=0)

        tl.atomic_add(DW + offs_c, acc_dw)
        tl.atomic_add(DB + offs_c, acc_db)

    if not hasattr(getattr(torch.ops, "flashrelay_train", None), "tile_vjp"):

        @torch.library.triton_op("flashrelay_train::tile_vjp", mutates_args={})
        def _tile_vjp_impl(g: Tensor, ids: Tensor) -> Tensor:
            b, size, d = g.shape
            n = size // 4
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

    if not hasattr(getattr(torch.ops, "flashrelay_train", None), "tile_vjp_fast"):

        @torch.library.triton_op("flashrelay_train::tile_vjp_fast", mutates_args={})
        def _tile_vjp_fast_impl(g: Tensor, ids: Tensor) -> Tensor:
            b, size, d = g.shape
            n = size // 4
            inverse = torch.empty((b * n, size + 1), device=g.device, dtype=torch.int32)
            out = torch.empty((b, n, d), device=g.device, dtype=g.dtype)
            torch.library.wrap_triton(_inverse)[(b * n,)](
                ids.contiguous(), inverse, n, triton.next_power_of_2(size), num_warps=1
            )
            c_tile = 256
            torch.library.wrap_triton(_sum_rows_fast)[(d // c_tile, b * n)](
                g.contiguous(), inverse, out, n, d, c_tile, num_warps=4
            )
            return out

    if not hasattr(getattr(torch.ops, "flashrelay_train", None), "w8_attn_fwd"):

        @torch.library.custom_op("flashrelay_train::w8_attn_fwd", mutates_args=())
        def _w8_attn_fwd_impl(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor, Tensor]:
            if (
                q.ndim != 3
                or q.shape[1:] != (64, 32)
                or k.shape != q.shape
                or v.shape != q.shape
                or q.device != k.device
                or q.device != v.device
                or q.dtype != torch.bfloat16
                or k.dtype != torch.bfloat16
                or v.dtype != torch.bfloat16
            ):
                raise ValueError(f"w8_attn_fwd expects matching CUDA BF16 (M, 64, 32) tensors, got {q.shape}/{k.shape}/{v.shape}")
            qc = q.contiguous()
            kc = k.contiguous()
            vc = v.contiguous()
            m = qc.shape[0]
            out = torch.empty_like(qc)
            oc = torch.empty_like(qc)
            lse = torch.empty((m, 64), device=qc.device, dtype=torch.float32)
            with torch.cuda.device(qc.device):
                _w8_attn_fwd_kernel[(m,)](
                    qc, kc, vc, out, oc, lse, scale * _LOG2_E, 64 * 32, CENTER=True, num_warps=2, num_stages=2
                )
            return out, oc, lse

        @_w8_attn_fwd_impl.register_fake
        def _w8_attn_fwd_fake(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor, Tensor]:
            del k, v, scale
            return (
                torch.empty_like(q, memory_format=torch.contiguous_format),
                torch.empty_like(q, memory_format=torch.contiguous_format),
                torch.empty((q.shape[0], 64), device=q.device, dtype=torch.float32),
            )

    if not hasattr(getattr(torch.ops, "flashrelay_train", None), "w8_attn_bwd"):

        @torch.library.custom_op("flashrelay_train::w8_attn_bwd", mutates_args=())
        def _w8_attn_bwd_impl(
            q: Tensor, k: Tensor, v: Tensor, oc: Tensor, do: Tensor, lse: Tensor, scale: float
        ) -> tuple[Tensor, Tensor, Tensor]:
            if (
                q.ndim != 3
                or q.shape[1:] != (64, 32)
                or k.shape != q.shape
                or v.shape != q.shape
                or oc.shape != q.shape
                or do.shape != q.shape
                or lse.shape != (q.shape[0], 64)
            ):
                raise ValueError(f"w8_attn_bwd shape mismatch: q={q.shape}, lse={lse.shape}")
            qc = q.contiguous()
            kc = k.contiguous()
            vc = v.contiguous()
            occ = oc.to(torch.bfloat16).contiguous()
            doc = do.to(torch.bfloat16).contiguous()
            lsec = lse.contiguous()
            m = qc.shape[0]
            dq = torch.empty_like(qc)
            dk = torch.empty_like(kc)
            dv = torch.empty_like(vc)
            with torch.cuda.device(qc.device):
                _w8_attn_bwd_kernel[(m,)](
                    qc, kc, vc, occ, doc, lsec, dq, dk, dv, scale, scale * _LOG2_E, 64 * 32,
                    CENTER=True, num_warps=2, num_stages=2,
                )
            return dq, dk, dv

        @_w8_attn_bwd_impl.register_fake
        def _w8_attn_bwd_fake(
            q: Tensor, k: Tensor, v: Tensor, oc: Tensor, do: Tensor, lse: Tensor, scale: float
        ) -> tuple[Tensor, Tensor, Tensor]:
            del oc, do, lse, scale
            return (
                torch.empty_like(q, memory_format=torch.contiguous_format),
                torch.empty_like(k, memory_format=torch.contiguous_format),
                torch.empty_like(v, memory_format=torch.contiguous_format),
            )

    if not hasattr(getattr(torch.ops, "flashrelay_train", None), "tile_masses"):

        @torch.library.custom_op("flashrelay_train::tile_masses", mutates_args=())
        def _tile_masses_impl(q: Tensor, k: Tensor, scale: float, center: bool) -> Tensor:
            if (
                q.ndim != 3
                or k.ndim != 3
                or q.shape[0] != k.shape[0]
                or q.shape[1:] != (256, 32)
                or k.shape[1:] != (1024, 32)
                or q.device != k.device
            ):
                raise ValueError(f"tile_masses expects matching CUDA (M, 256, 32) and (M, 1024, 32), got {q.shape}/{k.shape}")
            qc = q.contiguous()
            kc = k.contiguous()
            m = qc.shape[0]
            out = torch.empty((m, 4), device=qc.device, dtype=torch.float32)
            with torch.cuda.device(qc.device):
                _tile_masses_kernel[(m,)](
                    qc, kc, out, scale * _LOG2_E, 128, 128, CENTER_K=center, num_warps=4
                )
            return out

        @_tile_masses_impl.register_fake
        def _tile_masses_fake(q: Tensor, k: Tensor, scale: float, center: bool) -> Tensor:
            del k, scale, center
            return torch.empty((q.shape[0], 4), device=q.device, dtype=torch.float32)

    if not hasattr(getattr(torch.ops, "flashrelay_train", None), "ln32_bwd"):

        @torch.library.custom_op("flashrelay_train::ln32_bwd", mutates_args=())
        def _ln32_bwd_impl(dy: Tensor, x: Tensor, w: Tensor, eps: float) -> tuple[Tensor, Tensor, Tensor]:
            if x.shape[-1] != 128 or dy.shape != x.shape or w.shape != (128,) or dy.device != x.device or w.device != x.device:
                raise ValueError(f"ln32_bwd expects matching CUDA (..., 128) tensors, got dy={dy.shape}, x={x.shape}, w={w.shape}")
            dyc = dy.reshape(-1, 128).contiguous()
            xc = x.reshape(-1, 128).contiguous()
            m = xc.shape[0]
            dx = torch.empty_like(xc)
            dw = torch.zeros((128,), device=xc.device, dtype=torch.float32)
            db = torch.zeros((128,), device=xc.device, dtype=torch.float32)
            n_ctas = 256
            rpc = max(16, ((m + n_ctas - 1) // n_ctas + 15) // 16 * 16)
            grid = ((m + rpc - 1) // rpc,)
            with torch.cuda.device(xc.device):
                _ln32_bwd_1pass_kernel[grid](dyc, xc, w.contiguous(), dx, dw, db, eps, m, rpc, 128, 16, num_warps=4)
            return dx.view_as(x), dw, db

        @_ln32_bwd_impl.register_fake
        def _ln32_bwd_fake(dy: Tensor, x: Tensor, w: Tensor, eps: float) -> tuple[Tensor, Tensor, Tensor]:
            del dy, eps
            return (
                torch.empty_like(x, memory_format=torch.contiguous_format),
                torch.empty_like(w, dtype=torch.float32, memory_format=torch.contiguous_format),
                torch.empty_like(w, dtype=torch.float32, memory_format=torch.contiguous_format),
            )

    _TILE_VJP_OP: Any = torch.ops.flashrelay_train.tile_vjp
    _TILE_VJP_FAST_OP: Any = torch.ops.flashrelay_train.tile_vjp_fast
    _W8_FWD_OP: Any = torch.ops.flashrelay_train.w8_attn_fwd
    _W8_BWD_OP: Any = torch.ops.flashrelay_train.w8_attn_bwd
    _TILE_MASSES_OP: Any = torch.ops.flashrelay_train.tile_masses
    _LN32_BWD_OP: Any = torch.ops.flashrelay_train.ln32_bwd
    _SDPA_OPS = _SDPA_OPS + (torch.ops.flashrelay_train.w8_attn_fwd.default,)

    class _TileGather(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Tensor, ids: Tensor, exact_det: bool) -> Tensor:
            ctx.save_for_backward(ids)
            ctx.exact_det = exact_det
            return torch.gather(x, 1, ids.unsqueeze(-1).expand(-1, -1, x.shape[2]))

        @staticmethod
        def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, None, None]:
            (ids,) = ctx.saved_tensors
            op = _TILE_VJP_OP if ctx.exact_det else _TILE_VJP_FAST_OP
            return op(dy, ids), None, None

    class _W8FlashAttn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
            out, oc, lse = _W8_FWD_OP(q, k, v, scale)
            ctx.save_for_backward(q, k, v, oc, lse)
            ctx.scale = scale
            return out

        @staticmethod
        def backward(ctx: Any, do: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:
            q, k, v, oc, lse = ctx.saved_tensors
            dq, dk, dv = _W8_BWD_OP(q, k, v, oc, do, lse, ctx.scale)
            return dq, dk, dv, None

    class _FastLN32Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Tensor, w_eff: Tensor, b: Tensor, eps: float) -> Tensor:
            ctx.save_for_backward(x, w_eff)
            ctx.eps = eps
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                y = F.layer_norm(x.float(), (128,), w_eff.float(), b.float(), eps)
            return y.to(x.dtype)

        @staticmethod
        def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:
            x, w_eff = ctx.saved_tensors
            dx, dw, db = _LN32_BWD_OP(dy, x, w_eff, ctx.eps)
            return dx, dw, db, None


def tile_gather(x: Tensor, ids: Tensor) -> Tensor:
    """Fast coalesced first derivative for FlashRelay's BF16 four-donor tile gather on CUDA."""
    if (
        _HAS_TRITON_TILE_GATHER
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.requires_grad
        and torch.is_grad_enabled()
        and x.shape[1] in (4, 16, 36)
        and x.shape[2] in (6144, 8192)
        and ids.shape == (x.shape[0], 4 * x.shape[1])
        and ids.dtype == torch.int64
    ):
        exact_det = torch.are_deterministic_algorithms_enabled()
        if (not exact_det) or (x.shape[1] in (16, 36) and x.shape[0] <= 32):
            return _TileGather.apply(x, ids, exact_det)
    return torch.gather(x, 1, ids.unsqueeze(-1).expand(-1, -1, x.shape[2]))


def _tile_gather(x: Tensor, ids: Tensor) -> Tensor:
    if (
        _HAS_TRITON_TILE_GATHER
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and torch.is_grad_enabled()
        and x.requires_grad
        and x.shape[0] <= 48
    ):
        return tile_gather(x, ids)
    return torch.gather(x, 1, ids.unsqueeze(-1).expand(-1, -1, x.shape[2]))


# ---------------------------------------------------------------------------
# 1. Architecture Constants & Dual-Origin Grid Helpers
# ---------------------------------------------------------------------------

_SCHEMA_DENOISE = 12
# Six revision 4: near window, no overlap window or exits, trunk width, RGB phases.
_DETAILS_SCHEMA = (-6, 4, 8, 0, 0, 128, 12)
_DENOISE_W8_SCHEMA = (-6, 5, 8, 0, 0, 128, 12)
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


def _qk_bound_norm_pair(qk: Tensor) -> tuple[Tensor, Tensor]:
    """Per-token, per-head bounded Q/K content normalization returning (q_all, k_all) without 448-ch cat."""
    with torch.amp.autocast(device_type=qk.device.type, enabled=False):
        qkf = qk.float().view(*qk.shape[:-1], 8, 24)
        m2 = qkf.square().mean(dim=-1, keepdim=True)
        inv = _SQRT_2 * torch.rsqrt(1.0 + m2)
        qk_hat = (qkf * inv).reshape_as(qk).to(qk.dtype)
    return qk_hat.split((96, 96), dim=-1)


def _qk_bound_norm(qkvg: Tensor) -> Tensor:
    """Per-token, per-head bounded Q/K content normalization before Fourier concat and IET routing."""
    qk = qkvg[..., :192]
    vg = qkvg[..., 192:]
    q_all, k_all = _qk_bound_norm_pair(qk)
    return torch.cat((q_all, k_all, vg), dim=-1)


def _pos_bound_gain(g: Tensor) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, 2.5) with exact f(1)=1, f'(1)=1."""
    return _GAIN_LO + _GAIN_SPAN * torch.sigmoid((g - 1.0) * _GAIN_INV_SLOPE + _GAIN_BIAS)


def _tail_act(x: Tensor, linear_blend: float) -> Tensor:
    if linear_blend == 0.0:
        return F.gelu(x)
    return (1.0 - linear_blend) * F.gelu(x) + linear_blend * x


def _apply_smooth_q_w32(q_all: Tensor, y: Tensor, gate_lin: nn.Linear, head_idx: int) -> Tensor:
    """Blend one non-shifted W32 head's queries with its mirror-padded 32x32 window mean."""
    bsz, h, w, _ = q_all.shape
    c0 = head_idx * 24
    c1 = c0 + 24
    q_h = q_all[..., c0:c1]
    pb = (-h) % 32
    pr = (-w) % 32
    q_pad = _mirror_pad_bhwc(q_h, 0, pb, 0, pr) if (pb or pr) else q_h
    hp, wp = q_pad.shape[1], q_pad.shape[2]
    nh, nw = hp // 32, wp // 32
    with torch.amp.autocast(device_type=q_all.device.type, enabled=False):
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
        q_new = ((1.0 - lam) * q_h.float() + lam * q_bar_full).to(q_all.dtype)
    return torch.cat((q_all[..., :c0], q_new, q_all[..., c1:]), dim=-1)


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


_COORD_CACHE: dict[tuple[torch.device, int, int], Tensor] = {}
_AXIS_CACHE: dict[tuple[torch.device, int], Tensor] = {}


def _norm_dev(dev: torch.device) -> torch.device:
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _make_rect_coords(dev: torch.device, gh: int, gw: int) -> Tensor:
    gy = torch.arange(gh, device=dev, dtype=torch.float32) - (gh - 1) * 0.5
    gx = torch.arange(gw, device=dev, dtype=torch.float32) - (gw - 1) * 0.5
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    return torch.stack((yy, xx), dim=-1).reshape(-1, 2).contiguous()


def _get_rect_coords(dev: torch.device, gh: int, gw: int) -> Tensor:
    dev = _norm_dev(dev)
    t = _COORD_CACHE.get((dev, gh, gw))
    if t is not None:
        return t
    return _make_rect_coords(dev, gh, gw)


def _make_axis_vals(dev: torch.device, max_t: int) -> Tensor:
    return torch.arange(-(max_t - 1), max_t, device=dev, dtype=torch.float32) * 16.0


def _get_axis_vals(dev: torch.device, max_t: int) -> Tensor:
    dev = _norm_dev(dev)
    t = _AXIS_CACHE.get((dev, max_t))
    if t is not None:
        return t
    return _make_axis_vals(dev, max_t)


class LayerNorm32(nn.LayerNorm):
    """Channel LayerNorm computed in FP32 and returned in the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__(dim, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        if (
            _cuda_bf16_triton_ok(x.device)
            and x.dtype == torch.bfloat16
            and x.shape[-1] == 128
            and x.numel() >= 4096 * 128
            and self.weight is not None
            and self.bias is not None
            and torch.is_grad_enabled()
            and (x.requires_grad or self.weight.requires_grad or self.bias.requires_grad)
            and not torch.are_deterministic_algorithms_enabled()
        ):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                w_f = self.weight.float()
                b_f = self.bias.float()
            return _FastLN32Fn.apply(x, w_f, b_f, self.eps)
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
        coords = _get_rect_coords(self.frequency.device, gh, gw)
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

    def _project_qkvg_split(self, y: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
        qk, v_all, gate = qkvg.split((192, 128, 128), dim=-1)
        if self.qk_norm:
            q_all, k_all = _qk_bound_norm_pair(qk)
        else:
            q_all, k_all = qk.split((96, 96), dim=-1)
        return q_all, k_all, v_all, gate

    def _project_qkvg(self, y: Tensor) -> Tensor:
        q_all, k_all, v_all, gate = self._project_qkvg_split(y)
        return torch.cat((q_all, k_all, v_all, gate), dim=-1)

    def _sdpa_flat(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        n, h, lq, d = q.shape
        lk = k.shape[2]
        if (
            q.is_cuda
            and h > 1
            and (n * h) <= 65535
            and not torch.are_deterministic_algorithms_enabled()
        ):
            out = F.scaled_dot_product_attention(
                q.reshape(n * h, 1, lq, d),
                k.reshape(n * h, 1, lk, d),
                v.reshape(n * h, 1, lk, d),
                scale=self.scale,
            )
            return out.reshape(n, h, lq, d)
        return F.scaled_dot_product_attention(q, k, v, scale=self.scale)

    def attention(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if not self.training:
            return F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        if (
            _cuda_bf16_triton_ok(q.device)
            and q.device == k.device
            and q.device == v.device
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and q.shape[2] == 64
            and k.shape[2] == 64
            and q.shape[3] == 32
            and k.shape[3] == 32
            and v.shape[3] == 32
            and torch.is_grad_enabled()
            and (q.requires_grad or k.requires_grad or v.requires_grad)
            and not torch.are_deterministic_algorithms_enabled()
        ):
            n, h, _, _ = q.shape
            out = _W8FlashAttn.apply(
                q.reshape(n * h, 64, 32),
                k.reshape(n * h, 64, 32),
                v.reshape(n * h, 64, 32),
                self.scale,
            )
            return out.reshape(n, h, 64, 32)

        # Center keys and values per head over each window to keep SDPA backward well-conditioned.
        dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
        k_mean = k.mean(dim=-2, keepdim=True, dtype=dtype)
        v_mean = v.mean(dim=-2, keepdim=True, dtype=dtype)
        centered = self._sdpa_flat(q, (k - k_mean).to(k.dtype), (v - v_mean).to(v.dtype))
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

    def _attend_far_shifted_compact(self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int) -> Tensor:
        """Exact compact shifted W32 attention: keeps full reflected K/V windows, evaluates only valid Q rows."""
        bsz = q_c.shape[0]
        nf_h = self.n_far
        kv_pad = _mirror_pad_bhwc(torch.cat((k_c, v), dim=-1), 16, 16, 16, 16)
        kp, vp = kv_pad.split((nf_h * 24, nf_h * 32), dim=-1)
        hp, wp = kp.shape[1], kp.shape[2]
        nh, nw = hp // 32, wp // 32
        mw, mh = nw - 2, nh - 2

        assert self.far_pos is not None
        pq, pk = self.far_pos.factors_rect(32, 32)
        pq = pq.to(q_c.dtype)
        pk = pk.to(k_c.dtype)

        kw = kp.view(bsz, nh, 32, nw, 32, nf_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(bsz, nh, nw, nf_h, 1024, 24)
        vw = vp.view(bsz, nh, 32, nw, 32, nf_h, 32).permute(0, 1, 3, 5, 2, 4, 6).reshape(bsz, nh, nw, nf_h, 1024, 32)
        kf = torch.cat((kw, pk.view(1, 1, 1, nf_h, 1024, 8).expand(bsz, nh, nw, -1, -1, -1)), dim=-1)

        dtype = torch.float64 if kf.dtype == torch.float64 else torch.float32
        km = kf.mean(dim=-2, keepdim=True, dtype=dtype)
        vm = vw.mean(dim=-2, keepdim=True, dtype=dtype)
        kc = (kf - km).to(kf.dtype)
        vc = (vw - vm).to(vw.dtype)

        q4 = q_c.view(bsz, h, w, nf_h, 24)
        pq2 = pq.view(1, nf_h, 32, 32, 8)

        def _sdpa_c(q_b: Tensor, k_b: Tensor, v_b: Tensor, vm_b: Tensor) -> Tensor:
            out = self._sdpa_flat(q_b, k_b, v_b)
            return (out + vm_b).to(q_b.dtype)

        q_tl = torch.cat((q4[:, :16, :16].permute(0, 3, 1, 2, 4).reshape(bsz, nf_h, 256, 24), pq2[:, :, 16:, 16:].reshape(1, nf_h, 256, 8).expand(bsz, -1, -1, -1)), -1)
        q_tr = torch.cat((q4[:, :16, w - 16 :].permute(0, 3, 1, 2, 4).reshape(bsz, nf_h, 256, 24), pq2[:, :, 16:, :16].reshape(1, nf_h, 256, 8).expand(bsz, -1, -1, -1)), -1)
        q_bl = torch.cat((q4[:, h - 16 :, :16].permute(0, 3, 1, 2, 4).reshape(bsz, nf_h, 256, 24), pq2[:, :, :16, 16:].reshape(1, nf_h, 256, 8).expand(bsz, -1, -1, -1)), -1)
        q_br = torch.cat((q4[:, h - 16 :, w - 16 :].permute(0, 3, 1, 2, 4).reshape(bsz, nf_h, 256, 24), pq2[:, :, :16, :16].reshape(1, nf_h, 256, 8).expand(bsz, -1, -1, -1)), -1)
        q_cor = torch.cat((q_tl, q_tr, q_bl, q_br), dim=0)
        k_cor = torch.cat((kc[:, 0, 0], kc[:, 0, nw - 1], kc[:, nh - 1, 0], kc[:, nh - 1, nw - 1]), dim=0)
        v_cor = torch.cat((vc[:, 0, 0], vc[:, 0, nw - 1], vc[:, nh - 1, 0], vc[:, nh - 1, nw - 1]), dim=0)
        vm_cor = torch.cat((vm[:, 0, 0], vm[:, 0, nw - 1], vm[:, nh - 1, 0], vm[:, nh - 1, nw - 1]), dim=0)
        o_tl, o_tr, o_bl, o_br = _sdpa_c(q_cor, k_cor, v_cor, vm_cor).split(bsz, dim=0)

        q_top = torch.cat((q4[:, :16, 16 : w - 16].view(bsz, 16, mw, 32, nf_h, 24).permute(0, 2, 4, 1, 3, 5).reshape(bsz * mw, nf_h, 512, 24), pq2[:, :, 16:, :].reshape(1, nf_h, 512, 8).expand(bsz * mw, -1, -1, -1)), -1)
        q_bot = torch.cat((q4[:, h - 16 :, 16 : w - 16].view(bsz, 16, mw, 32, nf_h, 24).permute(0, 2, 4, 1, 3, 5).reshape(bsz * mw, nf_h, 512, 24), pq2[:, :, :16, :].reshape(1, nf_h, 512, 8).expand(bsz * mw, -1, -1, -1)), -1)
        q_lft = torch.cat((q4[:, 16 : h - 16, :16].view(bsz, mh, 32, 16, nf_h, 24).permute(0, 1, 4, 2, 3, 5).reshape(bsz * mh, nf_h, 512, 24), pq2[:, :, :, 16:].reshape(1, nf_h, 512, 8).expand(bsz * mh, -1, -1, -1)), -1)
        q_rgt = torch.cat((q4[:, 16 : h - 16, w - 16 :].view(bsz, mh, 32, 16, nf_h, 24).permute(0, 1, 4, 2, 3, 5).reshape(bsz * mh, nf_h, 512, 24), pq2[:, :, :, :16].reshape(1, nf_h, 512, 8).expand(bsz * mh, -1, -1, -1)), -1)
        q_edg = torch.cat((q_top, q_bot, q_lft, q_rgt), dim=0)
        k_edg = torch.cat((
            kc[:, 0, 1 : nw - 1].reshape(bsz * mw, nf_h, 1024, 32),
            kc[:, nh - 1, 1 : nw - 1].reshape(bsz * mw, nf_h, 1024, 32),
            kc[:, 1 : nh - 1, 0].reshape(bsz * mh, nf_h, 1024, 32),
            kc[:, 1 : nh - 1, nw - 1].reshape(bsz * mh, nf_h, 1024, 32),
        ), dim=0)
        v_edg = torch.cat((
            vc[:, 0, 1 : nw - 1].reshape(bsz * mw, nf_h, 1024, 32),
            vc[:, nh - 1, 1 : nw - 1].reshape(bsz * mw, nf_h, 1024, 32),
            vc[:, 1 : nh - 1, 0].reshape(bsz * mh, nf_h, 1024, 32),
            vc[:, 1 : nh - 1, nw - 1].reshape(bsz * mh, nf_h, 1024, 32),
        ), dim=0)
        vm_edg = torch.cat((
            vm[:, 0, 1 : nw - 1].reshape(bsz * mw, nf_h, 1, 32),
            vm[:, nh - 1, 1 : nw - 1].reshape(bsz * mw, nf_h, 1, 32),
            vm[:, 1 : nh - 1, 0].reshape(bsz * mh, nf_h, 1, 32),
            vm[:, 1 : nh - 1, nw - 1].reshape(bsz * mh, nf_h, 1, 32),
        ), dim=0)
        o_top, o_bot, o_lft, o_rgt = _sdpa_c(q_edg, k_edg, v_edg, vm_edg).split(
            (bsz * mw, bsz * mw, bsz * mh, bsz * mh), dim=0
        )

        ni = bsz * mh * mw
        q_int = torch.cat(
            (q4[:, 16 : h - 16, 16 : w - 16].view(bsz, mh, 32, mw, 32, nf_h, 24).permute(0, 1, 3, 5, 2, 4, 6).reshape(ni, nf_h, 1024, 24),
             pq.unsqueeze(0).expand(ni, -1, -1, -1)),
            dim=-1,
        )
        o_int = _sdpa_c(
            q_int,
            kc[:, 1 : nh - 1, 1 : nw - 1].reshape(ni, nf_h, 1024, 32),
            vc[:, 1 : nh - 1, 1 : nw - 1].reshape(ni, nf_h, 1024, 32),
            vm[:, 1 : nh - 1, 1 : nw - 1].reshape(ni, nf_h, 1, 32),
        )

        top_strip = torch.cat((
            o_tl.view(bsz, nf_h, 16, 16, 32).permute(0, 2, 3, 1, 4).reshape(bsz, 16, 16, nf_h * 32),
            o_top.view(bsz, mw, nf_h, 16, 32, 32).permute(0, 3, 1, 4, 2, 5).reshape(bsz, 16, mw * 32, nf_h * 32),
            o_tr.view(bsz, nf_h, 16, 16, 32).permute(0, 2, 3, 1, 4).reshape(bsz, 16, 16, nf_h * 32),
        ), dim=2)
        mid_strip = torch.cat((
            o_lft.view(bsz, mh, nf_h, 32, 16, 32).permute(0, 1, 3, 4, 2, 5).reshape(bsz, mh * 32, 16, nf_h * 32),
            o_int.view(bsz, mh, mw, nf_h, 32, 32, 32).permute(0, 1, 4, 2, 5, 3, 6).reshape(bsz, mh * 32, mw * 32, nf_h * 32),
            o_rgt.view(bsz, mh, nf_h, 32, 16, 32).permute(0, 1, 3, 4, 2, 5).reshape(bsz, mh * 32, 16, nf_h * 32),
        ), dim=2)
        bot_strip = torch.cat((
            o_bl.view(bsz, nf_h, 16, 16, 32).permute(0, 2, 3, 1, 4).reshape(bsz, 16, 16, nf_h * 32),
            o_bot.view(bsz, mw, nf_h, 16, 32, 32).permute(0, 3, 1, 4, 2, 5).reshape(bsz, 16, mw * 32, nf_h * 32),
            o_br.view(bsz, nf_h, 16, 16, 32).permute(0, 2, 3, 1, 4).reshape(bsz, 16, 16, nf_h * 32),
        ), dim=2)
        return torch.cat((top_strip, mid_strip, bot_strip), dim=1)

    def _attend_far(self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int) -> Tensor:
        if (
            self.far_shift
            and self.training
            and q_c.is_cuda
            and h >= 64
            and w >= 64
            and (h % 32 == 0)
            and (w % 32 == 0)
            and not torch.are_deterministic_algorithms_enabled()
        ):
            return self._attend_far_shifted_compact(q_c, k_c, v, h, w)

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
        q_all, k_all, v_all, gate = self._project_qkvg_split(y)
        if self.smooth_q_gate is not None and self.smooth_q_far_head is not None:
            q_all = _apply_smooth_q_w32(q_all, y, self.smooth_q_gate, self.n_near + self.smooth_q_far_head)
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

        loc = _get_rect_coords(dev, 16, 16)
        ph = torch.einsum("nd,hcd->hnc", loc, freq)
        cl, sl = ph.cos(), ph.sin()
        sc = math.sqrt(float(far_pos.content))
        pq_loc = torch.cat((a * cl + b * sl, a * sl - b * cl), dim=-1) * sc
        pk_loc = torch.cat((cl, sl), dim=-1)

        dy_vals = _get_axis_vals(dev, max_th)
        dx_vals = _get_axis_vals(dev, max_tw)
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
    dev = _norm_dev(dev)
    t = _SEED_OFFSETS_CACHE.get(dev)
    if t is not None:
        return t
    return torch.tensor(_SEED_OFFSETS, device=dev, dtype=torch.long)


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


@torch.no_grad()
def _compute_tile_masses_raw(q_full: Tensor, k_full: Tensor, scale: float, *, center: bool) -> Tensor:
    if (
        _cuda_bf16_triton_ok(q_full.device)
        and torch.backends.cuda.matmul.allow_tf32
        and q_full.device == k_full.device
        and q_full.shape[0] == k_full.shape[0]
        and q_full.shape[1] == 256
        and q_full.shape[2] == 32
        and k_full.shape[1] == 1024
        and k_full.shape[2] == 32
        and q_full.dtype == torch.bfloat16
        and k_full.dtype == torch.bfloat16
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return _TILE_MASSES_OP(q_full, k_full, scale, center)
    with torch.autocast(device_type=q_full.device.type, enabled=False) if center else nullcontext():
        keys = k_full
        if center:
            keys = keys.float()
            keys = keys - keys.mean(dim=1, keepdim=True)
        return _compute_tile_masses(q_full, keys.view(q_full.shape[0], 4, 256, 32), scale)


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
        masses = _compute_tile_masses_raw(
            q_full.squeeze(1), k_full.squeeze(1), blk.scale, center=stable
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
    q_all, k_all, v_all, gate = blk._project_qkvg_split(y)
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
    bsz, h, w, dim = x.shape
    nf = blk.n_far
    # LayerNorm and projection are tokenwise. Route in 2D so AOTAutograd
    # cannot merge their tuple outputs with the checkpointed 4D path:
    # the LayerNorm statistics and V/gate must be recomputed in backward.
    y = blk.norm1(x.reshape(-1, dim))
    q_all, k_all, _, _ = blk._project_qkvg_split(y)
    q_all = q_all.view(bsz, h, w, -1)
    k_all = k_all.view(bsz, h, w, -1)
    qn_d, qf_d = blk.n_near * 24, nf * 24
    q_c = q_all[..., qn_d : qn_d + qf_d]
    k_c = k_all[..., qn_d : qn_d + qf_d]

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
        masses = _compute_tile_masses_raw(q_full, k_full, blk.scale, center=True).reshape(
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
# 6. Denoise: Chroma-Anchored Native Color Transport
# ---------------------------------------------------------------------------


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


class AffineConv(nn.Module):
    """Affine-locked 2x subpixel convolution parameterized on the 27-mode orthonormal frame."""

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
    """Fixed FP32 native-lattice analyzer and signed local color transport."""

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
    def extra_y(rgb: Tensor, z: Tensor) -> Tensor:
        with torch.autocast(rgb.device.type, enabled=False):
            r, g, b = rgb.float().unbind(1)
            y = 0.299 * r + 0.587 * g + 0.114 * b
            h, w = y.shape[-2:]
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
        ink = torch.cat((z[:, 1:, :3], z[:, 1:, 7:8]), 2).flatten(1, 2)
        return torch.cat((z[:, 0, :8], ink), 1)

    @staticmethod
    def select(code: Tensor, domain: Tensor, gate: Tensor, radius2: float) -> Tensor:
        energy = domain.square().sum(2, keepdim=True)
        base = torch.sqrt(1.0 + 16.0 * energy.square())
        scale = torch.rsqrt(base + code.square().sum(2, keepdim=True) / radius2)
        short, long = code.split((6, code.size(2) - 6), 2)
        code = torch.cat((short, long * gate[:, None]), 2) * scale
        return (domain[:, :, None] * code[:, None]).sum(3)

    def forward(self, z: Tensor, extra_y: Tensor, control: Tensor, rgb: Tensor) -> Tensor:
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
            ramp = torch.einsum("pj,bcjhw->bcphw", self.slope_fix, z[:, :, :2])
            dy = direct + local_y[:, 0] + ramp[:, 0]
            dr, db = (local_c + move + ramp[:, 1:]).unbind(1)
            dg = dy - 0.299 * dr - 0.114 * db
            return F.pixel_shuffle(torch.cat((dg + dr, dg, dg + db), 1), 2)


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
        if (
            _cuda_bf16_triton_ok(x.device)
            and x.dtype == torch.bfloat16
            and x.shape[-1] == 128
            and x.numel() >= 4096 * 128
            and self.weight is not None
            and self.bias is not None
            and torch.is_grad_enabled()
            and (x.requires_grad or self.weight.requires_grad or self.bias.requires_grad)
            and not torch.are_deterministic_algorithms_enabled()
        ):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                w_eff = self.effective_weight()
                assert w_eff is not None
                b_f = self.bias.float()
            return _FastLN32Fn.apply(x, w_eff, b_f, self.eps)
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
# 8. Shared Helpers & FlashRelay Model Families
# ---------------------------------------------------------------------------


class _CommandRead(SpectralConv2d):
    """Reparameterize ink DC attenuation before the spectral map. Export folds both."""

    def effective_weight(self) -> Tensor:
        other, ink = self.weight.split((68, 56))
        ink = ink - 0.875 * ink.mean((-2, -1), keepdim=True)
        return _spectral_bound_weight(torch.cat((other, ink)), self.spectral_rho)


class ContourHead(nn.Module):
    """Single native-lattice reconstruction head for `flashrelay_denoise`."""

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
        bias = torch.cat((mod.bias[:68], 0.125 * mod.bias[68:]))
        return torch.cat((coeff, self.balance.kernel())), F.pad(bias, (0, 8))

    def kernels(self) -> tuple[Tensor, Tensor]:
        light, bias = self.light.kernel()
        coeff, command_bias = self.control_kernel()
        return torch.cat((light, coeff)), torch.cat((bias, command_bias))

    def forward(self, body: Tensor, full: Tensor, rgb: Tensor) -> Tensor:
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
        w_eff, bias = self.kernels()
        with torch.autocast(x.device.type, enabled=False):
            q = F.conv2d(x.float(), w_eff.float(), bias.float())
        return self.sample(z, self.sample.extra_y(rgb, z), q, rgb)


def _prewarm_compile_tables(dev: torch.device, input_shape: tuple[int, ...] | None) -> None:
    """Populate static CUDA coordinate and routing tables under inference_mode(False)."""
    if dev.type != "cuda" or torch.compiler.is_compiling():
        return
    dev = _norm_dev(dev)
    _cuda_bf16_triton_ok(dev)
    with torch.inference_mode(False), torch.no_grad():
        _SEED_OFFSETS_CACHE[dev] = torch.tensor(_SEED_OFFSETS, device=dev, dtype=torch.long)
        for gh, gw in ((8, 8), (16, 16), (32, 32)):
            _COORD_CACHE[(dev, gh, gw)] = _make_rect_coords(dev, gh, gw)
        axis_lens: set[int] = {4, 6, 8}
        if input_shape is not None and len(input_shape) >= 4:
            h_t = (int(input_shape[-2]) + 1) // 2
            w_t = (int(input_shape[-1]) + 1) // 2
            axis_lens.add(max(1, (h_t + 15) // 16))
            axis_lens.add(max(1, (w_t + 15) // 16))
        for max_t in sorted(axis_lens):
            _AXIS_CACHE[(dev, max_t)] = _make_axis_vals(dev, max_t)


def resolve_checkpoint_schema(
    state_dict: Mapping[str, Any], *, prefix: str = ""
) -> tuple[str, bool, bool]:
    """Validate `_flashrelay_schema` and return `(family, slow_gains_folded, wn_folded)`."""
    raw = state_dict.get(prefix + "_flashrelay_schema")
    if isinstance(raw, Tensor) and raw.dtype == torch.int32 and raw.ndim == 1:
        if tuple(raw.tolist()) in (_DETAILS_SCHEMA, _DENOISE_W8_SCHEMA):
            if any(k.startswith(prefix + "groups.") and ".six.ocab." in k for k in state_dict):
                raise ValueError("FlashRelay Details W8 cannot load OCAB weights.")
            for name in ("hr_refine.weight", "plus.group_gain", "plus.project.weight", "plus.hr.weight"):
                if prefix + name not in state_dict:
                    raise ValueError(f"FlashRelay Details is missing reconstruction weight {name}.")
            if tuple(raw.tolist()) == _DENOISE_W8_SCHEMA:
                strength = state_dict.get(prefix + "luma_guard.strength")
                if not isinstance(strength, Tensor) or strength.shape != (2,):
                    raise ValueError("FlashRelay Denoise W8 requires both luma guard strengths.")
                return "flashrelay_denoise_w8", False, False
            if any(k.startswith(prefix + "luma_guard.") for k in state_dict):
                raise ValueError("FlashRelay Details cannot load Denoise W8 weights.")
            return "flashrelay_details", False, False
        if raw.numel() == 3:
            marker_id, sg_i, wn_i = raw.tolist()
            if marker_id == _SCHEMA_DENOISE and sg_i in (0, 1) and wn_i in (0, 1):
                return "flashrelay_denoise", bool(sg_i), bool(wn_i)
    raise ValueError(
        "Unsupported _flashrelay_schema. Expected int32 FlashRelay Details "
        f"W8 without OCAB {list(_DETAILS_SCHEMA)} or a FlashRelay Denoise checkpoint."
    )


class FlashRelayDenoise(nn.Module):
    """FlashRelay Denoise 2x super-resolution Transformer (C=128, 48 blocks, 8,527,745 params)."""

    compile_fullgraph = True
    compile_dynamic = False
    _cuda_accel_ready = False
    scale = 2
    unit = 4

    def __init__(self, scale: int = 2, use_check: bool = False) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError(f"FlashRelayDenoise currently supports scale=2, got {scale}.")
        self.scale = 2
        self.dim = 128
        self.unit = 4
        self.schema = _SCHEMA_DENOISE
        self.use_check = bool(use_check)
        self.g5_roles = dict(_G5_IET_ROLES)

        self.mean: Tensor
        self.register_buffer("mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False)
        self._flashrelay_schema: Tensor
        self.register_buffer(
            "_flashrelay_schema",
            torch.tensor([_SCHEMA_DENOISE, 0, 0], dtype=torch.int32),
            persistent=True,
        )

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

        # Serial refinement pair on the joint synthesis state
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
        self.gain_counts = _apply_bounded_conditioning(self, gain=_SLOW_GAIN, scale_weights=True)

        # Native-lattice reconstruction head (constructed after trunk conditioning)
        self.finish = ContourHead()

        # Keep both side-to-primary returns and regional ATD gate open on the first backward.
        with torch.no_grad():
            for proj in (self.rev_proj_g2, self.rev_proj_g4):
                nn.init.eye_(proj.weight)
                proj.weight.mul_(1.0 / 32.0)
            self.atd_g4.gate.fill_(1.0 / 32.0)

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
    def compile_cache_key_tag(self) -> str:
        suffix = "triton-" if _HAS_TRITON_TILE_GATHER else ""
        return f"flashrelay-denoise-{self.schema}-opt-{suffix}" + ("check" if self.use_check else "full")

    def prepare_for_compile(
        self,
        *,
        input_shape: tuple[int, ...] | None = None,
        input_dtype: torch.dtype | None = None,
    ) -> None:
        """Prewarm static device tables before torch.compile or CUDA Graph capture."""
        del input_dtype
        _prewarm_compile_tables(self.mean.device, input_shape)

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, Any],
        *,
        scale: int = 2,
        use_check: bool = False,
    ) -> FlashRelayDenoise:
        """Instantiate FlashRelayDenoise and strictly load a raw unfused state dict."""
        norm = normalize_state_dict(state_dict)
        family, sg_folded, wn_folded = resolve_checkpoint_schema(norm)
        if family != "flashrelay_denoise" or sg_folded or wn_folded:
            raise ValueError(f"Expected raw unfused flashrelay_denoise [{_SCHEMA_DENOISE}, 0, 0] checkpoint.")
        model = cls(scale=scale, use_check=use_check)
        model.load_state_dict(norm, strict=True)
        return model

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
                f"Expected a raw FlashRelayDenoise checkpoint with int32 _flashrelay_schema [{self.schema}, 0, 0]."
            )
        vals = marker.detach().cpu().tolist()
        if vals == [self.schema, 1, 1]:
            raise ValueError("Folded FlashRelayDenoise inference weights cannot be loaded into a trainable model.")
        if vals != [self.schema, 0, 0]:
            raise ValueError(
                f"Incompatible FlashRelayDenoise checkpoint schema {vals}; expected [{self.schema}, 0, 0]."
            )

        expected = self.state_dict(prefix="")
        if expected.keys() != norm_sub.keys():
            missing = len(expected.keys() - norm_sub.keys())
            extra = len(norm_sub.keys() - expected.keys())
            raise ValueError(
                f"Incomplete or unexpected FlashRelayDenoise checkpoint keys (missing={missing}, unexpected={extra})."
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
    def fold_for_export(self) -> FlashRelayDenoise:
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
    def fold_weight_norms(self) -> FlashRelayDenoise:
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
    def prepare_for_export(self) -> FoldedFlashRelayDenoise:
        """Return a deep-copied, frozen CPU FP32 inference model with all gains folded."""
        if type(self) is not FlashRelayDenoise or self.training or self._flashrelay_schema.tolist() != [_SCHEMA_DENOISE, 0, 0]:
            raise ValueError(f"Expected an unfused eval FlashRelayDenoise [{_SCHEMA_DENOISE}, 0, 0] model.")
        if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in self.parameters()):
            raise ValueError("prepare_for_export() requires canonical FP32 parameters on CPU.")
        m = copy.deepcopy(self)
        m.fold_for_export()
        m.fold_weight_norms()
        if m._flashrelay_schema.tolist() != [_SCHEMA_DENOISE, 1, 1]:
            raise RuntimeError(f"Unexpected folded schema marker: {m._flashrelay_schema.tolist()}")
        m.__class__ = FoldedFlashRelayDenoise
        m.requires_grad_(False)
        return m.eval()

    @staticmethod
    def reverse(side: Tensor) -> Tensor:
        a = _unpack_origin11_zero(side.permute(0, 3, 1, 2))
        return F.pixel_unshuffle(a, 2).permute(0, 2, 3, 1)

    def _features(self, xp: Tensor, check: bool) -> tuple[Tensor, Tensor, Tensor]:
        feat = xp - self.mean.to(xp.dtype)
        full = F.gelu(self.stem_full(feat))
        both = torch.cat((feat, full), 1)
        first = self.stem_pack(F.pixel_unshuffle(both, 2))
        state = first.permute(0, 2, 3, 1).contiguous()
        side = self.stem_pack(_pack_origin11_nchw(both)).permute(0, 2, 3, 1).contiguous()
        for i, group in enumerate(self.groups):
            state = group(state, use_check=check)
            if i == 0:
                side = self.cross_g0(side, state)
            elif i == 2:
                side = self.cross_g2(side, state)
                state = state + self.rev_proj_g2(self.reverse(side))
            elif i == 4:
                side = side + self.side_ffn_g4(self.side_norm_g4(side))
                side = self.cross_g4(side, state)
                state = state + self.rev_proj_g4(self.reverse(side))
                state = self.atd_g4(state)
        y = state + self.mid_conv_g5(_rms_cond_nhwc(state).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        dy = F.pixel_shuffle(self.chart_d(y).permute(0, 3, 1, 2), 2)
        ef = self.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z = F.pixel_unshuffle(dy + ef, 2).permute(0, 2, 3, 1).contiguous()
        cur = h1 = h2 = u = z
        seed: tuple[Tensor, Tensor] | None = None
        reuse: Tensor | None = None
        for i, blk in enumerate(self.g5_blocks):
            assert isinstance(blk, BifocalBlock)
            role = self.g5_roles.get(i, "std")
            if role == "std":
                cur = _run_selective_ckpt(blk, cur) if check else blk(cur)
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
        g = g + self.conv_g5(_rms_cond_nhwc(g).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return g, full, first

    def forward(self, x: Tensor) -> Tensor:
        check = self.use_check and self.training and torch.is_grad_enabled()
        h, w = x.shape[-2:]
        dh, dw = (-h) % 4, (-w) % 4
        xp = x
        if dh or dw:
            xp = F.pad(
                x,
                (0, dw, 0, dh),
                mode="reflect" if min(h - dh, w - dw) > 0 else "replicate",
            )
        g, full, first = self._features(xp, check)
        body = self.conv_after(_rms_cond_nhwc(g).permute(0, 3, 1, 2)) + first
        body = body.permute(0, 2, 3, 1).contiguous()
        for blk in self.refine:
            assert isinstance(blk, BifocalBlock)
            body = _run_selective_ckpt(blk, body) if check else blk(body)
        detail = self.finish(_rms_cond_nhwc(body).permute(0, 3, 1, 2), full, x)
        with torch.autocast(x.device.type, enabled=False):
            base = F.interpolate(x.float(), scale_factor=2, mode="bicubic", align_corners=False)
            return (base + detail.float()).to(x.dtype)


class FoldedFlashRelayDenoise(FlashRelayDenoise):
    """Frozen FP32 inference-only FlashRelayDenoise returned by `prepare_for_export()`."""

    def forward(self, x: Tensor) -> Tensor:
        if torch.is_autocast_enabled(x.device.type) or x.dtype != torch.float32:
            raise ValueError("FoldedFlashRelayDenoise is a canonical FP32 inference/export model.")
        return super().forward(x)

    def train(self, mode: bool = True) -> FoldedFlashRelayDenoise:
        if mode:
            raise RuntimeError("Folded FlashRelayDenoise model is inference-only.")
        return super().train(False)


# Details: preserve the original conditioning, checkpoint policy and training math.
# Do not substitute Denoise's bounded normalizations in this path.

_LEGACY_GAIN_SPAN = 1.5


_FP32_G0_BLOCKS: frozenset[int] = frozenset((0, 1, 2))


_FP32_G5_BLOCKS: frozenset[int] = frozenset((0,))


def _details_rms_cond_nhwc(x: Tensor, alpha: Tensor | None = None) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + a * mean(x^2)) in FP32 (NHWC)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=-1, keepdim=True)
        if alpha is not None:
            m2 = m2 * alpha.to(device=xf.device, dtype=torch.float32)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _details_qk_bound_norm(qkvg: Tensor, alpha: Tensor | None = None) -> Tensor:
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


def _details_pos_bound_gain(g: Tensor, hi: Tensor | None = None) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, hi) with exact f(1)=1, f'(1)=1."""
    if hi is None:
        return _GAIN_LO + _GAIN_SPAN * torch.sigmoid(
            (g - 1.0) * _GAIN_INV_SLOPE + _GAIN_BIAS
        )
    hi_f = hi.to(device=g.device, dtype=torch.float32)
    span = hi_f - _GAIN_LO
    p = (1.0 - _GAIN_LO) / span
    bias = torch.log(p / (1.0 - p))
    inv_slope = 1.0 / (span * p * (1.0 - p))
    return _GAIN_LO + span * torch.sigmoid((g - 1.0) * inv_slope + bias)


def _details_apply_smooth_q_w32(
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


class DetailsLayerNorm32(nn.LayerNorm):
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


class DetailsStationaryFourierPos2D(nn.Module):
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
            a = (_AMP_BOUND * torch.tanh(self.amplitude_cos.float() / _AMP_BOUND))[
                :, None, :
            ]
            b = (_AMP_BOUND * torch.tanh(self.amplitude_sin.float() / _AMP_BOUND))[
                :, None, :
            ]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk

    def factors_rect(
        self, wh: int | None = None, ww: int | None = None
    ) -> tuple[Tensor, Tensor]:
        gh = self.wh if wh is None else wh
        gw = self.ww if ww is None else ww
        dev = self.frequency.device
        gy = torch.arange(gh, device=dev, dtype=torch.float32) - (gh - 1) * 0.5
        gx = torch.arange(gw, device=dev, dtype=torch.float32) - (gw - 1) * 0.5
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        coords = torch.stack((yy, xx), dim=-1).reshape(-1, 2)
        return self._eval(coords, coords)


class DetailsSpatialGatedFFN(nn.Module):
    """Spatial-gated feed-forward network with FP32 inner gate normalization and DW3x3."""

    def __init__(self, dim: int = 128, ffn_dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.fc1 = nn.Linear(dim, 2 * ffn_dim)
        self.norm_g = DetailsLayerNorm32(ffn_dim)
        self.dw = nn.Conv2d(ffn_dim, ffn_dim, 3, padding=1, groups=ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        a, g = F.gelu(self.fc1(x)).split((self.ffn_dim, self.ffn_dim), dim=-1)
        gn = self.norm_g(g).permute(0, 3, 1, 2)
        g = self.dw(gn).permute(0, 2, 3, 1)
        return self.fc2(a * g)


class DetailsBifocalBlock(nn.Module):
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
            raise ValueError(
                f"Unsupported DetailsBifocalBlock geometry dim={dim}, n_near={n_near}"
            )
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
        self.wn_span = float(_LEGACY_GAIN_SPAN)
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

        self.norm1 = DetailsLayerNorm32(dim)
        self.qkvg = nn.Linear(dim, 448)
        self.wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(320))
        self.proj = nn.Linear(dim, dim)

        self.near_pos = DetailsStationaryFourierPos2D(
            n_near, 8, 8, rank=8, content=24, init_low_amp=0.42
        )
        if self.n_far > 0:
            self.far_pos: DetailsStationaryFourierPos2D | None = DetailsStationaryFourierPos2D(
                self.n_far,
                far_window,
                far_window,
                rank=8,
                content=24,
                init_low_amp=0.08,
            )
        else:
            self.far_pos = None

        self.norm2 = DetailsLayerNorm32(dim)
        self.ffn = DetailsSpatialGatedFFN(dim, ffn_dim)

    def effective_wn_gain(self) -> Tensor | None:
        if self.wn_gain is None:
            return None
        g = self.wn_gain.float()
        if self.bounded_wn:
            if self.pos_bound:
                return _details_pos_bound_gain(g, getattr(self, "_bridge_wn_hi", None))
            span = float(self.wn_span)
            return 1.0 + span * torch.tanh((g - 1.0) / span)
        wn_scale = float(getattr(self, "wn_scale", 1.0))
        return g * wn_scale if wn_scale != 1.0 else g

    def _normalized_weight(self) -> Tensor:
        w = self.qkvg.weight
        wf = w.float()
        g = self.effective_wn_gain()
        assert g is not None
        w_qk = wf[:192] * (
            g[:192] / torch.linalg.vector_norm(wf[:192], dim=1).clamp_min(1e-6)
        ).unsqueeze(1)
        w_gate = wf[320:448] * (
            g[192:320]
            / torch.linalg.vector_norm(wf[320:448], dim=1).clamp_min(1e-6)
        ).unsqueeze(1)
        return torch.cat((w_qk, wf[192:320], w_gate), dim=0).to(w.dtype)

    def _project_qkvg(self, y: Tensor) -> Tensor:
        if self.wn_gain is None:
            qkvg = self.qkvg(y)
        else:
            qkvg = F.linear(y, self._normalized_weight(), self.qkvg.bias)
        return (
            _details_qk_bound_norm(qkvg, getattr(self, "_bridge_qk_a", None))
            if self.qk_norm
            else qkvg
        )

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

    def _attend_near(
        self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int
    ) -> Tensor:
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

        q_w = (
            q_c.view(bsz, nh, 8, nw, 8, nn_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nn_h, 64, 24)
        )
        k_w = (
            k_c.view(bsz, nh, 8, nw, 8, nn_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nn_h, 64, 24)
        )
        v_w = (
            v.view(bsz, nh, 8, nw, 8, nn_h, 32)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nn_h, 64, 32)
        )

        pq, pk = self.near_pos.factors_rect(8, 8)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = (
            out.view(bsz, nh, nw, nn_h, 8, 8, 32)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(bsz, hp, wp, nn_h * 32)
        )
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def _attend_far(
        self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int
    ) -> Tensor:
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

        q_w = (
            q_c.view(bsz, nh, 32, nw, 32, nf_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nf_h, 1024, 24)
        )
        k_w = (
            k_c.view(bsz, nh, 32, nw, 32, nf_h, 24)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nf_h, 1024, 24)
        )
        v_w = (
            v.view(bsz, nh, 32, nw, 32, nf_h, 32)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(nwin, nf_h, 1024, 32)
        )

        assert self.far_pos is not None
        pq, pk = self.far_pos.factors_rect(32, 32)
        pq = pq.to(q_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        pk = pk.to(k_w.dtype).unsqueeze(0).expand(nwin, -1, -1, -1)
        out = self.attention(
            torch.cat((q_w, pq), dim=-1), torch.cat((k_w, pk), dim=-1), v_w
        )
        out = (
            out.view(bsz, nh, nw, nf_h, 32, 32, 32)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(bsz, hp, wp, nf_h * 32)
        )
        if pt or pb or pl or pr:
            out = out[:, pt : pt + h, pl : pl + w, :]
        return out

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[1], x.shape[2]
        y = self.norm1(x)
        qkvg = self._project_qkvg(y)
        if self.smooth_q_gate is not None and self.smooth_q_far_head is not None:
            qkvg = _details_apply_smooth_q_w32(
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


def _details_fourier_local_and_axis(
    far_pos: DetailsStationaryFourierPos2D, max_th: int, max_tw: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute intra-tile Fourier factors and per-axis tile-displacement rotation tables."""
    dev = far_pos.frequency.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        freq = far_pos.frequency.float()
        amp_bound = float(_AMP_BOUND)
        a_raw = far_pos.amplitude_cos.float()
        b_raw = far_pos.amplitude_sin.float()
        if isinstance(far_pos, DetailsGainFarFourierPos2D):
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

        dy_vals = (
            torch.arange(-(max_th - 1), max_th, device=dev, dtype=torch.float32) * 16.0
        )
        dx_vals = (
            torch.arange(-(max_tw - 1), max_tw, device=dev, dtype=torch.float32) * 16.0
        )
        phy = dy_vals[None, :, None] * freq[:, None, :, 0]
        phx = dx_vals[None, :, None] * freq[:, None, :, 1]
        return pq_loc, pk_loc, phy.cos(), phy.sin(), phx.cos(), phx.sin()


def _details_get_seed_offsets(dev: torch.device) -> Tensor:
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    t = _SEED_OFFSETS_CACHE.get(dev)
    if t is None:
        t = torch.tensor(_SEED_OFFSETS, device=dev, dtype=torch.long)
        _SEED_OFFSETS_CACHE[dev] = t
    return t


@torch.no_grad()
def _details_route_seed_tiles(
    dq: Tensor, dk: Tensor, th: int, tw: int, *, exact_ties: bool = False
) -> Tensor:
    bsz, nf, nt, _ = dq.shape
    dev = dq.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).unsqueeze(-1)
    qx = (q_idx % tw).unsqueeze(-1)
    offs = _details_get_seed_offsets(dev)
    cy = qy + offs[:, 0].unsqueeze(0)
    cx = qx + offs[:, 1].unsqueeze(0)
    in_bounds = (cy >= 0) & (cy < th) & (cx >= 0) & (cx < tw)
    cids = torch.where(
        in_bounds, cy * tw + cx, cy.clamp(0, th - 1) * tw + cx.clamp(0, tw - 1)
    )
    cand_ids = cids.view(1, 1, nt, 16).expand(bsz, nf, nt, 16)
    return _select_top3_lex(
        dq, dk, cand_ids, tw, _SEED_LOC_LAMBDA, exact_ties=exact_ties
    )


def _details_attend_far_iet(
    blk: DetailsBifocalBlock,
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

    q_t = (
        q_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    k_t = (
        k_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    v_t = (
        v.view(bsz, th, 16, tw, 16, nf, 32)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 32)
    )

    if role == "reuse":
        assert reuse_ids is not None
        tile_ids = reuse_ids
    else:
        dq, dk = _pool_tile_descriptors(q_t, k_t)
        if role == "seed":
            tile_ids = _details_route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        elif role == "explore":
            assert seed_state is not None
            tile_ids = _route_explore_tiles(
                dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training
            )
        else:
            raise ValueError(f"Unknown Flash-IET role: {role}")

    bn = bsz * nf
    flat_ids = tile_ids.reshape(bn, nt * 4)
    k_sel = torch.gather(
        k_t.reshape(bn, nt, 256 * 24),
        1,
        flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24),
    ).reshape(bsz, nf, nt, 4, 256, 24)
    v_sel = torch.gather(
        v_t.reshape(bn, nt, 256 * 32),
        1,
        flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 32),
    ).reshape(bsz, nf, nt, 4, 256, 32)

    assert blk.far_pos is not None
    pq_loc, pk_loc, cy, sy, cx, sx = _details_fourier_local_and_axis(blk.far_pos, th, tw)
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
        with (
            torch.autocast(device_type=q_full.device.type, enabled=False)
            if stable
            else nullcontext()
        ):
            keys = k_full.squeeze(1)
            if stable:
                # Use one offset across all four donors to preserve their relative scores.
                keys = keys.float()
                keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(
                q_full.squeeze(1), keys.view(bn * nt, 4, 256, 32), blk.scale
            ).reshape(bsz, nf, nt, 4)
        out_seed_state = (tile_ids, masses)

    out = (
        out.view(bsz, nf, th, tw, 16, 16, 32)
        .permute(0, 2, 4, 3, 5, 1, 6)
        .reshape(bsz, hp, wp, nf * 32)
    )
    if pt or pb or pl or pr:
        out = out[:, pt : pt + h, pl : pl + w, :]
    return out, out_seed_state, tile_ids


def _details_run_iet_block(
    blk: DetailsBifocalBlock,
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
    o_far, out_seed_state, out_ids = _details_attend_far_iet(
        blk, q_f, k_f, v_f, h, w, role=role, seed_state=seed_state, reuse_ids=reuse_ids
    )
    z = x + blk.proj(torch.cat((o_near, o_far), dim=-1) * torch.sigmoid(gate))
    return z + blk.ffn(blk.norm2(z)), out_seed_state, out_ids


def _details_run_iet_block_reuse_only(blk: DetailsBifocalBlock, x: Tensor, tile_ids: Tensor) -> Tensor:
    out, _, _ = _details_run_iet_block(blk, x, "reuse", None, tile_ids)
    return out


@torch.no_grad()
def _details_route_iet_no_grad(
    blk: DetailsBifocalBlock,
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

    q_t = (
        q_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    k_t = (
        k_c.view(bsz, th, 16, tw, 16, nf, 24)
        .permute(0, 5, 1, 3, 2, 4, 6)
        .reshape(bsz, nf, nt, 256, 24)
    )
    dq, dk = _pool_tile_descriptors(q_t, k_t)

    if role == "seed":
        tile_ids = _details_route_seed_tiles(dq, dk, th, tw, exact_ties=blk.training)
        bn = bsz * nf
        flat_ids = tile_ids.reshape(bn, nt * 4)
        k_sel = torch.gather(
            k_t.reshape(bn, nt, 256 * 24),
            1,
            flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24),
        ).reshape(bsz, nf, nt, 4, 256, 24)
        assert blk.far_pos is not None
        pq_loc, pk_loc, cy, sy, cx, sx = _details_fourier_local_and_axis(blk.far_pos, th, tw)
        pq_exp = pq_loc.to(q_t.dtype).view(1, nf, 1, 256, 8).expand(bsz, nf, nt, 256, 8)
        pk_rot = _rotate_pk_tiles(pk_loc, cy, sy, cx, sx, tile_ids, th, tw).to(
            k_sel.dtype
        )
        q_full = torch.cat((q_t, pq_exp), dim=-1).reshape(bn * nt, 256, 32)
        k_full = torch.cat((k_sel, pk_rot), dim=-1).reshape(bn * nt, 1024, 32)
        with torch.autocast(device_type=q_full.device.type, enabled=False):
            keys = k_full.float()
            keys = keys - keys.mean(dim=1, keepdim=True)
            masses = _compute_tile_masses(
                q_full.float(), keys.view(bn * nt, 4, 256, 32), blk.scale
            ).reshape(bsz, nf, nt, 4)
        return (tile_ids, masses), tile_ids
    if role == "explore":
        assert seed_state is not None
        tile_ids = _route_explore_tiles(
            dq, dk, seed_state[0], seed_state[1], tw, exact_ties=blk.training
        )
        return seed_state, tile_ids
    raise ValueError(f"Unknown Flash-IET role: {role}")


def _details_run_iet_block_ckpt(
    blk: DetailsBifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    if role == "reuse":
        assert reuse_ids is not None
        return (
            _run_selective_ckpt(partial(_details_run_iet_block_reuse_only, blk), x, reuse_ids),
            seed_state,
            reuse_ids,
        )
    out_seed_state, tile_ids = _details_route_iet_no_grad(blk, x, role, seed_state)
    out = _run_selective_ckpt(partial(_details_run_iet_block_reuse_only, blk), x, tile_ids)
    return out, out_seed_state, tile_ids


class DetailsGroup(nn.Module):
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
        blocks: list[DetailsBifocalBlock] = []
        for idx, (n_near, near_shift, far_shift) in enumerate(block_specs):
            far_window = 64 if idx in self.iet_roles else 32
            blocks.append(
                DetailsBifocalBlock(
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
        self.mid_conv: nn.Conv2d | None = (
            nn.Conv2d(dim, dim, 3, padding=1) if mid_conv else None
        )
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(
        self,
        x: Tensor,
        use_check: bool = False,
        *,
        fp32_blocks: frozenset[int] = frozenset(),
        fp32_conv: bool = False,
        lowp_dtype: torch.dtype | None = None,
        local: nn.ModuleList | None = None,
        local_start: int = 0,
    ) -> Tensor:
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        reads = []
        for i, blk in enumerate(self.blocks):
            block_input = x
            role = self.iet_roles.get(i, "std")
            if i in fp32_blocks:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    xf = x.float()
                    if role != "std" and isinstance(blk, DetailsBifocalBlock):
                        if use_check:
                            x, seed_state, cur_ids = _details_run_iet_block_ckpt(
                                blk, xf, role, seed_state, reuse_ids
                            )
                        else:
                            x, seed_state, cur_ids = _details_run_iet_block(
                                blk, xf, role, seed_state, reuse_ids
                            )
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        x = _run_selective_ckpt(blk, xf) if use_check else blk(xf)
            else:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                if role != "std" and isinstance(blk, DetailsBifocalBlock):
                    if use_check:
                        x, seed_state, cur_ids = _details_run_iet_block_ckpt(
                            blk, x, role, seed_state, reuse_ids
                        )
                    else:
                        x, seed_state, cur_ids = _details_run_iet_block(
                            blk, x, role, seed_state, reuse_ids
                        )
                    if role in ("seed", "explore"):
                        reuse_ids = cur_ids
                else:
                    x = _run_selective_ckpt(blk, x) if use_check else blk(x)
            if local is not None and i in (0, 2, 4):
                branch = local[local_start + i // 2]
                if i in fp32_blocks:
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        detail = branch(block_input.float())
                else:
                    detail = branch(block_input)
                x = x + detail.to(x.dtype)
            reads.append(x)
            if self.mid_conv is not None and i + 1 == self.mid_idx:
                if lowp_dtype is not None and x.dtype != lowp_dtype:
                    x = x.to(lowp_dtype)
                xc = (
                    _details_rms_cond_nhwc(x, getattr(self, "_bridge_rms_a_mid", None))
                    if self.rms_cond
                    else x
                )
                x = x + self.mid_conv(xc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        if fp32_conv:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                return self.six(
                    [tap.float() for tap in reads],
                    x.float(),
                    use_check=use_check,
                )
        if lowp_dtype is not None:
            x = x.to(lowp_dtype)
            reads = [tap.to(lowp_dtype) for tap in reads]
        return self.six(reads, x, use_check=use_check)


class DetailsPhaseCrossing(nn.Module):
    """Project (0,0) trunk features onto the (1,1) auxiliary grid and apply a 3x3 update."""

    def __init__(self, dim: int = 128, rms_cond: bool = False) -> None:
        super().__init__()
        self.rms_cond = bool(rms_cond)
        self.norm_x = DetailsLayerNorm32(dim)
        self.proj_x = nn.Linear(dim, dim)
        self.conv_s = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, s: Tensor, x_primary: Tensor) -> Tensor:
        j_nchw = self.proj_x(self.norm_x(x_primary)).permute(0, 3, 1, 2)
        j_lr = F.pixel_shuffle(j_nchw, 2)
        j_11 = _pack_origin11_nchw(j_lr).permute(0, 2, 3, 1)
        b_s = s + j_11
        g_s = F.gelu(b_s)
        if self.rms_cond:
            g_s = _details_rms_cond_nhwc(g_s, getattr(self, "_bridge_rms_a", None))
        return b_s + self.conv_s(g_s.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class DetailsRegionalFlashATD(nn.Module):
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
        self.gate_bound: float | None = (
            None if gate_bound is None else float(gate_bound)
        )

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
        if (
            self.gate_gain != 1.0
            or self.gate_bound is not None
            or bridge_gb is not None
        ):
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

            x_t = (
                xf.view(bsz, th, 32, tw, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, th, tw, 1024, c)
            )
            xh_t = (
                x_hat.view(bsz, th, 32, tw, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, th, tw, 1024, c)
            )

            cos_sim = torch.matmul(xh_t, dk_hat.t())
            w_pool = torch.exp(s_pool * (cos_sim - 1.0))
            num = torch.matmul(w_pool.transpose(-1, -2), x_t)
            den = w_pool.sum(dim=-2)

            num_2d = num.reshape(bsz, th, tw, self.n_slots * c).permute(0, 3, 1, 2)
            den_2d = den.permute(0, 3, 1, 2)
            num_reg = F.avg_pool2d(
                num_2d, kernel_size=3, stride=1, padding=1, divisor_override=1
            )
            den_reg = F.avg_pool2d(
                den_2d, kernel_size=3, stride=1, padding=1, divisor_override=1
            )
            num_reg = num_reg.permute(0, 2, 3, 1).reshape(bsz, th, tw, self.n_slots, c)
            den_reg = den_reg.permute(0, 2, 3, 1).unsqueeze(-1)
            atoms = num_reg / den_reg.clamp_min(1e-6) + dv.view(
                1, 1, 1, self.n_slots, c
            )

            w_read = torch.exp(s_read * (cos_sim - 1.0))
            w_read = w_read / w_read.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            y = x_t + torch.matmul(w_read, atoms) * g_eff.view(1, 1, 1, 1, c)
            y = (
                y.view(bsz, th, tw, 32, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz, hp, wp, c)
            )
            if pb or pr:
                y = y[:, :h, :w, :]
        return y.to(x.dtype)


class DetailsSideTappedPhaseHead(nn.Module):
    """Sub-pixel detail head combining dual-origin side taps and exit-tower features.

    Partitions the 48 hidden channels into three algebraically foldable branches:
      - 32 luma Haar AC channels with learned 3x3 depthwise gate
      - 8 binomial-smoothed zero-luma chroma DC channels with binomial-smoothed gate
      - 8 smooth-gated zero-luma chroma Haar AC channels with binomial-smoothed gate
    All three branches fold algebraically into one (48, 1, 3, 3) gate and one
    (12, 48, 3, 3) output conv at export. Also supports legacy unsplit checkpoints.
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
        self.side_tap = nn.Conv2d(dim, 64, 3, padding=1)
        self.in_conv = nn.Conv2d(tail_mid_ch + stem_ch + 16, 2 * hid, 3, padding=1)
        self.gate_norm = DetailsLayerNorm32(hid)
        if self.split_chroma:
            if hid != 48:
                raise ValueError(
                    f"split_chroma DetailsSideTappedPhaseHead expects hid=48, got {hid}"
                )
            self.gate_dw_luma = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.gate_smooth_scale = nn.Parameter(torch.ones(16))
            self.gate_smooth_bias = nn.Parameter(torch.zeros(16))
            self.out_y = nn.Conv2d(32, 3, 3, padding=1)
            self.out_cdc = nn.Conv2d(8, 2, 1, bias=True)
            self.out_cac = nn.Conv2d(8, 6, 3, padding=1)
            binom = torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
            ) * (1.0 / 16.0)
            haar_inv = (
                torch.tensor(
                    [
                        [1.0, 1.0, 1.0],
                        [-1.0, 1.0, -1.0],
                        [1.0, -1.0, -1.0],
                        [-1.0, -1.0, 1.0],
                    ],
                    dtype=torch.float32,
                )
                * 0.5
            )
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
        return F.pixel_shuffle(self.side_tap(x_bhwc.permute(0, 3, 1, 2)), 2)

    def tap_origin11_fill(self, s_bhwc: Tensor, p0_lr: Tensor) -> Tensor:
        return _unpack_origin11_fill(self.side_tap(s_bhwc.permute(0, 3, 1, 2)), p0_lr)

    def effective_gate_dw(self) -> tuple[Tensor, Tensor]:
        if not self.split_chroma:
            g = float(getattr(self.gate_dw, "dw_gain", 1.0))
            w = self.gate_dw.weight * g if g != 1.0 else self.gate_dw.weight
            assert self.gate_dw.bias is not None
            return w, self.gate_dw.bias
        g = float(getattr(self.gate_dw_luma, "dw_gain", 1.0))
        w_luma = (
            self.gate_dw_luma.weight.float() * g
            if g != 1.0
            else self.gate_dw_luma.weight.float()
        )
        w_smooth = self.gate_smooth_scale.float().view(16, 1, 1, 1) * self._binom_k.to(
            device=self.gate_smooth_scale.device, dtype=torch.float32
        )
        assert self.gate_dw_luma.bias is not None
        w_dw = torch.cat((w_luma, w_smooth), dim=0)
        b_dw = torch.cat(
            (self.gate_dw_luma.bias.float(), self.gate_smooth_bias.float()), dim=0
        )
        res_scale = getattr(self, "_bridge_res_scale", None)
        if res_scale is not None:
            rs = res_scale.to(device=w_dw.device, dtype=torch.float32)
            w_dw = w_dw + rs * self._bridge_dw_w.to(
                device=w_dw.device, dtype=torch.float32
            )
            b_dw = b_dw + rs * self._bridge_dw_b.to(
                device=b_dw.device, dtype=torch.float32
            )
        return w_dw, b_dw

    def effective_haar_out(self) -> tuple[Tensor, Tensor]:
        if not self.split_chroma:
            w9 = self.out_conv.weight.float().view(3, 3, self.hid, 3, 3)
            assert self.out_conv.bias is not None
            b9 = self.out_conv.bias.float().view(3, 3)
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
            w_y_rgb = (
                torch.einsum("pb,bikj->pikj", h_inv, wy)
                .unsqueeze(0)
                .expand(3, 4, 32, 3, 3)
            )
            b_y_rgb = (h_inv @ by).unsqueeze(0).expand(3, 4)

            wdc = self.out_cdc.weight.float() * k_bin
            assert self.out_cdc.bias is not None
            bdc = self.out_cdc.bias.float()
            w_cdc_rgb = (
                torch.einsum("cj,jikx->cikx", b_mat, wdc)
                .unsqueeze(1)
                .expand(3, 4, 8, 3, 3)
            )
            b_cdc_rgb = (b_mat @ bdc).unsqueeze(1).expand(3, 4)

            wac = self.out_cac.weight.float().view(2, 3, 8, 3, 3)
            assert self.out_cac.bias is not None
            bac = self.out_cac.bias.float().view(2, 3)
            w_cac_rgb = torch.einsum("cj,pb,jbikx->cpikx", b_mat, h_inv, wac)
            b_cac_rgb = torch.einsum("cj,pb,jb->cp", b_mat, h_inv, bac)

            w12 = torch.cat((w_y_rgb, w_cdc_rgb, w_cac_rgb), dim=2).reshape(
                12, 48, 3, 3
            )
            b12 = (b_y_rgb + b_cdc_rgb + b_cac_rgb).reshape(12)
            res_scale = getattr(self, "_bridge_res_scale", None)
            if res_scale is not None:
                rs = res_scale.to(device=w12.device, dtype=torch.float32)
                w12 = w12 + rs * self._bridge_out_w.to(
                    device=w12.device, dtype=torch.float32
                )
                b12 = b12 + rs * self._bridge_out_b.to(
                    device=b12.device, dtype=torch.float32
                )
        return w12, b12

    def forward(self, t_act: Tensor, f_stem: Tensor, p_lr: Tensor) -> Tensor:
        ab = self.in_conv(torch.cat((t_act, f_stem, p_lr), dim=1))
        a, b = ab.split((self.hid, self.hid), dim=1)
        b_ln = self.gate_norm(b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if not self.split_chroma:
            v = F.gelu(a) * torch.sigmoid(self.gate_dw(b_ln))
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
            F.conv2d(
                b_ln,
                w_dw.to(b_ln.dtype),
                b_dw.to(b_ln.dtype),
                padding=1,
                groups=self.hid,
            )
        )
        w12, b12 = self.effective_haar_out()
        return F.conv2d(v, w12.to(v.dtype), b12.to(v.dtype), padding=1)


class GainLinear(nn.Linear):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight * self.w_gain, self.bias)


class GainLayerNorm32(DetailsLayerNorm32):
    w_gain: float = _SLOW_GAIN

    def forward(self, x: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(
                x.float(),
                self.normalized_shape,
                (self.weight.float() * self.w_gain)
                if self.weight is not None
                else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )
        return y.to(x.dtype)


class GainBifocalBlock(DetailsBifocalBlock):
    wn_scale: float = _SLOW_GAIN


class DetailsGainFarFourierPos2D(DetailsStationaryFourierPos2D):
    amp_gain: float = _SLOW_GAIN

    def _eval(self, q_coords: Tensor, k_coords: Tensor) -> tuple[Tensor, Tensor]:
        device = self.frequency.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            freq = self.frequency.float()
            a = (
                _AMP_BOUND
                * torch.tanh((self.amplitude_cos.float() * self.amp_gain) / _AMP_BOUND)
            )[:, None, :]
            b = (
                _AMP_BOUND
                * torch.tanh((self.amplitude_sin.float() * self.amp_gain) / _AMP_BOUND)
            )[:, None, :]
            qc = q_coords.to(device=device, dtype=torch.float32)
            pq_ph = torch.einsum("nd,hcd->hnc", qc, freq)
            cq, sq = pq_ph.cos(), pq_ph.sin()
            sc = math.sqrt(self.content)
            pq = torch.cat((a * cq + b * sq, a * sq - b * cq), dim=-1) * sc

            kc = k_coords.to(device=device, dtype=torch.float32)
            pk_ph = torch.einsum("nd,hcd->hnc", kc, freq)
            pk = torch.cat((pk_ph.cos(), pk_ph.sin()), dim=-1)
        return pq, pk


def _apply_slow_gains(
    model: nn.Module, gain: float = _SLOW_GAIN, *, scale_weights: bool = True
) -> dict[str, int]:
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
        if isinstance(mod, DetailsBifocalBlock) and not isinstance(mod, GainBifocalBlock):
            if mod.wn_gain is not None:
                if scale_weights:
                    with torch.no_grad():
                        mod.wn_gain.data.div_(gain)
                mod.__class__ = GainBifocalBlock
                mod.wn_scale = float(gain)
                counts["wn_gain"] += 1
            if mod.far_pos is not None and not isinstance(
                mod.far_pos, DetailsGainFarFourierPos2D
            ):
                if scale_weights:
                    with torch.no_grad():
                        mod.far_pos.amplitude_cos.data.div_(gain)
                        mod.far_pos.amplitude_sin.data.div_(gain)
                mod.far_pos.__class__ = DetailsGainFarFourierPos2D
                mod.far_pos.amp_gain = float(gain)
                counts["far_pos_amp"] += 1
        elif (
            isinstance(mod, DetailsLayerNorm32)
            and not isinstance(mod, GainLayerNorm32)
            and mod.weight is not None
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLayerNorm32
            mod.w_gain = float(gain)
            counts["ln_weight"] += 1
        elif (
            leaf in ("stem_full", "tail_mix")
            and isinstance(mod, nn.Conv2d)
            and not isinstance(mod, GainConv2d)
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainConv2d
            mod.w_gain = float(gain)
            counts["boundary"] += 1
        elif (
            leaf == "chart_e"
            and isinstance(mod, nn.Linear)
            and not isinstance(mod, GainLinear)
        ):
            if scale_weights:
                with torch.no_grad():
                    mod.weight.data.div_(gain)
            mod.__class__ = GainLinear
            mod.w_gain = float(gain)
            counts["boundary"] += 1
    return counts


class _EDBBSeqConv3x3(nn.Module):
    """Sequential 1x1 -> 3x3 branch used by EDBB."""

    def __init__(
        self,
        seq_type: str,
        dim: int,
        depth_multiplier: float = 1.0,
   ) -> None:
        super().__init__()
        self.seq_type = seq_type
        self.dim = dim

        if seq_type == "conv1x1-conv3x3":
            self.mid_dim = int(dim * depth_multiplier)
            conv0 = nn.Conv2d(dim, self.mid_dim, 1, bias=True)
            self.k0 = conv0.weight
            self.b0 = conv0.bias
            conv1 = nn.Conv2d(self.mid_dim, dim, 3, bias=True)
            self.k1 = conv1.weight
            self.b1 = conv1.bias
        elif seq_type in ("conv1x1-sobelx", "conv1x1-sobely", "conv1x1-laplacian"):
            conv0 = nn.Conv2d(dim, dim, 1, bias=True)
            self.k0 = conv0.weight
            self.b0 = conv0.bias
            self.scale = nn.Parameter(torch.randn(dim, 1, 1, 1) * 1e-3)
            self.bias = nn.Parameter(torch.randn(dim) * 1e-3)

            mask = torch.zeros(dim, 1, 3, 3)
            if seq_type == "conv1x1-sobelx":
                kernel = torch.tensor(
                    [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                    dtype=torch.float32,
               )
            elif seq_type == "conv1x1-sobely":
                kernel = torch.tensor(
                    [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
                    dtype=torch.float32,
               )
            else:
                kernel = torch.tensor(
                    [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                    dtype=torch.float32,
               )
            for i in range(dim):
                mask[i, 0] = kernel
            self.register_buffer("mask", mask)
        else:
            raise ValueError(f"Unsupported seq_type: {seq_type}")


class EDBBConvBlock(nn.Module):
    """Edge-Enhanced Diverse Branch Block."""

    def __init__(
        self,
        dim: int,
        depth_multiplier: float = 1.0,
   ) -> None:
        super().__init__()
        self.dim = dim
        self.use_train_reparam = True

        self.conv3x3 = nn.Conv2d(dim, dim, 3, 1, 1, bias=True)
        self.conv1x1 = nn.Conv2d(dim, dim, 1, 1, 0, bias=True)
        self.conv1x1_3x3 = _EDBBSeqConv3x3("conv1x1-conv3x3", dim, depth_multiplier)
        self.conv1x1_sbx = _EDBBSeqConv3x3("conv1x1-sobelx", dim)
        self.conv1x1_sby = _EDBBSeqConv3x3("conv1x1-sobely", dim)
        self.conv1x1_lpl = _EDBBSeqConv3x3("conv1x1-laplacian", dim)

        # Keep this three-dimensional so ``model.to(memory_format=...)`` does
        # not rewrite its strides.  The view below then matches the contiguous
        # identity tensor formerly created inside every training forward.
        identity_weight = torch.zeros(dim, dim, 9)
        channel_index = torch.arange(dim)
        identity_weight[channel_index, channel_index, 4] = 1.0
        self.register_buffer(
            "identity_weight",
            identity_weight,
            persistent=False,
       )
        for branch in (self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl):
            # The derivative stencils have zero sum, including at bias-padded edges.
            del branch.b0
            branch.register_buffer("b0", torch.zeros(dim), persistent=False)
        self._is_folded = False
        self._folded_conv = None

    def _seq3x3_rep_params_vectorized(self) -> tuple[torch.Tensor, torch.Tensor]:
        branch = self.conv1x1_3x3
        k0 = branch.k0.squeeze(-1).squeeze(-1)
        k1 = branch.k1
        rep_kernel = torch.einsum("omxy,mi->oixy", k1, k0)
        rep_bias = torch.einsum("omxy,m->o", k1, branch.b0) + branch.b1
        return rep_kernel, rep_bias

    @staticmethod
    def _edge_rep_params_vectorized(branch: _EDBBSeqConv3x3) -> tuple[torch.Tensor, torch.Tensor]:
        edge_kernel = branch.scale * branch.mask.to(
            device=branch.scale.device,
            dtype=branch.scale.dtype,
       )
        rep_kernel = branch.k0 * edge_kernel
        rep_bias = branch.bias
        return rep_kernel, rep_bias


class PixelAttention(nn.Module):
    """Pixel Attention for enhanced upsampling.

    Generates per-pixel attention weights to refine features
    before PixelShuffle.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.pa_conv = nn.Conv2d(dim, dim, 1, 1, 0, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.sigmoid(self.pa_conv(x))
        return x * attn


class _EDBBDenseBranch(nn.Module):
    """Independent gain-2 1x1 -> 3x3 -> 1x1 factors, never applied to images."""

    def __init__(self, ci: int, co: int, *, bias: bool, factory: dict) -> None:
        super().__init__()
        self.expand = nn.Conv2d(ci, 2 * ci, 1, bias=bias, **factory)
        self.spatial = nn.Conv2d(2 * ci, 2 * co, 3, bias=bias, **factory)
        self.reduce = nn.Conv2d(2 * co, co, 1, bias=bias, **factory)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        expand = self.expand.weight[:, :, 0, 0].to(dtype)
        spatial = self.spatial.weight.to(dtype)
        reduce = self.reduce.weight[:, :, 0, 0].to(dtype)
        projected_spatial = torch.einsum("om,mixy->oixy", reduce, spatial)
        kernel = torch.einsum("omxy,mi->oixy", projected_spatial, expand)

        bias = None
        if self.expand.bias is not None:
            spatial_bias = torch.matmul(
                spatial.sum((-2, -1)), self.expand.bias.to(dtype)

            ) + self.spatial.bias.to(dtype)
            bias = torch.matmul(reduce, spatial_bias) + self.reduce.bias.to(dtype)
        return kernel, bias


class _EDBBPointwiseBranch(nn.Module):
    """Gain-2 pointwise factors; their effective kernel remains 1x1."""

    def __init__(self, ci: int, co: int, *, bias: bool, factory: dict) -> None:
        super().__init__()
        self.expand = nn.Conv2d(ci, 2 * ci, 1, bias=bias, **factory)
        self.reduce = nn.Conv2d(2 * ci, co, 1, bias=bias, **factory)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        reduce = self.reduce.weight[:, :, 0, 0].to(dtype)
        kernel = torch.matmul(
            reduce, self.expand.weight[:, :, 0, 0].to(dtype)
       )[:, :, None, None]
        bias = None
        if self.expand.bias is not None:
            bias = torch.matmul(reduce, self.expand.bias.to(dtype)) + self.reduce.bias.to(dtype)
        return kernel, bias


class _EDBBEdgeBranch(nn.Module):
    """Expanded pointwise -> scaled depthwise edge filter -> output projection."""

    def __init__(
        self, ci: int, co: int, mask: Tensor, *, bias: bool, factory: dict
   ) -> None:
        super().__init__()
        # A projection bias cancels against the zero-sum bias-padded filter.
        self.project = nn.Conv2d(ci, 2 * co, 1, bias=False, **factory)
        self.scale = nn.Parameter(torch.zeros(2 * co, 1, 1, 1, **factory))
        self.bias = nn.Parameter(torch.zeros(2 * co, **factory)) if bias else None
        self.reduce = nn.Conv2d(2 * co, co, 1, bias=bias, **factory)
        self.register_buffer("mask", mask.reshape(1, 1, 3, 3), persistent=False)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        reduce = self.reduce.weight[:, :, 0, 0].to(dtype)
        channels = self.project.weight.to(dtype) * self.scale.to(dtype)
        mask = self.mask.to(dtype)
        kernel = torch.einsum("om,mixy->oixy", reduce, channels * mask)
        bias = None
        if self.bias is not None:
            bias = torch.matmul(reduce, self.bias.to(dtype)) + self.reduce.bias.to(dtype)
        return kernel, bias


class EDBBReparamConv3x3(nn.Module):
    """Compose dense, pointwise, edge and identity branches into one 3x3 kernel.

    Both training and evaluation compose parameters before convolution; expanded
    intermediate image features are not materialized. Composition uses FP32
    (FP64 for double parameters), then casts back before convolution. Branch
    initialization exactly embeds the supplied convolution. folded() produces
    a static deployment convolution without changing the training instance.
    """

    _validation_kernel: tuple[Tensor, Tensor | None] | None = None
    _training_kernel: tuple[Tensor, Tensor | None] | None = None

    def __init__(self, original: nn.Conv2d) -> None:
        super().__init__()
        if not (
            original.kernel_size == (3, 3)
            and original.stride == original.dilation == (1, 1)
            and original.padding == (1, 1)
            and original.groups == 1
            and original.padding_mode == "zeros"
       ):
            raise ValueError("EDBB reparameterization requires a dense stride-1 3x3")
        ci, co = original.in_channels, original.out_channels
        self.in_channels, self.out_channels = ci, co
        self.gain = 2
        bias = original.bias is not None
        factory = {"device": original.weight.device, "dtype": original.weight.dtype}
        # The two dense paths have identical topology but independent factors.
        self.direct = _EDBBDenseBranch(ci, co, bias=bias, factory=factory)
        self.sequential = _EDBBDenseBranch(ci, co, bias=bias, factory=factory)
        self.pointwise = _EDBBPointwiseBranch(ci, co, bias=bias, factory=factory)
        masks = (
            ((1, 0, -1), (2, 0, -2), (1, 0, -1)),
            ((1, 2, 1), (0, 0, 0), (-1, -2, -1)),
            ((0, 1, 0), (1, -4, 1), (0, 1, 0)),
       )
        self.edges = nn.ModuleList(
            _EDBBEdgeBranch(
                ci, co, torch.tensor(mask, **factory), bias=bias, factory=factory
           )
            for mask in masks
       )
        # Three dimensions keep channels_last conversion from rewriting strides.
        identity = torch.zeros(co, ci, 1, **factory)
        if ci == co:
            identity[:, :, 0].copy_(torch.eye(ci, **factory))
        self.register_buffer("identity_weight", identity, persistent=False)
        with torch.no_grad():
            # An exact identity route carries the original dense kernel. Other
            # factors stay random where their zero readout initially gates them:
            # this avoids tying duplicated channels or a permanently dead pair.
            self.direct.expand.weight[:ci, :, 0, 0].copy_(torch.eye(ci, **factory))
            self.direct.spatial.weight[:co].zero_()
            self.direct.spatial.weight[:co, :ci].copy_(original.weight)
            self.direct.reduce.weight.zero_()
            self.direct.reduce.weight[:, :co, 0, 0].copy_(torch.eye(co, **factory))
            # The independent sequential branch and edge branches start at zero.
            self.sequential.spatial.weight.zero_()
            # Cancel identity through an exact pointwise route, adding these
            # terms before the dense kernel to preserve exactly-zero readouts.
            self.pointwise.expand.weight[:ci, :, 0, 0].copy_(torch.eye(ci, **factory))
            self.pointwise.reduce.weight.zero_()
            self.pointwise.reduce.weight[:, :ci, 0, 0].copy_(-identity[:, :, 0])
            if bias:
                for module in self.modules():
                    if isinstance(module, nn.Conv2d) and module.bias is not None:
                        module.bias.zero_()
                self.direct.reduce.bias.copy_(original.bias)

    def equivalent_kernel(
        self, dtype: torch.dtype
   ) -> tuple[Tensor, Tensor | None]:
        """Compose EVERY branch using ordinary autograd, never feature maps."""
        if not self.training and self._validation_kernel is not None and self._validation_kernel[0].dtype == dtype:
            return self._validation_kernel
        kernel, bias = self.direct.equivalent_kernel(dtype)
        point, point_bias = self.pointwise.equivalent_kernel(dtype)
        point = point + self.identity_weight.to(dtype).unsqueeze(-1)
        kernel = kernel + F.pad(point, (1, 1, 1, 1))
        if bias is not None:
            bias = bias + point_bias
        for branch in (self.sequential, *self.edges):
            branch_kernel, branch_bias = branch.equivalent_kernel(dtype)
            kernel = kernel + branch_kernel
            if bias is not None:
                bias = bias + branch_bias
        return kernel, bias

    def _forward_kernel(self, dtype: torch.dtype) -> tuple[Tensor, Tensor | None]:
        if self.training and self._training_kernel is not None:
            return self._training_kernel
        return self.equivalent_kernel(dtype)

    def forward(self, x: Tensor) -> Tensor:
        parameter_dtype = self.direct.expand.weight.dtype
        fold_dtype = (
            torch.float64 if parameter_dtype == torch.float64 else torch.float32
       )
        with torch.autocast(device_type=x.device.type, enabled=False):
            weight, bias = self._forward_kernel(fold_dtype)
        return F.conv2d(
            x,
            weight.to(parameter_dtype),
            None if bias is None else bias.to(parameter_dtype),
            padding=1,
       )

    @torch.no_grad()
    def folded(self) -> nn.Conv2d:
        parameter = self.direct.expand.weight
        module = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            3,
            padding=1,
            bias=self.direct.reduce.bias is not None,
            device=parameter.device,
            dtype=parameter.dtype,
       )
        with torch.autocast(device_type=parameter.device.type, enabled=False):
            column_dtype = parameter.dtype if parameter.dtype == torch.float64 else torch.float32
            weight, bias = self.equivalent_kernel(column_dtype)
        module.weight.copy_(weight)
        if bias is not None:
            module.bias.copy_(bias)
        return module.eval()


class TransferEdge(EDBBConvBlock):
    """Same trainable branches. Sum the two centre terms before the v1 kernel."""

    @torch.no_grad()
    def fold(self) -> None:
        if self.training or self._is_folded:
            raise ValueError("Expected an unfolded eval block.")
        w, b = self._fold_weights_vectorized()
        self._folded_conv = self.conv3x3
        self._folded_conv.weight.copy_(w)
        self._folded_conv.bias.copy_(b)
        del self.conv3x3, self.conv1x1, self.conv1x1_3x3
        del self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl
        self._is_folded = True

    def forward(self, x):
        if self._is_folded:
            return self._folded_conv(x)
        w, b = self._fold_weights_vectorized()
        return F.conv2d(x, w, b, padding=1)

    def _fold_weights_vectorized(self):
        with torch.autocast(device_type=self.conv3x3.weight.device.type, enabled=False):
            eye = self.identity_weight.view(self.dim, self.dim, 3, 3)
            z = F.pad(self.conv1x1.weight, (1, 1, 1, 1)) + eye
            t = self.conv1x1.bias
            k, b = self._seq3x3_rep_params_vectorized()
            z, t = z + k, t + b
            for branch in (self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl):
                k, b = self._edge_rep_params_vectorized(branch)
                z, t = z + k, t + b
            return self.conv3x3.weight + z, self.conv3x3.bias + t


def _eca_gate(conv: nn.Conv1d, pooled: Tensor) -> Tensor:
    """`conv(pooled).sigmoid()` in FP32 without cuDNN, whose Conv1d crashes at random on this tiny input."""
    if torch.onnx.is_in_onnx_export():
        return conv(pooled).sigmoid()
    a, b, c = conv.weight.to(pooled.dtype).view(3).unbind()
    p = F.pad(pooled, (1, 1))
    return (a * p[..., :-2] + b * p[..., 1:-1] + c * p[..., 2:]).sigmoid()


class Exit(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.dense = nn.Linear(depth * 128, 128)
        self.edge = TransferEdge(128)
        self.eca = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, taps, x, *, use_check=False):
        if use_check and self.training and torch.is_grad_enabled():
            # No dropout or stochastic operations in these exits.
            return checkpoint(
                self._body,
                taps,
                x,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self._body(taps, x)

    def _body(self, taps, x):
        y = x + self.dense(torch.cat(taps, -1))
        z = self.edge(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        gate = _eca_gate(self.eca, z.float().mean((1, 2)).unsqueeze(1))
        return y + z * (2 * gate[:, None]).to(z)


class LocalDetail(nn.Module):
    """Parallel block input -> local detail, before the dense history tap."""

    def __init__(self) -> None:
        super().__init__()
        self.down = EDBBReparamConv3x3(nn.Conv2d(128, 16, 3, padding=1))
        out = nn.Conv2d(16, 128, 3, padding=1)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.up = EDBBReparamConv3x3(out)
        self.eca = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        z = self.up(F.gelu(self.down(x.permute(0, 3, 1, 2))))
        pooled = z.mean((2, 3), dtype=torch.float32)
        gate = _eca_gate(self.eca, pooled.unsqueeze(1))
        return z.permute(0, 2, 3, 1) * (2 * gate[:, None]).to(z)


class ParallelReconstruction(nn.Module):
    """Appended after the original parameters to keep AdamW ordering stable."""

    def __init__(self) -> None:
        super().__init__()
        self.group_gain = nn.Parameter(torch.zeros(5, 128))
        self.local = nn.ModuleList(LocalDetail() for _ in range(6))
        self.project = nn.Conv2d(32, 64, 3, padding=1)
        self.project_pa = PixelAttention(64)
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
        # Keep the old 11-channel readout and its AdamW moments intact.
        # At export the two linear kernels concatenate into a 59-channel readout.
        self.hr = nn.Conv2d(16 + 32, 3, 3, padding=1, bias=False)
        nn.init.zeros_(self.hr.weight)

    def forward(self, body: Tensor, t_prime: Tensor, h: int, w: int) -> Tensor:
        detail = F.pixel_shuffle(self.project_pa(self.project(t_prime)), 2)
        features = torch.cat((detail, self.up(body)), dim=1)
        # Match the original output boundary: crop before, not after, the HR filter.
        return self.hr(features[:, :, :h, :w])


try:  # fused training kernels (traiNNer/csrc/flashrelay); plain PyTorch without them
    from traiNNer.ops import flashrelay_accel as _CUDA_ACCEL
except Exception:
    _CUDA_ACCEL = None

# What flashrelay_accel reads from an arch file, with this model's own FP32 attention blocks.
_ACCEL_HELPERS = SimpleNamespace(
    _AMP_BOUND=_AMP_BOUND,
    _SQRT_7_8=_SQRT_7_8,
    _SQRT_1_8=_SQRT_1_8,
    _SEED_OFFSETS=_SEED_OFFSETS,
    _SEED_LOC_LAMBDA=_SEED_LOC_LAMBDA,
    _FP32_G0_BLOCKS=_FP32_G0_BLOCKS,
    _FP32_G5_BLOCKS=_FP32_G5_BLOCKS,
    _iet_pad_to_16=_iet_pad_to_16,
    _mirror_pad_bhwc=_mirror_pad_bhwc,
    _select_top3_lex=_select_top3_lex,
    _route_explore_tiles=_route_explore_tiles,
    _pack_origin11_nchw=_pack_origin11_nchw,
    _unpack_origin11_zero=_unpack_origin11_zero,
    _unpack_origin11_fill=_unpack_origin11_fill,
    _ln_noaffine_fp32=_ln_noaffine_fp32,
    _run_iet_block=_details_run_iet_block,
    _run_iet_block_ckpt=_details_run_iet_block_ckpt,
)


class LumaGuard(nn.Module):
    """W8 reconstruction in 8-bit luma units; never mix the two opponent channels.

    The four subpixel residuals are compared at the same PU2 origin. The
    carrier estimate and the local grain estimate have separate confidences.
    Both come from the LR image, not from the possibly textured prediction.
    """

    def __init__(self) -> None:
        super().__init__()
        self.strength = nn.Parameter(torch.zeros(2))
        for n in (3, 5, 7, 9):
            taps = torch.tensor([math.comb(n - 1, i) for i in range(n)], dtype=torch.float32)
            self.register_buffer(f"b{n}", (taps / (1 << (n - 1))).view(1, 1, 1, n), persistent=False)

    @staticmethod
    def _pad(x: Tensor, r: int) -> Tensor:
        # REFLECT_101, including narrow crops where reflection_pad2d rejects r.
        h, w = x.shape[-2:]
        if min(h, w) > r and not torch.are_deterministic_algorithms_enabled():
            return F.pad(x, (r, r, r, r), mode="reflect")

        def axis(n: int) -> Tensor:
            j = torch.arange(-r, n + r, device=x.device).remainder(max(2 * n - 2, 1))
            return n - 1 - (j - (n - 1)).abs()

        return x.index_select(2, axis(h)).index_select(3, axis(w))

    @classmethod
    def _binomial(cls, x: Tensor, taps: Tensor, step: int = 1) -> Tensor:
        # Treat every plane independently. FP32 powers of two are exact here.
        t = taps.float()
        a = cls._pad(x, (t.shape[-1] // 2) * step).flatten(0, 1).unsqueeze(1)
        a = F.conv2d(a, t, dilation=(1, step))
        return F.conv2d(a, t.transpose(-1, -2), dilation=(step, 1)).reshape_as(x)

    @classmethod
    def _mean(cls, x: Tensor, k: int) -> Tensor:
        a = F.avg_pool2d(cls._pad(x, k // 2), (1, k), stride=1)
        return F.avg_pool2d(a, (k, 1), stride=1)

    @staticmethod
    def _luma(x: Tensor) -> Tensor:
        r, g, b = x.float().split(1, dim=1)
        return (0.299 * r + 0.587 * g + 0.114 * b) * 255.

    def _repetition(self, h: Tensor) -> tuple[Tensor, Tensor]:
        # Axes and diagonals guard PU2 content. Include off-axis repeats
        # for the grain check, or rotated dot screens can look random.
        band = h * torch.rsqrt(1. + h.square() / 81.)
        x = self._pad(band, 3)
        height, width = h.shape[-2:]

        def offset(y: int, x0: int) -> Tensor:
            return x[:, :, 3 + y : 3 + y + height, 3 + x0 : 3 + x0 + width]

        pairs = [band.square()]
        for r in (2, 3):
            for i, j in ((r, 0), (0, r), (r, r), (r, -r)):
                pairs.append(0.5 * band * (offset(i, j) + offset(-i, -j)))
        for a, b in ((2, 1), (3, 1), (3, 2)):
            for i, j in ((a, b), (b, a), (-a, b), (b, -a)):
                pairs.append(0.5 * band * (offset(i, j) + offset(-i, -j)))
        stats = self._mean(torch.cat(pairs, dim=1), 13)
        power, corr = stats[:, :1], stats[:, 1:].square()
        grid = corr[:, :8].mean(1, keepdim=True) / (power + 0.55).square()
        grain = corr.mean(1, keepdim=True) / (power + 0.23).square()
        return grid, grain

    def _guidance(self, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Sobel structure tensor; coherent edges need less intervention.
        x = self._pad(a, 1)
        dx = (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.125
        dy = (x[:, :, 2:, :] - x[:, :, :-2, :]) * 0.125
        dx = dx[:, :, 2:] + 2 * dx[:, :, 1:-1] + dx[:, :, :-2]
        dy = dy[..., 2:] + 2 * dy[..., 1:-1] + dy[..., :-2]
        h = a - self._binomial(a, self.b3)
        carrier = self._binomial(h, self.b7, 2)
        stats = torch.cat((dx.square(), dy.square(), dx * dy, h.square(), carrier.square()), 1)
        xx, yy, xy, var, power = self._binomial(stats, self.b5).chunk(5, 1)
        edge = xx + yy
        direction = ((xx - yy).square() + 4 * xy.square()) / (edge + 2.25).square()
        # A repeating pattern already in LR is not evidence of a PU2 error.
        witness = power / (self._binomial(var, self.b5) + 0.18)
        ink = ((0.98 - 0.96 * witness) / 0.83).clamp(0, 1).square()
        repeat, detail = self._repetition(h)
        gate = torch.rsqrt((1 + ((edge + 0.06 * var) / 290).square()) * (1 + 0.8 * direction))
        gate = gate * ink / (1 + (repeat / 0.115).square())
        w = ((1 + ((edge + 0.05 * var) / 145).pow(1.5)) * (1 + direction)).reciprocal()
        # A sparse mark with little surrounding grain should survive.
        avg_abs, avg_sq = self._mean(torch.cat((h.abs(), h.square()), 1), 7).chunk(2, 1)
        density = ((avg_abs.square() / (avg_sq + 0.05) - 0.28) / 0.23).clamp(0, 1)
        # Sobel energy also rises under noise. Discount the noise floor
        # conservatively, while keeping a penalty for high-energy textures.
        excess = ((edge - 0.5 * var).clamp_min(0) + 0.13 * var) / (25 + 0.12 * var)
        grain = density / ((1 + excess.square()) * (1 + 1.35 * direction))
        grain = grain / (1 + (detail / 0.012).pow(3))
        return w.square(), gate, grain

    def forward(self, image: Tensor, raw: Tensor, base: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            w, gate, grain = self._guidance(self._luma(image))
            y = self._luma(raw)
            phases = F.pixel_unshuffle(y - self._luma(base), 2)
            signal = phases - self._binomial(phases.mean(1, keepdim=True), self.b3)
            w = w * torch.rsqrt(1. + signal.square().mean(1, keepdim=True) / 64.)
            stats = self._binomial(torch.cat((w, signal * w), 1), self.b9, 2)
            grid = F.pixel_shuffle(stats[:, 1:] / stats[:, :1].clamp_min(0.1), 2)
            gate, grain = F.interpolate(
                torch.cat((gate, grain), 1), scale_factor=2, mode="bilinear", align_corners=False
            ).chunk(2, 1)
            phase_gain, grain_gain = self.strength.float().tanh().unbind()
            clean = y - grid * gate * (1 + 0.125 * phase_gain)
            blend = grain * (0.84 + 0.16 * grain_gain)
            clean = clean + blend * (self._binomial(clean, self.b9) - clean)
            # Bound a shared RGB shift only in the direction of travel. A symmetric
            # bound leaves the dark half of a grid stuck near black (and vice versa).
            low = raw.amin(1, keepdim=True)
            high = 1 - raw.amax(1, keepdim=True)
            delta = ((clean - y) / 255.).clamp(min=-low, max=high)
            return raw + torch.where((low > 0) & (high > 0), delta, 0.)


class FlashRelayDetails(nn.Module):
    """Unfolded 2x model. SlowGain applies before adding the new branches."""

    _family = "flashrelay_details"
    _schema = _DETAILS_SCHEMA
    _cuda_accel_ready = False
    arch_version = 1  # flashrelay_accel: the first blocks of G0 and G5 and the high-gain convs run in FP32

    def __init__(self, scale: int = 2, use_check: bool = False) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError(f"FlashRelay currently supports scale=2, got {scale}.")
        self.scale = scale
        self.dim = 128
        self.unit = 4
        self.use_check = bool(use_check)
        self.g5_roles = dict(_G5_IET_ROLES)
        self.compile_cache_key_tag = (
            f"flashrelay-details-w8-hr59-local6-check{int(self.use_check)}"
        )
        self.register_buffer(
            "_flashrelay_schema", torch.tensor(self._schema, dtype=torch.int32)
        )
        self.luma_guard: LumaGuard | None = None
        self.mean: Tensor
        self.register_buffer(
            "mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False
        )

        # Dual-origin stem
        self.stem_full = nn.Conv2d(3, 16, 3, padding=1)
        self.stem_pack = nn.Conv2d((3 + 16) * 4, 128, 3, padding=1)

        # 33-block trunk (G0-G4)
        self.groups = nn.ModuleList(
            [
                DetailsGroup(
                    specs,
                    dim=128,
                    ffn_dim=128,
                    mid_conv=(gi in _TRUNK_MID_CONV),
                    iet_roles=_TRUNK_IET_ROLES.get(gi),
                )
                for gi, specs in enumerate(_TRUNK_SPECS)
            ]
        )

        # Origin-(1,1) delay stream and regional Flash-ATD at G4
        self.cross_g0 = DetailsPhaseCrossing(128)
        self.cross_g2 = DetailsPhaseCrossing(128)
        self.side_norm_g4 = DetailsLayerNorm32(128)
        self.side_ffn_g4 = DetailsSpatialGatedFFN(128, 128)
        self.cross_g4 = DetailsPhaseCrossing(128)
        self.rev_proj_g2 = nn.Linear(128, 128)
        self.rev_proj_g4 = nn.Linear(128, 128)
        self.atd_g4 = DetailsRegionalFlashATD(
            128,
            n_slots=64,
            dict_gain=1.0,
            tau_gain=1.0,
            gate_gain=_SLOW_GAIN,
            tau_max=8.0,
            gate_bound=None,
        )

        # 13-block synthesis stage (G5) with LR feature-chart bridge and 3-tap readout
        self.mid_conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.chart_d = nn.Linear(128, 128, bias=False)
        self.chart_e = nn.Linear(16, 32, bias=False)
        self.g5_blocks = nn.ModuleList(
            [
                DetailsBifocalBlock(
                    dim=128,
                    ffn_dim=128,
                    n_near=n_near,
                    near_shift=near_shift,
                    far_shift=far_shift,
                    far_window=64 if idx in _G5_IET_ROLES else 32,
                )
                for idx, (n_near, near_shift, far_shift) in enumerate(_G5_SPEC)
            ]
        )
        self.synth_0 = nn.Linear(128, 128, bias=False)
        self.synth_1 = nn.Linear(128, 128, bias=False)
        self.g5_proj13 = nn.Linear(128, 128, bias=False)
        self.cell2_theta = nn.Parameter(torch.zeros(1))
        self.conv_g5 = nn.Conv2d(128, 128, 3, padding=1)
        self.cross_g5 = DetailsPhaseCrossing(128)

        # Dual-origin tail, 2-block exit refinement tower, and Haar detail head
        self.conv_after = nn.Conv2d(128, 128, 3, padding=1)
        self.tail_unpack = nn.Conv2d(128, 128, 3, padding=1)
        self.side_unpack = nn.Linear(128, 128)
        self.tail_mix = nn.Conv2d(32 + 16, 32, 3, padding=1)
        self.tail_last = nn.Conv2d(32, 12, 3, padding=1)
        self.phase_head = DetailsSideTappedPhaseHead(
            dim=128, tail_mid_ch=32, stem_ch=16, hid=48, split_chroma=False
        )

        self.priv_block = DetailsBifocalBlock(
            dim=128,
            ffn_dim=128,
            n_near=2,
            near_shift=0,
            far_shift=False,
        )
        self.priv_block_2 = DetailsBifocalBlock(
            dim=128,
            ffn_dim=128,
            n_near=2,
            near_shift=4,
            far_shift=True,
        )
        self.priv_proj = nn.Linear(128, 128, bias=False)

        perm_idx = torch.tensor(
            [(73 * i + 19) % 128 for i in range(128)], dtype=torch.long
        )
        perm_sgn = torch.tensor(
            [-1.0 if (bin(i & 85).count("1") & 1) else 1.0 for i in range(128)],
            dtype=torch.float32,
        )
        self.perm_idx: Tensor
        self.perm_sgn: Tensor
        self.register_buffer("perm_idx", perm_idx, persistent=False)
        self.register_buffer("perm_sgn", perm_sgn, persistent=False)

        self._init_weights()
        self.gain_counts = _apply_slow_gains(self)
        for group in self.groups:
            group.six = Exit(len(group.blocks))
            del group.conv
        self.pre_unpack_pa = PixelAttention(128)
        self.pre_rgb_pa = PixelAttention(12)
        # Append after all original parameters to preserve optimizer ordering.
        self.hr_refine = nn.Conv2d(11, 3, 3, padding=1, bias=False)
        nn.init.zeros_(self.hr_refine.weight)
        self.plus = ParallelReconstruction()

    def _init_weights(self) -> None:
        _init_linear_and_ln(self)
        self.phase_head.gate_dw.reset_parameters()
        nn.init.zeros_(self.phase_head.out_conv.weight)
        if self.phase_head.out_conv.bias is not None:
            nn.init.zeros_(self.phase_head.out_conv.bias)

        for proj in (
            self.chart_d,
            self.synth_0,
            self.synth_1,
            self.g5_proj13,
            self.priv_proj,
        ):
            nn.init.eye_(proj.weight)
        with torch.no_grad():
            eye16 = torch.eye(
                16, dtype=self.chart_e.weight.dtype, device=self.chart_e.weight.device
            )
            self.chart_e.weight.copy_(
                torch.cat((eye16, -eye16), dim=0) * (1.0 / math.sqrt(2.0))
            )

        for g in self.groups:
            assert isinstance(g, DetailsGroup)
            nn.init.zeros_(g.conv.weight)
            if g.conv.bias is not None:
                nn.init.zeros_(g.conv.bias)
            if g.mid_conv is not None:
                nn.init.zeros_(g.mid_conv.weight)
                if g.mid_conv.bias is not None:
                    nn.init.zeros_(g.mid_conv.bias)

        for mod in (
            self.mid_conv_g5,
            self.conv_g5,
            self.rev_proj_g2,
            self.rev_proj_g4,
            self.tail_last,
        ):
            nn.init.zeros_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def prepare_for_compile(self, input_shape=None, input_dtype=None):
        if self.mean.is_cuda:
            _details_get_seed_offsets(self.mean.device)
            self._load_kernels()
            if self._cuda_accel_ready and _CUDA_ACCEL is not None:
                _CUDA_ACCEL.prewarm_device_tables(self.mean.device, _SEED_OFFSETS)
        if self.use_check and _CUDA_ACCEL is not None:
            _CUDA_ACCEL.enable_checkpoint_compile()
        if self.training and self.use_check and self.mean.is_cuda:
            import torch._functorch.config as config

            config.ban_recompute_not_in_allowlist = False
            config.ban_recompute_materialized_backward = False

    def _load_kernels(self) -> None:
        if self.training and self.mean.is_cuda and _CUDA_ACCEL is not None and not self._cuda_accel_ready:
            self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))

    def _apply(self, fn: Any, recurse: bool = True) -> FlashRelayDetails:
        super()._apply(fn, recurse)
        self._load_kernels()
        return self

    def train(self, mode: bool = True) -> FlashRelayDetails:
        super().train(mode)
        self._load_kernels()
        return self

    def cuda_graph_joint_verdict_shape(self, opt: Any) -> tuple[int, int, int, int]:
        # The host-side joint verdict is independent of attention dispatch.
        if self.cuda_graph_backward_outside_amp(opt):
            return (16, 3, 192, 192)
        return (16, 3, 128, 128)

    def cuda_graph_backward_outside_amp(self, opt: Any) -> bool:
        # Only the generator-only runner traces and executes this policy.
        # GAN captures a VJP inside its own autocast context.
        return bool(self.use_check and opt.use_cuda_graph and opt.use_compile
                    and opt.network_d is None and self._local_training_eligible(opt))

    def _local_training_eligible(self, opt: Any) -> bool:
        # The generator is compiled separately even for adversarial training.
        # Actual SDPA sizes, masks, strides and scale are checked at each call.
        return (
            self.training
            and self.mean.is_cuda
            and opt.is_train
            and opt.use_compile
            and not opt.deterministic
            and not torch.are_deterministic_algorithms_enabled()
            and not opt.dist
            and opt.num_gpu == 1
            and self.mean.device.index == torch.cuda.current_device()
            and torch.version.git_version == "45a70b7c0d318efced057e4c1adb33b936c52523"
            and torch.version.cuda == "13.4"
            and torch.cuda.get_device_capability(self.mean.device) == (12, 0)
        )

    def get_compile_post_grad_pass(self, opt: Any) -> Any:
        """Bind the device-specific implementation before tracing the generator."""
        from pathlib import Path

        if not self._local_training_eligible(opt):
            return None
        folder = Path(__file__).resolve().parent / "flashrelay_training"
        manifest = folder / "build" / "active-windows.json"
        if not manifest.is_file():
            return None
        if __package__:
            from .flashrelay_training import bind
        else:
            from flashrelay_training import bind

        return bind(manifest)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if any(g.six.edge._is_folded for g in self.groups):
            raise ValueError("Export copies cannot save training checkpoints")
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def map_state_dict(self, state_dict: dict[str, Tensor], prefix: str = "") -> dict[str, Tensor]:
        """Use the same version check for traiNNer's key preflight and PyTorch loading."""
        family, _, _ = resolve_checkpoint_schema(state_dict, prefix=prefix)
        if family != self._family:
            raise ValueError(f"Expected a {self._family} checkpoint.")
        return state_dict

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.map_state_dict(state_dict, prefix)
        for name, value in state_dict.items():
            if (
                name.startswith(prefix)
                and torch.is_tensor(value)
                and value.is_floating_point()
            ):
                if value.dtype != torch.float32 or not torch.isfinite(value).all():
                    raise ValueError(
                        f"Expected finite, unfolded FP32 training weights: {name}"
                    )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x: Tensor) -> Tensor:
        check = self.use_check and self.training and torch.is_grad_enabled()
        fp32_params = self.stem_full.weight.dtype == torch.float32
        in_lowp = x.dtype in (torch.bfloat16, torch.float16) or (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
        )
        protect = (
            self.training
            and torch.is_grad_enabled()
            and fp32_params
            and in_lowp
            and not torch.onnx.is_in_onnx_export()
        )
        lowp_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )

        _, _, h, w = x.shape
        fast = (
            protect
            and self._cuda_accel_ready
            and _CUDA_ACCEL is not None
            and x.is_cuda
            and lowp_dtype == torch.bfloat16
        )
        if fast and _CUDA_ACCEL is not None:
            first, ctx = _CUDA_ACCEL.stem(self, x, _ACCEL_HELPERS)
            g_state = _CUDA_ACCEL.trunk(self, first, ctx, check, _ACCEL_HELPERS)
            g_state_f, s_state, full = ctx["g_f"], ctx["s"], ctx["full"]
            x_g2, s_g2 = ctx["x_g2"], ctx["s_g2"]
        else:
            first, full, g_state, g_state_f, s_state, x_g2, s_g2 = self._trunk(
                x, check, protect, lowp_dtype
            )

        # Dual-origin tail, 2-block exit refinement tower, and Haar detail head
        g_in = g_state
        body = self.conv_after(g_in.permute(0, 3, 1, 2)) + first
        body_in = body
        primary_packed = self.tail_unpack(body_in)
        s_in = s_state
        side_packed = self.side_unpack(s_in).permute(0, 3, 1, 2)
        primary_packed = 2 * self.pre_unpack_pa(primary_packed)
        side_packed = 2 * self.pre_unpack_pa(side_packed)
        up_0 = F.pixel_shuffle(primary_packed, 2)
        up_1 = _unpack_origin11_fill(side_packed, up_0)
        raw_0 = self.tail_mix(torch.cat((up_0, full), dim=1))
        raw_1 = self.tail_mix(torch.cat((up_1, full), dim=1))
        t_0 = F.gelu(raw_0)
        t_1 = F.gelu(raw_1)
        t_act = 0.5 * (t_0 + t_1)

        assert x_g2 is not None and s_g2 is not None
        p_0 = self.phase_head.tap_origin0(x_g2)
        p_1 = self.phase_head.tap_origin11_fill(s_g2, p_0)
        p_bar = 0.5 * (p_0 + p_1)

        ng = _ln_noaffine_fp32(g_state_f if g_state_f is not None else g_state)
        k_32 = torch.cat((t_act[:, :16], p_bar[:, :8], full[:, :8]), dim=1)
        if fast and _CUDA_ACCEL is not None:
            dv_pu = _CUDA_ACCEL._exit_tower(
                self, ng, k_32, True, check, lowp_dtype, g_state.dtype, _ACCEL_HELPERS
            )
        else:
            dv_pu = self._exit_tower(ng, k_32, g_state, check, protect, lowp_dtype)
        # Haar still sees the original v1 features. Gate both RGB readouts.
        t_prime = t_act + 0.125 * F.pixel_shuffle(dv_pu.permute(0, 3, 1, 2), 2)
        out = self.tail_last(t_act) + self.phase_head(t_prime, full, p_bar)
        out = 2 * self.pre_rgb_pa(out)

        # Shuffle once: 3 RGB residual channels followed by 8 private-tower
        # features. Mix adjacent phases at HR without filtering the bicubic skip.
        hr = F.pixel_shuffle(torch.cat((out, t_prime), dim=1), self.scale)
        hr = hr[:, :, : h * self.scale, : w * self.scale]
        correction = self.hr_refine(hr)
        extra = self.plus(body, t_prime, h * 2, w * 2)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            base = F.interpolate(
                x.float(), scale_factor=self.scale, mode="bicubic", align_corners=False
            )
        raw = hr[:, :3].float() + correction.float() + extra.float() + base.float()
        if self.luma_guard is not None:
            raw = self.luma_guard(x, raw, base)
        return raw.to(x.dtype)

    def _exit_tower(
        self,
        ng: Tensor,
        k_32: Tensor,
        g_state: Tensor,
        check: bool,
        protect: bool,
        lowp_dtype: torch.dtype,
    ) -> Tensor:
        """The two-block exit refinement in plain PyTorch."""
        k00 = k_32[:, :, 0::2, 0::2]
        k01 = k_32[:, :, 0::2, 1::2]
        k10 = k_32[:, :, 1::2, 0::2]
        k11 = k_32[:, :, 1::2, 1::2]
        h_lr = 0.5 * torch.cat(
            (
                k00 + k01 + k10 + k11,
                k00 - k01 + k10 - k11,
                k00 + k01 - k10 - k11,
                k00 - k01 - k10 + k11,
            ),
            dim=1,
        ).permute(0, 2, 3, 1)
        nh = _ln_noaffine_fp32(h_lr)
        pi_nh = nh[..., self.perm_idx] * self.perm_sgn
        src_f = _SQRT_7_8 * ng + _SQRT_1_8 * pi_nh

        if protect:
            with torch.amp.autocast(device_type=ng.device.type, enabled=False):
                p1 = (
                    _run_selective_ckpt(self.priv_block, src_f)
                    if check
                    else self.priv_block(src_f)
                )
            p1_lowp = p1.to(lowp_dtype)
            p_out = (
                _run_selective_ckpt(self.priv_block_2, p1_lowp)
                if check
                else self.priv_block_2(p1_lowp)
            )
            dv_pu = self.priv_proj(p_out - src_f.to(lowp_dtype))
        else:
            src = src_f.to(g_state.dtype)
            if check:
                p1 = _run_selective_ckpt(self.priv_block, src)
                p_out = _run_selective_ckpt(self.priv_block_2, p1)
            else:
                p_out = self.priv_block_2(self.priv_block(src))
            dv_pu = self.priv_proj(p_out - src)
        return dv_pu

    def _trunk(
        self, x: Tensor, check: bool, protect: bool, lowp_dtype: torch.dtype
    ) -> tuple[Tensor, ...]:
        """Stem, G0-G4 and the G5 synthesis in plain PyTorch."""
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
                first_f = self.stem_pack(F.pixel_unshuffle(x_full_f, 2))
                state = first_f.permute(0, 2, 3, 1).contiguous()
                s_state = (
                    self.stem_pack(_pack_origin11_nchw(x_full_f))
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .to(lowp_dtype)
                )
                full = full_f.to(lowp_dtype)
                first = first_f.to(lowp_dtype)
        else:
            feat = xp - self.mean.to(xp.dtype)
            full = F.gelu(self.stem_full(feat))
            x_full = torch.cat((feat, full), dim=1)
            first = self.stem_pack(F.pixel_unshuffle(x_full, 2))
            state = first.permute(0, 2, 3, 1).contiguous()
            s_state = (
                self.stem_pack(_pack_origin11_nchw(x_full))
                .permute(0, 2, 3, 1)
                .contiguous()
            )

        x_g2: Tensor | None = None
        s_g2: Tensor | None = None
        for g_idx, group in enumerate(self.groups):
            group_input = state
            local = self.plus.local if g_idx < 2 else None
            if protect:
                state = group(
                    state,
                    use_check=check,
                    fp32_blocks=_FP32_G0_BLOCKS if g_idx == 0 else frozenset(),
                    fp32_conv=(g_idx == 4),
                    lowp_dtype=lowp_dtype,
                    local=local,
                    local_start=3 * g_idx,
                )
            else:
                state = group(
                    state, use_check=check, local=local, local_start=3 * g_idx
                )
            if protect:
                state = (
                    state.float() + group_input.float() * self.plus.group_gain[g_idx]
                ).to(state)
            else:
                state = state + group_input * self.plus.group_gain[g_idx].to(state)
            if g_idx == 0:
                s_state = self.cross_g0(
                    s_state, state.to(lowp_dtype) if protect else state
                )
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
                s_state = self.cross_g4(
                    s_state, state.to(lowp_dtype) if protect else state
                )
                s_00_4 = F.pixel_unshuffle(
                    _unpack_origin11_zero(s_state.permute(0, 3, 1, 2)), 2
                ).permute(0, 2, 3, 1)
                if protect:
                    with torch.amp.autocast(device_type=x.device.type, enabled=False):
                        state = state.float() + self.rev_proj_g4(s_00_4.float())
                        state = self.atd_g4(state)
                else:
                    state = state + self.rev_proj_g4(s_00_4)
                    state = self.atd_g4(state)

        # G5 LR feature-chart bridge and 13-block multi-tap synthesis
        if protect:
            assert full_f is not None
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                sf = state.float()
                sf_in = sf
                y_state = sf + self.mid_conv_g5(sf_in.permute(0, 3, 1, 2)).permute(
                    0, 2, 3, 1
                )
                dy_lr = F.pixel_shuffle(self.chart_d(y_state).permute(0, 3, 1, 2), 2)
                ef_lr = self.chart_e(full_f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                z0 = (
                    F.pixel_unshuffle(dy_lr + ef_lr, 2).permute(0, 2, 3, 1).contiguous()
                )
        else:
            st_in = state
            y_state = state + self.mid_conv_g5(st_in.permute(0, 3, 1, 2)).permute(
                0, 2, 3, 1
            )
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
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    cf = cur.float()
                    if role != "std" and isinstance(blk, DetailsBifocalBlock):
                        if check:
                            cur, seed_state, cur_ids = _details_run_iet_block_ckpt(
                                blk, cf, role, seed_state, reuse_ids
                            )
                        else:
                            cur, seed_state, cur_ids = _details_run_iet_block(
                                blk, cf, role, seed_state, reuse_ids
                            )
                        if role in ("seed", "explore"):
                            reuse_ids = cur_ids
                    else:
                        cur = _run_selective_ckpt(blk, cf) if check else blk(cf)
            else:
                if protect and cur.dtype != lowp_dtype:
                    cur = cur.to(lowp_dtype)
                if role != "std" and isinstance(blk, DetailsBifocalBlock):
                    if check:
                        cur, seed_state, cur_ids = _details_run_iet_block_ckpt(
                            blk, cur, role, seed_state, reuse_ids
                        )
                    else:
                        cur, seed_state, cur_ids = _details_run_iet_block(
                            blk, cur, role, seed_state, reuse_ids
                        )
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
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                a_minus_1 = 0.5 * torch.tanh(self.cell2_theta.float())
                h2_f, u_f, z0_f = h2.float(), u.float(), z0.float()
                d1 = 0.5 * (h2_f + u_f) - z0_f + (0.5 * a_minus_1) * (u_f - h2_f)
                x5_prime = (
                    y_state.float()
                    + 0.5 * (self.synth_0(h1.float() - z0_f) + self.synth_1(d1))
                    + 0.25 * self.g5_proj13(h13.float() - u_f)
                )
                x5_in_f = x5_prime
                g_state_f = x5_prime + self.conv_g5(
                    x5_in_f.permute(0, 3, 1, 2)
                ).permute(0, 2, 3, 1)
                g_state = g_state_f.to(lowp_dtype)
        else:
            a_minus_1 = (0.5 * torch.tanh(self.cell2_theta)).to(u.dtype)
            d1 = 0.5 * (h2 + u) - z0 + (0.5 * a_minus_1) * (u - h2)
            x5_prime = (
                y_state
                + 0.5 * (self.synth_0(h1 - z0) + self.synth_1(d1))
                + 0.25 * self.g5_proj13(h13 - u)
            )
            x5_in = x5_prime
            g_state = x5_prime + self.conv_g5(x5_in.permute(0, 3, 1, 2)).permute(
                0, 2, 3, 1
            )

        s_state = self.cross_g5(s_state, g_state)

        return first, full, g_state, g_state_f, s_state, x_g2, s_g2

    @classmethod
    def from_state_dict(
        cls, state_dict: Mapping[str, Any], *, scale: int = 2, use_check: bool = False
    ) -> FlashRelayDetails:
        """Load raw W8 Details weights with both high-resolution paths."""
        weights = normalize_state_dict(state_dict)
        family, _, _ = resolve_checkpoint_schema(weights)
        if family != cls._family:
            raise ValueError(f"Expected a {cls._family} checkpoint.")
        model = cls(scale=scale, use_check=use_check)
        model.load_state_dict(weights, strict=True)
        return model

    @torch.no_grad()
    def prepare_for_export(self) -> FoldedFlashRelayDetails:
        """Return a frozen FP32 copy. Neither weights nor optimizer identities change on self."""
        if type(self) not in (FlashRelayDetails, FlashRelayDenoiseW8) or self.training:
            raise ValueError("Call prepare_for_export() on an unfused eval model.")
        if any(p.dtype != torch.float32 for p in self.parameters()):
            raise ValueError("Folding requires FP32 parameters.")
        if self.mean.device.type != "cpu":
            raise ValueError("Prepare the export copy on CPU before moving it to a device.")
        result = copy.deepcopy(self).requires_grad_(False)
        result.use_check = False
        for group in result.groups:
            group.six.edge.fold()
        with torch.random.fork_rng(devices=[]):
            for branch in result.plus.local:
                branch.down = branch.down.folded()
                branch.up = branch.up.folded()
        for layer in result.modules():
            if isinstance(layer, DetailsBifocalBlock) and layer.wn_gain is not None:
                layer.qkvg.weight.copy_(layer._normalized_weight())
                layer.register_parameter("wn_gain", None)
            elif isinstance(layer, DetailsGainFarFourierPos2D):
                layer.amplitude_cos.mul_(layer.amp_gain)
                layer.amplitude_sin.mul_(layer.amp_gain)
                layer.__class__ = DetailsStationaryFourierPos2D
            elif isinstance(layer, GainDWConv2d):
                layer.weight.mul_(layer.dw_gain)
                layer.__class__ = nn.Conv2d
            elif isinstance(layer, (GainConv2d, GainLinear, GainLayerNorm32)):
                layer.weight.mul_(layer.w_gain)
                layer.__class__ = type(layer).__bases__[0]
        result.__class__ = (
            FoldedFlashRelayDenoiseW8 if isinstance(self, FlashRelayDenoiseW8) else FoldedFlashRelayDetails
        )
        return result.eval()


class FlashRelayDenoiseW8(FlashRelayDetails):
    """W8 reconstruction with origin-aware luma and grain control."""

    _family = "flashrelay_denoise_w8"
    _schema = _DENOISE_W8_SCHEMA

    def __init__(self, scale: int = 2, use_check: bool = False) -> None:
        super().__init__(scale=scale, use_check=use_check)
        self.luma_guard = LumaGuard()
        self.compile_cache_key_tag = f"flashrelay-denoise-w8-guard4-check{int(self.use_check)}"

    @classmethod
    def from_details(
        cls, state_dict: Mapping[str, Any], *, scale: int = 2, use_check: bool = False
    ) -> FlashRelayDenoiseW8:
        """Initialize from raw W8 Details weights, never from a training state."""
        weights = normalize_state_dict(state_dict)
        family, _, _ = resolve_checkpoint_schema(weights)
        if family != "flashrelay_details":
            raise ValueError("Denoise transfer requires an unfused W8 Details checkpoint.")
        model = cls(scale=scale, use_check=use_check)
        weights["_flashrelay_schema"] = model._flashrelay_schema.detach().clone()
        weights["luma_guard.strength"] = model.luma_guard.strength.detach().clone()
        model.load_state_dict(weights, strict=True)
        return model


class FoldedFlashRelayDetails(FlashRelayDetails):
    """Frozen reference copy. Deployment weights are not training checkpoints."""

    def forward(self, x: Tensor) -> Tensor:
        if torch.is_autocast_enabled(x.device.type) or x.dtype != torch.float32 or self.stem_full.weight.dtype != torch.float32:
            raise ValueError("FoldedFlashRelayDetails requires FP32 inputs and weights.")
        return super().forward(x)

    def train(self, mode: bool = True) -> FoldedFlashRelayDetails:
        if mode:
            raise RuntimeError("Folded FlashRelay Details is inference-only.")
        return super().train(False)


class FoldedFlashRelayDenoiseW8(FoldedFlashRelayDetails, FlashRelayDenoiseW8):
    """Frozen W8 Denoise reference, retaining the luma readout."""


# ---------------------------------------------------------------------------
# 9. Public Factories and Optional traiNNer Registration
# ---------------------------------------------------------------------------


def flashrelay_details(scale: int = 2, use_check: bool = False) -> FlashRelayDetails:
    """FlashRelay Details 2x (W8 bifocal attention and parallel HR reconstruction)."""
    return FlashRelayDetails(scale=scale, use_check=use_check)


def flashrelay_denoise_w8(scale: int = 2, use_check: bool = False) -> FlashRelayDenoiseW8:
    """FlashRelay Denoise W8 2x (Details with an LR-guided luma readout)."""
    return FlashRelayDenoiseW8(scale=scale, use_check=use_check)


def flashrelay_denoise(scale: int = 2, use_check: bool = False) -> FlashRelayDenoise:
    """FlashRelay Denoise 2x super-resolution model (native-lattice contour decoder)."""
    return FlashRelayDenoise(scale=scale, use_check=use_check)


try:
    from traiNNer.utils.registry import ARCH_REGISTRY
except ModuleNotFoundError as error:
    if error.name not in {"traiNNer", "traiNNer.utils", "traiNNer.utils.registry"}:
        raise
else:
    for _name, _fn in (
        ("flashrelay_details", flashrelay_details),
        ("flashrelay_denoise_w8", flashrelay_denoise_w8),
    ):
        if not callable(getattr(ARCH_REGISTRY, "_obj_map", {}).get(_name)):
            ARCH_REGISTRY.register(_fn)
