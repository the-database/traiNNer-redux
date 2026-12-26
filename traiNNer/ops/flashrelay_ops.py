"""PyTorch custom_op / fake / autograd bindings for FlashRelay's 5-SM CUDA training kernels.

Follows traiNNer's layout:
    traiNNer/ops/flashrelay_ops.py
    traiNNer/csrc/flashrelay/{common.cuh, norm_ffn_kernels.cu, attn_pack_kernels.cu, binding.cpp, build.py}

Loads a prebuilt `flashrelay_train_ext.{so,pyd}` from `traiNNer/csrc/flashrelay/` (built via
`python traiNNer/csrc/flashrelay/build.py`), or JIT-compiles on demand via
`torch.utils.cpp_extension.load` when CUDA training starts. Falls back seamlessly to pure
PyTorch if compilation is unavailable or `FLASHRELAY_DISABLE_CUDA_KERNELS=1` is set.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

_CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc" / "flashrelay"
_C: Any = None
_PREBUILT_CHECKED = False
_JIT_ATTEMPTED = False


def _find_prebuilt_path() -> Path | None:
    env_path = os.environ.get("FLASHRELAY_TRAIN_EXT_SO")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    for candidate in (
        _CSRC_DIR / f"flashrelay_train_ext{suffix}",
        _CSRC_DIR / "_build" / f"flashrelay_train_ext{suffix}",
    ):
        if candidate.is_file():
            return candidate
    return None


def _load_prebuilt() -> Any:
    global _C, _PREBUILT_CHECKED
    if _C is not None or _PREBUILT_CHECKED:
        return _C
    _PREBUILT_CHECKED = True
    if os.environ.get("FLASHRELAY_DISABLE_CUDA_KERNELS", "0") == "1":
        return None
    ext_path = _find_prebuilt_path()
    if ext_path is None:
        return None
    try:
        spec = importlib.util.spec_from_file_location("flashrelay_train_ext", str(ext_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["flashrelay_train_ext"] = mod
        spec.loader.exec_module(mod)
        _C = mod
    except Exception as exc:
        logger.warning("Prebuilt FlashRelay CUDA training extension failed to load (%s).", exc)
        _C = None
    return _C


def ensure_loaded(*, allow_jit: bool = True) -> bool:
    """Ensure the CUDA extension is loaded (checking prebuilt first, then optional JIT)."""
    global _C, _JIT_ATTEMPTED
    if os.environ.get("FLASHRELAY_DISABLE_CUDA_KERNELS", "0") == "1":
        return False
    if _load_prebuilt() is not None:
        return True
    if not allow_jit or _JIT_ATTEMPTED or not torch.cuda.is_available():
        return False
    _JIT_ATTEMPTED = True
    sources = [
        _CSRC_DIR / "binding.cpp",
        _CSRC_DIR / "norm_ffn_kernels.cu",
        _CSRC_DIR / "attn_pack_kernels.cu",
        _CSRC_DIR / "norm_ffn_w64_kernels.cu",
        _CSRC_DIR / "linear_kernels.cu",
        _CSRC_DIR / "window_attn_kernels.cu",
    ]
    if not all(src.is_file() for src in sources):
        return False
    try:
        from torch.utils.cpp_extension import load

        is_win = sys.platform == "win32"
        extra_cflags = ["/O2", "/Zc:preprocessor"] if is_win else ["-O3"]
        extra_cuda_cflags = ["-O3", "--use_fast_math", "-lineinfo", "--threads", "0"]
        if is_win:
            extra_cuda_cflags.extend(["-Xcompiler", "/O2,/Zc:preprocessor"])
        extra_include_paths: list[str] = []
        extra_ldflags: list[str] = ["cublasLt.lib"] if is_win else []
        try:
            nvidia_root = Path(torch.__file__).resolve().parent.parent / "nvidia"
            if nvidia_root.is_dir():
                cu_maj = (torch.version.cuda or "").split(".")[0]
                unified = nvidia_root / f"cu{cu_maj}" / "include" if cu_maj else None
                if unified is not None and unified.is_dir():
                    extra_include_paths.append(str(unified))
                else:
                    for inc in sorted(nvidia_root.glob("*/include")):
                        if inc.is_dir():
                            extra_include_paths.append(str(inc))
        except Exception:
            pass
        _C = load(
            name="flashrelay_train_ext",
            sources=[str(s) for s in sources],
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_ldflags=extra_ldflags or None,
            extra_include_paths=extra_include_paths or None,
            verbose=False,
        )
        return True
    except Exception as exc:
        logger.warning("FlashRelay CUDA training kernels unavailable (%s); falling back to PyTorch.", exc)
        _C = None
        return False


def is_available() -> bool:
    """Return True if the CUDA extension is already loaded (or prebuilt on disk)."""
    return _load_prebuilt() is not None


def _require_ext() -> Any:
    if _C is None and not ensure_loaded(allow_jit=True):
        raise RuntimeError("FlashRelay CUDA training extension is unavailable.")
    return _C


def _win_pad(size: int, ws: int, shift: int) -> tuple[int, int]:
    if shift == 0:
        return 0, (-size) % ws
    total = ((size + shift + ws - 1) // ws) * ws
    return shift, total - size - shift


# ---------------------------------------------------------------------------
# 1. SlowGain LayerNorm32 (C=64 or 128)
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::ln128_gain_fwd", mutates_args=())
def _ln128_gain_fwd(x: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().ln128_gain_fwd(x, w_raw, b, w_gain, eps)


@_ln128_gain_fwd.register_fake
def _(x: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float) -> tuple[Tensor, Tensor, Tensor]:
    m = x.numel() // x.shape[-1]
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty((m,), device=x.device, dtype=torch.float32),
        torch.empty((m,), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("flashrelay_train::ln128_gain_bwd", mutates_args=())
def _ln128_gain_bwd(
    dy: Tensor, x: Tensor, mean: Tensor, rstd: Tensor, w_raw: Tensor, w_gain: float
) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().ln128_gain_bwd(dy, x, mean, rstd, w_raw, w_gain)


@_ln128_gain_bwd.register_fake
def _(dy: Tensor, x: Tensor, mean: Tensor, rstd: Tensor, w_raw: Tensor, w_gain: float) -> tuple[Tensor, Tensor, Tensor]:
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty_like(w_raw),
        torch.empty_like(w_raw),
    )


def _ln128_setup(ctx: Any, inputs: Any, output: Any) -> None:
    x, w_raw, _b, w_gain, _eps = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, mean, rstd, w_raw)
    ctx.w_gain = w_gain
    # mean / rstd get no gradient: don't fill zero tensors for them
    ctx.set_materialize_grads(False)


def _ln128_backward(ctx: Any, dy: Tensor | None, _dm: Any, _dr: Any) -> tuple[Any, ...]:
    x, mean, rstd, w_raw = ctx.saved_tensors
    if dy is None:
        return None, None, None, None, None
    dx, dw, db = _ln128_gain_bwd(dy, x, mean, rstd, w_raw, ctx.w_gain)
    return dx, dw, db, None, None


_ln128_gain_fwd.register_autograd(_ln128_backward, setup_context=_ln128_setup)


def ln128_gain(x: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float = 1e-5) -> Tensor:
    return _ln128_gain_fwd(x, w_raw, b, w_gain, eps)[0]


# ---------------------------------------------------------------------------
# 2. Fused Residual Add + SlowGain LayerNorm32 (C=64 or 128)
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::res_ln128_gain_fwd", mutates_args=())
def _res_ln128_gain_fwd(
    x: Tensor, delta: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _require_ext().res_ln128_gain_fwd(x, delta, w_raw, b, w_gain, eps)


@_res_ln128_gain_fwd.register_fake
def _(
    x: Tensor, delta: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    m = x.numel() // x.shape[-1]
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty((m,), device=x.device, dtype=torch.float32),
        torch.empty((m,), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("flashrelay_train::res_ln128_gain_bwd", mutates_args=())
def _res_ln128_gain_bwd(
    dz_skip: Tensor, dy: Tensor, z_saved: Tensor, mean: Tensor, rstd: Tensor, w_raw: Tensor, w_gain: float
) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().res_ln128_gain_bwd(dz_skip, dy, z_saved, mean, rstd, w_raw, w_gain)


@_res_ln128_gain_bwd.register_fake
def _(
    dz_skip: Tensor, dy: Tensor, z_saved: Tensor, mean: Tensor, rstd: Tensor, w_raw: Tensor, w_gain: float
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(z_saved, memory_format=torch.contiguous_format),
        torch.empty_like(w_raw, memory_format=torch.contiguous_format),
        torch.empty_like(w_raw, memory_format=torch.contiguous_format),
    )


def _res_ln128_setup(ctx: Any, inputs: Any, output: Any) -> None:
    _x, _delta, w_raw, _b, w_gain, _eps = inputs
    z, _y, mean, rstd = output
    ctx.save_for_backward(z, mean, rstd, w_raw)
    ctx.w_gain = w_gain
    # mean / rstd get no gradient: don't fill zero tensors for them
    ctx.set_materialize_grads(False)


def _res_ln128_backward(ctx: Any, dz_skip: Tensor | None, dy: Tensor | None, _dm: Any, _dr: Any) -> tuple[Any, ...]:
    z, mean, rstd, w_raw = ctx.saved_tensors
    if dz_skip is None and dy is None:
        return None, None, None, None, None, None
    if dz_skip is None:
        dz_skip = torch.zeros_like(z)
    if dy is None:
        dy = torch.zeros_like(z)
    dz_tot, dw, db = _res_ln128_gain_bwd(dz_skip, dy, z, mean, rstd, w_raw, ctx.w_gain)
    return dz_tot, dz_tot, dw, db, None, None


_res_ln128_gain_fwd.register_autograd(_res_ln128_backward, setup_context=_res_ln128_setup)


def res_ln128_gain(
    x: Tensor, delta: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float = 1e-5
) -> tuple[Tensor, Tensor]:
    z, y, _, _ = _res_ln128_gain_fwd(x, delta, w_raw, b, w_gain, eps)
    return z, y


# ---------------------------------------------------------------------------
# 3. Fused GELU + Split + SlowGain LayerNorm32 (FFN)
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::gelu_split_ln128_fwd", mutates_args=())
def _gelu_split_ln128_fwd(
    fc1: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _require_ext().gelu_split_ln128_fwd(fc1, w_raw, b, w_gain, eps)


@_gelu_split_ln128_fwd.register_fake
def _(
    fc1: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    out_shape = (*fc1.shape[:-1], fc1.shape[-1] // 2)
    m = fc1.numel() // fc1.shape[-1]
    return (
        torch.empty(out_shape, device=fc1.device, dtype=fc1.dtype),
        torch.empty(out_shape, device=fc1.device, dtype=fc1.dtype),
        torch.empty((m,), device=fc1.device, dtype=torch.float32),
        torch.empty((m,), device=fc1.device, dtype=torch.float32),
    )


@torch.library.custom_op("flashrelay_train::gelu_split_ln128_bwd", mutates_args=())
def _gelu_split_ln128_bwd(
    da: Tensor, dgn: Tensor, fc1: Tensor, mean: Tensor, rstd: Tensor, w_raw: Tensor, w_gain: float
) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().gelu_split_ln128_bwd(da, dgn, fc1, mean, rstd, w_raw, w_gain)


@_gelu_split_ln128_bwd.register_fake
def _(
    da: Tensor, dgn: Tensor, fc1: Tensor, mean: Tensor, rstd: Tensor, w_raw: Tensor, w_gain: float
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(fc1, memory_format=torch.contiguous_format),
        torch.empty_like(w_raw, memory_format=torch.contiguous_format),
        torch.empty_like(w_raw, memory_format=torch.contiguous_format),
    )


def _gelu_split_setup(ctx: Any, inputs: Any, output: Any) -> None:
    fc1, w_raw, _b, w_gain, _eps = inputs
    _a, _gn, mean, rstd = output
    ctx.save_for_backward(fc1, mean, rstd, w_raw)
    ctx.w_gain = w_gain
    # mean / rstd get no gradient: don't fill zero tensors for them
    ctx.set_materialize_grads(False)


def _gelu_split_backward(ctx: Any, da: Tensor | None, dgn: Tensor | None, _dm: Any, _dr: Any) -> tuple[Any, ...]:
    fc1, mean, rstd, w_raw = ctx.saved_tensors
    if da is None and dgn is None:
        return None, None, None, None, None
    out_shape = (*fc1.shape[:-1], fc1.shape[-1] // 2)
    if da is None:
        da = torch.zeros(out_shape, device=fc1.device, dtype=fc1.dtype)
    if dgn is None:
        dgn = torch.zeros(out_shape, device=fc1.device, dtype=fc1.dtype)
    dfc1, dw, db = _gelu_split_ln128_bwd(da, dgn, fc1, mean, rstd, w_raw, ctx.w_gain)
    return dfc1, dw, db, None, None


_gelu_split_ln128_fwd.register_autograd(_gelu_split_backward, setup_context=_gelu_split_setup)


def gelu_split_ln128(fc1: Tensor, w_raw: Tensor, b: Tensor, w_gain: float, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    a, gn, _, _ = _gelu_split_ln128_fwd(fc1, w_raw, b, w_gain, eps)
    return a, gn


# ---------------------------------------------------------------------------
# 4. Direct-NHWC GainDW3x3(gn) * a
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::dw3x3_mul_nhwc_fwd", mutates_args=())
def dw3x3_mul_nhwc(gn: Tensor, a: Tensor, weight: Tensor, bias: Tensor, dw_gain: float) -> Tensor:
    return _require_ext().dw3x3_mul_nhwc_fwd(gn, a, weight, bias, dw_gain)


@dw3x3_mul_nhwc.register_fake
def _(gn: Tensor, a: Tensor, weight: Tensor, bias: Tensor, dw_gain: float) -> Tensor:
    return torch.empty_like(gn, memory_format=torch.contiguous_format)


@torch.library.custom_op("flashrelay_train::dw3x3_mul_nhwc_bwd", mutates_args=())
def _dw3x3_mul_nhwc_bwd(
    dout: Tensor, gn: Tensor, a: Tensor, weight: Tensor, bias: Tensor, dw_gain: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return _require_ext().dw3x3_mul_nhwc_bwd(dout, gn, a, weight, bias, dw_gain)


@_dw3x3_mul_nhwc_bwd.register_fake
def _(
    dout: Tensor, gn: Tensor, a: Tensor, weight: Tensor, bias: Tensor, dw_gain: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(gn, memory_format=torch.contiguous_format),
        torch.empty_like(a, memory_format=torch.contiguous_format),
        torch.empty((gn.shape[-1], 1, 3, 3), device=weight.device, dtype=torch.float32),
        torch.empty((gn.shape[-1],), device=bias.device, dtype=torch.float32),
    )


def _dw3x3_setup(ctx: Any, inputs: Any, output: Any) -> None:
    gn, a, weight, bias, dw_gain = inputs
    ctx.save_for_backward(gn, a, weight, bias)
    ctx.dw_gain = dw_gain


def _dw3x3_backward(ctx: Any, dout: Tensor | None) -> tuple[Any, ...]:
    gn, a, weight, bias = ctx.saved_tensors
    if dout is None:
        return None, None, None, None, None
    dgn, da, dw, db = _dw3x3_mul_nhwc_bwd(dout, gn, a, weight, bias, ctx.dw_gain)
    return dgn, da, dw, db, None


dw3x3_mul_nhwc.register_autograd(_dw3x3_backward, setup_context=_dw3x3_setup)


# ---------------------------------------------------------------------------
# 5. QKVG Per-Row Weight Normalization & Coalesced Bias Sum
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::qkvg_wn_fwd", mutates_args=())
def qkvg_wn(w_raw: Tensor, wn_gain: Tensor, wn_scale: float, out_dtype_code: int) -> Tensor:
    return _require_ext().qkvg_wn_fwd(w_raw, wn_gain, wn_scale, out_dtype_code)


@qkvg_wn.register_fake
def _(w_raw: Tensor, wn_gain: Tensor, wn_scale: float, out_dtype_code: int) -> Tensor:
    dt = torch.bfloat16 if out_dtype_code == 0 else torch.float16
    return torch.empty(tuple(w_raw.shape), device=w_raw.device, dtype=dt)


@torch.library.custom_op("flashrelay_train::qkvg_wn_bwd", mutates_args=())
def _qkvg_wn_bwd(dw_eff: Tensor, w_raw: Tensor, wn_gain: Tensor, wn_scale: float) -> tuple[Tensor, Tensor]:
    return _require_ext().qkvg_wn_bwd(dw_eff, w_raw, wn_gain, wn_scale)


@_qkvg_wn_bwd.register_fake
def _(dw_eff: Tensor, w_raw: Tensor, wn_gain: Tensor, wn_scale: float) -> tuple[Tensor, Tensor]:
    return torch.empty_like(w_raw), torch.empty_like(wn_gain)


def _qkvg_wn_setup(ctx: Any, inputs: Any, output: Any) -> None:
    w_raw, wn_gain, wn_scale, _code = inputs
    ctx.save_for_backward(w_raw, wn_gain)
    ctx.wn_scale = wn_scale


def _qkvg_wn_backward(ctx: Any, dw_eff: Tensor | None) -> tuple[Any, ...]:
    w_raw, wn_gain = ctx.saved_tensors
    if dw_eff is None:
        return None, None, None, None
    dw_raw, dwn_gain = _qkvg_wn_bwd(dw_eff, w_raw, wn_gain, ctx.wn_scale)
    return dw_raw, dwn_gain, None, None


qkvg_wn.register_autograd(_qkvg_wn_backward, setup_context=_qkvg_wn_setup)


@torch.library.custom_op("flashrelay_train::bias_sum_bwd", mutates_args=())
def bias_sum_bwd(dy: Tensor) -> Tensor:
    return _require_ext().bias_sum_bwd(dy)


@bias_sum_bwd.register_fake
def _(dy: Tensor) -> Tensor:
    return torch.empty((dy.shape[-1],), device=dy.device, dtype=torch.float32)


@torch.library.custom_op("flashrelay_train::linear_bwd_dw_db", mutates_args=())
def linear_bwd_dw_db(dy: Tensor, x: Tensor, out_fp32: bool = False) -> tuple[Tensor, Tensor]:
    return _require_ext().linear_bwd_dw_db(dy, x, out_fp32)


@linear_bwd_dw_db.register_fake
def _(dy: Tensor, x: Tensor, out_fp32: bool = False) -> tuple[Tensor, Tensor]:
    out_dt = torch.float32 if out_fp32 else dy.dtype
    return (
        torch.empty((dy.shape[1], x.shape[1]), device=dy.device, dtype=out_dt),
        torch.empty((dy.shape[1],), device=dy.device, dtype=out_dt),
    )


# ---------------------------------------------------------------------------
# 5a. K / V centring around attention, and the positive gain bound
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::center_kv_fwd", mutates_args=())
def center_kv(k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """k and v [N, heads, L, 32] minus their mean over L, and v's mean (fp32)."""
    return _require_ext().center_kv_fwd(k, v)


@center_kv.register_fake
def _(k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty((*v.shape[:2], 1, 32), device=v.device, dtype=torch.float32),
    )


@torch.library.custom_op("flashrelay_train::center_kv_bwd", mutates_args=())
def _center_kv_bwd(dk: Tensor, dv: Tensor, dv_mean: Tensor) -> tuple[Tensor, Tensor]:
    return _require_ext().center_kv_bwd(dk, dv, dv_mean)


@_center_kv_bwd.register_fake
def _(dk: Tensor, dv: Tensor, dv_mean: Tensor) -> tuple[Tensor, Tensor]:
    del dv_mean
    return (
        torch.empty_like(dk, memory_format=torch.contiguous_format),
        torch.empty_like(dv, memory_format=torch.contiguous_format),
    )


def _center_kv_setup(ctx: Any, inputs: Any, output: Any) -> None:
    del output
    k = inputs[0]
    ctx.shape, ctx.dev, ctx.dt = tuple(k.shape), k.device, k.dtype


def _center_kv_backward(
    ctx: Any, dk: Tensor | None, dv: Tensor | None, dv_mean: Tensor | None
) -> tuple[Tensor, Tensor]:
    if dk is None:
        dk = torch.zeros(ctx.shape, device=ctx.dev, dtype=ctx.dt)
    if dv is None:
        dv = torch.zeros(ctx.shape, device=ctx.dev, dtype=ctx.dt)
    if dv_mean is None:
        dv_mean = torch.zeros((*ctx.shape[:2], 1, 32), device=ctx.dev, dtype=torch.float32)
    return _center_kv_bwd(dk, dv, dv_mean)


center_kv.register_autograd(_center_kv_backward, setup_context=_center_kv_setup)


@torch.library.custom_op("flashrelay_train::add_token_mean_fwd", mutates_args=())
def add_token_mean(x: Tensor, mean: Tensor) -> Tensor:
    """x [N, heads, L, 32] + mean [N, heads, 1, 32] (fp32), rounded to x's dtype."""
    return _require_ext().add_token_mean_fwd(x, mean)


@add_token_mean.register_fake
def _(x: Tensor, mean: Tensor) -> Tensor:
    del mean
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("flashrelay_train::add_token_mean_bwd", mutates_args=())
def _add_token_mean_bwd(dy: Tensor) -> Tensor:
    return _require_ext().add_token_mean_bwd(dy)


@_add_token_mean_bwd.register_fake
def _(dy: Tensor) -> Tensor:
    return torch.empty((*dy.shape[:2], 1, 32), device=dy.device, dtype=torch.float32)


def _add_token_mean_backward(ctx: Any, dy: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    del ctx
    return (None, None) if dy is None else (dy, _add_token_mean_bwd(dy))


add_token_mean.register_autograd(_add_token_mean_backward)


@torch.library.custom_op("flashrelay_train::pos_bound_gain_fwd", mutates_args=())
def pos_bound_gain(g: Tensor, lo: float, span: float, inv_slope: float, bias: float) -> Tensor:
    """lo + span * sigmoid((g - 1) * inv_slope + bias) (fp32)."""
    return _require_ext().pos_bound_gain_fwd(g, lo, span, inv_slope, bias)


@pos_bound_gain.register_fake
def _(g: Tensor, lo: float, span: float, inv_slope: float, bias: float) -> Tensor:
    del lo, span, inv_slope, bias
    return torch.empty_like(g, memory_format=torch.contiguous_format)


@torch.library.custom_op("flashrelay_train::pos_bound_gain_bwd", mutates_args=())
def _pos_bound_gain_bwd(dy: Tensor, g: Tensor, span: float, inv_slope: float, bias: float) -> Tensor:
    return _require_ext().pos_bound_gain_bwd(dy, g, span, inv_slope, bias)


@_pos_bound_gain_bwd.register_fake
def _(dy: Tensor, g: Tensor, span: float, inv_slope: float, bias: float) -> Tensor:
    del dy, span, inv_slope, bias
    return torch.empty_like(g, memory_format=torch.contiguous_format)


def _pos_bound_gain_setup(ctx: Any, inputs: Any, output: Any) -> None:
    del output
    g, _lo, *ctx.consts = inputs
    ctx.save_for_backward(g)


def _pos_bound_gain_backward(ctx: Any, dy: Tensor | None) -> tuple[Any, ...]:
    dg = None if dy is None else _pos_bound_gain_bwd(dy, ctx.saved_tensors[0], *ctx.consts)
    return dg, None, None, None, None


pos_bound_gain.register_autograd(_pos_bound_gain_backward, setup_context=_pos_bound_gain_setup)


# ---------------------------------------------------------------------------
# 5b. Custom FlashAttention-Style Tensor Core W8 (64x64, D=32) SDPA
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::w8_flash_fwd", mutates_args=())
def _w8_flash_fwd(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    return _require_ext().w8_flash_fwd(q, k, v, scale)


@_w8_flash_fwd.register_fake
def _(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    del k, v, scale
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty((q.shape[0], 64), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("flashrelay_train::w8_flash_bwd", mutates_args=())
def _w8_flash_bwd(
    q: Tensor, k: Tensor, v: Tensor, o: Tensor, do_t: Tensor, lse: Tensor, scale: float
) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().w8_flash_bwd(q, k, v, o, do_t, lse, scale)


@_w8_flash_bwd.register_fake
def _(
    q: Tensor, k: Tensor, v: Tensor, o: Tensor, do_t: Tensor, lse: Tensor, scale: float
) -> tuple[Tensor, Tensor, Tensor]:
    del o, do_t, lse, scale
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


def _w8_flash_setup(ctx: Any, inputs: Any, output: Any) -> None:
    q, k, v, scale = inputs
    o, lse = output
    ctx.save_for_backward(q, k, v, o, lse)
    ctx.scale = scale


def _w8_flash_backward(ctx: Any, do_t: Tensor | None, _dlse: Any) -> tuple[Any, ...]:
    q, k, v, o, lse = ctx.saved_tensors
    if do_t is None:
        return None, None, None, None
    dq, dk, dv = _w8_flash_bwd(q, k, v, o, do_t, lse, ctx.scale)
    return dq, dk, dv, None


_w8_flash_fwd.register_autograd(_w8_flash_backward, setup_context=_w8_flash_setup)


def w8_flash_attn(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    return _w8_flash_fwd(q, k, v, scale)[0]


# ---------------------------------------------------------------------------
# 6. Bifocal Standard Window Pack / Unpack+Gate
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::bifocal_pack_std_fwd", mutates_args=())
def bifocal_pack_std(
    qkvg: Tensor,
    pq_n: Tensor,
    pk_n: Tensor,
    pq_f: Tensor,
    pk_f: Tensor,
    n_near: int,
    near_shift: int,
    far_shift: int,
    qk_norm: bool = False,
    q_gain: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """qk_norm: apply the v2 per-head bounded Q/K norm (`_qk_bound_norm`) to qkvg inside the pack.
    q_gain: optional raw per-head gain parameter p [heads] (fp32); the normalized Q is scaled by
    4**tanh(p) (needs qk_norm). Its gradient is dL/dp."""
    return _require_ext().bifocal_pack_std_fwd(
        qkvg, pq_n, pk_n, pq_f, pk_f, n_near, near_shift, far_shift, qk_norm, q_gain
    )


@bifocal_pack_std.register_fake
def _(
    qkvg: Tensor,
    pq_n: Tensor,
    pk_n: Tensor,
    pq_f: Tensor,
    pk_f: Tensor,
    n_near: int,
    near_shift: int,
    far_shift: int,
    qk_norm: bool = False,
    q_gain: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, H, W, cq = qkvg.shape
    nht = cq // 112
    nf = nht - n_near
    ptn, pbn = _win_pad(H, 8, near_shift)
    pln, prn = _win_pad(W, 8, near_shift)
    nwn = B * ((H + ptn + pbn) // 8) * ((W + pln + prn) // 8)
    dev, dt = qkvg.device, qkvg.dtype
    q_n = torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt)
    k_n = torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt)
    v_n = torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt)
    if nf > 0:
        ptf, pbf = _win_pad(H, 32, far_shift)
        plf, prf = _win_pad(W, 32, far_shift)
        nwf = B * ((H + ptf + pbf) // 32) * ((W + plf + prf) // 32)
        q_f = torch.empty((nwf, nf, 1024, 32), device=dev, dtype=dt)
        k_f = torch.empty((nwf, nf, 1024, 32), device=dev, dtype=dt)
        v_f = torch.empty((nwf, nf, 1024, 32), device=dev, dtype=dt)
    else:
        q_f = torch.empty((0, 0, 1024, 32), device=dev, dtype=dt)
        k_f = torch.empty((0, 0, 1024, 32), device=dev, dtype=dt)
        v_f = torch.empty((0, 0, 1024, 32), device=dev, dtype=dt)
    gate = torch.empty((B, H, W, 32 * nht), device=dev, dtype=dt)
    return q_n, k_n, v_n, q_f, k_f, v_f, gate


@torch.library.custom_op("flashrelay_train::bifocal_pack_std_bwd", mutates_args=())
def _bifocal_pack_std_bwd(
    dq_n: Tensor,
    dk_n: Tensor,
    dv_n: Tensor,
    dq_f: Tensor,
    dk_f: Tensor,
    dv_f: Tensor,
    dgate: Tensor,
    B: int,
    H: int,
    W: int,
    n_near: int,
    near_shift: int,
    far_shift: int,
    qkvg: Tensor,
    qk_norm: bool,
    q_gain: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _require_ext().bifocal_pack_std_bwd(
        dq_n, dk_n, dv_n, dq_f, dk_f, dv_f, dgate, B, H, W, n_near, near_shift, far_shift, qkvg, qk_norm, q_gain
    )


@_bifocal_pack_std_bwd.register_fake
def _(
    dq_n: Tensor,
    dk_n: Tensor,
    dv_n: Tensor,
    dq_f: Tensor,
    dk_f: Tensor,
    dv_f: Tensor,
    dgate: Tensor,
    B: int,
    H: int,
    W: int,
    n_near: int,
    near_shift: int,
    far_shift: int,
    qkvg: Tensor,
    qk_norm: bool,
    q_gain: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    nht = dgate.shape[-1] // 32
    nf = nht - n_near
    dev, dt = dgate.device, dgate.dtype
    return (
        torch.empty((B, H, W, 112 * nht), device=dev, dtype=dt),
        torch.empty((n_near, 64, 8), device=dev, dtype=torch.float32),
        torch.empty((n_near, 64, 8), device=dev, dtype=torch.float32),
        torch.empty((nf, 1024, 8), device=dev, dtype=torch.float32),
        torch.empty((nf, 1024, 8), device=dev, dtype=torch.float32),
        torch.empty((nht if q_gain is not None else 0,), device=dev, dtype=torch.float32),
    )


def _bp_std_setup(ctx: Any, inputs: Any, output: Any) -> None:
    qkvg, _pqn, _pkn, _pqf, _pkf, n_near, near_shift, far_shift = inputs[:8]
    ctx.qk_norm = bool(inputs[8]) if len(inputs) > 8 else False
    q_gain = inputs[9] if len(inputs) > 9 else None
    ctx.has_gain = q_gain is not None
    if ctx.qk_norm:
        # the norm backward needs the pre-norm Q/K (and the Q gain)
        ctx.save_for_backward(qkvg, *((q_gain,) if ctx.has_gain else ()))
    ctx.shape = (qkvg.shape[0], qkvg.shape[1], qkvg.shape[2])
    ctx.nht = qkvg.shape[3] // 112
    ctx.meta = (n_near, near_shift, far_shift)
    ctx.dev = qkvg.device
    ctx.dt = qkvg.dtype


def _bp_std_backward(
    ctx: Any, dq_n: Tensor | None, dk_n: Tensor | None, dv_n: Tensor | None,
    dq_f: Tensor | None, dk_f: Tensor | None, dv_f: Tensor | None, dgate: Tensor | None
) -> tuple[Any, ...]:
    B, H, W = ctx.shape
    n_near, near_shift, far_shift = ctx.meta
    nf = ctx.nht - n_near
    dev, dt = ctx.dev, ctx.dt
    ptn, pbn = _win_pad(H, 8, near_shift)
    pln, prn = _win_pad(W, 8, near_shift)
    nwn = B * ((H + ptn + pbn) // 8) * ((W + pln + prn) // 8)
    if dq_n is None: dq_n = torch.zeros((nwn, n_near, 64, 32), device=dev, dtype=dt)
    if dk_n is None: dk_n = torch.zeros((nwn, n_near, 64, 32), device=dev, dtype=dt)
    if dv_n is None: dv_n = torch.zeros((nwn, n_near, 64, 32), device=dev, dtype=dt)
    if nf > 0:
        ptf, pbf = _win_pad(H, 32, far_shift)
        plf, prf = _win_pad(W, 32, far_shift)
        nwf = B * ((H + ptf + pbf) // 32) * ((W + plf + prf) // 32)
        if dq_f is None: dq_f = torch.zeros((nwf, nf, 1024, 32), device=dev, dtype=dt)
        if dk_f is None: dk_f = torch.zeros((nwf, nf, 1024, 32), device=dev, dtype=dt)
        if dv_f is None: dv_f = torch.zeros((nwf, nf, 1024, 32), device=dev, dtype=dt)
    else:
        z = torch.empty((0, 0, 1024, 32), device=dev, dtype=dt)
        dq_f = dk_f = dv_f = z
    if dgate is None:
        dgate = torch.zeros((B, H, W, 32 * ctx.nht), device=dev, dtype=dt)
    qkvg = ctx.saved_tensors[0] if ctx.qk_norm else torch.empty(0, device=dev, dtype=dt)
    q_gain = ctx.saved_tensors[1] if ctx.has_gain else None
    dqkvg, dpq_n, dpk_n, dpq_f, dpk_f, dgain = _bifocal_pack_std_bwd(
        dq_n, dk_n, dv_n, dq_f, dk_f, dv_f, dgate, B, H, W, n_near, near_shift, far_shift, qkvg, ctx.qk_norm,
        q_gain,
    )
    return (
        dqkvg, dpq_n, dpk_n, (dpq_f if nf > 0 else None), (dpk_f if nf > 0 else None), None, None, None, None,
        (dgain if ctx.has_gain else None),
    )


bifocal_pack_std.register_autograd(_bp_std_backward, setup_context=_bp_std_setup)


@torch.library.custom_op("flashrelay_train::bifocal_unpack_gate_std_fwd", mutates_args=())
def bifocal_unpack_gate_std(
    o_near: Tensor, o_far: Tensor, gate: Tensor, n_near: int, near_shift: int, far_shift: int
) -> Tensor:
    return _require_ext().bifocal_unpack_gate_std_fwd(o_near, o_far, gate, n_near, near_shift, far_shift)


@bifocal_unpack_gate_std.register_fake
def _(o_near: Tensor, o_far: Tensor, gate: Tensor, n_near: int, near_shift: int, far_shift: int) -> Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op("flashrelay_train::bifocal_unpack_gate_std_bwd", mutates_args=())
def _bifocal_unpack_gate_std_bwd(
    dgated: Tensor, o_near: Tensor, o_far: Tensor, gate: Tensor, n_near: int, near_shift: int, far_shift: int
) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().bifocal_unpack_gate_std_bwd(dgated, o_near, o_far, gate, n_near, near_shift, far_shift)


@_bifocal_unpack_gate_std_bwd.register_fake
def _(
    dgated: Tensor, o_near: Tensor, o_far: Tensor, gate: Tensor, n_near: int, near_shift: int, far_shift: int
) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(o_near), torch.empty_like(o_far), torch.empty_like(gate)


def _bug_std_setup(ctx: Any, inputs: Any, output: Any) -> None:
    o_near, o_far, gate, n_near, near_shift, far_shift = inputs
    ctx.save_for_backward(o_near, o_far, gate)
    ctx.meta = (n_near, near_shift, far_shift)


def _bug_std_backward(ctx: Any, dgated: Tensor | None) -> tuple[Any, ...]:
    o_near, o_far, gate = ctx.saved_tensors
    n_near, near_shift, far_shift = ctx.meta
    if dgated is None:
        return None, None, None, None, None, None
    do_near, do_far, dgate = _bifocal_unpack_gate_std_bwd(dgated, o_near, o_far, gate, n_near, near_shift, far_shift)
    return do_near, (do_far if n_near < gate.shape[-1] // 32 else None), dgate, None, None, None


bifocal_unpack_gate_std.register_autograd(_bug_std_backward, setup_context=_bug_std_setup)


# ---------------------------------------------------------------------------
# 7. Compact Shifted W32 Bifocal Pack / Unpack+Gate
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::bifocal_pack_w32compact_fwd", mutates_args=())
def bifocal_pack_w32compact(
    qkvg: Tensor,
    pq_n: Tensor,
    pk_n: Tensor,
    pq_f: Tensor,
    pk_f: Tensor,
    n_near: int,
    near_shift: int,
    qk_norm: bool = False,
    q_gain: Tensor | None = None,
) -> list[Tensor]:
    """qk_norm: apply the v2 per-head bounded Q/K norm (`_qk_bound_norm`) to qkvg inside the pack.
    q_gain: optional raw per-head gain parameter p [heads] (fp32); the normalized Q is scaled by
    4**tanh(p) (needs qk_norm). Its gradient is dL/dp."""
    return _require_ext().bifocal_pack_w32compact_fwd(
        qkvg, pq_n, pk_n, pq_f, pk_f, n_near, near_shift, qk_norm, q_gain
    )


@bifocal_pack_w32compact.register_fake
def _(
    qkvg: Tensor, pq_n: Tensor, pk_n: Tensor, pq_f: Tensor, pk_f: Tensor, n_near: int, near_shift: int,
    qk_norm: bool = False, q_gain: Tensor | None = None,
) -> list[Tensor]:
    B, H, W, cq = qkvg.shape
    nht = cq // 112
    nf = nht - n_near
    ptn, pbn = _win_pad(H, 8, near_shift)
    pln, prn = _win_pad(W, 8, near_shift)
    nwn = B * ((H + ptn + pbn) // 8) * ((W + pln + prn) // 8)
    nhf, nwf = H // 32 + 1, W // 32 + 1
    n_c = B * 4
    n_e = B * (2 * (nhf - 2) + 2 * (nwf - 2))
    n_i = B * ((nhf - 2) * (nwf - 2))
    dev, dt = qkvg.device, qkvg.dtype
    return [
        torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt),
        torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt),
        torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt),
        torch.empty((n_c, nf, 256, 32), device=dev, dtype=dt),
        torch.empty((n_c, nf, 1024, 32), device=dev, dtype=dt),
        torch.empty((n_c, nf, 1024, 32), device=dev, dtype=dt),
        torch.empty((n_e, nf, 512, 32), device=dev, dtype=dt),
        torch.empty((n_e, nf, 1024, 32), device=dev, dtype=dt),
        torch.empty((n_e, nf, 1024, 32), device=dev, dtype=dt),
        torch.empty((n_i, nf, 1024, 32), device=dev, dtype=dt),
        torch.empty((n_i, nf, 1024, 32), device=dev, dtype=dt),
        torch.empty((n_i, nf, 1024, 32), device=dev, dtype=dt),
        torch.empty((B, H, W, 32 * nht), device=dev, dtype=dt),
    ]


@torch.library.custom_op("flashrelay_train::bifocal_pack_w32compact_bwd", mutates_args=())
def _bifocal_pack_w32compact_bwd(
    dq_n: Tensor, dk_n: Tensor, dv_n: Tensor,
    dq_c: Tensor, dk_c: Tensor, dv_c: Tensor,
    dq_e: Tensor, dk_e: Tensor, dv_e: Tensor,
    dq_i: Tensor, dk_i: Tensor, dv_i: Tensor,
    dgate: Tensor,
    B: int, H: int, W: int, n_near: int, near_shift: int,
    qkvg: Tensor, qk_norm: bool, q_gain: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _require_ext().bifocal_pack_w32compact_bwd(
        dq_n, dk_n, dv_n, dq_c, dk_c, dv_c, dq_e, dk_e, dv_e, dq_i, dk_i, dv_i, dgate,
        B, H, W, n_near, near_shift, qkvg, qk_norm, q_gain,
    )


@_bifocal_pack_w32compact_bwd.register_fake
def _(
    dq_n: Tensor, dk_n: Tensor, dv_n: Tensor,
    dq_c: Tensor, dk_c: Tensor, dv_c: Tensor,
    dq_e: Tensor, dk_e: Tensor, dv_e: Tensor,
    dq_i: Tensor, dk_i: Tensor, dv_i: Tensor,
    dgate: Tensor,
    B: int, H: int, W: int, n_near: int, near_shift: int,
    qkvg: Tensor, qk_norm: bool, q_gain: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    nht = dgate.shape[-1] // 32
    nf = nht - n_near
    dev, dt = dgate.device, dgate.dtype
    return (
        torch.empty((B, H, W, 112 * nht), device=dev, dtype=dt),
        torch.empty((n_near, 64, 8), device=dev, dtype=torch.float32),
        torch.empty((n_near, 64, 8), device=dev, dtype=torch.float32),
        torch.empty((nf, 1024, 8), device=dev, dtype=torch.float32),
        torch.empty((nf, 1024, 8), device=dev, dtype=torch.float32),
        torch.empty((nht if q_gain is not None else 0,), device=dev, dtype=torch.float32),
    )


def _bp_comp_setup(ctx: Any, inputs: Any, output: Any) -> None:
    qkvg, _pqn, _pkn, _pqf, _pkf, n_near, near_shift = inputs[:7]
    ctx.qk_norm = bool(inputs[7]) if len(inputs) > 7 else False
    q_gain = inputs[8] if len(inputs) > 8 else None
    ctx.has_gain = q_gain is not None
    if ctx.qk_norm:
        # the norm backward needs the pre-norm Q/K (and the Q gain)
        ctx.save_for_backward(qkvg, *((q_gain,) if ctx.has_gain else ()))
    ctx.shape = (qkvg.shape[0], qkvg.shape[1], qkvg.shape[2])
    ctx.nht = qkvg.shape[3] // 112
    ctx.meta = (n_near, near_shift)
    ctx.dev = qkvg.device
    ctx.dt = qkvg.dtype


def _bp_comp_backward(ctx: Any, grads: list[Tensor | None]) -> tuple[Any, ...]:
    B, H, W = ctx.shape
    n_near, near_shift = ctx.meta
    nf = ctx.nht - n_near
    dev, dt = ctx.dev, ctx.dt
    ptn, pbn = _win_pad(H, 8, near_shift)
    pln, prn = _win_pad(W, 8, near_shift)
    nwn = B * ((H + ptn + pbn) // 8) * ((W + pln + prn) // 8)
    nhf, nwf = H // 32 + 1, W // 32 + 1
    n_c = B * 4
    n_e = B * (2 * (nhf - 2) + 2 * (nwf - 2))
    n_i = B * ((nhf - 2) * (nwf - 2))
    shapes = [
        (nwn, n_near, 64, 32), (nwn, n_near, 64, 32), (nwn, n_near, 64, 32),
        (n_c, nf, 256, 32), (n_c, nf, 1024, 32), (n_c, nf, 1024, 32),
        (n_e, nf, 512, 32), (n_e, nf, 1024, 32), (n_e, nf, 1024, 32),
        (n_i, nf, 1024, 32), (n_i, nf, 1024, 32), (n_i, nf, 1024, 32),
        (B, H, W, 32 * ctx.nht),
    ]
    g = [t if t is not None else torch.zeros(sh, device=dev, dtype=dt) for t, sh in zip(grads, shapes)]
    qkvg = ctx.saved_tensors[0] if ctx.qk_norm else torch.empty(0, device=dev, dtype=dt)
    q_gain = ctx.saved_tensors[1] if ctx.has_gain else None
    dqkvg, dpq_n, dpk_n, dpq_f, dpk_f, dgain = _bifocal_pack_w32compact_bwd(
        g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10], g[11], g[12],
        B, H, W, n_near, near_shift, qkvg, ctx.qk_norm, q_gain,
    )
    return dqkvg, dpq_n, dpk_n, dpq_f, dpk_f, None, None, None, (dgain if ctx.has_gain else None)


bifocal_pack_w32compact.register_autograd(_bp_comp_backward, setup_context=_bp_comp_setup)


@torch.library.custom_op("flashrelay_train::bifocal_unpack_gate_w32compact_fwd", mutates_args=())
def bifocal_unpack_gate_w32compact(
    o_near: Tensor, o_c: Tensor, o_e: Tensor, o_i: Tensor, gate: Tensor, n_near: int, near_shift: int
) -> Tensor:
    return _require_ext().bifocal_unpack_gate_w32compact_fwd(o_near, o_c, o_e, o_i, gate, n_near, near_shift)


@bifocal_unpack_gate_w32compact.register_fake
def _(o_near: Tensor, o_c: Tensor, o_e: Tensor, o_i: Tensor, gate: Tensor, n_near: int, near_shift: int) -> Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op("flashrelay_train::bifocal_unpack_gate_w32compact_bwd", mutates_args=())
def _bifocal_unpack_gate_w32compact_bwd(
    dgated: Tensor, o_near: Tensor, o_c: Tensor, o_e: Tensor, o_i: Tensor, gate: Tensor, n_near: int, near_shift: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _require_ext().bifocal_unpack_gate_w32compact_bwd(dgated, o_near, o_c, o_e, o_i, gate, n_near, near_shift)


@_bifocal_unpack_gate_w32compact_bwd.register_fake
def _(
    dgated: Tensor, o_near: Tensor, o_c: Tensor, o_e: Tensor, o_i: Tensor, gate: Tensor, n_near: int, near_shift: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(o_near),
        torch.empty_like(o_c),
        torch.empty_like(o_e),
        torch.empty_like(o_i),
        torch.empty_like(gate),
    )


def _bug_comp_setup(ctx: Any, inputs: Any, output: Any) -> None:
    o_near, o_c, o_e, o_i, gate, n_near, near_shift = inputs
    ctx.save_for_backward(o_near, o_c, o_e, o_i, gate)
    ctx.meta = (n_near, near_shift)


def _bug_comp_backward(ctx: Any, dgated: Tensor | None) -> tuple[Any, ...]:
    o_near, o_c, o_e, o_i, gate = ctx.saved_tensors
    n_near, near_shift = ctx.meta
    if dgated is None:
        return None, None, None, None, None, None, None
    do_n, do_c, do_e, do_i, dgate = _bifocal_unpack_gate_w32compact_bwd(
        dgated, o_near, o_c, o_e, o_i, gate, n_near, near_shift
    )
    return do_n, do_c, do_e, do_i, dgate, None, None


bifocal_unpack_gate_w32compact.register_autograd(_bug_comp_backward, setup_context=_bug_comp_setup)


# ---------------------------------------------------------------------------
# 7b. v2 per-head bounded Q/K norm on a whole qkvg row (paths that need it before packing)
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::qk_bound_norm_fwd", mutates_args=())
def qk_bound_norm(qkvg: Tensor) -> Tensor:
    """`_qk_bound_norm` in one pass: each head's 24 Q and K channels normalized, V and gate copied."""
    return _require_ext().qk_bound_norm_fwd(qkvg)


@qk_bound_norm.register_fake
def _(qkvg: Tensor) -> Tensor:
    return torch.empty_like(qkvg, memory_format=torch.contiguous_format)


@torch.library.custom_op("flashrelay_train::qk_bound_norm_bwd", mutates_args=())
def _qk_bound_norm_bwd(dy: Tensor, qkvg: Tensor) -> Tensor:
    return _require_ext().qk_bound_norm_bwd(dy, qkvg)


@_qk_bound_norm_bwd.register_fake
def _(dy: Tensor, qkvg: Tensor) -> Tensor:
    return torch.empty_like(dy, memory_format=torch.contiguous_format)


def _qkbn_setup(ctx: Any, inputs: Any, output: Any) -> None:
    ctx.save_for_backward(inputs[0])


def _qkbn_backward(ctx: Any, dy: Tensor | None) -> Tensor | None:
    if dy is None:
        return None
    (qkvg,) = ctx.saved_tensors
    return _qk_bound_norm_bwd(dy, qkvg)


qk_bound_norm.register_autograd(_qkbn_backward, setup_context=_qkbn_setup)


@torch.library.custom_op("flashrelay_train::qk_bound_norm_gain_fwd", mutates_args=())
def qk_bound_norm_gain(qkvg: Tensor, q_gain: Tensor) -> Tensor:
    """`qk_bound_norm`, then each head's normalized Q scaled by 4**tanh(q_gain) (q_gain: raw [heads], fp32)."""
    return _require_ext().qk_bound_norm_gain_fwd(qkvg, q_gain)


@qk_bound_norm_gain.register_fake
def _(qkvg: Tensor, q_gain: Tensor) -> Tensor:
    return torch.empty_like(qkvg, memory_format=torch.contiguous_format)


@torch.library.custom_op("flashrelay_train::qk_bound_norm_gain_bwd", mutates_args=())
def _qk_bound_norm_gain_bwd(dy: Tensor, qkvg: Tensor, q_gain: Tensor) -> tuple[Tensor, Tensor]:
    return _require_ext().qk_bound_norm_gain_bwd(dy, qkvg, q_gain)


@_qk_bound_norm_gain_bwd.register_fake
def _(dy: Tensor, qkvg: Tensor, q_gain: Tensor) -> tuple[Tensor, Tensor]:
    return (
        torch.empty_like(dy, memory_format=torch.contiguous_format),
        torch.empty((qkvg.shape[-1] // 112,), device=dy.device, dtype=torch.float32),
    )


def _qkbng_setup(ctx: Any, inputs: Any, output: Any) -> None:
    ctx.save_for_backward(inputs[0], inputs[1])


def _qkbng_backward(ctx: Any, dy: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    if dy is None:
        return None, None
    qkvg, q_gain = ctx.saved_tensors
    return _qk_bound_norm_gain_bwd(dy, qkvg, q_gain)


qk_bound_norm_gain.register_autograd(_qkbng_backward, setup_context=_qkbng_setup)


def _channels_innermost(x: Tensor, cdim: int) -> Tensor:
    """torch.compile may pick another memory layout than the traced one, so check when the kernel runs."""
    return x.contiguous(memory_format=torch.contiguous_format if cdim == 3 else torch.channels_last)


@torch.library.custom_op("flashrelay_train::rms_cond_fwd", mutates_args=())
def rms_cond(x: Tensor, cdim: int) -> Tensor:
    """v2 RMS conditioning x * rsqrt(1 + mean_c(x^2)) over channel dim `cdim` (3: NHWC, 1: NCHW in
    channels_last memory), C = 64 or 128, bf16/fp16; same results as the PyTorch `_rms_cond_*`."""
    return _require_ext().rms_cond_fwd(_channels_innermost(x, cdim), cdim)


@rms_cond.register_fake
def _(x: Tensor, cdim: int) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("flashrelay_train::rms_cond_bwd", mutates_args=())
def _rms_cond_bwd(dy: Tensor, x: Tensor, cdim: int) -> Tensor:
    return _require_ext().rms_cond_bwd(_channels_innermost(dy, cdim), _channels_innermost(x, cdim), cdim)


@_rms_cond_bwd.register_fake
def _(dy: Tensor, x: Tensor, cdim: int) -> Tensor:
    return torch.empty_like(x)


def _rmsc_setup(ctx: Any, inputs: Any, output: Any) -> None:
    ctx.save_for_backward(inputs[0])
    ctx.cdim = inputs[1]


def _rmsc_backward(ctx: Any, dy: Tensor | None) -> tuple[Tensor | None, None]:
    if dy is None:
        return None, None
    (x,) = ctx.saved_tensors
    fmt = torch.contiguous_format if ctx.cdim == 3 else torch.channels_last
    return _rms_cond_bwd(dy.contiguous(memory_format=fmt), x, ctx.cdim), None


rms_cond.register_autograd(_rmsc_backward, setup_context=_rmsc_setup)


# ---------------------------------------------------------------------------
# 8. Flash-IET Rotated Pack / Unpack+Gate + Seed Mass + Fourier Factors
# ---------------------------------------------------------------------------
@torch.library.custom_op("flashrelay_train::iet_pack_rot_fwd", mutates_args=())
def iet_pack_rot(
    qkvg: Tensor,
    tile_ids: Tensor,
    pq_n: Tensor,
    pk_n: Tensor,
    pq_loc: Tensor,
    pk_loc: Tensor,
    cy: Tensor,
    sy: Tensor,
    cx: Tensor,
    sx: Tensor,
    n_near: int,
    near_shift: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _require_ext().iet_pack_rot_fwd(
        qkvg, tile_ids, pq_n, pk_n, pq_loc, pk_loc, cy, sy, cx, sx, n_near, near_shift
    )


@iet_pack_rot.register_fake
def _(
    qkvg: Tensor, tile_ids: Tensor, pq_n: Tensor, pk_n: Tensor, pq_loc: Tensor, pk_loc: Tensor,
    cy: Tensor, sy: Tensor, cx: Tensor, sx: Tensor, n_near: int, near_shift: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, H, W, cq = qkvg.shape
    nht = cq // 112
    nf = nht - n_near
    ptn, pbn = _win_pad(H, 8, near_shift)
    pln, prn = _win_pad(W, 8, near_shift)
    nwn = B * ((H + ptn + pbn) // 8) * ((W + pln + prn) // 8)
    th = (H + (16 - H % 16) % 16) // 16
    tw = (W + (16 - W % 16) % 16) // 16
    nt = th * tw
    dev, dt = qkvg.device, qkvg.dtype
    return (
        torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt),
        torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt),
        torch.empty((nwn, n_near, 64, 32), device=dev, dtype=dt),
        torch.empty((B * nf * nt, 1, 256, 32), device=dev, dtype=dt),
        torch.empty((B * nf * nt, 1, 1024, 32), device=dev, dtype=dt),
        torch.empty((B * nf * nt, 1, 1024, 32), device=dev, dtype=dt),
        torch.empty((B, H, W, 32 * nht), device=dev, dtype=dt),
    )


@torch.library.custom_op("flashrelay_train::iet_pack_rot_bwd", mutates_args=())
def _iet_pack_rot_bwd(
    dq_n: Tensor, dk_n: Tensor, dv_n: Tensor,
    dq_iet: Tensor, dk_iet: Tensor, dv_iet: Tensor,
    dgate: Tensor, tile_ids: Tensor, pk_loc: Tensor,
    cy: Tensor, sy: Tensor, cx: Tensor, sx: Tensor,
    B: int, H: int, W: int, n_near: int, near_shift: int,
) -> list[Tensor]:
    return _require_ext().iet_pack_rot_bwd(
        dq_n, dk_n, dv_n, dq_iet, dk_iet, dv_iet, dgate, tile_ids, pk_loc,
        cy, sy, cx, sx, B, H, W, n_near, near_shift,
    )


@_iet_pack_rot_bwd.register_fake
def _(
    dq_n: Tensor, dk_n: Tensor, dv_n: Tensor,
    dq_iet: Tensor, dk_iet: Tensor, dv_iet: Tensor,
    dgate: Tensor, tile_ids: Tensor, pk_loc: Tensor,
    cy: Tensor, sy: Tensor, cx: Tensor, sx: Tensor,
    B: int, H: int, W: int, n_near: int, near_shift: int,
) -> list[Tensor]:
    nht = dgate.shape[-1] // 32
    nf = nht - n_near
    dev, dt = dgate.device, dgate.dtype
    return [
        torch.empty((B, H, W, 112 * nht), device=dev, dtype=dt),
        torch.empty((n_near, 64, 8), device=dev, dtype=torch.float32),
        torch.empty((n_near, 64, 8), device=dev, dtype=torch.float32),
        torch.empty((nf, 256, 8), device=dev, dtype=torch.float32),
        torch.empty((nf, 256, 8), device=dev, dtype=torch.float32),
        torch.empty_like(cy),
        torch.empty_like(sy),
        torch.empty_like(cx),
        torch.empty_like(sx),
    ]


def _iet_pack_setup(ctx: Any, inputs: Any, output: Any) -> None:
    qkvg, tile_ids, _pqn, _pkn, _pql, pk_loc, cy, sy, cx, sx, n_near, near_shift = inputs
    ctx.save_for_backward(tile_ids, pk_loc, cy, sy, cx, sx)
    ctx.shape = (qkvg.shape[0], qkvg.shape[1], qkvg.shape[2])
    ctx.nht = qkvg.shape[3] // 112
    ctx.meta = (n_near, near_shift)
    ctx.dev = qkvg.device
    ctx.dt = qkvg.dtype


def _iet_pack_backward(
    ctx: Any, dq_n: Tensor | None, dk_n: Tensor | None, dv_n: Tensor | None,
    dq_iet: Tensor | None, dk_iet: Tensor | None, dv_iet: Tensor | None, dgate: Tensor | None
) -> tuple[Any, ...]:
    tile_ids, pk_loc, cy, sy, cx, sx = ctx.saved_tensors
    B, H, W = ctx.shape
    n_near, near_shift = ctx.meta
    nf = ctx.nht - n_near
    dev, dt = ctx.dev, ctx.dt
    ptn, pbn = _win_pad(H, 8, near_shift)
    pln, prn = _win_pad(W, 8, near_shift)
    nwn = B * ((H + ptn + pbn) // 8) * ((W + pln + prn) // 8)
    th = (H + (16 - H % 16) % 16) // 16
    tw = (W + (16 - W % 16) % 16) // 16
    nt = th * tw
    if dq_n is None: dq_n = torch.zeros((nwn, n_near, 64, 32), device=dev, dtype=dt)
    if dk_n is None: dk_n = torch.zeros((nwn, n_near, 64, 32), device=dev, dtype=dt)
    if dv_n is None: dv_n = torch.zeros((nwn, n_near, 64, 32), device=dev, dtype=dt)
    if dq_iet is None: dq_iet = torch.zeros((B * nf * nt, 1, 256, 32), device=dev, dtype=dt)
    if dk_iet is None: dk_iet = torch.zeros((B * nf * nt, 1, 1024, 32), device=dev, dtype=dt)
    if dv_iet is None: dv_iet = torch.zeros((B * nf * nt, 1, 1024, 32), device=dev, dtype=dt)
    if dgate is None: dgate = torch.zeros((B, H, W, 32 * ctx.nht), device=dev, dtype=dt)
    dqkvg, dpq_n, dpk_n, dpq_loc, dpk_loc, dcy, dsy, dcx, dsx = _iet_pack_rot_bwd(
        dq_n, dk_n, dv_n, dq_iet, dk_iet, dv_iet, dgate, tile_ids, pk_loc, cy, sy, cx, sx,
        B, H, W, n_near, near_shift,
    )
    return dqkvg, None, dpq_n, dpk_n, dpq_loc, dpk_loc, dcy, dsy, dcx, dsx, None, None


iet_pack_rot.register_autograd(_iet_pack_backward, setup_context=_iet_pack_setup)


@torch.library.custom_op("flashrelay_train::iet_unpack_gate_fwd", mutates_args=())
def iet_unpack_gate(o_near: Tensor, o_iet: Tensor, gate: Tensor, n_near: int, near_shift: int) -> Tensor:
    return _require_ext().iet_unpack_gate_fwd(o_near, o_iet, gate, n_near, near_shift)


@iet_unpack_gate.register_fake
def _(o_near: Tensor, o_iet: Tensor, gate: Tensor, n_near: int, near_shift: int) -> Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op("flashrelay_train::iet_unpack_gate_bwd", mutates_args=())
def _iet_unpack_gate_bwd(
    dgated: Tensor, o_near: Tensor, o_iet: Tensor, gate: Tensor, n_near: int, near_shift: int
) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().iet_unpack_gate_bwd(dgated, o_near, o_iet, gate, n_near, near_shift)


@_iet_unpack_gate_bwd.register_fake
def _(
    dgated: Tensor, o_near: Tensor, o_iet: Tensor, gate: Tensor, n_near: int, near_shift: int
) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(o_near), torch.empty_like(o_iet), torch.empty_like(gate)


def _iet_ug_setup(ctx: Any, inputs: Any, output: Any) -> None:
    o_near, o_iet, gate, n_near, near_shift = inputs
    ctx.save_for_backward(o_near, o_iet, gate)
    ctx.meta = (n_near, near_shift)


def _iet_ug_backward(ctx: Any, dgated: Tensor | None) -> tuple[Any, ...]:
    o_near, o_iet, gate = ctx.saved_tensors
    n_near, near_shift = ctx.meta
    if dgated is None:
        return None, None, None, None, None
    do_near, do_iet, dgate = _iet_unpack_gate_bwd(dgated, o_near, o_iet, gate, n_near, near_shift)
    return do_near, do_iet, dgate, None, None


iet_unpack_gate.register_autograd(_iet_ug_backward, setup_context=_iet_ug_setup)


@torch.library.custom_op("flashrelay_train::iet_scores_to_masses", mutates_args=())
def iet_scores_to_masses(scores: Tensor) -> Tensor:
    return _require_ext().iet_scores_to_masses(scores)


@iet_scores_to_masses.register_fake
def _(scores: Tensor) -> Tensor:
    return torch.empty((scores.shape[0], 4), device=scores.device, dtype=torch.float32)


@torch.library.custom_op("flashrelay_train::iet_qk_to_masses", mutates_args=())
def iet_qk_to_masses(q_iet: Tensor, k_iet: Tensor, scale: float) -> Tensor:
    return _require_ext().iet_qk_to_masses(q_iet, k_iet, scale)


@iet_qk_to_masses.register_fake
def _(q_iet: Tensor, k_iet: Tensor, scale: float) -> Tensor:
    return torch.empty((q_iet.shape[0], 4), device=q_iet.device, dtype=torch.float32)


@torch.library.custom_op("flashrelay_train::signed_permute128_fwd", mutates_args=())
def _signed_permute128_fwd(x: Tensor, perm_idx: Tensor, inv_perm_idx: Tensor, perm_sgn: Tensor) -> Tensor:
    del inv_perm_idx
    return _require_ext().signed_permute128_fwd(x, perm_idx, perm_sgn)


@_signed_permute128_fwd.register_fake
def _(x: Tensor, perm_idx: Tensor, inv_perm_idx: Tensor, perm_sgn: Tensor) -> Tensor:
    del perm_idx, inv_perm_idx, perm_sgn
    return torch.empty(x.shape, device=x.device, dtype=x.dtype)


@torch.library.custom_op("flashrelay_train::signed_permute128_bwd", mutates_args=())
def _signed_permute128_bwd(dy: Tensor, inv_perm_idx: Tensor, perm_sgn: Tensor) -> Tensor:
    return _require_ext().signed_permute128_bwd(dy, inv_perm_idx, perm_sgn)


@_signed_permute128_bwd.register_fake
def _(dy: Tensor, inv_perm_idx: Tensor, perm_sgn: Tensor) -> Tensor:
    del inv_perm_idx, perm_sgn
    return torch.empty(dy.shape, device=dy.device, dtype=dy.dtype)


def _signed_perm_setup(ctx: Any, inputs: Any, output: Any) -> None:
    _x, _perm_idx, inv_perm_idx, perm_sgn = inputs
    del output
    ctx.save_for_backward(inv_perm_idx, perm_sgn)


def _signed_perm_backward(ctx: Any, dy: Tensor | None) -> tuple[Any, ...]:
    inv_perm_idx, perm_sgn = ctx.saved_tensors
    if dy is None:
        return None, None, None, None
    return _signed_permute128_bwd(dy, inv_perm_idx, perm_sgn), None, None, None


_signed_permute128_fwd.register_autograd(_signed_perm_backward, setup_context=_signed_perm_setup)


def signed_permute128(x: Tensor, perm_idx: Tensor, inv_perm_idx: Tensor, perm_sgn: Tensor) -> Tensor:
    return _signed_permute128_fwd(x, perm_idx, inv_perm_idx, perm_sgn)


@torch.library.custom_op("flashrelay_train::fourier_factors_rect_fwd", mutates_args=())
def fourier_factors_rect(
    coords: Tensor, freq: Tensor, a_raw: Tensor, b_raw: Tensor,
    amp_gain: float, content: float, amp_bound: float,
) -> tuple[Tensor, Tensor]:
    return _require_ext().fourier_factors_rect_fwd(coords, freq, a_raw, b_raw, amp_gain, content, amp_bound)


@fourier_factors_rect.register_fake
def _(
    coords: Tensor, freq: Tensor, a_raw: Tensor, b_raw: Tensor,
    amp_gain: float, content: float, amp_bound: float,
) -> tuple[Tensor, Tensor]:
    return (
        torch.empty((freq.shape[0], coords.shape[0], 8), device=freq.device, dtype=torch.float32),
        torch.empty((freq.shape[0], coords.shape[0], 8), device=freq.device, dtype=torch.float32),
    )


@torch.library.custom_op("flashrelay_train::fourier_factors_rect_bwd", mutates_args=())
def _fourier_factors_rect_bwd(
    dpq: Tensor, dpk: Tensor, coords: Tensor, freq: Tensor, a_raw: Tensor, b_raw: Tensor,
    amp_gain: float, content: float, amp_bound: float,
) -> tuple[Tensor, Tensor, Tensor]:
    return _require_ext().fourier_factors_rect_bwd(dpq, dpk, coords, freq, a_raw, b_raw, amp_gain, content, amp_bound)


@_fourier_factors_rect_bwd.register_fake
def _(
    dpq: Tensor, dpk: Tensor, coords: Tensor, freq: Tensor, a_raw: Tensor, b_raw: Tensor,
    amp_gain: float, content: float, amp_bound: float,
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        torch.empty_like(freq, dtype=torch.float32),
        torch.empty_like(a_raw, dtype=torch.float32),
        torch.empty_like(b_raw, dtype=torch.float32),
    )


def _fourier_rect_setup(ctx: Any, inputs: Any, output: Any) -> None:
    coords, freq, a_raw, b_raw, amp_gain, content, amp_bound = inputs
    ctx.save_for_backward(coords, freq, a_raw, b_raw)
    ctx.meta = (amp_gain, content, amp_bound)


def _fourier_rect_backward(ctx: Any, dpq: Tensor | None, dpk: Tensor | None) -> tuple[Any, ...]:
    coords, freq, a_raw, b_raw = ctx.saved_tensors
    amp_gain, content, amp_bound = ctx.meta
    if dpq is None and dpk is None:
        return None, None, None, None, None, None, None
    h, length = freq.shape[0], coords.shape[0]
    if dpq is None:
        dpq = torch.zeros((h, length, 8), device=freq.device, dtype=torch.float32)
    if dpk is None:
        dpk = torch.zeros((h, length, 8), device=freq.device, dtype=torch.float32)
    dfreq, da_raw, db_raw = _fourier_factors_rect_bwd(
        dpq, dpk, coords, freq, a_raw, b_raw, amp_gain, content, amp_bound
    )
    return None, dfreq, da_raw, db_raw, None, None, None


fourier_factors_rect.register_autograd(_fourier_rect_backward, setup_context=_fourier_rect_setup)


def _register_inductor_fallbacks() -> None:
    """Register explicit Inductor fallback lowerings for all flashrelay_train custom ops.

    Avoids PyTorch 2.11's eager implicit-fallback debug stringification (`operator_str`),
    which otherwise traverses deep chained ExternKernel graphs exponentially during compile.
    """
    try:
        from torch._inductor.lowering import make_fallback

        ns = torch.ops.flashrelay_train
        for name in dir(ns):
            if name.startswith("_"):
                continue
            op_pkt = getattr(ns, name)
            if hasattr(op_pkt, "default"):
                make_fallback(op_pkt.default, warn=False)
    except Exception:
        pass


_register_inductor_fallbacks()
