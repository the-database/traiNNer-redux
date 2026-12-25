"""FlashRelay with its body at the full input size, wider and deeper, for quality at higher scales.

FlashRelay (github.com/Rift73/FlashRelay, MIT, see flashrelay_arch.py) packs 2x2 input pixels into
each token and is built for speed at 2x. This variant keeps its blocks (bifocal W8 + W32 attention
with stationary Fourier bias, tile-routed Flash-IET blocks, the regional token dictionary, the
synthesis stage with taps, the bounded training parameterization) and changes the frame around them:

- one token per input pixel, so no 2x2 packing and no second packed stream to undo it;
- `dim` (32 channels a head) and `depth` (the blocks of every group and of the synthesis stage
  repeated) set the size;
- a half-size path of 128 channels beside the body for wide context: fed after groups 0, 2 and 4,
  two bifocal blocks each time (their W32 windows cover 64 input pixels), returned after 2 and 4;
- a pixel-shuffle upsampler (`Upsampler`, on its own so it can be replaced) over a bicubic skip.

`prepare_for_export()` folds the training parameterization of an eval copy into plain weights.

Mixed-precision CUDA training at 128 or 192 channels runs on FlashRelay's fused kernels
(traiNNer/ops/flashrelay_accel.py) when they are built, and on plain PyTorch otherwise.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

from traiNNer.utils.registry import ARCH_REGISTRY

try:
    from traiNNer.ops import flashrelay_accel as _accel
except (ImportError, AttributeError, RuntimeError):  # unsupported PyTorch build
    _accel = None

_RGB_MEAN = (0.4488, 0.4371, 0.4040)
_AMP_BOUND = 2.0
_SQRT_2 = math.sqrt(2.0)
_SLOW_GAIN = 4.0
_RESIDUAL_SPECTRAL_CAP = 2.0
_TAIL_SPECTRAL_CAP = 4.0
_GAIN_LO = 0.1
_GAIN_SPAN = 2.5 - _GAIN_LO
_GAIN_INV_SLOPE = 1.0 / 0.5625
_GAIN_BIAS = math.log(0.6)
_ATD_GATE_BOUND = 3.0
_ATD_TAU_MAX = 16.0
_ATD_TAU_INIT = math.log(4.0 / (_ATD_TAU_MAX - 4.0))

# Per block: near heads of 4 (scaled to the width by `_near_heads`), near shift, far shift, Flash-IET role.
_Spec = tuple[int, int, bool, str]
_TRUNK_SPECS: tuple[tuple[_Spec, ...], ...] = (
    (
        (4, 0, False, ""), (2, 4, True, ""), (2, 0, False, ""), (2, 4, False, ""),
        (2, 0, True, ""), (2, 4, False, ""), (2, 0, True, ""),
    ),
    (
        (2, 0, False, ""), (2, 4, True, ""), (2, 0, False, "smooth"), (2, 4, False, ""),
        (2, 0, True, ""), (2, 4, False, ""),
    ),
    (
        (2, 0, False, ""), (2, 4, True, ""), (2, 0, False, "seed"), (2, 4, False, "reuse"),
        (2, 0, True, ""), (2, 4, False, "explore"), (2, 0, True, ""),
    ),
    (
        (2, 0, False, ""), (2, 4, True, ""), (2, 0, False, ""), (2, 4, False, ""),
        (2, 0, True, ""), (2, 4, False, ""),
    ),
    (
        (2, 0, False, ""), (2, 4, True, ""), (1, 0, False, ""), (1, 0, True, ""),
        (2, 4, False, "seed"), (1, 0, True, ""), (2, 4, False, "explore"),
    ),
)  # fmt: skip
_TRUNK_MID_CONV = (0, 2)
# The synthesis stage in the four parts its taps end.
_SYNTH_SPECS: tuple[tuple[_Spec, ...], ...] = (
    ((2, 0, False, "seed"), (2, 4, False, "reuse"), (1, 0, True, ""), (1, 4, False, "")),
    ((2, 0, False, "explore"), (2, 4, False, "reuse"), (1, 0, True, ""), (1, 4, False, "")),
    ((2, 0, False, ""), (2, 4, False, ""), (2, 0, True, ""), (1, 4, False, "")),
    ((2, 0, False, ""),),
)  # fmt: skip
_PAIR_SPECS: tuple[_Spec, ...] = ((2, 0, False, ""), (2, 4, True, ""))
_SIDE = 128


_SDPA_OPS = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,  # noqa: SLF001
    torch.ops.aten._scaled_dot_product_efficient_attention.default,  # noqa: SLF001
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,  # noqa: SLF001
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,  # noqa: SLF001
)

# Fixed 16-neighbor seed pool for Flash-IET (8 immediate + 8 dilated tile probes).
_SEED_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-3, -3),
    (-3, 3),
    (3, -3),
    (3, 3),
)
_SEED_LOC_LAMBDA = 0.12
_EXPLORE_LOC_LAMBDA = 0.04


def _selective_checkpoint_policy(
    ctx: Any, op: Any, *args: Any, **kwargs: Any
) -> CheckpointPolicy:
    del ctx, args, kwargs
    # Recompute SDPA forward inside backward so (Q, K_c, V_c, O, LSE) always
    # come from one numerically identical execution; saving forward O/LSE with
    # recomputed centered keys can overflow exp(S_recomp - LSE_saved) under compile.
    if op in _SDPA_OPS:
        return CheckpointPolicy.MUST_RECOMPUTE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _run_selective_ckpt(
    fn: Any, *args: Any, policy: Any = _selective_checkpoint_policy
) -> Any:
    first = args[0]
    ctx_mgr: Any = nullcontext()
    if not torch.compiler.is_compiling() and torch.is_autocast_enabled(
        first.device.type
    ):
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


def _mirror_pad_bhwc(x: Tensor, top: int, bottom: int, left: int, right: int) -> Tensor:
    """Deterministic NHWC reflection padding."""
    h, w = x.shape[1], x.shape[2]
    if top > 0 or bottom > 0:
        parts: list[Tensor] = []
        if top > 0:
            parts.append(
                x[:, 1 : top + 1, :, :].flip(1)
                if h > top
                else x[:, :1, :, :].expand(-1, top, -1, -1)
            )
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
            parts.append(
                x[:, :, 1 : left + 1, :].flip(2)
                if w > left
                else x[:, :, :1, :].expand(-1, -1, left, -1)
            )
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


def _rms_cond_nhwc(x: Tensor) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) in FP32 (NHWC)."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        m2 = xf.square().mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(1.0 + m2)
    return y.to(x.dtype)


def _qk_bound_norm(qkvg: Tensor) -> Tensor:
    """Per-token, per-head bounded Q/K content normalization before Fourier concat and IET routing."""
    n_qk = (
        qkvg.shape[-1] * 3 // 7
    )  # q and k: 24 + 24 of a head's 24 + 24 + 32 (v) + 32 (gate)
    qk = qkvg[..., :n_qk]
    vg = qkvg[..., n_qk:]
    with torch.amp.autocast(device_type=qkvg.device.type, enabled=False):
        qkf = qk.float().view(*qk.shape[:-1], n_qk // 24, 24)
        m2 = qkf.square().mean(dim=-1, keepdim=True)
        inv = _SQRT_2 * torch.rsqrt(1.0 + m2)
        qk_hat = (qkf * inv).reshape_as(qk).to(qkvg.dtype)
    return torch.cat((qk_hat, vg), dim=-1)


def _pos_bound_gain(g: Tensor) -> Tensor:
    """Strictly positive smooth gain bound in (0.1, 2.5) with exact f(1)=1, f'(1)=1."""
    return _GAIN_LO + _GAIN_SPAN * torch.sigmoid(
        (g - 1.0) * _GAIN_INV_SLOPE + _GAIN_BIAS
    )


def _apply_smooth_q_w32(
    qkvg: Tensor,
    y: Tensor,
    gate_lin: nn.Linear,
    head_idx: int,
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
                gate_lin.bias.float(),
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


def _spectral_bound_weight(w_raw: Tensor, rho: float) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||Conv_W||_{2->2} <= rho (folded at export)."""
    with torch.amp.autocast(device_type=w_raw.device.type, enabled=False):
        wf = w_raw.float()
        u = _schatten8_conv_norm(wf)
        r = u / rho
        m = torch.maximum(torch.ones_like(r), r)
        denom = m * ((1.0 / m).pow(8) + (r / m).pow(8)).pow(0.125)
        w_eff = wf / denom
    return w_eff.to(w_raw.dtype)


class LayerNorm32(nn.LayerNorm):
    """Channel LayerNorm computed in FP32 and returned in the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__(dim, eps=eps)

    def forward(self, input: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=input.device.type, enabled=False):
            y = F.layer_norm(
                input.float(),
                self.normalized_shape,
                self.weight.float(),
                self.bias.float(),
                self.eps,
            )
        return y.to(input.dtype)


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


class BifocalBlock(nn.Module):
    """Split-head attention block: W8 near heads and W32 (or tile-routed) far heads, 32 channels a head."""

    def __init__(
        self,
        dim: int,
        n_near: int,
        near_shift: int = 0,
        far_shift: bool = False,
        far_window: int = 32,
        smooth_q: bool = False,
    ) -> None:
        super().__init__()
        heads = dim // 32
        if dim % 32 or not 1 <= n_near <= heads:
            raise ValueError(
                f"Unsupported BifocalBlock geometry dim={dim}, n_near={n_near}"
            )
        self.dim = dim
        self.n_near = n_near
        self.n_far = heads - n_near
        self.qk_all = heads * 24
        self.near_shift = near_shift
        self.far_shift = far_shift
        self.scale = 1.0 / math.sqrt(24)
        if smooth_q and (self.n_far == 0 or far_shift):
            raise ValueError("smooth_q needs far heads without a shift")
        # the first far head's queries blended with their window's mean
        self.smooth_q_gate = nn.Linear(dim, 1) if smooth_q else None
        # how flashrelay_accel reads the block
        self.smooth_q_far_head = 0 if smooth_q else None
        self.qk_norm = True
        self.bounded_wn = True

        self.norm1 = LayerNorm32(dim)
        self.qkvg = nn.Linear(dim, 2 * self.qk_all + 2 * dim)
        self.wn_gain: nn.Parameter | None = nn.Parameter(
            torch.ones(2 * self.qk_all + dim)
        )
        self.proj = nn.Linear(dim, dim)

        self.near_pos = StationaryFourierPos2D(n_near, 8, 8, init_low_amp=0.42)
        self.far_pos = (
            StationaryFourierPos2D(
                self.n_far, far_window, far_window, init_low_amp=0.08
            )
            if self.n_far
            else None
        )

        self.norm2 = LayerNorm32(dim)
        self.ffn = SpatialGatedFFN(dim, dim)

    def effective_wn_gain(self) -> Tensor | None:
        return None if self.wn_gain is None else _pos_bound_gain(self.wn_gain.float())

    def folded_qkvg(self) -> Tensor:
        """qkvg's weight with the per-row Q / K / gate weight norms applied (fp32)."""
        wf = self.qkvg.weight.float()
        g = self.effective_wn_gain()
        if g is None:
            return wf
        a, b = 2 * self.qk_all, 2 * self.qk_all + self.dim
        rows = torch.linalg.vector_norm(wf, dim=1).clamp_min(1e-6)
        return torch.cat(
            (
                wf[:a] * (g[:a] / rows[:a])[:, None],
                wf[a:b],
                wf[b:] * (g[a:] / rows[b:])[:, None],
            )
        )

    def project_qkvg(self, y: Tensor) -> Tensor:
        w = (
            self.qkvg.weight
            if self.wn_gain is None
            else self.folded_qkvg().to(self.qkvg.weight.dtype)
        )
        return _qk_bound_norm(F.linear(y, w, self.qkvg.bias))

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

    def attend_near(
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

    def attend_far(self, q_c: Tensor, k_c: Tensor, v: Tensor, h: int, w: int) -> Tensor:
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
        qkvg = self.project_qkvg(y)
        if self.smooth_q_gate is not None:
            qkvg = _apply_smooth_q_w32(
                qkvg,
                y,
                self.smooth_q_gate,
                self.n_near,
            )
        q_all, k_all, v_all, gate = qkvg.split(
            (self.qk_all, self.qk_all, self.dim, self.dim), dim=-1
        )
        if self.n_far == 0:
            o = self.attend_near(q_all, k_all, v_all, h, w)
        else:
            qn_d, qf_d = self.n_near * 24, self.n_far * 24
            vn_d, vf_d = self.n_near * 32, self.n_far * 32
            q_n, q_f = q_all.split((qn_d, qf_d), dim=-1)
            k_n, k_f = k_all.split((qn_d, qf_d), dim=-1)
            v_n, v_f = v_all.split((vn_d, vf_d), dim=-1)
            o_near = self.attend_near(q_n, k_n, v_n, h, w)
            o_far = self.attend_far(q_f, k_f, v_f, h, w)
            o = torch.cat((o_near, o_far), dim=-1)
        z = x + self.proj(o * torch.sigmoid(gate))
        return z + self.ffn(self.norm2(z))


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

        dy_vals = (
            torch.arange(-(max_th - 1), max_th, device=dev, dtype=torch.float32) * 16.0
        )
        dx_vals = (
            torch.arange(-(max_tw - 1), max_tw, device=dev, dtype=torch.float32) * 16.0
        )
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
    exact_ties: bool = True,
) -> Tensor:
    """Deterministic top-3 donor tile selection with exact lexicographic tie-breaking plus self."""
    del exact_ties  # flashrelay_accel passes it; ties are always exact here
    bsz, nf, nt, n_cand = cand_ids.shape
    dev = cand_ids.device
    valid = cand_ids >= 0
    safe_ids = cand_ids.clamp_min(0)

    eq_prev = safe_ids.unsqueeze(-1) == safe_ids.unsqueeze(-2)
    tri = torch.tril(
        torch.ones(n_cand, n_cand, device=dev, dtype=torch.bool), diagonal=-1
    )
    is_dup = (eq_prev & tri & valid.unsqueeze(-2)).any(dim=-1)
    q_self = torch.arange(nt, device=dev, dtype=torch.long).view(1, 1, nt, 1)
    valid = valid & (~is_dup) & (safe_ids != q_self)

    flat_dk = dk.reshape(bsz * nf, nt, 24)
    flat_ids = safe_ids.reshape(bsz * nf, nt * n_cand)
    cand_dk = torch.gather(
        flat_dk, 1, flat_ids.unsqueeze(-1).expand(-1, -1, 24)
    ).reshape(bsz, nf, nt, n_cand, 24)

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
    """_SEED_OFFSETS on `dev`, copied once: a recorded CUDA graph can't copy from the CPU."""
    offs = _SEED_OFFSETS_CACHE.get(dev)
    if offs is None:
        offs = torch.tensor(_SEED_OFFSETS, device=dev, dtype=torch.long)
        if dev.type == "cuda":
            _SEED_OFFSETS_CACHE[dev] = offs
    return offs


@torch.no_grad()
def _route_seed_tiles(dq: Tensor, dk: Tensor, th: int, tw: int) -> Tensor:
    bsz, nf, nt, _ = dq.shape
    dev = dq.device
    q_idx = torch.arange(nt, device=dev, dtype=torch.long)
    qy = (q_idx // tw).unsqueeze(-1)
    qx = (q_idx % tw).unsqueeze(-1)
    offs = _get_seed_offsets(dev)
    cy = qy + offs[:, 0].unsqueeze(0)
    cx = qx + offs[:, 1].unsqueeze(0)
    in_bounds = (cy >= 0) & (cy < th) & (cx >= 0) & (cx < tw)
    cids = torch.where(
        in_bounds, cy * tw + cx, cy.clamp(0, th - 1) * tw + cx.clamp(0, tw - 1)
    )
    cand_ids = cids.view(1, 1, nt, 16).expand(bsz, nf, nt, 16)
    return _select_top3_lex(dq, dk, cand_ids, tw, _SEED_LOC_LAMBDA)


@torch.no_grad()
def _route_explore_tiles(
    dq: Tensor,
    dk: Tensor,
    seed_ids: Tensor,
    seed_mass: Tensor,
    tw: int,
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
    return _select_top3_lex(dq, dk, cand_ids, tw, _EXPLORE_LOC_LAMBDA)


@torch.no_grad()
def _compute_tile_masses(
    q_full: Tensor, k_full: Tensor, scale: float, chunk_tiles: int = 128
) -> Tensor:
    m_tot = q_full.shape[0]
    dev = q_full.device
    masses = torch.empty((m_tot, 4), device=dev, dtype=torch.float32)
    for s in range(0, m_tot, chunk_tiles):
        e = min(s + chunk_tiles, m_tot)
        qc = q_full[s:e].float() * scale
        kc = k_full[s:e].float()
        lse = torch.empty((e - s, 4, 256), device=dev, dtype=torch.float32)
        for slot in range(4):
            lse[:, slot] = torch.logsumexp(
                torch.bmm(qc, kc[:, slot].transpose(1, 2)), dim=-1
            )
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
            tile_ids = _route_seed_tiles(dq, dk, th, tw)
        elif role == "explore":
            assert seed_state is not None
            tile_ids = _route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw)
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


def _run_iet_block(
    blk: BifocalBlock,
    x: Tensor,
    role: str,
    seed_state: tuple[Tensor, Tensor] | None,
    reuse_ids: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    h, w = x.shape[1], x.shape[2]
    y = blk.norm1(x)
    qkvg = blk.project_qkvg(y)
    q_all, k_all, v_all, gate = qkvg.split(
        (blk.qk_all, blk.qk_all, blk.dim, blk.dim), dim=-1
    )
    qn_d, qf_d = blk.n_near * 24, blk.n_far * 24
    vn_d, vf_d = blk.n_near * 32, blk.n_far * 32
    q_n, q_f = q_all.split((qn_d, qf_d), dim=-1)
    k_n, k_f = k_all.split((qn_d, qf_d), dim=-1)
    v_n, v_f = v_all.split((vn_d, vf_d), dim=-1)
    o_near = blk.attend_near(q_n, k_n, v_n, h, w)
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
    qkvg = blk.project_qkvg(y)
    qn_d, qf_d = blk.n_near * 24, nf * 24
    q_c = qkvg[..., qn_d : qn_d + qf_d]
    k_c = qkvg[..., blk.qk_all + qn_d : blk.qk_all + qn_d + qf_d]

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
        tile_ids = _route_seed_tiles(dq, dk, th, tw)
        bn = bsz * nf
        flat_ids = tile_ids.reshape(bn, nt * 4)
        k_sel = torch.gather(
            k_t.reshape(bn, nt, 256 * 24),
            1,
            flat_ids.unsqueeze(-1).expand(-1, -1, 256 * 24),
        ).reshape(bsz, nf, nt, 4, 256, 24)
        assert blk.far_pos is not None
        pq_loc, pk_loc, cy, sy, cx, sx = _fourier_local_and_axis(blk.far_pos, th, tw)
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
        tile_ids = _route_explore_tiles(dq, dk, seed_state[0], seed_state[1], tw)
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
        return (
            _run_selective_ckpt(partial(_run_iet_block_reuse_only, blk), x, reuse_ids),
            seed_state,
            reuse_ids,
        )
    out_seed_state, tile_ids = _route_iet_no_grad(blk, x, role, seed_state)
    out = _run_selective_ckpt(partial(_run_iet_block_reuse_only, blk), x, tile_ids)
    return out, out_seed_state, tile_ids


class RegionalFlashATD(nn.Module):
    """Zero-sort 64-atom soft-clustering dictionary aggregated over 3x3 of 32x32 tiles."""

    def __init__(self, dim: int, n_slots: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        self.gate_folded = False

        d_init = torch.randn(n_slots, dim)
        d_init = d_init / d_init.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.dict_key_init: Tensor
        self.dict_val_init: Tensor
        self.register_buffer("dict_key_init", d_init)
        self.dict_key_delta = nn.Parameter(torch.zeros(n_slots, dim))

        self.register_buffer("dict_val_init", torch.randn(n_slots, dim) * 0.02)
        self.dict_val_delta = nn.Parameter(torch.zeros(n_slots, dim))

        self.tau_pool_raw = nn.Parameter(torch.full((1,), _ATD_TAU_INIT))
        self.tau_read_raw = nn.Parameter(torch.full((1,), _ATD_TAU_INIT))
        self.gate = nn.Parameter(torch.full((dim,), 1.0 / 32.0))

    def effective_params(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dk = self.dict_key_init.float() + self.dict_key_delta.float()
        dk_hat = dk / dk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dv = self.dict_val_init.float() + self.dict_val_delta.float()
        s_pool = _ATD_TAU_MAX * torch.sigmoid(self.tau_pool_raw.float())
        s_read = _ATD_TAU_MAX * torch.sigmoid(self.tau_read_raw.float())
        g_eff = self.gate.float()
        if not self.gate_folded:
            g_eff = _ATD_GATE_BOUND * torch.tanh(g_eff / _ATD_GATE_BOUND)
        return dk_hat, dv, s_pool, s_read, g_eff

    @torch.no_grad()
    def fold_gate(self) -> None:
        if not self.gate_folded:
            self.gate.copy_(self.effective_params()[4])
            self.gate_folded = True

    def forward(self, x: Tensor) -> Tensor:
        accel = _fused(x, self.training)
        if accel is not None:
            return accel._fast_atd_forward(self, x, sys.modules[__name__])  # noqa: SLF001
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


class GainDWConv2d(nn.Conv2d):
    dw_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input,
            self.weight * self.dw_gain,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class GainConv2d(nn.Conv2d):
    w_gain: float = _SLOW_GAIN

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input,
            self.weight * self.w_gain,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class BoundedLayerNorm32(LayerNorm32):
    """Smoothly bounded LayerNorm scale (folded into plain LayerNorm32 on export)."""

    def effective_weight(self) -> Tensor:
        return _pos_bound_gain(self.weight.float())

    def forward(self, input: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=input.device.type, enabled=False):
            w_eff = self.effective_weight()
            y = F.layer_norm(
                input.float(),
                self.normalized_shape,
                w_eff,
                self.bias.float(),
                self.eps,
            )
        return y.to(input.dtype)


class SpectralConv2d(nn.Conv2d):
    """Training-only Schatten-8 spectral-bounded Conv2d (folded losslessly into nn.Conv2d on export)."""

    spectral_rho: float = _RESIDUAL_SPECTRAL_CAP

    def effective_weight(self) -> Tensor:
        return _spectral_bound_weight(self.weight, float(self.spectral_rho))

    def forward(self, input: Tensor) -> Tensor:
        return F.conv2d(
            input,
            self.effective_weight(),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class GainFarFourierPos2D(StationaryFourierPos2D):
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


def _near_heads(dim: int, n_near: int) -> int:
    """`n_near` of FlashRelay's 4 heads at this width, rounded up."""
    return -(-n_near * (dim // 32) // 4)


def _fused(x: Tensor, training: bool) -> Any:
    """flashrelay_accel if its kernels can train on `x` (NHWC), else None."""
    ok = (
        training
        and _accel is not None
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[-1] in (128, 192)
        and _accel.is_available()
    )
    return _accel if ok else None


def _conv_skip(conv: nn.Module, x: Tensor, training: bool = False) -> Tensor:
    accel = _fused(x, training)
    if accel is not None:
        return accel._conv_skip(conv, x, sys.modules[__name__])  # noqa: SLF001
    return x + conv(_rms_cond_nhwc(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def _become(m: nn.Module, cls: Any) -> None:
    m.__class__ = cls


class BlockChain(nn.Module):
    """Bifocal blocks in order, the tile-routed ones handing their routing on. `mid_conv`: a residual
    3x3 conv after the third block."""

    def __init__(
        self, dim: int, specs: Sequence[_Spec], mid_conv: bool = False
    ) -> None:
        super().__init__()
        self.roles = [role if role != "smooth" else "" for *_, role in specs]
        self.blocks = nn.ModuleList(
            BifocalBlock(
                dim,
                _near_heads(dim, n_near),
                near_shift,
                far_shift,
                far_window=64 if role in ("seed", "reuse", "explore") else 32,
                smooth_q=role == "smooth",
            )
            for n_near, near_shift, far_shift, role in specs
        )
        self.mid_conv = nn.Conv2d(dim, dim, 3, padding=1) if mid_conv else None

    def tapped(self, x: Tensor, taps: Sequence[int], check: bool) -> list[Tensor]:
        """The outputs of the blocks at `taps`."""
        accel = _fused(x, self.training)
        if accel is not None:
            return accel.run_chain(self, x, taps, check, sys.modules[__name__])
        out = []
        seed_state: tuple[Tensor, Tensor] | None = None
        reuse_ids: Tensor | None = None
        for i, (blk, role) in enumerate(zip(self.blocks, self.roles, strict=True)):
            assert isinstance(blk, BifocalBlock)
            if role:
                run = _run_iet_block_ckpt if check else _run_iet_block
                x, seed_state, reuse_ids = run(blk, x, role, seed_state, reuse_ids)
            else:
                x = _run_selective_ckpt(blk, x) if check else blk(x)
            if self.mid_conv is not None and i == 2:
                x = _conv_skip(self.mid_conv, x)
            if i in taps:
                out.append(x)
        return out

    def forward(self, x: Tensor, check: bool = False) -> Tensor:
        return self.tapped(x, (len(self.blocks) - 1,), check)[0]


class Group(nn.Module):
    """A chain of blocks and a residual 3x3 conv."""

    def __init__(self, dim: int, specs: Sequence[_Spec], mid_conv: bool) -> None:
        super().__init__()
        self.chain = BlockChain(dim, specs, mid_conv)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x: Tensor, check: bool = False) -> Tensor:
        return _conv_skip(self.conv, self.chain(x, check), self.training)


class SideStage(nn.Module):
    """One step of the half-size path: take the body's features in, a conv, two bifocal blocks, and
    (`back`) an update for the body."""

    def __init__(self, dim: int, back: bool) -> None:
        super().__init__()
        self.norm_x = LayerNorm32(dim)
        self.proj_x = nn.Linear(dim, _SIDE // 4)
        self.conv_s = nn.Conv2d(_SIDE, _SIDE, 3, padding=1)
        self.pair = BlockChain(_SIDE, _PAIR_SPECS)
        self.rev_proj = nn.Linear(_SIDE // 4, dim) if back else None

    def forward(
        self, s: Tensor, x: Tensor, check: bool = False
    ) -> tuple[Tensor, Tensor]:
        j = F.pixel_unshuffle(self.proj_x(self.norm_x(x)).permute(0, 3, 1, 2), 2)
        s = s + j.permute(0, 2, 3, 1)
        s = s + self.conv_s(_rms_cond_nhwc(F.gelu(s)).permute(0, 3, 1, 2)).permute(
            0, 2, 3, 1
        )
        s = self.pair(s, check)
        if self.rev_proj is not None:
            up = F.pixel_shuffle(s.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
            x = x + self.rev_proj(up)
        return s, x


class Upsampler(nn.Module):
    """Features (NCHW, input size) to the RGB residual at `scale`: 2x (or one 3x) pixel shuffles."""

    def __init__(self, dim: int, scale: int, feats: int = 64) -> None:
        super().__init__()
        steps = {1: (), 2: (2,), 3: (3,), 4: (2, 2), 8: (2, 2, 2)}.get(scale)
        if steps is None:
            raise ValueError(f"Unsupported scale {scale}; choose 1, 2, 3, 4 or 8")
        self.before = nn.Conv2d(dim, feats, 3, padding=1)
        self.steps = tuple(steps)
        self.ups = nn.ModuleList(
            nn.Conv2d(feats, feats * r * r, 3, padding=1) for r in steps
        )
        self.last = nn.Conv2d(feats, 3, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.leaky_relu(self.before(x), 0.01)
        for r, conv in zip(self.steps, self.ups, strict=True):
            x = F.pixel_shuffle(conv(x), r)
        return self.last(x)


class FlashRelayFull(nn.Module):
    """FlashRelay's body at the input size, `dim` wide and `depth` times as deep."""

    def __init__(
        self,
        scale: int = 4,
        dim: int = 192,
        depth: int = 1,
        use_check: bool = False,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.dim = dim
        self.use_check = use_check
        if use_check and _accel is not None:
            _accel.enable_checkpoint_compile()
        self._folded = False
        self.mean: Tensor
        self.register_buffer(
            "mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False
        )

        self.stem_full = nn.Conv2d(3, 16, 3, padding=1)
        self.stem = nn.Conv2d(3 + 16, dim, 3, padding=1)
        self.stem_side = nn.Conv2d((3 + 16) * 4, _SIDE, 3, padding=1)

        self.groups = nn.ModuleList(
            nn.ModuleList(
                Group(dim, specs, gi in _TRUNK_MID_CONV) for _ in range(depth)
            )
            for gi, specs in enumerate(_TRUNK_SPECS)
        )
        self.sides = nn.ModuleDict(
            {
                "0": SideStage(dim, False),
                "2": SideStage(dim, True),
                "4": SideStage(dim, True),
            }
        )
        self.atd = RegionalFlashATD(dim)

        self.mid_conv_synth = nn.Conv2d(dim, dim, 3, padding=1)
        self.chart_d = nn.Linear(dim, dim, bias=False)
        self.chart_e = nn.Linear(16, dim, bias=False)
        specs = [spec for part in _SYNTH_SPECS for spec in part * depth]
        ends = [sum(len(p) for p in _SYNTH_SPECS[: i + 1]) for i in range(4)]
        self.synth = BlockChain(dim, specs)
        self.synth_taps = tuple(depth * n - 1 for n in ends)
        self.synth_0 = nn.Linear(dim, dim, bias=False)
        self.synth_1 = nn.Linear(dim, dim, bias=False)
        self.synth_2 = nn.Linear(dim, dim, bias=False)
        self.theta = nn.Parameter(torch.zeros(1))
        self.conv_synth = nn.Conv2d(dim, dim, 3, padding=1)
        self.conv_after = nn.Conv2d(dim, dim, 3, padding=1)
        self.refine = BlockChain(dim, _PAIR_SPECS)
        self.upsampler = Upsampler(dim, scale)

        self._init_weights()
        self._add_training_gains()

    @torch.no_grad()
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:  # pyright: ignore[reportUnnecessaryComparison]
                    nn.init.zeros_(m.bias)
        zero: list[nn.Module] = [self.mid_conv_synth, self.conv_synth]
        for m in self.modules():
            if isinstance(m, Group):
                zero.append(m.conv)
            elif isinstance(m, BlockChain) and m.mid_conv is not None:
                zero.append(m.mid_conv)
            elif isinstance(m, BifocalBlock) and m.smooth_q_gate is not None:
                zero.append(m.smooth_q_gate)
            elif isinstance(m, SideStage) and m.rev_proj is not None:
                # a 1/32 share of the path from the start, so that its first backward isn't empty
                nn.init.normal_(
                    m.rev_proj.weight, std=1.0 / (32.0 * math.sqrt(_SIDE // 4))
                )
        for m in zero:
            for p in m.parameters():
                nn.init.zeros_(p)
        for m in (self.chart_d, self.synth_0, self.synth_1, self.synth_2):
            nn.init.eye_(m.weight)
        eye = torch.eye(16) / _SQRT_2
        self.chart_e.weight.copy_(torch.cat((eye, -eye)).repeat(self.dim // 32, 1))

    @torch.no_grad()
    def _add_training_gains(self) -> None:
        """FlashRelay's bounded training parameterization: a 4x gain on the low fan-in weights, bounded
        LayerNorm scales and spectral caps on the residual convs. Folded by `prepare_for_export`."""
        capped: list[nn.Module] = [self.mid_conv_synth, self.conv_synth]
        for m in list(self.modules()):
            if isinstance(m, SpatialGatedFFN):
                m.dw.weight.div_(_SLOW_GAIN)
                _become(m.dw, GainDWConv2d)
            elif isinstance(m, BifocalBlock) and m.far_pos is not None:
                m.far_pos.amplitude_cos.div_(_SLOW_GAIN)
                m.far_pos.amplitude_sin.div_(_SLOW_GAIN)
                _become(m.far_pos, GainFarFourierPos2D)
            elif isinstance(m, LayerNorm32):
                _become(m, BoundedLayerNorm32)
            elif isinstance(m, Group):
                capped.append(m.conv)
            elif isinstance(m, BlockChain) and m.mid_conv is not None:
                capped.append(m.mid_conv)
            elif isinstance(m, SideStage):
                capped.append(m.conv_s)
        self.stem_full.weight.div_(_SLOW_GAIN)
        _become(self.stem_full, GainConv2d)
        for m in capped:
            _become(m, SpectralConv2d)
        _become(self.conv_after, SpectralConv2d)
        assert isinstance(self.conv_after, SpectralConv2d)
        self.conv_after.spectral_rho = _TAIL_SPECTRAL_CAP

    @torch.no_grad()
    def prepare_for_export(self) -> FlashRelayFull:
        """Fold the training parameterization into plain weights, in place, on an eval copy. Such a
        model has no `wn_gain` parameters and can't be trained or loaded as a checkpoint."""
        if self.training:
            raise RuntimeError("Prepare a private eval copy for export")
        if self._folded:
            return self
        for m in list(self.modules()):
            if isinstance(m, (GainDWConv2d, GainConv2d)):
                m.weight.mul_(_SLOW_GAIN)
                _become(m, nn.Conv2d)
            elif isinstance(m, SpectralConv2d):
                m.weight.copy_(m.effective_weight())
                _become(m, nn.Conv2d)
            elif isinstance(m, GainFarFourierPos2D):
                m.amplitude_cos.mul_(_SLOW_GAIN)
                m.amplitude_sin.mul_(_SLOW_GAIN)
                _become(m, StationaryFourierPos2D)
            elif isinstance(m, BoundedLayerNorm32):
                m.weight.copy_(m.effective_weight())
                _become(m, LayerNorm32)
            elif isinstance(m, BifocalBlock):
                m.qkvg.weight.copy_(m.folded_qkvg())
                m.wn_gain = None
        self.atd.fold_gate()
        self._folded = True
        return self

    def train(self, mode: bool = True) -> FlashRelayFull:
        if mode and self._folded:
            raise RuntimeError(
                "Use raw weights to train; prepare_for_export is irreversible"
            )
        super().train(mode)
        self._load_kernels()
        return self

    def _load_kernels(self) -> None:
        if self.training and self.mean.is_cuda and _accel is not None:
            _accel.ensure_loaded(allow_jit=True)

    def _apply(self, fn: Any, recurse: bool = True) -> FlashRelayFull:
        super()._apply(fn, recurse)
        self._load_kernels()
        return self

    def forward_features(self, x: Tensor) -> Tensor:
        """The body: RGB (even H and W) to `dim` features at the input size, NCHW."""
        check = self.use_check and self.training and torch.is_grad_enabled()
        feat = x - self.mean.to(x.dtype)
        full = F.gelu(self.stem_full(feat))
        both = torch.cat((feat, full), 1)
        first = self.stem(both)
        state = first.permute(0, 2, 3, 1).contiguous()
        side = (
            self.stem_side(F.pixel_unshuffle(both, 2)).permute(0, 2, 3, 1).contiguous()
        )
        for i, copies in enumerate(self.groups):
            assert isinstance(copies, nn.ModuleList)
            for group in copies:
                state = group(state, check)
            if str(i) in self.sides:
                side, state = self.sides[str(i)](side, state, check)
        state = self.atd(state)

        y = _conv_skip(self.mid_conv_synth, state, self.training)
        z = self.chart_d(y) + self.chart_e(full.permute(0, 2, 3, 1))
        h1, h2, u, cur = self.synth.tapped(z, self.synth_taps, check)
        a = (0.5 * torch.tanh(self.theta)).to(u.dtype)
        d = 0.5 * (h2 + u) - z + (0.5 * a) * (u - h2)
        g = (
            y
            + 0.5 * (self.synth_0(h1 - z) + self.synth_1(d))
            + 0.25 * self.synth_2(cur - u)
        )
        g = _conv_skip(self.conv_synth, g, self.training)
        body = self.conv_after(_rms_cond_nhwc(g).permute(0, 3, 1, 2)) + first
        body = self.refine(body.permute(0, 2, 3, 1).contiguous(), check)
        return _rms_cond_nhwc(body).permute(0, 3, 1, 2)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        dh, dw = h % 2, w % 2
        xp = (
            F.pad(x, (0, dw, 0, dh), mode="reflect" if min(h, w) > 1 else "replicate")
            if dh or dw
            else x
        )
        detail = self.upsampler(self.forward_features(xp))
        detail = detail[:, :, : h * self.scale, : w * self.scale]
        with torch.autocast(x.device.type, enabled=False):
            base = x.float()
            if self.scale != 1:
                base = F.interpolate(
                    base, scale_factor=self.scale, mode="bicubic", align_corners=False
                )
            return (base + detail.float()).to(x.dtype)


@ARCH_REGISTRY.register()
def flashrelayfull_s(scale: int = 4, use_check: bool = False) -> FlashRelayFull:
    return FlashRelayFull(scale=scale, dim=128, depth=1, use_check=use_check)


@ARCH_REGISTRY.register()
def flashrelayfull_m(scale: int = 4, use_check: bool = False) -> FlashRelayFull:
    return FlashRelayFull(scale=scale, dim=192, depth=1, use_check=use_check)


@ARCH_REGISTRY.register()
def flashrelayfull_l(scale: int = 4, use_check: bool = False) -> FlashRelayFull:
    return FlashRelayFull(scale=scale, dim=192, depth=2, use_check=use_check)
