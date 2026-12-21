"""FlashRelay tiny: a configurable-width, shallow FlashRelay for fdat_tiny-class speed.

Keeps FlashRelay's structure: a dual-origin stem packing 2x2 LR neighborhoods into two
half-resolution PixelUnshuffle-2 streams at origins (0, 0) and (1, 1), bifocal blocks
(W8 near heads with optional W32 far heads, stationary 2D Fourier bias, gated output and a
spatial-gated FFN), stream crossings, a regional token dictionary (ATD) after the trunk, an
LR feature-chart synthesis stage, an exit tower and the Haar phase head. Width, head count,
group depths, synthesis depth, exit tower depth and the far heads are parameters.

Heads are 32 channels (d_qk = 24 + 8 Fourier dims, d_v = 32), so `dim` must be a multiple of
32. Training wraps low-fan-in weights in SlowGain x4 as FlashRelay does; call
`prepare_for_export()` on an eval copy before export.

`arch_version` 2 (the default for new models) adds FlashRelay v2's structural stabilization:
smoothly bounded LayerNorm scales and Q/K/gate weight-norm gains, per-head bounded Q/K content
normalization, affine-free RMS conditioning in front of the residual 3x3 convs and the tail, and
Schatten-8 spectral caps on those convs. The bounds fold into plain weights in
`prepare_for_export()`. Version 1 checkpoints (no `_flashrelay_schema` entry) switch a model
built without an explicit `arch_version` back to v1 behaviour when loaded.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from traiNNer.utils.registry import TESTARCH_REGISTRY

_RGB_MEAN = (0.4488, 0.4371, 0.4040)
_AMP_BOUND = 2.0
_SQRT_7_8 = math.sqrt(7.0 / 8.0)
_SQRT_1_8 = math.sqrt(1.0 / 8.0)
_SQRT_2 = math.sqrt(2.0)
_SLOW_GAIN = 4.0
_V2_GAIN_SPAN = 1.5
_V2_RESIDUAL_RHO = 2.0
_V2_TAIL_RHO = 4.0
_SCHEMA_KEY = "_flashrelay_schema"
# v2 pieces that can be reverted to their v1 form, and their bits in the schema's 4th entry.
_V2_PART_BITS = {"qk_norm": 1, "rms_cond": 2, "spectral": 4, "ln": 8, "wn": 16}
# FR tiny's default v2 ("v2 lite"): Q/K bound norm + RMS conditioning only. Upstream's spectral caps
# and bounded LayerNorm / weight-norm gains cost ~0.12 dB Urban100 on FR tiny without adding
# stability there (a v1 run that diverged from 440k stays flat when continued as v2 lite).
_V2_LITE = ("spectral", "ln", "wn")
_QK = 24
_V = 32
_TAIL_MID = 32  # tail channels at LR resolution (tail_unpack makes 4 * _TAIL_MID at half resolution)


def _load_cuda_accel() -> Any:
    """Import the optional fused CUDA training path (`traiNNer.ops.flashrelay_tiny_accel`)."""
    try:
        from traiNNer.ops import flashrelay_tiny_accel

        return flashrelay_tiny_accel
    except Exception:  # noqa: BLE001 (any import failure means: no fused path)
        return None


_CUDA_ACCEL: Any = _load_cuda_accel()


def _mirror_pad_bhwc(x: Tensor, top: int, bottom: int, left: int, right: int) -> Tensor:
    h, w = x.shape[1], x.shape[2]
    if top > 0 or bottom > 0:
        parts: list[Tensor] = []
        if top > 0:
            parts.append(
                x[:, 1 : top + 1].flip(1)
                if h > top
                else x[:, :1].expand(-1, top, -1, -1)
            )
        parts.append(x)
        if bottom > 0:
            parts.append(
                x[:, h - 1 - bottom : h - 1].flip(1)
                if h > bottom
                else x[:, -1:].expand(-1, bottom, -1, -1)
            )
        x = torch.cat(parts, dim=1)
    if left > 0 or right > 0:
        parts = []
        if left > 0:
            parts.append(
                x[:, :, 1 : left + 1].flip(2)
                if w > left
                else x[:, :, :1].expand(-1, -1, left, -1)
            )
        parts.append(x)
        if right > 0:
            parts.append(
                x[:, :, w - 1 - right : w - 1].flip(2)
                if w > right
                else x[:, :, -1:].expand(-1, -1, right, -1)
            )
        x = torch.cat(parts, dim=2)
    return x


def _window_pad(size: int, ws: int, shift: int) -> tuple[int, int]:
    if shift == 0:
        return 0, (-size) % ws
    total = ((size + shift + ws - 1) // ws) * ws
    return shift, total - size - shift


def _pack_origin11_nchw(lr: Tensor) -> Tensor:
    h, w = lr.shape[-2:]
    mode = "reflect" if (h > 1 and w > 1) else "replicate"
    return F.pixel_unshuffle(F.pad(lr, (0, 1, 0, 1), mode=mode)[:, :, 1:, 1:], 2)


def _unpack_origin11_fill(s: Tensor, fallback_lr: Tensor) -> Tensor:
    raw = F.pixel_shuffle(s, 2)
    h, w = raw.shape[-2:]
    body = torch.cat((fallback_lr[:, :, 1:, :1], raw[:, :, : h - 1, : w - 1]), dim=3)
    return torch.cat((fallback_lr[:, :, :1, :], body), dim=2)


def _unpack_origin11_zero(s: Tensor) -> Tensor:
    raw = F.pixel_shuffle(s, 2)
    h, w = raw.shape[-2:]
    return F.pad(raw[:, :, : h - 1, : w - 1], (1, 0, 1, 0))


def _ln_noaffine_fp32(x: Tensor) -> Tensor:
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.layer_norm(x.float(), (x.shape[-1],), None, None, 1e-5)


def _nhwc_conv(conv: nn.Module, x: Tensor) -> Tensor:
    return conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def _rms_cond_nhwc(x: Tensor) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) in FP32 (NHWC)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        y = xf * torch.rsqrt(1.0 + xf.square().mean(dim=-1, keepdim=True))
    return y.to(x.dtype)


def _rms_cond_nchw(x: Tensor) -> Tensor:
    """Affine-free bounded RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) in FP32 (NCHW)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        y = xf * torch.rsqrt(1.0 + xf.square().mean(dim=1, keepdim=True))
    return y.to(x.dtype)


def _qk_bound_norm(qkvg: Tensor, qd: int) -> Tensor:
    """Per-token, per-head bounded Q/K content normalization (the first 2 * qd channels)."""
    qk, vg = qkvg[..., : 2 * qd], qkvg[..., 2 * qd :]
    with torch.autocast(device_type=qkvg.device.type, enabled=False):
        qkf = qk.float().view(*qk.shape[:-1], 2 * qd // _QK, _QK)
        inv = _SQRT_2 * torch.rsqrt(1.0 + qkf.square().mean(dim=-1, keepdim=True))
        qk_hat = (qkf * inv).reshape_as(qk).to(qkvg.dtype)
    return torch.cat((qk_hat, vg), dim=-1)


def _apply_q_gain(qkvg: Tensor, p: Tensor, qd: int) -> Tensor:
    """Scale each head's normalized Q by 4**tanh(p) (in (1/4, 4), 1 at init)."""
    q, rest = qkvg[..., :qd], qkvg[..., qd:]
    g = torch.pow(4.0, torch.tanh(p.float())).to(q.dtype)
    q = (q.unflatten(-1, (p.numel(), -1)) * g[:, None]).flatten(-2)
    return torch.cat((q, rest), dim=-1)


def _q_gain_load_pre_hook(
    module: nn.Module, state_dict: dict[str, Any], prefix: str, *_args: Any
) -> None:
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


def _spectral_bound_weight(w_raw: Tensor, rho: float) -> Tensor:
    """Smooth, overflow-proof Schatten-8 spectral cap ||Conv_W||_{2->2} <= rho (folded at export)."""
    with torch.autocast(device_type=w_raw.device.type, enabled=False):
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


def _bounded_gain(g: Tensor, span: float) -> Tensor:
    """1 + span * tanh((g - 1) / span): identity near 1, bounded to (1 - span, 1 + span)."""
    return 1.0 + span * torch.tanh((g - 1.0) / span)


def _recast(m: nn.Module, cls: type[nn.Module], **attrs: float) -> None:
    """Swap a module's class in place (its parameters stay the same objects) and set float attributes."""
    m.__class__ = cls
    for k, v in attrs.items():
        object.__setattr__(m, k, v)


def _zero_bias(m: nn.Module) -> None:
    b = getattr(m, "bias", None)
    if b is not None:
        nn.init.zeros_(b)


class LayerNorm32(nn.LayerNorm):
    """Channel LayerNorm computed in FP32 and returned in the input dtype."""

    w_gain: float = 1.0

    def scale(self) -> Tensor:
        return self.weight.float() * self.w_gain

    def forward(self, input: Tensor) -> Tensor:
        with torch.autocast(device_type=input.device.type, enabled=False):
            y = F.layer_norm(
                input.float(),
                self.normalized_shape,
                self.scale(),
                self.bias.float(),
                self.eps,
            )
        return y.to(input.dtype)


class GainConv2d(nn.Conv2d):
    """Conv2d whose weight is stored divided by `w_gain` (SlowGain)."""

    w_gain: float = 1.0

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


class GainLinear(nn.Linear):
    w_gain: float = 1.0

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight * self.w_gain, self.bias)


class BoundedLayerNorm32(LayerNorm32):
    """v2: LayerNorm32 whose scale is smoothly bounded to (1 - span, 1 + span) (folded on export)."""

    w_span: float = _V2_GAIN_SPAN

    def effective_weight(self) -> Tensor:
        return _bounded_gain(self.weight.float(), float(self.w_span))

    def scale(self) -> Tensor:
        return self.effective_weight()


class SpectralConv2d(nn.Conv2d):
    """v2: Conv2d with a Schatten-8 spectral cap on its weight (folded into nn.Conv2d on export)."""

    spectral_rho: float = _V2_RESIDUAL_RHO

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


class StationaryFourierPos2D(nn.Module):
    """Stationary 2D relative Fourier bias factorized into 8 query/key lanes per head."""

    amp_gain: float = 1.0

    def __init__(self, heads: int, wh: int, ww: int, init_low_amp: float) -> None:
        super().__init__()
        self.heads, self.wh, self.ww = heads, wh, ww
        wy, wx, diag = math.pi / max(wh, 2), math.pi / max(ww, 2), math.pi / 8.0
        freq = torch.zeros(heads, 4, 2)
        init_cos = torch.zeros(heads, 4)
        for h in range(heads):
            rot = (h - 0.5 * (heads - 1)) * (math.pi / (6.0 * max(heads, 2)))
            cr, sr = math.cos(rot), math.sin(rot)
            freq[h, 0] = torch.tensor((wy * cr, wx * sr))
            freq[h, 1] = torch.tensor((-wy * sr, wx * cr))
            freq[h, 2] = torch.tensor((diag * (cr - sr), diag * (sr + cr)))
            freq[h, 3] = torch.tensor((diag * (cr + sr), diag * (sr - cr)))
            init_cos[h, :2] = init_low_amp
            init_cos[h, 2:] = 0.20 * init_low_amp
        self.frequency = nn.Parameter(freq)
        self.amplitude_cos = nn.Parameter(init_cos)
        self.amplitude_sin = nn.Parameter(torch.zeros(heads, 4))

    def factors(self) -> tuple[Tensor, Tensor]:
        dev = self.frequency.device
        with torch.autocast(device_type=dev.type, enabled=False):
            gy = (
                torch.arange(self.wh, device=dev, dtype=torch.float32)
                - (self.wh - 1) * 0.5
            )
            gx = (
                torch.arange(self.ww, device=dev, dtype=torch.float32)
                - (self.ww - 1) * 0.5
            )
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            coords = torch.stack((yy, xx), dim=-1).reshape(-1, 2)
            freq = self.frequency.float()
            a = (
                _AMP_BOUND
                * torch.tanh(self.amplitude_cos.float() * self.amp_gain / _AMP_BOUND)
            )[:, None, :]
            b = (
                _AMP_BOUND
                * torch.tanh(self.amplitude_sin.float() * self.amp_gain / _AMP_BOUND)
            )[:, None, :]
            ph = torch.einsum("nd,hcd->hnc", coords, freq)
            c, s = ph.cos(), ph.sin()
            pq = torch.cat((a * c + b * s, a * s - b * c), dim=-1) * math.sqrt(_QK)
            pk = torch.cat((c, s), dim=-1)
        return pq, pk


class SpatialGatedFFN(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.ffn_dim = ffn_dim
        self.fc1 = nn.Linear(dim, 2 * ffn_dim)
        self.norm_g = LayerNorm32(ffn_dim)
        self.dw = nn.Conv2d(ffn_dim, ffn_dim, 3, padding=1, groups=ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        a, g = F.gelu(self.fc1(x)).split((self.ffn_dim, self.ffn_dim), dim=-1)
        return self.fc2(a * _nhwc_conv(self.dw, self.norm_g(g)))


class BifocalBlock(nn.Module):
    """W8 near heads plus optional W32 far heads over the half-resolution token grid."""

    wn_scale: float = 1.0

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        n_far: int,
        near_shift: int,
        far_shift: bool,
        v2: bool = False,
    ) -> None:
        super().__init__()
        self.qk_norm = self.bounded_wn = v2
        self.q_gain: nn.Parameter | None = None
        self.wn_span = _V2_GAIN_SPAN
        heads = dim // _V
        if dim % _V or not 0 <= n_far < heads:
            raise ValueError(
                f"FlashRelay tiny block: dim {dim} (multiple of {_V}), far heads {n_far} < {heads}"
            )
        self.n_near, self.n_far = heads - n_far, n_far
        self.qd = heads * _QK
        self.near_shift, self.far_shift = near_shift, far_shift
        self.scale = 1.0 / math.sqrt(_QK)
        self.norm1 = LayerNorm32(dim)
        self.qkvg = nn.Linear(dim, 2 * self.qd + 2 * dim)
        self.wn_gain: nn.Parameter | None = nn.Parameter(torch.ones(2 * self.qd + dim))
        self.proj = nn.Linear(dim, dim)
        self.near_pos = StationaryFourierPos2D(self.n_near, 8, 8, init_low_amp=0.42)
        self.far_pos = (
            StationaryFourierPos2D(n_far, 32, 32, init_low_amp=0.08) if n_far else None
        )
        self.norm2 = LayerNorm32(dim)
        self.ffn = SpatialGatedFFN(dim, ffn_dim)

    def effective_wn_gain(self) -> Tensor | None:
        if self.wn_gain is None:
            return None
        if self.bounded_wn:
            return _bounded_gain(self.wn_gain.float(), float(self.wn_span))
        return self.wn_gain.float() * self.wn_scale

    def effective_qkvg_weight(self) -> Tensor:
        w = self.qkvg.weight
        g = self.effective_wn_gain()
        if g is None:
            return w
        wf = w.float()
        qk, dim = 2 * self.qd, self.proj.in_features

        def norm(rows: Tensor, gain: Tensor) -> Tensor:
            return rows * (
                gain / torch.linalg.vector_norm(rows, dim=1).clamp_min(1e-6)
            ).unsqueeze(1)

        return torch.cat(
            (norm(wf[:qk], g[:qk]), wf[qk : qk + dim], norm(wf[qk + dim :], g[qk:])),
            dim=0,
        ).to(w.dtype)

    def _attend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        ws: int,
        shift: int,
        pos: StationaryFourierPos2D,
    ) -> Tensor:
        b, h, w, _ = q.shape
        nh = pos.heads
        pt, pb = _window_pad(h, ws, shift)
        pl, pr = _window_pad(w, ws, shift)
        if pt or pb or pl or pr:
            q, k, v = _mirror_pad_bhwc(
                torch.cat((q, k, v), dim=-1), pt, pb, pl, pr
            ).split((nh * _QK, nh * _QK, nh * _V), dim=-1)
        hp, wp = q.shape[1], q.shape[2]
        gh, gw = hp // ws, wp // ws
        n = b * gh * gw

        def win(t: Tensor, d: int) -> Tensor:
            return (
                t.reshape(b, gh, ws, gw, ws, nh, d)
                .permute(0, 1, 3, 5, 2, 4, 6)
                .reshape(n, nh, ws * ws, d)
            )

        pq, pk = pos.factors()
        qw = torch.cat((win(q, _QK), pq.to(q.dtype).expand(n, -1, -1, -1)), dim=-1)
        kw = torch.cat((win(k, _QK), pk.to(k.dtype).expand(n, -1, -1, -1)), dim=-1)
        o = F.scaled_dot_product_attention(qw, kw, win(v, _V), scale=self.scale)
        o = (
            o.reshape(b, gh, gw, nh, ws, ws, _V)
            .permute(0, 1, 4, 2, 5, 3, 6)
            .reshape(b, hp, wp, nh * _V)
        )
        return o[:, pt : pt + h, pl : pl + w] if (pt or pb or pl or pr) else o

    def forward(self, x: Tensor) -> Tensor:
        dim = x.shape[-1]
        qkvg = F.linear(self.norm1(x), self.effective_qkvg_weight(), self.qkvg.bias)
        if self.qk_norm:
            qkvg = _qk_bound_norm(qkvg, self.qd)
            if self.q_gain is not None:
                qkvg = _apply_q_gain(qkvg, self.q_gain, self.qd)
        q, k, v, gate = qkvg.split((self.qd, self.qd, dim, dim), dim=-1)
        nq, nv = self.n_near * _QK, self.n_near * _V
        o = self._attend(
            q[..., :nq], k[..., :nq], v[..., :nv], 8, self.near_shift, self.near_pos
        )
        if self.far_pos is not None:
            o_far = self._attend(
                q[..., nq:],
                k[..., nq:],
                v[..., nv:],
                32,
                16 if self.far_shift else 0,
                self.far_pos,
            )
            o = torch.cat((o, o_far), dim=-1)
        z = x + self.proj(o * torch.sigmoid(gate))
        return z + self.ffn(self.norm2(z))


class PhaseCrossing(nn.Module):
    """Project (0,0) trunk features onto the (1,1) stream and apply a 3x3 update."""

    def __init__(self, dim: int, rms_cond: bool = False) -> None:
        super().__init__()
        self.rms_cond = rms_cond
        self.norm_x = LayerNorm32(dim)
        self.proj_x = nn.Linear(dim, dim)
        self.conv_s = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, s: Tensor, x: Tensor) -> Tensor:
        j = F.pixel_shuffle(self.proj_x(self.norm_x(x)).permute(0, 3, 1, 2), 2)
        b_s = s + _pack_origin11_nchw(j).permute(0, 2, 3, 1)
        g_s = F.gelu(b_s)
        if self.rms_cond:
            g_s = _rms_cond_nhwc(g_s)
        return b_s + _nhwc_conv(self.conv_s, g_s)


class RegionalATD(nn.Module):
    """64-atom soft-clustering token dictionary aggregated over 3x3 of 32x32 tiles."""

    def __init__(self, dim: int, n_slots: int = 64) -> None:
        super().__init__()
        self.n_slots = n_slots
        d_init = torch.randn(n_slots, dim)
        self.dict_key_init: Tensor
        self.dict_val_init: Tensor
        self.register_buffer(
            "dict_key_init", d_init / d_init.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        )
        self.dict_key_delta = nn.Parameter(torch.zeros(n_slots, dim))
        self.register_buffer("dict_val_init", torch.randn(n_slots, dim) * 0.02)
        self.dict_val_delta = nn.Parameter(torch.zeros(n_slots, dim))
        self.tau_pool_raw = nn.Parameter(torch.zeros(1))
        self.tau_read_raw = nn.Parameter(torch.zeros(1))
        self.gate = nn.Parameter(torch.zeros(dim))
        self.gate_gain = _SLOW_GAIN

    def forward(self, x: Tensor) -> Tensor:
        b, h, w, c = x.shape
        pb, pr = (-h) % 32, (-w) % 32
        xp = _mirror_pad_bhwc(x, 0, pb, 0, pr) if (pb or pr) else x
        th, tw = xp.shape[1] // 32, xp.shape[2] // 32
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = xp.float()
            dk = self.dict_key_init.float() + self.dict_key_delta.float()
            dk = dk / dk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dv = self.dict_val_init.float() + self.dict_val_delta.float()
            s_pool = 8.0 * torch.sigmoid(self.tau_pool_raw.float())
            s_read = 8.0 * torch.sigmoid(self.tau_read_raw.float())
            x_t = (
                xf.reshape(b, th, 32, tw, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(b, th, tw, 1024, c)
            )
            cos = torch.matmul(
                x_t / x_t.norm(dim=-1, keepdim=True).clamp_min(1e-6), dk.t()
            )
            w_pool = torch.exp(s_pool * (cos - 1.0))
            num = (
                torch.matmul(w_pool.transpose(-1, -2), x_t)
                .reshape(b, th, tw, -1)
                .permute(0, 3, 1, 2)
            )
            den = w_pool.sum(dim=-2).permute(0, 3, 1, 2)
            num = (
                F.avg_pool2d(num, 3, 1, 1, divisor_override=1)
                .permute(0, 2, 3, 1)
                .reshape(b, th, tw, self.n_slots, c)
            )
            den = (
                F.avg_pool2d(den, 3, 1, 1, divisor_override=1)
                .permute(0, 2, 3, 1)
                .unsqueeze(-1)
            )
            atoms = num / den.clamp_min(1e-6) + dv
            w_read = torch.exp(s_read * (cos - 1.0))
            w_read = w_read / w_read.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            y = x_t + torch.matmul(w_read, atoms) * (self.gate.float() * self.gate_gain)
            y = (
                y.reshape(b, th, tw, 32, 32, c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(b, th * 32, tw * 32, c)
            )
        return y[:, :h, :w].to(x.dtype)


class Group(nn.Module):
    def __init__(
        self, dim: int, ffn_dim: int, depth: int, n_far: int, v2: bool = False
    ) -> None:
        super().__init__()
        self.rms_cond = v2
        self.blocks = nn.ModuleList(
            BifocalBlock(
                dim,
                ffn_dim,
                n_far,
                near_shift=4 * (i % 2),
                far_shift=bool(i % 2),
                v2=v2,
            )
            for i in range(depth)
        )
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x + _nhwc_conv(self.conv, _rms_cond_nhwc(x) if self.rms_cond else x)


def _zero_sum_subpixel_detail(w: Tensor, b: Tensor | None) -> tuple[Tensor, Tensor | None]:
    """Project a conv feeding a 2x2 pixel_shuffle (out channel = c * 4 + position) so the part that
    differs between the 4 positions has zero-sum kernels and no bias: a locally constant input gives
    the same value at all 4 positions. The block mean is unconstrained."""
    co, ci, kh, kw = w.shape
    w5 = w.view(co // 4, 4, ci, kh, kw)
    dc = w5.mean(1, keepdim=True)
    det = w5 - dc
    w_out = (dc + det - det.mean((3, 4), keepdim=True)).reshape(co, ci, kh, kw)
    b_out = None if b is None else b.view(co // 4, 4).mean(1, keepdim=True).expand(co // 4, 4).reshape(co)
    return w_out, b_out


def _pu_detail_highpass(x: Tensor) -> Tensor:
    """For an NCHW tensor about to be pixel-shuffled by 2 (channel = c * 4 + position): remove the local
    (3x3) mean of the part that differs between the 4 positions, so locally stationary features unpack
    to flat 2x2 blocks instead of a fixed lattice pattern. The 2x2 block mean is untouched."""
    b, c, h, w = x.shape
    x5 = x.reshape(b, c // 4, 4, h, w)
    dc = x5.mean(2, keepdim=True)
    det = (x5 - dc).reshape(b, c, h, w)
    det = det - F.avg_pool2d(det, 3, 1, 1, count_include_pad=False)
    return (dc + det.view(b, c // 4, 4, h, w)).reshape(b, c, h, w)


class PhaseHead(nn.Module):
    """Zero-DC Haar detail head over the tail, the stem and dual-origin side taps."""

    def __init__(self, dim: int, hid: int = 48) -> None:
        super().__init__()
        self.side_tap = nn.Conv2d(dim, 64, 3, padding=1)
        self.in_conv = nn.Conv2d(_TAIL_MID + 16 + 16, 2 * hid, 3, padding=1)
        self.gate_norm = LayerNorm32(hid)
        self.gate_dw = nn.Conv2d(hid, hid, 3, padding=1, groups=hid)
        self.out_conv = nn.Conv2d(hid, 9, 3, padding=1)
        self.hid = hid
        self.zero_sum = False  # grid fix: zero-sum, bias-free Haar detail kernels

    def forward(self, t_act: Tensor, stem: Tensor, p_lr: Tensor) -> Tensor:
        a, g = self.in_conv(torch.cat((t_act, stem, p_lr), dim=1)).split(
            (self.hid, self.hid), dim=1
        )
        g = self.gate_dw(self.gate_norm(g.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        v = F.gelu(a) * torch.sigmoid(g)
        if self.zero_sum:
            w9 = self.out_conv.weight
            d = F.conv2d(v, w9 - w9.mean((2, 3), keepdim=True), None, padding=1)
        else:
            d = self.out_conv(v)
        b, _, h, w = d.shape
        dh, dv, dd = d.view(b, 3, 3, h, w).unbind(2)
        p = (dh + dv + dd, -dh + dv - dd, dh - dv - dd, -dh - dv + dd)
        return 0.5 * torch.stack(p, dim=2).reshape(b, 12, h, w)


class FlashRelayTiny(nn.Module):
    def __init__(
        self,
        scale: int = 2,
        dim: int = 96,
        ffn_dim: int | None = None,
        depths: Sequence[int] = (3, 3, 3),
        synth_depth: int = 3,
        exit_depth: int = 2,
        far_heads: int = 1,
        atd: bool = True,
        arch_version: int | None = None,
        v2_ablate: Sequence[str] | None = None,
        qk_gain: bool = False,
        rvsr_fuse_all: bool = False,
        rvsr_early: int = 0,
        grid_fix: bool = False,
    ) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError(f"FlashRelay tiny supports scale 2, got {scale}")
        if dim % 32 or len(depths) < 2:
            raise ValueError(
                "FlashRelay tiny: dim a multiple of 32 and at least 2 groups"
            )
        # None: v2, switched to v1 when a v1 checkpoint is loaded; 1 or 2: fixed.
        self._arch_version_locked = arch_version is not None
        self.arch_version = 2 if arch_version is None else int(arch_version)
        if self.arch_version not in (1, 2):
            raise ValueError(
                f"FlashRelay tiny: arch_version must be 1 or 2, got {arch_version}"
            )
        v2 = self.arch_version == 2
        self.rms_tail = v2
        self.scale = scale
        self.dim = dim
        ffn_dim = ffn_dim or dim
        self.mean: Tensor
        self.register_buffer(
            "mean", torch.tensor(_RGB_MEAN).view(1, 3, 1, 1), persistent=False
        )
        # (arch_version, slow gains folded, weight norms folded, reverted v2 parts)
        if v2:
            self.register_buffer(
                _SCHEMA_KEY, torch.tensor([2, 0, 0, 0], dtype=torch.int32)
            )

        self.stem_full = nn.Conv2d(3, 16, 3, padding=1)
        self.stem_pack = nn.Conv2d(19 * 4, dim, 3, padding=1)
        self.groups = nn.ModuleList(
            Group(dim, ffn_dim, d, far_heads, v2=v2) for d in depths
        )
        self.mid = (
            len(depths) - 1
        ) // 2  # the group after which the mid crossing and the head's side taps sit
        self.cross_first = PhaseCrossing(dim, rms_cond=v2)
        self.cross_mid = PhaseCrossing(dim, rms_cond=v2) if self.mid else None
        self.rev_proj_mid = nn.Linear(dim, dim)
        self.side_norm = LayerNorm32(dim)
        self.side_ffn = SpatialGatedFFN(dim, ffn_dim)
        self.cross_last = PhaseCrossing(dim, rms_cond=v2)
        self.rev_proj_last = nn.Linear(dim, dim)
        self.atd = RegionalATD(dim) if atd else None

        self.mid_conv_synth = nn.Conv2d(dim, dim, 3, padding=1)
        self.synth_blocks = nn.ModuleList(
            BifocalBlock(
                dim,
                ffn_dim,
                far_heads,
                near_shift=4 * (i % 2),
                far_shift=bool(i % 2),
                v2=v2,
            )
            for i in range(synth_depth)
        )
        if synth_depth:
            self.chart_d = nn.Linear(dim, dim, bias=False)
            self.chart_e = nn.Linear(16, dim // 4, bias=False)
            self.synth_proj = nn.Linear(dim, dim, bias=False)
        self.conv_synth = nn.Conv2d(dim, dim, 3, padding=1)
        self.cross_synth = PhaseCrossing(dim, rms_cond=v2)

        self.conv_after = nn.Conv2d(dim, dim, 3, padding=1)
        self.tail_unpack = nn.Conv2d(dim, 4 * _TAIL_MID, 3, padding=1)
        self.side_unpack = nn.Linear(dim, 4 * _TAIL_MID)
        self.tail_mix = nn.Conv2d(_TAIL_MID + 16, _TAIL_MID, 3, padding=1)
        self.tail_last = nn.Conv2d(_TAIL_MID, 12, 3, padding=1)
        self.phase_head = PhaseHead(dim)

        self.exit_blocks = nn.ModuleList(
            BifocalBlock(
                dim,
                ffn_dim,
                far_heads,
                near_shift=4 * (i % 2),
                far_shift=bool(i % 2),
                v2=v2,
            )
            for i in range(exit_depth)
        )
        if exit_depth:
            self.exit_proj = nn.Linear(dim, 4 * _TAIL_MID, bias=False)
        n = (
            4 * 4 * _TAIL_MID // 4
        )  # Haar features at half resolution: 4 bands x 32 channels
        self.perm_idx: Tensor
        self.perm_sgn: Tensor
        self.register_buffer(
            "perm_idx",
            torch.tensor([(73 * i + 19) % n for i in range(dim)]),
            persistent=False,
        )
        self.register_buffer(
            "perm_sgn",
            torch.tensor(
                [-1.0 if (i & 85).bit_count() & 1 else 1.0 for i in range(dim)]
            ),
            persistent=False,
        )
        self._init_weights()
        if v2:
            self._apply_v2_conditioning()
            parts = _V2_LITE if v2_ablate is None else tuple(v2_ablate)
            if parts:
                self._ablate_v2(parts)
            if (
                qk_gain
            ):  # experimental: bounded learnable per-head logit gain after the Q/K norm
                for m in self.modules():
                    if isinstance(m, BifocalBlock) and m.qk_norm:
                        m.q_gain = nn.Parameter(torch.zeros(m.n_near + m.n_far))
        else:
            self._apply_slow_gains()
        self.register_load_state_dict_pre_hook(_q_gain_load_pre_hook)
        self.rvsr_ctx: dict[str, Any] = {}  # RVSR: the stem's per-frame context
        # Experimental, RVSR only: as a backbone, the recurrent memory reaches the output only
        # through the half-resolution trunk features; the full-resolution stem and the (1,1)-phase
        # side stream carry the current frame to the tail directly. This also adds the memory's
        # contribution (fused - shallow features) to both, through zero-initialised convs.
        self.rvsr_fuse_all = rvsr_fuse_all
        if rvsr_fuse_all:
            self.rvsr_full = nn.Conv2d(dim, 4 * 16, 3, padding=1)
            self.rvsr_side = nn.Conv2d(dim, dim, 3, padding=1)
            for m in (self.rvsr_full, self.rvsr_side):
                nn.init.zeros_(m.weight)
                assert m.bias is not None
                nn.init.zeros_(m.bias)
        # As an RVSR backbone, `rvsr_early` > 0 (the wrapper's hidden channels) adds the aligned
        # recurrent memory to the stem's input features (the frame and the full-res stem), so every
        # path downstream sees it, not only the trunk. Small random init: near the SISR model at
        # the start, but not the zero init that left `rvsr_fuse_all`'s convs barely trained.
        self.rvsr_early = rvsr_early
        self.grid_fix = bool(grid_fix)
        self.phase_head.zero_sum = self.grid_fix
        if rvsr_early:
            self.rvsr_early_in = nn.Conv2d(rvsr_early, 19, 3, padding=1)
            with torch.no_grad():
                self.rvsr_early_in.weight.mul_(0.1)
                assert self.rvsr_early_in.bias is not None
                self.rvsr_early_in.bias.zero_()
        self._cuda_accel_ok = bool(
            _CUDA_ACCEL is not None and _CUDA_ACCEL.supports(self)
        )
        self._cuda_accel_ready = bool(
            _CUDA_ACCEL is not None
            and self._cuda_accel_ok
            and _CUDA_ACCEL.is_available()
        )

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                _zero_bias(m)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.phase_head.out_conv.weight)
        _zero_bias(self.phase_head.out_conv)
        eyes = [self.synth_proj, self.chart_d] if self.synth_blocks else []
        eyes += [self.exit_proj] if self.exit_blocks else []
        for m in eyes:
            nn.init.eye_(m.weight)
        if self.synth_blocks:
            with torch.no_grad():
                e = torch.zeros(self.dim // 4, 16)
                for j in range(self.dim // 4):
                    e[j, j % 16] = 1.0 if (j // 16) % 2 == 0 else -1.0
                self.chart_e.weight.copy_(e / math.sqrt(2.0))
        zero: list[nn.Module] = [g.conv for g in self.groups if isinstance(g, Group)]
        zero += [
            self.mid_conv_synth,
            self.conv_synth,
            self.rev_proj_mid,
            self.rev_proj_last,
            self.tail_last,
        ]
        for m in zero:
            assert isinstance(m, nn.Conv2d | nn.Linear)
            nn.init.zeros_(m.weight)
            _zero_bias(m)

    def _apply_slow_gains(self, gain: float = _SLOW_GAIN) -> None:
        """Store low-fan-in weights divided by `gain` (FlashRelay's SlowGain x4; identity at step 0)."""
        with torch.no_grad():
            for name, m in self.named_modules():
                leaf = name.rsplit(".", 1)[-1]
                if (
                    isinstance(m, nn.Conv2d)
                    and m.groups == m.in_channels > 1
                    and m.kernel_size == (3, 3)
                ) or (leaf in ("stem_full", "tail_mix") and type(m) is nn.Conv2d):
                    m.weight.div_(gain)
                    _recast(m, GainConv2d, w_gain=gain)
                elif leaf == "chart_e" and type(m) is nn.Linear:
                    m.weight.div_(gain)
                    _recast(m, GainLinear, w_gain=gain)
                elif isinstance(m, BifocalBlock) and m.wn_gain is not None:
                    m.wn_gain.div_(gain)
                    m.wn_scale = gain
                elif isinstance(m, LayerNorm32):
                    m.weight.div_(gain)
                    m.w_gain = gain
                elif isinstance(m, StationaryFourierPos2D) and m.wh == 32:
                    m.amplitude_cos.div_(gain)
                    m.amplitude_sin.div_(gain)
                    m.amp_gain = gain

    def _apply_v2_conditioning(self, gain: float = _SLOW_GAIN) -> None:
        """v2 (FlashRelay's `_apply_v2_conditioning`): SlowGain on the depthwise 3x3s, stem_full,
        chart_e and the far Fourier amplitudes; bounded LayerNorm scales; Schatten-8 caps on the
        residual 3x3 convs and the tail. The Q/K/gate weight-norm gains are bounded in the blocks."""
        with torch.no_grad():
            for name, m in self.named_modules():
                leaf = name.rsplit(".", 1)[-1]
                if (
                    isinstance(m, nn.Conv2d)
                    and m.groups == m.in_channels > 1
                    and m.kernel_size == (3, 3)
                ) or (leaf == "stem_full" and type(m) is nn.Conv2d):
                    m.weight.div_(gain)
                    _recast(m, GainConv2d, w_gain=gain)
                elif leaf == "chart_e" and type(m) is nn.Linear:
                    m.weight.div_(gain)
                    _recast(m, GainLinear, w_gain=gain)
                elif type(m) is LayerNorm32:
                    _recast(m, BoundedLayerNorm32)
                elif isinstance(m, StationaryFourierPos2D) and m.wh == 32:
                    m.amplitude_cos.div_(gain)
                    m.amplitude_sin.div_(gain)
                    m.amp_gain = gain
                elif type(m) is nn.Conv2d and leaf in (
                    "conv",
                    "conv_s",
                    "mid_conv_synth",
                    "conv_synth",
                    "conv_after",
                    "tail_unpack",
                    "tail_mix",
                ):
                    tail = leaf in ("conv_after", "tail_unpack", "tail_mix")
                    _recast(
                        m,
                        SpectralConv2d,
                        spectral_rho=_V2_TAIL_RHO if tail else _V2_RESIDUAL_RHO,
                    )

    _V2_PARTS = tuple(_V2_PART_BITS)

    def _ablate_v2(self, parts: Sequence[str], gain: float = _SLOW_GAIN) -> None:
        """Revert the named v2 pieces of a freshly initialised v2 model to their v1 form (qk_norm,
        rms_cond, spectral: spectral convs and tail_mix, ln: LayerNorm scales, wn: Q/K/gate
        weight-norm gains) and record them in the schema's 4th entry."""
        bad = set(parts) - set(self._V2_PARTS)
        if bad:
            raise ValueError(f"FlashRelay tiny: unknown v2_ablate parts {sorted(bad)}")
        with torch.no_grad():
            schema = self._buffers.get(_SCHEMA_KEY)
            if schema is not None:
                schema[3] = sum(_V2_PART_BITS[p] for p in set(parts))
            if "rms_cond" in parts:
                self.rms_tail = False
            for name, m in self.named_modules():
                leaf = name.rsplit(".", 1)[-1]
                if isinstance(m, BifocalBlock):
                    if "qk_norm" in parts:
                        m.qk_norm = False
                    if "wn" in parts and m.wn_gain is not None:
                        m.bounded_wn = False
                        m.wn_gain.div_(gain)
                        m.wn_scale = gain
                elif isinstance(m, Group | PhaseCrossing) and "rms_cond" in parts:
                    m.rms_cond = False
                elif isinstance(m, BoundedLayerNorm32) and "ln" in parts:
                    m.weight.div_(gain)
                    _recast(m, LayerNorm32, w_gain=gain)
                elif isinstance(m, SpectralConv2d) and "spectral" in parts:
                    m.__dict__.pop("spectral_rho", None)
                    if leaf == "tail_mix":
                        m.weight.div_(gain)
                        _recast(m, GainConv2d, w_gain=gain)
                    else:
                        _recast(m, nn.Conv2d)

    def _adapt_to_legacy_v1(self, slow_gains_folded: bool, wn_folded: bool) -> None:
        """Switch a v2 instance in place to v1 behaviour (same parameters, reused as they are)."""
        self.arch_version = 1
        self.rms_tail = False
        self._buffers.pop(_SCHEMA_KEY, None)
        for name, m in self.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if isinstance(m, BifocalBlock):
                m.qk_norm = m.bounded_wn = False
                m.wn_scale = _SLOW_GAIN
            elif isinstance(m, Group | PhaseCrossing):
                m.rms_cond = False
            elif isinstance(m, BoundedLayerNorm32):
                _recast(m, LayerNorm32, w_gain=_SLOW_GAIN)
            elif isinstance(m, SpectralConv2d):
                m.__dict__.pop("spectral_rho", None)
                if leaf == "tail_mix":
                    _recast(m, GainConv2d, w_gain=_SLOW_GAIN)
                else:
                    _recast(m, nn.Conv2d)
        if slow_gains_folded or wn_folded:
            self.prepare_for_export()

    def map_state_dict(self, state_dict: Mapping[str, Any]) -> dict[str, Any]:
        """traiNNer load hook, run before the checkpoint's keys are compared with this model's.

        A model built without an explicit `arch_version` switches to v1 for a v1 checkpoint; any
        model folds itself for an exported (folded) checkpoint of its version, so the key check,
        the strict load and the forward all match the checkpoint. Parameters are reused in place.
        """
        ver, sg_folded, wn_folded = detect_checkpoint_schema(state_dict)
        if ver == 1 and self.arch_version == 2 and not self._arch_version_locked:
            self._adapt_to_legacy_v1(sg_folded, wn_folded)
        elif ver == self.arch_version and (sg_folded or wn_folded):
            self.prepare_for_export()
        sd = self._match_v2_parts(dict(state_dict))
        _q_gain_load_pre_hook(
            self, sd, ""
        )  # so traiNNer's strict key check sees the same keys
        return sd

    def _match_v2_parts(self, sd: dict[str, Any]) -> dict[str, Any]:
        """Check that a v2 checkpoint's reverted parts match this model's, and give an older
        3-entry schema this model's 4th entry. Unfolded full-v2 and v2-lite checkpoints share keys
        but store LayerNorm / weight-norm gains at different scales, so a mismatch is an error."""
        own = self._buffers.get(_SCHEMA_KEY)
        raw = sd.get(_SCHEMA_KEY)
        if own is None or not torch.is_tensor(raw):
            return sd
        vals = [int(v) for v in raw.detach().cpu().reshape(-1).tolist()]
        mine = int(own[3])
        folded = bool(vals[1] or vals[2])
        if len(vals) >= 4:
            theirs = vals[3]
        elif folded:
            theirs = mine  # folded weights carry no scale ambiguity
        else:  # older 3-entry schema: infer the LayerNorm form from the stored scale
            ln = [
                v.detach().float().abs().median()
                for k, v in sd.items()
                if k.endswith((".norm1.weight", ".norm2.weight")) and torch.is_tensor(v)
            ]
            slow = bool(ln) and float(torch.stack(ln).median()) < 0.55
            theirs = mine if slow == bool(mine & _V2_PART_BITS["ln"]) else -1
        # Folded checkpoints differ only in the parts that survive folding (Q/K norm, RMS cond).
        mask = 3 if folded else 31
        if theirs < 0 or (theirs & mask) != (mine & mask):
            names = lambda b: sorted(p for p, bit in _V2_PART_BITS.items() if b & bit)  # noqa: E731
            raise ValueError(
                "FlashRelay tiny: checkpoint and model use different v2 variants "
                f"(checkpoint reverts {names(theirs) if theirs >= 0 else 'unknown parts'}, "
                f"model reverts {names(mine)}). Set `v2_ablate` to match the checkpoint "
                f"([] for full upstream v2; {list(_V2_LITE)} is FR tiny's default)."
            )
        sd[_SCHEMA_KEY] = torch.tensor([*vals[:3], mine], dtype=torch.int32)
        return sd

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        return super().load_state_dict(
            self.map_state_dict(state_dict), strict=strict, assign=assign
        )

    def _ensure_cuda_accel(self) -> None:
        if self._cuda_accel_ok and not self._cuda_accel_ready:
            self._cuda_accel_ready = bool(_CUDA_ACCEL.ensure_loaded(allow_jit=True))

    def to(self, *args: Any, **kwargs: Any) -> FlashRelayTiny:
        res = super().to(*args, **kwargs)
        if res.training and res.mean.is_cuda:
            res._ensure_cuda_accel()  # noqa: SLF001
        return res

    def train(self, mode: bool = True) -> FlashRelayTiny:
        res = super().train(mode)
        if mode and res.mean.is_cuda:
            res._ensure_cuda_accel()  # noqa: SLF001
        return res

    def cuda(self, device: int | torch.device | None = None) -> FlashRelayTiny:
        res = super().cuda(device)
        if res.training:
            res._ensure_cuda_accel()  # noqa: SLF001
        return res

    def prepare_for_compile(
        self,
        input_shape: tuple[int, ...] | None = None,
        input_dtype: torch.dtype | None = None,
    ) -> None:
        """Load the CUDA training kernels and prewarm static tables before compile or CUDA Graph capture."""
        del input_shape, input_dtype
        if self.mean.is_cuda:
            self._ensure_cuda_accel()
            if self._cuda_accel_ready:
                _CUDA_ACCEL.prewarm_device_tables(self.mean.device)

    @torch.no_grad()
    def prepare_for_export(self) -> FlashRelayTiny:
        """Fold SlowGain factors, the v2 bounds and the Q/K/gate weight norms into plain weights
        (idempotent). v2's Q/K normalization and RMS conditioning are part of the function and stay,
        as does the Q/K gain's raw `q_gain` (runtimes apply 4**tanh(p) per head)."""
        for m in self.modules():
            if isinstance(m, SpectralConv2d):
                m.weight.copy_(m.effective_weight())
                m.__dict__.pop("spectral_rho", None)
                _recast(m, nn.Conv2d)
            elif isinstance(m, BoundedLayerNorm32):
                m.weight.copy_(m.effective_weight())
                _recast(m, LayerNorm32, w_gain=1.0)
            elif isinstance(m, GainConv2d | GainLinear):
                m.weight.mul_(m.w_gain)
                m.__dict__.pop("w_gain", None)
                _recast(m, nn.Conv2d if isinstance(m, GainConv2d) else nn.Linear)
            elif isinstance(m, LayerNorm32) and m.w_gain != 1.0:
                m.weight.mul_(m.w_gain)
                m.w_gain = 1.0
            elif isinstance(m, StationaryFourierPos2D) and m.amp_gain != 1.0:
                m.amplitude_cos.mul_(m.amp_gain)
                m.amplitude_sin.mul_(m.amp_gain)
                m.amp_gain = 1.0
            elif isinstance(m, BifocalBlock) and m.wn_gain is not None:
                m.qkvg.weight.copy_(m.effective_qkvg_weight())
                m.wn_gain = None
                m.bounded_wn = False
        if self.atd is not None:
            self.atd.gate.mul_(self.atd.gate_gain)
            self.atd.gate_gain = 1.0
        schema = self._buffers.get(_SCHEMA_KEY)
        if schema is not None:
            schema[1:3] = 1
        self._cuda_accel_ok = self._cuda_accel_ready = (
            False  # the fused path expects SlowGain weights
        )
        return self

    def forward(self, x: Tensor) -> Tensor:
        first, ctx = self._stem(x)
        return self._tail(self._trunk(first, ctx), first, ctx)

    def _use_accel(self, x: Tensor) -> bool:
        return bool(
            self._cuda_accel_ready
            and self.training
            and torch.is_grad_enabled()
            and x.is_cuda
            and (
                x.dtype in (torch.bfloat16, torch.float16)
                or (
                    torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda")
                    in (torch.bfloat16, torch.float16)
                )
            )
            and not torch.onnx.is_in_onnx_export()
        )

    def _stem(self, x: Tensor) -> tuple[Tensor, dict[str, Any]]:
        """Shallow trunk features (NCHW, half resolution, `dim` channels) and the context the
        trunk and tail read: the full-resolution stem and the (1,1)-phase side stream."""
        if self._use_accel(x):
            return _CUDA_ACCEL.stem(self, x, sys.modules[__name__])

        _, _, h, w = x.shape
        ph, pw = (-h) % 4, (-w) % 4
        xp = (
            F.pad(
                x,
                (0, pw, 0, ph),
                mode="reflect" if (h > ph and w > pw) else "replicate",
            )
            if (ph or pw)
            else x
        )
        feat = xp - self.mean.to(xp.dtype)
        full = F.gelu(self.stem_full(feat))
        x_full = torch.cat((feat, full), dim=1)
        first = self.stem_pack(F.pixel_unshuffle(x_full, 2))
        s = self.stem_pack(_pack_origin11_nchw(x_full)).permute(0, 2, 3, 1)
        return first, {"x": x, "h": h, "w": w, "full": full, "s": s}

    def _trunk(self, first: Tensor, ctx: dict[str, Any]) -> Tensor:
        """Groups, crossings and synthesis from (possibly fused) shallow features; NHWC out."""
        if self._use_accel(first):
            return _CUDA_ACCEL.trunk(self, first, ctx, sys.modules[__name__])
        full, s = ctx["full"], ctx["s"]
        state = first.permute(0, 2, 3, 1)

        def back(s: Tensor) -> Tensor:  # the (1,1) stream onto the (0,0) grid
            return F.pixel_unshuffle(
                _unpack_origin11_zero(s.permute(0, 3, 1, 2)), 2
            ).permute(0, 2, 3, 1)

        last = len(self.groups) - 1
        x_mid = s_mid = state
        for gi, group in enumerate(self.groups):
            state = group(state)
            if gi == last:
                s = s + self.side_ffn(self.side_norm(s))
                s = self.cross_last(s, state)
                state = state + self.rev_proj_last(back(s))
                if self.atd is not None:
                    state = self.atd(state)
                continue
            if gi == 0:
                s = self.cross_first(s, state)
            if gi == self.mid:
                if self.cross_mid is not None:
                    s = self.cross_mid(s, state)
                state = state + self.rev_proj_mid(back(s))
                x_mid, s_mid = state, s

        v2 = self.rms_tail
        y = state + _nhwc_conv(
            self.mid_conv_synth, _rms_cond_nhwc(state) if v2 else state
        )
        if self.synth_blocks:
            dy = F.pixel_shuffle(self.chart_d(y).permute(0, 3, 1, 2), 2)
            ef = self.chart_e(full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            z0 = F.pixel_unshuffle(dy + ef, 2).permute(0, 2, 3, 1)
            cur = z0
            for blk in self.synth_blocks:
                cur = blk(cur)
            y = y + self.synth_proj(cur - z0)
        g = y + _nhwc_conv(self.conv_synth, _rms_cond_nhwc(y) if v2 else y)
        ctx.update(s=s, x_mid=x_mid, s_mid=s_mid)
        return g

    def _tail(self, g: Tensor, first: Tensor, ctx: dict[str, Any]) -> Tensor:
        if self._use_accel(g):
            return _CUDA_ACCEL.tail(self, g, first, ctx, sys.modules[__name__])
        x, h, w, full, s = ctx["x"], ctx["h"], ctx["w"], ctx["full"], ctx["s"]
        x_mid, s_mid, v2 = ctx["x_mid"], ctx["s_mid"], self.rms_tail
        s = self.cross_synth(s, g)

        g_in = _rms_cond_nhwc(g) if v2 else g
        body = self.conv_after(g_in.permute(0, 3, 1, 2)) + first
        body_in = _rms_cond_nchw(body) if v2 else body
        up_0 = F.pixel_shuffle(self.pu_hp(self.tail_unpack(body_in)), 2)
        t_0 = F.gelu(self.tail_mix(torch.cat((up_0, full), dim=1)))
        s_in = _rms_cond_nhwc(s) if v2 else s
        up_1 = _unpack_origin11_fill(self.pu_hp(self.side_unpack(s_in).permute(0, 3, 1, 2)), up_0)
        t_1 = F.gelu(self.tail_mix(torch.cat((up_1, full), dim=1)))
        t_act = 0.5 * (t_0 + t_1)

        p_0 = F.pixel_shuffle(self.pu_hp(self.phase_head.side_tap(x_mid.permute(0, 3, 1, 2))), 2)
        p_1 = _unpack_origin11_fill(
            self.pu_hp(self.phase_head.side_tap(s_mid.permute(0, 3, 1, 2))), p_0
        )
        p_bar = 0.5 * (p_0 + p_1)

        t_prime = t_act
        if self.exit_blocks:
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
            nh = _ln_noaffine_fp32(0.5 * torch.cat(haar, dim=1).permute(0, 2, 3, 1))
            src = (
                _SQRT_7_8 * _ln_noaffine_fp32(g)
                + _SQRT_1_8 * nh[..., self.perm_idx] * self.perm_sgn
            ).to(g.dtype)
            p_out = src
            for blk in self.exit_blocks:
                p_out = blk(p_out)
            t_prime = t_act + 0.125 * F.pixel_shuffle(
                self.pu_hp(self.exit_proj(p_out - src).permute(0, 3, 1, 2)), 2
            )
        out = self.tail_out(t_act) + self.phase_head(t_prime, full, p_bar)
        out = F.pixel_shuffle(out, 2)[:, :, : 2 * h, : 2 * w]
        with torch.autocast(device_type=x.device.type, enabled=False):
            base = F.interpolate(
                x.float(), scale_factor=2, mode="bicubic", align_corners=False
            )
        return (out.float() + base).to(x.dtype)

    def pu_hp(self, x: Tensor) -> Tensor:
        return _pu_detail_highpass(x) if self.grid_fix else x

    def tail_out(self, t_act: Tensor) -> Tensor:
        if not self.grid_fix:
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
        if self.rvsr_fuse_all:
            self.rvsr_ctx["shallow"] = first
        return first

    def rvsr_early_stem(self, mem: Tensor) -> Tensor:
        """The stem again for the frame in `rvsr_ctx`, with the aligned recurrent memory `mem`
        (full LR resolution, `rvsr_early` channels) added to its input features. Updates
        `rvsr_ctx` and returns the trunk's shallow features."""
        ctx = self.rvsr_ctx
        x = ctx["x"]
        _, _, h, w = x.shape
        ph, pw = (-h) % 4, (-w) % 4
        mode = "reflect" if (h > ph and w > pw) else "replicate"
        xp = F.pad(x, (0, pw, 0, ph), mode=mode) if (ph or pw) else x
        feat = xp - self.mean.to(xp.dtype)
        x_full = torch.cat((feat, F.gelu(self.stem_full(feat))), dim=1)
        if mem.shape[-2:] != x_full.shape[-2:]:
            mem = F.pad(
                mem,
                (
                    0,
                    x_full.shape[-1] - mem.shape[-1],
                    0,
                    x_full.shape[-2] - mem.shape[-2],
                ),
            )
        x_full = x_full + self.rvsr_early_in(mem).to(x_full.dtype)
        first = self.stem_pack(F.pixel_unshuffle(x_full, 2))
        s = self.stem_pack(_pack_origin11_nchw(x_full)).permute(0, 2, 3, 1)
        ctx["full"] = x_full[:, 3:].to(ctx["full"].dtype).contiguous()
        ctx["s"] = s.to(ctx["s"].dtype).contiguous()
        if self.rvsr_fuse_all:
            ctx["shallow"] = first
        return first

    def forward_body(self, feat: Tensor) -> Tensor:
        ctx = self.rvsr_ctx
        if (
            self.rvsr_fuse_all
        ):  # the memory's contribution into the stem's other two paths
            d = feat - ctx["shallow"]
            full, s = ctx["full"], ctx["s"]
            ctx["full"] = full + F.pixel_shuffle(self.rvsr_full(d), 2).to(full.dtype)
            ctx["s"] = (
                s + self.rvsr_side(d).permute(0, 2, 3, 1).to(s.dtype)
            ).contiguous()
        ctx["first"] = feat
        return self._trunk(feat, self.rvsr_ctx).permute(0, 3, 1, 2)

    def forward_tail(self, feat_deep: Tensor, x: Tensor) -> Tensor:
        ctx = self.rvsr_ctx
        return self._tail(feat_deep.permute(0, 2, 3, 1), ctx["first"], ctx)


def detect_checkpoint_schema(state_dict: Mapping[str, Any]) -> tuple[int, bool, bool]:
    """(arch_version, slow gains folded, weight norms folded) of a FlashRelay tiny state dict.

    v2 checkpoints carry `_flashrelay_schema`; v1 ones don't. A v1 checkpoint's slow gains are
    folded when its block LayerNorm weights sit near 1 (unfolded they are stored divided by 4).
    """
    if _SCHEMA_KEY in state_dict:
        raw = state_dict[_SCHEMA_KEY]
        if not torch.is_tensor(raw) or raw.numel() < 3:
            raise ValueError(
                f"Corrupted {_SCHEMA_KEY} entry in FlashRelay tiny checkpoint."
            )
        ver, sg_f, wn_f = (int(v) for v in raw.detach().cpu().reshape(-1)[:3].tolist())
        if ver not in (1, 2):
            raise ValueError(
                f"Unsupported FlashRelay tiny checkpoint arch_version={ver}."
            )
        return ver, bool(sg_f), bool(wn_f)
    wn_folded = not any(k.endswith(".wn_gain") for k in state_dict)
    ln = [
        v.detach().float().abs().median()
        for k, v in state_dict.items()
        if k.endswith((".norm1.weight", ".norm2.weight")) and torch.is_tensor(v)
    ]
    if not ln:
        raise ValueError(
            "State dict is missing FlashRelay tiny block LayerNorm weights."
        )
    return 1, float(torch.stack(ln).median()) >= 0.55, wn_folded


@TESTARCH_REGISTRY.register()
def flashrelay_tiny(
    scale: int = 2,
    dim: int = 96,
    ffn_dim: int | None = None,
    depths: Sequence[int] = (3, 3, 3),
    synth_depth: int = 3,
    exit_depth: int = 2,
    far_heads: int = 1,
    atd: bool = True,
    arch_version: int | None = None,
    v2_ablate: Sequence[str] | None = None,
    qk_gain: bool = False,
    rvsr_fuse_all: bool = False,
    rvsr_early: int = 0,
    grid_fix: bool = False,
) -> FlashRelayTiny:
    """`arch_version`: None builds v2 and switches to v1 when a v1 checkpoint is loaded; 1 or 2 fixes it.
    `v2_ablate`: v2 parts reverted to their v1 form; None is FR tiny's default ("v2 lite": spectral,
    ln, wn), [] is full upstream v2. `rvsr_fuse_all` (experimental, as an RVSR backbone only): the
    recurrent memory also reaches the full-resolution stem and the side stream. `rvsr_early`
    (experimental, as an RVSR backbone only; the wrapper's hidden channels): the memory is added to
    the stem's input features, so every path sees it. `grid_fix` (experimental): every 2x2 unpack in the
    tail (sub-pixel output head and tail conv, and the PU2-to-LR unpacks) can't turn locally stationary
    features into a fixed lattice pattern, which GAN training otherwise grows into a texture grid."""
    return FlashRelayTiny(
        scale,
        dim,
        ffn_dim,
        depths,
        synth_depth,
        exit_depth,
        far_heads,
        atd,
        arch_version,
        v2_ablate,
        qk_gain,
        rvsr_fuse_all,
        rvsr_early,
        grid_fix,
    )
