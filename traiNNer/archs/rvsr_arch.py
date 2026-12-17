from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from spandrel.__helpers.model_descriptor import StateDict
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from traiNNer.utils.registry import ARCH_REGISTRY


def _rms_channels(x: Tensor) -> Tensor:
    """``x`` (B, C, H, W) divided by its per-pixel RMS over channels, in fp32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=1, keepdim=True) + 1e-6)).to(x.dtype)


def warp_frame(x: Tensor, flow: Tensor) -> Tensor:
    """Warp frame/features x according to backward optical flow (in pixel units).

    Gather-based bilinear interpolation (DirectML/ONNX/fp16-safe).
    """
    b, c, h, w = x.shape

    yy = torch.arange(h, device=x.device).view(1, 1, h, 1).expand(b, 1, h, w)
    xx = torch.arange(w, device=x.device).view(1, 1, 1, w).expand(b, 1, h, w)

    fx = flow[:, 0:1]
    fy = flow[:, 1:2]
    fx0 = fx.floor()
    fy0 = fy.floor()
    dx = fx - fx0
    dy = fy - fy0

    x0 = xx + fx0.long()
    y0 = yy + fy0.long()
    x1 = x0 + 1
    y1 = y0 + 1

    zero = torch.zeros(1, dtype=torch.long, device=x.device)
    max_x = torch.full((1,), w - 1, dtype=torch.long, device=x.device)
    max_y = torch.full((1,), h - 1, dtype=torch.long, device=x.device)
    x0 = torch.minimum(torch.maximum(x0, zero), max_x)
    x1 = torch.minimum(torch.maximum(x1, zero), max_x)
    y0 = torch.minimum(torch.maximum(y0, zero), max_y)
    y1 = torch.minimum(torch.maximum(y1, zero), max_y)

    x_flat = x.reshape(b, c, h * w)
    idx_00 = (y0 * w + x0).view(b, 1, h * w).expand(b, c, h * w)
    idx_01 = (y0 * w + x1).view(b, 1, h * w).expand(b, c, h * w)
    idx_10 = (y1 * w + x0).view(b, 1, h * w).expand(b, c, h * w)
    idx_11 = (y1 * w + x1).view(b, 1, h * w).expand(b, c, h * w)

    p00 = x_flat.gather(-1, idx_00).view(b, c, h, w)
    p01 = x_flat.gather(-1, idx_01).view(b, c, h, w)
    p10 = x_flat.gather(-1, idx_10).view(b, c, h, w)
    p11 = x_flat.gather(-1, idx_11).view(b, c, h, w)

    w00 = (1 - dx) * (1 - dy)
    w01 = dx * (1 - dy)
    w10 = (1 - dx) * dy
    w11 = dx * dy

    return w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11


def flow_smoothness(flow: Tensor, img: Tensor, edge_lambda: float = 10.0) -> Tensor:
    """Edge-aware first-order smoothness prior for auxiliary flow supervision."""
    fdx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean(1, keepdim=True)
    fdy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean(1, keepdim=True)
    idx = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean(1, keepdim=True)
    idy = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean(1, keepdim=True)
    return (fdx * torch.exp(-edge_lambda * idx)).mean() + (
        fdy * torch.exp(-edge_lambda * idy)
    ).mean()


def camera_flow_loss(flow: Tensor, cam: Tensor) -> Tensor:
    """Mean end-point error of ``flow`` (B, 2, H, W) against the exact flow of
    a camera move, ``(r - 1) * p + (tx, ty)`` for pixel p, with ``cam`` (B, 3)
    holding (r, tx, ty). Pixels whose source lies outside the frame are left out."""
    b, _, h, w = flow.shape
    xs = torch.arange(w, device=flow.device, dtype=flow.dtype).view(1, 1, w)
    ys = torch.arange(h, device=flow.device, dtype=flow.dtype).view(1, h, 1)
    r1 = (cam[:, 0] - 1).view(b, 1, 1).to(flow.dtype)
    gx = (r1 * xs + cam[:, 1].view(b, 1, 1).to(flow.dtype)).expand(b, h, w)
    gy = (r1 * ys + cam[:, 2].view(b, 1, 1).to(flow.dtype)).expand(b, h, w)
    inside = (
        (xs + gx >= 0) & (xs + gx <= w - 1) & (ys + gy >= 0) & (ys + gy <= h - 1)
    ).to(flow.dtype)
    epe = torch.sqrt((flow[:, 0] - gx) ** 2 + (flow[:, 1] - gy) ** 2 + 1e-6)
    return (epe * inside).sum() / inside.sum().clamp_min(1.0)


def dense_flow_loss(flow: Tensor, target: Tensor) -> Tensor:
    """Mean end-point error of ``flow`` (B, 2, H, W) against an exact per-pixel
    flow ``target`` (B, 3, H, W) = (fx, fy, valid), over its valid pixels."""
    v = target[:, 2]
    epe = torch.sqrt(
        (flow[:, 0] - target[:, 0]) ** 2 + (flow[:, 1] - target[:, 1]) ** 2 + 1e-6
    )
    return (epe * v).sum() / v.sum().clamp_min(1.0)


def fb_cues(flow_fw: Tensor, flow_bw: Tensor) -> Tensor:
    """Two flow-reliability cues for frame t, from the flow ``flow_fw`` that
    warps the previous frame onto t and the reverse flow ``flow_bw``:
    forward-backward inconsistency (``log1p`` of the round trip's length in
    pixels; near 0 where the two flows agree) and out-of-frame (1 where
    ``flow_fw`` samples outside the previous frame)."""
    _b, _c, h, w = flow_fw.shape
    round_trip = flow_fw + warp_frame(flow_bw, flow_fw)
    fb = torch.log1p(round_trip.float().pow(2).sum(1, keepdim=True).sqrt())
    xx = torch.arange(w, device=flow_fw.device, dtype=torch.float32).view(1, 1, 1, w)
    yy = torch.arange(h, device=flow_fw.device, dtype=torch.float32).view(1, 1, h, 1)
    sx = xx + flow_fw[:, 0:1].float()
    sy = yy + flow_fw[:, 1:2].float()
    oof = ((sx < 0) | (sx > w - 1) | (sy < 0) | (sy > h - 1)).float()
    return torch.cat([fb, oof], dim=1).to(flow_fw.dtype)


def _flow_head(in_ch: int, hidden_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, hidden_ch, 3, 1, 1),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(hidden_ch, hidden_ch, 3, 1, 1),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(hidden_ch, 2, 3, 1, 1),
    )


class FlowPyramidNet(nn.Module):
    """Self-contained 3-level coarse-to-fine optical flow (copied from tfdatv2_arch).

    Exposes ``encode(frame)`` so each frame's pyramid is computed once and cached,
    and ``forward(pyr_src, pyr_tgt)`` returning ``(flow_full, flow1)`` where
    ``flow1`` is already at 1/2 resolution in 1/2-res pixel units.
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 32) -> None:
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c1, c1, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c2, c2, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(c2, c3, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c3, c3, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec3 = _flow_head(c3 * 2, c3)
        self.dec2 = _flow_head(c2 * 2 + 2, c2)
        self.dec1 = _flow_head(c1 * 2 + 2, c1)
        # PyTorch's default conv init shrinks activations at every layer: the
        # 1/8 features came out ~0.016 RMS, too small for Adam to ever grow the
        # heads, and the flow stayed at zero. He init keeps them near unit scale.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.zero_init_flow_heads()

    def zero_init_flow_heads(self) -> None:
        for dec in (self.dec1, self.dec2, self.dec3):
            _zero_conv(dec[-1])

    def encode(self, frame: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        f1 = self.enc1(frame)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        return f1, f2, f3

    @staticmethod
    def _up2(flow: Tensor) -> Tensor:
        return (
            F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=False)
            * 2.0
        )

    def forward(
        self,
        pyr_src: tuple[Tensor, Tensor, Tensor],
        pyr_tgt: tuple[Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        f1s, f2s, f3s = pyr_src
        f1t, f2t, f3t = pyr_tgt

        flow3 = self.dec3(torch.cat([f3s, f3t], dim=1))

        up2 = self._up2(flow3)
        f2s_w = warp_frame(f2s, up2)
        flow2 = up2 + self.dec2(torch.cat([f2s_w, f2t, up2], dim=1))

        up1 = self._up2(flow2)
        f1s_w = warp_frame(f1s, up1)
        flow1 = up1 + self.dec1(torch.cat([f1s_w, f1t, up1], dim=1))

        return self._up2(flow1), flow1


class _CoreGraphs:
    """CUDA graphs of ``RVSR._core`` for one input signature, with checkpointing's memory:
    a forward graph run without grad, and a graph that recomputes the step with grad and
    backpropagates it into the inputs and the parameters. Every frame of the unroll replays
    the same two graphs (the inputs are copied into static buffers, the results copied out)."""

    def __init__(
        self,
        net: Any,
        layout: tuple[Any, ...],
        sample: list[Tensor],
        amp: tuple[bool, torch.dtype],
    ) -> None:
        self.layout = layout
        # with early memory (FR tiny's rvsr_early) the stem weights' AccumulateGrad nodes keep
        # the default stream from warmup and the capture fails; redirecting them to the
        # capturing stream gives the same outputs and gradients as eager
        torch.autograd.graph.set_override_stale_capture_stream(True)
        self.params = [p for p in net.parameters() if p.requires_grad]
        self.need = [t.requires_grad for t in sample]
        self.static_in = [t.detach().clone() for t in sample]
        amp_on, amp_dtype = amp

        def autocast() -> Any:
            return torch.autocast(
                "cuda", dtype=amp_dtype, enabled=amp_on, cache_enabled=False
            )

        def run(inp: list[Tensor]) -> tuple[Tensor, Tensor]:
            return net._core(*_unflatten_core_args(layout, inp))  # noqa: SLF001

        # warm up on a side stream (lazy kernel setup, cudnn autotuning)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                leaves = [
                    t.detach().clone().requires_grad_(r)
                    for t, r in zip(self.static_in, self.need, strict=True)
                ]
                with autocast():
                    y, h = run(leaves)
                torch.autograd.grad(
                    (y, h),
                    [t for t in leaves if t.requires_grad] + self.params,
                    (torch.ones_like(y), torch.ones_like(h)),
                    allow_unused=True,
                )
        torch.cuda.current_stream().wait_stream(side)

        # the forward graph records no autograd graph: grad mode stays on (so backbones keep
        # their training kernels) but nothing requires grad while it is captured
        self.fwd = torch.cuda.CUDAGraph()
        for p in self.params:
            p.requires_grad_(False)
        try:
            with torch.enable_grad(), torch.cuda.graph(self.fwd), autocast():
                self.static_y, self.static_h = run(self.static_in)
        finally:
            for p in self.params:
                p.requires_grad_(True)

        self.static_leaves = [
            t.requires_grad_(r) if r else t
            for t, r in zip(
                (s.detach().clone() for s in self.static_in), self.need, strict=True
            )
        ]
        self.static_gy = torch.zeros_like(self.static_y)
        self.static_gh = torch.zeros_like(self.static_h)
        self.bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.bwd, pool=self.fwd.pool()):
            with autocast():
                y, h = run(self.static_leaves)
            grads = torch.autograd.grad(
                (y, h),
                [t for t in self.static_leaves if t.requires_grad] + self.params,
                (self.static_gy, self.static_gh),
                allow_unused=True,
            )
        n_in = sum(self.need)
        self.static_gin = list(grads[:n_in])
        self.static_gparam: list[Tensor | None] = list(grads[n_in:])

    def forward(self, inp: list[Tensor]) -> tuple[Tensor, Tensor]:
        for s, t in zip(self.static_in, inp, strict=True):
            s.copy_(t)
        self.fwd.replay()
        return self.static_y.clone(), self.static_h.clone()

    def backward(
        self, inp: list[Tensor], gy: Tensor | None, gh: Tensor | None
    ) -> list[Tensor | None]:
        for s, t in zip(self.static_leaves, inp, strict=True):
            s.detach().copy_(t)
        if gy is None:
            self.static_gy.zero_()
        else:
            self.static_gy.copy_(gy)
        if gh is None:
            self.static_gh.zero_()
        else:
            self.static_gh.copy_(gh)
        self.bwd.replay()
        for p, g in zip(self.params, self.static_gparam, strict=True):
            if g is None:
                continue
            if (
                p.grad is None
            ):  # in the parameter's own layout (fused optimizers need it)
                p.grad = torch.empty_like(p).copy_(g)
            else:
                p.grad.add_(g)
        it = iter(self.static_gin)
        return [
            (None if g is None else g.clone()) if r else None
            for r in self.need
            for g in ([next(it)] if r else [None])
        ]


class _GraphedCoreFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, runner: _CoreGraphs, *inp: Tensor) -> tuple[Tensor, Tensor]:
        ctx.runner = runner
        ctx.save_for_backward(*inp)
        return runner.forward(list(inp))

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        gy, gh = grad_outputs
        grads = ctx.runner.backward(list(ctx.saved_tensors), gy, gh)
        return (None, *grads)


def _flatten_core_args(args: tuple[Any, ...]) -> tuple[tuple[Any, ...], list[Tensor]]:
    """``_core``'s arguments as a flat tensor list plus a hashable layout that rebuilds them:
    per argument "t" (a tensor), "n" (None) or ("d", keys, kinds) for the context dict, whose
    non-tensor values (sizes) go in the layout. The layout also holds every tensor's shape,
    dtype and whether it needs grad, so it keys the graphs."""
    layout: list[Any] = []
    flat: list[Tensor] = []
    for a in args:
        if a is None:
            layout.append("n")
        elif isinstance(a, Tensor):
            layout.append("t")
            flat.append(a)
        else:
            keys = tuple(sorted(a))
            kinds = []
            for k in keys:
                v = a[k]
                if isinstance(v, Tensor):
                    kinds.append(("t",))
                    flat.append(v)
                else:
                    kinds.append(("v", v))
            layout.append(("d", keys, tuple(kinds)))
    sig = tuple((tuple(t.shape), t.dtype, t.requires_grad) for t in flat)
    return (tuple(layout), sig), flat


def _unflatten_core_args(
    layout: tuple[Any, ...], flat: list[Tensor]
) -> tuple[Any, ...]:
    it = iter(flat)
    out: list[Any] = []
    for a in layout[0]:
        if a == "n":
            out.append(None)
        elif a == "t":
            out.append(next(it))
        else:
            _, keys, kinds = a
            out.append(
                {
                    k: (next(it) if kd[0] == "t" else kd[1])
                    for k, kd in zip(keys, kinds, strict=True)
                }
            )
    return tuple(out)


@dataclass
class RecurrentState:
    """Carried GPU state for causal recurrent VSR."""

    x_anchor: Tensor  # (B, 3, H_pad, W_pad)
    pyr_anchor: tuple[Tensor, Tensor, Tensor]  # cached FlowPyramidNet.encode(x_anchor)
    h: Tensor  # (B, C_h, H, W): padded LR or trunk resolution (``memory``)
    y_prev: Tensor | None = (
        None  # (B, 3, H_out, W_out), used when skip_mask freezes a hold
    )

    def detach(self) -> RecurrentState:
        return RecurrentState(
            x_anchor=self.x_anchor.detach(),
            pyr_anchor=(
                self.pyr_anchor[0].detach(),
                self.pyr_anchor[1].detach(),
                self.pyr_anchor[2].detach(),
            ),
            h=self.h.detach(),
            y_prev=self.y_prev.detach() if self.y_prev is not None else None,
        )


class RVSR(nn.Module):
    """Recurrent video SR around a single-image backbone.

    Backbones: the archs in ``arch_info.RVSR_BACKBONES`` (DAT, FDAT, HAT, SPANF3,
    FlashRelay and FlashRelay tiny, in all their sizes); any other arch is refused
    at build time.

    The backbone's forward is split into ``extract_features(x)``,
    ``forward_body(feat)`` and ``forward_tail(feat_deep, x)``. A memory of the
    past, aligned to each frame by a small learned flow net, enters the shallow
    features through a zero-initialised fusion, so at initialisation (or with
    an empty memory) every frame is exactly the backbone's single-image output
    at sizes divisible by ``align``.

    Options choose the design; the named presets (``rvsr_fast``) fix them:

    - ``memory``: where the memory lives. ``"lr"`` (BasicVSR++-style) keeps it
      at the full LR resolution, fused in pixel-unshuffled to the trunk and
      updated from the deep features shuffled back; ``"trunk"`` keeps it at the
      backbone's trunk resolution.
    - ``alignment`` (``"lr"`` memory only): ``"flow"`` warps the memory by the
      flow; ``"dcn"`` uses a flow-guided deformable convolution (the flow gives
      each tap's base offset, a small net adds a bounded residual and a mask).
    - ``fb_cue`` (``"lr"`` memory only): besides the photometric error, the
      reset gate sees the forward-backward flow inconsistency and an
      out-of-frame mask (``fb_cues``), at the cost of a reverse flow per frame.
    - ``lookahead``: frames of future a light backward ConvGRU reads, from
      ``t + lookahead`` down to ``t + 1``, at trunk resolution; its state,
      aligned to ``t`` and gated by occlusion, enters through a second
      zero-initialised fusion. It never crosses a reset (a new scene), so a
      scene's first frame already sees that scene's next frames. 0 disables it.
      ``forward_sequence`` outputs the first ``n_out`` frames and reads the rest
      as look-ahead only, so a stream runs in windows overlapping by
      ``lookahead`` frames.
    """

    is_recurrent: bool = True

    def __init__(
        self,
        backbone: dict[str, Any] | None = None,
        scale: int = 2,
        memory: str = "lr",
        alignment: str = "flow",
        hidden_channels: int = 64,
        lookahead: int = 3,
        lookahead_channels: int = 32,
        flow_base_ch: int = 32,
        gate_kernel_size: int = 3,
        align: int = 32,
        dcn_groups: int = 8,
        dcn_max_residue: float = 10.0,
        flow_aux_weight: float = 0.1,
        flow_aux_smooth_weight: float = 0.1,
        flow_aux_anneal_iters: int = 100000,
        flow_sup_weight: float = 0.1,
        fb_cue: bool = False,
        cuda_graph: bool = False,
        memory_norm: bool = False,
    ) -> None:
        super().__init__()
        from traiNNer.archs import build_network

        if memory not in ("lr", "trunk"):
            raise ValueError(f"memory must be 'lr' or 'trunk', got {memory!r}")
        if alignment not in ("flow", "dcn"):
            raise ValueError(f"alignment must be 'flow' or 'dcn', got {alignment!r}")
        if alignment == "dcn" and memory != "lr":
            raise ValueError("alignment 'dcn' needs memory 'lr'")
        if lookahead < 0:
            raise ValueError(f"lookahead must be >= 0, got {lookahead}")
        if fb_cue and memory != "lr":
            raise ValueError("fb_cue needs memory 'lr'")

        if backbone is None:
            backbone = {
                "type": "fdat_tiny",
                "scale": scale,
                "embed_dim": 96,
                "num_groups": 2,
                "depth_per_group": 2,
                "num_heads": 3,
                "ffn_expansion_ratio": 2.0,
                "unshuffle_mod": True,
            }
        else:
            backbone = dict(backbone)
            backbone.setdefault("scale", scale)

        # the backbone's split (extract_features, ...) is duck-typed, checked below
        self.backbone: Any = build_network(backbone)
        for attr in ("extract_features", "forward_body", "forward_tail"):
            if not callable(getattr(self.backbone, attr, None)):
                from traiNNer.archs.arch_info import RVSR_BACKBONES

                raise TypeError(
                    f"RVSR backbone {backbone.get('type')!r} "
                    f"({type(self.backbone).__name__}) has no RVSR split "
                    "(extract_features, forward_body, forward_tail). Supported: "
                    + ", ".join(sorted(RVSR_BACKBONES))
                )
        self.upscale = scale
        self.memory = memory
        self.alignment = alignment
        self.hidden_channels = hidden_channels
        self.lookahead = lookahead
        self.lookahead_channels = lookahead_channels
        self.align = align
        self.gate_kernel_size = gate_kernel_size
        self.dcn_groups = dcn_groups
        self.dcn_max_residue = dcn_max_residue
        self.fb_cue = fb_cue
        # RMS-normalise the deep features (per pixel, over channels) before the memory update:
        # backbones whose trunk output runs far from unit scale (FR tiny: std ~5 vs fdat_tiny
        # ~0.2) otherwise saturate the candidate's tanh and the gates, and the memory goes unused
        self.memory_norm = memory_norm
        # training only: replay the per-frame memory path from CUDA graphs (see _CoreGraphs)
        self.cuda_graph = cuda_graph
        self._graphs: dict[Any, _CoreGraphs] = {}
        self._graph_ok: bool | None = None  # graphs usable (no stochastic layers)
        self.feat_channels = int(getattr(self.backbone, "embed_dim", 96))
        self.trunk_stride = int(getattr(self.backbone, "trunk_stride", 1))
        if self.trunk_stride not in (1, 2):
            raise ValueError(
                f"RVSR supports trunk_stride 1 or 2, got {self.trunk_stride}"
            )
        # a backbone built with rvsr_early takes the aligned memory at its stem input too
        self.early_memory = bool(getattr(self.backbone, "rvsr_early", 0))
        if self.early_memory and (
            memory != "lr" or self.backbone.rvsr_early != hidden_channels
        ):
            raise ValueError(
                "the backbone's rvsr_early needs memory 'lr' and must equal hidden_channels"
            )

        self.flow_net = FlowPyramidNet(in_ch=3, base_ch=flow_base_ch)
        s = self.trunk_stride
        k, p = gate_kernel_size, gate_kernel_size // 2
        c_h, c_f = hidden_channels, self.feat_channels
        if memory == "trunk":
            # the gates see the shallow features; candidate and update the deep
            self.reset_gate = nn.Conv2d(c_f + 3 + c_h, c_h, k, 1, p)
            self.fuse_in = nn.Conv2d(c_f + c_h, c_f, k, 1, p)
            self.state_cand = nn.Conv2d(c_f + c_h, c_h, k, 1, p)
            self.update_gate = nn.Conv2d(c_f + c_h, c_h, k, 1, p)
        else:
            if c_f % (s * s):
                raise ValueError(f"feature channels {c_f} must divide by {s * s}")
            c_d = c_f // (s * s)  # deep features shuffled to LR
            # the gates see a light LR-resolution embedding of the frame
            self.lr_embed = nn.Sequential(
                nn.Conv2d(3, c_h, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c_h, c_h, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
            )
            _he_init(self.lr_embed)
            c_cue = 3 + (2 if fb_cue else 0)  # photometric error (+ fb_cues)
            self.reset_gate = nn.Conv2d(c_h + c_cue + c_h, c_h, k, 1, p)
            self.fuse_in = nn.Conv2d(c_f + c_h * s * s, c_f, k, 1, p)
            self.state_cand = nn.Conv2d(c_d + c_h, c_h, k, 1, p)
            self.update_gate = nn.Conv2d(c_d + c_h, c_h, k, 1, p)
            if alignment == "dcn":
                self.dcn_offset = nn.Sequential(
                    nn.Conv2d(2 * c_h + 2, c_h, 3, 1, 1),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(c_h, c_h, 3, 1, 1),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(c_h, dcn_groups * 9 * 3, 3, 1, 1),
                )
                _he_init(self.dcn_offset[:-1])  # unit-scale activations
                _zero_conv(self.dcn_offset[-1])
                self.dcn_weight = nn.Parameter(torch.empty(c_h, c_h, 3, 3))
                self.dcn_bias = nn.Parameter(torch.zeros(c_h))
                nn.init.kaiming_uniform_(self.dcn_weight, a=5**0.5)
        # zero-initialised fusion: exactly the backbone's SISR output at first
        _zero_conv(self.fuse_in)

        if lookahead > 0:
            c_b = lookahead_channels
            self.look_embed = nn.Sequential(
                nn.Conv2d(3, c_b, 3, s, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c_b, c_b, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
            )
            _he_init(self.look_embed)
            # backward cell: occlusion-aware reset, candidate, convex update
            self.look_reset = nn.Conv2d(c_b + 3 + c_b, c_b, k, 1, p)
            self.look_cand = nn.Conv2d(2 * c_b, c_b, k, 1, p)
            self.look_update = nn.Conv2d(2 * c_b, c_b, k, 1, p)
            # gate on the look-ahead state once aligned to the output frame
            self.look_gate = nn.Conv2d(c_b + 3 + c_b, c_b, k, 1, p)
            self.fuse_look = nn.Conv2d(c_f + c_b, c_f, k, 1, p)
            _zero_conv(self.fuse_look)

        # Auxiliary photometric flow loss (keeps flow_net from a zero-grad deadlock)
        self.flow_aux_weight = flow_aux_weight
        self.flow_aux_smooth_weight = flow_aux_smooth_weight
        self.flow_aux_anneal_iters = flow_aux_anneal_iters
        self.flow_aux_loss: Tensor | None = None
        self._flow_aux_ended: bool = False
        # Supervised flow on synthetic camera moves (``cam_flow``), not annealed
        self.flow_sup_weight = flow_sup_weight
        self.flow_sup_loss: Tensor | None = None

    def map_state_dict(self, state_dict: StateDict) -> StateDict:
        """Map an unprefixed SISR checkpoint into ``backbone.*`` keys for warm-start."""
        if not state_dict:
            return state_dict
        if any(
            k.startswith(("backbone.", "flow_net.", "fuse_in.")) for k in state_dict
        ):
            return state_dict
        backbone_keys = set(self.backbone.state_dict().keys())
        if backbone_keys & set(state_dict.keys()):
            return {f"backbone.{k}": v for k, v in state_dict.items()}
        return state_dict

    def get_aux_losses(self, current_iter: int | None = None) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        if self.flow_sup_loss is not None and self.flow_sup_weight > 0:
            out["l_g_flow_sup"] = self.flow_sup_loss * self.flow_sup_weight
        if self.flow_aux_loss is None or self.flow_aux_weight <= 0:
            return out
        if current_iter is not None and self.flow_aux_anneal_iters > 0:
            if current_iter >= self.flow_aux_anneal_iters:
                self._flow_aux_ended = True
                return out
            factor = 1.0 - current_iter / self.flow_aux_anneal_iters
        else:
            factor = 1.0
        out["l_g_flow_aux"] = self.flow_aux_loss * (self.flow_aux_weight * factor)
        return out

    def pad_frame(self, x: Tensor) -> tuple[Tensor, Tensor, int, int]:
        """Pad (B, 3, H, W) to multiple of ``self.align`` and build trunk ``valid_mask``."""
        b, _c, h, w = x.shape
        pad_h = (self.align - h % self.align) % self.align
        pad_w = (self.align - w % self.align) % self.align
        if pad_h > 0 or pad_w > 0:
            pad_mode = "reflect" if pad_h < h and pad_w < w else "replicate"
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode)
        else:
            x_pad = x
        h_pad, w_pad = h + pad_h, w + pad_w
        h_tr = h_pad // self.trunk_stride
        w_tr = w_pad // self.trunk_stride
        h_valid = (h + self.trunk_stride - 1) // self.trunk_stride
        w_valid = (w + self.trunk_stride - 1) // self.trunk_stride
        valid_mask = torch.zeros((b, 1, h_tr, w_tr), device=x.device, dtype=x.dtype)
        valid_mask[:, :, :h_valid, :w_valid] = 1.0
        return x_pad, valid_mask, h, w

    def zero_memory(self, x_pad: Tensor) -> Tensor:
        """An empty memory for a padded frame."""
        b, _c, h_pad, w_pad = x_pad.shape
        if self.memory == "trunk":
            h_pad, w_pad = h_pad // self.trunk_stride, w_pad // self.trunk_stride
        return torch.zeros(
            (b, self.hidden_channels, h_pad, w_pad),
            device=x_pad.device,
            dtype=x_pad.dtype,
        )

    def init_state(self, x_pad: Tensor) -> RecurrentState:
        """Create a cold-start state (h = 0, anchor = x_pad) for a padded frame."""
        return RecurrentState(
            x_anchor=x_pad,
            pyr_anchor=self.flow_net.encode(x_pad),
            h=self.zero_memory(x_pad),
            y_prev=None,
        )

    def _align_hidden(self, h_prev: Tensor, flow: Tensor, emb: Tensor) -> Tensor:
        h_flow = warp_frame(h_prev, flow)
        if self.alignment == "flow":
            return h_flow
        from torchvision.ops import deform_conv2d

        o = self.dcn_offset(torch.cat([h_flow, emb, flow], dim=1))
        g9 = self.dcn_groups * 9
        o1, o2, m = o[:, :g9], o[:, g9 : 2 * g9], o[:, 2 * g9 :]
        # torchvision offsets are (dy, dx) pairs per tap: the flow, flipped, is
        # each tap's base displacement
        offset = self.dcn_max_residue * torch.tanh(torch.cat([o1, o2], dim=1))
        offset = offset + flow.flip(1).repeat(1, g9, 1, 1)
        # torchvision's deform_conv2d has no bf16 kernel
        with torch.autocast(device_type=h_prev.device.type, enabled=False):
            out = deform_conv2d(
                h_prev.float(),
                offset.float(),
                self.dcn_weight.float(),
                self.dcn_bias.float(),
                padding=(1, 1),
                mask=torch.sigmoid(m).float(),
            )
        return out.to(h_prev.dtype)

    def _step(
        self,
        x_t: Tensor,
        pyr_t: tuple[Tensor, Tensor, Tensor],
        x_anchor: Tensor,
        pyr_anchor: tuple[Tensor, Tensor, Tensor],
        h_prev: Tensor,
        valid_mask: Tensor,
        look: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """One aligned recurrent step, with the gated look-ahead state ``look``
        (trunk resolution) when there is one. Returns
        ``(y_t, h_next, x_warped, flow_full)``."""
        s = self.trunk_stride
        flow_full, flow1 = self.flow_net(pyr_anchor, pyr_t)
        x_warped = warp_frame(x_anchor, flow_full)
        occ = (x_t - x_warped).abs()
        feat_shallow = self.backbone.extract_features(x_t)

        if self.memory == "trunk":
            flow_trunk = flow1 if s == 2 else flow_full
            h_al = warp_frame(h_prev, flow_trunk) * valid_mask
            occ_trunk = (
                F.interpolate(
                    occ,
                    size=feat_shallow.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                if s == 2
                else occ
            )
            r_gate = torch.sigmoid(
                self.reset_gate(torch.cat([feat_shallow, occ_trunk, h_al], dim=1))
            )
            h_reset = r_gate * h_al
            h_trunk = h_reset
            mask_h = valid_mask
        else:
            mask_h = (
                F.interpolate(valid_mask, scale_factor=s, mode="nearest")
                if s > 1
                else valid_mask
            )
            emb = self.lr_embed(x_t)
            h_al = self._align_hidden(h_prev, flow_full, emb) * mask_h
            cues = occ
            if self.fb_cue:
                flow_bw, _ = self.flow_net(pyr_t, pyr_anchor)
                cues = torch.cat([occ, fb_cues(flow_full, flow_bw)], dim=1)
            r_gate = torch.sigmoid(self.reset_gate(torch.cat([emb, cues, h_al], dim=1)))
            h_reset = r_gate * h_al
            h_trunk = F.pixel_unshuffle(h_reset, s) if s > 1 else h_reset
            if self.early_memory:
                feat_shallow = self.backbone.rvsr_early_stem(h_reset)

        feat_fused = feat_shallow + self.fuse_in(
            torch.cat([feat_shallow, h_trunk], dim=1)
        )
        if look is not None:
            feat_fused = feat_fused + self.fuse_look(
                torch.cat([feat_shallow, look], dim=1)
            )
        feat_deep = self.backbone.forward_body(feat_fused)
        y_t = self.backbone.forward_tail(feat_deep, x_t)

        deep = feat_deep
        if self.memory == "lr" and s > 1:
            deep = F.pixel_shuffle(feat_deep, s)
        if self.memory_norm:
            deep = _rms_channels(deep)
        gin = torch.cat([deep, h_reset], dim=1)
        h_cand = torch.tanh(self.state_cand(gin))
        z_gate = torch.sigmoid(self.update_gate(gin))
        h_next = ((1.0 - z_gate) * h_reset + z_gate * h_cand) * mask_h
        return y_t, h_next, x_warped, flow_full

    def _step_for_ckpt(
        self,
        x_t: Tensor,
        q0: Tensor,
        q1: Tensor,
        q2: Tensor,
        x_anchor: Tensor,
        p0: Tensor,
        p1: Tensor,
        p2: Tensor,
        h_prev: Tensor,
        valid_mask: Tensor,
        look: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self._step(
            x_t, (q0, q1, q2), x_anchor, (p0, p1, p2), h_prev, valid_mask, look
        )

    def forward_step(
        self,
        x_t: Tensor,
        x_anchor: Tensor,
        pyr_anchor: tuple[Tensor, Tensor, Tensor],
        h_prev: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor], Tensor, Tensor]:
        """Single streaming step without look-ahead (the ONNX export target).

        Returns:
            ``(y_t, h_next, pyr_t, x_warped, flow_full)``
        """
        if self.lookahead > 0:
            raise NotImplementedError(
                "forward_step has no look-ahead: use forward_sequence"
            )
        pyr_t = self.flow_net.encode(x_t)
        y_t, h_next, x_warped, flow_full = self._step(
            x_t, pyr_t, x_anchor, pyr_anchor, h_prev, valid_mask, None
        )
        return y_t, h_next, pyr_t, x_warped, flow_full

    @staticmethod
    def _to_trunk(x: Tensor, like: Tensor) -> Tensor:
        if x.shape[-2:] == like.shape[-2:]:
            return x
        return F.interpolate(
            x, size=like.shape[-2:], mode="bilinear", align_corners=False
        )

    def _look_cell(self, e: Tensor, occ: Tensor, b_al: Tensor) -> Tensor:
        r = torch.sigmoid(self.look_reset(torch.cat([e, occ, b_al], dim=1)))
        bh = r * b_al
        gin = torch.cat([e, bh], dim=1)
        z = torch.sigmoid(self.look_update(gin))
        return (1.0 - z) * bh + z * torch.tanh(self.look_cand(gin))

    def _core(
        self,
        x_t: Tensor,
        feat_shallow: Tensor,
        ctx: dict[str, Any] | None,
        flow_full: Tensor,
        flow_trunk: Tensor,
        emb: Tensor | None,
        cues: Tensor,
        h_prev: Tensor,
        valid_mask: Tensor,
        look: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """The memory-dependent part of a step (``_step`` minus the frame-only work,
        which ``forward_sequence`` batches across frames). ``cues`` is the reset
        gate's frame cue: the occlusion at trunk resolution (``"trunk"`` memory) or
        the photometric error (+ ``fb_cues``) at LR (``"lr"``). Returns
        ``(y_t, h_next)``."""
        s = self.trunk_stride
        if ctx is not None:  # the backbone's per-frame context from extract_features
            self.backbone.rvsr_ctx = dict(ctx)
        if self.memory == "trunk":
            h_al = warp_frame(h_prev, flow_trunk) * valid_mask
            r_gate = torch.sigmoid(
                self.reset_gate(torch.cat([feat_shallow, cues, h_al], dim=1))
            )
            h_reset = r_gate * h_al
            h_trunk = h_reset
            mask_h = valid_mask
        else:
            assert emb is not None
            mask_h = (
                F.interpolate(valid_mask, scale_factor=s, mode="nearest")
                if s > 1
                else valid_mask
            )
            h_al = self._align_hidden(h_prev, flow_full, emb) * mask_h
            r_gate = torch.sigmoid(self.reset_gate(torch.cat([emb, cues, h_al], dim=1)))
            h_reset = r_gate * h_al
            h_trunk = F.pixel_unshuffle(h_reset, s) if s > 1 else h_reset
            if self.early_memory:
                feat_shallow = self.backbone.rvsr_early_stem(h_reset)

        feat_fused = feat_shallow + self.fuse_in(
            torch.cat([feat_shallow, h_trunk], dim=1)
        )
        if look is not None:
            feat_fused = feat_fused + self.fuse_look(
                torch.cat([feat_shallow, look], dim=1)
            )
        feat_deep = self.backbone.forward_body(feat_fused)
        y_t = self.backbone.forward_tail(feat_deep, x_t)

        deep = feat_deep
        if self.memory == "lr" and s > 1:
            deep = F.pixel_shuffle(feat_deep, s)
        if self.memory_norm:
            deep = _rms_channels(deep)
        gin = torch.cat([deep, h_reset], dim=1)
        h_cand = torch.tanh(self.state_cand(gin))
        z_gate = torch.sigmoid(self.update_gate(gin))
        h_next = ((1.0 - z_gate) * h_reset + z_gate * h_cand) * mask_h
        return y_t, h_next

    def _graph_runner(self, args: tuple[Any, ...]) -> _CoreGraphs | None:
        """The CUDA graphs for these ``_core`` arguments (captured on first use), or None
        where graphs can't be used: a stochastic backbone (dropout, drop path), whose
        graphed forward and recompute would draw different random numbers, or more input
        signatures than are worth keeping."""
        if self._graph_ok is None:
            self._graph_ok = not any(
                (isinstance(m, nn.Dropout) and m.p > 0)
                or float(getattr(m, "drop_prob", 0.0) or 0.0) > 0
                for m in self.modules()
            )
        if not self._graph_ok:
            return None
        layout, flat = _flatten_core_args(args)
        amp = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        key = (layout, amp)
        runner = self._graphs.get(key)
        if runner is None:
            if len(self._graphs) >= 8:
                return None
            runner = _CoreGraphs(self, layout, flat, amp)
            self._graphs[key] = runner
        return runner

    def forward_sequence(
        self,
        x: Tensor,
        state: RecurrentState | None = None,
        reset_mask: Tensor | None = None,
        skip_mask: Tensor | None = None,
        cut_mask: Tensor | None = None,
        use_checkpoint: bool = False,
        cam_flow: Tensor | None = None,
        n_out: int | None = None,
        layer_flow: Tensor | None = None,
    ) -> tuple[Tensor, RecurrentState]:
        """Unroll over a clip ``(B, T, 3, H, W)``; output its first ``n_out``
        frames (default: all), reading the rest as look-ahead only.

        Everything that doesn't depend on the memory (padding, flow pyramids, the
        flow from each step's anchor, the photometric cues, the backbone's shallow
        features, the whole look-ahead branch, the flow losses) runs batched over
        the clip's frames; only the memory path runs frame by frame. The masks are
        read on the host once, so the unroll never waits on the GPU.

        Args:
            x: Input sequence ``(B, T, 3, H, W)``.
            state: Optional carried ``RecurrentState`` from the previous window.
            reset_mask: Optional bool ``(B, T)``: a new scene starts at step t
                (empty memory; a reset on a look-ahead frame stops the
                look-ahead there).
            skip_mask: Optional bool ``(B, T)`` freezing state and reusing
                ``y_prev`` on held frames.
            cut_mask: Optional bool ``(B, T)`` leaving step t out of the
                photometric flow loss.
            use_checkpoint: Per-step gradient checkpointing during training.
            cam_flow: Optional ``(B, T, 4)`` exact flow to the previous frame on
                synthetic camera moves, ``(valid, r, tx, ty)`` (see
                ``camera_flow_loss``); supervises the flow net when
                ``flow_sup_weight`` > 0.
            layer_flow: Optional ``(B, T, 3, H, W)`` exact per-pixel flow to the
                previous frame on moving-layer streams, ``(fx, fy, valid)``;
                supervises the flow net like ``cam_flow``, on its valid pixels.
            n_out: Frames to output; the returned state is the state after
                the last of them.
        """
        b, t_in, _c, orig_h, orig_w = x.shape
        n_out = t_in if n_out is None else n_out
        if not 1 <= n_out <= t_in:
            raise ValueError(f"n_out must be in [1, {t_in}], got {n_out}")
        out_h, out_w = orig_h * self.upscale, orig_w * self.upscale
        dev = x.device
        k = self.lookahead
        s = self.trunk_stride
        t_used = min(t_in, n_out + k)  # frames anything here depends on

        compute_aux = (
            self.training and self.flow_aux_weight > 0 and not self._flow_aux_ended
        )
        self.flow_aux_loss = None
        compute_sup = (
            self.training
            and self.flow_sup_weight > 0
            and (cam_flow is not None or layer_flow is not None)
        )
        self.flow_sup_loss = None

        # the masks on the host, read once
        def host(m: Tensor | None) -> list[list[bool]] | None:
            return None if m is None else m[:, :t_in].bool().cpu().tolist()

        rm_h, sk_h, cut_h = host(reset_mask), host(skip_mask), host(cut_mask)
        cam_h = (
            host(cam_flow[:, :, 0] > 0)
            if compute_sup and cam_flow is not None
            else None
        )
        lay_h = (
            host(layer_flow[:, :, 2].flatten(2).amax(2) > 0)
            if compute_sup and layer_flow is not None
            else None
        )

        def col(m: list[list[bool]] | None, t: int) -> list[bool]:
            return [False] * b if m is None else [m[i][t] for i in range(b)]

        # the step schedule, decided on the host: what each step does, and the
        # anchor (frame index, or -1 for the carried state's) of every slot
        carried = state
        anc = [-1] * b  # per slot: the frame its anchor is (-1: carried state's)
        has_state = state is not None
        y_prev_none = state is None or state.y_prev is None
        plan: list[dict[str, Any]] = []
        for t in range(n_out):
            rm = col(rm_h, t)
            if not has_state:
                is_reset = [True] * b
                anc = [t] * b
                has_state, y_prev_none = True, True
            elif any(rm):
                is_reset = rm
                anc = [t if r else a for r, a in zip(rm, anc, strict=True)]
                if all(rm):
                    y_prev_none = True
            else:
                is_reset = [False] * b
            sk = col(sk_h, t)
            if sk_h is not None and not y_prev_none:
                eff_skip = [q and not r for q, r in zip(sk, is_reset, strict=True)]
            else:
                eff_skip = [False] * b
            if not y_prev_none and all(eff_skip):
                plan.append({"t": t, "whole_skip": True})
                continue
            step = {
                "t": t,
                "whole_skip": False,
                "anc": list(anc),
                "is_reset": is_reset,
                "eff_skip": eff_skip,
                "partial_skip": (not y_prev_none) and any(eff_skip),
            }
            plan.append(step)
            if step["partial_skip"]:
                anc = [a if q else t for q, a in zip(eff_skip, anc, strict=True)]
            else:
                anc = [t] * b
            y_prev_none = False
        steps = [p for p in plan if not p["whole_skip"]]
        n_s = len(steps)
        if not steps:  # every output frame is held: the carried output, state unchanged
            assert carried is not None and carried.y_prev is not None
            return torch.stack([carried.y_prev] * n_out, dim=1), carried

        # per-frame work, batched over the clip: padding, flow pyramids
        x_pad_all, valid_all, _h, _w = self.pad_frame(x[:, :t_used].flatten(0, 1))
        valid = valid_all[:b]
        xs = x_pad_all.unflatten(0, (b, t_used))  # (B, T, 3, Hp, Wp)
        pyr_all = [f.unflatten(0, (b, t_used)) for f in self.flow_net.encode(x_pad_all)]

        def frames(src: Tensor, ts: list[int]) -> Tensor:
            """Frames ``ts`` of a (B, T, ...) tensor, stacked step-major (S*B, ...)."""
            return src[:, ts].transpose(0, 1).flatten(0, 1)

        def anchor_of(src: Tensor, carried_t: Tensor | None, a: list[int]) -> Tensor:
            """One step's anchor (B, ...): per slot frame ``a[i]`` of ``src``, or the
            carried state's."""
            if all(i >= 0 for i in a) and len(set(a)) == 1:
                return src[:, a[0]]
            parts = []
            for i, ai in enumerate(a):
                if ai < 0:
                    assert carried_t is not None
                    parts.append(carried_t[i : i + 1])
                else:
                    parts.append(src[i : i + 1, ai])
            return torch.cat(parts, dim=0)

        ts = [p["t"] for p in steps]
        c_x = carried.x_anchor if carried is not None else None
        c_p = carried.pyr_anchor if carried is not None else (None, None, None)
        anc_x = torch.cat([anchor_of(xs, c_x, p["anc"]) for p in steps], dim=0)
        anc_pyr = tuple(
            torch.cat([anchor_of(pyr_all[lv], c_p[lv], p["anc"]) for p in steps], 0)
            for lv in range(3)
        )
        x_s = frames(xs, ts)
        pyr_s = tuple(frames(pyr_all[lv], ts) for lv in range(3))
        flow_full_s, flow1_s = self.flow_net(anc_pyr, pyr_s)
        x_warped_s = warp_frame(anc_x, flow_full_s)
        occ_s = (x_s - x_warped_s).abs()
        # with early memory _core runs the stem again (inside the CUDA graph), so this pass only
        # supplies shapes and the frame: no grad, or the stem weights would be used both inside
        # and outside the graph
        with torch.no_grad() if self.early_memory else contextlib.nullcontext():
            feat_s = self.backbone.extract_features(x_s)
        ctx_s: dict[str, Any] | None = getattr(self.backbone, "rvsr_ctx", None)
        emb_s: Tensor | None = None
        if self.memory == "trunk":
            flow_trunk_s = flow1_s if s == 2 else flow_full_s
            cues_s = (
                F.interpolate(
                    occ_s,
                    size=feat_s.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                if s == 2
                else occ_s
            )
        else:
            flow_trunk_s = flow_full_s
            emb_s = self.lr_embed(x_s)
            cues_s = occ_s
            if self.fb_cue:
                flow_bw_s, _ = self.flow_net(pyr_s, anc_pyr)
                cues_s = torch.cat([occ_s, fb_cues(flow_full_s, flow_bw_s)], dim=1)

        def keep(j: int) -> Tensor:
            """1 where frame j+1 continues frame j's scene (no reset at j+1)."""
            if reset_mask is None:
                return torch.ones((b, 1, 1, 1), device=dev, dtype=x.dtype)
            return (~reset_mask[:, j + 1]).to(x.dtype).view(b, 1, 1, 1)

        # look-ahead: every output step's backward chain, batched over steps by depth
        looks: list[Tensor | None] = [None] * n_s
        if k > 0 and n_s:
            embs = self.look_embed(x_pad_all).unflatten(0, (b, t_used))
            back_fl: Tensor | None = None
            back_occ: Tensor | None = None
            if t_used > 1:
                js = list(range(t_used - 1))
                ff, f1 = self.flow_net(
                    tuple(frames(pyr_all[lv], [j + 1 for j in js]) for lv in range(3)),
                    tuple(frames(pyr_all[lv], js) for lv in range(3)),
                )
                occ_b = (
                    frames(xs, js) - warp_frame(frames(xs, [j + 1 for j in js]), ff)
                ).abs()
                like = embs[:, 0]
                back_fl = (f1 if s == 2 else ff).unflatten(0, (len(js), b))
                back_occ = (
                    F.interpolate(
                        occ_b,
                        size=like.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    if occ_b.shape[-2:] != like.shape[-2:]
                    else occ_b
                ).unflatten(0, (len(js), b))
            tops = [min(t + k, t_used - 1) for t in ts]
            bstate: list[Tensor | None] = [None] * n_s
            for i in range(k):
                act = [n for n in range(n_s) if tops[n] - i > ts[n]]
                if not act:
                    break
                e = torch.cat([embs[:, tops[n] - i] for n in act], dim=0)
                if i == 0:
                    b_al = torch.zeros_like(e)
                    occ = torch.zeros_like(e[:, :3])
                else:
                    assert back_fl is not None and back_occ is not None
                    prev = torch.cat([bstate[n] for n in act], dim=0)  # type: ignore[misc]
                    fl = torch.cat([back_fl[tops[n] - i] for n in act], dim=0)
                    kp = torch.cat([keep(tops[n] - i) for n in act], dim=0)
                    b_al = warp_frame(prev, fl) * valid.repeat(len(act), 1, 1, 1) * kp
                    occ = torch.cat([back_occ[tops[n] - i] for n in act], dim=0)
                new = self._look_cell(e, occ, b_al).split(b, dim=0)
                for n, v in zip(act, new, strict=True):
                    bstate[n] = v
            fin = [n for n in range(n_s) if tops[n] > ts[n]]
            if fin:
                assert back_fl is not None and back_occ is not None
                prev = torch.cat([bstate[n] for n in fin], dim=0)  # type: ignore[misc]
                fl = torch.cat([back_fl[ts[n]] for n in fin], dim=0)
                kp = torch.cat([keep(ts[n]) for n in fin], dim=0)
                l_al = warp_frame(prev, fl) * valid.repeat(len(fin), 1, 1, 1) * kp
                e = torch.cat([embs[:, ts[n]] for n in fin], dim=0)
                occ = torch.cat([back_occ[ts[n]] for n in fin], dim=0)
                g = torch.sigmoid(self.look_gate(torch.cat([e, occ, l_al], dim=1)))
                for n, v in zip(fin, (g * l_al).split(b, dim=0), strict=True):
                    looks[n] = v
            for n in range(n_s):
                if looks[n] is None:
                    looks[n] = torch.zeros_like(embs[:, ts[n]])

        def sl(v: Tensor, n: int) -> Tensor:
            return v[n * b : (n + 1) * b]

        # the memory path, frame by frame
        outputs: list[Tensor] = []
        h = carried.h if carried is not None else None
        y_prev = carried.y_prev if carried is not None else None
        n = 0
        for p in plan:
            t = p["t"]
            if p["whole_skip"]:
                assert y_prev is not None
                outputs.append(y_prev)
                continue
            if h is None:
                h = self.zero_memory(xs[:, t])
            elif any(p["is_reset"]):
                if all(p["is_reset"]):
                    h = torch.zeros_like(h)
                else:
                    assert reset_mask is not None
                    rm4 = reset_mask[:, t].view(b, 1, 1, 1)
                    h = torch.where(rm4, torch.zeros_like(h), h)
                if all(p["is_reset"]):
                    y_prev = None
            ctx_n = (
                None
                if ctx_s is None
                else {
                    kk: sl(v, n)
                    if isinstance(v, Tensor) and v.shape[0] == n_s * b
                    else v
                    for kk, v in ctx_s.items()
                }
            )
            args = (
                xs[:, t],
                sl(feat_s, n),
                ctx_n,
                sl(flow_full_s, n),
                sl(flow_trunk_s, n),
                None if emb_s is None else sl(emb_s, n),
                sl(cues_s, n),
                h,
                valid,
                looks[n],
            )
            runner = (
                self._graph_runner(args)
                if self.cuda_graph
                and self.training
                and torch.is_grad_enabled()
                and x.is_cuda
                else None
            )
            if runner is not None:
                y_full, h_next = _GraphedCoreFn.apply(
                    runner, *_flatten_core_args(args)[1]
                )
            elif use_checkpoint and self.training and torch.is_grad_enabled():
                y_full, h_next = grad_checkpoint(self._core, *args, use_reentrant=False)
            else:
                y_full, h_next = self._core(*args)
            y_crop = y_full[:, :, :out_h, :out_w]
            if p["partial_skip"]:
                assert y_prev is not None
                assert skip_mask is not None
                sm = skip_mask[:, t].bool()
                if reset_mask is not None:
                    sm = sm & ~reset_mask[:, t].bool()
                sm4 = sm.view(b, 1, 1, 1)
                y_crop = torch.where(sm4, y_prev, y_crop)
                h = torch.where(sm4, h, h_next)
            else:
                h = h_next
            y_prev = y_crop
            outputs.append(y_crop)
            n += 1

        # flow losses, on the unpadded region of active slots, averaged over the
        # steps that have any
        if n_s and (compute_aux or compute_sup):
            aux_terms: list[Tensor] = []
            sup_terms: list[Tensor] = []
            sel_aux, sel_cam, sel_lay = [], [], []
            for p in steps:
                t = p["t"]
                cut = col(cut_h, t)
                live = [
                    not r and not q
                    for r, q in zip(p["is_reset"], p["eff_skip"], strict=True)
                ]
                sel_aux.append([i for i in range(b) if live[i] and not cut[i]])
                cv, lv = col(cam_h, t), col(lay_h, t)
                sel_cam.append([i for i in range(b) if live[i] and cv[i]])
                sel_lay.append([i for i in range(b) if live[i] and lv[i]])
            flat = [n * b + i for n, ii in enumerate(sel_aux) for i in ii]
            flat += [n * b + i for n, ii in enumerate(sel_cam) for i in ii]
            flat += [n * b + i for n, ii in enumerate(sel_lay) for i in ii]
            idx_all = (
                torch.tensor(flat, dtype=torch.long)
                .pin_memory()
                .to(dev, non_blocking=True)
            )
            pos = 0

            def take(sel: list[list[int]]) -> list[tuple[int, Tensor]]:
                nonlocal pos
                res = []
                for n, ii in enumerate(sel):
                    if ii:
                        res.append((n, idx_all[pos : pos + len(ii)]))
                        pos += len(ii)
                return res

            g_aux, g_cam, g_lay = take(sel_aux), take(sel_cam), take(sel_lay)
            if compute_aux:
                for _n, idx in g_aux:
                    xw_u = x_warped_s.index_select(0, idx)[:, :, :orig_h, :orig_w]
                    xp_u = x_s.index_select(0, idx)[:, :, :orig_h, :orig_w]
                    fl_u = flow_full_s.index_select(0, idx)[:, :, :orig_h, :orig_w]
                    aux_terms.append(
                        (xw_u - xp_u).abs().mean()
                        + self.flow_aux_smooth_weight * flow_smoothness(fl_u, xp_u)
                    )
                if aux_terms:
                    self.flow_aux_loss = torch.stack(aux_terms).mean()
            if compute_sup:
                # per step: camera term, then layer term (the unrolled order)
                terms: dict[int, list[Tensor]] = {}
                if cam_flow is not None:
                    for n, idx in g_cam:
                        ib = idx - n * b
                        terms.setdefault(n, []).append(
                            camera_flow_loss(
                                flow_full_s.index_select(0, idx)[
                                    :, :, :orig_h, :orig_w
                                ].float(),
                                cam_flow[:, ts[n], 1:].index_select(0, ib),
                            )
                        )
                if layer_flow is not None:
                    for n, idx in g_lay:
                        ib = idx - n * b
                        terms.setdefault(n, []).append(
                            dense_flow_loss(
                                flow_full_s.index_select(0, idx)[
                                    :, :, :orig_h, :orig_w
                                ].float(),
                                layer_flow[:, ts[n]].index_select(0, ib).float(),
                            )
                        )
                for n in sorted(terms):
                    sup_terms.extend(terms[n])
                if sup_terms:
                    self.flow_sup_loss = torch.stack(sup_terms).mean()

        # the state after the last output step
        final_anc = anc
        fx = anchor_of(xs, carried.x_anchor if carried is not None else None, final_anc)
        f0, f1, f2 = (
            anchor_of(
                pyr_all[lv],
                carried.pyr_anchor[lv] if carried is not None else None,
                final_anc,
            )
            for lv in range(3)
        )
        fp = (f0, f1, f2)
        assert h is not None
        return torch.stack(outputs, dim=1), RecurrentState(
            x_anchor=fx, pyr_anchor=fp, h=h, y_prev=y_prev
        )

    def forward(
        self,
        x: Tensor,
        state: RecurrentState | None = None,
        reset_mask: Tensor | None = None,
        skip_mask: Tensor | None = None,
        cut_mask: Tensor | None = None,
        use_checkpoint: bool = False,
        return_state: bool = False,
        cam_flow: Tensor | None = None,
        n_out: int | None = None,
        layer_flow: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, RecurrentState]:
        """Unrolling 5D forward ``(B, T, 3, H, W) -> (B, n_out, 3, sH, sW)``."""
        y_seq, next_state = self.forward_sequence(
            x,
            state=state,
            reset_mask=reset_mask,
            skip_mask=skip_mask,
            cut_mask=cut_mask,
            use_checkpoint=use_checkpoint,
            cam_flow=cam_flow,
            n_out=n_out,
            layer_flow=layer_flow,
        )
        if return_state:
            return y_seq, next_state
        return y_seq


def _he_init(layers: nn.Module) -> None:
    for m in layers.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def _zero_conv(m: nn.Module) -> None:
    """Zero a conv's weight and bias (a zero-initialised head or fusion)."""
    assert isinstance(m, nn.Conv2d)
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)


@ARCH_REGISTRY.register()
def rvsr(
    backbone: dict[str, Any] | None = None,
    scale: int = 2,
    memory: str = "lr",
    alignment: str = "flow",
    hidden_channels: int = 64,
    lookahead: int = 3,
    lookahead_channels: int = 32,
    flow_base_ch: int = 32,
    gate_kernel_size: int = 3,
    align: int = 32,
    dcn_groups: int = 8,
    dcn_max_residue: float = 10.0,
    flow_aux_weight: float = 0.1,
    flow_aux_smooth_weight: float = 0.1,
    flow_aux_anneal_iters: int = 100000,
    flow_sup_weight: float = 0.1,
    fb_cue: bool = False,
    cuda_graph: bool = False,
    memory_norm: bool = False,
) -> RVSR:
    """Recurrent VSR with every design option open (see ``RVSR``)."""
    return RVSR(
        backbone=backbone,
        scale=scale,
        memory=memory,
        alignment=alignment,
        hidden_channels=hidden_channels,
        lookahead=lookahead,
        lookahead_channels=lookahead_channels,
        flow_base_ch=flow_base_ch,
        gate_kernel_size=gate_kernel_size,
        align=align,
        dcn_groups=dcn_groups,
        dcn_max_residue=dcn_max_residue,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
        fb_cue=fb_cue,
        cuda_graph=cuda_graph,
        memory_norm=memory_norm,
    )


# The design each preset fixes; the backbone, scale, padding and loss weights
# stay open.
RVSR_PRESETS: dict[str, dict[str, Any]] = {
    "rvsr_fast": {
        "memory": "lr",
        "alignment": "flow",
        "hidden_channels": 64,
        "lookahead": 3,
        "lookahead_channels": 32,
        "flow_base_ch": 32,
        "gate_kernel_size": 3,
    },
}


@ARCH_REGISTRY.register()
def rvsr_fast(
    backbone: dict[str, Any] | None = None,
    scale: int = 2,
    align: int = 32,
    flow_aux_weight: float = 0.1,
    flow_aux_smooth_weight: float = 0.1,
    flow_aux_anneal_iters: int = 100000,
    flow_sup_weight: float = 0.1,
) -> RVSR:
    """Light recurrent VSR: LR-resolution memory aligned by a learned flow,
    plus a 3-frame look-ahead."""
    return RVSR(
        backbone=backbone,
        scale=scale,
        align=align,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
        **RVSR_PRESETS["rvsr_fast"],
    )


# Pilot names, kept so their configs and checkpoints still load. Each fixes
# the design it had; the state dicts are unchanged.
@ARCH_REGISTRY.register()
def recurrent_wrapper(
    backbone: dict[str, Any] | None = None,
    scale: int = 2,
    hidden_channels: int = 32,
    flow_base_ch: int = 32,
    gate_kernel_size: int = 1,
    align: int = 32,
    flow_aux_weight: float = 0.1,
    flow_aux_smooth_weight: float = 0.1,
    flow_aux_anneal_iters: int = 100000,
    flow_sup_weight: float = 0.0,
) -> RVSR:
    return RVSR(
        backbone=backbone,
        scale=scale,
        memory="trunk",
        hidden_channels=hidden_channels,
        lookahead=0,
        flow_base_ch=flow_base_ch,
        gate_kernel_size=gate_kernel_size,
        align=align,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
    )


@ARCH_REGISTRY.register()
def recurrent_wrapper_v2(
    backbone: dict[str, Any] | None = None,
    scale: int = 2,
    hidden_channels: int = 64,
    flow_base_ch: int = 32,
    gate_kernel_size: int = 3,
    align: int = 32,
    alignment: str = "flow",
    dcn_groups: int = 8,
    dcn_max_residue: float = 10.0,
    flow_aux_weight: float = 0.1,
    flow_aux_smooth_weight: float = 0.1,
    flow_aux_anneal_iters: int = 100000,
    flow_sup_weight: float = 0.0,
) -> RVSR:
    return RVSR(
        backbone=backbone,
        scale=scale,
        memory="lr",
        alignment=alignment,
        hidden_channels=hidden_channels,
        lookahead=0,
        flow_base_ch=flow_base_ch,
        gate_kernel_size=gate_kernel_size,
        align=align,
        dcn_groups=dcn_groups,
        dcn_max_residue=dcn_max_residue,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
    )


@ARCH_REGISTRY.register()
def recurrent_wrapper_v3(
    backbone: dict[str, Any] | None = None,
    scale: int = 2,
    hidden_channels: int = 64,
    flow_base_ch: int = 32,
    gate_kernel_size: int = 3,
    align: int = 32,
    alignment: str = "flow",
    dcn_groups: int = 8,
    dcn_max_residue: float = 10.0,
    lookahead: int = 3,
    lookahead_channels: int = 32,
    flow_aux_weight: float = 0.1,
    flow_aux_smooth_weight: float = 0.1,
    flow_aux_anneal_iters: int = 100000,
    flow_sup_weight: float = 0.0,
) -> RVSR:
    return RVSR(
        backbone=backbone,
        scale=scale,
        memory="lr",
        alignment=alignment,
        hidden_channels=hidden_channels,
        lookahead=lookahead,
        lookahead_channels=lookahead_channels,
        flow_base_ch=flow_base_ch,
        gate_kernel_size=gate_kernel_size,
        align=align,
        dcn_groups=dcn_groups,
        dcn_max_residue=dcn_max_residue,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
    )


# Registered names that build an RVSR, and the look-ahead each reads by default.
RVSR_TYPES: dict[str, int] = {
    "rvsr": 3,
    "rvsr_fast": 3,
    "recurrent_wrapper": 0,
    "recurrent_wrapper_v2": 0,
    "recurrent_wrapper_v3": 3,
}


def rvsr_lookahead(network_g: dict[str, Any] | None) -> int:
    """Frames of look-ahead a generator config reads past each output frame
    (0 for anything that is not an RVSR)."""
    if not network_g:
        return 0
    name = str(network_g.get("type", "")).lower()
    if name not in RVSR_TYPES:
        return 0
    if name in RVSR_PRESETS:
        return int(RVSR_PRESETS[name]["lookahead"])
    if name in ("recurrent_wrapper", "recurrent_wrapper_v2"):
        return 0
    return max(0, int(network_g.get("lookahead", RVSR_TYPES[name])))
