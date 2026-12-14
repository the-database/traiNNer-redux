from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from spandrel.__helpers.model_descriptor import StateDict
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from traiNNer.utils.registry import ARCH_REGISTRY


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
                nn.init.zeros_(m.bias)
        self.zero_init_flow_heads()

    def zero_init_flow_heads(self) -> None:
        for dec in (self.dec1, self.dec2, self.dec3):
            nn.init.zeros_(dec[-1].weight)
            nn.init.zeros_(dec[-1].bias)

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
    """Recurrent video SR around any single-image backbone.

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

        self.backbone: nn.Module = build_network(backbone)
        for attr in ("extract_features", "forward_body", "forward_tail"):
            if not callable(getattr(self.backbone, attr, None)):
                raise TypeError(
                    f"RVSR backbone {type(self.backbone).__name__} must implement "
                    "extract_features, forward_body, and forward_tail."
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
        self.feat_channels = int(getattr(self.backbone, "embed_dim", 96))
        self.trunk_stride = int(getattr(self.backbone, "trunk_stride", 1))
        if self.trunk_stride not in (1, 2):
            raise ValueError(
                f"RVSR supports trunk_stride 1 or 2, got {self.trunk_stride}"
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
                nn.init.zeros_(self.dcn_offset[-1].weight)
                nn.init.zeros_(self.dcn_offset[-1].bias)
                self.dcn_weight = nn.Parameter(torch.empty(c_h, c_h, 3, 3))
                self.dcn_bias = nn.Parameter(torch.zeros(c_h))
                nn.init.kaiming_uniform_(self.dcn_weight, a=5**0.5)
        # zero-initialised fusion: exactly the backbone's SISR output at first
        nn.init.zeros_(self.fuse_in.weight)
        nn.init.zeros_(self.fuse_in.bias)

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
            nn.init.zeros_(self.fuse_look.weight)
            nn.init.zeros_(self.fuse_look.bias)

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
                padding=1,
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
        t_used = min(t_in, n_out + k)  # frames anything here depends on

        compute_aux = (
            self.training and self.flow_aux_weight > 0 and not self._flow_aux_ended
        )
        aux_sum: Tensor | None = None
        aux_count = 0
        self.flow_aux_loss = None
        compute_sup = (
            self.training
            and self.flow_sup_weight > 0
            and (cam_flow is not None or layer_flow is not None)
        )
        sup_sum: Tensor | None = None
        sup_count = 0
        self.flow_sup_loss = None

        # per-frame work, done once: padding, flow pyramid, look embedding
        pads = [self.pad_frame(x[:, j]) for j in range(t_used)]
        xs = [p[0] for p in pads]
        valid = pads[0][1]
        pyrs = [self.flow_net.encode(xp) for xp in xs]
        s = self.trunk_stride
        embs: list[Tensor] = []
        back: list[
            tuple[Tensor, Tensor]
        ] = []  # frame j -> j+1: (flow_trunk, occ_trunk)
        if k > 0:
            embs = [self.look_embed(xp) for xp in xs]
            for j in range(t_used - 1):
                ff, f1 = self.flow_net(pyrs[j + 1], pyrs[j])
                occ = (xs[j] - warp_frame(xs[j + 1], ff)).abs()
                back.append((f1 if s == 2 else ff, self._to_trunk(occ, embs[j])))

        def keep(j: int) -> Tensor:
            """1 where frame j+1 continues frame j's scene (no reset at j+1)."""
            if reset_mask is None:
                return torch.ones((b, 1, 1, 1), device=dev, dtype=x.dtype)
            return (~reset_mask[:, j + 1]).to(x.dtype).view(b, 1, 1, 1)

        def look_at(t: int) -> Tensor | None:
            """Gated look-ahead state for output frame t (None without the
            branch; zeros where no future frame is available)."""
            if k == 0:
                return None
            top = min(t + k, t_used - 1)
            if top <= t:
                return torch.zeros_like(embs[t])
            bstate: Tensor | None = None
            for j in range(top, t, -1):
                if bstate is None:
                    b_al = torch.zeros_like(embs[j])
                    occ = torch.zeros_like(back[0][1])
                else:
                    fl, occ = back[j]
                    b_al = warp_frame(bstate, fl) * valid * keep(j)
                bstate = self._look_cell(embs[j], occ, b_al)
            assert bstate is not None
            fl, occ = back[t]
            l_al = warp_frame(bstate, fl) * valid * keep(t)
            g = torch.sigmoid(self.look_gate(torch.cat([embs[t], occ, l_al], dim=1)))
            return g * l_al

        outputs: list[Tensor] = []
        for t in range(n_out):
            x_pad, valid_mask = xs[t], valid
            rm_t: Tensor | None = reset_mask[:, t] if reset_mask is not None else None

            if state is None:
                state = RecurrentState(
                    x_anchor=x_pad,
                    pyr_anchor=pyrs[t],
                    h=self.zero_memory(x_pad),
                    y_prev=None,
                )
                is_reset = torch.ones(b, dtype=torch.bool, device=dev)
            elif rm_t is not None and bool(rm_t.any()):
                rm4 = rm_t.view(b, 1, 1, 1)
                state = RecurrentState(
                    x_anchor=torch.where(rm4, x_pad, state.x_anchor),
                    pyr_anchor=(
                        torch.where(rm4, pyrs[t][0], state.pyr_anchor[0]),
                        torch.where(rm4, pyrs[t][1], state.pyr_anchor[1]),
                        torch.where(rm4, pyrs[t][2], state.pyr_anchor[2]),
                    ),
                    h=torch.where(rm4, torch.zeros_like(state.h), state.h),
                    y_prev=None if bool(rm_t.all()) else state.y_prev,
                )
                is_reset = rm_t
            else:
                is_reset = torch.zeros(b, dtype=torch.bool, device=dev)

            # never skip a slot on a reset step (or when y_prev is None)
            if skip_mask is not None and state.y_prev is not None:
                eff_skip = skip_mask[:, t] & (~is_reset)
            else:
                eff_skip = torch.zeros(b, dtype=torch.bool, device=dev)
            if state.y_prev is not None and bool(eff_skip.all()):
                outputs.append(state.y_prev)
                continue

            look = look_at(t)
            if use_checkpoint and self.training and torch.is_grad_enabled():
                y_full, h_next, x_warped, flow_full = grad_checkpoint(
                    self._step_for_ckpt,
                    x_pad,
                    *pyrs[t],
                    state.x_anchor,
                    *state.pyr_anchor,
                    state.h,
                    valid_mask,
                    look,
                    use_reentrant=False,
                )
            else:
                y_full, h_next, x_warped, flow_full = self._step(
                    x_pad,
                    pyrs[t],
                    state.x_anchor,
                    state.pyr_anchor,
                    state.h,
                    valid_mask,
                    look,
                )
            y_crop = y_full[:, :, :out_h, :out_w]

            # flow losses only on the unpadded region of active slots
            if compute_aux:
                is_cut = (
                    cut_mask[:, t]
                    if cut_mask is not None
                    else torch.zeros(b, dtype=torch.bool, device=dev)
                )
                active = (~is_reset) & (~eff_skip) & (~is_cut)
                if bool(active.any()):
                    xw_u = x_warped[active, :, :orig_h, :orig_w]
                    xp_u = x_pad[active, :, :orig_h, :orig_w]
                    fl_u = flow_full[active, :, :orig_h, :orig_w]
                    step_aux = (xw_u - xp_u).abs().mean() + (
                        self.flow_aux_smooth_weight * flow_smoothness(fl_u, xp_u)
                    )
                    aux_sum = step_aux if aux_sum is None else aux_sum + step_aux
                    aux_count += 1
            if compute_sup:
                live = (~is_reset) & (~eff_skip)
                if cam_flow is not None:
                    sup = (cam_flow[:, t, 0] > 0) & live
                    if bool(sup.any()):
                        step_sup = camera_flow_loss(
                            flow_full[sup, :, :orig_h, :orig_w].float(),
                            cam_flow[sup, t, 1:],
                        )
                        sup_sum = step_sup if sup_sum is None else sup_sum + step_sup
                        sup_count += 1
                if layer_flow is not None:
                    sup = (layer_flow[:, t, 2].flatten(1).amax(1) > 0) & live
                    if bool(sup.any()):
                        step_sup = dense_flow_loss(
                            flow_full[sup, :, :orig_h, :orig_w].float(),
                            layer_flow[sup, t].float(),
                        )
                        sup_sum = step_sup if sup_sum is None else sup_sum + step_sup
                        sup_count += 1

            # per-slot held-frame freeze when only some slots are skipped
            if state.y_prev is not None and bool(eff_skip.any()):
                sm4 = eff_skip.view(b, 1, 1, 1)
                y_crop = torch.where(sm4, state.y_prev, y_crop)
                state = RecurrentState(
                    x_anchor=torch.where(sm4, state.x_anchor, x_pad),
                    pyr_anchor=(
                        torch.where(sm4, state.pyr_anchor[0], pyrs[t][0]),
                        torch.where(sm4, state.pyr_anchor[1], pyrs[t][1]),
                        torch.where(sm4, state.pyr_anchor[2], pyrs[t][2]),
                    ),
                    h=torch.where(sm4, state.h, h_next),
                    y_prev=y_crop,
                )
            else:
                state = RecurrentState(
                    x_anchor=x_pad, pyr_anchor=pyrs[t], h=h_next, y_prev=y_crop
                )
            outputs.append(y_crop)

        if aux_sum is not None and aux_count > 0:
            self.flow_aux_loss = aux_sum / aux_count
        if sup_sum is not None and sup_count > 0:
            self.flow_sup_loss = sup_sum / sup_count
        assert state is not None
        return torch.stack(outputs, dim=1), state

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
