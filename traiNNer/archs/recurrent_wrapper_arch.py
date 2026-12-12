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
    h: Tensor  # (B, C_h, H_trunk, W_trunk)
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


class RecurrentWrapper(nn.Module):
    """Feature-space causal recurrent VSR wrapper around any SISR backbone.

    Uses ``FlowPyramidNet`` coarse-to-fine alignment (with cached anchor pyramid
    and direct ``flow1`` at LR/2), per-channel occlusion-aware ConvGRU gating,
    and deep pre-upsampler feature state at the backbone's native trunk
    resolution.

    Backbones that implement ``extract_features(x)``, ``forward_body(feat)``,
    and ``forward_tail(feat_deep, x)`` run in full feature-space mode with exact
    step-0 SISR warm-start equivalence at sizes divisible by ``align`` (32)
    (non-multiples of 32 differ slightly near the bottom/right padded border).
    """

    is_recurrent: bool = True

    def __init__(
        self,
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
    ) -> None:
        super().__init__()
        from traiNNer.archs import build_network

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
        self.upscale = scale
        self.hidden_channels = hidden_channels
        self.align = align
        self.gate_kernel_size = gate_kernel_size

        for attr in ("extract_features", "forward_body", "forward_tail"):
            if not callable(getattr(self.backbone, attr, None)):
                raise TypeError(
                    f"RecurrentWrapper backbone {type(self.backbone).__name__} "
                    f"must implement extract_features, forward_body, and forward_tail."
                )

        self.feat_channels = int(getattr(self.backbone, "embed_dim", 96))
        self.trunk_stride = int(getattr(self.backbone, "trunk_stride", 1))
        if self.trunk_stride not in (1, 2):
            raise ValueError(
                f"RecurrentWrapper supports trunk_stride 1 or 2, got {self.trunk_stride}"
            )

        self.flow_net = FlowPyramidNet(in_ch=3, base_ch=flow_base_ch)

        k = gate_kernel_size
        p = k // 2
        c_f = self.feat_channels
        c_h = hidden_channels

        # Per-channel occlusion-aware reset gate
        self.reset_gate = nn.Conv2d(c_f + 3 + c_h, c_h, k, 1, p)
        # Zero-init fusion into trunk -> exact step-0 SISR warm-start equivalence
        self.fuse_in = nn.Conv2d(c_f + c_h, c_f, k, 1, p)
        nn.init.zeros_(self.fuse_in.weight)
        nn.init.zeros_(self.fuse_in.bias)

        # ConvGRU candidate & convex update gate on re-synthesised deep features
        self.state_cand = nn.Conv2d(c_f + c_h, c_h, k, 1, p)
        self.update_gate = nn.Conv2d(c_f + c_h, c_h, k, 1, p)

        # Auxiliary photometric flow supervision (prevents zero-grad deadlock on flow_net)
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

    def init_state(self, x_pad: Tensor) -> RecurrentState:
        """Create a cold-start state (h = 0, anchor = x_pad) for a padded frame."""
        b, _c, h_pad, w_pad = x_pad.shape
        h_tr = h_pad // self.trunk_stride
        w_tr = w_pad // self.trunk_stride
        h0 = torch.zeros(
            (b, self.hidden_channels, h_tr, w_tr),
            device=x_pad.device,
            dtype=x_pad.dtype,
        )
        pyr0 = self.flow_net.encode(x_pad)
        return RecurrentState(x_anchor=x_pad, pyr_anchor=pyr0, h=h0, y_prev=None)

    def forward_step(
        self,
        x_t: Tensor,
        x_anchor: Tensor,
        pyr_anchor: tuple[Tensor, Tensor, Tensor],
        h_prev: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor], Tensor, Tensor]:
        """Single aligned recurrent step (static-graph / ONNX export target).

        Returns:
            ``(y_t, h_next, pyr_t, x_warped, flow_full)``
        """
        pyr_t = self.flow_net.encode(x_t)
        flow_full, flow1 = self.flow_net(pyr_anchor, pyr_t)

        x_warped = warp_frame(x_anchor, flow_full)
        occ_res = (x_t - x_warped).abs()
        flow_trunk = flow1 if self.trunk_stride == 2 else flow_full
        h_warped = warp_frame(h_prev, flow_trunk) * valid_mask

        feat_shallow = self.backbone.extract_features(x_t)
        if self.trunk_stride == 2:
            occ_trunk = F.interpolate(
                occ_res,
                size=feat_shallow.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        else:
            occ_trunk = occ_res

        r_gate = torch.sigmoid(
            self.reset_gate(torch.cat([feat_shallow, occ_trunk, h_warped], dim=1))
        )
        h_reset = r_gate * h_warped

        feat_fused = feat_shallow + self.fuse_in(
            torch.cat([feat_shallow, h_reset], dim=1)
        )
        feat_deep = self.backbone.forward_body(feat_fused)
        y_t = self.backbone.forward_tail(feat_deep, x_t)

        h_cand = torch.tanh(self.state_cand(torch.cat([feat_deep, h_reset], dim=1)))
        z_gate = torch.sigmoid(self.update_gate(torch.cat([feat_deep, h_reset], dim=1)))
        h_next = ((1.0 - z_gate) * h_reset + z_gate * h_cand) * valid_mask

        return y_t, h_next, pyr_t, x_warped, flow_full

    def _step_for_ckpt(
        self,
        x_t: Tensor,
        x_anchor: Tensor,
        p0: Tensor,
        p1: Tensor,
        p2: Tensor,
        h_prev: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        y_t, h_next, pyr_t, x_warped, flow_full = self.forward_step(
            x_t, x_anchor, (p0, p1, p2), h_prev, valid_mask
        )
        return y_t, h_next, pyr_t[0], pyr_t[1], pyr_t[2], x_warped, flow_full

    def forward_sequence(
        self,
        x: Tensor,
        state: RecurrentState | None = None,
        reset_mask: Tensor | None = None,
        skip_mask: Tensor | None = None,
        cut_mask: Tensor | None = None,
        use_checkpoint: bool = False,
        cam_flow: Tensor | None = None,
    ) -> tuple[Tensor, RecurrentState]:
        """Unroll ``forward_step`` over a 5D clip ``(B, T, 3, H, W)``.

        Args:
            x: Input sequence ``(B, T, 3, H, W)``.
            state: Optional carried ``RecurrentState`` from the previous window.
            reset_mask: Optional bool tensor ``(B, T)`` resetting individual
                batch slots to ``h = 0`` before step ``t``.
            skip_mask: Optional bool tensor ``(B, T)`` freezing state and
                reusing ``y_prev`` on held frames.
            use_checkpoint: Apply per-step gradient checkpointing during training.
            cam_flow: Optional ``(B, T, 4)`` exact flow to the previous frame on
                synthetic camera moves, ``(valid, r, tx, ty)`` (see
                ``camera_flow_loss``); supervises the flow net when
                ``flow_sup_weight`` > 0.
        """
        b, t_len, _c, orig_h, orig_w = x.shape
        out_h = orig_h * self.upscale
        out_w = orig_w * self.upscale

        compute_aux = (
            self.training and self.flow_aux_weight > 0 and not self._flow_aux_ended
        )
        aux_sum: Tensor | None = None
        aux_count = 0
        self.flow_aux_loss = None
        compute_sup = (
            self.training and self.flow_sup_weight > 0 and cam_flow is not None
        )
        sup_sum: Tensor | None = None
        sup_count = 0
        self.flow_sup_loss = None

        outputs: list[Tensor] = []

        for t in range(t_len):
            x_pad, valid_mask, _, _ = self.pad_frame(x[:, t])
            rm_t: Tensor | None = reset_mask[:, t] if reset_mask is not None else None

            if state is None:
                state = self.init_state(x_pad)
                is_reset = torch.ones(b, dtype=torch.bool, device=x.device)
            elif rm_t is not None and bool(rm_t.any()):
                fresh = self.init_state(x_pad)
                rm4 = rm_t.view(b, 1, 1, 1)
                state = RecurrentState(
                    x_anchor=torch.where(rm4, fresh.x_anchor, state.x_anchor),
                    pyr_anchor=(
                        torch.where(rm4, fresh.pyr_anchor[0], state.pyr_anchor[0]),
                        torch.where(rm4, fresh.pyr_anchor[1], state.pyr_anchor[1]),
                        torch.where(rm4, fresh.pyr_anchor[2], state.pyr_anchor[2]),
                    ),
                    h=torch.where(rm4, fresh.h, state.h),
                    y_prev=None if bool(rm_t.all()) else state.y_prev,
                )
                is_reset = rm_t
            else:
                is_reset = torch.zeros(b, dtype=torch.bool, device=x.device)

            # Enforce: never skip a slot on a reset step (or when y_prev is None)
            if skip_mask is not None and state.y_prev is not None:
                eff_skip = skip_mask[:, t] & (~is_reset)
            else:
                eff_skip = torch.zeros(b, dtype=torch.bool, device=x.device)

            # Fast path when all slots in the batch are held-skipped
            if state.y_prev is not None and bool(eff_skip.all()):
                outputs.append(state.y_prev)
                continue

            if use_checkpoint and self.training and torch.is_grad_enabled():
                y_full, h_next, p0, p1, p2, x_warped, flow_full = grad_checkpoint(
                    self._step_for_ckpt,
                    x_pad,
                    state.x_anchor,
                    state.pyr_anchor[0],
                    state.pyr_anchor[1],
                    state.pyr_anchor[2],
                    state.h,
                    valid_mask,
                    use_reentrant=False,
                )
                pyr_t = (p0, p1, p2)
            else:
                y_full, h_next, pyr_t, x_warped, flow_full = self.forward_step(
                    x_pad, state.x_anchor, state.pyr_anchor, state.h, valid_mask
                )

            y_crop = y_full[:, :, :out_h, :out_w]

            # Compute auxiliary flow loss only on unpadded region and active
            # (non-reset, non-skipped, non-cut) slots
            if compute_aux:
                is_cut = (
                    cut_mask[:, t]
                    if cut_mask is not None
                    else torch.zeros(b, dtype=torch.bool, device=x.device)
                )
                active = (~is_reset) & (~eff_skip) & (~is_cut)
                if bool(active.any()):
                    xw_u = x_warped[active, :, :orig_h, :orig_w]
                    xp_u = x_pad[active, :, :orig_h, :orig_w]
                    fl_u = flow_full[active, :, :orig_h, :orig_w]
                    err = (xw_u - xp_u).abs().mean()
                    smooth = flow_smoothness(fl_u, xp_u)
                    step_aux = err + self.flow_aux_smooth_weight * smooth
                    aux_sum = step_aux if aux_sum is None else aux_sum + step_aux
                    aux_count += 1

            if compute_sup:
                assert cam_flow is not None
                sup = (cam_flow[:, t, 0] > 0) & (~is_reset) & (~eff_skip)
                if bool(sup.any()):
                    step_sup = camera_flow_loss(
                        flow_full[sup, :, :orig_h, :orig_w].float(),
                        cam_flow[sup, t, 1:],
                    )
                    sup_sum = step_sup if sup_sum is None else sup_sum + step_sup
                    sup_count += 1

            # Per-slot held-frame freeze when only a subset of slots are skipped
            if state.y_prev is not None and bool(eff_skip.any()):
                sm4 = eff_skip.view(b, 1, 1, 1)
                y_crop = torch.where(sm4, state.y_prev, y_crop)
                state = RecurrentState(
                    x_anchor=torch.where(sm4, state.x_anchor, x_pad),
                    pyr_anchor=(
                        torch.where(sm4, state.pyr_anchor[0], pyr_t[0]),
                        torch.where(sm4, state.pyr_anchor[1], pyr_t[1]),
                        torch.where(sm4, state.pyr_anchor[2], pyr_t[2]),
                    ),
                    h=torch.where(sm4, state.h, h_next),
                    y_prev=y_crop,
                )
            else:
                state = RecurrentState(
                    x_anchor=x_pad, pyr_anchor=pyr_t, h=h_next, y_prev=y_crop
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
    ) -> Tensor | tuple[Tensor, RecurrentState]:
        """Unrolling 5D forward ``(B, T, 3, H, W) -> (B, T, 3, sH, sW)``."""
        y_seq, next_state = self.forward_sequence(
            x,
            state=state,
            reset_mask=reset_mask,
            skip_mask=skip_mask,
            cut_mask=cut_mask,
            use_checkpoint=use_checkpoint,
            cam_flow=cam_flow,
        )
        if return_state:
            return y_seq, next_state
        return y_seq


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
) -> RecurrentWrapper:
    return RecurrentWrapper(
        backbone=backbone,
        scale=scale,
        hidden_channels=hidden_channels,
        flow_base_ch=flow_base_ch,
        gate_kernel_size=gate_kernel_size,
        align=align,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
    )


class RecurrentWrapperV2(RecurrentWrapper):
    """``RecurrentWrapper`` with a high-resolution memory (BasicVSR++-style).

    The hidden state lives at the full LR resolution (not the backbone's trunk
    resolution) and is aligned either by the flow (``alignment: flow``) or by a
    flow-guided deformable convolution (``alignment: dcn``: the flow gives each
    kernel tap's base offset, a small network adds a bounded residual and a
    modulation mask). The gates see a light LR-resolution embedding of the
    frame. The memory enters the backbone's shallow features pixel-unshuffled to
    the trunk resolution through a zero-initialised fusion (exact SISR at step
    0), and is updated from the deep features pixel-shuffled back to LR.
    """

    def __init__(
        self,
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
    ) -> None:
        super().__init__(
            backbone=backbone,
            scale=scale,
            hidden_channels=hidden_channels,
            flow_base_ch=flow_base_ch,
            gate_kernel_size=gate_kernel_size,
            align=align,
            flow_aux_weight=flow_aux_weight,
            flow_aux_smooth_weight=flow_aux_smooth_weight,
            flow_aux_anneal_iters=flow_aux_anneal_iters,
            flow_sup_weight=flow_sup_weight,
        )
        if alignment not in ("flow", "dcn"):
            raise ValueError(f"alignment must be 'flow' or 'dcn', got {alignment!r}")
        s = self.trunk_stride
        if self.feat_channels % (s * s):
            raise ValueError(
                f"feature channels {self.feat_channels} must divide by {s * s}"
            )
        self.alignment = alignment
        self.dcn_groups = dcn_groups
        self.dcn_max_residue = dcn_max_residue
        k, p = gate_kernel_size, gate_kernel_size // 2
        c_h, c_f = hidden_channels, self.feat_channels
        c_d = c_f // (s * s)  # deep features shuffled to LR
        self.lr_embed = nn.Sequential(
            nn.Conv2d(3, c_h, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c_h, c_h, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        for m in self.lr_embed:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)
        self.reset_gate = nn.Conv2d(c_h + 3 + c_h, c_h, k, 1, p)
        self.fuse_in = nn.Conv2d(c_f + c_h * s * s, c_f, k, 1, p)
        nn.init.zeros_(self.fuse_in.weight)
        nn.init.zeros_(self.fuse_in.bias)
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
            for m in self.dcn_offset[:-1]:
                if isinstance(
                    m, nn.Conv2d
                ):  # unit-scale activations (see FlowPyramidNet)
                    nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                    nn.init.zeros_(m.bias)
            nn.init.zeros_(self.dcn_offset[-1].weight)
            nn.init.zeros_(self.dcn_offset[-1].bias)
            self.dcn_weight = nn.Parameter(torch.empty(c_h, c_h, 3, 3))
            self.dcn_bias = nn.Parameter(torch.zeros(c_h))
            nn.init.kaiming_uniform_(self.dcn_weight, a=5**0.5)

    def init_state(self, x_pad: Tensor) -> RecurrentState:
        b, _c, h_pad, w_pad = x_pad.shape
        h0 = torch.zeros(
            (b, self.hidden_channels, h_pad, w_pad),
            device=x_pad.device,
            dtype=x_pad.dtype,
        )
        return RecurrentState(
            x_anchor=x_pad, pyr_anchor=self.flow_net.encode(x_pad), h=h0, y_prev=None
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

    def forward_step(
        self,
        x_t: Tensor,
        x_anchor: Tensor,
        pyr_anchor: tuple[Tensor, Tensor, Tensor],
        h_prev: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor], Tensor, Tensor]:
        s = self.trunk_stride
        pyr_t = self.flow_net.encode(x_t)
        flow_full, _flow1 = self.flow_net(pyr_anchor, pyr_t)
        x_warped = warp_frame(x_anchor, flow_full)
        occ = (x_t - x_warped).abs()
        mask_lr = (
            F.interpolate(valid_mask, scale_factor=s, mode="nearest")
            if s > 1
            else valid_mask
        )
        emb = self.lr_embed(x_t)
        h_al = self._align_hidden(h_prev, flow_full, emb) * mask_lr

        r_gate = torch.sigmoid(self.reset_gate(torch.cat([emb, occ, h_al], dim=1)))
        h_reset = r_gate * h_al

        feat_shallow = self.backbone.extract_features(x_t)
        h_trunk = F.pixel_unshuffle(h_reset, s) if s > 1 else h_reset
        feat_fused = feat_shallow + self.fuse_in(
            torch.cat([feat_shallow, h_trunk], dim=1)
        )
        feat_deep = self.backbone.forward_body(feat_fused)
        y_t = self.backbone.forward_tail(feat_deep, x_t)

        deep_lr = F.pixel_shuffle(feat_deep, s) if s > 1 else feat_deep
        gin = torch.cat([deep_lr, h_reset], dim=1)
        h_cand = torch.tanh(self.state_cand(gin))
        z_gate = torch.sigmoid(self.update_gate(gin))
        h_next = ((1.0 - z_gate) * h_reset + z_gate * h_cand) * mask_lr
        return y_t, h_next, pyr_t, x_warped, flow_full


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
) -> RecurrentWrapperV2:
    return RecurrentWrapperV2(
        backbone=backbone,
        scale=scale,
        hidden_channels=hidden_channels,
        flow_base_ch=flow_base_ch,
        gate_kernel_size=gate_kernel_size,
        align=align,
        alignment=alignment,
        dcn_groups=dcn_groups,
        dcn_max_residue=dcn_max_residue,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
    )


class RecurrentWrapperV3(RecurrentWrapperV2):
    """``RecurrentWrapperV2`` plus a bounded look-ahead branch.

    The forward memory (v2's) carries the past. A light backward ConvGRU runs
    over the next ``lookahead`` frames, from ``t + lookahead`` down to ``t + 1``,
    on a per-frame embedding at the backbone's trunk resolution, aligned frame
    to frame by the shared flow net; its state, aligned to ``t`` and gated by
    occlusion, enters the trunk through a second zero-initialised fusion (so at
    initialisation the network is exactly v2). The branch never crosses a reset
    (a new scene), so the first frame of a scene already sees that scene's next
    frames, and at a scene's or a clip's end it sees as many as exist.

    Each frame's embedding and its flow to the next frame are computed once;
    only the small backward cell is rerun, ``lookahead`` steps per output
    frame. ``forward_sequence`` outputs the first ``n_out`` input frames and
    uses the rest as look-ahead only; the returned state is the forward state
    after the last output frame, so a stream is processed in windows that
    overlap by ``lookahead`` frames.
    """

    def __init__(
        self,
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
    ) -> None:
        super().__init__(
            backbone=backbone,
            scale=scale,
            hidden_channels=hidden_channels,
            flow_base_ch=flow_base_ch,
            gate_kernel_size=gate_kernel_size,
            align=align,
            alignment=alignment,
            dcn_groups=dcn_groups,
            dcn_max_residue=dcn_max_residue,
            flow_aux_weight=flow_aux_weight,
            flow_aux_smooth_weight=flow_aux_smooth_weight,
            flow_aux_anneal_iters=flow_aux_anneal_iters,
            flow_sup_weight=flow_sup_weight,
        )
        if lookahead < 0:
            raise ValueError(f"lookahead must be >= 0, got {lookahead}")
        self.lookahead = lookahead
        self.lookahead_channels = lookahead_channels
        s = self.trunk_stride
        c_b, c_f = lookahead_channels, self.feat_channels
        k, p = gate_kernel_size, gate_kernel_size // 2
        self.look_embed = nn.Sequential(
            nn.Conv2d(3, c_b, 3, s, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c_b, c_b, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        for m in self.look_embed:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)
        # backward cell: occlusion-aware reset, candidate, convex update
        self.look_reset = nn.Conv2d(c_b + 3 + c_b, c_b, k, 1, p)
        self.look_cand = nn.Conv2d(2 * c_b, c_b, k, 1, p)
        self.look_update = nn.Conv2d(2 * c_b, c_b, k, 1, p)
        # gate on the look-ahead state once it is aligned to the output frame
        self.look_gate = nn.Conv2d(c_b + 3 + c_b, c_b, k, 1, p)
        self.fuse_look = nn.Conv2d(c_f + c_b, c_f, k, 1, p)
        nn.init.zeros_(self.fuse_look.weight)
        nn.init.zeros_(self.fuse_look.bias)

    def _to_trunk(self, x: Tensor, like: Tensor) -> Tensor:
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

    def forward_step_look(
        self,
        x_t: Tensor,
        pyr_t: tuple[Tensor, Tensor, Tensor],
        x_anchor: Tensor,
        pyr_anchor: tuple[Tensor, Tensor, Tensor],
        h_prev: Tensor,
        valid_mask: Tensor,
        look: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """v2's step with the gated look-ahead state ``look`` (trunk resolution)
        fused into the trunk. Returns ``(y_t, h_next, x_warped, flow_full)``."""
        s = self.trunk_stride
        flow_full, _flow1 = self.flow_net(pyr_anchor, pyr_t)
        x_warped = warp_frame(x_anchor, flow_full)
        occ = (x_t - x_warped).abs()
        mask_lr = (
            F.interpolate(valid_mask, scale_factor=s, mode="nearest")
            if s > 1
            else valid_mask
        )
        emb = self.lr_embed(x_t)
        h_al = self._align_hidden(h_prev, flow_full, emb) * mask_lr
        r_gate = torch.sigmoid(self.reset_gate(torch.cat([emb, occ, h_al], dim=1)))
        h_reset = r_gate * h_al

        feat_shallow = self.backbone.extract_features(x_t)
        h_trunk = F.pixel_unshuffle(h_reset, s) if s > 1 else h_reset
        feat_fused = (
            feat_shallow
            + self.fuse_in(torch.cat([feat_shallow, h_trunk], dim=1))
            + self.fuse_look(torch.cat([feat_shallow, look], dim=1))
        )
        feat_deep = self.backbone.forward_body(feat_fused)
        y_t = self.backbone.forward_tail(feat_deep, x_t)

        deep_lr = F.pixel_shuffle(feat_deep, s) if s > 1 else feat_deep
        gin = torch.cat([deep_lr, h_reset], dim=1)
        h_cand = torch.tanh(self.state_cand(gin))
        z_gate = torch.sigmoid(self.update_gate(gin))
        h_next = ((1.0 - z_gate) * h_reset + z_gate * h_cand) * mask_lr
        return y_t, h_next, x_warped, flow_full

    def _step_look_for_ckpt(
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
        look: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.forward_step_look(
            x_t, (q0, q1, q2), x_anchor, (p0, p1, p2), h_prev, valid_mask, look
        )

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
    ) -> tuple[Tensor, RecurrentState]:
        """Output the first ``n_out`` frames of ``x`` (default: all of them);
        frames after those serve as look-ahead only. Masks cover all input
        frames: a reset on a look-ahead frame stops the look-ahead there."""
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
            self.training and self.flow_sup_weight > 0 and cam_flow is not None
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

        def look_at(t: int) -> Tensor:
            """Gated look-ahead state for output frame t (zeros without one)."""
            top = min(t + k, t_used - 1)
            if k == 0 or top <= t:
                return (
                    torch.zeros_like(embs[t])
                    if embs
                    else torch.zeros(
                        (b, self.lookahead_channels, *valid.shape[-2:]),
                        device=dev,
                        dtype=x.dtype,
                    )
                )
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
                    h=self.init_state(x_pad).h,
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
                    self._step_look_for_ckpt,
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
                y_full, h_next, x_warped, flow_full = self.forward_step_look(
                    x_pad,
                    pyrs[t],
                    state.x_anchor,
                    state.pyr_anchor,
                    state.h,
                    valid_mask,
                    look,
                )
            y_crop = y_full[:, :, :out_h, :out_w]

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
                assert cam_flow is not None
                sup = (cam_flow[:, t, 0] > 0) & (~is_reset) & (~eff_skip)
                if bool(sup.any()):
                    step_sup = camera_flow_loss(
                        flow_full[sup, :, :orig_h, :orig_w].float(),
                        cam_flow[sup, t, 1:],
                    )
                    sup_sum = step_sup if sup_sum is None else sup_sum + step_sup
                    sup_count += 1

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
    ) -> Tensor | tuple[Tensor, RecurrentState]:
        y_seq, next_state = self.forward_sequence(
            x,
            state=state,
            reset_mask=reset_mask,
            skip_mask=skip_mask,
            cut_mask=cut_mask,
            use_checkpoint=use_checkpoint,
            cam_flow=cam_flow,
            n_out=n_out,
        )
        if return_state:
            return y_seq, next_state
        return y_seq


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
) -> RecurrentWrapperV3:
    return RecurrentWrapperV3(
        backbone=backbone,
        scale=scale,
        hidden_channels=hidden_channels,
        flow_base_ch=flow_base_ch,
        gate_kernel_size=gate_kernel_size,
        align=align,
        alignment=alignment,
        dcn_groups=dcn_groups,
        dcn_max_residue=dcn_max_residue,
        lookahead=lookahead,
        lookahead_channels=lookahead_channels,
        flow_aux_weight=flow_aux_weight,
        flow_aux_smooth_weight=flow_aux_smooth_weight,
        flow_aux_anneal_iters=flow_aux_anneal_iters,
        flow_sup_weight=flow_sup_weight,
    )
