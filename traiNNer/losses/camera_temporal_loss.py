import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from traiNNer.utils.registry import LOSS_REGISTRY


def hr_camera_flow(cam: Tensor, h: int, w: int, scale: int) -> Tensor:
    """Backward HR flow (B, 2, h, w) from LR camera parameters (B, 3) = (r, tx, ty).

    The LR flow is ``(r - 1) * p + t`` at LR pixel ``p``; an HR pixel ``P`` sits at
    LR ``(P + 0.5) / scale - 0.5``, so the HR flow is ``(r - 1) * (P - (scale - 1) / 2) + scale * t``.
    """
    r, tx, ty = (cam[:, i].view(-1, 1, 1) for i in range(3))
    yy, xx = torch.meshgrid(
        torch.arange(h, device=cam.device, dtype=cam.dtype),
        torch.arange(w, device=cam.device, dtype=cam.dtype),
        indexing="ij",
    )
    off = (scale - 1) / 2
    fx = (r - 1) * (xx - off) + scale * tx
    fy = (r - 1) * (yy - off) + scale * ty
    return torch.stack((fx, fy), dim=1)


def _warp(x: Tensor, flow: Tensor) -> tuple[Tensor, Tensor]:
    """x sampled at p + flow(p) (bilinear), and where that source lies inside x."""
    _b, _c, h, w = x.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=x.dtype),
        torch.arange(w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    sx, sy = xx + flow[:, 0], yy + flow[:, 1]
    grid = torch.stack((2 * sx / (w - 1) - 1, 2 * sy / (h - 1) - 1), dim=-1)
    out = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    return out, inside[:, None].to(x.dtype)


@LOSS_REGISTRY.register()
class CameraTemporalLoss(nn.Module):
    """Temporal stability along known camera motion (recurrent video training).

    On steps where the dataset knows the exact camera flow (``cam_flow`` from
    synthetic camera streams), penalises how the output's frame-to-frame change
    along that motion differs from the ground truth's:
    ``(y_t - warp(y_{t-1})) - (gt_t - warp(gt_{t-1}))``. A model that redraws
    the same content slightly differently every frame pays for it, while true
    change in the target (and the warp's own resampling error, which both
    terms share) cancels. Charbonnier, averaged over the in-frame pixels of the
    supervised steps; zero when no step has a known flow.

    With ``max_lag`` > 1 the same comparison is also made between frames up to
    ``max_lag`` steps apart, along the camera motion chained over the steps in
    between (all of which must be known). Jitter or slow drift that is small
    from one frame to the next but builds up over several frames is penalised
    too. The lags are weighted equally.

    Args:
        loss_weight: Weight of the loss.
        border: HR pixels ignored at each edge.
        eps: Charbonnier constant.
        max_lag: Largest frame distance compared (1: neighbouring frames only).
    """

    needs_cam_flow: bool = True

    def __init__(
        self, loss_weight: float, border: int = 8, eps: float = 1e-6, max_lag: int = 1
    ) -> None:
        super().__init__()
        if max_lag < 1:
            raise ValueError(f"max_lag must be >= 1, got {max_lag}")
        self.loss_weight = loss_weight
        self.border = border
        self.eps = eps
        self.max_lag = max_lag

    def _pair_error(
        self, y: Tensor, g: Tensor, prev: Tensor, flow: Tensor, valid: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """(sum of Charbonnier errors, weight) for frames ``y``/``g`` against
        ``prev`` (output and GT stacked) warped by the HR ``flow``."""
        c = y.shape[1]
        warped, inside = _warp(prev, flow)
        d = (y - warped[:, :c]) - (g - warped[:, c:])
        m = inside if valid is None else inside * valid
        if self.border:
            m = m.clone()
            m[..., : self.border, :] = 0
            m[..., -self.border :, :] = 0
            m[..., :, : self.border] = 0
            m[..., :, -self.border :] = 0
        err = torch.sqrt(d * d + self.eps) * m
        return err.sum(), m.sum() * c

    def forward(
        self,
        output: Tensor,
        gt: Tensor,
        cam_flow: Tensor,
        scale: int,
        layer_flow: Tensor | None = None,
    ) -> Tensor:
        """output, gt: (B, T, C, H, W); cam_flow: (B, T, 4) = (valid, r, tx, ty),
        the flow from step t - 1 to step t in LR pixels; layer_flow: optional
        (B, T, 3, h, w) = (fx, fy, valid) per LR pixel on moving-layer streams,
        used for neighbouring frames."""
        _b, t, _c, h, w = output.shape
        y, g = output.float(), gt.float()
        known = cam_flow[:, :, 0] > 0
        cam = cam_flow[:, :, 1:].float()
        # chained[:, s] maps frame s to frame s - lag: p_{s-lag} = r * p_s + (tx, ty)
        r = torch.ones_like(cam[:, :, 0])
        tr = torch.zeros_like(cam[:, :, 1:])
        ok = torch.ones_like(known)
        terms = []
        for lag in range(1, min(self.max_lag, t - 1) + 1):
            step = torch.roll(cam, lag - 1, dims=1)  # step s - lag + 1 at index s
            sk = torch.roll(known, lag - 1, dims=1)
            tr = step[..., :1] * tr + step[..., 1:]
            r = step[..., 0] * r
            ok = ok & sk
            valid = ok.clone()
            valid[:, :lag] = False
            num = y.new_zeros(())
            den = y.new_zeros(())
            if bool(valid.any()):
                bi, ti = valid.nonzero(as_tuple=True)
                flow = hr_camera_flow(
                    torch.cat([r[bi, ti, None], tr[bi, ti]], 1), h, w, scale
                )
                prev = torch.cat([y[bi, ti - lag], g[bi, ti - lag]], dim=1)
                e, n = self._pair_error(y[bi, ti], g[bi, ti], prev, flow, None)
                num, den = num + e, den + n
            if lag == 1 and layer_flow is not None:
                lv = layer_flow[:, :, 2].flatten(2).amax(2) > 0
                lv[:, 0] = False
                if bool(lv.any()):
                    bi, ti = lv.nonzero(as_tuple=True)
                    lf = layer_flow[bi, ti].float()
                    # LR pixel p's centre is HR scale * p + (scale - 1) / 2
                    flow = scale * F.interpolate(
                        lf[:, :2], size=(h, w), mode="bilinear", align_corners=False
                    )
                    v = F.interpolate(lf[:, 2:3], size=(h, w), mode="nearest")
                    prev = torch.cat([y[bi, ti - 1], g[bi, ti - 1]], dim=1)
                    e, n = self._pair_error(y[bi, ti], g[bi, ti], prev, flow, v)
                    num, den = num + e, den + n
            if not bool(den > 0):
                if lag == 1:
                    continue
                break
            terms.append(num / den.clamp_min(1.0))
        if not terms:
            return output.sum() * 0.0
        return torch.stack(terms).mean()
