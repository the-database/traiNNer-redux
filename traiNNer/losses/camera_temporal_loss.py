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

    Args:
        loss_weight: Weight of the loss.
        border: HR pixels ignored at each edge.
        eps: Charbonnier constant.
    """

    needs_cam_flow: bool = True

    def __init__(self, loss_weight: float, border: int = 8, eps: float = 1e-6) -> None:
        super().__init__()
        self.loss_weight = loss_weight
        self.border = border
        self.eps = eps

    def forward(
        self, output: Tensor, gt: Tensor, cam_flow: Tensor, scale: int
    ) -> Tensor:
        """output, gt: (B, T, C, H, W); cam_flow: (B, T, 4) = (valid, r, tx, ty),
        the flow from step t - 1 to step t in LR pixels."""
        _b, _t, c, h, w = output.shape
        valid = cam_flow[:, 1:, 0] > 0
        if not bool(valid.any()):
            return output.sum() * 0.0
        bi, ti = valid.nonzero(as_tuple=True)
        ti = ti + 1
        y, g = output.float(), gt.float()
        flow = hr_camera_flow(cam_flow[bi, ti, 1:].float(), h, w, scale)
        prev = torch.cat([y[bi, ti - 1], g[bi, ti - 1]], dim=1)
        warped, inside = _warp(prev, flow)
        d = (y[bi, ti] - warped[:, :c]) - (g[bi, ti] - warped[:, c:])
        m = inside
        if self.border:
            m = m.clone()
            m[..., : self.border, :] = 0
            m[..., -self.border :, :] = 0
            m[..., :, : self.border] = 0
            m[..., :, -self.border :] = 0
        err = torch.sqrt(d * d + self.eps) * m
        return err.sum() / (m.sum() * c).clamp_min(1.0)
