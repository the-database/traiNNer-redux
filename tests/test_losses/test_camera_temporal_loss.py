import math

import numpy as np
import torch
from traiNNer.data.camera_motion import CameraPath
from traiNNer.losses.camera_temporal_loss import (
    CameraTemporalLoss,
    _warp,
    hr_camera_flow,
)


def _smooth_image(w: int, h: int, seed: int = 0, fmax: float = 0.12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        for _ in range(6):
            fx, fy = rng.uniform(-fmax, fmax, 2)
            img[..., c] += np.sin(fx * xx + fy * yy + rng.uniform(0, 6.3))
    return (img / 12 + 0.5).astype(np.float32)


def _hr_pair(
    vx: float, vy: float, vlz: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two HR frames (the dataset's GT crop) and the LR camera parameters between them."""
    src = _smooth_image(640, 480)
    scale, m, out = 2, 8, (160, 128)
    cam = CameraPath(
        640, 480, *out, True, 0, 300.0, 250.0, vx, vy, 0.2, vlz, math.log(1.3)
    )
    hr = [
        torch.from_numpy(cam.render(src, i)).permute(2, 0, 1)[
            :, 2 * m : -2 * m, 2 * m : -2 * m
        ]
        for i in (10, 11)
    ]
    r, tx, ty = cam.backward_flow(11, 10, scale, m)
    return hr[0], hr[1], torch.tensor([[r, tx, ty]])


def test_hr_camera_flow_aligns_hr_frames() -> None:
    for vx, vy, vlz in [(2.7, 0.0, 0.0), (-1.3, 0.8, 0.0), (0.4, -0.2, 0.012)]:
        prev, cur, cam = _hr_pair(vx, vy, vlz)
        h, w = cur.shape[-2:]
        warped, _ = _warp(prev[None], hr_camera_flow(cam, h, w, 2))
        b = 12
        err = (warped[0] - cur)[:, b:-b, b:-b].abs().mean().item()
        none = (prev - cur)[:, b:-b, b:-b].abs().mean().item()
        assert err < 0.004 and err < none / 8, (vx, vy, vlz, err, none)


def test_loss_penalises_flicker_not_steady_error() -> None:
    torch.manual_seed(0)
    prev, cur, cam = _hr_pair(1.7, -0.6, 0.004)
    gt = torch.stack([prev, cur])[None]
    cf = torch.cat(
        [torch.zeros(1, 1, 4), torch.cat([torch.ones(1, 1), cam], 1)[:, None]], 1
    )
    loss = CameraTemporalLoss(1.0, eps=1e-8)
    assert loss(gt, gt, cf, 2).item() < 1e-3
    # an error that moves with the content (here: a darker copy) is steady: almost free
    steady = loss(gt * 0.9, gt, cf, 2).item()
    # an error that changes every frame is what the loss is for
    noise = 0.05 * torch.randn_like(gt)
    flicker = loss(gt + noise, gt, cf, 2).item()
    assert flicker > 10 * steady, (flicker, steady)
    # no known flow: zero, with a graph
    cf0 = cf.clone()
    cf0[..., 0] = 0
    out = (gt + noise).requires_grad_()
    z = loss(out, gt, cf0, 2)
    assert z.item() == 0.0
    z.backward()
