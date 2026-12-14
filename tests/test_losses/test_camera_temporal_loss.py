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


def _hr_clip(
    n: int, vx: float, vy: float, vlz: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """n HR frames (1, n, C, H, W) and their per-step camera flow (1, n, 4)."""
    src = _smooth_image(640, 480)
    scale, m, out = 2, 8, (160, 128)
    cam = CameraPath(
        640, 480, *out, True, 0, 300.0, 250.0, vx, vy, 0.2, vlz, math.log(1.3)
    )
    hr = [
        torch.from_numpy(cam.render(src, i)).permute(2, 0, 1)[
            :, 2 * m : -2 * m, 2 * m : -2 * m
        ]
        for i in range(10, 10 + n)
    ]
    cf = torch.zeros(1, n, 4)
    for s in range(1, n):
        cf[0, s] = torch.tensor([1.0, *cam.backward_flow(10 + s, 9 + s, scale, m)])
    return torch.stack(hr)[None], cf


def test_max_lag_chains_camera_motion() -> None:
    torch.manual_seed(0)
    gt, cf = _hr_clip(5, 1.9, -0.7, 0.006)
    noise = 0.05 * torch.randn_like(gt)
    for lag in (1, 2, 4):
        loss = CameraTemporalLoss(1.0, eps=1e-8, max_lag=lag)
        # with the chained flow right, an error moving with the content stays almost free
        steady = loss(gt * 0.9, gt, cf, 2).item()
        flicker = loss(gt + noise, gt, cf, 2).item()
        assert flicker > 10 * steady, (lag, flicker, steady)
    # max_lag 1 is the neighbouring-frame loss
    base = CameraTemporalLoss(1.0, eps=1e-8)
    assert torch.isclose(
        base(gt + noise, gt, cf, 2),
        CameraTemporalLoss(1.0, eps=1e-8, max_lag=1)(gt + noise, gt, cf, 2),
    )


def test_max_lag_sees_slow_drift() -> None:
    gt, cf = _hr_clip(5, 1.2, 0.4, 0.0)
    drift = gt + 0.004 * torch.arange(5).view(1, 5, 1, 1, 1)
    one = CameraTemporalLoss(1.0, eps=1e-10, max_lag=1)(drift, gt, cf, 2).item()
    four = CameraTemporalLoss(1.0, eps=1e-10, max_lag=4)(drift, gt, cf, 2).item()
    assert four > 2 * one, (one, four)


def test_max_lag_needs_every_step_known() -> None:
    gt, cf = _hr_clip(4, 1.5, 0.0, 0.0)
    cf[0, 2, 0] = 0  # step 1 -> 2 unknown: no lag may span it
    torch.manual_seed(1)
    noise = 0.05 * torch.randn_like(gt)
    out = gt + noise
    # pairs 0-2, 1-3 and 0-3 all span the unknown step: only the neighbouring pairs count
    assert torch.isclose(
        CameraTemporalLoss(1.0, eps=1e-8, max_lag=3)(out, gt, cf, 2),
        CameraTemporalLoss(1.0, eps=1e-8, max_lag=1)(out, gt, cf, 2),
    )


def _layer_clip(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """n HR frames with a moving cel, invalid cam_flow, and the dense LR layer flow."""
    import random

    from traiNNer.data.layer_motion import (
        LayerOptions,
        backward_flow,
        composite,
        make_cel,
        sample_layer,
    )

    src = _smooth_image(640, 480)
    scale, out = 2, (192, 160)
    cam = CameraPath(640, 480, *out, True, 0, 300.0, 250.0, 0.8, 0.3, 0.1, 0.0, 0.0)
    rng = random.Random(3)
    layer = sample_layer(rng, LayerOptions(prob=1.0, max_speed=3.0), out, scale)
    assert layer is not None
    cel = make_cel(rng, _smooth_image(layer.cel_w, layer.cel_h, 5, 0.08))
    hr = [
        torch.from_numpy(composite(layer, cel, cam.render(src, i), i)).permute(2, 0, 1)
        for i in range(10, 10 + n)
    ]
    lf = torch.zeros(1, n, 3, out[1] // 2, out[0] // 2)
    for s in range(1, n):
        lf[0, s] = torch.from_numpy(
            backward_flow(
                layer, cel, cam, 10 + s, 9 + s, scale, 0, (out[0] // 2, out[1] // 2)
            )
        )
    cf = torch.zeros(1, n, 4)
    cf[..., 1] = 1.0
    return torch.stack(hr)[None], cf, lf


def test_layer_flow_supervises_neighbouring_frames() -> None:
    torch.manual_seed(0)
    gt, cf, lf = _layer_clip(4)
    loss = CameraTemporalLoss(1.0, eps=1e-8, max_lag=3)
    assert loss(gt, gt, cf, 2, layer_flow=lf).item() < 1e-3
    steady = loss(gt * 0.9, gt, cf, 2, layer_flow=lf).item()
    noise = 0.05 * torch.randn_like(gt)
    flicker = loss(gt + noise, gt, cf, 2, layer_flow=lf).item()
    assert flicker > 10 * steady, (flicker, steady)
    # without the layer flow these streams carry no known motion: zero
    assert loss(gt + noise, gt, cf, 2).item() == 0.0
    # invalid pixels are left out: an error confined to them costs nothing
    hv = torch.nn.functional.interpolate(lf[0, :, 2:3], scale_factor=2, mode="nearest")[
        :, 0
    ]
    out = gt.clone()
    out[0, 1:] = out[0, 1:] + 0.3 * (hv[1:] == 0)[:, None].float() * torch.rand_like(
        out[0, 1:]
    )
    assert loss(out, gt, cf, 2, layer_flow=lf).item() < 1e-3
