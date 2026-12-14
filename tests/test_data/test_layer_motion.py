import dataclasses
import math
import random

import cv2
import numpy as np
from traiNNer.data.camera_motion import CameraPath
from traiNNer.data.layer_motion import (
    LayerOptions,
    LayerPath,
    _alpha_at,
    backward_flow,
    composite,
    make_cel,
    sample_layer,
)


def _smooth(w: int, h: int, seed: int, fmax: float = 0.08) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        for _ in range(5):
            fx, fy = rng.uniform(-fmax, fmax, 2)
            img[..., c] += np.sin(fx * xx + fy * yy + rng.uniform(0, 6.3))
    return (img / 10 + 0.5).astype(np.float32)


def _setup(
    vx: float, vlz: float, seed: int
) -> tuple[CameraPath, LayerPath, np.ndarray, list[np.ndarray], int]:
    src = _smooth(640, 480, 0)
    scale, win = 2, (288, 224)
    cam = CameraPath(
        640, 480, *win, True, 0, 300.0, 250.0, vx, 0.6, 0.1, vlz, math.log(1.3)
    )
    rng = random.Random(seed)
    layer = sample_layer(rng, LayerOptions(prob=1.0, max_deform=1.5), win, scale)
    assert layer is not None
    cel = make_cel(rng, _smooth(layer.cel_w, layer.cel_h, seed + 1, 0.05))
    frames = [composite(layer, cel, cam.render(src, i), i) for i in (10, 11)]
    return cam, layer, cel, frames, scale


def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def test_layer_flow_maps_frames() -> None:
    for vx, vlz, seed in [
        (2.4, 0.0, 1),
        (-0.8, 0.008, 2),
        (0.0, 0.0, 3),
        (1.1, -0.006, 4),
    ]:
        cam, layer, cel, (prev, cur), scale = _setup(vx, vlz, seed)
        m, size = 8, (128, 96)
        f = backward_flow(layer, cel, cam, 11, 10, scale, m, size)
        o = (scale - 1) / 2
        py, px = np.mgrid[0 : size[1], 0 : size[0]].astype(np.float32)
        qx, qy = scale * (px + m) + o, scale * (py + m) + o
        now = _sample(cur, qx, qy)
        warped = _sample(prev, qx + scale * f[0], qy + scale * f[1])
        still = _sample(prev, qx, qy)
        r, bx, by = cam.window_backward(11, 10)
        cam_only = _sample(prev, r * qx + bx, r * qy + by)  # one motion for all
        v = f[2] > 0
        assert v.mean() > 0.6, v.mean()
        cover = _alpha_at(cel, *layer.to_cel(11, qx, qy)) > 0.98
        assert cover.mean() > 0.05, cover.mean()
        err = np.abs(warped - now)[v].mean()
        none = np.abs(still - now)[v].mean()
        cam_err = np.abs(cam_only - now)[v].mean()
        assert err < 0.002 and err < none / 4 and err < cam_err / 2, (
            vx,
            vlz,
            seed,
            err,
            none,
            cam_err,
        )


def test_disocclusion_is_invalid() -> None:
    # camera held still, the cel moves fast: background it uncovers has no source
    scale, win = 2, (288, 224)
    cam = CameraPath(640, 480, *win, True, 0, 300.0, 250.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    rng = random.Random(7)
    layer = sample_layer(rng, LayerOptions(prob=1.0, max_speed=4.0), win, scale)
    assert layer is not None
    layer = dataclasses.replace(
        layer, vx=9.0, vy=0.0, x0=144.0, y0=112.0, vrot=0.0, vlz=0.0
    )
    cel = make_cel(rng, _smooth(layer.cel_w, layer.cel_h, 8, 0.05))
    f = backward_flow(layer, cel, cam, 5, 4, scale, 0, (144, 112))
    # background flow is zero where valid; the cel moves 4.5 LR px
    bg = (f[2] > 0) & (np.abs(f[0]) < 1)
    assert np.abs(f[0][bg]).max() < 1e-4
    on_cel = (f[2] > 0) & (np.abs(f[0]) > 1)
    assert on_cel.mean() > 0.05
    assert np.allclose(np.median(f[0][on_cel]), -4.5, atol=1.0)
    # a band behind the moving cel is uncovered: invalid
    assert 0.01 < (f[2] == 0).mean() < 0.4


def test_camera_window_backward_matches_backward_flow() -> None:
    cam = CameraPath(
        640, 480, 160, 128, True, 0, 300.0, 250.0, 1.7, -0.4, 0.2, 0.006, math.log(1.3)
    )
    r, tx, ty = cam.backward_flow(11, 10, 2, 8)
    r2, bx, by = cam.window_backward(11, 10)
    o = 0.5
    assert r == r2
    for p, t, b in ((0.0, tx, bx), (37.0, tx, bx), (5.0, ty, by)):
        q = 2 * (p + 8) + o
        assert abs(((r * q + b) - q) / 2 - ((r - 1) * p + t)) < 1e-9
