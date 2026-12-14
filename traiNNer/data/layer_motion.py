"""Moving layers for recurrent VSR training streams.

Anime is composited from cels: characters move over a background that holds
still or pans. Camera streams (``camera_motion``) only teach the flow net one
motion for the whole frame; a layer stream adds a cel that moves on its own
path over the camera's frames, so flow, occlusion and disocclusion are known
for a character moving against the background.

The cel is a crop of another frame of the scene, cut out with a random blob
mask and outlined like line art. Window pixel ``q`` of frame ``idx`` shows cel
point ``M(q) = A^-1(q) + D(q)``: ``A`` places the cel (position, rotation,
scale, each moving at constant speed and bouncing at the window's limits) and
``D`` is a smooth displacement field drifting over time, the bend of hair or
cloth. ``backward_flow`` gives the exact flow from each pixel to the previous
frame with a validity mask: pixels at the cel's soft edge, and background just
uncovered by the cel, have no source in the previous frame.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np

from traiNNer.data.camera_motion import CameraPath, _bounce


@dataclass(frozen=True)
class LayerPath:
    win_w: int  # rendered window, HR px
    win_h: int
    cel_w: int  # cel canvas, HR px
    cel_h: int
    x0: float  # cel centre in the window at frame 0 (before bouncing)
    y0: float
    vx: float  # HR px per frame
    vy: float
    rot0: float  # radians
    vrot: float
    lz0: float  # log scale (before bouncing in [-lz_max, lz_max])
    vlz: float
    lz_max: float
    # displacement field: sum of travelling sinusoids, (kx, ky, ax, ay, phase, omega)
    waves: tuple[tuple[float, float, float, float, float, float], ...]

    def scale(self, idx: int) -> float:
        return math.exp(_bounce(self.lz0 + self.vlz * idx, -self.lz_max, self.lz_max))

    def center(self, idx: int) -> tuple[float, float]:
        mx, my = 0.15 * self.win_w, 0.15 * self.win_h
        return (
            _bounce(self.x0 + self.vx * idx, mx, self.win_w - mx),
            _bounce(self.y0 + self.vy * idx, my, self.win_h - my),
        )

    def _affine(self, idx: int) -> tuple[float, float, float, float, float]:
        """(s, cos, sin, cx, cy): window point = c + s * R * (u - uc)."""
        s = self.scale(idx)
        a = self.rot0 + self.vrot * idx
        cx, cy = self.center(idx)
        return s, math.cos(a), math.sin(a), cx, cy

    def _disp(
        self, idx: int, qx: np.ndarray, qy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        dx = np.zeros_like(qx)
        dy = np.zeros_like(qy)
        for kx, ky, ax, ay, ph, om in self.waves:
            arg = kx * qx + ky * qy + ph + om * idx
            dx += ax * np.sin(arg)
            dy += ay * np.cos(arg)
        return dx, dy

    def to_cel(
        self, idx: int, qx: np.ndarray, qy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cel point ``M(q)`` shown at window point ``q`` of frame ``idx``."""
        s, c, sn, cx, cy = self._affine(idx)
        ucx, ucy = (self.cel_w - 1) / 2, (self.cel_h - 1) / 2
        rx, ry = (qx - cx) / s, (qy - cy) / s
        dx, dy = self._disp(idx, qx, qy)
        return ucx + c * rx + sn * ry + dx, ucy - sn * rx + c * ry + dy

    def to_window(
        self, idx: int, ux: np.ndarray, uy: np.ndarray, iters: int = 8
    ) -> tuple[np.ndarray, np.ndarray]:
        """Window point of frame ``idx`` showing cel point ``u`` (inverse of
        ``to_cel``, by fixed-point iteration; the field is smooth and small)."""
        s, c, sn, cx, cy = self._affine(idx)
        ucx, ucy = (self.cel_w - 1) / 2, (self.cel_h - 1) / 2
        qx, qy = np.zeros_like(ux), np.zeros_like(uy)
        dx, dy = np.zeros_like(ux), np.zeros_like(uy)
        for _ in range(iters):
            ax, ay = ux - dx - ucx, uy - dy - ucy
            qx = cx + s * (c * ax - sn * ay)
            qy = cy + s * (sn * ax + c * ay)
            dx, dy = self._disp(idx, qx, qy)
        return qx, qy


def make_cel(rng: random.Random, crop: np.ndarray) -> np.ndarray:
    """RGBA cel (float32) from an RGB crop: a random blob cut out of it with a
    dark outline 1-3 px wide, alpha anti-aliased."""
    h, w = crop.shape[:2]
    nrng = np.random.default_rng(rng.getrandbits(32))
    small = nrng.standard_normal((max(4, h // 24), max(4, w // 24))).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), max(h, w) / 24)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    field = field / (field.std() + 1e-6) - 2.2 * rad**2
    inside = field > np.quantile(field, 0.55)
    # keep the largest blob
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        inside.astype(np.uint8), connectivity=8
    )
    if n > 1:
        inside = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    lw = rng.choice((2, 3, 4, 5))  # outline at 2x the 1-2.5 px LR line weight
    ring = cv2.dilate(inside.astype(np.uint8), np.ones((lw, lw), np.uint8)) > 0
    rgb = crop.astype(np.float32).copy()
    ink = rng.uniform(0.02, 0.2)
    rgb[ring & ~inside] = ink
    a = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 0.6)
    return np.dstack([rgb, a]).astype(np.float32)


@dataclass(frozen=True)
class LayerOptions:
    prob: float = 0.0  # share of still camera streams that get a moving layer
    static_camera_prob: float = 0.4  # of those, share with the camera held still
    max_speed: float = 2.0  # LR px per frame
    max_deform: float = 1.5  # LR px, amplitude of the displacement field


def sample_layer(
    rng: random.Random, opts: LayerOptions, win: tuple[int, int], scale: int
) -> LayerPath | None:
    if rng.random() >= opts.prob:
        return None
    ww, wh = win
    side = rng.uniform(0.35, 0.7)
    cw, ch = (
        round(ww * side * rng.uniform(0.7, 1.3)),
        round(wh * side * rng.uniform(0.7, 1.3)),
    )
    speed = opts.max_speed * scale * rng.random() ** 1.5
    ang = rng.uniform(0, 2 * math.pi)
    waves = []
    amp = opts.max_deform * scale * rng.random()
    for _ in range(3):
        lam = rng.uniform(40, 160) * scale / 2  # wavelength, HR px
        th = rng.uniform(0, 2 * math.pi)
        k = 2 * math.pi / lam
        waves.append(
            (
                k * math.cos(th),
                k * math.sin(th),
                amp / 3 * rng.uniform(0.3, 1.0),
                amp / 3 * rng.uniform(0.3, 1.0),
                rng.uniform(0, 2 * math.pi),
                rng.uniform(
                    -0.6, 0.6
                ),  # radians per frame: bend changes over a few frames
            )
        )
    return LayerPath(
        win_w=ww,
        win_h=wh,
        cel_w=max(16, cw),
        cel_h=max(16, ch),
        x0=rng.uniform(0, 4 * ww),
        y0=rng.uniform(0, 4 * wh),
        vx=speed * math.cos(ang),
        vy=speed * math.sin(ang),
        rot0=rng.uniform(-0.3, 0.3),
        vrot=rng.uniform(-0.02, 0.02) * rng.random(),
        lz0=rng.uniform(-0.1, 0.1),
        vlz=rng.uniform(-0.01, 0.01) * rng.random(),
        lz_max=0.15,
        waves=tuple(waves),
    )


def composite(
    layer: LayerPath, cel: np.ndarray, frame: np.ndarray, idx: int
) -> np.ndarray:
    """``frame`` (HR window, float32 HWC) with the cel of ``layer`` over it."""
    h, w = frame.shape[:2]
    qy, qx = np.mgrid[0:h, 0:w].astype(np.float32)
    ux, uy = layer.to_cel(idx, qx, qy)
    mx, my = ux.astype(np.float32), uy.astype(np.float32)
    rgba = cv2.remap(
        cel, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    a = rgba[..., 3:4]
    return np.clip(frame * (1 - a) + rgba[..., :3] * a, 0.0, 1.0)


def _alpha_at(cel: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    return cv2.remap(
        np.ascontiguousarray(cel[..., 3]),
        ux.astype(np.float32),
        uy.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def backward_flow(
    layer: LayerPath,
    cel: np.ndarray,
    cam: CameraPath,
    idx: int,
    prev: int,
    scale: int,
    margin: int,
    size: tuple[int, int],
) -> np.ndarray:
    """Exact flow from frame ``idx`` back to frame ``prev`` on the LR crop
    ``size`` = (w, h) starting ``margin`` LR px into the window, as (3, h, w):
    (fx, fy, valid). The background follows the camera; the cel its own path."""
    lw, lh = size
    o = (scale - 1) / 2
    py, px = np.mgrid[0:lh, 0:lw].astype(np.float64)
    qx, qy = scale * (px + margin) + o, scale * (py + margin) + o
    r, bx, by = cam.window_backward(idx, prev)
    bgx, bgy = r * qx + bx, r * qy + by
    ux, uy = layer.to_cel(idx, qx, qy)
    lx, ly = layer.to_window(prev, ux, uy)
    a_now = _alpha_at(cel, ux, uy)
    pux, puy = layer.to_cel(prev, bgx, bgy)
    a_prev_bg = _alpha_at(cel, pux, puy)  # cel cover at the background's source
    on_cel = a_now > 0.98
    on_bg = (a_now < 0.02) & (a_prev_bg < 0.02)
    fx = np.where(on_cel, lx - qx, bgx - qx) / scale
    fy = np.where(on_cel, ly - qy, bgy - qy) / scale
    return np.stack([fx, fy, (on_cel | on_bg).astype(np.float64)]).astype(np.float32)
