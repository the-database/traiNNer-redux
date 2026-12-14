"""Synthetic camera moves for recurrent VSR training streams.

A camera stream renders its HR frames as a pan and zoom over the source frames:
frame ``idx`` is the window of ``zoom(idx)`` source pixels per output pixel
centred on ``center(idx)``. Position and log-zoom move at constant speed and
bounce off the limits the source frame allows, so a stream can run any number
of frames. ``still`` streams show one source frame throughout, a camera move
over a single cel as in anime pans and zooms; their motion between consecutive
frames is exact, which RVSR uses to supervise its flow.

Zoom stays >= 1 (output never upsamples the source), with a Gaussian prefilter
before the Lanczos resample when it shrinks.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np


def _bounce(x: float, lo: float, hi: float) -> float:
    """``x`` folded into [lo, hi] by reflecting at both ends."""
    span = hi - lo
    if span <= 0:
        return lo
    u = (x - lo) % (2 * span)
    return lo + (u if u <= span else 2 * span - u)


@dataclass(frozen=True)
class CameraPath:
    src_w: int  # source frame size, HR px
    src_h: int
    out_w: int  # rendered window, HR px
    out_h: int
    still: bool
    still_idx: int  # the source frame a still stream shows
    x0: float  # centre at frame 0 (before bouncing), HR px
    y0: float
    vx: float  # HR px per frame
    vy: float
    lz0: float  # log zoom at frame 0 (before bouncing)
    vlz: float  # log zoom per frame
    lz_max: float

    def zoom(self, idx: int) -> float:
        return math.exp(_bounce(self.lz0 + self.vlz * idx, 0.0, self.lz_max))

    def center(self, idx: int) -> tuple[float, float]:
        # limits for the largest zoom, so the centre path does not depend on zoom
        z = math.exp(self.lz_max)
        mx, my = z * self.out_w / 2 + 4, z * self.out_h / 2 + 4
        return (
            _bounce(self.x0 + self.vx * idx, mx, self.src_w - mx),
            _bounce(self.y0 + self.vy * idx, my, self.src_h - my),
        )

    def source_idx(self, idx: int) -> int:
        return self.still_idx if self.still else idx

    def footprint(self, idx: int) -> tuple[int, int, int, int]:
        """Source region (x, y, w, h) that ``render`` reads for frame ``idx``."""
        z = self.zoom(idx)
        cx, cy = self.center(idx)
        pad = 8  # Lanczos taps and the prefilter
        x0 = max(0, math.floor(cx - z * self.out_w / 2) - pad)
        y0 = max(0, math.floor(cy - z * self.out_h / 2) - pad)
        x1 = min(self.src_w, math.ceil(cx + z * self.out_w / 2) + pad)
        y1 = min(self.src_h, math.ceil(cy + z * self.out_h / 2) + pad)
        return x0, y0, x1 - x0, y1 - y0

    def render(
        self, src: np.ndarray, idx: int, origin: tuple[int, int] = (0, 0)
    ) -> np.ndarray:
        """Frame ``idx`` (float32 HWC) from source pixels ``src``, whose top-left
        is ``origin`` in the source frame (``footprint`` gives the region)."""
        z = self.zoom(idx)
        cx, cy = self.center(idx)
        cx, cy = cx - origin[0], cy - origin[1]
        if z > 1.02:
            sigma = 0.5 * math.sqrt(z * z - 1)
            src = cv2.GaussianBlur(src, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        # output pixel q -> source (cx, cy) + z * (q - qc), pixel centres
        qx, qy = (self.out_w - 1) / 2, (self.out_h - 1) / 2
        m = np.array([[z, 0.0, cx - 0.5 - z * qx], [0.0, z, cy - 0.5 - z * qy]])
        out = cv2.warpAffine(
            src,
            m,
            (self.out_w, self.out_h),
            flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT,
        )
        return np.clip(out, 0.0, 1.0)

    def art_map(self, idx: int, scale: int) -> tuple[float, float, float]:
        """(z, bx, by): pixel p of frame ``idx``'s window at LR scale shows
        source point ``z * p + b``, in LR px of the source frame."""
        z = self.zoom(idx)
        cx, cy = self.center(idx)
        o = (scale - 1) / 2  # LR pixel p's centre is HR q = scale * p + o
        # render: HR window pixel q shows source z * q + c - 0.5 - z * qc
        qx, qy = (self.out_w - 1) / 2, (self.out_h - 1) / 2
        return (
            z,
            (z * (o - qx) + cx - 0.5) / scale,
            (z * (o - qy) + cy - 0.5) / scale,
        )

    def window_backward(self, idx: int, prev: int) -> tuple[float, float, float]:
        """(r, bx, by): HR window pixel ``q`` of frame ``idx`` shows what pixel
        ``r * q + b`` of frame ``prev`` shows."""
        z_t, z_a = self.zoom(idx), self.zoom(prev)
        (cxt, cyt), (cxa, cya) = self.center(idx), self.center(prev)
        r = z_t / z_a
        b = [
            (n - 1) / 2 * (1 - r) + (c_t - c_a) / z_a
            for c_t, c_a, n in ((cxt, cxa, self.out_w), (cyt, cya, self.out_h))
        ]
        return r, b[0], b[1]

    def backward_flow(
        self, idx: int, prev: int, scale: int, margin: int
    ) -> tuple[float, float, float]:
        """Flow from frame ``idx`` back to frame ``prev`` on the LR crop:
        ``flow(p) = (r - 1) * p + (tx, ty)`` for LR crop pixel ``p``, where the
        crop starts ``margin`` LR px into the rendered window."""
        r, bx, by = self.window_backward(idx, prev)
        o = (scale - 1) / 2  # LR pixel p's centre is HR q = scale * p + o
        return (
            r,
            (r - 1) * margin + (r * o + bx - o) / scale,
            (r - 1) * margin + (r * o + by - o) / scale,
        )


def hflip_flow(r: float, tx: float, width: int) -> float:
    """``tx`` of ``backward_flow`` for the crop mirrored left to right (``width`` px)."""
    return (width - 1) * (1 - r) - tx


@dataclass(frozen=True)
class CameraOptions:
    prob: float = 0.0
    still_prob: float = 0.75
    max_speed: float = 3.0  # LR px per frame
    zoom_prob: float = 0.4
    max_zoom: float = 1.3
    max_zoom_rate: float = 0.01  # log zoom per frame


def sample_camera(
    rng: random.Random,
    opts: CameraOptions,
    src_size: tuple[int, int],
    out_size: tuple[int, int],
    scale: int,
    n_frames: int,
) -> CameraPath | None:
    """A camera path for one stream, or None (no camera, or the source is too
    small for the window at the path's largest zoom)."""
    if rng.random() >= opts.prob:
        return None
    (sw, sh), (ow, oh) = src_size, out_size
    zoom = rng.random() < opts.zoom_prob
    # largest zoom the source allows, capped by the option
    fit = min((sw - 8) / ow, (sh - 8) / oh)
    lz_max = math.log(max(1.0, min(opts.max_zoom, fit))) if zoom else 0.0
    if fit < 1.0 or (zoom and lz_max < 0.05):
        return None
    # speed: often slow (sub-pixel), sometimes fast
    speed = opts.max_speed * scale * rng.random() ** 2
    ang = rng.uniform(0, 2 * math.pi)
    if rng.random() < 0.5:  # mostly horizontal or vertical, like real pans
        ang = round(ang / (math.pi / 2)) * (math.pi / 2) + rng.gauss(0, 0.1)
    if zoom and rng.random() < 0.3:
        speed *= 0.1  # zoom with little drift
    vlz = rng.uniform(0.15, 1.0) * opts.max_zoom_rate * rng.choice((-1, 1))
    return CameraPath(
        src_w=sw,
        src_h=sh,
        out_w=ow,
        out_h=oh,
        still=rng.random() < opts.still_prob,
        still_idx=rng.randrange(max(1, n_frames)),
        x0=rng.uniform(0, 4 * sw),
        y0=rng.uniform(0, 4 * sh),
        vx=speed * math.cos(ang),
        vy=speed * math.sin(ang),
        lz0=rng.uniform(0, 2 * lz_max) if zoom else 0.0,
        vlz=vlz if zoom else 0.0,
        lz_max=lz_max,
    )
