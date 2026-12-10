"""Content augmentations from AnimeJaNai's offline dataset variants.

The v3 datasets multiplied clean frames into variants made in an image editor;
these are the same operations on the fly, with continuous parameters in place
of the fixed offline presets. Each was fitted to the offline files:

- Invert: ``1 - x`` (``inverted anime``).
- Flat colour overlay: a normal blend ``(1 - a) x + a k`` with one colour per
  image (``flatcoloroverlay anime``). The offline palette had three groups of
  512 colours, hue uniform: dark (V 0-0.22, S 0.2-1), balanced (V 0.3-0.78,
  S 0.14-0.66) and light (V 0.8-1, S 0-0.2), at opacity 25/50/75 %. The same
  blend was applied to the LR (fit error 0.25 codes).
- Pattern overlay: a normal blend of ``allscanlines.png`` at 25/50 %
  (``patternoverlay anime``), and at 6-25 % over flat colours. Reconstructed
  from the flat-colour renders (0.3 code RMS), the pattern is a 3840x2160
  canvas at 253 with ten 650 px squares of black/white line gratings: period
  8 px with even duty, horizontal or at 45, 60, 120 and 135 degrees (stripe
  normals 90, 135, 150, 30 and 45), either
  crisp or softened (area-sampled, then Gaussian sigma 0-0.5 or about 1.1).
  Here each draw lays out a jittered grid of such squares on a 4K canvas
  (random size, angle, period and softness per square), and a crop sees a
  random window of it, so crops get square edges and bare background about
  as often as crops of the offline files did.
- Film grain: see :mod:`traiNNer.data.film_grain`.

All operations act on float32 RGB in [0, 1]. Invert and the overlays are linear
(or affine) in the image, so an LR gets exactly what downscaling the
augmented HR by area would give: the same colour, and the area-downscaled
pattern or grain field. With synthetic LR (OTF degradations), augment the HR
before degrading instead, so the LR also carries the degraded overlay.

Sizes (grain size, pattern period) are in 3840x2160 pixels; ``size_scale``
rescales them for HR at other resolutions.
"""

from __future__ import annotations

import colorsys
import hashlib
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from traiNNer.data.film_grain import GrainParams, grain_field, sample_grain_params

PATTERN_BG = 253.0 / 255.0
PATTERN_CANVAS = (3840.0, 2160.0)  # 4K px
# stripe normal directions in the offline pattern (90 = horizontal lines)
_PATTERN_ANGLES = (30.0, 45.0, 90.0, 135.0, 150.0)


@dataclass(frozen=True)
class PatternSquare:
    cx: float  # centre on the 3840x2160 canvas, 4K px
    cy: float
    side: float  # 4K px
    angle: float  # direction of the stripe normal, degrees (90 = horizontal)
    period: float  # 4K px
    blur: float  # 4K px


@dataclass(frozen=True)
class ContentAug:
    """One draw of content augmentations, held for a sample or a stream."""

    invert: bool = False
    flat_color: tuple[float, float, float] | None = None
    flat_alpha: float = 0.0
    pattern: tuple[PatternSquare, ...] | None = None
    pattern_alpha: float = 0.0
    # where the crop sits on the pattern canvas, (0, 0) top left to (1, 1)
    pattern_offset: tuple[float, float] = (0.5, 0.5)
    grain: GrainParams | None = None

    @property
    def active(self) -> bool:
        return (
            self.invert
            or self.flat_color is not None
            or self.pattern is not None
            or self.grain is not None
        )


@dataclass(frozen=True)
class ContentAugProbs:
    invert: float = 0.0
    flat_color: float = 0.0
    pattern: float = 0.0
    grain: float = 0.0
    size_scale: float = 1.0

    @property
    def any(self) -> bool:
        return max(self.invert, self.flat_color, self.pattern, self.grain) > 0

    @classmethod
    def from_opt(cls, opt: object) -> ContentAugProbs:
        return cls(
            invert=float(getattr(opt, "invert_prob", 0.0) or 0.0),
            flat_color=float(getattr(opt, "flat_color_overlay_prob", 0.0) or 0.0),
            pattern=float(getattr(opt, "pattern_overlay_prob", 0.0) or 0.0),
            grain=float(getattr(opt, "grain_prob", 0.0) or 0.0),
            size_scale=float(getattr(opt, "content_aug_size_scale", 1.0) or 1.0),
        )


def seeded_rng(*key: object) -> np.random.Generator:
    """A numpy Generator seeded from a stable hash of ``key``."""
    digest = hashlib.blake2b(
        "|".join(str(k) for k in key).encode(), digest_size=8
    ).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def sample_flat_color(rng: np.random.Generator) -> tuple[float, float, float]:
    group = rng.integers(3)
    h = rng.random()
    if group == 0:  # dark
        s, v = rng.uniform(0.2, 1.0), rng.uniform(0.0, 0.22)
    elif group == 1:  # balanced
        s, v = rng.uniform(0.14, 0.66), rng.uniform(0.3, 0.78)
    else:  # light
        s, v = rng.uniform(0.0, 0.2), rng.uniform(0.8, 1.0)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return float(r), float(g), float(b)


def sample_pattern(rng: np.random.Generator) -> tuple[PatternSquare, ...]:
    """A layout like ``allscanlines.png``: a jittered grid of squares.

    The offline canvas had 2 rows of 5 squares, 650 px, covering about half
    of it; this varies the grid (4-6 columns, 2 or 3 rows) and drops a few
    squares (5 %).
    """
    cw, ch = PATTERN_CANVAS
    cols, rows = int(rng.integers(4, 7)), int(rng.integers(2, 4))
    base = float(rng.uniform(0.9, 1.15)) * min(
        650.0, 0.85 * cw / cols, 0.85 * ch / rows
    )
    squares = []
    for r in range(rows):
        for c in range(cols):
            if rng.random() < 0.05:
                continue
            side = base * float(rng.uniform(0.95, 1.05))
            jx = max(cw / cols - side, 0.0) / 2
            jy = max(ch / rows - side, 0.0) / 2
            if rng.random() < 0.6:
                angle = float(_PATTERN_ANGLES[rng.integers(len(_PATTERN_ANGLES))])
            else:
                angle = float(rng.uniform(0.0, 180.0))
            if rng.random() < 0.5:  # the offline grating
                period = 8.0
            else:
                period = float(np.exp(rng.uniform(np.log(4.0), np.log(24.0))))
            # softness as in allscanlines.png: of its ten squares one is hard,
            # four light (0.4-0.5), one medium (0.7) and four soft (1.1-1.15)
            kind = rng.random()
            if kind < 0.1:
                blur = 0.0
            elif kind < 0.5:
                blur = float(rng.uniform(0.35, 0.55))
            elif kind < 0.6:
                blur = float(rng.uniform(0.6, 0.8))
            else:
                blur = float(rng.uniform(1.0, 1.25))
            squares.append(
                PatternSquare(
                    cx=float((c + 0.5) * cw / cols + rng.uniform(-jx, jx)),
                    cy=float((r + 0.5) * ch / rows + rng.uniform(-jy, jy)),
                    side=side,
                    angle=angle,
                    period=period,
                    blur=blur,
                )
            )
    if not squares:  # keep at least one
        squares.append(PatternSquare(cw / 2, ch / 2, base, 90.0, 8.0, 0.0))
    return tuple(squares)


def sample_content_aug(rng: np.random.Generator, probs: ContentAugProbs) -> ContentAug:
    invert = bool(rng.random() < probs.invert)
    flat_color = None
    flat_alpha = 0.0
    if rng.random() < probs.flat_color:
        flat_color = sample_flat_color(rng)
        flat_alpha = float(rng.uniform(0.15, 0.8))
    pattern = None
    pattern_alpha = 0.0
    pattern_offset = (0.5, 0.5)
    if rng.random() < probs.pattern:
        pattern = sample_pattern(rng)
        pattern_alpha = float(rng.uniform(0.05, 0.5))
        pattern_offset = (float(rng.random()), float(rng.random()))
    grain = None
    if rng.random() < probs.grain:
        grain = sample_grain_params(rng, probs.size_scale)
    return ContentAug(
        invert, flat_color, flat_alpha, pattern, pattern_alpha, pattern_offset, grain
    )


@lru_cache(maxsize=32)
def render_pattern(
    squares: tuple[PatternSquare, ...],
    w: int,
    h: int,
    size_scale: float = 1.0,
    offset: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """The pattern layer for a ``w`` x ``h`` crop, float32 in [0, 1].

    The crop is a window of the canvas (scaled by ``size_scale``) placed by
    ``offset``. Memoised (read-only result): a video stream reuses one layer
    every frame.
    """
    out = np.full((h, w), PATTERN_BG, np.float32)
    s = size_scale
    ox = offset[0] * max(PATTERN_CANVAS[0] * s - w, 0.0)
    oy = offset[1] * max(PATTERN_CANVAS[1] * s - h, 0.0)
    ss = 4  # supersampling for area-sampled stripe edges
    for sq in squares:
        side = sq.side * s
        x0 = round(sq.cx * s - ox - side / 2)
        y0 = round(sq.cy * s - oy - side / 2)
        x1, y1 = round(x0 + side), round(y0 + side)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        period = max(sq.period * size_scale, 2.0)
        t = np.radians(sq.angle)
        # stripe phase follows the canvas, so crops agree with the full frame
        ys = (np.arange((cy1 - cy0) * ss, dtype=np.float32) + 0.5) / ss + (cy0 + oy)
        xs = (np.arange((cx1 - cx0) * ss, dtype=np.float32) + 0.5) / ss + (cx0 + ox)
        u = xs[None, :] * np.float32(np.cos(t)) + ys[:, None] * np.float32(np.sin(t))
        g = np.where(
            np.mod(u, period) < period / 2, np.float32(0.0), np.float32(PATTERN_BG)
        )
        g = cv2.resize(g, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_AREA)
        out[cy0:cy1, cx0:cx1] = g
        blur = sq.blur * size_scale
        if blur > 0.15:
            # soften inside the square only; its border stays crisp
            pad = int(np.ceil(3 * blur))
            bx0, by0 = max(cx0 - pad, 0), max(cy0 - pad, 0)
            bx1, by1 = min(cx1 + pad, w), min(cy1 + pad, h)
            soft = cv2.GaussianBlur(
                out[by0:by1, bx0:bx1], (0, 0), blur, borderType=cv2.BORDER_REFLECT
            )
            out[cy0:cy1, cx0:cx1] = soft[cy0 - by0 : cy1 - by0, cx0 - bx0 : cx1 - bx0]
    out.setflags(write=False)
    return out


def _area_down(x: np.ndarray, w: int, h: int) -> np.ndarray:
    if x.shape[1] == w and x.shape[0] == h:
        return x
    return cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)


def apply_content_aug(
    aug: ContentAug,
    hr: np.ndarray,
    lr: np.ndarray | None = None,
    grain_rng: np.random.Generator | None = None,
    size_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply ``aug`` to an HR crop (and its LR), float32 RGB in [0, 1].

    Order: invert, flat colour, pattern, grain. ``grain_rng`` draws the grain
    texture; reuse a seed to repeat a frame's grain (held frames).
    """
    hr = hr.astype(np.float32, copy=True)
    lr = None if lr is None else lr.astype(np.float32, copy=True)
    if not aug.active:
        return hr, lr
    hh, hw = hr.shape[:2]
    if aug.invert:
        hr = 1.0 - hr
        if lr is not None:
            lr = 1.0 - lr
    if aug.flat_color is not None:
        k = np.asarray(aug.flat_color, np.float32)
        a = np.float32(aug.flat_alpha)
        hr = (1 - a) * hr + a * k
        if lr is not None:
            lr = (1 - a) * lr + a * k
    if aug.pattern is not None:
        p = render_pattern(aug.pattern, hw, hh, size_scale, aug.pattern_offset)[
            ..., None
        ]
        a = np.float32(aug.pattern_alpha)
        hr = (1 - a) * hr + a * p
        if lr is not None:
            pl = _area_down(p[..., 0], lr.shape[1], lr.shape[0])[..., None]
            lr = (1 - a) * lr + a * pl
    if aug.grain is not None:
        if grain_rng is None:
            grain_rng = np.random.default_rng()
        g = grain_field(np.clip(hr, 0.0, 1.0), aug.grain, grain_rng)
        hr = hr + g
        if lr is not None:
            lr = lr + _area_down(g, lr.shape[1], lr.shape[0])
    hr = np.clip(hr, 0.0, 1.0).astype(np.float32, copy=False)
    if lr is not None:
        lr = np.clip(lr, 0.0, 1.0).astype(np.float32, copy=False)
    return hr, lr


def to_unit_float(img: np.ndarray) -> np.ndarray:
    """uint8/uint16/float image -> float32 in [0, 1], 3 channels."""
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = img[..., :3]
    if np.issubdtype(img.dtype, np.integer):
        return img.astype(np.float32) / float(np.iinfo(img.dtype).max)
    return img.astype(np.float32, copy=False)


def apply_content_aug_lr_only(
    aug: ContentAug,
    lr: np.ndarray,
    scale: int,
    grain_rng: np.random.Generator | None = None,
    size_scale: float = 1.0,
) -> np.ndarray:
    """Augment an LR frame that has no HR (temporal context frames).

    The layers are built at HR size over a bicubic proxy of the HR and
    area-downscaled, which matches what a real HR would give up to the
    proxy's detail (only the grain response depends on it).
    """
    if not aug.active:
        return lr.astype(np.float32, copy=False)
    h, w = lr.shape[:2]
    proxy = np.clip(
        cv2.resize(lr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC),
        0.0,
        1.0,
    )
    _, out = apply_content_aug(aug, proxy, lr, grain_rng, size_scale)
    assert out is not None
    return out
