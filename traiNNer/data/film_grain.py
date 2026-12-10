"""Film grain synthesis fitted to DaVinci Resolve's film grain.

Fitted on AnimeJaNai's offline ``davincigrain anime`` renders (4K HR, 15
presets: five grain sizes at three strengths) against their clean frames:

- Texture: Gaussian-filtered white noise. The five Resolve sizes match
  sigma 0.22, 0.64, 1.0, 1.42 and 1.72 px at 3840x2160 (log-PSD error
  0.04-0.14).
- Colour: mostly monochrome. A shared field plus 2-10 % independent
  per-channel noise; most of the visible colour comes from the response.
- Response: grain amplitude follows each channel's own value. About 0.25x in
  deep shadows, rising to a plateau from about 50 % and rolling off near
  white, so saturated colours get tinted grain as in Resolve. With these
  settings the synthetic luma std matches the renders within about 0.3
  codes per brightness band at every preset.
- Strength: midtone luma std of 1.5-15 8-bit codes across the presets.

Grain is added in gamma-encoded RGB on the HR frame. An LR frame gets the
same field area-downscaled, which is what downscaling the grained HR gives
(apart from clipping), so pairs stay consistent.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Resolve's five grain sizes, as Gaussian sigma in HR pixels at 3840x2160
RESOLVE_SIZES = (0.22, 0.64, 1.0, 1.42, 1.72)


@dataclass(frozen=True)
class GrainParams:
    sigma: float  # texture size, HR px
    amount: float  # midtone luma std, 8-bit codes
    chroma: float  # independent per-channel noise, relative to luma noise
    shadow: float  # response floor in deep shadows
    knee: float  # value where the response reaches its plateau
    highlight: float  # response at full white
    per_channel: bool = True  # response by each channel's value, else luma


def sample_grain_params(
    rng: np.random.Generator, size_scale: float = 1.0
) -> GrainParams:
    """Random grain spanning (and a little beyond) the Resolve presets.

    ``size_scale`` rescales grain size for HR that is not 4K-equivalent
    (e.g. 0.5 when the HR is a 1080p-sized frame of 4K-sized grain).
    """
    if rng.random() < 0.6:  # near a preset, as the offline sets were
        sigma = RESOLVE_SIZES[rng.integers(len(RESOLVE_SIZES))] * rng.uniform(
            0.85, 1.15
        )
    else:
        sigma = float(np.exp(rng.uniform(np.log(0.2), np.log(2.2))))
    return GrainParams(
        sigma=float(sigma * size_scale),
        amount=float(np.exp(rng.uniform(np.log(1.5), np.log(15.0)))),
        chroma=float(rng.uniform(0.0, 0.12)),
        shadow=float(rng.uniform(0.15, 0.35)),
        knee=float(rng.uniform(0.4, 0.6)),
        highlight=float(rng.uniform(0.75, 0.95)),
        per_channel=bool(rng.random() < 0.8),
    )


def _unit_field(
    rng: np.random.Generator, shape: tuple[int, ...], sigma: float
) -> np.ndarray:
    """White noise Gaussian-filtered to ``sigma`` px, rescaled to unit std."""
    pad = int(np.ceil(4 * sigma)) + 2
    h, w = shape[:2]
    big = (h + 2 * pad, w + 2 * pad, *shape[2:])
    n = rng.standard_normal(big, dtype=np.float32)
    if sigma > 0.15:
        ksize = 2 * int(np.ceil(4 * sigma)) + 1
        k = cv2.getGaussianKernel(ksize, sigma, cv2.CV_32F)
        n = cv2.sepFilter2D(n, -1, k, k, borderType=cv2.BORDER_REFLECT)
        # filtered unit white noise has std sqrt(sum k^2) per axis
        n /= float(np.sum(k.astype(np.float64) ** 2))
    return n[pad : pad + h, pad : pad + w]


def _response(v: np.ndarray, p: GrainParams) -> np.ndarray:
    t = np.clip(v / p.knee, 0.0, 1.0)
    rise = p.shadow + (1.0 - p.shadow) * (t * t * (3.0 - 2.0 * t))
    u = np.clip((v - 0.85) / 0.15, 0.0, 1.0)
    fall = 1.0 - (1.0 - p.highlight) * (u * u * (3.0 - 2.0 * u))
    return rise * fall


_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def grain_field(
    rgb: np.ndarray, p: GrainParams, rng: np.random.Generator
) -> np.ndarray:
    """Grain to add to ``rgb`` (H, W, 3 float32 in [0, 1]), same shape."""
    h, w = rgb.shape[:2]
    y = _unit_field(rng, (h, w), p.sigma)
    if p.chroma > 0.01:
        c = _unit_field(rng, (h, w, 3), p.sigma)
        n = (y[..., None] + p.chroma * c) / np.float32(np.sqrt(1.0 + p.chroma**2))
    else:  # chroma below 1 % is invisible; skip three quarters of the noise
        n = np.repeat(y[..., None], 3, axis=2)
    # midtone plateau of the response is 1, so amount is the midtone std
    base = rgb if p.per_channel else (rgb @ _LUMA)[..., None]
    return ((p.amount / 255.0) * _response(base, p) * n).astype(np.float32)


def add_grain_pair(
    hr: np.ndarray,
    lr: np.ndarray | None,
    p: GrainParams,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Grain HR, and the matching LR (the field area-downscaled)."""
    g = grain_field(hr, p, rng)
    hr_out = np.clip(hr + g, 0.0, 1.0).astype(np.float32)
    if lr is None:
        return hr_out, None
    lh, lw = lr.shape[:2]
    gl = cv2.resize(g, (lw, lh), interpolation=cv2.INTER_AREA)
    return hr_out, np.clip(lr + gl, 0.0, 1.0).astype(np.float32)
