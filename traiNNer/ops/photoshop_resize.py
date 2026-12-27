from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

FILTERS = ("bilinear", "bicubic", "bicubic_smoother", "bicubic_sharper")


def _cubic(x: Tensor, c: float) -> Tensor:
    x = x.abs()
    near = ((2 - c) * x + (c - 3)) * x * x + 1
    far = -c * (((x - 5) * x + 8) * x - 4)
    return torch.where(x < 1, near, torch.where(x < 2, far, 0.0))


def _round8(x: Tensor) -> Tensor:
    return (x.clamp(0, 1) * 255 + 0.5).floor() / 255


def _box(x: Tensor, m: int, n: int, i0: int, k0: int, k1: int) -> Tensor:
    """Average along the last dim, with block edges rounded down to whole pixels."""
    # on the CPU, as GPUs divide by multiplying with 1 / m, which moves some whole-number edges
    edge = (np.arange(k0, k1 + 1) / m * n).astype(np.int64) - i0
    if edge[0] < 0 or edge[-1] > x.shape[-1]:
        raise ValueError("the crop does not hold all pixels its output needs")
    e = torch.from_numpy(edge).to(x.device)
    parts = []
    for part in x.split(1024, -2) if x.ndim > 1 else [x]:  # float64, so in parts
        total = torch.nn.functional.pad(part.double().cumsum(-1), (1, 0))[..., e]
        parts.append(_round8((total.diff(dim=-1) / e.diff()).to(x.dtype)))
    return torch.cat(parts, -2) if x.ndim > 1 else parts[0]


@lru_cache(64)
def _weights(
    m: int,
    mode: str,
    n: int,
    i0: int,
    k0: int,
    k1: int,
    size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[Tensor], list[Tensor]]:
    """Per tap, which of the ``size`` input pixels each output pixel reads, and their weights."""
    s = min(m / n, 1.0)
    pos = (torch.arange(k0, k1, device=device, dtype=torch.float64) + 0.5) * n / m
    pos = torch.floor((pos - 0.5) * 128 + 0.5) / 128
    if mode == "bilinear":
        c, width = 0.0, 1.0
    elif mode == "bicubic":
        c, width = 0.75, 2 / s
    elif mode == "bicubic_smoother":
        c, width = 1.125 - 0.5 * s, 2 * 1.15 / s
    elif mode == "bicubic_sharper":
        c, width = 2.6 - 1.6 * s, 2 * 1.05 / s
    else:
        raise ValueError(f"unknown Photoshop filter: {mode}")
    taps = 2 * int(width + 1) + 1
    first = pos.floor().long() - taps // 2
    idx = first[:, None] + torch.arange(taps, device=device)
    d = pos[:, None] - idx
    w = (1 - d.abs()).clamp(min=0) if mode == "bilinear" else _cubic(d * 2 / width, c)
    w = (w / w.sum(1, keepdim=True)).to(dtype)
    idx = (idx.clamp(0, n - 1) - i0).clamp(0, size - 1)
    return list(idx.T.contiguous()), list(w.T.contiguous())


def resize_last(
    x: Tensor, m: int, mode: str, n: int = 0, i0: int = 0, k0: int = 0, k1: int = 0
) -> Tensor:
    """Resize the last dim to ``m``. For a crop, ``n`` is the whole image's size, ``i0`` where ``x``
    starts in it and ``k0`` to ``k1`` the part of the output to make."""
    n = n or x.shape[-1]
    k1 = k1 or m
    if m == n:
        return x[..., k0 - i0 : k1 - i0]
    if mode == "bilinear" and m < n / 2:
        return _box(x, m, n, i0, k0, k1)
    if mode != "bilinear" and m < n / 4:
        a, b = max(0, 4 * k0 - 12), min(4 * m, 4 * k1 + 12)
        x = _box(x, 4 * m, n, i0, a, b)
        n, i0 = 4 * m, a
    idx, w = _weights(m, mode, n, i0, k0, k1, x.shape[-1], x.device, x.dtype)
    out = torch.zeros(*x.shape[:-1], k1 - k0, device=x.device, dtype=x.dtype)
    for i, v in zip(idx, w, strict=True):
        out.addcmul_(x.index_select(-1, i), v)
    return _round8(out)


def photoshop_resize(x: Tensor, size: tuple[int, int], mode: str) -> Tensor:
    """Resize (..., H, W) in [0, 1] as Photoshop's Image Size does to an 8-bit image.

    Measured on Photoshop 25.3: columns first, then rows, rounded and clipped to 8 bits after every
    step. Photoshop's "automatic" is bicubic_sharper when shrinking.
    """
    x = resize_last(x, size[1], mode)
    return resize_last(x.transpose(-1, -2), size[0], mode).transpose(-1, -2)
