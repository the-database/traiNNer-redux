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


def _box(x: Tensor, m: int) -> Tensor:
    """Average along the last dim, with block edges rounded down to whole pixels."""
    n = x.shape[-1]
    # on the CPU, as GPUs divide by multiplying with 1 / m, which moves some whole-number edges
    edge = torch.from_numpy((np.arange(m + 1) / m * n).astype(np.int64)).to(x.device)
    total = torch.nn.functional.pad(x.double().cumsum(-1), (1, 0))[..., edge]
    return _round8((total.diff(dim=-1) / edge.diff()).to(x.dtype))


def _resize_last(x: Tensor, m: int, mode: str) -> Tensor:
    n = x.shape[-1]
    if m == n:
        return x
    if mode == "bilinear" and m < n / 2:
        return _box(x, m)
    if mode != "bilinear" and m < n / 4:
        x = _box(x, 4 * m)
        n = 4 * m
    s = min(m / n, 1.0)
    pos = (torch.arange(m, device=x.device, dtype=torch.float64) + 0.5) * n / m - 0.5
    pos = torch.floor(pos * 128 + 0.5) / 128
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
    idx = first[:, None] + torch.arange(taps, device=x.device)
    d = pos[:, None] - idx
    w = (1 - d.abs()).clamp(min=0) if mode == "bilinear" else _cubic(d * 2 / width, c)
    w = (w / w.sum(1, keepdim=True)).to(x.dtype)
    out = torch.zeros(*x.shape[:-1], m, device=x.device, dtype=x.dtype)
    for t in range(taps):
        out += x[..., idx[:, t].clamp(0, n - 1)] * w[:, t]
    return _round8(out)


def photoshop_resize(x: Tensor, size: tuple[int, int], mode: str) -> Tensor:
    """Resize (..., H, W) in [0, 1] as Photoshop's Image Size does to an 8-bit image.

    Measured on Photoshop 25.3: columns first, then rows, rounded and clipped to 8 bits after every
    step. Photoshop's "automatic" is bicubic_sharper when shrinking.
    """
    x = _resize_last(x, size[1], mode)
    return _resize_last(x.transpose(-1, -2), size[0], mode).transpose(-1, -2)
