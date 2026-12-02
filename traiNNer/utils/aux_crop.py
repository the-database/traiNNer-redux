"""A random window of the HR patch for the expensive feature losses (aux_crop_size).

The perceptual-type losses and the discriminator are most of a GAN training step
for light generators. With ``train.aux_crop_size`` set, they see one random
``size`` x ``size`` window per microbatch (the same window for every sample in it),
while pixel, SSIM and color losses still see the whole patch. The generator's GAN
loss and the discriminator's real and fake terms use the same window.

The window is drawn on the GPU and applied with ``index_select``, so shapes stay
fixed and nothing reads back to the CPU: the step still records as a CUDA graph and
compiles once.

The offsets are uniform, so a pixel near the patch border falls inside the window
less often than one near the centre, and the borders get less gradient from the
cropped losses.
"""

import torch
from torch import Tensor

Window = tuple[Tensor, Tensor]


def window_hw(size: int, h: int, w: int) -> tuple[int, int]:
    """The (height, width) of the window on an ``h`` x ``w`` patch: a side no larger
    than ``size`` is used whole, so the window is rectangular on such patches."""
    return min(size, h), min(size, w)


def aux_window(size: int, like: Tensor) -> Window | None:
    """Row and column indices of a random ``size`` window of ``like`` (N, C, H, W),
    or None when the patch isn't larger than the window."""
    h, w = like.shape[-2:]
    if size <= 0 or (size >= h and size >= w):
        return None
    ch, cw = window_hw(size, h, w)
    device = like.device
    top = torch.randint(0, h - ch + 1, (1,), device=device)
    left = torch.randint(0, w - cw + 1, (1,), device=device)
    rows = top + torch.arange(ch, device=device)
    cols = left + torch.arange(cw, device=device)
    return rows, cols


def apply_window(x: Tensor, window: Window | None) -> Tensor:
    if window is None:
        return x
    rows, cols = window
    out = x.index_select(-2, rows).index_select(-1, cols)
    # index_select returns NCHW; keep channels_last inputs channels_last, to match
    # the channels_last weights of the discriminator and the feature networks
    if (
        x.dim() == 4
        and not x.is_contiguous()
        and x.is_contiguous(memory_format=torch.channels_last)
    ):
        out = out.contiguous(memory_format=torch.channels_last)
    return out
