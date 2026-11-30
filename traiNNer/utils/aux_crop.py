"""A random window of the HR patch for the expensive feature losses (aux_crop_size).

The perceptual-type losses and the discriminator are most of a GAN training step
for light generators. With ``train.aux_crop_size`` set, they see one random
``size`` x ``size`` window per microbatch, while pixel, SSIM and color losses still
see the whole patch. The generator's GAN loss and the discriminator's real and fake
terms use the same window.

The window is drawn on the GPU and applied with ``index_select``, so shapes stay
fixed and nothing reads back to the CPU: the step still records as a CUDA graph and
compiles once.
"""

import torch
from torch import Tensor

# Discriminators downsample several times; a multiple of 16 keeps every level whole.
AUX_CROP_MULTIPLE = 16

Window = tuple[Tensor, Tensor]


def check_aux_crop_size(size: int) -> None:
    if size < 0 or size % AUX_CROP_MULTIPLE:
        raise ValueError(
            f"train.aux_crop_size must be 0 (off) or a positive multiple of "
            f"{AUX_CROP_MULTIPLE}, got {size}."
        )


def aux_window(size: int, like: Tensor) -> Window | None:
    """Row and column indices of a random ``size`` window of ``like`` (N, C, H, W),
    or None when the patch isn't larger than the window."""
    h, w = like.shape[-2:]
    if size <= 0 or (size >= h and size >= w):
        return None
    ch, cw = min(size, h), min(size, w)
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
    return x.index_select(-2, rows).index_select(-1, cols)
