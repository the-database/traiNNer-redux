"""SSIM's Gaussian window as two 1D passes. It must equal the 2D window."""

import pytest
import torch
from torch import Tensor
from traiNNer.losses.mssim_loss import fspecial, ms_ssim, ssim


def _pair(size: int, channels: int) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(0)
    y = torch.rand(2, channels, size, size, generator=g, dtype=torch.float64)
    noise = torch.randn(y.shape, generator=g, dtype=torch.float64)
    return (y + 0.05 * noise).clamp(0, 1).requires_grad_(), y


# 8 px is smaller than the window, which pads
@pytest.mark.parametrize("size", [8, 40])
@pytest.mark.parametrize("channels", [1, 3])
def test_ssim_matches_2d_window(size: int, channels: int) -> None:
    x, y = _pair(size, channels)
    win = fspecial(11, 1.5, channels).to(x)
    results = []
    for w in (None, win):
        score = ssim(x, y, win=w)
        assert isinstance(score, Tensor)
        results.append((score, *torch.autograd.grad(score.sum(), x)))
    torch.testing.assert_close(results[0], results[1], atol=1e-6, rtol=1e-5)


def test_ms_ssim_matches_2d_window() -> None:
    x, y = _pair(192, 1)
    expected = ms_ssim(x, y, win=fspecial(11, 1.5, 1).to(x))
    torch.testing.assert_close(ms_ssim(x, y), expected, atol=1e-6, rtol=1e-5)
