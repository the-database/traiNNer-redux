import pytest
import torch
from traiNNer.ops.lq_noise import ColorNoise


def _luma_std(d: torch.Tensor) -> torch.Tensor:
    w = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (d * w).sum(1).std((1, 2)) * 255


def test_color_noise_strength_colour_and_range() -> None:
    torch.manual_seed(0)
    x = torch.full((64, 3, 64, 64), 0.5).to(memory_format=torch.channels_last)
    y = ColorNoise(1.0, 10)(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert y.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal((y * 255).round() / 255, y)
    std = _luma_std(y - x)
    assert std.min() > 0.3 and std.max() < 11 and std.max() > 7
    # colour noise nearly everywhere; JPEG may flatten the weakest
    colour = (y[:, 0] - y[:, 1]).std((1, 2)) * 255
    assert (colour > 0.5).float().mean() > 0.9


def test_color_noise_probability() -> None:
    torch.manual_seed(0)
    x = torch.rand(400, 3, 16, 16)
    y = ColorNoise(0.25, 10)(x)
    changed = (y != x).flatten(1).any(1)
    assert 0.17 < changed.float().mean() < 0.33
    assert torch.equal(ColorNoise(0.0, 10)(x), x)


@pytest.mark.parametrize(("prob", "sigma"), [(-0.1, 10), (1.1, 10), (0.5, 0.5)])
def test_color_noise_rejects_bad_settings(prob: float, sigma: float) -> None:
    with pytest.raises(ValueError):
        ColorNoise(prob, sigma)
