import pytest
import torch
from traiNNer.ops.photoshop_resize import FILTERS, _resize_last, photoshop_resize


@pytest.mark.parametrize("mode", FILTERS)
@pytest.mark.parametrize("size", [(9, 14), (30, 31), (64, 48), (100, 90)])
def test_keeps_flat_colour_and_range(mode: str, size: tuple[int, int]) -> None:
    flat = torch.full((3, 64, 48), 102 / 255)
    assert torch.allclose(photoshop_resize(flat, size, mode), flat[:, :1, :1])
    out = photoshop_resize(torch.rand(3, 64, 48), size, mode)
    assert out.shape == (3, *size) and out.min() >= 0 and out.max() <= 1


def test_measured_weights() -> None:
    """Weights read off Photoshop 25.3: a bright pixel in a 1200 px row."""
    x = torch.zeros(1200)
    x[48] = 1
    # 1200 -> 300, bicubic: distances of 0.375 and 0.625 output pixels, on a grey so nothing clips
    x = x * 0.5 + 0.25
    out = (_resize_last(x[None], 300, "bicubic")[0] - 0.25) / 0.5
    assert out[12].item() == pytest.approx(0.1874, abs=0.005)
    assert out[11].item() == pytest.approx(0.1064, abs=0.005)
    # below 1/2, bilinear averages whole pixels; edges sometimes lose a pixel to rounding
    x = torch.zeros(1200)
    x[436] = 1
    out = _resize_last(x[None], 300, "bilinear")[0]
    assert out[109].item() == pytest.approx(1 / 3, abs=1 / 255)
