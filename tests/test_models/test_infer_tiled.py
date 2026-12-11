from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn
from traiNNer.models.sr_model import SRModel

SCALES = [1, 2, 4]


class PixelNet(nn.Module):
    """Upscales each pixel on its own, so tiling must not change any value."""

    def __init__(self, scale: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        self.up = nn.Upsample(scale_factor=scale, mode="nearest")

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.conv(x))


def _infer_tiled(
    net: nn.Module, lq: Tensor, scale: int, tile: int, overlap: int
) -> Tensor:
    model = SimpleNamespace(
        opt=SimpleNamespace(
            val=SimpleNamespace(tile_size=tile, tile_overlap=overlap), scale=scale
        ),
        device=torch.device("cpu"),
        amp_dtype=torch.bfloat16,
        use_amp=False,
    )
    return SRModel.infer_tiled(model, net, lq)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(
    ("h", "w", "tile", "overlap"),
    [
        (64, 64, 32, 8),
        (64, 64, 32, 0),
        (17, 23, 8, 4),
        (100, 100, 32, 16),
        # smaller than a tile in one dimension only
        (5, 20, 8, 4),
        (20, 5, 8, 0),
        # hr_tile = 1024 * scale: corner weights are below 1e-6
        (1030, 3, 1024, 0),
    ],
)
def test_tiled_output_matches_the_whole_image_everywhere(
    h: int, w: int, tile: int, overlap: int, scale: int
) -> None:
    """Every output pixel, including the image border and the seams between
    tiles, must be the network's output: a per-pixel network gives the same
    image tiled and whole."""
    torch.manual_seed(0)
    net = PixelNet(scale).eval()
    lq = torch.rand(1, 3, h, w)
    with torch.inference_mode():
        tiled = _infer_tiled(net, lq, scale, tile, overlap)
        whole = net(lq)
    assert tiled.shape == whole.shape
    torch.testing.assert_close(tiled, whole, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("scale", SCALES)
def test_image_that_fits_one_tile_goes_through_whole(scale: int) -> None:
    torch.manual_seed(0)
    net = PixelNet(scale).eval()
    lq = torch.rand(1, 3, 8, 6)
    with torch.inference_mode():
        assert torch.equal(_infer_tiled(net, lq, scale, 8, 2), net(lq))
