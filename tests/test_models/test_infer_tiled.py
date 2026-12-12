import itertools
import math

import pytest
import torch
from torch import Tensor, nn
from traiNNer.models.sr_model import infer_tiled, tile_starts

SCALES = [1, 2, 4]


class PixelNet(nn.Module):
    """Upscales each pixel on its own, so tiling must not change any value."""

    def __init__(self, scale: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        self.up = nn.Upsample(scale_factor=scale, mode="nearest")

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.conv(x))


class NeighbourNet(nn.Module):
    """Looks at neighbouring pixels, so tile edges show up in the output."""

    def __init__(self, scale: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3 * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x: Tensor) -> Tensor:
        return self.shuffle(self.conv(x))


class RecordingNet(nn.Module):
    """Wraps a network and records the input of every call."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net
        self.inputs: list[Tensor] = []

    def forward(self, x: Tensor) -> Tensor:
        self.inputs.append(x.clone())
        return self.net(x)


@pytest.mark.parametrize(
    ("size", "tile", "overlap", "starts"),
    [
        (130, 64, 8, [0, 56, 66]),
        (120, 64, 8, [0, 56]),
        (128, 48, 0, [0, 48, 80]),
        (128, 64, 0, [0, 64]),
        (17, 8, 4, [0, 4, 8, 9]),
        (9, 8, 2, [0, 1]),
        (8, 8, 2, [0]),
        (5, 8, 4, [0]),
    ],
)
def test_tile_starts(size: int, tile: int, overlap: int, starts: list[int]) -> None:
    assert tile_starts(size, tile, overlap) == starts


@pytest.mark.parametrize("size", range(1, 70))
@pytest.mark.parametrize(("tile", "overlap"), [(16, 0), (16, 4), (16, 15), (7, 3)])
def test_tiles_cover_the_side_with_at_least_the_overlap(
    size: int, tile: int, overlap: int
) -> None:
    starts = tile_starts(size, tile, overlap)
    length = min(tile, size)
    assert starts[0] == 0
    assert starts[-1] + length == size
    # As few tiles as cover the side with tile_overlap between neighbours
    assert len(starts) == max(1, math.ceil((size - tile) / (tile - overlap)) + 1)
    for prev, nxt in itertools.pairwise(starts):
        assert 0 < nxt - prev <= tile - overlap


@pytest.mark.parametrize(
    ("h", "w", "tile", "overlap", "calls"),
    [
        # Reflect padding to a multiple of the tile used to run 16 tiles here
        (130, 130, 64, 8, 9),
        (128, 128, 48, 8, 9),
        (128, 128, 64, 0, 4),
        (64, 200, 64, 16, 4),
        (64, 64, 64, 16, 1),
    ],
)
def test_tile_count(h: int, w: int, tile: int, overlap: int, calls: int) -> None:
    net = RecordingNet(PixelNet(2)).eval()
    with torch.inference_mode():
        infer_tiled(net, torch.rand(1, 3, h, w), tile, overlap, 2)
    assert len(net.inputs) == calls


@pytest.mark.parametrize(
    ("h", "w", "tile", "overlap"),
    [(130, 130, 64, 8), (17, 23, 8, 4), (5, 20, 8, 4), (20, 5, 8, 0), (9, 9, 8, 2)],
)
def test_every_tile_is_a_full_window_of_the_image(
    h: int, w: int, tile: int, overlap: int
) -> None:
    """No tile is padded: each is a ``tile``-sized window of the image, or as
    long as the image along a side shorter than ``tile``."""
    torch.manual_seed(0)
    lq = torch.rand(1, 3, h, w)
    net = RecordingNet(PixelNet(2)).eval()
    with torch.inference_mode():
        infer_tiled(net, lq, tile, overlap, 2)
    windows = [
        lq[:, :, y : y + min(tile, h), x : x + min(tile, w)]
        for y in tile_starts(h, tile, overlap)
        for x in tile_starts(w, tile, overlap)
    ]
    assert len(net.inputs) == len(windows)
    for seen, window in zip(net.inputs, windows, strict=True):
        assert torch.equal(seen, window)


@pytest.mark.parametrize("scale", [2, 4])
@pytest.mark.parametrize(
    ("h", "w", "tile", "overlap"),
    [
        (128, 128, 48, 8),
        (130, 130, 64, 8),
        (17, 23, 8, 4),
        (31, 45, 12, 0),
        (5, 20, 8, 4),
    ],
)
def test_border_matches_the_whole_image(
    h: int, w: int, tile: int, overlap: int, scale: int
) -> None:
    """With a 3x3 network, a tile's output can only be wrong on its rows and
    columns next to a seam, where it misses the neighbouring pixels. Everywhere
    else, the image border included, tiled and whole output must agree: the
    border of the bottom and right tiles used to be computed from reflect
    padding the whole image never saw."""
    torch.manual_seed(0)
    net = NeighbourNet(scale).eval()
    lq = torch.rand(1, 3, h, w)
    with torch.inference_mode():
        tiled = infer_tiled(net, lq, tile, overlap, scale)
        whole = net(lq)
    assert tiled.shape == whole.shape

    near_seam = torch.zeros(h, w, dtype=torch.bool)
    th, tw = min(tile, h), min(tile, w)
    for y in tile_starts(h, tile, overlap):
        for x in tile_starts(w, tile, overlap):
            if y > 0:
                near_seam[y, x : x + tw] = True
            if y + th < h:
                near_seam[y + th - 1, x : x + tw] = True
            if x > 0:
                near_seam[y : y + th, x] = True
            if x + tw < w:
                near_seam[y : y + th, x + tw - 1] = True
    exact = ~near_seam.repeat_interleave(scale, 0).repeat_interleave(scale, 1)
    assert exact.any()
    torch.testing.assert_close(
        tiled[..., exact], whole[..., exact], rtol=1e-5, atol=1e-5
    )
    # The outermost HR rows and columns, away from the seams
    for edge in (exact[0], exact[-1], exact[:, 0], exact[:, -1]):
        assert edge.any()


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(
    ("h", "w", "tile", "overlap"),
    [
        (64, 64, 32, 8),
        (64, 64, 32, 0),
        (17, 23, 8, 4),
        (100, 100, 32, 16),
        # odd sizes
        (31, 45, 12, 5),
        (129, 67, 64, 9),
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
        tiled = infer_tiled(net, lq, tile, overlap, scale)
        whole = net(lq)
    assert tiled.shape == whole.shape
    torch.testing.assert_close(tiled, whole, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("scale", SCALES)
def test_image_that_fits_one_tile_goes_through_whole(scale: int) -> None:
    torch.manual_seed(0)
    net = PixelNet(scale).eval()
    lq = torch.rand(1, 3, 8, 6)
    with torch.inference_mode():
        assert torch.equal(infer_tiled(net, lq, 8, 2, scale), net(lq))


@pytest.mark.parametrize("overlap", [-1, 48, 60])
def test_overlap_outside_the_tile_is_rejected(overlap: int) -> None:
    with pytest.raises(ValueError, match="tile_overlap"):
        tile_starts(100, 48, overlap)
