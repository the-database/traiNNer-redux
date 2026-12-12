import pytest
import torch
from torch import Tensor, nn
from traiNNer.models.sr_model import infer_tiled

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


def old_srmodel_infer_tiled(
    net: nn.Module, lq: Tensor, tile_size: int, tile_overlap: int, scale: int
) -> Tensor:
    """Copy of the tiling in the old ``SRModel.infer_tiled`` method (as fixed
    by #378), with the ``self.opt`` lookups turned into arguments and autocast
    left out."""
    b, c, h, w = lq.shape
    assert b == 1

    if h <= tile_size and w <= tile_size:
        return net(lq)

    pad_h = (tile_size - (h % tile_size)) % tile_size if h > tile_size else 0
    pad_w = (tile_size - (w % tile_size)) % tile_size if w > tile_size else 0

    lq = torch.nn.functional.pad(lq, (0, pad_w, 0, pad_h), mode="reflect")
    _, _, h_pad, w_pad = lq.shape

    output = torch.zeros((1, c, h_pad * scale, w_pad * scale), device=lq.device)
    weight_map = torch.zeros_like(output)

    hr_tile = tile_size * scale
    ramp = (torch.arange(hr_tile, device=lq.device) + 0.5) / hr_tile
    ramp = 1 - torch.abs(ramp - 0.5) * 2
    weight = torch.outer(ramp, ramp).unsqueeze(0).unsqueeze(0)

    stride = tile_size - tile_overlap
    tiles_y = max(1, (h_pad - tile_overlap + stride - 1) // stride)
    tiles_x = max(1, (w_pad - tile_overlap + stride - 1) // stride)

    for y in range(tiles_y):
        for x in range(tiles_x):
            in_y0 = y * stride
            in_x0 = x * stride
            in_y1 = min(in_y0 + tile_size, h_pad)
            in_x1 = min(in_x0 + tile_size, w_pad)

            lq_patch = lq[:, :, in_y0:in_y1, in_x0:in_x1]

            ph, pw = lq_patch.shape[-2:]
            pad_bottom = max(tile_size - ph, 0) if ph < tile_size else 0
            pad_right = max(tile_size - pw, 0) if pw < tile_size else 0

            if pad_bottom > 0 or pad_right > 0:
                pad_bottom = min(pad_bottom, ph - 1)
                pad_right = min(pad_right, pw - 1)
                lq_patch = torch.nn.functional.pad(
                    lq_patch,
                    (0, pad_right, 0, pad_bottom),
                    mode="reflect",
                )

            out_patch = net(lq_patch)
            out_patch = out_patch[:, :, : ph * scale, : pw * scale]
            w_patch = weight[:, :, : ph * scale, : pw * scale]

            out_y0 = in_y0 * scale
            out_x0 = in_x0 * scale
            out_y1 = out_y0 + ph * scale
            out_x1 = out_x0 + pw * scale

            output[:, :, out_y0:out_y1, out_x0:out_x1] += out_patch * w_patch
            weight_map[:, :, out_y0:out_y1, out_x0:out_x1] += w_patch

    out_final = output / weight_map
    return out_final[:, :, : h * scale, : w * scale]


@pytest.mark.parametrize("scale", [2, 4])
@pytest.mark.parametrize(
    ("h", "w", "tile", "overlap"),
    [(20, 14, 8, 2), (17, 23, 8, 4), (16, 9, 6, 2), (8, 6, 8, 2)],
)
def test_matches_the_old_srmodel_method(
    h: int, w: int, tile: int, overlap: int, scale: int
) -> None:
    torch.manual_seed(0)
    net = NeighbourNet(scale).eval()
    lq = torch.rand(1, 3, h, w)
    with torch.inference_mode():
        new = infer_tiled(net, lq, tile, overlap, scale)
        old = old_srmodel_infer_tiled(net, lq, tile, overlap, scale)
    assert new.shape == (1, 3, h * scale, w * scale)
    assert torch.equal(new, old)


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
