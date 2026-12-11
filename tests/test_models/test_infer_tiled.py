import pytest
import torch
from torch import Tensor, nn
from traiNNer.models.sr_model import infer_tiled

SCALE = 2


class PixelNet(nn.Module):
    """Upscales each pixel on its own, so tiling must not change any value."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        self.up = nn.Upsample(scale_factor=SCALE, mode="nearest")

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.conv(x))


class NeighbourNet(nn.Module):
    """Looks at neighbouring pixels, so tile edges show up in the output."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3 * SCALE * SCALE, 3, padding=1)
        self.shuffle = nn.PixelShuffle(SCALE)

    def forward(self, x: Tensor) -> Tensor:
        return self.shuffle(self.conv(x))


def old_srmodel_infer_tiled(
    net: nn.Module, lq: Tensor, tile_size: int, tile_overlap: int, scale: int
) -> Tensor:
    """Copy of the tiling in the old ``SRModel.infer_tiled`` method, with the
    ``self.opt`` lookups turned into arguments and autocast left out."""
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
    wy = torch.linspace(0, 1, hr_tile, device=lq.device)
    wx = torch.linspace(0, 1, hr_tile, device=lq.device)
    wy = 1 - torch.abs(wy - 0.5) * 2
    wx = 1 - torch.abs(wx - 0.5) * 2
    weight = torch.outer(wy, wx).unsqueeze(0).unsqueeze(0)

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

    out_final = output / weight_map.clamp(min=1e-6)
    return out_final[:, :, : h * scale, : w * scale]


TILE_CASES = [(20, 14, 8, 2), (17, 23, 8, 4), (16, 9, 6, 2), (8, 6, 8, 2)]


@pytest.mark.parametrize(("h", "w", "tile", "overlap"), TILE_CASES)
def test_matches_the_old_srmodel_method(
    h: int, w: int, tile: int, overlap: int
) -> None:
    torch.manual_seed(0)
    net = NeighbourNet().eval()
    lq = torch.rand(1, 3, h, w)
    with torch.inference_mode():
        new = infer_tiled(net, lq, tile, overlap, SCALE)
        old = old_srmodel_infer_tiled(net, lq, tile, overlap, SCALE)
    assert new.shape == (1, 3, h * SCALE, w * SCALE)
    assert torch.equal(new, old)


@pytest.mark.parametrize(("h", "w", "tile", "overlap"), TILE_CASES[:3])
def test_tiles_blend_back_to_the_whole_image_output(
    h: int, w: int, tile: int, overlap: int
) -> None:
    torch.manual_seed(0)
    net = PixelNet().eval()
    lq = torch.rand(1, 3, h, w)
    with torch.inference_mode():
        tiled = infer_tiled(net, lq, tile, overlap, SCALE)
        whole = net(lq)
    assert tiled.shape == whole.shape
    # Away from the image border, every pixel is covered by a tile with a
    # nonzero weight, so a per-pixel network gives the same values.
    inner = (slice(None), slice(None), slice(1, -1), slice(1, -1))
    torch.testing.assert_close(tiled[inner], whole[inner], rtol=1e-5, atol=1e-5)
