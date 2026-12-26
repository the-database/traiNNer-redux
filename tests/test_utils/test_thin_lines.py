import pytest
import torch
from torch.nn.functional import interpolate
from traiNNer.ops.thin_lines import ThinLines


def _pair(n: int, scale: int = 2, size: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    # smooth, away from 0 and 1, so the LQ needs no clipping
    gt = interpolate(
        torch.rand(n, 3, 6, 6) * 0.4 + 0.3, size=(size * scale,) * 2, mode="bilinear"
    )
    gt = (gt * 255).round() / 255
    return _down(gt, scale), gt


def _down(x: torch.Tensor, scale: int) -> torch.Tensor:
    x = interpolate(x, scale_factor=1 / scale, mode="bicubic", antialias=True)
    return (x.clamp(0, 1) * 255).round() / 255


@pytest.mark.parametrize("scale", [2, 4])
def test_lq_matches_a_downscale_of_the_new_gt(scale: int) -> None:
    torch.manual_seed(0)
    lq, gt = _pair(12, scale)
    lq = lq.to(memory_format=torch.channels_last)
    new_lq, new_gt = ThinLines(1.0, scale)(lq, gt)
    assert new_lq.shape == lq.shape and new_gt.shape == gt.shape
    assert new_lq.is_contiguous(memory_format=torch.channels_last)
    assert (new_gt != gt).flatten(1).any(1).float().mean() > 0.8
    for x in (new_lq, new_gt):
        assert x.min() >= 0 and x.max() <= 1
        assert torch.allclose((x * 255).round() / 255, x)
    # the crop's edge is left out: there the drawn lines go on outside the crop
    d = (new_lq - _down(new_gt, scale)).abs()[..., 4:-4, 4:-4] * 255
    assert d.mean() < 0.5 and d.flatten().quantile(0.999) < 2.1


def test_lines_have_soft_edges() -> None:
    torch.manual_seed(0)
    gt = torch.zeros(16, 3, 128, 128)
    c = ThinLines(1.0, 2, 0).coverage(16, 128, 128, gt.device)
    assert c.min() == 0 and c.max() == 1
    # edges at least 1.4 px wide: no jump of more than 1 / 1.4 between neighbours
    assert c.diff(dim=2).abs().max() < 0.75 and c.diff(dim=3).abs().max() < 0.75
    # a good share of partly covered pixels, i.e. no staircase
    assert ((c > 0.05) & (c < 0.95)).sum() > 0.4 * (c >= 0.95).sum()


def test_probability_inputs_and_checks() -> None:
    torch.manual_seed(0)
    lq, gt = _pair(200, 2, 16)
    keep_lq, keep_gt = lq.clone(), gt.clone()
    new_lq, new_gt = ThinLines(0.25, 2)(lq, gt)
    changed = (new_gt != gt).flatten(1).any(1)
    assert 0.1 < changed.float().mean() < 0.35
    assert torch.equal(new_lq[~changed], lq[~changed])
    assert torch.equal(lq, keep_lq) and torch.equal(gt, keep_gt)
    assert ThinLines(0, 2)(lq, gt)[1] is gt
    with pytest.raises(ValueError):
        ThinLines(1.5, 2)
    with pytest.raises(ValueError):
        ThinLines(1, 4)(lq, gt)
