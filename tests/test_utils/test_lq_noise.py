import pytest
import torch
from traiNNer.ops.lq_noise import ChromaSubsample, ColorNoise, RandomHalftone


def test_chroma_subsample_blocks_luma_and_parity() -> None:
    torch.manual_seed(0)
    x = (torch.rand(64, 3, 32, 32) * 0.4 + 0.3).to(memory_format=torch.channels_last)
    y = ChromaSubsample(1.0)(x)
    assert y.shape == x.shape and y.is_contiguous(memory_format=torch.channels_last)
    w = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    luma = (y * w).sum(1, True)
    assert (luma - (x * w).sum(1, True)).abs().max() < 1.01 * 0.5 / 255
    c = (y - luma)[:, ::2]
    kinds = set()
    for s in c:
        found = [
            (r, k)
            for r in (0, 1)
            for k in (0, 1)
            if (s[:, r:-1:2] - s[:, r + 1 :: 2]).abs().max() < 2.1 / 255
            and (s[:, :, k:-1:2] - s[:, :, k + 1 :: 2]).abs().max() < 2.1 / 255
        ]
        assert len(found) <= 1  # one 2x2 lattice when nearest, none when bilinear
        kinds.update(found or [None])
    assert kinds == {None, (0, 0), (0, 1), (1, 0), (1, 1)}


def test_chroma_subsample_matches_box_then_resize() -> None:
    torch.manual_seed(1)
    x = torch.rand(48, 3, 16, 16) * 0.4 + 0.3
    y = ChromaSubsample(1.0)(x)
    w = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    c = x - (x * w).sum(1, True)
    small = torch.nn.functional.avg_pool2d(c, 2)
    refs = [
        x - c + torch.nn.functional.interpolate(small, scale_factor=2, mode=m)
        for m in ("nearest", "bilinear")
    ]
    hit = [((r - y).abs().amax((1, 2, 3)) < 0.51 / 255).sum().item() for r in refs]
    assert min(hit) > 0  # samples whose pairs start at 0, 0


def test_chroma_subsample_probability_and_checks() -> None:
    torch.manual_seed(0)
    x = torch.rand(400, 3, 8, 8)
    changed = (ChromaSubsample(0.5)(x) != x).flatten(1).any(1)
    assert 0.42 < changed.float().mean() < 0.58
    assert torch.equal(ChromaSubsample(0.0)(x), x)
    with pytest.raises(ValueError):
        ChromaSubsample(1.5)
    with pytest.raises(ValueError):
        ChromaSubsample(1.0)(torch.rand(1, 1, 8, 8))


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


def test_color_noise_min_chroma_drops_only_grey_noise() -> None:
    x = torch.full((128, 3, 64, 64), 0.5)

    def ratios(min_chroma: float) -> torch.Tensor:
        torch.manual_seed(0)
        d = ColorNoise(1.0, 10, min_chroma)(x) - x
        y = (d * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, True)
        c = (d - y)[:, ::2].std((2, 3)).mean(1)
        return c / y.std((2, 3)).view(-1)  # nan where the image stayed clean

    every, kept = ratios(0), ratios(0.35)
    grey = every < 0.35
    assert 0.1 < grey.float().mean() < 0.5
    assert torch.equal(kept.isnan(), grey)
    assert torch.equal(kept[~grey], every[~grey])


def test_random_halftone_keeps_local_colour_and_varies() -> None:
    torch.manual_seed(0)
    gt = torch.tensor([0.8, 0.5, 0.4]).view(1, 3, 1, 1).expand(6, 3, 128, 128)
    lq = torch.zeros(6, 3, 64, 64).to(memory_format=torch.channels_last)
    y = RandomHalftone(1.0, 2)(lq, gt)
    assert y.shape == lq.shape and y.is_contiguous(memory_format=torch.channels_last)
    assert (y.mean((2, 3)) - gt[:, :, 0, 0]).abs().max() < 0.02
    assert (y.std((2, 3)).amax(1) > 0.002).all()  # every sample got a pattern
    assert not torch.equal(y[0], y[1])


def test_random_halftone_picks_and_checks_shapes() -> None:
    torch.manual_seed(0)
    lq, gt = torch.rand(64, 3, 16, 16), torch.rand(64, 3, 32, 32)
    assert torch.equal(RandomHalftone(0.0, 2)(lq, gt), lq)
    changed = (RandomHalftone(0.3, 2)(lq, gt) != lq).flatten(1).any(1)
    assert 0.1 < changed.float().mean() < 0.5
    with pytest.raises(ValueError):
        RandomHalftone(1.0, 4)(lq, gt)
    with pytest.raises(ValueError):
        RandomHalftone(1.5, 2)
