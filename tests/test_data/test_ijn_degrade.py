import random
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("wand.image", exc_type=ImportError)
pyvips = pytest.importorskip("pyvips")

from traiNNer.data.ijn_degrade import RECIPES, LinedPairs, degrade, target2x  # noqa: E402


def smooth_image(h: int, w: int) -> np.ndarray:
    small = np.random.default_rng(0).integers(0, 256, (h // 16, w // 16, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@pytest.fixture
def pairs(tmp_path: Path) -> LinedPairs:
    sources = tmp_path / "sources.tsv"
    sources.write_text("# lq\thr\trecipe\na.png\tb.png\tdejpeg\n", encoding="utf-8")
    return LinedPairs(str(sources), 1.0)


def test_only_listed_pairs_get_lines(pairs: LinedPairs) -> None:
    assert pairs.pick("a.png") == ("b.png", "dejpeg")
    assert pairs.pick("other.png") is None


@pytest.mark.parametrize("recipe", list(RECIPES))
@pytest.mark.parametrize("corner", [(0, 0), (99, 79), (37, 21)])
def test_crop_matches_the_whole_image(
    pairs: LinedPairs,
    recipe: str,
    corner: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Odd sized LR, crops up to its last row and column."""
    monkeypatch.setitem(
        RECIPES, recipe, (RECIPES[recipe][0], ("chroma420", "passthrough"))
    )
    lr_h, lr_w, size = 143, 163, 64
    hr = smooth_image(lr_h * 4, lr_w * 4)
    lq = np.zeros((lr_h, lr_w, 3), np.uint8)
    x, y = corner
    for seed in range(4):
        random.seed(seed)
        np.random.seed(seed)  # noqa: NPY002
        whole = degrade(hr, recipe)[..., ::-1]
        random.seed(seed)
        np.random.seed(seed)  # noqa: NPY002
        gt, lr = pairs.make(
            pyvips.Image.new_from_array(hr[..., ::-1].copy()),
            pyvips.Image.new_from_array(lq),
            recipe,
            (size, size),
            corner,
            draw=False,
        )
        assert lr.shape == (size, size, 3)
        assert gt.shape == (size * 2, size * 2, 3)
        # random intermediate sizes round differently on a crop
        d = np.abs(lr.astype(int) - whole[y : y + size, x : x + size])
        assert d.mean() < 3
        full = target2x(hr)[..., ::-1]
        d = np.abs(
            gt.astype(int) - full[y * 2 : (y + size) * 2, x * 2 : (x + size) * 2]
        )
        assert d.max() <= 1


def test_lines_are_in_target_and_lr(pairs: LinedPairs) -> None:
    hr = pyvips.Image.new_from_array(np.full((512, 512, 3), 200, np.uint8))
    lq = pyvips.Image.new_from_array(np.full((128, 128, 3), 200, np.uint8))
    random.seed(1)
    pairs.lines.flat_prob = 0
    hit = 0
    for _ in range(6):
        gt, lr = pairs.make(hr, lq, "dejpeg", (64, 64))
        g = np.abs(cv2.resize(gt, (64, 64), interpolation=cv2.INTER_AREA) - 200.0)
        hit += g.max() > 20
        if g.max() > 20:
            assert np.abs(lr - 200.0)[g > 20].mean() > 5
    assert hit


@pytest.mark.parametrize("recipe", list(RECIPES))
def test_all_codecs_run(recipe: str, monkeypatch: pytest.MonkeyPatch) -> None:
    scales, codecs = RECIPES[recipe]
    for codec in set(codecs):
        monkeypatch.setitem(RECIPES, recipe, (scales, (codec,)))
        assert degrade(smooth_image(384, 384), recipe).shape == (96, 96, 3), codec
