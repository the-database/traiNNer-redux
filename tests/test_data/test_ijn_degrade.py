import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import torch

pytest.importorskip("wand.image", exc_type=ImportError)
pyvips = pytest.importorskip("pyvips")

from traiNNer.data.ijn_degrade import RECIPES, LinedPairs, degrade, target2x  # noqa: E402
from traiNNer.data.paired_image_dataset import PairedImageDataset  # noqa: E402
from traiNNer.models.sr_model import SRModel  # noqa: E402
from traiNNer.ops.photoshop_halftone import (  # noqa: E402
    HalftoneRecipe,
    PhotoshopHalftone,
    _stamps,
)
from traiNNer.utils.redux_options import DatasetOptions  # noqa: E402


def smooth_image(h: int, w: int) -> np.ndarray:
    small = np.random.default_rng(0).integers(0, 256, (h // 16, w // 16, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@pytest.fixture
def pairs(tmp_path: Path) -> LinedPairs:
    sources = tmp_path / "sources.tsv"
    sources.write_text("# lq\thr\trecipe\na.png\tb.png\tdejpeg\n", encoding="utf-8")
    return LinedPairs(str(sources), 1.0)


def test_only_listed_pairs_get_lines(pairs: LinedPairs) -> None:
    assert pairs.pick("a.png") == ("b.png", "dejpeg", True)
    assert pairs.pick("other.png") is None


def test_pairs_without_lines_can_be_made_anew(pairs: LinedPairs) -> None:
    pairs.prob = 0
    assert pairs.pick("a.png") is None
    pairs.remake = 1
    assert pairs.pick("a.png") == ("b.png", "dejpeg", False)
    assert pairs.pick("other.png") is None
    pairs.prob = 0.5
    picks = [pairs.pick("a.png") for _ in range(200)]
    assert all(picks)
    assert 60 < sum(p[2] for p in picks if p) < 140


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


def test_text_lines_up_with_its_target(pairs: LinedPairs) -> None:
    pytest.importorskip("chainner_ext")
    img = smooth_image(768, 1024)
    hr = pyvips.Image.new_from_array(img[..., ::-1].copy()).copy(interpretation="srgb")
    lq = pyvips.Image.black(256, 192, bands=3)
    random.seed(0)
    np.random.seed(0)  # noqa: NPY002
    for _ in range(8):
        gt, lr = pairs.make(hr, lq, "text", (96, 64))
        assert gt.shape == (128, 192, 3)
        assert lr.shape == (64, 96, 3)
        small = cv2.resize(gt, (96, 64), interpolation=cv2.INTER_AREA).astype(float)
        errors = {
            (y, x): np.abs(np.roll(lr, (y, x), (0, 1)) - small)[4:-4, 4:-4].mean()
            for y in (-1, 0, 1)
            for x in (-1, 0, 1)
        }
        assert min(errors, key=lambda k: errors[k]) == (0, 0)


def test_halftones_line_up_with_their_targets(tmp_path: Path) -> None:
    """Dataset to model, with a plain shrink in place of the halftone."""
    hr = smooth_image(704, 1200)
    paths = {n: str(tmp_path / f"{n}.png") for n in ("hr", "gt", "lq")}
    cv2.imwrite(paths["hr"], hr)
    cv2.imwrite(paths["gt"], target2x(hr))
    cv2.imwrite(paths["lq"], cv2.resize(hr, (300, 176), interpolation=cv2.INTER_AREA))
    manifest, sources = tmp_path / "m.tsv", tmp_path / "s.tsv"
    manifest.write_text(f"1\t{paths['lq']}\t{paths['gt']}\n", encoding="utf-8")
    sources.write_text(
        f"{paths['lq']}\t{paths['hr']}\thalftone 108\n", encoding="utf-8"
    )
    dataset = PairedImageDataset(
        DatasetOptions(
            name="t",
            type="PairedImageDataset",
            io_backend={"type": "disk"},
            manifest=str(manifest),
            line_sources=str(sources),
            line_prob=1.0,
            line_flat_prob=0.25,
            gt_size=128,
            use_hflip=True,
            use_rot=True,
            scale=2,
            phase="train",
        )
    )

    assert dataset.lined is not None and dataset.lined.lines.flat_prob == 0.25

    def shrink(
        crop: torch.Tensor, whole: tuple[int, int], at: tuple[int, int], recipe: Any
    ) -> np.ndarray:
        assert recipe.angles == "halftone 108"
        assert 0.7 <= recipe.spacing <= 1
        assert recipe.colour < 1
        assert whole == (176, 300)
        assert at[0] % 16 == at[1] % 16 == 0
        x = crop.permute(1, 2, 0).numpy()
        size = (x.shape[1] // 4, x.shape[0] // 4)
        return cv2.resize(x, size, interpolation=cv2.INTER_AREA)

    random.seed(0)
    flips = set()
    for _ in range(24):
        batch = torch.utils.data.default_collate([dataset[0], dataset[0]])
        model = SimpleNamespace(
            lq=batch["lq"].float(),
            photoshop_halftone=shrink,
            opt=SimpleNamespace(
                train=SimpleNamespace(
                    line_halftone_fine_prob=1, line_halftone_grey_prob=1
                )
            ),
        )
        SRModel._make_halftones(model, batch["halftone_hr"], batch["halftone_place"])  # type: ignore # noqa: SLF001
        flips |= {tuple(p[-3:]) for p in batch["halftone_place"].tolist()}
        gt = batch["gt"].float() / (255 if batch["gt"].dtype == torch.uint8 else 1)
        small = torch.nn.functional.avg_pool2d(gt, 2)
        assert (model.lq - small).abs().mean() < 0.02
    assert len(flips) == 8


def test_halftones_need_the_profile() -> None:
    model = SimpleNamespace(lq=torch.zeros(1, 3, 8, 8), photoshop_halftone=None)
    place = torch.ones(1, 12, dtype=torch.long)
    with pytest.raises(ValueError, match="line_halftone_profile"):
        SRModel._make_halftones(model, torch.zeros(1, 48), place)  # type: ignore # noqa: SLF001


@pytest.mark.parametrize("spacing", [None, 0.7, 1.0])
@pytest.mark.parametrize("whole", [(3267, 1063), (1080, 1920)])
def test_halftone_crops_match_the_whole_image(
    whole: tuple[int, int], spacing: float | None
) -> None:
    """Also for tall LRs, which are larger than the smallest first resize."""
    halftone = PhotoshopHalftone.__new__(PhotoshopHalftone)
    halftone.device = torch.device("cpu")
    grey = torch.arange(1 << 24, dtype=torch.int32) >> 16
    halftone.table = (255 - grey).byte()[:, None].repeat(1, 4)
    halftone.stamps = _stamps()
    y0, x0, w = 1632 if whole[0] > 3000 else 528, 352, 352
    hr = torch.from_numpy(smooth_image(w * 4, whole[1] * 4)).permute(2, 0, 1)
    recipe = HalftoneRecipe(0.2315, "bicubic", "bicubic_smoother", 0, spacing=spacing)
    wide = halftone.ink(hr, whole, (y0, 0), recipe)
    crop = halftone.ink(hr[..., x0 * 4 : (x0 + w) * 4], whole, (y0, x0), recipe)
    a, b = (x[:, 17:-17] for x in (wide[..., x0 : x0 + w], crop))
    assert torch.equal(a[..., 17:-17], b[..., 17:-17])
