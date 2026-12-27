import math
import os
import random

import cv2
import numpy as np
import pytest
import torch
from traiNNer.data.ijn_degrade import HALFTONE_MARGIN
from traiNNer.ops.photoshop_halftone import (
    ANGLES,
    CELL,
    FILTERS,
    JPEG_TABLES,
    HalftoneRecipe,
    PhotoshopHalftone,
    fade_colour,
    match_average,
)
from traiNNer.ops.photoshop_resize import photoshop_resize, resize_last

# comes with Photoshop, so not in this repository
PROFILE = os.environ.get("JAPAN_COLOR_ICC", "")


def noise(h: int, w: int, seed: int = 0) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 256, (h // 8, w // 8, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize(
    "mode", ["bilinear", "bicubic", "bicubic_smoother", "bicubic_sharper"]
)
@pytest.mark.parametrize("m", [97, 260, 601, 1600])
def test_resizing_a_crop_matches_the_whole(mode: str, m: int) -> None:
    n = 800
    x = torch.from_numpy(noise(16, n)).permute(2, 0, 1).float() / 255
    whole = photoshop_resize(x, (16, m), mode)
    k0, k1 = m // 3, m // 2
    i0, i1 = int(k0 / m * n) - 40, int(k1 / m * n) + 40
    crop = resize_last(x[..., i0:i1], m, mode, n, i0, k0, k1)
    assert torch.equal(crop, whole[..., k0:k1])


def test_match_average_as_opencv() -> None:
    hr, lr = noise(1080, 1920), noise(270, 480, 1)
    cells = (math.ceil(19.2), math.ceil(10.8))

    def box(x: np.ndarray) -> np.ndarray:  # whole px, by their centre
        rows, cols = (
            [
                [j for j in range(n) if k * n / m < j + 0.5 <= (k + 1) * n / m]
                for k in range(m)
            ]
            for n, m in ((x.shape[0], cells[1]), (x.shape[1], cells[0]))
        )
        return np.stack(
            [np.stack([x[r][:, c].mean((0, 1)) / 255 for c in cols]) for r in rows]
        )

    diff = cv2.resize(box(hr) - box(lr), (480, 270), interpolation=cv2.INTER_CUBIC)
    want = np.round((lr / 255 + diff).clip(0, 1) * 255)

    def match(lr: np.ndarray, hr: np.ndarray, at: tuple[int, int]) -> np.ndarray:
        x, y = (torch.from_numpy(np.ascontiguousarray(v)) for v in (lr, hr))
        return match_average(x, y, (270, 480), at).numpy()

    whole = match(lr, hr, (0, 0))
    assert np.abs(whole - want).max() <= 1
    crop = match(lr[48:, 96:336], hr[192:, 384:1344], (48, 96))
    m = HALFTONE_MARGIN
    assert (
        np.abs(crop[m:, m:-m].astype(int) - whole[48 + m :, 96 + m : 336 - m]).max()
        <= 1
    )


def test_recipes_are_the_scripts() -> None:
    random.seed(0)
    recipes = [HalftoneRecipe.random() for _ in range(500)]
    assert len(JPEG_TABLES) == 50
    assert {r.first for r in recipes} == {r.second for r in recipes} == set(FILTERS)
    assert not any(r.first == r.second == "bicubic_sharper" for r in recipes)
    assert 0.23 < min(r.size for r in recipes) < max(r.size for r in recipes) < 1.26
    assert all(r.spacing is None and r.colour == 1 for r in recipes)
    assert recipes[0].enlarged(500, 400) == (8598, 6878)


def test_fine_dots_have_the_same_spacing_at_every_size() -> None:
    random.seed(0)
    recipes = [HalftoneRecipe.random(fine_prob=0.5) for _ in range(500)]
    fine = [r for r in recipes if r.spacing is not None]
    assert 200 < len(fine) < 300
    for r in fine:
        assert r.spacing is not None and 0.7 <= r.spacing <= 1
        for lh, lw in ((270, 480), (3267, 1063)):
            big = r.enlarged(lh, lw)
            assert abs(CELL * lh / big[0] - r.spacing) < 1e-3
            assert abs(CELL * lw / big[1] - r.spacing) < 1e-3


@pytest.mark.skipif(
    not (PROFILE and torch.cuda.is_available()), reason="needs JAPAN_COLOR_ICC and CUDA"
)
@pytest.mark.parametrize("angles", list(ANGLES))
def test_halftone_of_a_crop_matches_the_whole(angles: str) -> None:
    op = PhotoshopHalftone(PROFILE, torch.device("cuda"))
    hr = torch.from_numpy(noise(1080, 1920)).permute(2, 0, 1)
    for size, first, second in (
        (0.3, "bicubic", "bicubic_sharper"),
        (0.62, "bicubic_smoother", "bilinear"),
        (1.2, "bilinear", "bicubic_smoother"),
    ):
        recipe = HalftoneRecipe(size, first, second, 0, angles)
        whole = op.ink(hr, (270, 480), (0, 0), recipe)
        crop = op.ink(hr[:, 128:896, 256:1280], (270, 480), (32, 64), recipe)
        assert whole.shape == (4, 270, 480)
        d = crop[:, 12:-12, 12:-12] - whole[:, 44:212, 76:308]
        assert d.abs().max() * 255 < 2
        assert whole.std() > 0.02


def test_fading_takes_only_the_patterns_colour() -> None:
    rng = np.random.default_rng(0)
    art = np.full((64, 64, 3), (200, 90, 60), np.uint8)
    art[:, 32:] = (60, 120, 190)
    hr = torch.from_numpy(art.repeat(4, 0).repeat(4, 1))
    noise = rng.integers(-20, 21, art.shape)
    lr = torch.from_numpy((art + noise).astype(np.uint8))
    luma = np.array([0.299, 0.587, 0.114])

    def parts(keep: float) -> tuple[np.ndarray, np.ndarray]:
        d = fade_colour(lr, hr, keep).numpy().astype(float) - art
        y = d @ luma
        return y, d - y[..., None]

    assert (fade_colour(lr, hr, 1) == lr).all()
    y0, c0 = noise @ luma, noise - (noise @ luma)[..., None]
    for keep in (0, 0.5):
        y, c = parts(keep)
        assert np.abs(y - y0).max() < 1
        assert abs(c.std() / c0.std() - keep) < 0.12
