import random
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from traiNNer.data.content_augment import (
    PATTERN_BG,
    ContentAug,
    ContentAugProbs,
    PatternSquare,
    apply_content_aug,
    apply_content_aug_lr_only,
    render_pattern,
    sample_content_aug,
    sample_pattern,
    seeded_rng,
    to_unit_float,
)
from traiNNer.data.film_grain import (
    RESOLVE_SIZES,
    GrainParams,
    grain_field,
    sample_grain_params,
)
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.stateful_video_sampler import StatefulVideoBatchSampler
from traiNNer.utils.redux_options import DatasetOptions


def _image(h: int = 96, w: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack(
        (
            0.5 + 0.4 * np.sin(xx / 9.0),
            0.5 + 0.4 * np.cos(yy / 7.0),
            0.5 + 0.3 * np.sin((xx + yy) / 13.0),
        ),
        -1,
    ).astype(np.float32)


def _down(x: np.ndarray, s: int = 2) -> np.ndarray:
    return cv2.resize(
        x, (x.shape[1] // s, x.shape[0] // s), interpolation=cv2.INTER_AREA
    )


GRAIN = GrainParams(
    sigma=1.0, amount=8.0, chroma=0.05, shadow=0.25, knee=0.5, highlight=0.85
)
ALL = ContentAug(
    invert=True,
    flat_color=(0.2, 0.4, 0.6),
    flat_alpha=0.3,
    pattern=(PatternSquare(1920.0, 1080.0, 100.0, 30.0, 8.0, 1.1),),
    pattern_alpha=0.25,
    grain=GRAIN,
)


@pytest.mark.parametrize(
    "aug",
    [
        ContentAug(invert=True),
        ContentAug(flat_color=(0.9, 0.1, 0.3), flat_alpha=0.5),
        ContentAug(pattern=ALL.pattern, pattern_alpha=0.5),
        ContentAug(grain=GRAIN),
        ALL,
    ],
)
def test_lr_matches_area_down_of_augmented_hr(aug: ContentAug) -> None:
    hr = _image()
    hr_a, lr_a = apply_content_aug(aug, hr, _down(hr), seeded_rng("t", 1))
    assert lr_a is not None and hr_a.dtype == np.float32
    assert hr_a.min() >= 0.0 and hr_a.max() <= 1.0
    # linear ops: the LR is what downscaling the augmented HR gives
    # (up to clipping of grain at the range ends)
    assert np.abs(lr_a - _down(hr_a)).mean() < 2e-3
    assert np.abs(hr_a - hr).mean() > 1e-3


def test_flat_color_is_exact_normal_blend() -> None:
    hr = _image()
    k = np.array([0.9, 0.1, 0.3], np.float32)
    out, _ = apply_content_aug(ContentAug(flat_color=tuple(k), flat_alpha=0.25), hr)
    np.testing.assert_allclose(out, 0.75 * hr + 0.25 * k, atol=1e-6)


def test_pattern_layout_period_and_background() -> None:
    # crop at the canvas centre (default offset); square spans px 32-96
    sq = PatternSquare(1920.0, 1080.0, 64.0, 90.0, 8.0, 0.0)  # horizontal lines
    p = render_pattern((sq,), 128, 128)
    assert p[0, 0] == pytest.approx(PATTERN_BG)  # outside the square
    col = p[48:80, 64]
    assert np.all(np.isclose(col, 0.0) | np.isclose(col, PATTERN_BG))
    # 4 px on, 4 px off
    np.testing.assert_allclose(col[:-8], col[8:], atol=1e-6)
    assert (col < 0.5).mean() == pytest.approx(0.5)
    # softened and rotated gratings stay in range with intermediate values
    soft = render_pattern(
        (PatternSquare(1920.0, 1080.0, 86.0, 45.0, 8.0, 1.1),), 96, 96
    )
    mid = soft[30:66, 30:66]
    assert 0.0 <= soft.min() and soft.max() <= PATTERN_BG + 1e-6
    assert ((mid > 0.15) & (mid < 0.85)).mean() > 0.3
    # size_scale halves the period (and the square: px 48-80)
    half = render_pattern((sq,), 128, 128, size_scale=0.5)[48:80, 64]
    np.testing.assert_allclose(half[:-4], half[4:], atol=1e-6)


def test_pattern_layout_like_offline_canvas() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        sq = sample_pattern(rng)
        # full 4K frame: a grid of squares over about half the canvas
        full = render_pattern(sq, 960, 540, size_scale=0.25)
        cover = (np.abs(full - PATTERN_BG) > 1e-4).mean()
        assert 4 <= len(sq) <= 18
        assert 0.12 < cover < 0.85
        # a crop is the matching window of the full frame (offset 0.25, 0.5
        # puts it at px 224, 238); edges differ only by blur border handling
        win = render_pattern(sq, 64, 64, 0.25, (0.25, 0.5))
        ref = full[238:302, 224:288]
        assert np.abs(win - ref)[8:-8, 8:-8].max() < 0.02


@pytest.mark.parametrize("sigma", RESOLVE_SIZES)
def test_grain_midtone_std_and_texture(sigma: float) -> None:
    rgb = np.full((256, 256, 3), 0.6, np.float32)
    p = GrainParams(sigma, 10.0, 0.05, 0.25, 0.5, 0.85, per_channel=False)
    g = grain_field(rgb, p, np.random.default_rng(0))
    luma = g @ np.array([0.299, 0.587, 0.114], np.float32)
    assert luma.std() * 255 == pytest.approx(10.0, rel=0.12)
    assert abs(luma.mean()) * 255 < 0.5
    # bigger sizes are smoother: neighbour correlation rises with sigma
    corr = np.corrcoef(luma[:, :-1].ravel(), luma[:, 1:].ravel())[0, 1]
    expected = np.exp(-1 / (4 * sigma * sigma)) if sigma > 0.15 else 0.0
    assert corr == pytest.approx(expected, abs=0.08)


def test_grain_response_is_weaker_in_shadows_and_highlights() -> None:
    p = GrainParams(1.0, 10.0, 0.0, 0.25, 0.5, 0.85, per_channel=False)
    std = {}
    for v in (0.03, 0.6, 1.0):
        rgb = np.full((128, 128, 3), v, np.float32)
        std[v] = grain_field(rgb, p, np.random.default_rng(1)).std()
    assert std[0.03] < 0.4 * std[0.6]
    assert std[1.0] == pytest.approx(0.85 * std[0.6], rel=0.05)


def test_grain_is_deterministic_per_seed() -> None:
    hr = _image()
    a, _ = apply_content_aug(ContentAug(grain=GRAIN), hr, None, seeded_rng("g", 3))
    b, _ = apply_content_aug(ContentAug(grain=GRAIN), hr, None, seeded_rng("g", 3))
    c, _ = apply_content_aug(ContentAug(grain=GRAIN), hr, None, seeded_rng("g", 4))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_samplers_cover_ranges() -> None:
    rng = np.random.default_rng(0)
    ps = [sample_grain_params(rng) for _ in range(2000)]
    sig = np.array([p.sigma for p in ps])
    amt = np.array([p.amount for p in ps])
    assert sig.min() >= 0.2 and sig.max() <= 2.2
    assert sig.min() < 0.3 and sig.max() > 1.8
    assert amt.min() >= 0.8 and amt.max() <= 15.0
    assert amt.min() < 1.0
    assert sample_grain_params(rng, 0.5).sigma <= 1.1
    probs = ContentAugProbs(invert=0.5, flat_color=0.5, pattern=0.5, grain=0.5)
    augs = [sample_content_aug(rng, probs) for _ in range(400)]
    for name in ("invert", "flat_color", "pattern", "grain"):
        share = np.mean([bool(getattr(a, name)) for a in augs])
        assert 0.4 < share < 0.6
    assert not sample_content_aug(rng, ContentAugProbs()).active


def test_lr_only_frames_match_paired_frames() -> None:
    hr = _image()
    lr = _down(hr)
    aug = ContentAug(
        flat_color=(0.1, 0.2, 0.3),
        flat_alpha=0.4,
        pattern=ALL.pattern,
        pattern_alpha=0.3,
    )
    _, lr_pair = apply_content_aug(aug, hr, lr)
    lr_only = apply_content_aug_lr_only(aug, lr, 2)
    np.testing.assert_allclose(lr_only, lr_pair, atol=1e-5)


def test_to_unit_float() -> None:
    assert to_unit_float(np.full((2, 2, 3), 255, np.uint8)).max() == 1.0
    assert to_unit_float(np.full((2, 2, 4), 65535, np.uint16)).shape == (2, 2, 3)


# ---------------------------------------------------------------- datasets


def _save(path: Path, img: np.ndarray) -> None:
    Image.fromarray((img * 255).round().astype(np.uint8)).save(path)


_AUG = {
    "grain_prob": 1.0,
    "flat_color_overlay_prob": 0.5,
    "pattern_overlay_prob": 0.5,
    "invert_prob": 0.5,
}


def test_paired_image_dataset_augments(tmp_path: Path) -> None:
    (tmp_path / "hr").mkdir()
    (tmp_path / "lr").mkdir()
    hr = _image(128, 128)
    _save(tmp_path / "hr" / "a.png", hr)
    _save(tmp_path / "lr" / "a.png", _down(hr))
    base = {
        "name": "p",
        "type": "PairedImageDataset",
        "phase": "train",
        "scale": 2,
        "dataroot_gt": [str(tmp_path / "hr")],
        "dataroot_lq": [str(tmp_path / "lr")],
        "gt_size": 64,
        "use_hflip": False,
        "use_rot": False,
    }
    plain = PairedImageDataset(DatasetOptions(**base))
    ds = PairedImageDataset(DatasetOptions(**base, **_AUG))
    grain_only = PairedImageDataset(DatasetOptions(**base, grain_prob=1.0))
    random.seed(0)
    s = ds[0]
    assert s["gt"].shape == (3, 64, 64) and s["lq"].shape == (3, 32, 32)
    assert s["gt"].dtype == torch.float32
    # pairs stay consistent under augmentation
    down = torch.nn.functional.avg_pool2d(s["gt"][None], 2)[0]
    assert (s["lq"] - down).abs().mean() < 0.02
    # same crop with and without grain: grain adds fine detail
    random.seed(1)
    p = plain[0]
    random.seed(1)
    g = grain_only[0]
    assert 0 < (g["gt"] - p["gt"]).abs().mean() < 0.05  # same crop, plus grain
    s = g
    hf = s["gt"][:, :, 1:] - s["gt"][:, :, :-1]
    hfp = p["gt"][:, :, 1:] - p["gt"][:, :, :-1]
    assert hf.std() > hfp.std()


def _video_root(tmp_path: Path) -> Path:
    root = tmp_path / "hr"
    root.mkdir()
    for f in range(30):  # static scene: every frame can be held
        _save(root / f"s00_{f:04d}.png", _image(128, 192))
    return root


def _dvd_opt(root: Path, **kw: object) -> DatasetOptions:
    base: dict = {
        "name": "dvd",
        "type": "PairedVideoDataset",
        "phase": "train",
        "scale": 2,
        "dataroot_gt": [str(root)],
        "clip_size": 1,
        "temporal_window": 6,
        "gt_size": 64,
        "use_hflip": False,
        "use_rot": False,
        "recurrent_lq_degradation": "dvd",
        "recurrent_dvd_clean_prob": 0.0,
    }
    base.update(kw)
    return DatasetOptions(**base)


def test_dvd_stream_grain_is_per_frame_held_and_deterministic(tmp_path: Path) -> None:
    root = _video_root(tmp_path)
    ds = PairedVideoDataset(_dvd_opt(root, **_AUG))
    ds2 = PairedVideoDataset(_dvd_opt(root, **_AUG))
    sampler = StatefulVideoBatchSampler(
        scenes=ds.frames,
        batch_size=1,
        window_len=6,
        reset_prob=0.0,
        cut_prob=0.0,
        held_skip_prob=0.5,
        long_span_prob=1.0,
        batches_per_epoch=6,
        seed=0,
        held_proxy_scale=2,
    )
    saw_fresh = saw_held = False
    for b in sampler:
        sp = b[0]
        s, s2 = ds[sp], ds2[sp]
        assert torch.equal(s["gt"], s2["gt"]) and torch.equal(s["lq"], s2["lq"])
        gt = s["gt"]
        for k in range(1, 6):
            same = torch.equal(gt[k], gt[k - 1])
            if sp.skip_steps[k]:
                # a proxy hold repeats the frame, grain included
                assert same
                saw_held = True
            else:
                saw_fresh |= not same
    assert saw_fresh and saw_held


def test_disk_stream_grain_held_on_skips(tmp_path: Path) -> None:
    root = _video_root(tmp_path)
    lr = tmp_path / "lr"
    lr.mkdir()
    for f in range(30):
        _save(lr / f"s00_{f:04d}.png", _down(_image(128, 192)))
    opt = DatasetOptions(
        name="v",
        type="PairedVideoDataset",
        phase="train",
        scale=2,
        dataroot_gt=[str(root)],
        dataroot_lq=[str(lr)],
        clip_size=1,
        temporal_window=6,
        gt_size=64,
        use_hflip=False,
        use_rot=False,
        grain_prob=1.0,
    )
    ds = PairedVideoDataset(opt)
    sampler = StatefulVideoBatchSampler(
        scenes=ds.frames,
        batch_size=1,
        window_len=6,
        reset_prob=0.0,
        cut_prob=0.0,
        held_skip_prob=0.5,
        long_span_prob=1.0,
        batches_per_epoch=4,
        seed=1,
    )
    for b in sampler:
        sp = b[0]
        s = ds[sp]
        down = torch.nn.functional.avg_pool2d(s["gt"], 2)
        assert (s["lq"] - down).abs().mean() < 0.02
        for k in range(1, 6):
            assert torch.equal(s["gt"][k], s["gt"][k - 1]) == bool(sp.skip_steps[k])
