from dataclasses import replace

import numpy as np
import pytest
from traiNNer.data.video_degradations import (
    DVDDegrader,
    DVDParams,
    composite_roundtrip,
    rgb_to_ycbcr601,
    sample_dvd_params,
    subsample_420_left,
    upsample_420_left,
    ycbcr601_to_rgb,
)

H, W = 64, 96  # LR size
N = 30  # scene length


def _scene() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0 : H * 2, 0 : W * 2].astype(np.float32)
    frames = []
    for t in range(N):
        img = np.stack(
            (
                0.5 + 0.4 * np.sin((xx + 2 * t) / 7),
                0.5 + 0.4 * np.cos((yy - t) / 5),
                0.5 + 0.3 * np.sin((xx + yy + 3 * t) / 9),
            ),
            -1,
        )
        img += rng.normal(0, 0.02, img.shape)
        frames.append(np.clip(img, 0, 1).astype(np.float32))
    return frames


SCENE = _scene()


def _heavy(seed: int = 7) -> DVDParams:
    # every stage on, so the determinism checks cover all of them
    return replace(
        sample_dvd_params(seed, clean_prob=0.0),
        pre_blur=1.0,
        halo_radius=2.0,
        halo_amount=0.5,
        composite="notch",
        chroma_blur=1.0,
        chroma_shift=0.7,
        noise_sigma=2.0,
        gop=12,
        q_lo=4,
        q_hi=9,
        x264_crf=24.0,
    )


def _window(deg: DVDDegrader, idxs: range, p: DVDParams) -> list[np.ndarray]:
    return deg.window(
        [("s", i) for i in idxs],
        seed=123,
        lr_size=(W, H),
        load_hr=lambda _k, i: SCENE[i],
        scene_len=lambda _k: N,
        params=p,
    )


def test_ycbcr_roundtrip() -> None:
    rng = np.random.default_rng(1)
    rgb = rng.random((8, 8, 3)).astype(np.float32)
    np.testing.assert_allclose(ycbcr601_to_rgb(rgb_to_ycbcr601(rgb)), rgb, atol=1e-5)


def test_420_preserves_flat_chroma() -> None:
    c = np.full((10, 14), 77.0, np.float32)
    sub = subsample_420_left(c)
    assert sub.shape == (5, 7)
    np.testing.assert_allclose(upsample_420_left(sub, 10, 14), c, atol=1e-4)


def test_composite_grey_has_no_chroma_and_colour_alternates() -> None:
    grey = rgb_to_ycbcr601(np.full((16, 32, 3), 0.5, np.float32))
    out = composite_roundtrip(grey, "notch", 1.0, 0.0, 0)
    np.testing.assert_allclose(out, grey, atol=0.5)
    # saturated vertical colour bars: cross-colour on their edges, dot crawl
    bars = np.zeros((16, 32, 3), np.float32)
    bars[:, 0:8] = (1, 0, 0)
    bars[:, 8:16] = (0, 1, 0)
    bars[:, 16:24] = (0, 0, 1)
    bars[:, 24:32] = (1, 1, 0)
    col = rgb_to_ycbcr601(bars)
    a = composite_roundtrip(col.copy(), "notch", 1.0, 0.0, 0)
    b = composite_roundtrip(col.copy(), "notch", 1.0, 0.0, 1)
    assert not np.allclose(a, b)  # dot crawl / cross-colour flips per frame


def test_window_is_independent_of_how_the_stream_is_split() -> None:
    p = _heavy()
    full = _window(DVDDegrader(), range(N), p)
    # fresh degrader, windows that start mid-GOP and straddle GOP boundaries
    parts = _window(DVDDegrader(), range(5, 21), p) + _window(
        DVDDegrader(cache_gops=1), range(21, 30), p
    )
    for a, b in zip(full[5:], parts, strict=True):
        np.testing.assert_array_equal(a, b)


def test_window_output_shape_range_and_degradation() -> None:
    p = _heavy()
    out = _window(DVDDegrader(), range(8), p)
    assert len(out) == 8
    for f in out:
        assert f.shape == (H, W, 3) and f.dtype == np.float32
        assert 0.0 <= f.min() and f.max() <= 1.0
    # frames differ from each other (fresh noise, motion)
    assert not np.array_equal(out[0], out[1])


def test_seed_changes_output() -> None:
    a = DVDDegrader().window(
        [("s", 0)], 1, (W, H), lambda _k, i: SCENE[i], lambda _k: N
    )
    b = DVDDegrader().window(
        [("s", 0)], 2, (W, H), lambda _k, i: SCENE[i], lambda _k: N
    )
    assert not np.array_equal(a[0], b[0])


@pytest.mark.parametrize("seed", range(20))
def test_sampled_params_run(seed: int) -> None:
    p = sample_dvd_params(seed)
    assert 1 <= p.q_lo <= p.q_hi <= 16
    out = DVDDegrader().window(
        [("s", i) for i in range(3)],
        seed,
        (W, H),
        lambda _k, i: SCENE[i],
        lambda _k: N,
        p,
    )
    assert all(np.isfinite(f).all() for f in out)
