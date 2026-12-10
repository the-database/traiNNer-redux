from dataclasses import replace

import numpy as np
import pytest
from traiNNer.data.video_degradations import (
    DVDDegrader,
    DVDParams,
    composite_roundtrip,
    resample,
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
        composite_chroma_sigma=2.0,
        chroma_blur=1.0,
        chroma_shift=0.7,
        noise_sigma=2.0,
        gop=12,
        q_i=4,
        q_p=5,
        q_b=8,
        x264_crf=24.0,
    )


def _window(deg: DVDDegrader, idxs: range, p: DVDParams) -> list[np.ndarray]:
    return deg.window(
        [("s", i) for i in idxs],
        seed=123,
        lr_size=(W, H),
        load_hr=lambda _k, i: SCENE[i],
        run_end=lambda _k, _i: N,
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


def _bars() -> np.ndarray:
    bars = np.zeros((32, 64, 3), np.float32)
    for k, rgb in enumerate(
        ((0.8, 0.2, 0.2), (0.2, 0.8, 0.3), (0.3, 0.3, 0.8), (0.9, 0.8, 0.2))
    ):
        bars[:, 16 * k : 16 * (k + 1)] = rgb
    return rgb_to_ycbcr601(bars)


@pytest.mark.parametrize("decoder", ["notch", "comb"])
def test_composite_flat_colour_decodes_clean(decoder: str) -> None:
    for rgb in ((0.5, 0.5, 0.5), (0.8, 0.2, 0.2), (0.93, 0.76, 0.66)):
        flat = rgb_to_ycbcr601(np.full((32, 64, 3), rgb, np.float32))
        out = composite_roundtrip(flat, decoder, 2.5, 0.3, 0)
        # no dot pattern, no desaturation, edges included
        np.testing.assert_allclose(out, flat, atol=0.5)


@pytest.mark.parametrize("decoder", ["notch", "comb"])
def test_composite_artefacts_alternate_per_frame(decoder: str) -> None:
    col = _bars()
    a = composite_roundtrip(col, decoder, 2.0, 0.0, 0)
    b = composite_roundtrip(col, decoder, 2.0, 0.0, 1)
    assert np.abs(a - col).max() > 2  # visible artefacts at the transitions
    assert np.abs(a - b)[..., 0].max() > 1  # dot crawl moves frame to frame


@pytest.mark.parametrize("decoder", ["notch", "comb"])
def test_composite_keeps_geometry(decoder: str) -> None:
    # a thin white horizontal line on grey must not move vertically
    img = np.full((32, 64, 3), 0.4, np.float32)
    img[15] = 1.0
    ycc = rgb_to_ycbcr601(img)
    out = composite_roundtrip(ycc, decoder, 2.0, 0.0, 0)
    prof = (out[:, 12:-12, 0] - out[0, 12:-12, 0].mean()).mean(1)
    prof = np.clip(prof, 0, None)
    assert abs((prof * np.arange(32)).sum() / prof.sum() - 15) < 0.05


@pytest.mark.parametrize("name", ["box", "triangle", "cubic", "lanczos"])
def test_resample_is_antialiased(name: str) -> None:
    # stripes far above the LR Nyquist (period 2 HR px, 2.67x down) must vanish
    x = np.arange(768, dtype=np.float32)
    img = np.repeat((0.5 + 0.4 * np.cos(np.pi * x))[None, :, None], 64, 0)
    img = np.repeat(img, 3, 2)
    out = resample(img, (288, 28), name)
    # point sampling leaves ~0.28; box/triangle leak a little, as real area
    # and bilinear downscalers do
    limit = {"box": 0.1, "triangle": 0.03, "cubic": 0.01, "lanczos": 0.01}[name]
    assert out[:, 8:-8].std() < limit
    # and flat stays flat
    flat = resample(np.full((40, 90, 3), 0.3, np.float32), (36, 18), name)
    np.testing.assert_allclose(flat, 0.3, atol=1e-5)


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
        # unclamped like the player's input; overshoots stay modest
        assert -0.3 <= f.min() and f.max() <= 1.3
    # frames differ from each other (fresh noise, motion)
    assert not np.array_equal(out[0], out[1])


def test_seed_changes_output() -> None:
    a = DVDDegrader().window(
        [("s", 0)], 1, (W, H), lambda _k, i: SCENE[i], lambda _k, _i: N
    )
    b = DVDDegrader().window(
        [("s", 0)], 2, (W, H), lambda _k, i: SCENE[i], lambda _k, _i: N
    )
    assert not np.array_equal(a[0], b[0])


@pytest.mark.parametrize("seed", range(20))
def test_sampled_params_run(seed: int) -> None:
    p = sample_dvd_params(seed)
    assert 1 <= p.q_i <= p.q_p < p.q_b <= 28
    out = DVDDegrader().window(
        [("s", i) for i in range(3)],
        seed,
        (W, H),
        lambda _k, i: SCENE[i],
        lambda _k, _i: N,
        params=p,
    )
    assert all(np.isfinite(f).all() for f in out)


def test_odd_size_and_bad_index_raise() -> None:
    with pytest.raises(ValueError, match="even"):
        DVDDegrader().window(
            [("s", 0)], 1, (W + 1, H), lambda _k, i: SCENE[i], lambda _k, _i: N
        )
    with pytest.raises(IndexError):
        DVDDegrader().window(
            [("s", N)], 1, (W, H), lambda _k, i: SCENE[i], lambda _k, _i: N
        )
    with pytest.raises(IndexError):
        DVDDegrader().window(
            [("s", -1)], 1, (W, H), lambda _k, i: SCENE[i], lambda _k, _i: N
        )


def test_returned_frames_do_not_alias_the_cache() -> None:
    deg = DVDDegrader()
    p = _heavy()
    a = _window(deg, range(3), p)
    ref = a[1].copy()
    a[1][:] = 0
    np.testing.assert_array_equal(_window(deg, range(1, 2), p)[0], ref)


@pytest.mark.parametrize("n", [1, 5, 13])
def test_short_scenes_and_tail_gops(n: int) -> None:
    p = _heavy()
    out = DVDDegrader().window(
        [("s", i) for i in range(n)],
        3,
        (W, H),
        lambda _k, i: SCENE[i],
        lambda _k, _i: n,
        params=p,
    )
    assert len(out) == n


def test_quantiser_takes_effect() -> None:
    p = replace(_heavy(), composite="", noise_sigma=0.0, x264_crf=0.0, halo_radius=0.0)
    clean = replace(p, q_i=2, q_p=2, q_b=2)
    coarse = replace(p, q_i=16, q_p=16, q_b=20)
    a = np.stack(_window(DVDDegrader(), range(12), clean))
    b = np.stack(_window(DVDDegrader(), range(12), coarse))
    ref = np.stack(
        _window(DVDDegrader(), range(12), replace(clean, q_i=1, q_p=1, q_b=1))
    )
    assert np.abs(b - ref).mean() > 3 * np.abs(a - ref).mean()


@pytest.mark.parametrize("x264", [0.0, 24.0])
def test_prefix_builds_match_full_gops(x264: float) -> None:
    # windows of every length from a cold cache equal the full-stream build
    p = replace(_heavy(), x264_crf=x264, gop=12)
    full = _window(DVDDegrader(), range(N), p)
    for a in range(14):
        for b in range(a + 1, min(N, a + 9)):
            part = _window(DVDDegrader(), range(a, b), p)
            for i, f in zip(range(a, b), part, strict=True):
                np.testing.assert_array_equal(f, full[i], err_msg=f"{a}-{b} @ {i}")


def test_segments_anchor_gops_and_match_across_splits() -> None:
    p = replace(_heavy(), gop=12)
    deg = DVDDegrader()
    segs = [7] * (N - 7)
    full = deg.window(
        [("s", i) for i in range(7, N)],
        5,
        (W, H),
        lambda _k, i: SCENE[i],
        lambda _k, _i: N,
        segs,
        p,
    )
    part = DVDDegrader().window(
        [("s", i) for i in range(15, 22)],
        5,
        (W, H),
        lambda _k, i: SCENE[i],
        lambda _k, _i: N,
        [7] * 7,
        p,
    )
    for f, g in zip(full[8:15], part, strict=True):
        np.testing.assert_array_equal(f, g)
    # a different segment start is a different encode
    other = DVDDegrader().window(
        [("s", i) for i in range(15, 22)],
        5,
        (W, H),
        lambda _k, i: SCENE[i],
        lambda _k, _i: N,
        [10] * 7,
        p,
    )
    assert any(not np.array_equal(a, b) for a, b in zip(part, other, strict=True))
    with pytest.raises(IndexError):
        DVDDegrader().window(
            [("s", 5)], 5, (W, H), lambda _k, i: SCENE[i], lambda _k, _i: N, [7], p
        )


def test_run_end_caps_gops() -> None:
    # a GOP never reads past the end of its contiguous run
    p = replace(_heavy(), gop=12)
    seen: list[int] = []

    def load(_k: str, i: int) -> np.ndarray:
        seen.append(i)
        return SCENE[i]

    DVDDegrader().window(
        [("s", i) for i in range(10)], 5, (W, H), load, lambda _k, _i: 10, params=p
    )
    assert max(seen) < 10


def test_hold_noise_repeats_across_a_hold() -> None:
    still = [SCENE[0]] * N
    p = replace(
        _heavy(), composite="", x264_crf=0.0, noise_sigma=2.5, q_i=1, q_p=1, q_b=1
    )

    def run(hold: bool) -> list[np.ndarray]:
        return DVDDegrader().window(
            [("s", i) for i in range(4)],
            9,
            (W, H),
            lambda _k, i: still[i],
            lambda _k, _i: N,
            params=replace(p, hold_noise=hold),
            noise_key=lambda _k, _i: 0,
        )

    fresh, held = run(False), run(True)
    assert np.abs(fresh[1] - fresh[2]).mean() > 3 * np.abs(held[1] - held[2]).mean()


def test_aji_matrix_mirrors_edges_like_libaji() -> None:
    from traiNNer.data.video_degradations import _aji_matrix

    m = _aji_matrix(8, 16, 0.25).toarray()
    np.testing.assert_allclose(m.sum(1), 1.0, atol=1e-6)
    # an upsampled ramp near the left edge reflects, it does not flatten
    ramp = np.arange(8, dtype=np.float32)
    out = m @ ramp
    assert out[0] == pytest.approx(0.0, abs=0.06)
    np.testing.assert_allclose(out[4:11], np.arange(16)[4:11] / 2, atol=1e-4)


def test_lr_is_unclamped_on_overshoots() -> None:
    from traiNNer.data.video_degradations import planes_to_rgb

    y = np.full((8, 8), 235, np.uint8)
    u = np.full((4, 4), 128, np.uint8)
    v = np.full((4, 4), 128, np.uint8)
    y[:, 4:] = 250  # super-white, as halos produce
    assert planes_to_rgb(y, u, v).max() > 1.0
