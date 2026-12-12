from dataclasses import replace

import numpy as np
import pytest
from traiNNer.data.video_degradations import (
    DVDDegrader,
    DVDParams,
    composite_roundtrip,
    line_wobble,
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


def _wobble_params(**kw: float) -> DVDParams:
    p = replace(
        sample_dvd_params(3, clean_prob=0.0),
        wobble_gain=1.5,
        wobble_cell=12.0,
        wobble_grid=2,
        wobble_lo=20.0,
        wobble_hi=60.0,
        wobble_seed=5.0,
    )
    return replace(p, **kw)


def _ink_frame() -> np.ndarray:
    """Soft shading plus one-pixel dark lines: only the lines should move."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = 0.6 + 0.2 * np.sin(xx / 15.0) * np.cos(yy / 11.0)
    img[20, 10:80] = 0.05
    img[10:55, 60] = 0.05
    return np.repeat(img[..., None], 3, -1).astype(np.float32)


def test_line_wobble_moves_only_thin_strokes() -> None:
    img = _ink_frame()
    out = line_wobble(img, (1.0, 13.37, 7.21), _wobble_params())
    d = np.abs(out - img)[..., 0]
    near = np.zeros_like(d, bool)
    near[16:25, :] = True
    near[:, 56:65] = True
    assert d[near].max() > 0.05  # the lines move
    assert d[~near].max() < 2e-3  # the shading does not


def test_line_wobble_follows_the_camera_not_the_frame() -> None:
    """Same art placement -> same output (a still picture holds still); a
    sub-pixel camera move re-rolls the snap errors, so the lines wobble."""
    img, p = _ink_frame(), _wobble_params()
    a = line_wobble(img, (1.0, 13.37, 7.21), p)
    np.testing.assert_array_equal(a, line_wobble(img.copy(), (1.0, 13.37, 7.21), p))
    b = line_wobble(img, (1.0, 13.37 + 0.31, 7.21 + 0.17), p)
    assert np.abs(a - b).max() > 0.02


def test_line_wobble_shift_is_bounded() -> None:
    """A snap error is at most half a grid step, times the gain: a line moves
    by a fraction of a pixel, so nothing is displaced by a whole pixel."""
    img, p = _ink_frame(), _wobble_params(wobble_gain=1.0, wobble_grid=2)
    for b in np.linspace(0.0, 3.0, 7):
        out = line_wobble(img, (1.0, 13.37 + b, 7.21), p)
        assert np.isfinite(out).all()
        # a one-pixel line shifted by <= 0.25 px keeps most of its depth
        assert out[20, 20:70, 0].min() < 0.3


def test_line_wobble_param_draws_leave_other_params_alone() -> None:
    for seed in range(50):
        base = sample_dvd_params(seed, 0.1, 0.25)
        on = sample_dvd_params(seed, 0.1, 0.25, line_wobble_prob=1.0)
        if base.clean:
            assert on == base
            continue
        assert on.wobble_gain > 0
        assert (
            replace(
                on,
                wobble_gain=0.0,
                wobble_cell=base.wobble_cell,
                wobble_grid=base.wobble_grid,
                wobble_lo=base.wobble_lo,
                wobble_hi=base.wobble_hi,
                wobble_seed=base.wobble_seed,
            )
            == base
        )


def test_window_wobbles_only_with_an_art_map() -> None:
    p = _wobble_params()
    hr = [resample(_ink_frame(), (W * 2, H * 2), "cubic")] * N

    def load_hr(_k: str, i: int) -> np.ndarray:
        return hr[i]

    def run_end(_k: str, _i: int) -> int:
        return N

    steps = [("s", i) for i in range(6)]
    plain = DVDDegrader().window(steps, 1, (W, H), load_hr, run_end, params=p)
    none = DVDDegrader().window(
        steps, 1, (W, H), load_hr, run_end, params=p, art_map=lambda _k, _i: None
    )
    for a, b in zip(plain, none, strict=True):
        np.testing.assert_array_equal(a, b)
    moving = DVDDegrader().window(
        steps, 1, (W, H), load_hr, run_end, params=p,
        art_map=lambda _k, i: (1.0, 3.0 + 0.37 * i, 2.0),
    )  # fmt: skip
    assert max(np.abs(a - b).max() for a, b in zip(plain, moving, strict=True)) > 0.02


def test_line_wobble_everywhere_moves_shading_too() -> None:
    img = _ink_frame()
    out = line_wobble(img, (1.0, 13.37, 7.21), _wobble_params(wobble_lines_only=False))
    d = np.abs(out - img)[..., 0]
    assert d[30:50, 20:50].max() > 2e-3  # shading away from the lines moves


@pytest.mark.parametrize("fc", [0.26, 0.33, 0.4])
def test_lowpass_keeps_the_passband_and_cuts_above(fc: float) -> None:
    from traiNNer.data.video_degradations import _lowpass_kernel

    k = _lowpass_kernel(fc).astype(np.float64)
    n = np.arange(len(k)) - len(k) // 2
    resp = lambda f: abs((k * np.exp(-2j * np.pi * f * n)).sum())  # noqa: E731
    assert k.sum() == pytest.approx(1.0, abs=1e-5)
    assert resp(0.6 * fc) == pytest.approx(1.0, abs=0.03)
    assert resp(min(0.5, fc + 0.12)) < 0.05


def test_horizontal_lowpass_leaves_vertical_detail() -> None:
    from traiNNer.data.video_degradations import master_frame, planes_to_rgb

    yy, xx = np.mgrid[0 : H * 2, 0 : W * 2].astype(np.float32)
    stripes_v = np.repeat((0.5 + 0.4 * np.sin(yy * 2 * np.pi * 0.2))[..., None], 3, -1)
    stripes_h = np.repeat((0.5 + 0.4 * np.sin(xx * 2 * np.pi * 0.2))[..., None], 3, -1)
    p = replace(_heavy(), composite="", halo_radius=0.0, noise_sigma=0.0, pre_blur=0.0,
                soft_x=0.0, down_filter="lanczos")  # fmt: skip

    def amp(img: np.ndarray, lp: float) -> float:
        y = planes_to_rgb(
            *master_frame(img, (W, H), replace(p, lowpass_x=lp), 0, "s", 0)
        )
        return float(y[8:-8, 8:-8, 0].std())

    # 0.4 cycles/LR px: kept vertically, removed horizontally by a 0.28 cutoff
    assert amp(stripes_v, 0.28) == pytest.approx(amp(stripes_v, 0.0), rel=0.02)
    assert amp(stripes_h, 0.28) < 0.2 * amp(stripes_h, 0.0)
