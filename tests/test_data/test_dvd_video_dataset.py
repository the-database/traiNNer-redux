from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.stateful_video_sampler import StatefulVideoBatchSampler
from traiNNer.utils.redux_options import DatasetOptions

HR_W, HR_H = 192, 128


def _make_hr(root: Path, scene: str, n: int, moving: bool) -> None:
    yy, xx = np.mgrid[0:HR_H, 0:HR_W]
    for f in range(n):
        dx = 3 * f if moving else 0
        img = np.stack(
            (
                128 + 90 * np.sin((xx + dx) / 9.0),
                128 + 90 * np.cos(yy / 7.0),
                128 + 60 * np.sin((xx + yy + dx) / 13.0),
            ),
            -1,
        )
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(
            root / f"{scene}_{f:04d}.png"
        )


def _opt(root: Path, **kw: object) -> DatasetOptions:
    base: dict = {
        "name": "dvd",
        "type": "PairedVideoDataset",
        "phase": "train",
        "scale": 2,
        "dataroot_gt": [str(root)],
        "clip_size": 1,
        "temporal_window": 6,
        "gt_size": 64,
        "use_hflip": True,
        "use_rot": False,
        "recurrent_lq_degradation": "dvd",
        "recurrent_dvd_clean_prob": 0.0,
    }
    base.update(kw)
    return DatasetOptions(**base)


def _sampler(ds: PairedVideoDataset, **kw: object) -> StatefulVideoBatchSampler:
    args: dict = {
        "scenes": ds.frames,
        "batch_size": 2,
        "window_len": 6,
        "reset_prob": 0.0,
        "cut_prob": 0.0,
        "held_skip_prob": 1.0,
        "long_span_prob": 1.0,
        "batches_per_epoch": 5,
        "seed": 0,
        "held_proxy_scale": 2,
    }
    args.update(kw)
    return StatefulVideoBatchSampler(**args)


@pytest.fixture
def hr_root(tmp_path: Path) -> Path:
    root = tmp_path / "hr"
    root.mkdir()
    _make_hr(root, "s00", 30, moving=True)
    _make_hr(root, "s01", 30, moving=False)
    return root


def test_hr_only_stream_shapes_alignment_and_determinism(hr_root: Path) -> None:
    ds = PairedVideoDataset(_opt(hr_root))
    assert set(ds.frames) == {f"{hr_root}_s00", f"{hr_root}_s01"}
    batches = list(_sampler(ds))
    spec = batches[0][0]
    assert len(spec.seg_starts) == 6
    s = ds[spec]
    assert s["lq"].shape == (6, 3, 32, 32) and s["gt"].shape == (6, 3, 64, 64)
    assert s["lq"].dtype == torch.float32
    # LR is a degraded downscale of the GT crop: aligned, not identical
    down = torch.nn.functional.avg_pool2d(s["gt"], 2)
    err = (s["lq"] - down).abs().mean().item()
    assert 0.0 < err < 0.08
    shifted = (s["lq"][..., :, 2:] - down[..., :, :-2]).abs().mean().item()
    assert err < shifted
    # a fresh dataset instance (another worker) rebuilds every window exactly
    ds2 = PairedVideoDataset(_opt(hr_root))
    for b in batches[1:3]:
        for sp in b:
            a, c = ds[sp], ds2[sp]
            assert torch.equal(a["lq"], c["lq"]) and torch.equal(a["gt"], c["gt"])


def test_static_scene_keeps_cross_window_holds(hr_root: Path) -> None:
    ds = PairedVideoDataset(_opt(hr_root))
    cross = vetoed = False
    for seed in range(4):
        sampler = _sampler(ds, batch_size=1, batches_per_epoch=6, seed=seed)
        sampler.scene_keys = [k for k in sampler.scene_keys if k.endswith("s01")]
        for b in sampler:
            sp = b[0]
            kept = ds[sp]["skip_mask"].tolist()
            # the veto only ever removes proxy skips
            assert all(p or not k for p, k in zip(sp.skip_steps, kept, strict=True))
            cross |= sp.skip_steps[0] and kept[0]
            vetoed |= any(p and not k for p, k in zip(sp.skip_steps, kept, strict=True))
    # streams without per-frame changes keep holds, across window boundaries
    # too; streams with fresh noise or composite dot crawl lose them
    assert cross and vetoed


def test_moving_scene_never_skips(hr_root: Path) -> None:
    ds = PairedVideoDataset(_opt(hr_root))
    sampler = _sampler(ds, batch_size=1)
    sampler.scene_keys = [k for k in sampler.scene_keys if k.endswith("s00")]
    for b in sampler:
        assert not ds[b[0]]["skip_mask"].any()


def test_requires_train_phase(hr_root: Path) -> None:
    with pytest.raises(ValueError):
        PairedVideoDataset(_opt(hr_root, phase="val"))


def test_index_access_single_frame_pairs(hr_root: Path) -> None:
    ds = PairedVideoDataset(_opt(hr_root, temporal_window=1))
    assert len(ds) == 60
    for idx in (0, 17, 29, 45):
        s = ds[idx]
        # plain image pairs, as single-frame archs take them
        assert s["lq"].shape == (3, 32, 32) and s["gt"].shape == (3, 64, 64)
        down = torch.nn.functional.avg_pool2d(s["gt"][None], 2)[0]
        err = (s["lq"] - down).abs().mean().item()
        assert 0.0 < err < 0.08
        shifted = (s["lq"][:, :, 2:] - down[:, :, :-2]).abs().mean().item()
        assert err < shifted


def test_index_access_windows(hr_root: Path) -> None:
    ds = PairedVideoDataset(_opt(hr_root, clip_size=3, temporal_window=2))
    s = ds[29]  # last frame of a scene: the window is moved inside it
    assert s["lq"].shape == (4, 3, 32, 32) and s["gt"].shape == (2, 3, 64, 64)


def test_line_wobble_is_opt_in_and_only_touches_the_lr(tmp_path: Path) -> None:
    root = tmp_path / "ink"
    root.mkdir()
    yy, xx = np.mgrid[0:HR_H, 0:HR_W]
    img = 150 + 40 * np.sin(xx / 23.0)
    img[(yy % 16) < 2] = 20  # thin dark lines over soft shading
    img[:, (xx[0] % 22) < 2] = 20
    for f in range(30):
        Image.fromarray(np.repeat(img[..., None], 3, -1).astype(np.uint8)).save(
            root / f"s00_{f:04d}.png"
        )
    cam = {"recurrent_camera_prob": 1.0, "recurrent_camera_still_prob": 1.0}
    off = PairedVideoDataset(_opt(root, **cam))
    on = PairedVideoDataset(_opt(root, **cam, recurrent_dvd_line_wobble_prob=1.0))
    on2 = PairedVideoDataset(_opt(root, **cam, recurrent_dvd_line_wobble_prob=1.0))
    moved = 0.0
    for b in list(_sampler(off))[:3]:
        for sp in b:
            a, c, c2 = off[sp], on[sp], on2[sp]
            assert torch.equal(a["gt"], c["gt"])  # the target stays still
            assert torch.equal(c["lq"], c2["lq"])  # deterministic per spec
            moved = max(moved, (a["lq"] - c["lq"]).abs().max().item())
    assert moved > 0.02
