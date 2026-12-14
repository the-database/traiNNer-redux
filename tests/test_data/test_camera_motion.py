import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from traiNNer.archs.rvsr_arch import camera_flow_loss, warp_frame
from traiNNer.data.camera_motion import (
    CameraOptions,
    CameraPath,
    hflip_flow,
    sample_camera,
)
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.stateful_video_sampler import StatefulVideoBatchSampler
from traiNNer.utils.redux_options import DatasetOptions


def _smooth_image(w: int, h: int, seed: int = 0, fmax: float = 0.12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        for _ in range(6):
            fx, fy = rng.uniform(-fmax, fmax, 2)
            img[..., c] += np.sin(fx * xx + fy * yy + rng.uniform(0, 6.3))
    return (img / 12 + 0.5).astype(np.float32)


def _exact_flow(cam: torch.Tensor, h: int, w: int) -> torch.Tensor:
    r, tx, ty = (float(v) for v in cam)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.stack(((r - 1) * xx + tx, (r - 1) * yy + ty))[None].float()


def _warp_errors(
    prev: torch.Tensor, cur: torch.Tensor, flow: torch.Tensor
) -> tuple[float, float]:
    """(warped, unwarped) mean error, away from the borders."""
    warped = warp_frame(prev[None], flow)[0]
    b = 6
    inner = (slice(None), slice(b, -b), slice(b, -b))
    return (
        (warped - cur)[inner].abs().mean().item(),
        (prev - cur)[inner].abs().mean().item(),
    )


@pytest.mark.parametrize(
    ("vx", "vy", "vlz"),
    [(2.7, 0.0, 0.0), (-1.3, 0.8, 0.0), (0.4, -0.2, 0.012), (0.0, 0.0, -0.01)],
)
def test_backward_flow_matches_render(vx: float, vy: float, vlz: float) -> None:
    src = _smooth_image(640, 480)
    scale, m, out = 2, 8, (160, 128)
    cam = CameraPath(
        640, 480, *out, True, 0, 300.0, 250.0, vx, vy, 0.2, vlz, math.log(1.3)
    )
    lr = [
        F.avg_pool2d(
            torch.from_numpy(cam.render(src, i)).permute(2, 0, 1)[None], scale
        )[0, :, m:-m, m:-m]
        for i in (10, 11)
    ]
    r, tx, ty = cam.backward_flow(11, 10, scale, m)
    flow = _exact_flow(torch.tensor((r, tx, ty)), *lr[0].shape[-2:])
    warped, unwarped = _warp_errors(lr[0], lr[1], flow)
    assert warped < 0.004, (warped, unwarped)
    assert warped < unwarped / 5


@pytest.mark.parametrize("vlz", [0.0, 0.012])
def test_hflip_flow_matches_flipped_render(vlz: float) -> None:
    src = _smooth_image(640, 480, fmax=0.3)
    scale, m = 2, 8
    cam = CameraPath(
        640, 480, 160, 128, True, 0, 300.0, 250.0, 2.3, 0.4, 0.2, vlz, math.log(1.3)
    )
    lr = [
        F.avg_pool2d(
            torch.from_numpy(cam.render(src, i)).permute(2, 0, 1)[None], scale
        )[0, :, m:-m, m:-m].flip(-1)
        for i in (10, 11)
    ]
    r, tx, ty = cam.backward_flow(11, 10, scale, m)
    w = lr[0].shape[-1]
    flow = _exact_flow(torch.tensor((r, hflip_flow(r, tx, w), ty)), lr[0].shape[-2], w)
    warped, unwarped = _warp_errors(lr[0], lr[1], flow)
    assert warped < unwarped / 5, (warped, unwarped)
    unflipped = _exact_flow(torch.tensor((r, tx, ty)), lr[0].shape[-2], w)
    assert _warp_errors(lr[0], lr[1], unflipped)[0] > 3 * warped


def test_path_stays_inside_source_and_zoom_never_upsamples() -> None:
    opts = CameraOptions(prob=1.0, zoom_prob=1.0, max_speed=3.0)
    for seed in range(50):
        cam = sample_camera(random.Random(seed), opts, (480, 320), (96, 96), 2, 40)
        assert cam is not None
        for i in range(0, 2000, 7):
            z = cam.zoom(i)
            cx, cy = cam.center(i)
            assert 1.0 <= z <= 1.3 + 1e-6
            assert z * 48 <= cx <= 480 - z * 48 and z * 48 <= cy <= 320 - z * 48
            x, y, w, h = cam.footprint(i)
            assert 0 <= x and 0 <= y and x + w <= 480 and y + h <= 320


def test_camera_flow_loss_is_zero_on_exact_flow() -> None:
    cam = torch.tensor([[1.01, 0.5, -0.3], [1.0, -2.0, 1.5]])
    flow = torch.cat([_exact_flow(c, 24, 32) for c in cam])
    assert camera_flow_loss(flow, cam).item() < 1e-2
    assert camera_flow_loss(torch.zeros_like(flow), cam).item() > 0.5


HR_W, HR_H = 320, 240


@pytest.fixture
def hr_root(tmp_path: Path) -> Path:
    root = tmp_path / "hr"
    root.mkdir()
    for f in range(30):
        img = _smooth_image(HR_W, HR_H, seed=f, fmax=0.3)  # every frame different
        Image.fromarray((img * 255).round().astype(np.uint8)).save(
            root / f"s00_{f:04d}.png"
        )
    return root


def test_dvd_camera_streams_carry_exact_flow(hr_root: Path) -> None:
    opt = DatasetOptions(
        name="cam",
        type="PairedVideoDataset",
        phase="train",
        scale=2,
        dataroot_gt=[str(hr_root)],
        clip_size=1,
        temporal_window=6,
        gt_size=96,
        use_hflip=True,
        use_rot=False,
        recurrent_lq_degradation="dvd",
        recurrent_dvd_clean_prob=1.0,
        recurrent_camera_prob=1.0,
        recurrent_camera_still_prob=1.0,
        recurrent_camera_max_speed=3.0,
        recurrent_camera_zoom_prob=0.5,
    )
    ds = PairedVideoDataset(opt)
    sampler = StatefulVideoBatchSampler(
        scenes=ds.frames,
        batch_size=4,
        window_len=6,
        reset_prob=0.0,
        cut_prob=0.0,
        held_skip_prob=1.0,
        long_span_prob=0.0,
        batches_per_epoch=8,
        seed=0,
        held_proxy_scale=2,
    )
    # about half the streams are flipped: a wrong flip transform fails the warp check
    checked = horizontal = 0
    for batch in sampler:
        for spec in batch:
            s: dict[str, Any] = dict(ds[spec])
            assert not s["skip_mask"].any()
            cf = s["cam_flow"]
            for k in range(1, 6):
                if cf[k, 0] == 0:
                    continue
                flow = _exact_flow(cf[k, 1:], 48, 48)
                warped, unwarped = _warp_errors(s["lq"][k - 1], s["lq"][k], flow)
                assert warped < 0.03, (warped, unwarped)
                # sub-pixel moves sit near the warp-and-codec floor (~0.008)
                if unwarped > 0.03:
                    assert warped < unwarped / 2, (warped, unwarped)
                checked += 1
                horizontal += bool(abs(cf[k, 2]) > 0.5 and unwarped > 0.03)
    assert checked >= 30 and horizontal >= 3, (checked, horizontal)


@pytest.mark.parametrize("zoom", [1.0, 1.21])
def test_art_map_places_a_source_point(zoom: float) -> None:
    """A blob at a known source point lands where art_map says, at LR scale."""
    scale, (sw, sh), (ow, oh) = 2, (400, 300), (96, 64)
    cam = CameraPath(
        src_w=sw, src_h=sh, out_w=ow, out_h=oh, still=True, still_idx=0,
        x0=203.3, y0=151.7, vx=0.0, vy=0.0,
        lz0=math.log(zoom), vlz=0.0, lz_max=math.log(1.3),
    )  # fmt: skip
    sx, sy = 196.6, 147.2  # source HR px, pixel-centre convention
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    blob = np.exp(-((xx + 0.5 - sx) ** 2 + (yy + 0.5 - sy) ** 2) / (2 * 3.0**2))
    out = cam.render(np.repeat(blob[..., None], 3, -1).astype(np.float32), 0)[..., 0]
    qy, qx = np.mgrid[0:oh, 0:ow].astype(np.float64)
    wsum = out.sum()
    q = ((out * qx).sum() / wsum, (out * qy).sum() / wsum)  # HR window px centroid
    z, bx, by = cam.art_map(0, scale)
    o = (scale - 1) / 2
    p = ((q[0] - o) / scale, (q[1] - o) / scale)  # LR window px
    assert z == pytest.approx(zoom)
    assert z * p[0] + bx == pytest.approx((sx - 0.5) / scale, abs=0.02)
    assert z * p[1] + by == pytest.approx((sy - 0.5) / scale, abs=0.02)


def test_dvd_layer_streams_carry_exact_dense_flow(hr_root: Path) -> None:
    """Moving-layer streams: cam_flow is off, layer_flow maps the previous GT
    frame onto the current one on its valid pixels (also flipped streams)."""
    opt = DatasetOptions(
        name="layer",
        type="PairedVideoDataset",
        phase="train",
        scale=2,
        dataroot_gt=[str(hr_root)],
        clip_size=1,
        temporal_window=6,
        gt_size=96,
        use_hflip=True,
        use_rot=False,
        recurrent_lq_degradation="dvd",
        recurrent_dvd_clean_prob=1.0,
        recurrent_camera_prob=1.0,
        recurrent_camera_still_prob=1.0,
        recurrent_layer_prob=1.0,
    )
    ds = PairedVideoDataset(opt)
    sampler = StatefulVideoBatchSampler(
        scenes=ds.frames,
        batch_size=4,
        window_len=6,
        reset_prob=0.0,
        cut_prob=0.0,
        held_skip_prob=1.0,
        long_span_prob=0.0,
        batches_per_epoch=6,
        seed=0,
        held_proxy_scale=2,
    )
    checked = moving_layer = 0
    for batch in sampler:
        for spec in batch:
            s: dict[str, Any] = dict(ds[spec])
            assert (s["cam_flow"][:, 0] == 0).all()
            lf = s["layer_flow"]
            assert lf.shape == (6, 3, 48, 48)
            for k in range(1, 6):
                v = lf[k, 2] > 0
                if not v.any():
                    continue
                # HR flow from the LR flow (LR pixel p <-> HR 2p + 0.5)
                hr_flow = 2 * F.interpolate(
                    lf[None, k, :2],
                    scale_factor=2,
                    mode="bilinear",
                    align_corners=False,
                )
                hv = (
                    F.interpolate(
                        v[None, None].float(), scale_factor=2, mode="nearest"
                    )[0, 0]
                    > 0
                )
                hv = hv & (F.max_pool2d((~hv)[None, None].float(), 5, 1, 2)[0, 0] == 0)
                warped = warp_frame(s["gt"][k - 1][None], hr_flow)[0]
                b = 8
                inner = torch.zeros_like(hv)
                inner[b:-b, b:-b] = True
                m = hv & inner
                err = (warped - s["gt"][k]).abs().mean(0)[m].mean().item()
                none = (s["gt"][k - 1] - s["gt"][k]).abs().mean(0)[m].mean().item()
                assert err < 0.02, (err, none)
                if none > 0.03:
                    assert err < none / 2, (err, none)
                checked += 1
                # pixels moving apart from the rest: the layer
                f = lf[k, :2][:, v]
                moving_layer += bool(
                    (f - f.median(1, keepdim=True).values)
                    .norm(dim=0)
                    .gt(0.5)
                    .float()
                    .mean()
                    > 0.03
                )
    assert checked >= 30 and moving_layer >= 5, (checked, moving_layer)
