import pickle
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.realesrgan_dataset import RealESRGANDataset
from traiNNer.data.single_gt_dataset import SingleGtDataset
from traiNNer.data.single_image_dataset import SingleImageDataset
from traiNNer.data.single_video_dataset import SingleVideoDataset
from traiNNer.utils.file_client import FileClient
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.rng import RNG
from traiNNer.utils.zip_util import make_zip_path, split_zip_path


def _encode_png(w: int, h: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _write_store_zip(
    zip_path: Path,
    files: dict[str, bytes],
    compress_type: int = zipfile.ZIP_STORED,
) -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=compress_type) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return zip_path


def test_split_zip_path() -> None:
    assert split_zip_path("datasets/hr/0001.png") is None
    assert split_zip_path("datasets/hr.zip/0001.png") == (
        "datasets/hr.zip",
        "0001.png",
    )
    assert split_zip_path(r"D:\data\hr.zip\sub\0001.png") == (
        r"D:\data\hr.zip",
        "sub/0001.png",
    )


def test_file_client_zip_backend(tmp_path: Path) -> None:
    payload = _encode_png(16, 16, seed=1)
    zp = _write_store_zip(tmp_path / "imgs.zip", {"sub/0001.png": payload})
    client = FileClient("zip")
    assert client.get(make_zip_path(str(zp), "sub/0001.png")) == payload


def test_compressed_zip_raises_clear_error(tmp_path: Path) -> None:
    zp = _write_store_zip(
        tmp_path / "deflated.zip",
        {"0001.png": _encode_png(16, 16, seed=2)},
        compress_type=zipfile.ZIP_DEFLATED,
    )
    opt = DatasetOptions(
        name="TestCompressed",
        type="SingleImageDataset",
        dataroot_lq=[str(zp)],
        io_backend={"type": "zip"},
        scale=2,
        phase="val",
    )
    with pytest.raises(ValueError, match="Store / level 0"):
        SingleImageDataset(opt)


def test_paired_image_dataset_store_zip(tmp_path: Path) -> None:
    hr_zip = _write_store_zip(
        tmp_path / "hr.zip",
        {
            "sub/0001.png": _encode_png(64, 64, seed=10),
            "sub/0002.png": _encode_png(64, 64, seed=11),
            "__MACOSX/sub/._0001.png": b"junk",
        },
    )
    lr_zip = _write_store_zip(
        tmp_path / "lr.zip",
        {
            "sub/0001.png": _encode_png(32, 32, seed=12),
            "sub/0002.png": _encode_png(32, 32, seed=13),
        },
    )
    opt = DatasetOptions(
        name="ZipPaired",
        type="PairedImageDataset",
        dataroot_gt=[str(hr_zip)],
        dataroot_lq=[str(lr_zip)],
        io_backend={"type": "zip"},
        scale=2,
        gt_size=32,
        use_hflip=True,
        use_rot=True,
        decoded_cache_mib=4,
        phase="train",
    )
    ds = PairedImageDataset(opt)
    assert len(ds) == 2

    sample = ds[0]
    assert "gt" in sample and "lq" in sample and "gt_path" in sample
    assert sample["gt"].shape == (3, 32, 32)
    assert sample["lq"].shape == (3, 16, 16)
    assert sample["gt_path"].endswith("0001.png")

    # Verify DataLoader worker pickling works cleanly
    worker_ds = pickle.loads(pickle.dumps(ds))
    worker_sample = worker_ds[1]
    assert "gt" in worker_sample and "lq" in worker_sample
    assert worker_sample["gt"].shape == (3, 32, 32)
    assert worker_sample["lq"].shape == (3, 16, 16)


def test_single_image_and_gt_and_realesrgan_zip(tmp_path: Path) -> None:
    gt_zip = _write_store_zip(
        tmp_path / "gt.zip",
        {"0001.png": _encode_png(96, 96, seed=20)},
    )
    single_img = SingleImageDataset(
        DatasetOptions(
            name="ZipSingle",
            type="SingleImageDataset",
            dataroot_lq=[str(gt_zip)],
            scale=2,
            phase="val",
        )
    )
    assert len(single_img) == 1
    s_img = single_img[0]
    assert "lq" in s_img
    assert s_img["lq"].shape == (3, 96, 96)

    single_gt = SingleGtDataset(
        DatasetOptions(
            name="ZipSingleGt",
            type="SingleGtDataset",
            dataroot_gt=[str(gt_zip)],
            scale=2,
            gt_size=64,
            phase="train",
        )
    )
    s_gt = single_gt[0]
    assert "gt" in s_gt
    assert s_gt["gt"].shape == (3, 64, 64)

    RNG.init_rng(0)
    otf = RealESRGANDataset(
        DatasetOptions(
            name="ZipOTF",
            type="RealESRGANDataset",
            dataroot_gt=[str(gt_zip)],
            scale=2,
            gt_size=64,
            phase="train",
        )
    )
    s_otf = otf[0]
    assert "gt" in s_otf
    assert s_otf["gt"].shape == (3, 96, 96)


def test_video_datasets_store_zip(tmp_path: Path) -> None:
    hr_files = {
        f"scene1_{i:04d}.png": _encode_png(64, 64, seed=30 + i) for i in range(5)
    }
    lr_files = {
        f"scene1_{i:04d}.png": _encode_png(32, 32, seed=40 + i) for i in range(5)
    }
    hr_zip = _write_store_zip(tmp_path / "v_hr.zip", hr_files)
    lr_zip = _write_store_zip(tmp_path / "v_lr.zip", lr_files)

    paired_vid = PairedVideoDataset(
        DatasetOptions(
            name="ZipPairedVid",
            type="PairedVideoDataset",
            dataroot_gt=[str(hr_zip)],
            dataroot_lq=[str(lr_zip)],
            scale=2,
            clip_size=3,
            gt_size=32,
            phase="train",
        )
    )
    assert len(paired_vid) == 3
    sample = paired_vid[0]
    assert "lq" in sample and "gt" in sample
    assert isinstance(sample["lq"], torch.Tensor)
    assert sample["lq"].shape == (3, 3, 16, 16)
    assert sample["gt"].shape == (3, 32, 32)

    single_vid = SingleVideoDataset(
        DatasetOptions(
            name="ZipSingleVid",
            type="SingleVideoDataset",
            dataroot_lq=[str(lr_zip)],
            scale=2,
            clip_size=3,
            phase="val",
        )
    )
    assert len(single_vid) == 3
    sv_sample = single_vid[0]
    assert "lq" in sv_sample
    assert sv_sample["lq"].shape == (3, 3, 32, 32)
