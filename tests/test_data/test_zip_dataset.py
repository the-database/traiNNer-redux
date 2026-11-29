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
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.rng import RNG
from traiNNer.utils.zip_util import (
    get_zip_handle,
    list_zip_members,
    make_zip_path,
    read_zip_bytes,
    split_zip_path,
)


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


def test_split_zip_path(tmp_path: Path) -> None:
    assert split_zip_path("datasets/hr/0001.png") is None
    assert split_zip_path("datasets/hr.zip/0001.png") == (
        "datasets/hr.zip",
        "0001.png",
    )
    assert split_zip_path(r"D:\data\hr.zip\sub\0001.png") == (
        r"D:\data\hr.zip",
        "sub/0001.png",
    )
    # Unicode prefix whose .lower() expands string length (Turkish İ -> i\u0307)
    assert split_zip_path("İ/hr.zip/sub/0001.png") == (
        "İ/hr.zip",
        "sub/0001.png",
    )
    # Normal directory named foo.zip holding loose images must not be treated as a zip
    fake_zip_dir = tmp_path / "foo.zip"
    fake_zip_dir.mkdir()
    assert split_zip_path(str(fake_zip_dir / "0001.png")) is None
    assert split_zip_path(str(fake_zip_dir / "real.zip" / "0001.png")) == (
        str(fake_zip_dir / "real.zip"),
        "0001.png",
    )


def test_read_zip_bytes(tmp_path: Path) -> None:
    payload = _encode_png(16, 16, seed=1)
    zp = _write_store_zip(tmp_path / "imgs.zip", {"sub/0001.png": payload})
    assert read_zip_bytes(make_zip_path(str(zp), "sub/0001.png")) == payload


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


def test_folder_named_zip_reads_as_normal_folder(tmp_path: Path) -> None:
    folder_zip = tmp_path / "imgs.zip"
    folder_zip.mkdir()
    (folder_zip / "0001.png").write_bytes(_encode_png(32, 32, seed=50))

    ds = SingleImageDataset(
        DatasetOptions(
            name="DirNamedZip",
            type="SingleImageDataset",
            dataroot_lq=[str(folder_zip)],
            scale=2,
            phase="val",
        )
    )
    assert len(ds) == 1
    s_dir = ds[0]
    assert "lq" in s_dir
    assert s_dir["lq"].shape == (3, 32, 32)


def test_nested_folders_filename_tmpl_and_mixed_zip(tmp_path: Path) -> None:
    # Plain folders with nested subfolders and filename_tmpl (Windows regression check)
    hr_dir = tmp_path / "hr" / "sub"
    lr_dir = tmp_path / "lr" / "sub"
    hr_dir.mkdir(parents=True)
    lr_dir.mkdir(parents=True)
    for idx in range(3):
        (hr_dir / f"{idx:04d}.png").write_bytes(_encode_png(64, 64, seed=60 + idx))
        (lr_dir / f"{idx:04d}x2.png").write_bytes(_encode_png(32, 32, seed=70 + idx))

    ds_folders = PairedImageDataset(
        DatasetOptions(
            name="PlainNestedTmpl",
            type="PairedImageDataset",
            dataroot_gt=[str(tmp_path / "hr")],
            dataroot_lq=[str(tmp_path / "lr")],
            filename_tmpl="{}x2",
            scale=2,
            gt_size=32,
            phase="train",
        )
    )
    assert len(ds_folders) == 3
    s_folders = ds_folders[0]
    assert "gt" in s_folders
    assert s_folders["gt"].shape == (3, 32, 32)

    # Mix Store ZIP (with wrapper folder) and plain folder with filename_tmpl
    hr_zip = _write_store_zip(
        tmp_path / "hr_wrap.zip",
        {
            f"hr/sub/{idx:04d}.png": _encode_png(64, 64, seed=80 + idx)
            for idx in range(3)
        },
    )
    ds_mixed = PairedImageDataset(
        DatasetOptions(
            name="MixedZipFolderTmpl",
            type="PairedImageDataset",
            dataroot_gt=[str(hr_zip)],
            dataroot_lq=[str(tmp_path / "lr")],
            filename_tmpl="{}x2",
            scale=2,
            gt_size=32,
            phase="train",
        )
    )
    assert len(ds_mixed) == 3
    sample = ds_mixed[1]
    assert "gt" in sample and "lq" in sample
    assert sample["gt"].shape == (3, 32, 32)
    assert sample["lq"].shape == (3, 16, 16)


def test_paired_wrapper_folders_and_compressed_readme(tmp_path: Path) -> None:
    hr_zip = tmp_path / "hr.zip"
    with zipfile.ZipFile(hr_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("hr/0001.png", _encode_png(64, 64, seed=90))
        zf.writestr("hr/0002.png", _encode_png(64, 64, seed=91))
        # Compressed non-media metadata file should not reject the archive
        zf.writestr(
            "hr/readme.txt",
            b"dataset notes",
            compress_type=zipfile.ZIP_DEFLATED,
        )
    lr_zip = _write_store_zip(
        tmp_path / "lr.zip",
        {
            "lr/0001.png": _encode_png(32, 32, seed=92),
            "lr/0002.png": _encode_png(32, 32, seed=93),
        },
    )

    ds = PairedImageDataset(
        DatasetOptions(
            name="WrapperZip",
            type="PairedImageDataset",
            dataroot_gt=[str(hr_zip)],
            dataroot_lq=[str(lr_zip)],
            scale=2,
            gt_size=32,
            phase="train",
        )
    )
    assert len(ds) == 2
    # Main process has only listed members, so payload handle is not kept open yet
    handle = get_zip_handle(str(hr_zip))
    assert not handle.is_open

    sample = ds[0]
    assert handle.is_open
    assert "gt" in sample and "lq" in sample
    assert sample["gt"].shape == (3, 32, 32)
    assert sample["lq"].shape == (3, 16, 16)

    # Attempting to read compressed readme directly still gives a clear Store error
    with pytest.raises(ValueError, match="Store / level 0"):
        handle.read_member("hr/readme.txt")

    members = list_zip_members(str(hr_zip))
    assert members == ["hr/0001.png", "hr/0002.png"]


def test_video_zip_subfolders_and_wrapper_isolation(tmp_path: Path) -> None:
    hr_files = {}
    lr_files = {}
    for ep in ("ep1", "ep2"):
        for i in range(4):
            hr_files[f"hr/{ep}/scene1_{i:04d}.png"] = _encode_png(64, 64, seed=100 + i)
            lr_files[f"lr/{ep}/scene1_{i:04d}.png"] = _encode_png(32, 32, seed=120 + i)
    hr_zip = _write_store_zip(tmp_path / "vid_hr.zip", hr_files)
    lr_zip = _write_store_zip(tmp_path / "vid_lr.zip", lr_files)

    paired_vid = PairedVideoDataset(
        DatasetOptions(
            name="VidSubfolders",
            type="PairedVideoDataset",
            dataroot_gt=[str(hr_zip)],
            dataroot_lq=[str(lr_zip)],
            scale=2,
            clip_size=3,
            gt_size=32,
            phase="train",
        )
    )
    # 4 frames per folder with clip_size=3 -> 2 clips per folder = 4 total (never spanning ep1->ep2)
    assert len(paired_vid) == 4
    for lr_paths, hr_path in paired_vid.clips:
        parents = {Path(p).parent.name for p in lr_paths}
        assert len(parents) == 1
        assert Path(hr_path).parent.name in parents

    single_vid = SingleVideoDataset(
        DatasetOptions(
            name="SingleVidSubfolders",
            type="SingleVideoDataset",
            dataroot_lq=[str(lr_zip)],
            scale=2,
            clip_size=3,
            phase="val",
        )
    )
    assert len(single_vid) == 4
    assert len(single_vid.frames) == 2
