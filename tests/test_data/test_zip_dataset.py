import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import zipfile
from collections.abc import Iterator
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
from traiNNer.utils import zip_util
from traiNNer.utils.img_util import vipsimfrompath
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.rng import RNG
from traiNNer.utils.zip_util import (
    cleanup_zip_index_cache,
    close_zip_handles,
    get_zip_handle,
    list_zip_members,
    make_zip_path,
    read_zip_bytes,
    split_zip_path,
    zip_index_cache_dir,
    zip_index_path,
)


@pytest.fixture(autouse=True)
def isolated_index_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """Give every test its own index cache directory and handle cache."""
    cache_dir = tmp_path / "zip_index"
    monkeypatch.setenv("TRAINNER_ZIP_INDEX_DIR", str(cache_dir))
    close_zip_handles()
    yield cache_dir
    close_zip_handles()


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


# --- index cache: location, concurrency, staleness, corruption, cleanup ---

_CHILD_SCRIPT = r"""
import hashlib, importlib.util, json, os, sys, time
spec = importlib.util.spec_from_file_location("zip_util_child", sys.argv[1])
zu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zu)
zip_path, ready_file, go_file = sys.argv[2], sys.argv[3], sys.argv[4]
open(ready_file, "w").close()
while not os.path.exists(go_file):
    time.sleep(0.001)
handle = zu.get_zip_handle(zip_path)
digest = hashlib.sha256()
for name in handle.list_members():
    digest.update(handle.read_member(name))
print(json.dumps({
    "shared": handle.uses_shared_index,
    "built": handle.built_from_archive,
    "digest": digest.hexdigest(),
}))
"""


def _payloads(count: int, seed: int = 0) -> dict[str, bytes]:
    return {
        f"f/{i:05d}.png": hashlib.sha256(f"{seed}-{i}".encode()).digest()
        for i in range(count)
    }


def _digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(files[name])
    return digest.hexdigest()


def test_default_index_cache_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRAINNER_ZIP_INDEX_DIR")
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", r"C:\Local")
        assert zip_index_cache_dir() == r"C:\Local\traiNNer-redux\zip_index"
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
        assert zip_index_cache_dir() == "/xdg/traiNNer-redux/zip_index"
        monkeypatch.delenv("XDG_CACHE_HOME")
        assert zip_index_cache_dir() == os.path.join(
            os.path.expanduser("~"), ".cache", "traiNNer-redux", "zip_index"
        )


def test_concurrent_cold_start_shares_one_index(
    tmp_path: Path, isolated_index_cache: Path
) -> None:
    files = _payloads(6000)
    zp = _write_store_zip(tmp_path / "many.zip", files)
    n_procs = 6
    go_file = tmp_path / "go"
    procs = []
    for i in range(n_procs):
        ready = tmp_path / f"ready{i}"
        procs.append(
            (
                ready,
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        _CHILD_SCRIPT,
                        zip_util.__file__,
                        str(zp),
                        str(ready),
                        str(go_file),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ),
            )
        )
    deadline = time.monotonic() + 60
    while not all(ready.exists() for ready, _ in procs):
        assert time.monotonic() < deadline, "child processes did not start"
        time.sleep(0.005)
    go_file.touch()

    results = []
    for _, proc in procs:
        out, err = proc.communicate(timeout=60)
        assert proc.returncode == 0, err
        results.append(json.loads(out))

    expected = _digest(files)
    assert all(r["digest"] == expected for r in results)
    # every process, including those that lost the race to publish, maps the
    # one shared index instead of keeping a private copy
    assert all(r["shared"] for r in results)
    assert sum(r["built"] for r in results) >= 1
    names = os.listdir(isolated_index_cache)
    assert not [n for n in names if n.endswith(".tmp")]
    assert len([n for n in names if n.endswith(".bin")]) == 1


def test_publish_race_lost_reuses_existing_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_index_cache: Path
) -> None:
    files = _payloads(50)
    zp = _write_store_zip(tmp_path / "race.zip", files)
    idx_path = zip_index_path(str(zp))
    real_replace = os.replace

    def replace_after_winner(src: str, dst: str) -> None:
        # Another process publishes first and keeps the index mapped, so on
        # Windows our replace fails with PermissionError.
        real_replace(src, dst)
        raise PermissionError(13, "file in use", dst)

    with monkeypatch.context() as m:
        m.setattr(zip_util.os, "replace", replace_after_winner)
        handle = get_zip_handle(str(zp))

    assert handle.uses_shared_index
    assert handle.read_member("f/00007.png") == files["f/00007.png"]
    assert os.listdir(isolated_index_cache) == [os.path.basename(idx_path)]


def test_stale_index_with_same_size_and_mtime(tmp_path: Path) -> None:
    names = [f"m{i}.png" for i in range(5)]
    old = {n: bytes([65 + i]) * 64 for i, n in enumerate(names)}
    new = {n: bytes([97 + i]) * 64 for i, n in enumerate(names)}
    zp = tmp_path / "stale.zip"
    _write_store_zip(zp, old)
    old_stat = zp.stat()
    old_idx = zip_index_path(str(zp))
    assert get_zip_handle(str(zp)).read_member("m1.png") == old["m1.png"]
    close_zip_handles()
    old_index = Path(old_idx).read_bytes()

    # Rebuild in place: same size, mtime preserved, but m1/m3 swap positions,
    # so the old index points m1 at m3's bytes. Entries 0, 2 and 4 (the ones
    # spot-checked when an index is opened) keep their offsets.
    zp.unlink()
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
        for n in ("m0.png", "m3.png", "m2.png", "m1.png", "m4.png"):
            zf.writestr(n, new[n])
    assert zp.stat().st_size == old_stat.st_size
    os.utime(zp, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

    # The archive tail is part of the cache key, so the rebuilt zip gets a new
    # index on its own.
    assert zip_index_path(str(zp)) != old_idx
    assert get_zip_handle(str(zp)).read_member("m1.png") == new["m1.png"]
    close_zip_handles()
    # publishing the new index removed the previous version of this archive
    assert not os.path.exists(old_idx)

    # Even if the old index is found under the new key, reads stay correct:
    # the local file header name/size check detects it and rebuilds.
    Path(zip_index_path(str(zp))).write_bytes(old_index)
    handle = get_zip_handle(str(zp))
    # the spot check passes, so it is the per-read check that catches this
    assert not handle.built_from_archive
    for n in names:
        assert handle.read_member(n) == new[n]
    assert handle.built_from_archive
    close_zip_handles()

    # A stale index whose spot-checked entries disagree is rebuilt on open.
    swapped = tmp_path / "swapped.zip"
    with zipfile.ZipFile(swapped, "w", compression=zipfile.ZIP_STORED) as zf:
        for n in reversed(names):
            zf.writestr(n, new[n])
    Path(zip_index_path(str(swapped))).write_bytes(old_index)
    handle = get_zip_handle(str(swapped))
    assert handle.built_from_archive
    assert handle.uses_shared_index
    for n in names:
        assert handle.read_member(n) == new[n]


@pytest.mark.parametrize(
    "corrupt",
    ["empty", "truncated", "bad_count", "bad_magic", "header_only"],
)
def test_corrupt_index_is_rebuilt(tmp_path: Path, corrupt: str) -> None:
    files = _payloads(20)
    zp = _write_store_zip(tmp_path / "c.zip", files)
    get_zip_handle(str(zp))
    close_zip_handles()
    idx = Path(zip_index_path(str(zp)))
    good = idx.read_bytes()
    if corrupt == "empty":
        idx.write_bytes(b"")
    elif corrupt == "truncated":
        idx.write_bytes(good[: len(good) // 2])
    elif corrupt == "bad_count":
        idx.write_bytes(good[:8] + (10**9).to_bytes(8, "little") + good[16:])
    elif corrupt == "bad_magic":
        idx.write_bytes(b"NOTANIDX" + good[8:])
    else:
        idx.write_bytes(good[:16])

    handle = get_zip_handle(str(zp))
    assert handle.read_member("f/00003.png") == files["f/00003.png"]
    assert handle.uses_shared_index
    assert idx.read_bytes() == good


def test_index_cache_cleanup(tmp_path: Path, isolated_index_cache: Path) -> None:
    cache = isolated_index_cache
    cache.mkdir()
    day = 24 * 3600
    now = time.time()
    entries = {
        "trainner_zip_idx_old.bin": now - 60 * day,
        "trainner_zip_idx_recent.bin": now - day,
        "trainner_zip_idx_x.bin.1.2.tmp": now - 2 * 3600,
        "trainner_zip_idx_y.bin.3.4.tmp": now,
        "unrelated.bin": now - 60 * day,
    }
    for name, mtime in entries.items():
        (cache / name).write_bytes(b"x")
        os.utime(cache / name, (mtime, mtime))
    cleanup_zip_index_cache(str(cache))
    assert sorted(os.listdir(cache)) == [
        "trainner_zip_idx_recent.bin",
        "trainner_zip_idx_y.bin.3.4.tmp",
        "unrelated.bin",
    ]

    # Rebuilding an archive replaces its previous index instead of adding one
    zp = _write_store_zip(tmp_path / "v.zip", _payloads(3))
    get_zip_handle(str(zp))
    first = os.path.basename(zip_index_path(str(zp)))
    close_zip_handles()
    _write_store_zip(zp, _payloads(4, seed=1))
    get_zip_handle(str(zp))
    second = os.path.basename(zip_index_path(str(zp)))
    assert first != second
    assert first not in os.listdir(cache)
    assert second in os.listdir(cache)


def test_unwritable_index_cache_falls_back_to_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_bytes(b"")
    monkeypatch.setenv("TRAINNER_ZIP_INDEX_DIR", str(blocker / "zip_index"))
    files = _payloads(5)
    zp = _write_store_zip(tmp_path / "m.zip", files)
    handle = get_zip_handle(str(zp))
    assert not handle.uses_shared_index
    assert handle.read_member("f/00002.png") == files["f/00002.png"]


def test_cached_zip_reads_skip_filesystem_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zp = _write_store_zip(tmp_path / "fast.zip", {"0001.png": _encode_png(8, 8)})
    path = make_zip_path(str(zp), "0001.png")
    assert vipsimfrompath(path).width == 8

    def no_stat(_path: str) -> bool:
        raise AssertionError("unexpected filesystem check")

    monkeypatch.setattr(zip_util.osp, "isdir", no_stat)
    monkeypatch.setattr(zip_util.osp, "isfile", no_stat)
    assert vipsimfrompath(path).width == 8


def test_trailing_slash_zip_dataroot(tmp_path: Path) -> None:
    zp = _write_store_zip(tmp_path / "t.zip", {"0001.png": _encode_png(16, 16)})
    for root in (f"{zp}/", f"{zp}{os.sep}"):
        ds = SingleImageDataset(
            DatasetOptions(
                name="TrailingSlash",
                type="SingleImageDataset",
                dataroot_lq=[root],
                scale=2,
                phase="val",
            )
        )
        assert len(ds) == 1
        sample = ds[0]
        assert "lq" in sample
        assert sample["lq"].shape == (3, 16, 16)


def test_compressed_image_formats_raise_and_other_files_are_skipped(
    tmp_path: Path,
) -> None:
    zp = tmp_path / "mixed.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("0001.png", _encode_png(8, 8))
        zf.writestr("notes.txt", b"notes", compress_type=zipfile.ZIP_DEFLATED)
    assert list_zip_members(str(zp)) == ["0001.png"]

    for ext in (".exr", ".gif"):
        bad = tmp_path / f"bad{ext}.zip"
        with zipfile.ZipFile(bad, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("0001.png", _encode_png(8, 8))
            zf.writestr(f"0002{ext}", b"x" * 64, compress_type=zipfile.ZIP_DEFLATED)
        with pytest.raises(ValueError, match="Store / level 0"):
            list_zip_members(str(bad))


# --- wrapper folder stripping when pairing HR and LR ---


def _paired_ds(gt: Path | str, lq: Path | str) -> PairedImageDataset:
    return PairedImageDataset(
        DatasetOptions(
            name="Pairing",
            type="PairedImageDataset",
            dataroot_gt=[str(gt)],
            dataroot_lq=[str(lq)],
            scale=2,
            gt_size=16,
            phase="train",
        )
    )


def _pair_names(ds: PairedImageDataset) -> list[tuple[str, str]]:
    return [(Path(p["gt_path"]).name, Path(p["lq_path"]).name) for p in ds.paths]


def test_double_wrapper_and_stray_root_file(tmp_path: Path) -> None:
    hr = _write_store_zip(
        tmp_path / "train_hr.zip",
        {f"ds/hr/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(3)},
    )
    lr = _write_store_zip(
        tmp_path / "train_lr.zip",
        {f"ds/lr/{i:04d}.png": _encode_png(16, 16, seed=10 + i) for i in range(3)},
    )
    ds = _paired_ds(hr, lr)
    assert _pair_names(ds) == [(f"{i:04d}.png", f"{i:04d}.png") for i in range(3)]
    sample = ds[0]
    assert "gt" in sample
    assert sample["gt"].shape == (3, 16, 16)

    hr_files = {f"hr/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(2)}
    hr_files["readme.txt"] = b"stored notes"
    hr2 = _write_store_zip(tmp_path / "hr2.zip", hr_files)
    lr2 = _write_store_zip(
        tmp_path / "lr2.zip",
        {f"lr/{i:04d}.png": _encode_png(16, 16, seed=20 + i) for i in range(2)},
    )
    assert len(_paired_ds(hr2, lr2)) == 2


def test_mismatched_content_wrappers_do_not_pair(tmp_path: Path) -> None:
    s1 = _write_store_zip(
        tmp_path / "s1.zip", {"scene1/0001.png": _encode_png(32, 32, seed=1)}
    )
    s2 = _write_store_zip(
        tmp_path / "s2.zip", {"scene2/0001.png": _encode_png(16, 16, seed=2)}
    )
    with pytest.raises(ValueError, match="were not stripped"):
        _paired_ds(s1, s2)

    # Folders named like their archive are stripped, like pointing the
    # dataroot at the folder that was zipped.
    a = _write_store_zip(
        tmp_path / "scene_a.zip", {"scene_a/0001.png": _encode_png(32, 32, seed=1)}
    )
    b = _write_store_zip(
        tmp_path / "scene_b.zip", {"scene_b/0001.png": _encode_png(16, 16, seed=2)}
    )
    assert len(_paired_ds(a, b)) == 1


def test_unstripped_names_win_when_they_pair(tmp_path: Path) -> None:
    # Both archives use the same role-named folder: no stripping is needed, and
    # the extra lr/ folder on the LR side must stay part of the name.
    hr = _write_store_zip(
        tmp_path / "hr.zip",
        {
            "hr/lr/0001.png": _encode_png(32, 32, seed=1),
            "hr/lr/0002.png": _encode_png(32, 32, seed=2),
        },
    )
    lr = _write_store_zip(
        tmp_path / "lr.zip",
        {
            "hr/lr/0001.png": _encode_png(16, 16, seed=3),
            "hr/lr/0002.png": _encode_png(16, 16, seed=4),
        },
    )
    ds = _paired_ds(hr, lr)
    assert len(ds) == 2
    for p in ds.paths:
        assert p["gt_path"].endswith("hr/lr/" + Path(p["lq_path"]).name)
        assert p["lq_path"].endswith("hr/lr/" + Path(p["gt_path"]).name)


def test_video_partial_hr_folders_keep_unstripped_names(tmp_path: Path) -> None:
    lr_files = {}
    hr_files = {}
    for folder in ("a", "b"):
        for i in range(4):
            lr_files[f"{folder}/x_{i:04d}.png"] = _encode_png(16, 16, seed=i)
    for i in range(4):
        hr_files[f"a/x_{i:04d}.png"] = _encode_png(32, 32, seed=10 + i)
    lr = _write_store_zip(tmp_path / "vlr.zip", lr_files)
    hr = _write_store_zip(tmp_path / "vhr.zip", hr_files)
    ds = PairedVideoDataset(
        DatasetOptions(
            name="PartialVid",
            type="PairedVideoDataset",
            dataroot_gt=[str(hr)],
            dataroot_lq=[str(lr)],
            scale=2,
            clip_size=3,
            gt_size=16,
            phase="train",
        )
    )
    assert len(ds) == 2
    for lr_paths, hr_path in ds.clips:
        assert all("/a/" in p for p in lr_paths)
        assert "/a/" in hr_path


def test_video_role_wrappers_are_stripped(tmp_path: Path) -> None:
    lr = _write_store_zip(
        tmp_path / "clips_lr.zip",
        {f"lr/x_{i:04d}.png": _encode_png(16, 16, seed=i) for i in range(3)},
    )
    hr = _write_store_zip(
        tmp_path / "clips_hr.zip",
        {f"hr/x_{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(3)},
    )
    ds = PairedVideoDataset(
        DatasetOptions(
            name="RoleVid",
            type="PairedVideoDataset",
            dataroot_gt=[str(hr)],
            dataroot_lq=[str(lr)],
            scale=2,
            clip_size=3,
            gt_size=16,
            phase="train",
        )
    )
    assert len(ds) == 1
    assert ds.clips[0][1].endswith("hr/x_0001.png")
