import hashlib
import io
import json
import os
import pickle
import posixpath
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
from traiNNer.data.data_util import paths_from_folder
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.realesrgan_dataset import RealESRGANDataset
from traiNNer.data.single_gt_dataset import SingleGtDataset
from traiNNer.data.single_image_dataset import SingleImageDataset
from traiNNer.data.single_video_dataset import SingleVideoDataset
from traiNNer.utils import img_util, zip_util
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
# -I leaves out PYTHONPATH; zip_util imports traiNNer.dataset_files from its repo
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(sys.argv[1]))))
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

    # The central directory is part of the cache key, so the rebuilt zip gets a
    # new index on its own.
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
    # the stale mapping was released first, so the file on disk was repaired
    # (on Windows too) and the handle maps the shared index again
    assert handle.uses_shared_index
    assert Path(zip_index_path(str(zp))).read_bytes() != old_index
    close_zip_handles()
    handle = get_zip_handle(str(zp))
    assert not handle.built_from_archive
    assert handle.read_member("m1.png") == new["m1.png"]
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


def _zip_with_stale_index(tmp_path: Path) -> tuple[Path, dict[str, bytes]]:
    """Return a zip whose shared index passes the spot check but is stale."""
    names = [f"m{i}.png" for i in range(5)]
    old = {n: bytes([65 + i]) * 64 for i, n in enumerate(names)}
    new = {n: bytes([97 + i]) * 64 for i, n in enumerate(names)}
    first = _write_store_zip(tmp_path / "first.zip", old)
    get_zip_handle(str(first))
    close_zip_handles()
    old_index = Path(zip_index_path(str(first))).read_bytes()
    # m1 and m3 trade places; entries 0, 2 and 4 keep their offsets
    zp = tmp_path / "stale.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
        for n in ("m0.png", "m3.png", "m2.png", "m1.png", "m4.png"):
            zf.writestr(n, new[n])
    Path(zip_index_path(str(zp))).write_bytes(old_index)
    return zp, new


def test_failed_index_rebuild_falls_back_to_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    zp, new = _zip_with_stale_index(tmp_path)
    handle = get_zip_handle(str(zp))
    assert handle.uses_shared_index
    assert not handle.built_from_archive

    real_load = zip_util._load_index  # noqa: SLF001

    def failing_load(path: str, force_rebuild: bool = False):  # noqa: ANN202
        if force_rebuild:
            raise PermissionError("index cache is locked")
        return real_load(path, force_rebuild)

    monkeypatch.setattr(zip_util, "_load_index", failing_load)
    for n, data in new.items():
        assert handle.read_member(n) == data
    assert not handle.uses_shared_index
    assert handle.built_from_archive
    assert set(handle.list_members()) == set(new)
    assert "cached index file is corrupt" in caplog.text
    assert "using an in-memory index" in caplog.text


def test_interrupted_index_rebuild_keeps_a_readable_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    zp, new = _zip_with_stale_index(tmp_path)
    handle = get_zip_handle(str(zp))
    real_load = zip_util._load_index  # noqa: SLF001
    real_encode = zip_util._encode_index_bytes  # noqa: SLF001

    def locked(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("index cache is locked")

    def interrupted(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(zip_util, "_load_index", locked)
    monkeypatch.setattr(zip_util, "_encode_index_bytes", interrupted)
    with pytest.raises(KeyboardInterrupt):
        handle.read_member("m1.png")
    # nothing claims an in-memory index that was never built
    assert "using an in-memory index" not in caplog.text

    monkeypatch.setattr(zip_util, "_load_index", real_load)
    monkeypatch.setattr(zip_util, "_encode_index_bytes", real_encode)
    assert set(handle.list_members()) == set(new)
    for n, data in new.items():
        assert handle.read_member(n) == data


def test_failed_index_rebuild_retries_on_next_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zp, new = _zip_with_stale_index(tmp_path)
    handle = get_zip_handle(str(zp))
    real_load = zip_util._load_index  # noqa: SLF001
    real_encode = zip_util._encode_index_bytes  # noqa: SLF001

    def failing(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("archive is locked")

    monkeypatch.setattr(zip_util, "_load_index", failing)
    monkeypatch.setattr(zip_util, "_encode_index_bytes", failing)
    with pytest.raises(PermissionError):
        handle.read_member("m1.png")

    # the handle kept a readable copy of the stale index, not a closed mapping
    monkeypatch.setattr(zip_util, "_load_index", real_load)
    monkeypatch.setattr(zip_util, "_encode_index_bytes", real_encode)
    assert set(handle.list_members()) == set(new)
    for n, data in new.items():
        assert handle.read_member(n) == data
    assert handle.built_from_archive
    assert handle.uses_shared_index


class _Unseekable(io.RawIOBase):
    """Write-only stream, so zipfile streams members with data descriptors."""

    def __init__(self) -> None:
        self.data = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, b: bytes) -> int:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.data += b
        return len(b)


def _write_fixed_zip(
    zip_path: Path, files: list[tuple[str, bytes]], streamed: bool = False
) -> None:
    """Write a Store zip whose bytes depend only on ``files``."""
    out: _Unseekable | Path = _Unseekable() if streamed else zip_path
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in files:
            zf.writestr(zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)), data)
    if isinstance(out, _Unseekable):
        zip_path.write_bytes(bytes(out.data))


def _count_index_builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    builds: list[str] = []
    real_encode = zip_util._encode_index_bytes  # noqa: SLF001

    def counting_encode(path: str) -> bytes:
        builds.append(path)
        return real_encode(path)

    monkeypatch.setattr(zip_util, "_encode_index_bytes", counting_encode)
    return builds


def test_renamed_member_same_size_and_mtime_gets_new_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_index_cache: Path
) -> None:
    builds = _count_index_builds(monkeypatch)
    files = [(f"f/{i:05d}.png", b"x" * 16) for i in range(20000)]
    zp = tmp_path / "big.zip"
    _write_fixed_zip(zp, files)
    assert get_zip_handle(str(zp)).read_member("f/00001.png") == b"x" * 16
    close_zip_handles()
    old_idx = zip_index_path(str(zp))
    old_stat = zp.stat()
    old_bytes = zp.read_bytes()

    # rename one early member to a name of the same length; the last 64 KiB
    # of the archive (end of the central directory) stay identical
    files[1] = ("f/zzzzz.png", files[1][1])
    _write_fixed_zip(zp, files)
    new_bytes = zp.read_bytes()
    assert len(new_bytes) == len(old_bytes)
    assert new_bytes[-64 * 1024 :] == old_bytes[-64 * 1024 :]
    os.utime(zp, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    assert zp.stat().st_mtime_ns == old_stat.st_mtime_ns

    assert zip_index_path(str(zp)) != old_idx
    builds.clear()
    handle = get_zip_handle(str(zp))
    assert handle.built_from_archive
    assert handle.uses_shared_index
    members = handle.list_members()
    assert "f/zzzzz.png" in members
    assert "f/00001.png" not in members
    assert handle.read_member("f/zzzzz.png") == b"x" * 16
    with pytest.raises(KeyError):
        handle.read_member("f/00001.png")
    close_zip_handles()
    assert len(builds) == 1
    assert os.listdir(isolated_index_cache) == [
        os.path.basename(zip_index_path(str(zp)))
    ]

    # a second open uses the published index without re-encoding
    builds.clear()
    handle = get_zip_handle(str(zp))
    assert not handle.built_from_archive
    assert "f/zzzzz.png" in handle.list_members()
    assert builds == []


def test_streamed_member_resize_gets_new_index(tmp_path: Path) -> None:
    # Data-descriptor entries have no size in the local header, so a stale
    # index would silently return a truncated payload. Two early members trade
    # 4 bytes, keeping the archive size and its tail identical.
    filler = [(f"f/{i:05d}.png", b"y" * 8) for i in range(20000)]
    old = [("a.png", b"a" * 96), ("b.png", b"b" * 100), *filler]
    new = [("a.png", b"a" * 100), ("b.png", b"b" * 96), *filler]
    zp = tmp_path / "streamed.zip"
    _write_fixed_zip(zp, old, streamed=True)
    with zipfile.ZipFile(zp) as zf:
        assert zf.getinfo("a.png").flag_bits & 0x08
    assert get_zip_handle(str(zp)).read_member("a.png") == b"a" * 96
    close_zip_handles()
    old_idx = zip_index_path(str(zp))
    old_stat = zp.stat()
    old_bytes = zp.read_bytes()

    _write_fixed_zip(zp, new, streamed=True)
    new_bytes = zp.read_bytes()
    assert len(new_bytes) == len(old_bytes)
    assert new_bytes[-64 * 1024 :] == old_bytes[-64 * 1024 :]
    os.utime(zp, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

    assert zip_index_path(str(zp)) != old_idx
    handle = get_zip_handle(str(zp))
    assert handle.read_member("a.png") == b"a" * 100
    assert handle.read_member("b.png") == b"b" * 96


def test_cache_key_covers_zip64_central_directory(tmp_path: Path) -> None:
    zp = tmp_path / "z64.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("0001.png", b"p" * 10)
        with zf.open("0002.png", "w", force_zip64=True) as dest:
            dest.write(b"q" * 10)
    with open(zp, "rb") as f:
        start = zip_util._central_directory_start(f, zp.stat().st_size)  # noqa: SLF001
    with zipfile.ZipFile(zp) as zf:
        assert start == zf.start_dir
    assert read_zip_bytes(make_zip_path(str(zp), "0002.png")) == b"q" * 10


def test_missing_member_raises_without_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _payloads(10)
    zp = _write_store_zip(tmp_path / "k.zip", files)
    get_zip_handle(str(zp))
    close_zip_handles()
    builds = _count_index_builds(monkeypatch)
    handle = get_zip_handle(str(zp))
    assert not handle.built_from_archive
    with pytest.raises(KeyError, match=r"missing\.png"):
        handle.read_member("missing.png")
    assert builds == []


def test_suffix_without_matches_lists_nothing(tmp_path: Path) -> None:
    zp = _write_store_zip(tmp_path / "jpg.zip", {"a.jpg": b"jpeg"})
    assert list_zip_members(str(zp), suffix=(".png",)) == []
    assert list_zip_members(str(zp)) == ["a.jpg"]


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


@pytest.mark.parametrize(
    ("gt_zip", "gt_dir", "lq_zip", "lq_dir"),
    [
        # only the last folder is a role, the content folders differ
        ("a", "scene1/hr", "b", "scene2/lr"),
        ("hr", "DIV2K/HR", "lr", "Flickr2K/LR"),
        # role tokens inside a longer name are not roles
        ("a", "movieA_x264", "b", "movieB_x264"),
        ("a", "take-3x", "b", "take-2x"),
        ("a", "dog_target", "b", "cat_input"),
        # codec names are not scale tokens (only x1 to x16 are)
        ("a", "x264", "b", "x265"),
        ("a", "movie_x264", "b", ""),
        ("a", "x17", "b", "x4"),
        # folders named like their archive may still hold different content
        ("scene1", "scene1", "scene2", "scene2"),
        ("a", "scene1_hr", "b", "scene2_lr"),
        # more than one folder differs
        ("a", "x/hr", "b", "y/lr"),
        ("a", "ds1/hr", "b", "ds2/lr"),
        ("a", "ds1_hr/x4", "b", "ds2_lr"),
        # the extra folder on one side is not a role
        ("a", "scene1/hr", "b", ""),
        ("a", "hr", "b", "lr/scene1"),
        # the extra folder names other content than its neighbour
        ("a", "ep01_hr", "b", "ep01_lr/ep02_lr"),
        # scale-only differences need a real role token
        ("a", "frames", "b", "frames_x4"),
        # both sides have a scale token, and the scales differ
        ("a", "take_x1_hr", "b", "take_x2_lr"),
        ("a", "disc_1x_hr", "b", "disc_2x_hr"),
        # a resampling token not right after a role or scale is content
        ("a", "nearest_town_hr", "b", "town_lr"),
        # a degradation word followed by content is content
        ("a", "hr_wild_animals", "b", "lr_animals"),
        ("a", "lr_wild_animals", "b", "hr_animals"),
        # a role word before the content is part of the name
        ("a", "target_practice", "b", "practice"),
        ("a", "target_practice", "b", ""),
        # scales are compared across an extra folder too
        ("a", "HR_x2", "b", "LR/x4"),
        # REDS and BasicSR sub-image layouts are not handled
        ("a", "train_sharp", "b", "train_sharp_bicubic/X4"),
        ("a", "DIV2K_train_HR_sub", "b", "DIV2K_train_LR_bicubic/X4_sub"),
    ],
)
def test_content_wrappers_are_never_stripped(
    tmp_path: Path, gt_zip: str, gt_dir: str, lq_zip: str, lq_dir: str
) -> None:
    def prefix(folder: str) -> str:
        return f"{folder}/" if folder else ""

    gt = _write_store_zip(
        tmp_path / f"{gt_zip}.zip",
        {f"{prefix(gt_dir)}0001.png": _encode_png(32, 32, seed=1)},
    )
    (tmp_path / "lq").mkdir()
    lq = _write_store_zip(
        tmp_path / "lq" / f"{lq_zip}.zip",
        {f"{prefix(lq_dir)}0001.png": _encode_png(16, 16, seed=2)},
    )
    with pytest.raises(ValueError, match="were not stripped"):
        _paired_ds(gt, lq)


@pytest.mark.parametrize(
    ("gt_dir", "lq_dir"),
    [
        ("hr", "lr"),
        ("ds/hr", "ds/lr"),
        ("GT", "LQ"),
        ("hr", "x4"),
        ("high_res", "low_res"),
        ("ds/hr", "ds"),
        ("hr", ""),
        # one role token differs inside a longer folder name
        ("train_HR", "train_LR"),
        ("DIV2K_train_HR", "DIV2K_train_LR"),
        ("mydata_hr", "mydata_lr"),
        ("set_hr", ""),
        ("hr_set", ""),
        # an extra scale folder, or a resampling filter after the role
        ("HR", "LR/x4"),
        ("HR", "LR_bicubic"),
        ("HR", "LR_bicubic_x4"),
        ("HR_x4", "LR/x4"),
        ("DIV2K_train_HR", "DIV2K_train_LR_bicubic/X4"),
        ("data-HR", "data.lr x2"),
        # the other DIV2K and Flickr2K tracks
        ("DIV2K_train_HR", "DIV2K_train_LR_unknown/X4"),
        ("DIV2K_train_HR", "DIV2K_train_LR_mild"),
        ("DIV2K_train_HR", "DIV2K_train_LR_difficult"),
        ("DIV2K_train_HR", "DIV2K_train_LR_wild"),
        ("Flickr2K_HR", "Flickr2K_LR_unknown/X4"),
        # a plain HR folder next to a suffixed LR one
        ("frames", "frames_lr"),
        ("frames", "lr_frames"),
        ("lr_frames", "frames"),
        ("hr_frames", "frames"),
        ("frames", "hr_frames"),
        ("HR_frames", "LR_frames/x4"),
        ("nomos8k", "nomos8k_lr_x4"),
        # an extra role folder that repeats its neighbour's content
        ("ds/ds_hr", "ds"),
    ],
)
def test_role_wrappers_are_stripped(tmp_path: Path, gt_dir: str, lq_dir: str) -> None:
    def prefix(folder: str) -> str:
        return f"{folder}/" if folder else ""

    gt = _write_store_zip(
        tmp_path / "gt.zip",
        {f"{prefix(gt_dir)}{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(2)},
    )
    lq = _write_store_zip(
        tmp_path / "lq.zip",
        {
            f"{prefix(lq_dir)}{i:04d}.png": _encode_png(16, 16, seed=5 + i)
            for i in range(2)
        },
    )
    assert _pair_names(_paired_ds(gt, lq)) == [
        ("0000.png", "0000.png"),
        ("0001.png", "0001.png"),
    ]


def test_archive_named_wrappers_are_stripped(tmp_path: Path) -> None:
    hr = _write_store_zip(
        tmp_path / "mydata_hr.zip",
        {f"mydata_hr/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(2)},
    )
    lr = _write_store_zip(
        tmp_path / "mydata_lr.zip",
        {f"mydata_lr/{i:04d}.png": _encode_png(16, 16, seed=5 + i) for i in range(2)},
    )
    assert len(_paired_ds(hr, lr)) == 2

    # a wrapped zip paired with a plain folder
    set_hr = _write_store_zip(
        tmp_path / "set_hr.zip",
        {f"set_hr/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(2)},
    )
    plain = tmp_path / "set_lr"
    plain.mkdir()
    for i in range(2):
        (plain / f"{i:04d}.png").write_bytes(_encode_png(16, 16, seed=5 + i))
    assert _pair_names(_paired_ds(set_hr, plain)) == [
        ("0000.png", "0000.png"),
        ("0001.png", "0001.png"),
    ]


def test_wrapper_hint_says_to_rezip(tmp_path: Path) -> None:
    gt = _write_store_zip(
        tmp_path / "a.zip", {"scene1/0001.png": _encode_png(32, 32, seed=1)}
    )
    lq = _write_store_zip(
        tmp_path / "b.zip", {"scene2/0001.png": _encode_png(16, 16, seed=2)}
    )
    with pytest.raises(ValueError, match="re-create the archive"):
        _paired_ds(gt, lq)


def test_wrapper_hint_lists_only_real_role_names(tmp_path: Path) -> None:
    gt = _write_store_zip(
        tmp_path / "a.zip", {"scene1/0001.png": _encode_png(32, 32, seed=1)}
    )
    lq = _write_store_zip(
        tmp_path / "b.zip", {"scene2/0001.png": _encode_png(16, 16, seed=2)}
    )
    with pytest.raises(ValueError, match="were not stripped") as excinfo:
        _paired_ds(gt, lq)
    message = str(excinfo.value)
    assert "role names are hr, lr, gt, lq" in message
    assert "x2, x4" not in message
    assert "HR/ vs LR/x4/" in message
    assert "(hr/ vs x4/)" in message
    assert "only stripped as an extra folder" not in message


def test_no_wrapper_hint_when_stripping_would_not_help(tmp_path: Path) -> None:
    # stripping scene1/ would not pair a.png either, so no hint
    gt = _write_store_zip(
        tmp_path / "gt.zip", {"scene1/0000.png": _encode_png(32, 32, seed=1)}
    )
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.png").write_bytes(_encode_png(16, 16, seed=2))
    with pytest.raises(ValueError, match="files are missing") as excinfo:
        _paired_ds(gt, plain)
    assert "not stripped" not in str(excinfo.value)


def _tmpl_ds(gt: Path | str, lq: Path | str, tmpl: str) -> PairedImageDataset:
    return PairedImageDataset(
        DatasetOptions(
            name="PairingTmpl",
            type="PairedImageDataset",
            dataroot_gt=[str(gt)],
            dataroot_lq=[str(lq)],
            filename_tmpl=tmpl,
            scale=4,
            gt_size=16,
            phase="train",
        )
    )


def _div2k_zips(tmp_path: Path, lq_dir: str) -> tuple[Path, Path]:
    gt = _write_store_zip(
        tmp_path / "DIV2K_train_HR.zip",
        {
            f"DIV2K_train_HR/{i:04d}.png": _encode_png(32, 32, seed=i)
            for i in range(1, 3)
        },
    )
    lq = _write_store_zip(
        tmp_path / "lq.zip",
        {f"{lq_dir}/{i:04d}x4.png": _encode_png(8, 8, seed=5 + i) for i in range(1, 3)},
    )
    return gt, lq


@pytest.mark.parametrize(
    "lq_dir",
    ["DIV2K_train_LR_bicubic/X4", "DIV2K_train_LR_unknown/X4"],
)
def test_div2k_names_pair_through_filename_tmpl(tmp_path: Path, lq_dir: str) -> None:
    gt, lq = _div2k_zips(tmp_path, lq_dir)
    assert _pair_names(_tmpl_ds(gt, lq, "{}x4")) == [
        ("0001.png", "0001x4.png"),
        ("0002.png", "0002x4.png"),
    ]


def test_filename_tmpl_rejected_wrapper_raises_with_hint(tmp_path: Path) -> None:
    # train vs valid names different content, so the wrappers are not stripped
    gt, lq = _div2k_zips(tmp_path, "DIV2K_valid_LR_bicubic/X4")
    with pytest.raises(ValueError, match="files are missing") as excinfo:
        _tmpl_ds(gt, lq, "{}x4")
    assert "were not stripped" in str(excinfo.value)


def _tmpl_side(
    tmp_path: Path, name: str, as_zip: bool, files: dict[str, bytes]
) -> Path:
    if as_zip:
        return _write_store_zip(tmp_path / f"{name}.zip", files)
    folder = tmp_path / name
    for rel, data in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(data)
    return folder


_ZIP_SIDES = pytest.mark.parametrize(
    ("gt_zip", "lq_zip"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["folders", "gt_zip", "lq_zip", "both_zip"],
)


@_ZIP_SIDES
def test_filename_tmpl_ignores_non_image_files(
    tmp_path: Path, gt_zip: bool, lq_zip: bool, caplog: pytest.LogCaptureFixture
) -> None:
    gt_files = {f"{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(1, 4)}
    gt_files["Thumbs.db"] = b"thumbnail cache"
    gt_files["readme.txt"] = b"notes"
    gt = _tmpl_side(tmp_path, "gt", gt_zip, gt_files)
    lq_files = {f"{i:04d}x4.png": _encode_png(8, 8, seed=i) for i in range(1, 4)}
    lq_files["Thumbs.db"] = b"thumbnail cache"
    lq = _tmpl_side(tmp_path, "lq", lq_zip, lq_files)
    assert _pair_names(_tmpl_ds(gt, lq, "{}x4")) == [
        (f"{i:04d}.png", f"{i:04d}x4.png") for i in range(1, 4)
    ]
    assert "Skipping" not in caplog.text


@_ZIP_SIDES
def test_filename_tmpl_skips_unpaired_gt_with_one_warning(
    tmp_path: Path, gt_zip: bool, lq_zip: bool, caplog: pytest.LogCaptureFixture
) -> None:
    gt = _tmpl_side(
        tmp_path,
        "gt",
        gt_zip,
        {f"{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(4)},
    )
    lq = _tmpl_side(
        tmp_path,
        "lq",
        lq_zip,
        {f"{i:04d}x4.png": _encode_png(8, 8, seed=i) for i in range(2)},
    )
    assert _pair_names(_tmpl_ds(gt, lq, "{}x4")) == [
        ("0000.png", "0000x4.png"),
        ("0001.png", "0001x4.png"),
    ]
    warnings = [r.getMessage() for r in caplog.records if "Skipping" in r.getMessage()]
    assert len(warnings) == 1
    assert "Skipping 2 of 4 gt files" in warnings[0]
    assert "0002x4, 0003x4" in warnings[0]


@_ZIP_SIDES
def test_filename_tmpl_raises_when_nothing_pairs(
    tmp_path: Path, gt_zip: bool, lq_zip: bool
) -> None:
    gt = _tmpl_side(
        tmp_path,
        "gt",
        gt_zip,
        {f"{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(3)},
    )
    lq = _tmpl_side(
        tmp_path,
        "lq",
        lq_zip,
        {f"{i:04d}x4.png": _encode_png(8, 8, seed=i) for i in range(3)},
    )
    with pytest.raises(ValueError, match="3 files are missing"):
        _tmpl_ds(gt, lq, "{}x2")


@pytest.fixture
def app_log(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> pytest.LogCaptureFixture:
    """caplog that also sees the traiNNer logger, which doesn't propagate once
    another test has set it up."""
    from traiNNer.utils.logger import get_root_logger

    monkeypatch.setattr(get_root_logger(), "propagate", True)
    return caplog


def _vips_bytes(tmp_path: Path, w: int, h: int, seed: int) -> bytes:
    """A real libvips .v file."""
    import pyvips

    rng = np.random.default_rng(seed)
    path = tmp_path / f"_v{seed}_{w}x{h}.v"
    pyvips.Image.new_from_array(
        rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    ).write_to_file(str(path))
    data = path.read_bytes()
    path.unlink()
    return data


@pytest.mark.parametrize("tmpl", ["{}", "{}x4"])
def test_vips_files_pair_and_load_from_folders(tmp_path: Path, tmpl: str) -> None:
    # .v files from scripts/convert_to_vips.py are images, not junk to filter out
    suffix = "" if tmpl == "{}" else "x4"
    gt = _tmpl_side(
        tmp_path,
        "gt",
        False,
        {f"{i:04d}.v": _vips_bytes(tmp_path, 64, 64, i) for i in range(1, 4)},
    )
    lq = _tmpl_side(
        tmp_path,
        "lq",
        False,
        {
            f"{i:04d}{suffix}.v": _vips_bytes(tmp_path, 16, 16, 10 + i)
            for i in range(1, 4)
        },
    )
    ds = _tmpl_ds(gt, lq, tmpl)
    assert _pair_names(ds) == [
        (f"{i:04d}.v", f"{i:04d}{suffix}.v") for i in range(1, 4)
    ]
    sample = ds[0]
    assert "gt" in sample
    assert "lq" in sample
    assert tuple(sample["gt"].shape) == (3, 16, 16)
    assert tuple(sample["lq"].shape) == (3, 4, 4)


@pytest.mark.parametrize(
    ("gt_zip", "lq_zip"), [(True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("tmpl", ["{}", "{}x4"])
def test_vips_files_in_a_zip_are_rejected_at_startup(
    tmp_path: Path, gt_zip: bool, lq_zip: bool, tmpl: str
) -> None:
    # libvips reads .v from a file, not from a buffer, so a .v inside a zip
    # could be paired but never loaded
    suffix = "" if tmpl == "{}" else "x4"
    gt = _tmpl_side(
        tmp_path,
        "gt",
        gt_zip,
        {f"{i:04d}.v": _vips_bytes(tmp_path, 64, 64, i) for i in range(1, 4)},
    )
    lq = _tmpl_side(
        tmp_path,
        "lq",
        lq_zip,
        {
            f"{i:04d}{suffix}.v": _vips_bytes(tmp_path, 16, 16, 10 + i)
            for i in range(1, 4)
        },
    )
    with pytest.raises(ValueError, match=r"a file in libvips' \.v format"):
        _tmpl_ds(gt, lq, tmpl)


def test_dot_vips_files_pair_in_folders_and_are_rejected_in_zips(
    tmp_path: Path,
) -> None:
    # .vips is the same libvips format under its other name
    gt_files = {f"{i:04d}.vips": _vips_bytes(tmp_path, 64, 64, i) for i in range(3)}
    lq_files = {
        f"{i:04d}.vips": _vips_bytes(tmp_path, 16, 16, 10 + i) for i in range(3)
    }
    gt = _tmpl_side(tmp_path, "gt", False, gt_files)
    lq = _tmpl_side(tmp_path, "lq", False, lq_files)
    assert len(_tmpl_ds(gt, lq, "{}")) == 3
    lq_zip = _tmpl_side(tmp_path, "lq_zip", True, lq_files)
    with pytest.raises(ValueError, match=r"a file in libvips' \.v format"):
        _tmpl_ds(gt, lq_zip, "{}")


def test_vips_files_in_a_video_zip_are_rejected(tmp_path: Path) -> None:
    frames = {f"scene1_{i:04d}.v": _vips_bytes(tmp_path, 16, 16, i) for i in range(3)}
    lr_zip = _write_store_zip(tmp_path / "vid_lr.zip", frames)
    with pytest.raises(ValueError, match=r"a file in libvips' \.v format"):
        SingleVideoDataset(
            DatasetOptions(
                name="VipsVideoZip",
                type="SingleVideoDataset",
                dataroot_lq=[str(lr_zip)],
                scale=2,
                clip_size=3,
                phase="val",
            )
        )


@_ZIP_SIDES
@pytest.mark.parametrize("tmpl", ["{}", "{}x4"])
def test_an_unfamiliar_extension_still_pairs(
    tmp_path: Path, gt_zip: bool, lq_zip: bool, tmpl: str
) -> None:
    # the loader reads images by their content, so a PNG named .dat pairs and
    # loads as before; only sidecar files such as Thumbs.db are left out
    suffix = "" if tmpl == "{}" else "x4"
    gt_files = {f"{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(1, 3)}
    gt_files["0003.dat"] = _encode_png(32, 32, seed=3)
    gt_files["Thumbs.db"] = b"thumbnail cache"
    lq_files = {f"{i:04d}{suffix}.png": _encode_png(8, 8, seed=i) for i in range(1, 3)}
    lq_files[f"0003{suffix}.dat"] = _encode_png(8, 8, seed=3)
    gt = _tmpl_side(tmp_path, "gt", gt_zip, gt_files)
    lq = _tmpl_side(tmp_path, "lq", lq_zip, lq_files)
    ds = _tmpl_ds(gt, lq, tmpl)
    assert _pair_names(ds) == [
        ("0001.png", f"0001{suffix}.png"),
        ("0002.png", f"0002{suffix}.png"),
        ("0003.dat", f"0003{suffix}.dat"),
    ]
    sample = ds[2]
    assert "gt" in sample
    assert tuple(sample["gt"].shape) == (3, 16, 16)


@_ZIP_SIDES
@pytest.mark.parametrize(
    ("tmpl", "gt_extra", "lq_extra"),
    [
        # a photo tool's .xmp next to each HR image: not a second HR image
        ("{}x4", True, False),
        # next to each LR image: doesn't take the LR image's stem
        ("{}x4", False, True),
        # with "{}", on one side or both
        ("{}", True, False),
        ("{}", True, True),
    ],
)
def test_a_file_next_to_an_image_with_the_same_stem_doesnt_pair(
    tmp_path: Path,
    gt_zip: bool,
    lq_zip: bool,
    tmpl: str,
    gt_extra: bool,
    lq_extra: bool,
) -> None:
    suffix = "" if tmpl == "{}" else "x4"
    gt_files: dict[str, bytes] = {}
    lq_files: dict[str, bytes] = {}
    for i in range(1, 4):
        gt_files[f"{i:04d}.png"] = _encode_png(32, 32, seed=i)
        lq_files[f"{i:04d}{suffix}.png"] = _encode_png(8, 8, seed=i)
        if gt_extra:
            gt_files[f"{i:04d}.xmp"] = b"<x:xmpmeta/>"
        if lq_extra:
            lq_files[f"{i:04d}{suffix}.xmp"] = b"<x:xmpmeta/>"
    gt = _tmpl_side(tmp_path, "gt", gt_zip, gt_files)
    lq = _tmpl_side(tmp_path, "lq", lq_zip, lq_files)
    assert _pair_names(_tmpl_ds(gt, lq, tmpl)) == [
        (f"{i:04d}.png", f"{i:04d}{suffix}.png") for i in range(1, 4)
    ]


def test_two_images_with_one_stem_pair_as_before(tmp_path: Path) -> None:
    # unchanged: with a template both images pair with the one LR image, and
    # with "{}" the later name pairs
    gt_files = {"0001.jpg": _encode_png(32, 32, seed=1)}
    gt_files["0001.png"] = _encode_png(32, 32, seed=2)
    gt = _tmpl_side(tmp_path, "gt", False, gt_files)
    lq = _tmpl_side(tmp_path, "lq", False, {"0001x4.png": _encode_png(8, 8, seed=1)})
    assert _pair_names(_tmpl_ds(gt, lq, "{}x4")) == [
        ("0001.jpg", "0001x4.png"),
        ("0001.png", "0001x4.png"),
    ]
    lq_plain = _tmpl_side(
        tmp_path, "lq_plain", False, {"0001.png": _encode_png(8, 8, seed=1)}
    )
    assert _pair_names(_tmpl_ds(gt, lq_plain, "{}")) == [("0001.png", "0001.png")]


def test_folder_pairing_does_not_depend_on_listing_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Linux filesystems list a folder in no particular order; reversing the
    # listing must not change which of two same-stem images pairs
    from traiNNer.data import data_util

    listing = data_util.scandir

    def reversed_scandir(*args: object, **kwargs: object) -> list[str]:
        return sorted(listing(*args, **kwargs), reverse=True)  # pyright: ignore[reportArgumentType]

    gt_files = {"0001.jpg": _encode_png(32, 32, seed=1)}
    gt_files["0001.png"] = _encode_png(32, 32, seed=2)
    gt = _tmpl_side(tmp_path, "gt", False, gt_files)
    lq = _tmpl_side(tmp_path, "lq", False, {"0001.png": _encode_png(8, 8, seed=1)})
    monkeypatch.setattr(data_util, "scandir", reversed_scandir)
    assert _pair_names(_tmpl_ds(gt, lq, "{}")) == [("0001.png", "0001.png")]


def test_sidecars_in_a_subfolder_are_left_out(tmp_path: Path) -> None:
    # folder scans on Windows give sub\README, which must still count as one
    gt_files = {f"sub/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(1, 3)}
    gt_files["sub/README"] = b"notes"
    gt_files["sub/LICENSE"] = b"license"
    lq_files = {f"sub/{i:04d}.png": _encode_png(8, 8, seed=i) for i in range(1, 3)}
    gt = _tmpl_side(tmp_path, "gt", False, gt_files)
    lq = _tmpl_side(tmp_path, "lq", False, lq_files)
    assert len(_tmpl_ds(gt, lq, "{}")) == 2


def test_a_dataset_without_familiar_extensions_pairs_with_a_warning(
    tmp_path: Path, app_log: pytest.LogCaptureFixture
) -> None:
    gt = _tmpl_side(
        tmp_path,
        "gt",
        False,
        {f"{i:04d}.dat": _encode_png(32, 32, seed=i) for i in range(1, 3)},
    )
    lq = _tmpl_side(
        tmp_path,
        "lq",
        False,
        {f"{i:04d}x4.dat": _encode_png(8, 8, seed=i) for i in range(1, 3)},
    )
    assert len(_tmpl_ds(gt, lq, "{}x4")) == 2
    warnings = [m for m in app_log.messages if "familiar image extension" in m]
    assert len(warnings) == 2  # one per side


@_ZIP_SIDES
def test_a_caption_next_to_each_lr_image_is_not_paired(
    tmp_path: Path, gt_zip: bool, lq_zip: bool
) -> None:
    # 0001x4.txt sorts after 0001x4.png and used to take its stem
    gt = _tmpl_side(
        tmp_path,
        "gt",
        gt_zip,
        {f"{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(1, 3)},
    )
    lq_files: dict[str, bytes] = {}
    for i in range(1, 3):
        lq_files[f"{i:04d}x4.png"] = _encode_png(8, 8, seed=i)
        lq_files[f"{i:04d}x4.txt"] = b"a caption"
        lq_files[f"{i:04d}x4.yaml"] = b"tags: []"
    lq = _tmpl_side(tmp_path, "lq", lq_zip, lq_files)
    assert _pair_names(_tmpl_ds(gt, lq, "{}x4")) == [
        (f"{i:04d}.png", f"{i:04d}x4.png") for i in range(1, 3)
    ]


@_ZIP_SIDES
def test_plain_names_ignore_non_image_files_on_either_side(
    tmp_path: Path, gt_zip: bool, lq_zip: bool
) -> None:
    # with "{}", a Thumbs.db on only one side used to count as a missing file
    gt_files = {f"{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(1, 4)}
    gt_files["Thumbs.db"] = b"thumbnail cache"
    lq_files = {f"{i:04d}.png": _encode_png(8, 8, seed=i) for i in range(1, 4)}
    lq_files["readme.txt"] = b"notes"
    gt = _tmpl_side(tmp_path, "gt", gt_zip, gt_files)
    lq = _tmpl_side(tmp_path, "lq", lq_zip, lq_files)
    assert _pair_names(_tmpl_ds(gt, lq, "{}")) == [
        (f"{i:04d}.png", f"{i:04d}.png") for i in range(1, 4)
    ]


@pytest.mark.parametrize("tmpl", ["{}", "{}x4"])
def test_stray_root_image_is_named_in_the_error(tmp_path: Path, tmpl: str) -> None:
    # cover.jpg at the LQ zip root keeps LR/x4/ from being detected as a wrapper
    gt = _write_store_zip(
        tmp_path / "gt.zip",
        {f"HR/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(2)},
    )
    suffix = "" if tmpl == "{}" else "x4"
    lq_files = {
        f"LR/x4/{i:04d}{suffix}.png": _encode_png(8, 8, seed=i) for i in range(2)
    }
    lq_files["cover.jpg"] = _encode_png(8, 8, seed=9)
    lq = _write_store_zip(tmp_path / "lq.zip", lq_files)
    with pytest.raises(ValueError, match="files are missing") as excinfo:
        _tmpl_ds(gt, lq, tmpl)
    message = str(excinfo.value)
    assert "1 image file(s) at the top level (cover.jpg)" in message
    assert "'LR/x4/' wasn't detected as a wrapper folder" in message

    # without the cover image, the same zips pair
    del lq_files["cover.jpg"]
    lq = _write_store_zip(tmp_path / "lq_clean.zip", lq_files)
    assert len(_tmpl_ds(gt, lq, tmpl)) == 2


def test_stray_hint_counts_pairs_not_completeness(
    tmp_path: Path, app_log: pytest.LogCaptureFixture
) -> None:
    # The top-level images are the dataset. Stripping hr/ would pair both of its
    # two files, but only those two, against three top-level pairs.
    gt_files = {f"{i:04d}.png": _encode_png(32, 32, seed=i) for i in (1, 2, 3, 9)}
    gt_files.update({f"hr/{i:04d}.png": _encode_png(32, 32, seed=i) for i in (7, 8)})
    gt = _write_store_zip(tmp_path / "gt.zip", gt_files)
    lq = _write_store_zip(
        tmp_path / "lq.zip",
        {f"{i:04d}x4.png": _encode_png(8, 8, seed=i) for i in (1, 2, 3, 7, 8)},
    )
    assert _pair_names(_tmpl_ds(gt, lq, "{}x4")) == [
        (f"{i:04d}.png", f"{i:04d}x4.png") for i in (1, 2, 3)
    ]
    assert any("Skipping 3 of 6 gt files" in m for m in app_log.messages)


def test_stray_hint_when_stripping_pairs_every_file(tmp_path: Path) -> None:
    # cover.jpg keeps hr/ from being a wrapper; stripping it pairs the same three
    # files, but leaves nothing unpaired, so the hint still applies
    gt_files = {f"hr/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(1, 4)}
    gt_files["cover.jpg"] = _encode_png(32, 32, seed=9)
    gt = _write_store_zip(tmp_path / "gt.zip", gt_files)
    lq = _write_store_zip(
        tmp_path / "lq.zip",
        {f"hr/{i:04d}.png": _encode_png(32, 32, seed=i) for i in range(1, 4)},
    )
    with pytest.raises(ValueError, match="files are missing") as excinfo:
        _tmpl_ds(gt, lq, "{}")
    assert "'hr/' wasn't detected as a wrapper folder" in str(excinfo.value)


def test_no_wrapper_hint_when_wrappers_match(tmp_path: Path) -> None:
    # hr/ vs lr/ may be stripped, but the filenames themselves do not pair
    gt = _write_store_zip(
        tmp_path / "gt.zip", {"hr/0001.png": _encode_png(32, 32, seed=1)}
    )
    lq = _write_store_zip(
        tmp_path / "lq.zip", {"lr/0002.png": _encode_png(16, 16, seed=2)}
    )
    with pytest.raises(ValueError, match="files are missing") as excinfo:
        _paired_ds(gt, lq)
    assert "not stripped" not in str(excinfo.value)

    # the same for a wrapped zip against a plain folder
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "0002.png").write_bytes(_encode_png(16, 16, seed=2))
    with pytest.raises(ValueError, match="files are missing") as excinfo:
        _paired_ds(gt, plain)
    assert "not stripped" not in str(excinfo.value)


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


def test_zip_pair_sizes_are_checked_at_build(tmp_path: Path) -> None:
    hr_zip = _write_store_zip(
        tmp_path / "hr.zip",
        {"0001.png": _encode_png(64, 64, seed=1), "0002.png": _encode_png(66, 64)},
    )
    lr_zip = _write_store_zip(
        tmp_path / "lr.zip",
        {"0001.png": _encode_png(32, 32, seed=2), "0002.png": _encode_png(32, 32)},
    )
    opt = DatasetOptions(
        name="ZipSizes",
        type="PairedImageDataset",
        dataroot_gt=[str(hr_zip)],
        dataroot_lq=[str(lr_zip)],
        scale=2,
        gt_size=32,
        phase="train",
    )
    with pytest.raises(ValueError) as info:
        PairedImageDataset(opt)
    message = str(info.value)
    assert "1 of 2 training pairs" in message
    assert f"HR 66x64 is not 2x LR 32x32: LR {lr_zip}/0002.png" in message
    # the main process doesn't keep the archive open after the check
    assert not get_zip_handle(str(hr_zip)).is_open


@pytest.mark.parametrize("ext", [".png", ".jpg", ".webp", ".tif"])
def test_zip_image_size_from_a_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str
) -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(48, 80, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(ext, img)
    assert ok
    zip_path = _write_store_zip(tmp_path / "hr.zip", {f"a{ext}": buf.tobytes()})
    # Too few bytes for some headers, which then read the whole member.
    monkeypatch.setattr(img_util, "ZIP_HEADER_BYTES", 64)
    assert img_util.vips_image_size(make_zip_path(str(zip_path), f"a{ext}")) == (
        80,
        48,
    )


def test_paths_from_folder_zip_leaves_out_sidecar_files(tmp_path: Path) -> None:
    zp = tmp_path / "hr.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("0001.png", _encode_png(8, 8))
        zf.writestr("0001.txt", b"a caption")
        zf.writestr("sub/0002.png", _encode_png(8, 8, seed=1))
        zf.writestr("sub/Thumbs.db", b"")
    assert paths_from_folder(str(zp)) == [
        make_zip_path(str(zp), "0001.png"),
        make_zip_path(str(zp), "sub/0002.png"),
    ]


def test_dot_folders_in_zips_are_skipped_like_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    png = _encode_png(16, 16, seed=40)
    files = {
        "a.png": png,
        "sub/b.png": png,
        "._a.png": b"AppleDouble",
        ".cache/b.png": png,
        "sub/.thumbs/t.png": png,
    }
    zp = _write_store_zip(tmp_path / "imgs.zip", files)
    folder = tmp_path / "imgs"
    for rel, data in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(data)
    on_disk = [
        Path(p).relative_to(folder).as_posix() for p in paths_from_folder(str(folder))
    ]
    in_zip = [p.split("imgs.zip/", 1)[1] for p in paths_from_folder(str(zp))]
    assert in_zip == on_disk == ["a.png", "sub/b.png"]

    # an index cached by an earlier version, which kept dot folders, is rebuilt
    close_zip_handles()
    for index in Path(zip_index_cache_dir()).glob("*.bin"):
        index.unlink()
    magic, is_hidden = zip_util._INDEX_MAGIC, zip_util.is_hidden  # noqa: SLF001
    monkeypatch.setattr(zip_util, "_INDEX_MAGIC", b"TRZIDX01")
    monkeypatch.setattr(
        zip_util, "is_hidden", lambda name: posixpath.basename(name).startswith(".")
    )
    old = list_zip_members(str(zp))
    assert old == [".cache/b.png", "a.png", "sub/.thumbs/t.png", "sub/b.png"]
    close_zip_handles()
    monkeypatch.setattr(zip_util, "_INDEX_MAGIC", magic)
    monkeypatch.setattr(zip_util, "is_hidden", is_hidden)
    assert list_zip_members(str(zp)) == ["a.png", "sub/b.png"]
