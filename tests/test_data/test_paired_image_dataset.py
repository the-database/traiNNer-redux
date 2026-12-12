import logging
import pickle
import random
from os import path as osp
from pathlib import Path
from typing import Any

import cv2
import msgspec
import numpy as np
import pytest
import torch
from PIL import Image
from traiNNer.data.data_util import paired_paths_from_lmdb
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.utils.img_util import img2rgb, vipsimfrompath
from traiNNer.utils.options import derive_train_patch_size
from traiNNer.utils.redux_options import DatasetOptions


def test_pairedimagedataset() -> None:
    """Test dataset: PairedImageDataset"""

    opt_str = r"""
name: Test
type: PairedImageDataset
dataroot_gt: [
datasets/val/dataset1/hr,
datasets/val/dataset1/hr2,
]
dataroot_lq: [
datasets/val/dataset1/lr,
datasets/val/dataset1/lr2
]
filename_tmpl: '{}'
io_backend:
    type: disk

scale: 4
mean: [0.5, 0.5, 0.5]
std: [0.5, 0.5, 0.5]
gt_size: 128
use_hflip: true
use_rot: true

phase: train
"""
    image_names = (7, 8, 9)
    opt = msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)

    dataset = PairedImageDataset(opt)
    assert dataset.io_backend_opt["type"] == "disk"  # io backend
    assert len(dataset) == 3  # whether to read correct meta info
    assert dataset.mean == [0.5, 0.5, 0.5]

    # ------------------ test scan folder mode -------------------- #
    opt.io_backend = {"type": "disk"}
    dataset = PairedImageDataset(opt)
    assert dataset.io_backend_opt["type"] == "disk"  # io backend
    assert len(dataset) == 3  # whether to correctly scan folders

    # test __getitem__
    result = dataset.__getitem__(0)
    # check returned keys
    expected_keys = ["lq", "gt", "lq_path", "gt_path"]
    assert set(expected_keys).issubset(set(result.keys()))
    # check shape and contents
    assert (
        "gt" in result
        and "lq" in result
        and "lq_path" in result
        and "gt_path" in result
    )
    assert result["gt"].shape == (3, 128, 128)
    assert result["lq"].shape == (3, 32, 32)
    assert osp.normpath(result["lq_path"]) in {
        osp.normpath(f"datasets/val/dataset1/lr/{x:04d}.png") for x in image_names
    }
    assert osp.normpath(result["gt_path"]) in {
        osp.normpath(f"datasets/val/dataset1/hr/{x:04d}.png") for x in image_names
    }

    # ------------------ test lmdb backend and with y channel-------------------- #
    # TODO
    # opt["dataroot_gt"] = "tests/data/gt.lmdb"
    # opt["dataroot_lq"] = "tests/data/lq.lmdb"
    # opt["io_backend"] = {"type": "lmdb"}
    # opt["color"] = "y"
    # opt["mean"] = [0.5]
    # opt["std"] = [0.5]

    # dataset = PairedImageDataset(opt)
    # assert dataset.io_backend_opt["type"] == "lmdb"  # io backend
    # assert len(dataset) == 2  # whether to read correct meta info
    # assert dataset.std == [0.5]

    # # test __getitem__
    # result = dataset.__getitem__(1)
    # # check returned keys
    # expected_keys = ["lq", "gt", "lq_path", "gt_path"]
    # assert set(expected_keys).issubset(set(result.keys()))
    # # check shape and contents
    # assert (
    #     "gt" in result
    #     and "lq" in result
    #     and "lq_path" in result
    #     and "gt_path" in result
    # )
    # assert result["gt"].shape == (1, 128, 128)
    # assert result["lq"].shape == (1, 32, 32)
    # assert result["lq_path"] == "comic"
    # assert result["gt_path"] == "comic"

    # ------------------ test case: val/test mode -------------------- #
    # TODO
    # opt["phase"] = "test"
    # opt["io_backend"] = {"type": "lmdb"}
    # dataset = PairedImageDataset(opt)

    # # test __getitem__
    # result = dataset.__getitem__(0)
    # # check returned keys
    # expected_keys = ["lq", "gt", "lq_path", "gt_path"]
    # assert set(expected_keys).issubset(set(result.keys()))
    # # check shape and contents
    # assert (
    #     "gt" in result
    #     and "lq" in result
    #     and "lq_path" in result
    #     and "gt_path" in result
    # )
    # assert result["gt"].shape == (1, 480, 492)
    # assert result["lq"].shape == (1, 120, 123)
    # assert result["lq_path"] == "baboon"
    # assert result["gt_path"] == "baboon"


def test_meta_info_pairs_every_folder(tmp_path: Path) -> None:
    """A meta_info file lists GT names; each name is paired in every dataroot pair."""
    rng = np.random.default_rng(0)
    names = ("0001", "0002")
    gt_folders, lq_folders = [], []
    for i in range(3):
        hr, lr = tmp_path / f"hr{i}", tmp_path / f"lr{i}"
        hr.mkdir()
        lr.mkdir()
        for name in names:
            cv2.imwrite(
                str(hr / f"{name}.png"),
                rng.integers(0, 256, size=(16, 24, 3), dtype=np.uint8),
            )
            cv2.imwrite(
                str(lr / f"{name}x2.png"),
                rng.integers(0, 256, size=(8, 12, 3), dtype=np.uint8),
            )
        gt_folders.append(str(hr))
        lq_folders.append(str(lr))
    meta_info = tmp_path / "meta_info.txt"
    meta_info.write_text("".join(f"{name}.png (16,24,3)\n" for name in names))

    opt = DatasetOptions(
        name="Test",
        type="PairedImageDataset",
        dataroot_gt=gt_folders,
        dataroot_lq=lq_folders,
        meta_info=str(meta_info),
        filename_tmpl="{}x2",
        scale=2,
        phase="val",
    )
    dataset = PairedImageDataset(opt)

    assert dataset.paths == [
        {
            "lq_path": osp.join(lq, f"{name}x2.png"),
            "gt_path": osp.join(gt, f"{name}.png"),
        }
        for lq, gt in zip(lq_folders, gt_folders, strict=True)
        for name in names
    ]
    result = dataset[len(dataset) - 1]
    assert "lq" in result and "gt" in result
    assert "lq_path" in result and "gt_path" in result
    assert result["lq_path"] == osp.join(lq_folders[-1], f"{names[-1]}x2.png")
    assert result["gt_path"] == osp.join(gt_folders[-1], f"{names[-1]}.png")
    assert result["lq"].shape == (3, 8, 12)
    assert result["gt"].shape == (3, 16, 24)


def test_lmdb_paths_use_full_keys(tmp_path: Path) -> None:
    """paired_paths_from_lmdb names its path keys after the full lq/gt keys
    and joins each LMDB folder with the image key."""
    gt_folders, lq_folders = [], []
    for i in range(3):
        for prefix, folders in (("hr", gt_folders), ("lr", lq_folders)):
            folder = tmp_path / f"{prefix}{i}.lmdb"
            folder.mkdir()
            (folder / "meta_info.txt").write_text(f"img{i}.png (8,8,3) 1\n")
            folders.append(str(folder))

    paths = paired_paths_from_lmdb((lq_folders, gt_folders), ("lq", "gt"))

    assert paths == [
        {"lq_path": f"{lq_folders[i]}/img{i}", "gt_path": f"{gt_folders[i]}/img{i}"}
        for i in range(3)
    ]


def make_rect_dataset(
    tmp_path: Path, lq_size: tuple[int, int], use_rot: bool = True
) -> PairedImageDataset:
    """A 48x32 LR / 96x64 HR pair at scale 2, so 90 degree rotation changes the shape."""
    rng = np.random.default_rng(0)
    for folder, (w, h) in (("lr", (48, 32)), ("hr", (96, 64))):
        (tmp_path / folder).mkdir()
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / folder / "0001.png"), img)

    opt = DatasetOptions(
        name="Test",
        type="PairedImageDataset",
        dataroot_gt=[str(tmp_path / "hr")],
        dataroot_lq=[str(tmp_path / "lr")],
        scale=2,
        lq_size=lq_size,
        use_hflip=True,
        use_rot=use_rot,
        phase="train",
    )
    derive_train_patch_size(opt, 2, high_order_degradation=False)
    return PairedImageDataset(opt)


def test_rectangular_crop_is_width_by_height(tmp_path: Path) -> None:
    dataset = make_rect_dataset(tmp_path, (16, 8))
    for _ in range(20):
        result = dataset[0]
        assert "lq" in result and "gt" in result
        assert result["lq"].shape == (3, 8, 16)
        assert result["gt"].shape == (3, 16, 32)


def test_full_frame_crop_skips_rotation(tmp_path: Path) -> None:
    dataset = make_rect_dataset(tmp_path, (48, 32))
    for _ in range(30):
        result = dataset[0]
        assert "lq" in result and "gt" in result
        assert result["lq"].shape == (3, 32, 48)
        assert result["gt"].shape == (3, 64, 96)


def test_decoded_cache_preserves_random_crops_and_worker_budget() -> None:
    opt = DatasetOptions(
        name="cache",
        type="PairedImageDataset",
        dataroot_gt=["datasets/train/dataset1/hr"],
        dataroot_lq=["datasets/train/dataset1/lr"],
        scale=4,
        gt_size=(128, 64),
        phase="train",
    )
    reference = PairedImageDataset(opt)
    cached = PairedImageDataset(msgspec.structs.replace(opt, decoded_cache_mib=1))
    previous = random.getstate()
    try:
        for seed, index in enumerate([0, 0, 1, 0]):
            random.seed(seed)
            expected = reference[index]
            random.seed(seed)
            actual = cached[index]
            assert (
                "lq" in actual
                and "lq" in expected
                and "gt" in actual
                and "gt" in expected
            )
            torch.testing.assert_close(actual["lq"], expected["lq"], atol=0, rtol=0)
            torch.testing.assert_close(actual["gt"], expected["gt"], atol=0, rtol=0)
            assert 0 < cached._decoded_bytes <= 2**20  # noqa: SLF001
    finally:
        random.setstate(previous)
    worker = pickle.loads(pickle.dumps(cached))
    assert not worker._decoded  # noqa: SLF001
    assert worker[0]["lq"].shape == (3, 16, 32)


def test_decoded_cache_skips_v_files(tmp_path: Path) -> None:
    # a .v crop reads only its own pixels; caching would copy the whole image
    roots = {}
    for side in ("hr", "lr"):
        dst = tmp_path / side
        dst.mkdir()
        for png in sorted(Path(f"datasets/train/dataset1/{side}").glob("*.png")):
            img: Any = vipsimfrompath(str(png))
            img.vipssave(str(dst / f"{png.stem}.v"))
        roots[side] = [str(dst)]
    opt = DatasetOptions(
        name="v",
        type="PairedImageDataset",
        dataroot_gt=roots["hr"],
        dataroot_lq=roots["lr"],
        scale=4,
        gt_size=64,
        phase="train",
        decoded_cache_mib=256,
    )
    dataset = PairedImageDataset(opt)
    reference = PairedImageDataset(msgspec.structs.replace(opt, decoded_cache_mib=0))
    previous = random.getstate()
    try:
        for seed in range(3):
            random.seed(seed)
            expected = reference[0]
            random.seed(seed)
            actual = dataset[0]
            assert "gt" in actual and "gt" in expected
            torch.testing.assert_close(actual["gt"], expected["gt"], atol=0, rtol=0)
    finally:
        random.setstate(previous)
    assert not dataset._decoded  # noqa: SLF001
    assert dataset._decoded_bytes == 0  # noqa: SLF001


def test_corrupt_cached_image_names_its_file(tmp_path: Path) -> None:
    dataset = PairedImageDataset(
        DatasetOptions(
            name="broken",
            type="PairedImageDataset",
            phase="train",
            scale=4,
            gt_size=64,
            dataroot_gt=["datasets/train/dataset1/hr"],
            dataroot_lq=["datasets/train/dataset1/lr"],
            decoded_cache_mib=32,
        )
    )
    path = tmp_path / "truncated.png"
    data = Path(dataset.paths[0]["gt_path"]).read_bytes()
    path.write_bytes(data[: len(data) // 2])
    dataset.paths[0]["gt_path"] = str(path)
    with pytest.raises(OSError, match=r"truncated\.png"):
        dataset[0]


def test_gray_alpha_png_loads_without_error(tmp_path: Path) -> None:
    gray = np.full((16, 16), 128, dtype=np.uint8)
    alpha = np.full((16, 16), 200, dtype=np.uint8)
    la_img = Image.fromarray(np.stack([gray, alpha], axis=-1), mode="LA")
    png_path = tmp_path / "gray_alpha.png"
    la_img.save(png_path)

    vips_img = vipsimfrompath(str(png_path))
    rgb = img2rgb(vips_img.numpy())
    assert rgb.shape == (16, 16, 3)


@pytest.mark.parametrize("vips_format", ["uchar", "ushort", "short", "int", "float"])
@pytest.mark.parametrize("bands", [1, 3])
def test_vipsimfrompath_matches_always_transforming(
    tmp_path: Path, vips_format: str, bands: int
) -> None:
    # Master ran icc_transform on every image. Skipping it must give the same pixels
    # and dtype once img2rgb has run (plain gray stays 1 band until then), including
    # for float and signed-int TIFFs tagged sRGB/b-w, which the transform converts
    # to uchar.
    import pyvips

    # pyvips's generated methods aren't typed
    vips_image: Any = pyvips.Image
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 200, size=(8, 8, bands)).astype(np.float32)
    if vips_format == "float":
        arr /= 255.0
    img: Any = vips_image.new_from_array(arr).cast(vips_format)
    img = img.copy(interpretation="srgb" if bands == 3 else "b-w")
    path = tmp_path / f"img_{vips_format}_{bands}.tif"
    img.tiffsave(str(path))

    master: Any = vips_image.new_from_file(str(path), access="sequential", fail=True)
    depth = 16 if master.format in ["ushort", "short"] else 8
    master = master.icc_transform("srgb", depth=depth)

    loaded: Any = vipsimfrompath(str(path))
    actual = img2rgb(loaded.numpy())
    expected = img2rgb(master.numpy())
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


SAMPLE = Path(__file__).resolve().parents[2] / "datasets" / "train" / "dataset1"


def _write_pairs(root: Path, sizes: list[tuple[int, int, int, int]]) -> Path:
    """One PNG pair per (lr_w, lr_h, hr_w, hr_h), in root/lr and root/hr."""
    for folder in ("lr", "hr"):
        (root / folder).mkdir(parents=True)
    for i, (lr_w, lr_h, hr_w, hr_h) in enumerate(sizes):
        for folder, (w, h) in (("lr", (lr_w, lr_h)), ("hr", (hr_w, hr_h))):
            img = np.full((h, w, 3), 128, dtype=np.uint8)
            cv2.imwrite(str(root / folder / f"{i:04d}.png"), img)
    return root


def _pair_opt(
    root: Path, lq_size: int = 16, phase: str = "train", scale: int = 2
) -> DatasetOptions:
    opt = DatasetOptions(
        name="Sizes",
        type="PairedImageDataset",
        dataroot_gt=[str(root / "hr")],
        dataroot_lq=[str(root / "lr")],
        scale=scale,
        lq_size=lq_size,
        use_hflip=True,
        use_rot=True,
        phase=phase,
    )
    if phase == "train":
        derive_train_patch_size(opt, scale, high_order_degradation=False)
    return opt


def test_pair_sizes_pass_when_every_crop_fits(tmp_path: Path) -> None:
    # exactly 2x, LR as large as the crop in one dimension, and a rectangle
    root = _write_pairs(tmp_path, [(16, 16, 32, 32), (40, 16, 80, 32)])
    dataset = PairedImageDataset(_pair_opt(root))
    assert len(dataset) == 2
    for i in range(2):
        item = dataset[i]
        assert "lq" in item and item["lq"].shape == (3, 16, 16)


def test_wrong_scale_pair_fails_at_build(tmp_path: Path) -> None:
    root = _write_pairs(tmp_path, [(16, 16, 32, 32), (16, 16, 34, 32)])
    with pytest.raises(ValueError) as info:
        PairedImageDataset(_pair_opt(root))
    message = str(info.value)
    assert "1 of 2 training pairs" in message
    assert "HR 34x32 is not 2x LR 16x16" in message
    assert str(root / "hr" / "0001.png") in message
    assert "0000.png" not in message


def test_small_lr_fails_at_build(tmp_path: Path) -> None:
    root = _write_pairs(tmp_path, [(16, 15, 32, 30)])
    with pytest.raises(ValueError, match=r"LR 16x15 is smaller than the 16x16 LR crop"):
        PairedImageDataset(_pair_opt(root))


def test_unreadable_image_fails_at_build(tmp_path: Path) -> None:
    root = _write_pairs(tmp_path, [(16, 16, 32, 32)])
    (root / "hr" / "0000.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="can't read the image size"):
        PairedImageDataset(_pair_opt(root))


def test_size_error_lists_the_first_pairs(tmp_path: Path) -> None:
    root = _write_pairs(tmp_path, [(16, 16, 30, 30)] * 8)
    with pytest.raises(ValueError) as info:
        PairedImageDataset(_pair_opt(root))
    message = str(info.value)
    assert "8 of 8 training pairs" in message
    assert message.count("is not 2x") == 5
    assert "and 3 more" in message


def test_size_check_can_be_turned_off(tmp_path: Path) -> None:
    root = _write_pairs(tmp_path, [(16, 16, 34, 32)])
    opt = _pair_opt(root)
    opt.check_image_sizes = False
    assert len(PairedImageDataset(opt)) == 1


@pytest.fixture
def app_log(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> pytest.LogCaptureFixture:
    """caplog that also sees the traiNNer logger, which doesn't propagate once
    another test has set it up."""
    from traiNNer.utils.logger import get_root_logger

    monkeypatch.setattr(get_root_logger(), "propagate", True)
    return caplog


def test_size_check_log_names_the_option(
    tmp_path: Path, app_log: pytest.LogCaptureFixture
) -> None:
    root = _write_pairs(tmp_path, [(16, 16, 32, 32)])
    with app_log.at_level(logging.INFO, logger="traiNNer"):
        PairedImageDataset(_pair_opt(root))
    assert "check_image_sizes: false" in app_log.text


def test_validation_pairs_are_not_size_checked(tmp_path: Path) -> None:
    # validation crops HR to scale x LR, so a slightly larger HR works there
    root = _write_pairs(tmp_path, [(8, 8, 18, 17)])
    item = PairedImageDataset(_pair_opt(root, phase="val"))[0]
    assert "gt" in item and item["gt"].shape == (3, 16, 16)


def test_sample_dataset_passes_size_check() -> None:
    opt = DatasetOptions(
        name="Sample",
        type="PairedImageDataset",
        dataroot_gt=[str(SAMPLE / "hr"), str(SAMPLE / "hr2")],
        dataroot_lq=[str(SAMPLE / "lr"), str(SAMPLE / "lr2")],
        scale=4,
        lq_size=128,
        use_hflip=True,
        use_rot=True,
        phase="train",
    )
    derive_train_patch_size(opt, 4, high_order_degradation=False)
    assert len(PairedImageDataset(opt)) == 6
    opt = msgspec.structs.replace(opt, lq_size=129, gt_size=None)
    derive_train_patch_size(opt, 4, high_order_degradation=False)
    with pytest.raises(ValueError, match="6 of 6 training pairs"):
        PairedImageDataset(opt)


def _write_pair(hr: Path, lr: Path, name: str, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for folder, size in ((hr, (16, 24, 3)), (lr, (8, 12, 3))):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, data = cv2.imencode(".png", rng.integers(0, 256, size=size, dtype=np.uint8))
        assert ok
        path.write_bytes(data.tobytes())


def test_meta_info_names_with_spaces_subfolders_and_non_ascii(
    tmp_path: Path,
) -> None:
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    names = ["a b.png", "sub/c.png", "é.png"]
    for name in names:
        _write_pair(hr, lr, name)
    meta_info = tmp_path / "meta_info.txt"
    # one line as create_lmdb.py writes it, one bare name, and a blank line
    meta_info.write_text(
        "a b.png (16,24,3) raw\nsub/c.png\n\né.png (16,24,3)\n", encoding="utf-8"
    )

    dataset = PairedImageDataset(
        DatasetOptions(
            name="Test",
            type="PairedImageDataset",
            dataroot_gt=[str(hr)],
            dataroot_lq=[str(lr)],
            meta_info=str(meta_info),
            scale=2,
            phase="val",
        )
    )

    assert [
        (osp.normpath(p["lq_path"]), osp.normpath(p["gt_path"])) for p in dataset.paths
    ] == [(osp.normpath(lr / n), osp.normpath(hr / n)) for n in names]
    for i in range(len(dataset)):
        assert "lq" in dataset[i]


def test_unmatched_dataroots_are_rejected(tmp_path: Path) -> None:
    for side in ("hr", "hr2", "lr"):
        (tmp_path / side).mkdir()
    with pytest.raises(ValueError, match="list them in matching pairs"):
        PairedImageDataset(
            DatasetOptions(
                name="Test",
                type="PairedImageDataset",
                dataroot_gt=[str(tmp_path / "hr"), str(tmp_path / "hr2")],
                dataroot_lq=[str(tmp_path / "lr")],
                scale=2,
                phase="val",
            )
        )


def test_images_differing_only_in_extension_are_warned_about(
    tmp_path: Path, app_log: pytest.LogCaptureFixture
) -> None:
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    _write_pair(hr, lr, "0001.png")
    _write_pair(hr, lr, "0002.png")
    (hr / "0001.jpg").write_bytes((hr / "0001.png").read_bytes())

    with app_log.at_level(logging.WARNING, logger="traiNNer"):
        PairedImageDataset(
            DatasetOptions(
                name="Test",
                type="PairedImageDataset",
                dataroot_gt=[str(hr)],
                dataroot_lq=[str(lr)],
                scale=2,
                phase="val",
            )
        )

    assert "differ only in extension" in app_log.text
    assert "1 clashes, such as 0001.jpg and 0001.png" in app_log.text


def test_meta_info_tolerates_bom_and_trailing_spaces(tmp_path: Path) -> None:
    from traiNNer.data.data_util import read_meta_info, read_meta_info_sizes

    meta_info = tmp_path / "meta_info.txt"
    meta_info.write_bytes("﻿a.png (4,8,3) 1 \r\nb c.png  \r\n".encode())
    assert read_meta_info_sizes(str(meta_info)) == [
        ("a.png", (8, 4)),
        ("b c.png", None),
    ]

    meta_info.write_bytes("é.png\n".encode("cp1252"))
    with pytest.raises(ValueError, match="isn't UTF-8 text"):
        read_meta_info(str(meta_info))
