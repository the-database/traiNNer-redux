from os import path as osp
from pathlib import Path

import msgspec
from traiNNer.data.single_gt_dataset import SingleGtDataset
from traiNNer.utils.redux_options import DatasetOptions


def test_single_gt_dataset() -> None:
    opt_str = r"""
name: EcoTest
type: SingleGtDataset
dataroot_gt: [datasets/val/dataset1/hr, datasets/val/dataset1/hr2]
io_backend:
    type: disk
scale: 4
gt_size: 128
use_hflip: true
use_rot: true
phase: train
"""
    opt = msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)

    dataset = SingleGtDataset(opt)
    assert len(dataset) == 3
    assert dataset.io_backend_opt["type"] == "disk"

    result = dataset[0]
    assert set(result.keys()) == {"gt", "gt_path", "lq_path"}
    assert "gt" in result and "gt_path" in result and "lq_path" in result
    assert result["gt"].shape == (3, 128, 128)
    # lq_path is a harmless placeholder (same as gt_path) so downstream logging works
    assert result["lq_path"] == result["gt_path"]
    assert osp.normpath(result["gt_path"]).endswith(
        osp.normpath("datasets/val/dataset1/hr/0007.png")
    )


def test_single_gt_dataset_emits_lq_resize_mode() -> None:
    opt_str = r"""
name: BicubicOtf
type: SingleGtDataset
dataroot_gt: [datasets/val/dataset1/hr]
io_backend:
    type: disk
scale: 4
gt_size: 128
use_hflip: false
use_rot: false
phase: train
lq_resize_mode: bicubic
"""
    opt = msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)
    dataset = SingleGtDataset(opt)
    result = dataset[0]
    assert set(result.keys()) == {"gt", "gt_path", "lq_path", "lq_resize_mode"}
    assert "lq_resize_mode" in result
    assert result["lq_resize_mode"] == "bicubic"


def test_single_gt_dataset_rejects_misaligned_gt_size() -> None:
    opt_str = r"""
name: EcoTestBad
type: SingleGtDataset
dataroot_gt: [datasets/val/dataset1/hr]
io_backend:
    type: disk
scale: 4
gt_size: 127
use_hflip: true
use_rot: true
phase: train
"""
    opt = msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)
    try:
        SingleGtDataset(opt)
    except AssertionError as e:
        assert "divisible by scale" in str(e)
    else:
        raise AssertionError("expected AssertionError for gt_size=127 with scale=4")


def test_single_gt_dataset_leaves_out_sidecar_files(tmp_path: Path) -> None:
    hr = tmp_path / "hr"
    (hr / "sub").mkdir(parents=True)
    for name in ("0001.png", "sub/0002.webp"):
        (hr / name).write_bytes(b"")
    # sidecars next to the images, left out like in paired datasets
    for name in ("0001.txt", "sub/0002.json", "Thumbs.db", "readme", "meta.yml"):
        (hr / name).write_bytes(b"")
    opt = msgspec.yaml.decode(
        f"""
name: Sidecars
type: SingleGtDataset
dataroot_gt: [{hr.as_posix()}]
io_backend:
    type: disk
scale: 4
gt_size: 128
phase: train
""",
        type=DatasetOptions,
        strict=True,
    )
    dataset = SingleGtDataset(opt)
    assert sorted(Path(p).relative_to(hr).as_posix() for p in dataset.paths) == [
        "0001.png",
        "sub/0002.webp",
    ]
