import random
from os import path as osp
from pathlib import Path
from typing import Any

import msgspec
import pytest
import torch
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.single_video_dataset import SingleVideoDataset
from traiNNer.utils.img_util import vipsimfrompath
from traiNNer.utils.options import derive_train_patch_size
from traiNNer.utils.redux_options import DatasetOptions


def test_pairedvideodataset() -> None:
    """Test dataset: PairedVideoDataset"""

    clip_size = 5
    gt_size = 128
    scale = 2

    opt_str = rf"""
name: Test
type: PairedVideoDataset
dataroot_gt: [datasets/train/video/hr]
dataroot_lq: [datasets/train/video/lr]
filename_tmpl: '{{}}'
io_backend:
    type: disk
clip_size: {clip_size}
scale: {scale}
gt_size: {gt_size}
use_hflip: true
use_rot: true

phase: train
"""
    image_names = [f"show1_Frame{i}" for i in range(200, 211)]
    opt = msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)

    dataset = PairedVideoDataset(opt)
    assert dataset.io_backend_opt["type"] == "disk"  # io backend
    assert (
        len(dataset) == len(image_names) - clip_size + 1
    )  # whether to read correct meta info

    # ------------------ test scan folder mode -------------------- #
    opt.io_backend = {"type": "disk"}
    dataset = PairedVideoDataset(opt)
    assert dataset.io_backend_opt["type"] == "disk"  # io backend
    assert (
        len(dataset) == len(image_names) - clip_size + 1
    )  # whether to correctly scan folders

    # test __getitem__
    for i in range(7):
        result = dataset.__getitem__(i)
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
        assert result["gt"].shape == (3, gt_size, gt_size)
        assert result["lq"].shape == (clip_size, 3, gt_size // scale, gt_size // scale)
        print(i, result["lq_path"], result["gt_path"])
        assert osp.normpath(result["lq_path"]) == osp.normpath(
            f"datasets/train/video/lr/{image_names[i + clip_size // 2]}.png"
        )
        assert osp.normpath(result["gt_path"]) == osp.normpath(
            f"datasets/train/video/hr/{image_names[i + clip_size // 2]}.png"
        )


# def test_getitem() -> None:
#     opt = DatasetOptions(
#         name="train",
#         type="train",
#         clip_size=5,
#         num_worker_per_gpu=0,
#         persistent_workers=False,
#         prefetch_factor=None,
#         scale=2,
#         gt_size=128,
#         dataroot_gt=[
#             "datasets/train/send/HR1",
#             "datasets/train/send/HR2",
#             "datasets/train/video/hr",
#         ],
#         dataroot_lq=[
#             "datasets/train/send/LR1",
#             "datasets/train/send/LR2",
#             "datasets/train/video/lr",
#         ],
#     )

#     dataset = PairedVideoDataset(opt)

#     # test __getitem__
#     num_seq = 0
#     assert isinstance(opt.dataroot_gt, list)
#     assert opt.clip_size is not None
#     for p in opt.dataroot_gt:
#         num_seq += len(list(os.listdir(p))) - opt.clip_size + 1

#     print(num_seq)
#     assert num_seq == len(dataset)
#     for i in range(len(dataset)):
#         result = dataset.__getitem__(i)
#         assert "lq_path" in result
#         print(i, result["lq_path"])


@pytest.mark.parametrize(
    ("lq_size", "expected_lq_hw"),
    [
        # rectangular crop, (width, height)
        ((96, 64), (64, 96)),
        # full frame: the sample video's LR frames are 960x540, so 90 degree
        # rotation must be skipped or the crop doesn't fit
        ((960, 540), (540, 960)),
    ],
)
def test_pairedvideodataset_rectangular_crop(
    lq_size: tuple[int, int], expected_lq_hw: tuple[int, int]
) -> None:
    clip_size = 5
    scale = 2
    opt = DatasetOptions(
        name="Test",
        type="PairedVideoDataset",
        dataroot_gt=["datasets/train/video/hr"],
        dataroot_lq=["datasets/train/video/lr"],
        clip_size=clip_size,
        scale=scale,
        lq_size=lq_size,
        use_hflip=True,
        use_rot=True,
        phase="train",
    )
    derive_train_patch_size(opt, scale, high_order_degradation=False)
    dataset = PairedVideoDataset(opt)

    h, w = expected_lq_hw
    for i in range(6):
        result = dataset[i % len(dataset)]
        assert "lq" in result and "gt" in result
        assert result["lq"].shape == (clip_size, 3, h, w)
        assert result["gt"].shape == (3, h * scale, w * scale)


def test_video_datasets_read_converted_v_frames(tmp_path: Path) -> None:
    """Frames converted by scripts/data_preparation/convert_to_vips.py load the
    same clips, with the same pixels, as the PNG frames."""
    roots = {}
    for side in ("hr", "lr"):
        src = Path("datasets/train/video") / side
        dst = tmp_path / side
        dst.mkdir()
        for png in src.glob("*.png"):
            img: Any = vipsimfrompath(str(png))
            img.vipssave(str(dst / f"{png.stem}.v"))
        roots[side] = (str(src), str(dst))

    def opts(side_index: int) -> DatasetOptions:
        return DatasetOptions(
            name="Test",
            type="PairedVideoDataset",
            dataroot_gt=[roots["hr"][side_index]],
            dataroot_lq=[roots["lr"][side_index]],
            clip_size=5,
            scale=2,
            gt_size=64,
            use_hflip=False,
            use_rot=False,
            phase="train",
        )

    png_set, v_set = PairedVideoDataset(opts(0)), PairedVideoDataset(opts(1))
    assert len(v_set) == len(png_set) > 0
    for i in (0, len(v_set) - 1):
        random.seed(i)
        expected: dict[str, Any] = dict(png_set[i])
        random.seed(i)
        actual: dict[str, Any] = dict(v_set[i])
        assert str(actual["gt_path"]).endswith(".v")
        torch.testing.assert_close(actual["lq"], expected["lq"], rtol=0, atol=0)
        torch.testing.assert_close(actual["gt"], expected["gt"], rtol=0, atol=0)

    single = [
        SingleVideoDataset(
            DatasetOptions(
                name="Test",
                type="SingleVideoDataset",
                dataroot_lq=[roots["lr"][k]],
                clip_size=5,
                scale=2,
                phase="val",
            )
        )
        for k in (0, 1)
    ]
    assert len(single[1]) == len(single[0]) > 0
    png_clip: dict[str, Any] = dict(single[0][0])
    v_clip: dict[str, Any] = dict(single[1][0])
    torch.testing.assert_close(v_clip["lq"], png_clip["lq"], rtol=0, atol=0)


def test_video_datasets_leave_io_backend_alone() -> None:
    # validation asks the dataset for each path without its extension after
    # reading an item, which needs io_backend's type to still be there
    opt = DatasetOptions(
        name="Test",
        type="PairedVideoDataset",
        dataroot_gt=["datasets/train/video/hr"],
        dataroot_lq=["datasets/train/video/lr"],
        clip_size=5,
        scale=2,
        phase="val",
    )
    dataset = PairedVideoDataset(opt)
    item = dataset[0]
    assert "lq_path" in item
    assert opt.io_backend == {"type": "disk"}
    assert dataset.strip_extension(item["lq_path"]) == osp.splitext(item["lq_path"])[0]


@pytest.mark.parametrize("dataset_type", [PairedVideoDataset, SingleVideoDataset])
def test_video_datasets_reject_lmdb(dataset_type: type) -> None:
    opt = DatasetOptions(
        name="Test",
        type=dataset_type.__name__,
        dataroot_gt=["datasets/train/video/hr"],
        dataroot_lq=["datasets/train/video/lr"],
        io_backend={"type": "lmdb"},
        clip_size=5,
        scale=2,
        phase="val",
    )
    with pytest.raises(ValueError, match="io_backend type must be disk"):
        dataset_type(opt)


def test_video_datasets_skip_dot_files(tmp_path: Path) -> None:
    roots = {}
    for side in ("hr", "lr"):
        src = Path("datasets/train/video") / side
        dst = tmp_path / side
        dst.mkdir()
        for png in src.glob("*.png"):
            (dst / png.name).write_bytes(png.read_bytes())
            # macOS writes a "._" twin next to each file on non-Mac drives
            (dst / f"._{png.name}").write_bytes(b"\x00\x05\x16\x07")
        roots[side] = str(dst)

    def opt(type_: str, root_lq: str, root_gt: str) -> DatasetOptions:
        return DatasetOptions(
            name="Test",
            type=type_,
            dataroot_gt=[root_gt],
            dataroot_lq=[root_lq],
            clip_size=5,
            scale=2,
            phase="val",
        )

    clean = PairedVideoDataset(
        opt("PairedVideoDataset", "datasets/train/video/lr", "datasets/train/video/hr")
    )
    paired = PairedVideoDataset(opt("PairedVideoDataset", roots["lr"], roots["hr"]))
    assert len(paired) == len(clean) > 0
    for i in range(len(paired)):
        item = paired[i]
        assert "lq_path" in item
        assert not osp.basename(item["lq_path"]).startswith(".")

    single = SingleVideoDataset(opt("SingleVideoDataset", roots["lr"], roots["hr"]))
    single_clean = SingleVideoDataset(
        opt("SingleVideoDataset", "datasets/train/video/lr", "datasets/train/video/hr")
    )
    assert len(single) == len(single_clean) > 0
    single[len(single) - 1]
