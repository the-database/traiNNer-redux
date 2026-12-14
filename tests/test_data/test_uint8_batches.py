"""The training loader hands over 8-bit images as uint8, and batch_to_device makes
them float32 on the device with the values the CPU conversion gave."""

import random
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from torch import Tensor
from traiNNer.data import build_dataloader, collate_images
from traiNNer.data.base_dataset import BaseDataset
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.prefetch_dataloader import CUDAPrefetcher
from traiNNer.data.realesrgan_dataset import RealESRGANDataset
from traiNNer.data.realesrgan_paired_dataset import RealESRGANPairedDataset
from traiNNer.data.single_gt_dataset import SingleGtDataset
from traiNNer.data.single_image_dataset import SingleImageDataset
from traiNNer.data.single_video_dataset import SingleVideoDataset
from traiNNer.models.ae_model import AEModel
from traiNNer.models.realesrgan_model import RealESRGANModel
from traiNNer.models.realesrgan_paired_model import RealESRGANPairedModel
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.img_util import batch_to_device, tensor2float32
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.rng import RNG

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
# The checked-in sample data, found from any working directory
DATA = Path(__file__).resolve().parents[2] / "datasets"
VAL_HR = [str(DATA / "val/dataset1/hr"), str(DATA / "val/dataset1/hr2")]
VAL_LR = [str(DATA / "val/dataset1/lr"), str(DATA / "val/dataset1/lr2")]
VIDEO_HR, VIDEO_LR = str(DATA / "train/video/hr"), str(DATA / "train/video/lr")


def _uint8_images(shape: tuple[int, ...]) -> Tensor:
    x = torch.randint(0, 256, shape, dtype=torch.uint8, generator=torch.Generator())
    x.view(-1)[:256] = torch.arange(256, dtype=torch.uint8)  # every value
    return x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("channels_last", [False, True])
def test_batch_to_device_matches_cpu_conversion(
    device: str, channels_last: bool
) -> None:
    fmt = torch.channels_last if channels_last else torch.preserve_format
    x = _uint8_images((4, 3, 32, 32))
    expected = tensor2float32(x.clone())
    pinned = x.pin_memory() if device == "cuda" else x
    out = batch_to_device(pinned, torch.device(device), fmt)
    assert out.dtype == torch.float32 and out.device.type == device
    assert torch.equal(out.cpu(), expected)  # bit-identical, not just close
    assert out.is_contiguous(memory_format=torch.channels_last) == channels_last

    clip = _uint8_images((2, 5, 3, 16, 16))  # video: 5-D keeps its layout
    out = batch_to_device(clip, torch.device(device), fmt)
    assert torch.equal(out.cpu(), tensor2float32(clip.clone()))

    floats = torch.rand(2, 3, 8, 8)
    assert torch.equal(batch_to_device(floats, torch.device(device), fmt).cpu(), floats)
    kernel = torch.arange(4)  # other integer tensors are left alone
    assert batch_to_device(kernel, torch.device(device)).dtype == torch.int64


def _seeded(mp: pytest.MonkeyPatch, get: Callable[[], Any], seed: int = 0) -> Any:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    # a private generator: the global RNG can be seeded only once per process
    mp.setattr(RNG, "_rng", np.random.default_rng(seed))
    return get()


def _assert_uint8_twin(
    mp: pytest.MonkeyPatch, make: Callable[[], BaseDataset], index: int = 0
) -> None:
    """A dataset built directly returns float32; with keep_uint8 the same sample
    comes back as uint8 with the same values."""
    plain, kept = make(), make()
    kept.keep_uint8()
    expected = _seeded(mp, lambda: plain[index])
    actual = _seeded(mp, lambda: kept[index])
    images = [k for k in ("lq", "gt") if k in expected] or [
        k for k in expected if isinstance(expected[k], Tensor)
    ]
    for key in images:
        assert expected[key].dtype == torch.float32, key
        assert actual[key].dtype == torch.uint8, key
        assert torch.equal(tensor2float32(actual[key]), expected[key]), key


def _opts(**kwargs: Any) -> DatasetOptions:
    return DatasetOptions(name="Test", **kwargs)


@pytest.mark.parametrize(
    "make",
    [
        lambda: PairedImageDataset(
            _opts(
                type="PairedImageDataset",
                dataroot_gt=VAL_HR,
                dataroot_lq=VAL_LR,
                scale=4,
                gt_size=128,
                use_hflip=True,
                use_rot=True,
                phase="train",
            )
        ),
        lambda: SingleGtDataset(
            _opts(
                type="SingleGtDataset",
                dataroot_gt=VAL_HR,
                scale=4,
                gt_size=128,
                use_hflip=True,
                use_rot=True,
                phase="train",
            )
        ),
        lambda: RealESRGANDataset(
            _opts(
                type="RealESRGANDataset",
                dataroot_gt=VAL_HR,
                scale=4,
                gt_size=128,
                phase="train",
            )
        ),
        lambda: SingleImageDataset(
            _opts(type="SingleImageDataset", dataroot_lq=VAL_LR, phase="val")
        ),
        lambda: PairedVideoDataset(
            _opts(
                type="PairedVideoDataset",
                dataroot_gt=[VIDEO_HR],
                dataroot_lq=[VIDEO_LR],
                clip_size=5,
                scale=2,
                gt_size=64,
                use_hflip=True,
                use_rot=True,
                phase="train",
            )
        ),
        lambda: SingleVideoDataset(
            _opts(
                type="SingleVideoDataset",
                dataroot_lq=[VIDEO_LR],
                clip_size=5,
                scale=2,
                phase="val",
            )
        ),
    ],
    ids=["paired", "single_gt", "realesrgan", "single", "paired_video", "video"],
)
def test_keep_uint8_returns_same_values(
    make: Callable[[], BaseDataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_uint8_twin(monkeypatch, make)


def test_keep_uint8_reaches_both_halves_of_realesrgan_paired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = RealESRGANPairedDataset(
        _opts(
            type="RealESRGANPairedDataset",
            dataroot_gt=VAL_HR,
            dataroot_lq=VAL_LR,
            scale=4,
            gt_size=128,
            use_hflip=True,
            use_rot=True,
            phase="train",
        )
    )
    dataset.keep_uint8()
    sample: dict[str, Any] = dict(_seeded(monkeypatch, lambda: dataset[0]))
    for key in ("paired_lq", "paired_gt", "otf_gt"):
        assert sample[key].dtype == torch.uint8, key


def test_normalized_datasets_stay_float() -> None:
    dataset = PairedImageDataset(
        _opts(
            type="PairedImageDataset",
            dataroot_gt=VAL_HR,
            dataroot_lq=VAL_LR,
            scale=4,
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
            phase="val",
        )
    )
    dataset.keep_uint8()
    sample: dict[str, Any] = dict(dataset[0])
    assert sample["lq"].dtype == sample["gt"].dtype == torch.float32


def _write_pair(root: Path, name: str, dtype: type, seed: int) -> None:
    rng = np.random.default_rng(seed)
    top = np.iinfo(dtype).max
    for side, size in (("hr", 64), ("lr", 16)):
        (root / side).mkdir(parents=True, exist_ok=True)
        img = rng.integers(0, top, (size, size, 3), dtype=dtype, endpoint=True)
        assert cv2.imwrite(str(root / side / name), img)


def test_16bit_images_stay_float_and_mix_with_8bit(tmp_path: Path) -> None:
    _write_pair(tmp_path, "a.png", np.uint8, 1)
    _write_pair(tmp_path, "b.png", np.uint16, 2)

    def make() -> PairedImageDataset:
        return PairedImageDataset(
            _opts(
                type="PairedImageDataset",
                dataroot_gt=[str(tmp_path / "hr")],
                dataroot_lq=[str(tmp_path / "lr")],
                scale=4,
                phase="val",
            )
        )

    plain, kept = make(), make()
    kept.keep_uint8()
    samples: list[dict[str, Any]] = [dict(kept[i]) for i in range(2)]
    assert [s["lq"].dtype for s in samples] == [torch.uint8, torch.float32]
    sixteen: dict[str, Any] = dict(plain[1])
    assert torch.equal(samples[1]["gt"], sixteen["gt"])  # 16-bit: unchanged

    # A batch of 8-bit and 16-bit images collates to float32 with every value
    # in [0, 1], the same batch the float path gives.
    batch = collate_images(samples)
    expected = collate_images([dict(plain[i]) for i in range(2)])
    for key in ("lq", "gt"):
        assert batch[key].dtype == torch.float32
        assert torch.equal(batch[key], expected[key])


def test_training_loader_batch_has_same_values(tmp_path: Path) -> None:
    """End to end: the training loader's uint8 batch, moved to the device (by the
    model or the CUDA prefetcher), equals the float32 samples of a dataset built
    directly. The crop is the whole image and augmentation is off, so each sample
    is the same however the loader orders them."""
    count = 4
    for i in range(count):
        _write_pair(tmp_path, f"{i}.png", np.uint8, 10 + i)

    def make(phase: str = "train") -> PairedImageDataset:
        return PairedImageDataset(
            _opts(
                type="PairedImageDataset",
                dataroot_gt=[str(tmp_path / "hr")],
                dataroot_lq=[str(tmp_path / "lr")],
                scale=4,
                gt_size=64,
                use_hflip=False,
                use_rot=False,
                phase=phase,
                batch_size_per_gpu=count,
                num_worker_per_gpu=2,
            )
        )

    reference = make()
    samples: list[dict[str, Any]] = [dict(reference[i]) for i in range(count)]
    expected = {sample["lq_path"]: sample for sample in samples}
    dataset = make()
    loader = build_dataloader(dataset, dataset.opt, num_gpu=1, seed=0)
    assert not reference.uint8_images  # building the loader changed only its own

    device = torch.device(DEVICES[-1])
    batch = next(iter(loader))
    assert batch["lq"].dtype == batch["gt"].dtype == torch.uint8
    assert sorted(batch["lq_path"]) == sorted(expected)
    batches = [batch | {k: batch_to_device(batch[k], device) for k in ("lq", "gt")}]
    if device.type == "cuda":
        opt: Any = SimpleNamespace(use_amp=True, use_channels_last=True)
        batches.append(next(iter(CUDAPrefetcher(loader, opt))))
    for moved in batches:
        for i, path in enumerate(moved["lq_path"]):
            for key in ("lq", "gt"):
                assert moved[key].dtype == torch.float32
                assert torch.equal(moved[key][i].cpu(), expected[path][key])


def test_val_loader_stays_float32() -> None:
    dataset = PairedImageDataset(
        _opts(
            type="PairedImageDataset",
            dataroot_gt=VAL_HR,
            dataroot_lq=VAL_LR,
            scale=4,
            phase="val",
        )
    )
    loader = build_dataloader(dataset, dataset.opt)
    batch = next(iter(loader))
    assert not dataset.uint8_images
    assert batch["lq"].dtype == batch["gt"].dtype == torch.float32


def _bare_model(cls: type, device: torch.device, **attrs: Any) -> Any:
    """A model with only what feed_data reads, without building networks."""
    model = object.__new__(cls)
    defaults = {
        "device": device,
        "memory_format": torch.channels_last,
        "is_train": True,
        "batch_augment": None,
        "net_g_teacher": None,
        "_eco_enabled": False,
        "is_recurrent": False,
        "lq": None,
        "gt": None,
    }
    vars(model).update(defaults | attrs)
    return model


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("cls", "prefix", "attrs"),
    [
        (SRModel, "", {}),
        (AEModel, "", {}),
        (RealESRGANModel, "", {"is_train": False}),  # paired path
        (RealESRGANPairedModel, "paired_", {"dataroot_lq_prob": 1.0}),
    ],
    ids=["sr", "ae", "realesrgan", "realesrgan_paired"],
)
def test_feed_data_makes_uint8_batch_float(
    device: str,
    cls: type,
    prefix: str,
    attrs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RNG, "_rng", np.random.default_rng(0))
    lq, gt = _uint8_images((2, 3, 16, 16)), _uint8_images((2, 3, 64, 64))
    model = _bare_model(cls, torch.device(device), **attrs)
    model.feed_data({f"{prefix}lq": lq, f"{prefix}gt": gt})
    for out, src in ((model.lq, lq), (model.gt, gt)):
        assert out.dtype == torch.float32 and out.device.type == device
        assert out.is_contiguous(memory_format=torch.channels_last)
        assert torch.equal(out.cpu(), tensor2float32(src.clone()))
