"""Datasets read images from LMDBs made by scripts/data_preparation/create_lmdb.py."""

import importlib.util
import pickle
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.data.realesrgan_dataset import RealESRGANDataset
from traiNNer.data.single_gt_dataset import SingleGtDataset
from traiNNer.data.single_image_dataset import SingleImageDataset
from traiNNer.utils import img2tensor
from traiNNer.utils.file_client import FileClient
from traiNNer.utils.img_util import img2rgb, vipsimfrompath
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.rng import RNG

pytest.importorskip("lmdb")

REPO = Path(__file__).resolve().parents[2]
TRAIN = REPO / "datasets" / "train" / "dataset1"


def _create_lmdb_script() -> ModuleType:
    path = REPO / "scripts" / "data_preparation" / "create_lmdb.py"
    spec = importlib.util.spec_from_file_location("create_lmdb", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_lmdb(folder: Path, out: Path) -> str:
    script = _create_lmdb_script()
    img_path_list, keys = script.prepare_keys_folder(str(folder))
    script.make_lmdb_from_files(str(folder), str(out), img_path_list, keys)
    return str(out)


@pytest.fixture(scope="module")
def lmdbs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("lmdb")
    return {
        name: _make_lmdb(TRAIN / name, root / f"{name}.lmdb")
        for name in ("hr", "hr2", "lr", "lr2")
    }


def _disk_tensor(path: Path) -> torch.Tensor:
    """The image read from disk, converted the way the datasets convert it."""
    tensor = img2tensor(
        img2rgb(vipsimfrompath(str(path)).numpy()), from_bgr=False, float32=True
    )
    assert isinstance(tensor, torch.Tensor)
    return tensor


def _key(path: str) -> str:
    return path.rsplit("/", 1)[1]


def test_paired_dataset_reads_several_lmdb_pairs(lmdbs: dict[str, str]) -> None:
    dataset = PairedImageDataset(
        DatasetOptions(
            name="LmdbPaired",
            type="PairedImageDataset",
            dataroot_gt=[lmdbs["hr"], lmdbs["hr2"]],
            dataroot_lq=[lmdbs["lr"], lmdbs["lr2"]],
            io_backend={"type": "lmdb"},
            scale=4,
            phase="val",
        )
    )
    assert len(dataset) == 6
    for i in range(len(dataset)):
        item = dataset[i]
        assert "gt" in item and "gt_path" in item and "lq_path" in item
        gt_db, gt_key = item["gt_path"].rsplit("/", 1)
        lq_db, lq_key = item["lq_path"].rsplit("/", 1)
        assert gt_key == lq_key
        hr_name = "hr2" if gt_db == lmdbs["hr2"] else "hr"
        assert lq_db == lmdbs[hr_name.replace("hr", "lr")]
        expected = _disk_tensor(TRAIN / hr_name / f"{gt_key}.png")
        _, h, w = item["gt"].shape
        assert torch.equal(item["gt"], expected[:, :h, :w])


def test_paired_dataset_crops_from_lmdb(lmdbs: dict[str, str]) -> None:
    dataset = PairedImageDataset(
        DatasetOptions(
            name="LmdbPairedTrain",
            type="PairedImageDataset",
            dataroot_gt=[lmdbs["hr"]],
            dataroot_lq=[lmdbs["lr"]],
            io_backend={"type": "lmdb"},
            scale=4,
            gt_size=64,
            use_hflip=True,
            use_rot=True,
            phase="train",
            decoded_cache_mib=64,
        )
    )
    item = dataset[0]
    assert "gt" in item and "lq" in item
    assert item["gt"].shape == (3, 64, 64)
    assert item["lq"].shape == (3, 16, 16)
    # the decoded cache holds files on disk only
    assert not dataset._decoded  # noqa: SLF001


def test_single_gt_dataset_reads_every_lmdb_folder(lmdbs: dict[str, str]) -> None:
    dataset = SingleGtDataset(
        DatasetOptions(
            name="LmdbGt",
            type="SingleGtDataset",
            dataroot_gt=[lmdbs["hr"], lmdbs["hr2"]],
            io_backend={"type": "lmdb"},
            scale=4,
            gt_size=64,
            use_hflip=False,
            use_rot=False,
            phase="train",
        )
    )
    assert len(dataset) == 6
    assert {_key(p) for p in dataset.paths} == {f"{i:04d}" for i in range(1, 7)}
    # 0006 is only in the second LMDB, which a shared client key used to hide
    last = dataset[len(dataset) - 1]
    assert "gt" in last and "gt_path" in last
    assert last["gt_path"] == f"{lmdbs['hr2']}/0006"
    assert last["gt"].shape == (3, 64, 64)


def test_realesrgan_dataset_reads_lmdb(
    lmdbs: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # a private generator: the global RNG can be seeded only once per process
    monkeypatch.setattr(RNG, "_rng", np.random.default_rng(0))
    dataset = RealESRGANDataset(
        DatasetOptions(
            name="LmdbOtf",
            type="RealESRGANDataset",
            dataroot_gt=[lmdbs["hr"], lmdbs["hr2"]],
            io_backend={"type": "lmdb"},
            scale=2,
            gt_size=64,
            phase="train",
        )
    )
    assert len(dataset) == 6
    item = dataset[5]
    assert "gt" in item
    assert item["gt"].shape == (3, 96, 96)


def test_single_image_dataset_matches_disk(lmdbs: dict[str, str]) -> None:
    dataset = SingleImageDataset(
        DatasetOptions(
            name="LmdbLq",
            type="SingleImageDataset",
            dataroot_lq=[lmdbs["lr"], lmdbs["lr2"]],
            io_backend={"type": "lmdb"},
            phase="val",
        )
    )
    assert len(dataset) == 6
    for i in range(len(dataset)):
        item = dataset[i]
        assert "lq" in item and "lq_path" in item
        db, key = item["lq_path"].rsplit("/", 1)
        folder = "lr2" if db == lmdbs["lr2"] else "lr"
        assert torch.equal(item["lq"], _disk_tensor(TRAIN / folder / f"{key}.png"))


def test_dataset_pickles_after_reading_lmdb(lmdbs: dict[str, str]) -> None:
    # spawned data-loader workers receive a pickled dataset, and an open LMDB
    # environment can't be pickled
    dataset = SingleImageDataset(
        DatasetOptions(
            name="LmdbPickle",
            type="SingleImageDataset",
            dataroot_lq=[lmdbs["lr"]],
            io_backend={"type": "lmdb"},
            phase="val",
        )
    )
    dataset[0]
    assert dataset.file_client is not None
    clone = pickle.loads(pickle.dumps(dataset))
    assert clone.file_client is None
    first, again = clone[0], dataset[0]
    assert "lq" in first and "lq" in again
    assert torch.equal(first["lq"], again["lq"])


def test_reencoded_png_lmdb_still_reads(tmp_path: Path) -> None:
    # LMDBs made by the BasicSR presets store PNGs re-encoded with OpenCV
    from traiNNer.utils.lmdb_util import make_lmdb_from_imgs

    folder = TRAIN / "lr"
    names = sorted(p.name for p in folder.iterdir())
    out = str(tmp_path / "legacy.lmdb")
    make_lmdb_from_imgs(
        str(folder), out, names, [n.rsplit(".", 1)[0] for n in names], batch=2
    )
    dataset = SingleImageDataset(
        DatasetOptions(
            name="LmdbLegacy",
            type="SingleImageDataset",
            dataroot_lq=[out],
            io_backend={"type": "lmdb"},
            phase="val",
        )
    )
    assert len(dataset) == len(names)
    item = dataset[0]
    assert "lq" in item and "lq_path" in item
    assert torch.equal(
        item["lq"], _disk_tensor(folder / f"{_key(item['lq_path'])}.png")
    )


def test_lmdb_backend_errors(lmdbs: dict[str, str]) -> None:
    client = FileClient("lmdb", db_paths=[lmdbs["hr"]], client_keys=[lmdbs["hr"]])
    with pytest.raises(KeyError, match="not in LMDB"):
        client.get(f"{lmdbs['hr']}/9999")
    with pytest.raises(KeyError, match="not inside any of the LMDB folders"):
        client.get(f"{lmdbs['lr']}/0001")


def test_create_lmdb_rejects_clashing_keys(tmp_path: Path) -> None:
    folder = tmp_path / "imgs"
    folder.mkdir()
    png = (TRAIN / "lr" / "0001.png").read_bytes()
    (folder / "a.png").write_bytes(png)
    (folder / "a.webp").write_bytes(png)
    with pytest.raises(SystemExit, match="share the LMDB key"):
        _create_lmdb_script().prepare_keys_folder(str(folder))


def test_save_source_image_decodes_lmdb_image(
    lmdbs: dict[str, str], tmp_path: Path
) -> None:
    # validation saves a copy of each LR, which for an LMDB key means decoding it
    dataset = SingleImageDataset(
        DatasetOptions(
            name="LmdbSave",
            type="SingleImageDataset",
            dataroot_lq=[lmdbs["lr"]],
            io_backend={"type": "lmdb"},
            phase="val",
        )
    )
    target = tmp_path / "lr.png"
    dataset.save_source_image(f"{lmdbs['lr']}/0001", str(target))
    assert torch.equal(_disk_tensor(target), _disk_tensor(TRAIN / "lr" / "0001.png"))


def test_create_lmdb_rejects_files_libvips_cannot_read_from_memory(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "imgs"
    folder.mkdir()
    (folder / "broken.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="from memory"):
        _make_lmdb(folder, tmp_path / "broken.lmdb")
