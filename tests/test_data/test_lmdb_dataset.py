"""Datasets read images from LMDBs made by scripts/data_preparation/create_lmdb.py."""

import importlib.util
import os
import pickle
from os import path as osp
from pathlib import Path
from types import ModuleType

import cv2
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
    # LMDBs made by the removed BasicSR presets store PNGs re-encoded with OpenCV
    import lmdb  # type: ignore

    folder = TRAIN / "lr"
    names = sorted(p.name for p in folder.iterdir())
    out = str(tmp_path / "legacy.lmdb")
    env = lmdb.open(out, map_size=2**26)
    with (
        env.begin(write=True) as txn,
        open(osp.join(out, "meta_info.txt"), "w") as meta,
    ):
        for name in names:
            img = cv2.imread(str(folder / name), cv2.IMREAD_UNCHANGED)
            assert img is not None
            _, data = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            key = name.rsplit(".", 1)[0]
            txn.put(key.encode("ascii"), data.tobytes())
            h, w, c = img.shape
            meta.write(f"{key}.png ({h},{w},{c}) 1\n")
    env.close()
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
    (folder / "a.png").write_bytes((TRAIN / "lr" / "0001.png").read_bytes())
    (folder / "broken.png").write_bytes(b"not an image")
    out = tmp_path / "broken.lmdb"
    with pytest.raises(ValueError, match="from memory"):
        _make_lmdb(folder, out)
    # nothing is left behind, so a rerun after fixing the file can write it
    assert not out.exists()
    (folder / "broken.png").unlink()
    _make_lmdb(folder, out)
    assert (out / "data.mdb").exists()


def test_create_lmdb_rejects_keys_over_the_lmdb_limit(tmp_path: Path) -> None:
    script = _create_lmdb_script()
    out = tmp_path / "long.lmdb"
    with pytest.raises(ValueError, match="longer than LMDB's 511 bytes"):
        script.make_lmdb_from_files(
            str(TRAIN / "lr"), str(out), ["0001.png"], ["k" * 512]
        )
    assert not out.exists()


def _single_image_dataset(*folders: str) -> SingleImageDataset:
    return SingleImageDataset(
        DatasetOptions(
            name="Lmdb",
            type="SingleImageDataset",
            dataroot_lq=list(folders),
            io_backend={"type": "lmdb"},
            phase="val",
        )
    )


def _read_lq_paths(dataset: SingleImageDataset) -> list[str]:
    """Read every image and return the sorted lq paths."""
    paths = []
    for i in range(len(dataset)):
        item = dataset[i]
        assert "lq" in item and "lq_path" in item
        paths.append(item["lq_path"])
    return sorted(paths)


def test_non_ascii_and_dotted_names_read_back(tmp_path: Path) -> None:
    folder = tmp_path / "imgs"
    folder.mkdir()
    png = (TRAIN / "lr" / "0001.png").read_bytes()
    for name in ("アニメ_001.png", "a.v1.png", "a.v2.png"):
        (folder / name).write_bytes(png)
    dataset = _single_image_dataset(_make_lmdb(folder, tmp_path / "names.lmdb"))
    paths = _read_lq_paths(dataset)
    assert [_key(p) for p in paths] == ["a.v1", "a.v2", "アニメ_001"]
    # validation names its outputs after the path without its extension; an
    # LMDB key has none, so the dot in a.v1 must stay
    assert sorted(osp.basename(dataset.strip_extension(p)) for p in paths) == [
        "a.v1",
        "a.v2",
        "アニメ_001",
    ]


def test_lmdb_folder_inside_another_resolves_to_the_inner_one(
    tmp_path: Path,
) -> None:
    # forward slashes, so the outer folder is a string prefix of the inner one
    outer = Path(_make_lmdb(TRAIN / "lr", tmp_path / "outer.lmdb")).as_posix()
    inner = Path(
        _make_lmdb(TRAIN / "lr2", tmp_path / "outer.lmdb" / "inner.lmdb")
    ).as_posix()
    dataset = _single_image_dataset(outer, inner)
    paths = _read_lq_paths(dataset)
    assert len(paths) == 6
    assert sum(p.startswith(f"{inner}/") for p in paths) == 1


@pytest.mark.parametrize(
    "suffix",
    [
        "/",
        pytest.param(
            "\\", marks=pytest.mark.skipif(os.name != "nt", reason="Windows paths")
        ),
    ],
)
def test_lmdb_folder_with_a_trailing_separator(
    lmdbs: dict[str, str], suffix: str
) -> None:
    dataset = _single_image_dataset(lmdbs["lr"] + suffix)
    assert len(dataset) == 5
    item = dataset[0]
    assert "lq" in item
    assert torch.equal(item["lq"], _disk_tensor(TRAIN / "lr" / "0001.png"))


def test_create_lmdb_cleans_up_when_lmdb_open_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traiNNer.utils import lmdb_util

    def failing_open(path: str, **kwargs: object) -> None:
        os.makedirs(path)
        raise lmdb_util.lmdb.Error("disk full")

    monkeypatch.setattr(lmdb_util.lmdb, "open", failing_open)
    out = tmp_path / "full.lmdb"
    with pytest.raises(lmdb_util.lmdb.Error):
        _make_lmdb(TRAIN / "lr", out)
    assert not out.exists()


def test_lmdb_training_pairs_get_the_size_check(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for side, size in (("hr", 256), ("lr", 60)):
        folder = tmp_path / side
        folder.mkdir()
        ok, data = cv2.imencode(
            ".png", rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        )
        assert ok
        (folder / "a.png").write_bytes(data.tobytes())
    opt = DatasetOptions(
        name="LmdbSizes",
        type="PairedImageDataset",
        dataroot_gt=[_make_lmdb(tmp_path / "hr", tmp_path / "hr.lmdb")],
        dataroot_lq=[_make_lmdb(tmp_path / "lr", tmp_path / "lr.lmdb")],
        io_backend={"type": "lmdb"},
        scale=4,
        gt_size=128,
        phase="train",
    )
    with pytest.raises(ValueError, match="HR 256x256 is not 4x LR 60x60"):
        PairedImageDataset(opt)
    opt.check_image_sizes = False
    assert len(PairedImageDataset(opt)) == 1


def test_lmdb_without_stored_sizes_still_builds(tmp_path: Path) -> None:
    hr = _make_lmdb(TRAIN / "hr", tmp_path / "hr.lmdb")
    lr = _make_lmdb(TRAIN / "lr", tmp_path / "lr.lmdb")
    # an older meta_info.txt with bare names
    for folder in (hr, lr):
        meta = Path(folder) / "meta_info.txt"
        names = [line.split(" (")[0] for line in meta.read_text("utf-8").splitlines()]
        meta.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    dataset = PairedImageDataset(
        DatasetOptions(
            name="LmdbBare",
            type="PairedImageDataset",
            dataroot_gt=[hr],
            dataroot_lq=[lr],
            io_backend={"type": "lmdb"},
            scale=4,
            gt_size=128,
            phase="train",
        )
    )
    assert len(dataset) == 5
