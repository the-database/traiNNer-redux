"""The training scans and the data preparation scripts agree on which files are
images, from one list in traiNNer/dataset_files.py."""

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
from traiNNer.data import data_util, paired_video_dataset, single_video_dataset
from traiNNer.data.data_util import paths_from_folder
from traiNNer.dataset_files import (
    IMAGE_EXTS,
    VIDEO_FRAME_EXTS,
    VIPS_EXTS,
    is_hidden,
    is_image_name,
)
from traiNNer.utils import zip_util
from traiNNer.utils.zip_util import close_zip_handles

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "data_preparation"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_lr = _load("make_lr")
tile_dataset = _load("tile_dataset")
symlinks_to_manifest = _load("symlinks_to_manifest")
convert_to_vips = _load("convert_to_vips")
create_lmdb = _load("create_lmdb")

# not images, or hidden: every scan leaves these out
OTHERS = [
    "notes.txt",
    "Thumbs.db",
    "a.xmp",
    ".DS_Store",
    "._img0.png",
    ".thumbs/t.png",
    "sub/.cache/c.png",
    "sub/._s.png",
]


def _tree(root: Path, with_vips: bool) -> set[str]:
    """Write empty files of every image extension and some others; return the
    images, relative to ``root``."""
    images = {
        f"img{i}{ext}"
        for i, ext in enumerate(IMAGE_EXTS)
        if with_vips or ext not in VIPS_EXTS
    } | {"UPPER.PNG", "sub/s.png"}
    for rel in sorted(images) + OTHERS:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return images


def _rel(paths: object, root: Path) -> set[str]:
    return {Path(p).relative_to(root).as_posix() for p in paths}  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def isolated_index_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRAINNER_ZIP_INDEX_DIR", str(tmp_path / "zip_index"))
    close_zip_handles()


def test_scans_and_scripts_agree_on_images(tmp_path: Path) -> None:
    root = tmp_path / "imgs"
    images = _tree(root, with_vips=True)

    assert _rel(make_lr.list_images(root)[0], root) == images
    assert make_lr.list_images(root)[1] == 3  # notes.txt, Thumbs.db, a.xmp
    tiles = tile_dataset.list_images(root)[0]
    assert _rel((p for (p,) in tiles.values()), root) == images
    assert _rel(symlinks_to_manifest.scan(str(root)).values(), root) == images
    converted = convert_to_vips.find_sources(root, tmp_path / "out")
    assert _rel((src for src, _ in converted), root) == {
        rel for rel in images if not rel.lower().endswith(VIPS_EXTS)
    }
    # training pairs files by content, so it keeps a.xmp too; its images match
    training = _rel(paths_from_folder(str(root)), root)
    assert {rel for rel in training if is_image_name(rel)} == images
    assert training - images == {"a.xmp"}

    # LMDBs and zips can't hold .v files
    plain = tmp_path / "plain"
    images = _tree(plain, with_vips=False)
    paths, _ = create_lmdb.prepare_keys_folder(str(plain))
    assert {Path(p).as_posix() for p in paths} == images
    zp = tmp_path / "plain.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for rel in sorted(images) + OTHERS:
            zf.writestr(rel, b"")
    in_zip = {p.split("plain.zip/", 1)[1] for p in paths_from_folder(str(zp))}
    assert {rel for rel in in_zip if is_image_name(rel)} == images
    assert in_zip - images == {"a.xmp"}


def test_no_module_keeps_its_own_extension_list() -> None:
    shared = (IMAGE_EXTS, VIDEO_FRAME_EXTS, VIPS_EXTS)
    for module in (
        make_lr,
        tile_dataset,
        symlinks_to_manifest,
        convert_to_vips,
        create_lmdb,
        zip_util,
        data_util,
        paired_video_dataset,
        single_video_dataset,
    ):
        for name, value in vars(module).items():
            if isinstance(value, tuple | set | frozenset) and (
                ".png" in value or ".v" in value
            ):
                assert any(value is s for s in shared), f"{module.__name__}.{name}"
    assert set(VIDEO_FRAME_EXTS) <= set(IMAGE_EXTS)
    assert set(VIPS_EXTS) <= set(IMAGE_EXTS)


def test_video_datasets_read_tiff_frames(tmp_path: Path) -> None:
    for name in ("f000.tiff", "f001.tif", "f002.png", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    files = paired_video_dataset._list_video_files(str(tmp_path), False)  # noqa: SLF001
    assert files == ["f000.tiff", "f001.tif", "f002.png"]


def test_is_hidden() -> None:
    assert is_hidden(".DS_Store")
    assert is_hidden("._a b.png")
    assert is_hidden(".thumbs/t.png")
    assert is_hidden("sub\\.cache\\c.png")
    assert not is_hidden("sub/a.png")
    assert not is_hidden("./a.png")
    assert not is_hidden("a.b/c.png")


def test_shared_module_does_not_import_torch() -> None:
    # tile_dataset.py and convert_to_vips.py use it and must not load torch
    code = (
        "import sys, traiNNer.dataset_files; "
        "assert 'torch' not in sys.modules and 'traiNNer.utils' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
