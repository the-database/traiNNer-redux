from pathlib import Path

from traiNNer.utils.misc import scandir


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_scandir_skips_dot_entries(tmp_path: Path) -> None:
    _touch(tmp_path / "a.png")
    _touch(tmp_path / "sub" / "b.png")
    # macOS metadata: a .DS_Store file used to be opened as a folder
    # (NotADirectoryError), and files in dot folders used to be listed
    _touch(tmp_path / ".DS_Store")
    _touch(tmp_path / "sub" / ".DS_Store")
    _touch(tmp_path / "._a.png")
    _touch(tmp_path / ".hidden" / "c.png")

    found = sorted(Path(p).as_posix() for p in scandir(str(tmp_path), recursive=True))
    assert found == ["a.png", "sub/b.png"]

    assert sorted(scandir(str(tmp_path))) == ["a.png"]


def test_scandir_full_path_and_suffix(tmp_path: Path) -> None:
    _touch(tmp_path / "a.png")
    _touch(tmp_path / "a.txt")
    _touch(tmp_path / "sub" / "b.png")

    found = sorted(scandir(str(tmp_path), suffix="png", recursive=True, full_path=True))
    assert found == sorted([str(tmp_path / "a.png"), str(tmp_path / "sub" / "b.png")])
