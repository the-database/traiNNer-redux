import os
import pickle
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import msgspec
import numpy as np
import pytest
from traiNNer.data.manifest import ManifestPaths, read_manifest
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.utils.redux_options import DatasetOptions

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "datasets" / "val" / "dataset1"
SCRIPT = REPO / "scripts" / "data_preparation" / "symlinks_to_manifest.py"


def _opt(manifest: Path, phase: str = "train", extra: str = "") -> DatasetOptions:
    opt_str = f"""
name: Test
type: PairedImageDataset
manifest: {manifest.as_posix()}
io_backend:
    type: disk
scale: 4
gt_size: 128
use_hflip: true
use_rot: true
phase: {phase}
{extra}
"""
    return msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_manifest_paths_expand_counts() -> None:
    paths = ManifestPaths(["a", "b", "c"], ["A", "B", "C"], [2, 1, 3], ["x", "y", "x"])
    assert len(paths) == 6
    assert paths.num_pairs == 3
    expected = ["a", "a", "b", "c", "c", "c"]
    assert [paths[i]["lq_path"] for i in range(6)] == expected
    assert [p["gt_path"] for p in paths] == [e.upper() for e in expected]
    assert [p["lq_path"] for p in paths[::2]] == ["a", "b", "c"]
    assert paths[-1]["lq_path"] == "c"
    assert paths.group_counts() == {"x": 5, "y": 1}
    with pytest.raises(IndexError):
        paths[6]


def test_read_manifest_resolves_and_validates(tmp_path: Path) -> None:
    # A relative path can't cross drives on Windows (tmp_path may be on C: and
    # the repo on D:), so the relative entry points at a copy under tmp_path.
    (tmp_path / "lr").mkdir()
    shutil.copy(DATA / "lr" / "0007.png", tmp_path / "lr" / "0007.png")
    lq = os.path.join("lr", "0007.png")
    gt = DATA / "hr" / "0007.png"
    manifest = _write(
        tmp_path / "m.tsv",
        [
            "# count\tlq\tgt\tgroup",
            "",
            f"3\t{lq}\t{gt}\tclean",
            f"1\t{DATA / 'lr' / '0008.png'}\t{DATA / 'hr' / '0008.png'}",
        ],
    )
    paths = read_manifest(str(manifest))
    assert len(paths) == 4
    # relative paths resolve against the manifest's folder
    assert Path(paths[0]["lq_path"]).samefile(tmp_path / "lr" / "0007.png")
    assert paths.group_counts() == {"clean": 3, "(none)": 1}


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("2\tonly_two", "expected 3 or 4"),
        ("x\ta\tb", "not an integer"),
        ("0\ta\tb", "at least 1"),
    ],
)
def test_read_manifest_rejects_bad_lines(
    tmp_path: Path, line: str, message: str
) -> None:
    manifest = _write(tmp_path / "m.tsv", [line])
    with pytest.raises(ValueError, match=message):
        read_manifest(str(manifest))


def test_read_manifest_reports_missing_files(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path / "m.tsv", [f"1\t{tmp_path / 'nope.png'}\t{DATA / 'hr' / '0007.png'}"]
    )
    with pytest.raises(ValueError, match="1 files listed"):
        read_manifest(str(manifest))
    with pytest.raises(ValueError, match="no image pairs"):
        read_manifest(str(_write(tmp_path / "empty.tsv", ["# nothing"])))


def test_paired_dataset_reads_manifest(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path / "m.tsv",
        [
            f"5\t{DATA / 'lr' / '0007.png'}\t{DATA / 'hr' / '0007.png'}\ta",
            f"1\t{DATA / 'lr' / '0008.png'}\t{DATA / 'hr' / '0008.png'}\tb",
        ],
    )
    dataset = PairedImageDataset(_opt(manifest))
    assert len(dataset) == 6
    seen = Counter(Path(dataset.paths[i]["gt_path"]).name for i in range(len(dataset)))
    assert seen == {"0007.png": 5, "0008.png": 1}
    item = dataset[5]
    assert "gt" in item and "lq" in item and "gt_path" in item
    assert Path(item["gt_path"]).name == "0008.png"
    assert tuple(item["gt"].shape) == (3, 128, 128)
    assert tuple(item["lq"].shape) == (3, 32, 32)

    # workers receive the dataset pickled
    clone = pickle.loads(pickle.dumps(dataset))
    assert len(clone) == 6
    assert clone.paths[5] == dataset.paths[5]
    assert isinstance(clone.paths, ManifestPaths)
    assert isinstance(dataset.paths, ManifestPaths)
    assert np.array_equal(clone.paths.ends, dataset.paths.ends)


def test_paired_dataset_manifest_rejects_other_modes(tmp_path: Path) -> None:
    manifest = _write(
        tmp_path / "m.tsv",
        [f"1\t{DATA / 'lr' / '0007.png'}\t{DATA / 'hr' / '0007.png'}"],
    )
    with pytest.raises(ValueError, match="training datasets only"):
        PairedImageDataset(_opt(manifest, phase="val"))
    with pytest.raises(ValueError, match="not both"):
        PairedImageDataset(_opt(manifest, extra=f"dataroot_gt: [{DATA / 'hr'}]"))


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("creating symlinks needs Developer Mode or admin on Windows")


def test_symlinks_to_manifest_matches_symlink_dataset(tmp_path: Path) -> None:
    # Link to copies under tmp_path: --relative needs the targets on the
    # manifest's drive, and on Windows tmp_path and the repo can differ.
    data = tmp_path / "data"
    shutil.copytree(DATA / "hr", data / "hr")
    shutil.copytree(DATA / "lr", data / "lr")
    hr, lr = tmp_path / "links" / "hr", tmp_path / "links" / "lr"
    hr.mkdir(parents=True)
    lr.mkdir(parents=True)
    plan = {"0007": 3, "0008": 2}
    n = 0
    for stem, repeats in plan.items():
        for _ in range(repeats):
            n += 1
            _symlink_or_skip(hr / f"{n:04d}.png", data / "hr" / f"{stem}.png")
            _symlink_or_skip(lr / f"{n:04d}.png", data / "lr" / f"{stem}.png")

    out = tmp_path / "out" / "mix.tsv"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--gt",
            str(hr),
            "--lq",
            str(lr),
            "-o",
            str(out),
            "--relative",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "2 pairs, 5 samples" in result.stdout

    paths = read_manifest(str(out))
    assert len(paths) == 5
    got = Counter(Path(p["gt_path"]).name for p in paths)
    assert got == {"0007.png": 3, "0008.png": 2}
    # links were followed to their targets, not kept as link paths
    assert all(Path(p["lq_path"]).parent.samefile(data / "lr") for p in paths)

    # an existing manifest isn't overwritten without --overwrite
    again = subprocess.run(
        [sys.executable, str(SCRIPT), "--gt", str(hr), "--lq", str(lr), "-o", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert again.returncode != 0
    assert "--overwrite" in again.stderr


def test_symlinks_to_manifest_relative_across_drives_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows' relpath raises ValueError across drives; fake that here.
    import importlib.util

    spec = importlib.util.spec_from_file_location("symlinks_to_manifest", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def relpath(path: str, start: str) -> str:
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(mod.os.path, "relpath", relpath)
    counts = Counter({("D:/x/lr/a.png", "D:/x/hr/a.png", "x"): 1})
    out = tmp_path / "m.tsv"
    with pytest.raises(SystemExit) as exc:
        mod.write(counts, out, True, "gt")
    assert "different drives" in str(exc.value.code)
    assert not out.exists()
    # Absolute paths don't need relpath.
    mod.write(counts, out, False, "gt")
    assert "D:/x/lr/a.png" in out.read_text(encoding="utf-8")


def test_paired_dataset_manifest_checks_pair_sizes(tmp_path: Path) -> None:
    # 0007's LR paired with itself as HR: 128x128 is not 4x 128x128
    manifest = _write(
        tmp_path / "m.tsv",
        [
            f"3\t{DATA / 'lr' / '0007.png'}\t{DATA / 'hr' / '0007.png'}",
            f"2\t{DATA / 'lr' / '0007.png'}\t{DATA / 'lr' / '0007.png'}",
        ],
    )
    with pytest.raises(ValueError, match=r"1 of 2 training pairs[\s\S]*HR 128x128"):
        PairedImageDataset(_opt(manifest))


def test_symlinks_to_manifest_skips_dot_files_and_folders(tmp_path: Path) -> None:
    """macOS ._ twins and folders such as .thumbs/ aren't pairs, as in training."""
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    shutil.copytree(DATA / "hr", hr)
    shutil.copytree(DATA / "lr", lr)
    (hr / "._0007.png").write_bytes(b"AppleDouble")
    (lr / ".thumbs").mkdir()
    shutil.copy(DATA / "lr" / "0007.png", lr / ".thumbs" / "extra.png")
    out = tmp_path / "mix.tsv"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--gt", str(hr), "--lq", str(lr), "-o", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    count = len(list((DATA / "hr").iterdir()))
    assert f"{count} pairs, {count} samples" in result.stdout
    names = {Path(p["gt_path"]).name for p in read_manifest(str(out))}
    assert names == {p.name for p in (DATA / "hr").iterdir()}
