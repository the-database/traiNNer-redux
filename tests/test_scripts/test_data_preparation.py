"""Tests for check_dataset.py, make_lr.py, tile_dataset.py and their _common.py."""

import importlib
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvips

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "data_preparation"
CHECK = SCRIPTS / "check_dataset.py"
MAKE_LR = SCRIPTS / "make_lr.py"
TILE = SCRIPTS / "tile_dataset.py"


@pytest.fixture
def common() -> Iterator[Any]:
    """scripts/data_preparation/_common.py, imported the way the scripts import it."""
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("_common")
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture
def make_lr_module(common: Any) -> Any:
    return importlib.import_module("make_lr")


def run(script: Path, *args: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *map(str, args), "--workers", "1"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def write_image(
    path: Path,
    width: int,
    height: int,
    channels: int = 3,
    dtype: Any = np.uint8,
    seed: int = 0,
) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    top = 65535 if dtype == np.uint16 else 255
    arr = np.random.default_rng(seed).integers(
        0, top + 1, (height, width, channels), dtype=dtype
    )
    if dtype == np.uint16:
        interpretation = "rgb16" if channels >= 3 else "grey16"
    else:
        interpretation = "srgb" if channels >= 3 else "b-w"
    img: Any = pyvips.Image.new_from_array(arr)
    img.copy(interpretation=interpretation).write_to_file(str(path))
    return arr


def read_image(path: Path) -> np.ndarray:
    arr = pyvips.Image.new_from_file(str(path)).numpy()
    return arr[:, :, None] if arr.ndim == 2 else arr


def paired(root: Path, names: list[str], scale: int = 2, lr_size: int = 16) -> None:
    for i, name in enumerate(names):
        write_image(root / "hr" / name, lr_size * scale, lr_size * scale, seed=i)
        write_image(root / "lr" / name, lr_size, lr_size, seed=i)


# ---------------------------------------------------------------- _common.py


def test_common_copies_agree_with_the_trainer(common: Any, tmp_path: Path) -> None:
    from traiNNer.data import data_util
    from traiNNer.utils import config_lint, zip_util
    from traiNNer.utils.img_util import vipsimfrompath

    assert common.IMAGE_EXTS == zip_util._MEDIA_EXTS  # noqa: SLF001
    assert common.SIDECAR_NAMES == data_util._SIDECAR_NAMES  # noqa: SLF001
    assert common.SIDECAR_EXTS == data_util._SIDECAR_EXTS  # noqa: SLF001
    assert common.usable_cpus() == config_lint.usable_cpus()
    for name, channels, dtype in (("a.png", 3, np.uint8), ("b.png", 1, np.uint16)):
        write_image(tmp_path / name, 8, 6, channels, dtype)
        np.testing.assert_array_equal(
            common.vipsimfrompath(str(tmp_path / name)).numpy(),
            vipsimfrompath(str(tmp_path / name)).numpy(),
        )


def test_list_folder_matches_the_trainer(common: Any, tmp_path: Path) -> None:
    from traiNNer.utils import scandir

    for name in ("a.png", "sub/b.png", ".dotdir/c.png"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    expected = sorted(
        p.replace(os.sep, "/") for p in scandir(str(tmp_path), recursive=True)
    )
    assert common.list_folder(tmp_path).names == expected
    assert ".dotdir/c.png" in expected
    # the trainer's scan stops on a file whose name starts with a dot, so the
    # listing reports it
    (tmp_path / "sub" / ".DS_Store").write_bytes(b"x")
    with pytest.raises(NotADirectoryError):
        list(scandir(str(tmp_path), recursive=True))
    assert common.list_folder(tmp_path).broken == ["sub/.DS_Store"]


def test_check_dataset_reports_hidden_files(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png"])
    (tmp_path / "lr" / "._a.png").write_bytes(b"x")
    result = run(CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2)
    assert result.returncode == 1
    assert "Hidden files (names starting with a dot)" in result.stdout
    assert "._a.png" in result.stdout


@pytest.mark.parametrize("filename_tmpl", ["{}", "{}x2"])
def test_pairing_matches_the_trainer(
    common: Any, tmp_path: Path, filename_tmpl: str
) -> None:
    from traiNNer.data.data_util import paired_paths_from_folder

    hr, lr = tmp_path / "hr", tmp_path / "lr"
    lr_name = filename_tmpl.format
    files = {
        hr: ["a.png", "sub/b.png", "c.png", "c.xmp", "d.png", "Thumbs.db", "e.jpg"],
        lr: [
            f"{lr_name('a')}.png",
            f"sub/{lr_name('b')}.png",
            f"{lr_name('c')}.png",
            f"{lr_name('d')}.png",
            f"{lr_name('d')}.jpg",
            "notes.txt",
            f"{lr_name('e')}.png",
        ],
    }
    for folder, names in files.items():
        for name in names:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"x")
    if filename_tmpl != "{}":
        # an HR file without an LR file is skipped with a template
        (hr / "f.png").write_bytes(b"x")

    expected = {
        (Path(p["lq_path"]), Path(p["gt_path"]))
        for p in paired_paths_from_folder(
            ([str(lr)], [str(hr)]), ("lq", "gt"), filename_tmpl
        )
    }
    pairing = common.pair_names(
        common.list_folder(lr).names, common.list_folder(hr).names, filename_tmpl
    )
    got = {
        (lr.joinpath(*a.split("/")), hr.joinpath(*b.split("/")))
        for a, b in pairing.pairs
    }
    assert got == expected
    assert len(got) == 5
    if filename_tmpl == "{}":
        assert pairing.hr_only == pairing.lr_only == []
    else:
        assert pairing.hr_only == ["f.png"]
    # d.jpg is left out for d.png, c.xmp for c.png
    shadowed = pairing.lr_shadowed + pairing.hr_shadowed
    assert (f"{lr_name('d')}.jpg", f"{lr_name('d')}.png") in shadowed
    assert ("c.xmp", "c.png") in shadowed
    assert sorted(pairing.sidecars) == ["Thumbs.db", "notes.txt"]


def test_clamp_workers_on_windows(common: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(common.sys, "platform", "win32")
    assert common.clamp_workers(128) == 61
    assert common.clamp_workers(0) == 1
    monkeypatch.setattr(common.sys, "platform", "linux")
    assert common.clamp_workers(128) == 128


def test_run_jobs_stops_once_when_a_worker_dies(common: Any) -> None:
    errors: list[str] = []
    with pytest.raises(common.PoolBrokenError):
        list(common.run_jobs(os._exit, [(1,), (2,)], 1, lambda i, r: errors.append(r)))
    assert errors == []


def test_run_jobs_reports_failures_and_goes_on(common: Any) -> None:
    errors: list[tuple[int, str]] = []
    results = list(
        common.run_jobs(
            int, [("1",), ("x",), ("3",)], 1, lambda i, r: errors.append((i, r))
        )
    )
    assert results == [(0, 1), (2, 3)]
    assert errors == [(1, "invalid literal for int() with base 10: 'x'")]


def test_scripts_do_not_import_torch(tmp_path: Path) -> None:
    # Windows spawns each worker and re-imports the script there; torch costs about
    # 1.8 GiB of commit memory per process. Run every script, and a worker of each
    # started with spawn, and check torch was never loaded.
    paired(tmp_path, ["a.png"])
    driver = tmp_path / "driver.py"
    driver.write_text(
        textwrap.dedent(
            f"""
            import multiprocessing, runpy, sys
            from concurrent.futures import ProcessPoolExecutor
            from pathlib import Path

            scripts = Path({str(SCRIPTS)!r})
            root = Path({str(tmp_path)!r})
            sys.path.insert(0, str(scripts))
            import check_dataset, make_lr, tile_dataset

            def probe():
                check_dataset.inspect(str(root / "hr" / "a.png"))
                settings = make_lr.Settings(2, "catrom", True, 90)
                make_lr.make_lr(root / "hr" / "a.png", root / "w" / "a.png", settings)
                tile = tile_dataset.Settings(16, 16, 0, 1, 1.0, False)
                tile_dataset.tile_image(root / "hr" / "a.png", root / "t", "a", tile)
                return [m for m in ("torch", "traiNNer") if m in sys.modules]

            if __name__ == "__main__":
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                    print("worker loaded:", pool.submit(probe).result())
                runs = [
                    ("check_dataset.py", ["--help"]),
                    ("check_dataset.py", ["--hr", str(root / "hr"), "--lr",
                     str(root / "lr"), "--scale", "2", "--workers", "1"]),
                    ("make_lr.py", ["--input", str(root / "hr"), "--output",
                     str(root / "m"), "--scale", "2", "--workers", "1"]),
                    ("tile_dataset.py", ["--input", str(root / "hr"), "--output",
                     str(root / "u"), "--size", "16", "--workers", "1"]),
                ]
                for script, argv in runs:
                    sys.argv = [script, *argv]
                    try:
                        runpy.run_path(str(scripts / script), run_name="__main__")
                    except SystemExit as exc:
                        assert not exc.code, (script, exc.code)
                print("parent loaded:", [m for m in ("torch", "traiNNer") if m in sys.modules])
            """
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(driver)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "worker loaded: []" in result.stdout
    assert "parent loaded: []" in result.stdout


# ---------------------------------------------------------------- check_dataset.py


def test_check_dataset_passes_a_clean_dataset(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png", "sub/b.png"])
    (tmp_path / "hr" / "Thumbs.db").write_bytes(b"x")
    result = run(CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Checked 2 pairs" in result.stdout
    assert "No problems found." in result.stdout
    assert "1 sidecar files" in result.stdout


@pytest.mark.parametrize(
    ("case", "heading"),
    [
        ("hr_only", "HR files with no LR file (training stops with an error)"),
        ("lr_only", "LR files with no HR file (training stops with an error)"),
        ("ratio", "isn't exactly scale times the LR image"),
        ("corrupt", "Files that can't be read as images"),
        ("truncated", "Files that can't be read as images"),
        ("small", "LR images smaller than the 12x12 LR patch"),
        ("gray_color", "Pairs where one image is grayscale and the other is color"),
        ("same_stem", "Files with the same name apart from the extension"),
    ],
)
def test_check_dataset_finds_each_problem(
    tmp_path: Path, case: str, heading: str
) -> None:
    paired(tmp_path, ["a.png"])
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    if case == "hr_only":
        write_image(hr / "x.png", 32, 32)
    elif case == "lr_only":
        write_image(lr / "x.png", 16, 16)
    elif case == "ratio":
        write_image(hr / "x.png", 32, 30)
        write_image(lr / "x.png", 16, 16)
    elif case == "corrupt":
        (hr / "x.png").write_bytes(b"not an image")
        write_image(lr / "x.png", 16, 16)
    elif case == "truncated":
        write_image(hr / "x.png", 32, 32)
        (hr / "x.png").write_bytes((hr / "x.png").read_bytes()[:200])
        write_image(lr / "x.png", 16, 16)
    elif case == "small":
        write_image(hr / "x.png", 16, 16)
        write_image(lr / "x.png", 8, 8)
    elif case == "gray_color":
        write_image(hr / "x.png", 32, 32)
        write_image(lr / "x.png", 16, 16, channels=1)
    elif case == "same_stem":
        write_image(hr / "a.jpg", 32, 32)
    result = run(CHECK, "--hr", hr, "--lr", lr, "--scale", 2, "--lq-size", 12)
    assert result.returncode == 1, result.stdout + result.stderr
    assert heading in result.stdout
    assert "Traceback" not in result.stderr


def test_check_dataset_finds_names_that_differ_only_by_case(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png"])
    write_image(tmp_path / "hr" / "A.png", 32, 32)
    if len(list((tmp_path / "hr").iterdir())) < 2:
        pytest.skip("this filesystem ignores letter case")
    result = run(CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2)
    assert result.returncode == 1
    assert "only letter case differs" in result.stdout
    # A.png has no LR file; the hint names the LR file that differs by case
    assert "letter case differs from a.png" in result.stdout


def test_check_dataset_notes_alpha_and_grayscale_without_failing(
    tmp_path: Path,
) -> None:
    write_image(tmp_path / "hr" / "a.png", 32, 32, channels=4)
    write_image(tmp_path / "lr" / "a.png", 16, 16, channels=4)
    write_image(tmp_path / "hr" / "b.png", 32, 32, channels=1)
    write_image(tmp_path / "lr" / "b.png", 16, 16, channels=1)
    result = run(CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2)
    assert result.returncode == 0, result.stdout
    assert (
        "Images with an alpha channel (training drops the alpha channel): 2"
        in result.stdout
    )
    assert "Grayscale images (training converts them to RGB): 2" in result.stdout


def test_check_dataset_template_skips_are_reported(tmp_path: Path) -> None:
    write_image(tmp_path / "hr" / "a.png", 32, 32)
    write_image(tmp_path / "hr" / "b.png", 32, 32)
    write_image(tmp_path / "lr" / "ax2.png", 16, 16)
    write_image(tmp_path / "lr" / "zx2.png", 16, 16)
    result = run(
        CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2,
        "--filename-tmpl", "{}x2",
    )  # fmt: skip
    assert result.returncode == 1
    assert "Checked 1 pairs" in result.stdout
    assert "named by filename_tmpl '{}x2' (training skips them): 1" in result.stdout
    assert (
        "LR files that no HR file pairs with (training doesn't use them): 1"
        in result.stdout
    )


def test_check_dataset_hr_only(tmp_path: Path) -> None:
    write_image(tmp_path / "hr" / "a.png", 64, 64)
    write_image(tmp_path / "hr" / "b.png", 32, 32)
    result = run(CHECK, "--hr", tmp_path / "hr", "--gt-size", 48)
    assert result.returncode == 1
    assert "Checked 2 images" in result.stdout
    assert (
        "smaller than the 48x48 HR patch (training pads them with black): 1"
        in result.stdout
    )
    # HR-only datasets read every file, so a readme is a file training can't read
    (tmp_path / "hr" / "readme.txt").write_text("hi", encoding="utf-8")
    result = run(CHECK, "--hr", tmp_path / "hr")
    assert result.returncode == 1
    assert "readme.txt" in result.stdout


def test_check_dataset_lists_the_first_ten_unless_verbose(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png"])
    for i in range(12):
        write_image(tmp_path / "hr" / f"x{i:02d}.png", 32, 32)
    report = tmp_path / "report.txt"
    args = ["--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2]
    result = run(CHECK, *args, "--report", report)
    assert "... and 2 more (--verbose lists all)" in result.stdout
    assert "x11.png" not in result.stdout
    assert "x11.png" in report.read_text(encoding="utf-8")
    assert "x11.png" in run(CHECK, *args, "--verbose").stdout


def test_check_dataset_reads_a_config(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png", "b.png"], lr_size=16)
    config = tmp_path / "train.yml"

    def write(extra: str) -> None:
        config.write_text(
            textwrap.dedent(
                f"""
                name: test
                scale: 2
                datasets:
                  train:
                    type: PairedImageDataset
                    dataroot_gt: [{(tmp_path / "hr").as_posix()}]
                    dataroot_lq: {(tmp_path / "lr").as_posix()}
                    lq_size: 20
                {extra}
                """
            ),
            encoding="utf-8",
        )

    write("")
    result = run(CHECK, "-opt", config)
    assert result.returncode == 1
    assert (
        "LR images smaller than the 20x20 LR patch (training stops on them): 2"
        in result.stdout
    )
    write("    meta_info: meta.txt")
    result = run(CHECK, "-opt", config)
    assert result.returncode == 2
    assert "meta_info" in result.stderr
    assert run(CHECK, "-opt", config, "--scale", 2).returncode == 2


def test_check_dataset_reads_a_manifest(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png", "b.png"])
    manifest = tmp_path / "m.tsv"
    manifest.write_text(
        "# count lq gt\n3\tlr/a.png\thr/a.png\tcats\n1\tlr/b.png\thr/b.png\n",
        encoding="utf-8",
    )
    result = run(CHECK, "--manifest", manifest, "--scale", 2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Checked 2 pairs" in result.stdout
    manifest.write_text(
        "1\tlr/a.png\thr/a.png\nx\tlr/b.png\thr/b.png\n1\tlr/c.png\thr/c.png\n",
        encoding="utf-8",
    )
    result = run(CHECK, "--manifest", manifest, "--scale", 2)
    assert result.returncode == 1
    assert "line 2: count 'x' isn't a number" in result.stdout
    assert "Files listed in the manifest that don't exist: 2" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["--hr", "missing"],
        ["--hr", "hr", "--lr", "lr"],  # no --scale
        ["--lr", "lr", "--scale", "2"],
        ["--hr", "hr.zip", "--lr", "lr", "--scale", "2"],
        ["--hr", "hr", "--lr", "lr", "lr", "--scale", "2"],
        ["--hr", "hr", "--lq-size", "12"],  # no --scale to convert it
    ],
)
def test_check_dataset_usage_errors_exit_2(tmp_path: Path, args: list[str]) -> None:
    paired(tmp_path, ["a.png"])
    (tmp_path / "hr.zip").write_bytes(b"PK")
    result = subprocess.run(
        [sys.executable, str(CHECK), *args],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------- make_lr.py


def test_make_lr_keeps_names_layout_channels_and_depth(tmp_path: Path) -> None:
    src, out = tmp_path / "hr", tmp_path / "lr"
    write_image(src / "a.png", 40, 24)
    write_image(src / "sub" / "b.png", 40, 24, channels=4)
    write_image(src / "c.png", 40, 24, channels=1, dtype=np.uint16)
    (src / "notes.txt").write_text("x", encoding="utf-8")
    result = run(MAKE_LR, "--input", src, "--output", out, "--scale", 4)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 LR images written, 0 skipped" in result.stdout
    assert "Skipped: not an image file: 1" in result.stdout
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.png")) == [
        "a.png", "c.png", "sub/b.png",
    ]  # fmt: skip
    for name, channels, dtype in (
        ("a.png", 3, np.uint8),
        ("sub/b.png", 4, np.uint8),
        ("c.png", 1, np.uint16),
    ):
        lr = read_image(out / name)
        assert lr.shape == (6, 10, channels)
        assert lr.dtype == dtype
    # no temporary files left behind
    assert not [p for p in out.rglob("*") if p.name.startswith(".")]
    # the result pairs with its HR folder
    assert run(CHECK, "--hr", src, "--lr", out, "--scale", 4).returncode == 0


def test_make_lr_skips_existing_outputs_unless_overwrite(tmp_path: Path) -> None:
    src, out = tmp_path / "hr", tmp_path / "lr"
    write_image(src / "a.png", 16, 16)
    args = ["--input", src, "--output", out, "--scale", 2]
    assert run(MAKE_LR, *args).returncode == 0
    (out / "a.png").write_bytes(b"old")
    result = run(MAKE_LR, *args)
    assert (
        "0 LR images written, 1 skipped because they exist (--overwrite"
        in result.stdout
    )
    assert (out / "a.png").read_bytes() == b"old"
    result = run(MAKE_LR, *args, "--overwrite")
    assert "1 LR images written, 0 skipped" in result.stdout
    assert read_image(out / "a.png").shape == (8, 8, 3)


def test_make_lr_dry_run_writes_nothing(tmp_path: Path) -> None:
    write_image(tmp_path / "hr" / "a.png", 16, 16)
    result = run(
        MAKE_LR, "--input", tmp_path / "hr", "--output", tmp_path / "lr", "--scale", 2,
        "--dry-run",
    )  # fmt: skip
    assert result.returncode == 0
    assert "Dry run: 1 LR images would be written" in result.stdout
    assert not (tmp_path / "lr").exists()


def test_make_lr_reports_sizes_training_rejects_and_failures(tmp_path: Path) -> None:
    write_image(tmp_path / "hr" / "a.png", 18, 16)
    (tmp_path / "hr" / "b.png").write_bytes(b"not a png")
    result = run(
        MAKE_LR, "--input", tmp_path / "hr", "--output", tmp_path / "lr", "--scale", 4
    )
    assert result.returncode == 1
    assert "HR size isn't a multiple of 4" in result.stdout
    assert "Failed: 1" in result.stdout
    assert read_image(tmp_path / "lr" / "a.png").shape == (4, 4, 3)


def test_make_lr_chroma_subsample_and_jpeg(tmp_path: Path) -> None:
    src = tmp_path / "hr"
    write_image(src / "a.png", 36, 20)  # LR 9x5: odd sides
    write_image(src / "g.png", 36, 20, channels=1)
    plain = tmp_path / "plain"
    assert run(MAKE_LR, "--input", src, "--output", plain, "--scale", 4).returncode == 0
    chroma = tmp_path / "chroma"
    result = run(
        MAKE_LR, "--input", src, "--output", chroma, "--scale", 4, "--chroma-subsample"
    )
    assert result.returncode == 0
    assert "--chroma-subsample did nothing" in result.stdout
    a_plain, a_chroma = read_image(plain / "a.png"), read_image(chroma / "a.png")
    assert a_chroma.shape == a_plain.shape == (5, 9, 3)
    assert not np.array_equal(a_chroma, a_plain)
    np.testing.assert_array_equal(
        read_image(chroma / "g.png"), read_image(plain / "g.png")
    )
    jpeg = tmp_path / "jpeg"
    result = run(
        MAKE_LR, "--input", src, "--output", jpeg, "--scale", 4, "--jpeg-quality", 30
    )
    assert result.returncode == 0
    assert read_image(jpeg / "a.png").shape == (5, 9, 3)
    assert not np.array_equal(read_image(jpeg / "a.png"), a_plain)


def test_make_lr_png_and_name_clashes(tmp_path: Path) -> None:
    write_image(tmp_path / "hr" / "a.jpg", 16, 16)
    write_image(tmp_path / "hr" / "b.webp", 16, 16)
    args = ["--input", tmp_path / "hr", "--output", tmp_path / "lr", "--scale", 2]
    assert run(MAKE_LR, *args, "--png").returncode == 0
    assert sorted(p.name for p in (tmp_path / "lr").iterdir()) == ["a.png", "b.png"]
    write_image(tmp_path / "hr" / "a.png", 16, 16)
    result = run(MAKE_LR, *args, "--png")
    assert result.returncode == 2
    assert "a.jpg, a.png" in result.stderr


def test_make_lr_box_filter_averages_blocks(make_lr_module: Any) -> None:
    img = np.random.default_rng(0).random((12, 8, 3)).astype(np.float32)
    out = make_lr_module.resize(img, 4, 6, "box")
    expected = img.reshape(6, 2, 4, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("name", ["catrom", "mitchell", "lanczos", "linear", "nearest"])
def test_make_lr_filters_keep_flat_images_flat(make_lr_module: Any, name: str) -> None:
    img = np.full((24, 20, 3), 0.25, dtype=np.float32)
    out = make_lr_module.resize(img, 5, 6, name)
    np.testing.assert_allclose(out, 0.25, atol=1e-6)


def test_make_lr_matches_chainner_ext(make_lr_module: Any, tmp_path: Path) -> None:
    """The old create_lrs_* scripts resized with chainner_ext's Catmull-Rom.

    chainner_ext isn't installed in CI, and its resize crashes on Python 3.14, so
    it runs in a separate process and the test is skipped where it can't run.
    """
    img = np.random.default_rng(0).random((40, 36, 3)).astype(np.float32)
    np.save(tmp_path / "in.npy", img)
    code = textwrap.dedent(
        f"""
        import numpy as np
        from chainner_ext import ResizeFilter, resize
        img = np.load({str(tmp_path / "in.npy")!r})
        out = resize(img, (9, 10), ResizeFilter.CubicCatrom, False)
        np.save({str(tmp_path / "out.npy")!r}, out)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        pytest.skip(f"chainner_ext's resize doesn't run here: {result.stderr[-200:]}")
    expected = np.load(tmp_path / "out.npy")
    np.testing.assert_allclose(
        make_lr_module.resize(img, 9, 10, "catrom"), expected, atol=1e-6
    )


# ---------------------------------------------------------------- tile_dataset.py


def test_tile_dataset_positions_and_edges(tmp_path: Path) -> None:
    arr = write_image(tmp_path / "hr" / "sub" / "x.png", 130, 100)
    out = tmp_path / "tiles"
    result = run(TILE, "--input", tmp_path / "hr", "--output", out, "--size", 50)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 images tiled: 6 tiles written" in result.stdout
    # x starts at 0, 50 and 80 (flush with the right edge), y at 0 and 50
    starts = [(0, 0), (50, 0), (80, 0), (0, 50), (50, 50), (80, 50)]
    for index, (x, y) in enumerate(starts, 1):
        tile = read_image(out / "sub" / f"x_s{index:03d}.png")
        np.testing.assert_array_equal(tile, arr[y : y + 50, x : x + 50])
    # a 30 pixel leftover strip is dropped with --min-size 31
    result = run(
        TILE, "--input", tmp_path / "hr", "--output", tmp_path / "t2", "--size", 50,
        "--min-size", 31,
    )  # fmt: skip
    assert "4 tiles written" in result.stdout
    # overlapping tiles with a step
    result = run(
        TILE, "--input", tmp_path / "hr", "--output", tmp_path / "t3", "--size", 50,
        "--step", 25,
    )  # fmt: skip
    assert "15 tiles written" in result.stdout  # x: 0 25 50 75 80, y: 0 25 50


def test_tile_dataset_paired_tiles_line_up(tmp_path: Path) -> None:
    hr = write_image(tmp_path / "hr" / "x.png", 64, 48)
    lr = write_image(tmp_path / "lr" / "xx2.png", 32, 24, seed=1)
    result = run(
        TILE, "--input", tmp_path / "hr", "--output", tmp_path / "ho",
        "--lr", tmp_path / "lr", "--lr-output", tmp_path / "lo", "--scale", 2,
        "--size", 32, "--filename-tmpl", "{}x2",
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 tile pairs written" in result.stdout
    names = sorted(p.name for p in (tmp_path / "ho").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "lo").iterdir())
    for index, (x, y) in enumerate([(0, 0), (32, 0), (0, 16), (32, 16)], 1):
        name = f"x_s{index:03d}.png"
        np.testing.assert_array_equal(
            read_image(tmp_path / "ho" / name), hr[y : y + 32, x : x + 32]
        )
        np.testing.assert_array_equal(
            read_image(tmp_path / "lo" / name),
            lr[y // 2 : y // 2 + 16, x // 2 : x // 2 + 16],
        )
    assert (
        run(
            CHECK, "--hr", tmp_path / "ho", "--lr", tmp_path / "lo", "--scale", 2
        ).returncode
        == 0
    )


def test_tile_dataset_skip_flat_drops_pairs_together(tmp_path: Path) -> None:
    hr = np.random.default_rng(0).integers(0, 256, (32, 64, 3), dtype=np.uint8)
    hr[:, :32] = 200  # the left tile is flat
    for folder, arr in (("hr", hr), ("lr", hr[::2, ::2])):
        (tmp_path / folder).mkdir()
        img: Any = pyvips.Image.new_from_array(np.ascontiguousarray(arr))
        img.copy(interpretation="srgb").pngsave(str(tmp_path / folder / "x.png"))
    result = run(
        TILE, "--input", tmp_path / "hr", "--output", tmp_path / "ho",
        "--lr", tmp_path / "lr", "--lr-output", tmp_path / "lo", "--scale", 2,
        "--size", 32, "--skip-flat", 2,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 tile pairs written" in result.stdout
    assert "1 dropped as flat (luma standard deviation below 2.0)" in result.stdout
    assert [p.name for p in (tmp_path / "ho").iterdir()] == ["x_s002.png"]
    assert [p.name for p in (tmp_path / "lo").iterdir()] == ["x_s002.png"]


def test_tile_dataset_reports_small_mismatched_and_lossy_inputs(tmp_path: Path) -> None:
    write_image(tmp_path / "hr" / "small.png", 20, 20)
    write_image(tmp_path / "hr" / "photo.jpg", 32, 32)
    out = tmp_path / "tiles"
    result = run(TILE, "--input", tmp_path / "hr", "--output", out, "--size", 32)
    assert result.returncode == 0
    assert "Skipped: smaller than one tile: 1" in result.stdout
    # a JPEG becomes a lossless PNG of the pixels training would read
    np.testing.assert_array_equal(
        read_image(out / "photo_s001.png"),
        pyvips.Image.new_from_file(str(tmp_path / "hr" / "photo.jpg")).numpy(),
    )
    write_image(tmp_path / "lr" / "photo.jpg", 15, 16)
    result = run(
        TILE, "--input", tmp_path / "hr", "--output", tmp_path / "ho",
        "--lr", tmp_path / "lr", "--lr-output", tmp_path / "lo", "--scale", 2,
        "--size", 32,
    )  # fmt: skip
    assert result.returncode == 1
    assert "not 2 times smaller" in result.stdout
    assert "Skipped: HR image without an LR image: 1" in result.stdout


def test_tile_dataset_skips_existing_and_dry_run(tmp_path: Path) -> None:
    write_image(tmp_path / "hr" / "x.png", 64, 32)
    args = ["--input", tmp_path / "hr", "--output", tmp_path / "t", "--size", 32]
    result = run(TILE, *args, "--dry-run")
    assert "Dry run: 1 images would give 2 tiles." in result.stdout
    assert not (tmp_path / "t").exists()
    assert "2 tiles written" in run(TILE, *args).stdout
    assert "0 tiles written, 2 skipped because they exist" in run(TILE, *args).stdout
    assert "2 tiles written" in run(TILE, *args, "--overwrite").stdout


@pytest.mark.parametrize(
    "args",
    [
        ["--size", "32", "--lr", "lr"],  # no --lr-output or --scale
        ["--size", "30", "--lr", "lr", "--lr-output", "lo", "--scale", "4"],
        ["--size", "32", "--scale", "2"],
        ["--size", "0"],
    ],
)
def test_tile_dataset_usage_errors_exit_2(tmp_path: Path, args: list[str]) -> None:
    paired(tmp_path, ["a.png"])
    result = subprocess.run(
        [sys.executable, str(TILE), "--input", "hr", "--output", "out", *args],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert not (tmp_path / "out").exists()
