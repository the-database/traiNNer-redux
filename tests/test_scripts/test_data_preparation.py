"""Tests for check_dataset.py and its _common.py."""

import importlib
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
import pyvips

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "data_preparation"
CHECK = SCRIPTS / "check_dataset.py"


@pytest.fixture
def common() -> Iterator[Any]:
    """scripts/data_preparation/_common.py, imported the way the scripts import it."""
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("_common")
    finally:
        sys.path.remove(str(SCRIPTS))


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
    # images the loader converts to sRGB: gray with alpha, and a float TIFF
    write_image(tmp_path / "gray_alpha.png", 8, 6, channels=2)
    floats = np.random.default_rng(0).random((6, 8, 3)).astype(np.float32)
    img: Any = pyvips.Image.new_from_array(floats)
    img.copy(interpretation="scrgb").write_to_file(str(tmp_path / "float.tif"))
    for name, before, after in (
        ("gray_alpha.png", ("uchar", 2), ("uchar", 4)),
        ("float.tif", ("float", 3), ("uchar", 3)),
    ):
        path = str(tmp_path / name)
        source: Any = pyvips.Image.new_from_file(path)
        assert (source.format, source.bands) == before
        ours: Any = common.vipsimfrompath(path)
        assert (ours.format, ours.bands) == after
        np.testing.assert_array_equal(ours.numpy(), vipsimfrompath(path).numpy())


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


def test_check_dataset_reports_broken_links(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png"])
    link = tmp_path / "hr" / "b.png"
    try:
        link.symlink_to(tmp_path / "missing.png")
    except OSError:
        pytest.skip("symlinks aren't allowed here")
    result = run(CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Hidden files (names starting with a dot) and broken links" in result.stdout
    assert str(link) in result.stdout


@pytest.mark.parametrize("paired_folders", [False, True])
def test_check_dataset_reports_no_images(tmp_path: Path, paired_folders: bool) -> None:
    (tmp_path / "hr").mkdir()
    (tmp_path / "lr").mkdir()
    args = ["--hr", tmp_path / "hr"]
    if paired_folders:
        args += ["--lr", tmp_path / "lr", "--scale", 2]
    result = run(CHECK, *args)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"No images found: 1\n  {tmp_path / 'hr'}" in result.stdout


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


def test_run_jobs_submits_a_few_jobs_per_worker_at_a_time(
    common: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import Future

    submitted: list[int] = []

    class Pool:
        def __init__(self, max_workers: int) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def submit(self, func: Any, *args: Any) -> Future[Any]:
            future: Future[Any] = Future()
            try:
                future.set_result(func(*args))
            except ValueError as exc:
                future.set_exception(exc)
            submitted.append(1)
            return future

    monkeypatch.setattr(common, "ProcessPoolExecutor", Pool)
    jobs = [(str(i),) for i in range(100)]
    jobs[57] = ("x",)
    errors: list[int] = []
    results = common.run_jobs(int, jobs, 2, lambda i, r: errors.append(i))
    window = 2 * common.JOBS_PER_WORKER
    first = next(results)
    assert first == (0, 0)
    assert len(submitted) == window
    rest = list(results)
    assert len(submitted) == 100
    assert [i for i, _ in [first, *rest]] == [i for i in range(100) if i != 57]
    assert errors == [57]


def test_run_jobs_with_more_jobs_than_the_window(common: Any) -> None:
    jobs = [(str(i),) for i in range(3 * common.JOBS_PER_WORKER * 2)]
    jobs[5] = ("x",)
    errors: list[int] = []
    results = list(common.run_jobs(int, jobs, 2, lambda i, r: errors.append(i)))
    assert results == [(i, i) for i in range(len(jobs)) if i != 5]
    assert errors == [5]


def test_scripts_do_not_import_torch(tmp_path: Path) -> None:
    # Windows spawns each worker and re-imports the script there; torch costs about
    # 1.8 GiB of commit memory per process. Run the scripts in runs below, and
    # their worker functions in one worker process started with spawn, and check
    # that neither loaded torch.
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
            import check_dataset

            def probe():
                check_dataset.inspect(str(root / "hr" / "a.png"))
                return [m for m in ("torch", "traiNNer") if m in sys.modules]

            if __name__ == "__main__":
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                    print("worker loaded:", pool.submit(probe).result())
                runs = [
                    ("check_dataset.py", ["--help"]),
                    ("check_dataset.py", ["--hr", str(root / "hr"), "--lr",
                     str(root / "lr"), "--scale", "2", "--workers", "1"]),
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


def test_check_dataset_case_hint_names_only_used_files(tmp_path: Path) -> None:
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    write_image(hr / "a.png", 32, 32)
    # a sidecar with the same name isn't an LR file, so there is no case hint
    lr.mkdir()
    (lr / "a.txt").write_text("hi", encoding="utf-8")
    result = run(CHECK, "--hr", hr, "--lr", lr, "--scale", 2)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "HR files with no LR file" in result.stdout
    assert "letter case differs" not in result.stdout
    # the hint names the LR file pairing would use, not the one it leaves out
    write_image(lr / "A.png", 16, 16)
    (lr / "A.xmp").write_bytes(b"x")
    result = run(CHECK, "--hr", hr, "--lr", lr, "--scale", 2)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "letter case differs from A.png" in result.stdout
    assert "letter case differs from A.xmp" not in result.stdout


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


def test_check_dataset_template_with_no_pairs_says_training_stops(
    tmp_path: Path,
) -> None:
    write_image(tmp_path / "hr" / "a.png", 32, 32)
    write_image(tmp_path / "lr" / "a.png", 16, 16)
    result = run(
        CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2,
        "--filename-tmpl", "{}x2",
    )  # fmt: skip
    assert result.returncode == 1
    assert "Checked 0 pairs" in result.stdout
    assert "(none pair, so training stops with an error): 1" in result.stdout
    assert "training skips them" not in result.stdout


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


def test_check_dataset_gt_size_must_be_a_multiple_of_the_scale(
    tmp_path: Path,
) -> None:
    paired(tmp_path, ["a.png"])
    args = ["--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2]
    result = run(CHECK, *args, "--gt-size", 15)
    assert result.returncode == 1
    assert "the HR patch isn't a multiple of the scale" in result.stdout
    assert "gt_size 15x15, scale 2" in result.stdout
    assert run(CHECK, *args, "--gt-size", 16).returncode == 0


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


@pytest.mark.parametrize(
    ("kind", "flagged"), [("RealESRGANDataset", 2), ("SingleGtDataset", 1)]
)
def test_check_dataset_on_the_fly_needs_32_more_pixels(
    tmp_path: Path, kind: str, flagged: int
) -> None:
    write_image(tmp_path / "hr" / "a.png", 64, 64)
    write_image(tmp_path / "hr" / "b.png", 40, 40)
    write_image(tmp_path / "hr" / "c.png", 30, 30)
    config = tmp_path / "train.yml"
    config.write_text(
        textwrap.dedent(
            f"""
            name: test
            scale: 2
            datasets:
              train:
                type: {kind}
                dataroot_gt: {(tmp_path / "hr").as_posix()}
                gt_size: 32
            """
        ),
        encoding="utf-8",
    )
    result = run(CHECK, "-opt", config)
    assert result.returncode == 1, result.stdout + result.stderr
    if kind == "RealESRGANDataset":
        assert "Images smaller than 64x64, the HR patch plus 32 pixels" in result.stdout
    assert f"(training pads them with black): {flagged}" in result.stdout


def test_check_dataset_realesrgan_paired_checks_the_on_the_fly_half(
    tmp_path: Path,
) -> None:
    # RealESRGANPairedDataset also builds a RealESRGANDataset on dataroot_gt,
    # which crops gt_size + 32 and lists every file without the pairing rules
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    write_image(hr / "a.png", 64, 64)
    write_image(lr / "a.png", 32, 32)
    write_image(hr / "b.png", 40, 40)
    write_image(lr / "b.png", 20, 20)
    write_image(hr / "b.jpg", 40, 40)
    (hr / "readme.txt").write_text("hi", encoding="utf-8")
    config = tmp_path / "train.yml"
    config.write_text(
        textwrap.dedent(
            f"""
            name: test
            scale: 2
            datasets:
              train:
                type: RealESRGANPairedDataset
                dataroot_gt: {hr.as_posix()}
                dataroot_lq: {lr.as_posix()}
                gt_size: 32
            """
        ),
        encoding="utf-8",
    )
    result = run(CHECK, "-opt", config)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Checked 2 pairs" in result.stdout
    assert (
        "HR images smaller than 64x64, the HR patch plus 32 pixels that the "
        "on-the-fly dataset crops before degrading (training pads them with "
        "black): 1" in result.stdout
    )
    assert f"{hr / 'b.png'} is 40x40" in result.stdout
    assert "the on-the-fly half of RealESRGANPairedDataset reads" in result.stdout
    assert f"{hr / 'readme.txt'} (a sidecar file)" in result.stdout
    assert f"{hr / 'b.jpg'} (same name as b.png" in result.stdout

    # its on-the-fly half doesn't read a manifest
    config.write_text(
        textwrap.dedent(
            f"""
            name: test
            scale: 2
            datasets:
              train:
                type: RealESRGANPairedDataset
                manifest: {(tmp_path / "m.tsv").as_posix()}
                gt_size: 32
            """
        ),
        encoding="utf-8",
    )
    result = run(CHECK, "-opt", config)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "needs dataroot_gt" in result.stderr


def test_check_dataset_config_expands_home(tmp_path: Path) -> None:
    # the trainer expands ~ in dataroot_gt and dataroot_lq
    paired(tmp_path, ["a.png"])
    config = tmp_path / "train.yml"
    config.write_text(
        textwrap.dedent(
            """
            name: test
            scale: 2
            datasets:
              train:
                type: PairedImageDataset
                dataroot_gt: [~/hr]
                dataroot_lq: ~/lr
            """
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, str(CHECK), "-opt", str(config), "--workers", "1"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Checked 1 pairs" in result.stdout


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


def test_check_dataset_reports_rejected_manifest_lines(tmp_path: Path) -> None:
    paired(tmp_path, ["a.png"])
    manifest = tmp_path / "m.tsv"
    manifest.write_text(
        "1\tlr/a.png\thr/a.png\n1\tlr/a.png\n0\tlr/a.png\thr/a.png\n1\t\thr/a.png\n",
        encoding="utf-8",
    )
    result = run(CHECK, "--manifest", manifest, "--scale", 2)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Manifest lines that training rejects: 3" in result.stdout
    assert "line 2: 2 tab-separated fields, expected count" in result.stdout
    assert "line 3: count 0 is below 1" in result.stdout
    assert "line 4: empty path" in result.stdout
    assert "Checked 1 pairs" in result.stdout

    manifest.write_text("# count lq gt\n\n", encoding="utf-8")
    result = run(CHECK, "--manifest", manifest, "--scale", 2)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "the manifest lists no image pairs" in result.stdout


def test_check_dataset_symlinked_manifest_reads_from_the_link_folder(
    tmp_path: Path,
) -> None:
    from traiNNer.data.manifest import read_manifest

    paired(tmp_path / "data", ["a.png"])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = elsewhere / "m.tsv"
    target.write_text("1\tlr/a.png\thr/a.png\n", encoding="utf-8")
    link = tmp_path / "data" / "m.tsv"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks aren't allowed here")
    # the trainer reads the paths below the link's folder, not the target's
    gt = Path(read_manifest(str(link)).gt_paths[0])
    assert gt.is_file()
    assert gt.parent.parent == tmp_path / "data"
    result = run(CHECK, "--manifest", link, "--scale", 2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Checked 1 pairs" in result.stdout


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


@pytest.mark.parametrize(
    ("train", "message"),
    [
        ("", "is empty or not a mapping"),
        (
            (
                "type: PairedImageDataset\n    dataroot_gt: ~nosuchuser9f3/hr\n"
                "    dataroot_lq: lr"
            ),
            "Folder not found",
        ),
        (
            (
                "type: PairedImageDataset\n    dataroot_gt: hr\n    dataroot_lq: lr\n"
                "    filename_tmpl: 5"
            ),
            "filename_tmpl must be text",
        ),
        ("type: PairedImageDataset\n    dataroot_gt: 5", "dataroot_gt must be"),
    ],
)
def test_check_dataset_malformed_config_exits_2(
    tmp_path: Path, train: str, message: str
) -> None:
    paired(tmp_path, ["a.png"])
    config = tmp_path / "train.yml"
    config.write_text(
        f"name: test\nscale: 2\ndatasets:\n  train:\n    {train}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(CHECK), "-opt", str(config)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "error: " in result.stderr
    assert message in result.stderr


@pytest.mark.parametrize("filename_tmpl", ["{}{}", "{}_{x}", "{}{"])
def test_check_dataset_unusable_filename_tmpl_exits_2(
    tmp_path: Path, filename_tmpl: str
) -> None:
    paired(tmp_path, ["a.png"])
    result = run(
        CHECK, "--hr", tmp_path / "hr", "--lr", tmp_path / "lr", "--scale", 2,
        "--filename-tmpl", filename_tmpl,
    )  # fmt: skip
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "can't be filled in" in result.stderr
