import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvips
from traiNNer.utils.img_util import vipsimfrompath

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "data_preparation" / "tile_dataset.py"

_spec = importlib.util.spec_from_file_location("tile_dataset", SCRIPT)
assert _spec is not None and _spec.loader is not None
tile_dataset: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tile_dataset)


def write_image(
    path: Path, width: int, height: int, channels: int = 3, dtype: Any = np.uint8
) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    top = 65535 if dtype == np.uint16 else 255
    arr = np.random.default_rng(width * height).integers(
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


def run(capsys: pytest.CaptureFixture[str], *args: Any) -> tuple[int, str]:
    code = tile_dataset.main([*map(str, args), "--workers", "2"])
    out = capsys.readouterr()
    return code, out.out + out.err


def names(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.png"))


def test_starts_cover_the_edges() -> None:
    # (length, size, step, min_size) -> tile starts
    assert tile_dataset.starts(100, 40, 40, 0) == [0, 40, 60]
    assert tile_dataset.starts(80, 40, 40, 0) == [0, 40]
    assert tile_dataset.starts(100, 40, 30, 0) == [0, 30, 60]
    assert tile_dataset.starts(39, 40, 40, 0) == []
    assert tile_dataset.starts(40, 40, 40, 0) == [0]


def test_tiles_hold_the_pixels_training_reads(tmp_path: Path) -> None:
    """Runs the script as a command, as users do."""
    src, out = tmp_path / "hr", tmp_path / "tiles"
    write_image(src / "a.png", 50, 30)
    b = write_image(src / "sub" / "b.tif", 32, 16, channels=4, dtype=np.uint16)
    (src / "notes.txt").write_text("x", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", src, "--output", out, "--size", "16"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 images tiled: 10 tiles written, 0 skipped" in result.stdout
    assert "Files skipped because they aren't images: 1" in result.stdout
    assert names(out) == [
        *(f"a_s{i:03d}.png" for i in range(1, 9)),
        "sub/b_s001.png",
        "sub/b_s002.png",
    ]
    # 50 wide: tiles start at 0, 16, 32, and at 34 flush with the right edge;
    # 30 high: at 0, and at 14 flush with the bottom edge
    full: Any = vipsimfrompath(str(src / "a.png"))
    pixels = full.numpy()
    boxes = [(x, y) for y in (0, 14) for x in (0, 16, 32, 34)]
    for index, (x, y) in enumerate(boxes, 1):
        tile = read_image(out / f"a_s{index:03d}.png")
        np.testing.assert_array_equal(tile, pixels[y : y + 16, x : x + 16])
    # 16-bit RGBA stays 16-bit RGBA
    np.testing.assert_array_equal(read_image(out / "sub" / "b_s002.png"), b[:, 16:])


def test_min_size_drops_narrow_edge_strips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_image(tmp_path / "hr" / "a.png", 50, 30)
    args = ["--input", tmp_path / "hr", "--size", 16]
    # strips of 2 (right) and 14 (bottom) pixels are left over
    assert run(capsys, *args, "--output", tmp_path / "a", "--min-size", 2)[0] == 0
    assert len(names(tmp_path / "a")) == 3 * 2
    assert run(capsys, *args, "--output", tmp_path / "b", "--min-size", 14)[0] == 0
    assert len(names(tmp_path / "b")) == 3 * 1
    # with --step 8, tiles start at 0, 8, ..., 32; the 2-pixel strip is dropped
    c = ["--output", tmp_path / "c", "--step", 8, "--min-size", 2]
    assert run(capsys, *args, *c)[0] == 0
    assert len(names(tmp_path / "c")) == 5 * 3  # rows at 0, 8 and 14


def test_paired_tiles_line_up_with_filename_tmpl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hr = write_image(tmp_path / "hr" / "sub" / "0001.png", 40, 24)
    lr = write_image(tmp_path / "lr" / "sub" / "0001x4.png", 10, 6)
    write_image(tmp_path / "hr" / "0002.png", 40, 24)  # no LR image
    code, out = run(
        capsys,
        "--input", tmp_path / "hr",
        "--output", tmp_path / "hr_tiles",
        "--lr", tmp_path / "lr",
        "--lr-output", tmp_path / "lr_tiles",
        "--scale", 4,
        "--filename-tmpl", "{}x4",
        "--size", 16,
    )  # fmt: skip
    assert code == 1
    assert "1 images tiled: 6 tile pairs written" in out
    assert "HR images without an LR image, skipped (1):" in out
    assert str(tmp_path / "hr" / "0002.png") in out
    # LR tiles get the HR name, so the tile folders pair with filename_tmpl "{}"
    assert names(tmp_path / "hr_tiles") == names(tmp_path / "lr_tiles")
    boxes = [(x, y) for y in (0, 8) for x in (0, 16, 24)]
    for index, (x, y) in enumerate(boxes, 1):
        name = f"sub/0001_s{index:03d}.png"
        hr_tile = read_image(tmp_path / "hr_tiles" / name)
        lr_tile = read_image(tmp_path / "lr_tiles" / name)
        np.testing.assert_array_equal(hr_tile, hr[y : y + 16, x : x + 16])
        lx, ly = x // 4, y // 4
        np.testing.assert_array_equal(lr_tile, lr[ly : ly + 4, lx : lx + 4])


def test_paired_outputs_must_differ(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_image(tmp_path / "hr" / "0001.png", 32, 32)
    write_image(tmp_path / "lr" / "0001.png", 8, 8)
    with pytest.raises(SystemExit):
        run(
            capsys,
            "--input", tmp_path / "hr",
            "--output", tmp_path / "tiles",
            "--lr", tmp_path / "lr",
            "--lr-output", tmp_path / "tiles" / ".." / "tiles",
            "--scale", 4,
            "--size", 16,
        )  # fmt: skip
    assert "must be different folders" in capsys.readouterr().err
    assert not (tmp_path / "tiles").exists()


def test_small_images_are_skipped_and_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_image(tmp_path / "hr" / "big.png", 32, 32)
    write_image(tmp_path / "hr" / "small.png", 31, 64)
    args = ["--input", tmp_path / "hr", "--output", tmp_path / "out", "--size", 32]
    code, out = run(capsys, *args)
    assert code == 0
    assert "1 images tiled: 1 tiles written" in out
    assert "Smaller than one tile (32x32), skipped (1):" in out
    assert str(tmp_path / "hr" / "small.png") in out
    assert names(tmp_path / "out") == ["big_s001.png"]
    # nothing to tile at all is an error
    (tmp_path / "hr" / "big.png").unlink()
    code, out = run(capsys, *args)
    assert code == 1
    assert "No image could be tiled." in out


def test_existing_tiles_are_skipped_unless_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_image(tmp_path / "hr" / "a.png", 32, 16)
    stale = tmp_path / "out" / "sub" / f".a_s001.png{tile_dataset.PARTIAL}"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"partial")
    args = ["--input", tmp_path / "hr", "--output", tmp_path / "out", "--size", 16]
    assert run(capsys, *args)[0] == 0
    assert not stale.exists()
    tile = tmp_path / "out" / "a_s001.png"
    tile.write_bytes(b"old")
    code, out = run(capsys, *args)
    assert code == 0
    assert "0 tiles written, 2 skipped because they exist (--overwrite" in out
    assert tile.read_bytes() == b"old"
    code, out = run(capsys, *args, "--overwrite")
    assert code == 0
    assert "2 tiles written, 0 skipped" in out
    assert read_image(tile).shape == (16, 16, 3)
    assert not list((tmp_path / "out").rglob(f"*{tile_dataset.PARTIAL}"))


def test_dot_files_and_folders_are_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_image(tmp_path / "hr" / "a.png", 16, 16)
    (tmp_path / "hr" / "._a.png").write_bytes(b"AppleDouble")
    write_image(tmp_path / "hr" / ".thumbs" / "t.png", 16, 16)
    write_image(tmp_path / "hr" / "sub" / ".cache" / "c.png", 16, 16)
    code, out = run(
        capsys, "--input", tmp_path / "hr", "--output", tmp_path / "out", "--size", 16
    )
    assert code == 0, out
    assert "1 images tiled: 1 tiles written" in out
    assert "aren't images" not in out
    assert names(tmp_path / "out") == ["a_s001.png"]


def test_vips_files_are_tiled_like_pngs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """.v images, which convert_to_vips.py makes, give the same PNG tiles."""
    hr = write_image(tmp_path / "hr" / "sub" / "0001.v", 32, 16)
    lr = write_image(tmp_path / "lr" / "sub" / "0001.v", 16, 8)
    code, out = run(
        capsys,
        "--input", tmp_path / "hr",
        "--output", tmp_path / "hr_tiles",
        "--lr", tmp_path / "lr",
        "--lr-output", tmp_path / "lr_tiles",
        "--scale", 2,
        "--size", 16,
    )  # fmt: skip
    assert code == 0, out
    assert "1 images tiled: 2 tile pairs written" in out
    assert names(tmp_path / "hr_tiles") == ["sub/0001_s001.png", "sub/0001_s002.png"]
    assert names(tmp_path / "lr_tiles") == names(tmp_path / "hr_tiles")
    hr_tile = read_image(tmp_path / "hr_tiles" / "sub" / "0001_s002.png")
    np.testing.assert_array_equal(hr_tile, hr[:, 16:32])
    lr_tile = read_image(tmp_path / "lr_tiles" / "sub" / "0001_s002.png")
    np.testing.assert_array_equal(lr_tile, lr[:, 8:16])
