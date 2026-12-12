import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvips
import torch
from torch.nn import functional as F  # noqa: N812
from traiNNer.data.degradations import resize_pt

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "data_preparation" / "make_lr.py"

_spec = importlib.util.spec_from_file_location("make_lr", SCRIPT)
assert _spec is not None and _spec.loader is not None
make_lr: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_lr)


def write_image(
    path: Path, width: int, height: int, channels: int = 3, dtype: Any = np.uint8
) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    top = 65535 if dtype == np.uint16 else 255
    arr = np.random.default_rng(0).integers(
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
    code = make_lr.main([*map(str, args), "--workers", "2"])
    out = capsys.readouterr()
    return code, out.out + out.err


def test_make_lr_keeps_names_layout_channels_and_depth(tmp_path: Path) -> None:
    """Runs the script as a command, as users do."""
    src, out = tmp_path / "hr", tmp_path / "lr"
    write_image(src / "a.png", 40, 24)
    write_image(src / "sub" / "b.png", 40, 24, channels=4)
    write_image(src / "c.tif", 40, 24, channels=1, dtype=np.uint16)
    write_image(src / "d.jpg", 40, 24)
    (src / "notes.txt").write_text("x", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", src, "--output", out, "--scale", "4"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 LR images written, 0 skipped" in result.stdout
    assert "Files skipped because they aren't images: 1" in result.stdout
    written = sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))
    assert written == ["a.png", "c.png", "d.png", "sub", "sub/b.png"]
    for name, channels, dtype in (
        ("a.png", 3, np.uint8),
        ("sub/b.png", 4, np.uint8),
        ("c.png", 1, np.uint16),
    ):
        lr = read_image(out / name)
        assert lr.shape == (6, 10, channels)
        assert lr.dtype == dtype


def test_make_lr_skips_existing_outputs_unless_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_image(tmp_path / "hr" / "a.png", 16, 16)
    args = ["--input", tmp_path / "hr", "--output", tmp_path / "lr", "--scale", 2]
    assert run(capsys, *args)[0] == 0
    (tmp_path / "lr" / "a.png").write_bytes(b"old")
    code, out = run(capsys, *args)
    assert code == 0
    assert "0 LR images written, 1 skipped because they exist (--overwrite" in out
    assert (tmp_path / "lr" / "a.png").read_bytes() == b"old"
    code, out = run(capsys, *args, "--overwrite")
    assert "1 LR images written, 0 skipped" in out
    assert read_image(tmp_path / "lr" / "a.png").shape == (8, 8, 3)


def test_make_lr_deletes_stale_temporaries_and_rejects_name_clashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_image(tmp_path / "hr" / "a.jpg", 16, 16)
    stale = tmp_path / "lr" / "sub" / f".a.png{make_lr.PARTIAL}"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"partial")
    args = ["--input", tmp_path / "hr", "--output", tmp_path / "lr", "--scale", 2]
    assert run(capsys, *args)[0] == 0
    assert not stale.exists()
    assert sorted(p.name for p in (tmp_path / "lr").rglob("*")) == ["a.png", "sub"]
    write_image(tmp_path / "hr" / "a.png", 16, 16)
    code, out = run(capsys, *args)
    assert code == 2
    assert "would make the same LR file" in out


def test_make_lr_rounds_and_clips() -> None:
    """Bicubic overshoots at hard edges; the result is clipped, not wrapped (the
    old scripts turned 1.02 into 4), and rounded, not truncated."""
    hr = np.zeros((32, 32, 3), np.uint8)
    hr[:, 4:8] = hr[:, 16:28] = 255
    hr[:, 12:13] = 128
    lr = make_lr.make_lr(hr, 4, "bicubic", False)
    pixels = torch.from_numpy(hr.astype(np.float32) / 255).permute(2, 0, 1)[None]
    raw = F.interpolate(pixels, size=(8, 8), mode="bicubic", antialias=True)
    raw = raw[0].permute(1, 2, 0).numpy()
    assert raw.max() > 1
    assert (lr[raw > 1] == 255).all()
    expected = np.rint(np.clip(raw, 0, 1) * 255)
    np.testing.assert_array_equal(lr, expected)
    assert not np.array_equal(lr, (np.clip(raw, 0, 1) * 255).astype(np.uint8))


@pytest.mark.parametrize("chroma", [False, True])
def test_make_lr_uses_the_hr_part_validation_compares(chroma: bool) -> None:
    """An HR size that isn't a multiple of the scale gives the LR image of the
    top-left crop that validation compares, with or without --chroma-subsample."""
    hr = np.random.default_rng(0).integers(0, 256, (18, 23, 3), dtype=np.uint8)
    lr = make_lr.make_lr(hr, 4, "bicubic", chroma)
    assert lr.shape == (4, 5, 3)
    np.testing.assert_array_equal(
        lr, make_lr.make_lr(hr[:16, :20], 4, "bicubic", chroma)
    )


@pytest.mark.parametrize("name", make_lr.FILTERS)
@pytest.mark.parametrize(("channels", "dtype"), [(4, np.uint8), (3, np.uint16)])
def test_make_lr_keeps_alpha_and_16_bit(name: str, channels: int, dtype: Any) -> None:
    top = np.iinfo(dtype).max
    hr = np.full((24, 24, channels), top // 3, dtype)
    hr[:, :, -1] = top
    lr = make_lr.make_lr(hr, 2, name, False)
    assert lr.dtype == dtype
    assert lr.shape == (12, 12, channels)
    np.testing.assert_array_equal(lr, hr[:12, :12])


def test_make_lr_chroma_subsample() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (20, 36, 3), dtype=np.uint8)  # LR 9x5: odd sides
    plain = make_lr.make_lr(rgb, 4, "bicubic", False)
    chroma = make_lr.make_lr(rgb, 4, "bicubic", True)
    assert chroma.shape == plain.shape == (5, 9, 3)
    assert not np.array_equal(chroma, plain)
    # grayscale, also as RGBA (grayscale with alpha as training reads it), has no
    # chroma, so it's only downscaled
    gray = rng.integers(0, 256, (20, 36, 1), dtype=np.uint8)
    rgba = np.concatenate([gray.repeat(3, axis=2), rgb[:, :, :1]], axis=2)
    for hr in (gray, rgba):
        np.testing.assert_array_equal(
            make_lr.make_lr(hr, 4, "bicubic", True),
            make_lr.make_lr(hr, 4, "bicubic", False),
        )


# what chainner_ext 0.3.10 returned for the input in the test below (see there)
REFERENCE_3X2 = [
    [
        [0.4746677577495575, 0.5350458025932312, 0.43364983797073364],
        [0.568749189376831, 0.4593278169631958, 0.5400116443634033],
        [0.4929195046424866, 0.5007104873657227, 0.478210985660553],
    ],
    [
        [0.4596121311187744, 0.5394445061683655, 0.5347326993942261],
        [0.51197749376297, 0.5259401798248291, 0.48798444867134094],
        [0.4786618947982788, 0.41334038972854614, 0.5545386672019958],
    ],
]


def test_make_lr_catrom_matches_pinned_chainner_ext_values() -> None:
    """The bicubic filter against what chainner_ext 0.3.10's Catmull-Rom, used by
    the old create_lrs_* scripts, gave once on Python 3.12 for the input below:
    ``resize(img, (3, 2), ResizeFilter.CubicCatrom, False)``. chainner_ext isn't
    needed (its resize crashes on Python 3.14).

    resize_pt's float sums differ from it by at most one float32 step (6e-8) in
    some pixels, which disappears when the result is rounded to 8 bits.
    """
    img = (np.arange(8 * 12 * 3, dtype=np.float32).reshape(8, 12, 3) * 37 % 101) / 100
    pixels = torch.from_numpy(img).permute(2, 0, 1)[None].contiguous()
    out = resize_pt(pixels, "bicubic", size=(2, 3))[0].permute(1, 2, 0).numpy()
    reference = np.array(REFERENCE_3X2, np.float32)
    np.testing.assert_allclose(out, reference, rtol=0, atol=1.5e-7)
    np.testing.assert_array_equal(np.rint(out * 255), np.rint(reference * 255))


def test_make_lr_skips_dot_files_and_folders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """macOS ._ files and folders such as .thumbs/ aren't data, as in training."""
    src, out = tmp_path / "hr", tmp_path / "lr"
    write_image(src / "a b.png", 16, 16)
    (src / "._a b.png").write_bytes(b"\x00\x05\x16\x07 AppleDouble")
    write_image(src / ".thumbs" / "t.png", 16, 16)
    code, text = run(capsys, "--input", src, "--output", out, "--scale", 2)
    assert code == 0, text
    assert "1 LR images written, 0 skipped" in text
    assert "Failed" not in text and "aren't images" not in text
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*")) == ["a b.png"]


def test_make_lr_reads_vips_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """.v HR images, which convert_to_vips.py makes, give PNG LR images."""
    src, out = tmp_path / "hr", tmp_path / "lr"
    hr = write_image(src / "sub" / "a.v", 16, 8)
    code, text = run(capsys, "--input", src, "--output", out, "--scale", 2)
    assert code == 0, text
    assert "1 LR images written" in text
    lr = read_image(out / "sub" / "a.png")
    assert lr.shape == (4, 8, 3)
    np.testing.assert_array_equal(lr, make_lr.make_lr(hr, 2, "bicubic", False))


def test_make_lr_warns_about_sizes_that_are_not_a_multiple_of_the_scale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src, out = tmp_path / "hr", tmp_path / "lr"
    write_image(src / "even.png", 256, 256)
    write_image(src / "odd.png", 258, 255)
    write_image(src / "sub" / "wide.png", 257, 256)
    code, text = run(capsys, "--input", src, "--output", out, "--scale", 4)
    # validation sets with such sizes still work, so it isn't an error
    assert code == 0
    assert "the width or height of 2 HR images isn't a multiple of 4" in text
    assert f"such as {src / 'odd.png'} (258x255, LR 64x63)" in text
    assert read_image(out / "odd.png").shape == (63, 64, 3)
    code, text = run(capsys, "--input", src, "--output", tmp_path / "x2", "--scale", 2)
    assert "of 2 HR images isn't a multiple of 2" in text
    write_image(src / "odd.png", 256, 256)
    (src / "sub" / "wide.png").unlink()
    code, text = run(
        capsys, "--input", src, "--output", out, "--scale", 4, "--overwrite"
    )
    assert code == 0
    assert "multiple" not in text
