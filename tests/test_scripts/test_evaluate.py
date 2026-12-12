import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from traiNNer.metrics import calculate_psnr, calculate_ssim
from traiNNer.utils.img_util import img2rgb, imwrite, vipsimfrompath

SCALE = 2  # the scale of the models and image set in conftest.py


def _read(path: Path) -> np.ndarray:
    return img2rgb(vipsimfrompath(str(path)).numpy())


def _table(stdout: str) -> dict[str, tuple[float, float]]:
    """The printed means: label -> (psnr, ssim)."""
    lines = stdout.split("Mean over")[1].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("-")) + 1
    rows = {}
    for line in lines[start:]:
        if not line.strip() or line.startswith(("inf:", "Done")):
            break
        label, psnr, ssim = line.split()
        rows[label] = (float(psnr), float(ssim))
    return rows


def test_two_models_scores_outputs_and_crops(
    evaluate: ModuleType,
    models: list[Path],
    image_set: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = image_set["root"]
    args = [
        "--lr", image_set["lr"], "--gt", image_set["gt"], "--model", *models,
        "--save-outputs", out / "outputs",
        "--crops", 1, "--crop-size", 8, "--crop-dir", out / "crops",
    ]  # fmt: skip
    assert evaluate.main([str(a) for a in args]) == 0
    stdout = capsys.readouterr().out
    table = _table(stdout)
    labels = ["first_5", "second_5"]
    assert list(table) == labels

    for label in labels:
        psnr, ssim = [], []
        for name in ("a", "b"):
            output = _read(out / "outputs" / label / f"{name}.png")
            lr = _read(image_set["lr"] / f"{name}.png")
            assert output.shape == (lr.shape[0] * SCALE, lr.shape[1] * SCALE, 3)
            # b's GT is one pixel wider and is cropped, as validation does
            gt = _read(image_set["gt"] / f"{name}.png")[
                : output.shape[0], : output.shape[1]
            ]
            psnr.append(calculate_psnr(output, gt, 4))
            ssim.append(calculate_ssim(output, gt, 4))
        assert table[label][0] == pytest.approx(np.mean(psnr), abs=5e-5)
        assert table[label][1] == pytest.approx(np.mean(ssim), abs=5e-5)
    assert table["first_5"] != table["second_5"]

    # one strip per image: LR, both models and GT, 8 pixels each with 4-pixel
    # gaps, under an 18-pixel label band
    strips = sorted((out / "crops").glob("*.png"))
    assert [p.name.split("_")[0] for p in strips] == ["a", "b"]
    strip_path = strips[0]
    x, y = (int(part[1:]) for part in strip_path.stem.split("_")[-2:])
    assert x % SCALE == 0 and y % SCALE == 0
    strip = _read(strip_path)
    assert strip.shape == (18 + 8, 4 * 8 + 3 * 4, 3)
    lr = _read(image_set["lr"] / "a.png")
    expected = [
        np.repeat(np.repeat(lr, SCALE, axis=0), SCALE, axis=1),
        _read(out / "outputs" / "first_5" / "a.png"),
        _read(out / "outputs" / "second_5" / "a.png"),
        _read(image_set["gt"] / "a.png"),
    ]
    for n, image in enumerate(expected):
        panel = strip[18:, n * 12 : n * 12 + 8]
        assert np.array_equal(panel, image[y : y + 8, x : x + 8])


def test_sr_scores_existing_images(
    evaluate: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gt, off, same = tmp_path / "gt", tmp_path / "off_by_10", tmp_path / "same"
    for folder, value in ((gt, 100), (off, 110), (same, 100)):
        folder.mkdir()
        imwrite(np.full((16, 16, 3), value, dtype=np.uint8), str(folder / "img.png"))
    args = ["--gt", gt, "--sr", off, same, "--crop-border", 0]
    assert evaluate.main([str(a) for a in args]) == 0
    stdout = capsys.readouterr().out
    table = _table(stdout)

    # every pixel off by 10: MSE 100
    assert table["off_by_10"][0] == pytest.approx(
        10 * math.log10(255**2 / 100), abs=1e-4
    )
    # flat images: only SSIM's luminance term is left
    c1 = (0.01 * 255) ** 2
    luminance = (2 * 100 * 110 + c1) / (100**2 + 110**2 + c1)
    assert table["off_by_10"][1] == pytest.approx(luminance, abs=1e-4)
    assert table["same"] == (math.inf, 1.0)
    assert "PSNR is infinite" in stdout


def test_missing_file_is_reported(
    evaluate: ModuleType,
    models: list[Path],
    image_set: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    (image_set["gt"] / "b.png").unlink()
    args = ["--lr", image_set["lr"], "--gt", image_set["gt"], "--model", models[0]]
    assert evaluate.main([str(a) for a in args]) == 1
    err = capsys.readouterr().err
    assert "don't pair up" in err
    assert "1 files are missing from gt_paths" in err
    assert "missing files are:\nb" in err


@pytest.mark.parametrize(
    ("tile", "overlap", "message"),
    [
        (0, -8, "must be 0 or more"),
        (64, -8, "must be 0 or more"),
        (64, 64, "smaller than --tile"),
    ],
)
def test_bad_tile_overlap_is_rejected(
    evaluate: ModuleType,
    models: list[Path],
    image_set: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
    tile: int,
    overlap: int,
    message: str,
) -> None:
    args = ["--lr", image_set["lr"], "--gt", image_set["gt"], "--model", models[0]]
    args += ["--tile", tile, "--tile-overlap", overlap]
    with pytest.raises(SystemExit):
        evaluate.main([str(a) for a in args])
    assert message in capsys.readouterr().err
