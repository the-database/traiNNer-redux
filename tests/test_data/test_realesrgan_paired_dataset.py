from pathlib import Path

import cv2
import numpy as np
import pytest
from traiNNer.data.realesrgan_paired_dataset import RealESRGANPairedDataset
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.rng import RNG


def test_length_covers_only_items_both_sides_have(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    hr.mkdir()
    lr.mkdir()
    rng = np.random.default_rng(0)
    for i in range(3):
        cv2.imwrite(
            str(hr / f"{i:04d}.png"),
            rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8),
        )
    # the last HR image has no LR
    for i in range(2):
        cv2.imwrite(
            str(lr / f"{i:04d}x4.png"),
            rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8),
        )

    monkeypatch.setattr(RNG, "_rng", None)
    RNG.init_rng(0)
    dataset = RealESRGANPairedDataset(
        DatasetOptions(
            name="Test",
            type="RealESRGANPairedDataset",
            dataroot_gt=[str(hr)],
            dataroot_lq=[str(lr)],
            filename_tmpl="{}x4",
            scale=4,
            gt_size=64,
            phase="train",
        )
    )

    assert len(dataset) == 2
    item = dataset[len(dataset) - 1]
    assert "paired_gt" in item and "otf_gt" in item
