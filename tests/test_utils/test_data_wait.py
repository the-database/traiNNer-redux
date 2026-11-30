import logging
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import pyvips
from traiNNer.utils import config_lint
from traiNNer.utils import logger as logger_module
from traiNNer.utils.data_wait import (
    STARVED_WINDOWS,
    DataWaitMeter,
    StarvationWarning,
    hr_size_hint,
    starvation_message,
)
from traiNNer.utils.img_util import vipsimfrompath

ROOT = Path(__file__).resolve().parents[2]


def _png(path: Path, width: int, height: int) -> Path:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    img: Any = pyvips.Image.new_from_array(arr)
    img.copy(interpretation="srgb").pngsave(str(path))
    return path


def test_meter_accumulates_until_taken() -> None:
    meter = DataWaitMeter()
    for _ in range(2):
        with meter:
            time.sleep(0.01)
    waited = meter.take()
    assert waited >= 0.02
    assert meter.take() == 0.0


def test_warning_needs_consecutive_starved_windows_and_fires_once() -> None:
    warning = StarvationWarning()
    # a healthy window resets the streak
    pattern = [0.5] * (STARVED_WINDOWS - 1) + [0.05] + [0.5] * (STARVED_WINDOWS - 1)
    assert not any(warning.update(s) for s in pattern)
    assert warning.update(0.5)
    assert not any(warning.update(0.9) for _ in range(10))


def test_hr_size_hint_only_for_images_much_larger_than_the_crop(
    tmp_path: Path,
) -> None:
    big = [_png(tmp_path / f"big{i}.png", 1024, 768) for i in range(3)]
    small = [_png(tmp_path / f"small{i}.png", 256, 256) for i in range(3)]
    # paired datasets store dicts, OTF datasets plain paths
    paired = SimpleNamespace(paths=[{"gt_path": str(p)} for p in big])
    hint = hr_size_hint(paired, 128)
    assert hint is not None
    assert "1024x768" in hint
    assert "128x128" in hint
    assert hr_size_hint(SimpleNamespace(paths=[str(p) for p in small]), 128) is None
    # no paths, or paths that aren't files (lmdb keys): no hint, no error
    assert hr_size_hint(SimpleNamespace(paths=["not/a/file"]), 128) is None
    assert hr_size_hint(object(), 128) is None


def test_starvation_message_names_the_remedies() -> None:
    msg = starvation_message(0.42, 8, "The training images are big.")
    assert "42%" in msg
    assert "The training images are big." in msg
    assert "num_worker_per_gpu (now 8)" in msg
    assert "convert_to_vips.py" in msg


def test_unreachable_milestones() -> None:
    sched = {"type": "MultiStepLR", "milestones": [100, 200, 300]}
    assert config_lint.unreachable_milestones(sched, 250) == [300]
    # a milestone exactly at the end is a deliberate constant-LR setup
    assert config_lint.unreachable_milestones(sched, 300) == []
    assert config_lint.unreachable_milestones({"type": "CosineAnnealing"}, 10) == []
    assert config_lint.unreachable_milestones(None, 10) == []


def test_worker_lint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config_lint.os, "cpu_count", lambda: 8)
    opt: Any = SimpleNamespace(
        train=SimpleNamespace(scheduler=None),
        datasets={"train": SimpleNamespace(num_worker_per_gpu=6)},
        num_gpu=2,
        dist=False,
        world_size=1,
    )
    # DataParallel on 2 GPUs: 12 workers on 8 cores
    warnings = config_lint.lint_training_config(opt, 1000)
    assert len(warnings) == 1
    assert "12 worker processes" in warnings[0]
    opt.num_gpu = 1
    assert config_lint.lint_training_config(opt, 1000) == []


def test_message_logger_reports_data_wait_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [0.0]
    monkeypatch.setattr(logger_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        logger_module.torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(logger_module.torch.cuda, "max_memory_allocated", lambda: 0)
    opt: Any = SimpleNamespace(
        name="t",
        logger=SimpleNamespace(print_freq=10, use_tb_logger=False),
        train=SimpleNamespace(total_iter=1000),
        datasets={"train": SimpleNamespace(num_worker_per_gpu=4)},
    )
    msg_logger = logger_module.MessageLogger(opt, 0, None, data_hint="HINT")
    msg_logger.logger = logging.getLogger("data_wait_test")
    caplog.set_level(logging.INFO, logger="data_wait_test")

    def log(it: int, waited: float) -> None:
        clock[0] += 10.0
        msg_logger(
            {
                "epoch": 0,
                "iter": it,
                "lrs": [1e-4],
                "samples_per_update": 8,
                "data_wait_s": waited,
            }
        )

    log(10, 9.0)  # warmup window: starved, but never counted
    for i in range(STARVED_WINDOWS):
        log(20 + 10 * i, 5.0)
    log(100, 5.0)
    assert "data wait: 50%" in caplog.text
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "HINT" in warnings[0].getMessage()


def test_convert_to_vips_keeps_pixels_and_layout(tmp_path: Path) -> None:
    src = tmp_path / "hr"
    (src / "sub").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("a.png", "sub/b.png"):
        arr = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
        img: Any = pyvips.Image.new_from_array(arr)
        img.copy(interpretation="srgb").pngsave(str(src / name))
    out = tmp_path / "hr_v"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/data_preparation/convert_to_vips.py"),
            str(src),
            str(out),
            "--workers",
            "1",
        ],
        check=True,
    )
    for name in ("a", "sub/b"):
        expected = vipsimfrompath(str(src / f"{name}.png")).numpy()
        actual = vipsimfrompath(str(out / f"{name}.v")).numpy()
        np.testing.assert_array_equal(actual, expected)
    # nothing but the converted images in the output, and no temp folder left
    assert sorted(
        p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
    ) == ["a.v", "sub/b.v"]
    assert not any(p.name.endswith(".converting") for p in tmp_path.iterdir())
