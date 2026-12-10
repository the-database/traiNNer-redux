"""train.py --dry-run: argument parsing, the report, out of memory, and that a dry
run writes nothing."""

import logging
import os
import sys
from os import path as osp
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.utils import dry_run
from traiNNer.utils import logger as logger_module
from traiNNer.utils.config import Config
from traiNNer.utils.dry_run import (
    GB,
    MIN_WARMUP_UPDATES,
    DryRunResult,
    format_dry_run_report,
    run_dry_run,
)
from traiNNer.utils.logger import get_root_logger
from traiNNer.utils.options import DRY_RUN_UPDATES, build_arg_parser

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))
NAME = "dry_run_test"


@pytest.fixture(autouse=True)
def no_min_duration(monkeypatch: MonkeyPatch) -> None:
    """Time only the given number of updates, without the 5 s minimum, except in
    the test of that minimum."""
    monkeypatch.setattr(dry_run, "MIN_TIMED_SECONDS", 0.0)


@pytest.fixture
def caplog(
    caplog: pytest.LogCaptureFixture, monkeypatch: MonkeyPatch
) -> pytest.LogCaptureFixture:
    """caplog that also sees the traiNNer logger, which doesn't propagate once
    it's set up."""
    monkeypatch.setattr(get_root_logger(), "propagate", True)
    return caplog


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], None),
        (["--dry-run"], DRY_RUN_UPDATES),
        (["--dry-run", "5"], 5),
        # an option right after it isn't taken as the count
        (["--dry-run", "--auto_resume"], DRY_RUN_UPDATES),
    ],
)
def test_parse_dry_run(argv: list[str], expected: int | None) -> None:
    args = build_arg_parser(is_train=True).parse_args(["-opt", "x.yml", *argv])
    assert args.dry_run == expected


@pytest.mark.parametrize("count", ["0", "-3", "abc"])
def test_dry_run_count_must_be_positive(count: str) -> None:
    with pytest.raises(SystemExit):
        build_arg_parser(is_train=True).parse_args(["--dry-run", count])


def test_dry_run_is_train_only() -> None:
    with pytest.raises(SystemExit):
        build_arg_parser(is_train=False).parse_args(["--dry-run"])


def _result(**changes: Any) -> DryRunResult:
    fields: dict[str, Any] = {
        "warmup_updates": 10,
        "warmup_s": 12.34,
        "trial_unfinished": False,
        "penalty_interval": None,
        "penalty_unsettled": False,
        "updates": 50,
        "measured_s": 10.0,
        "data_wait_s": 0.5,
        "samples_per_update": 16,
        "sample_label": "image pairs",
        "total_iter": 100_000,
        "peak_vram_bytes": int(3.5 * GB),
        "device": ("NVIDIA GeForce RTX 5080", 16 * GB),
    }
    fields.update(changes)
    return DryRunResult(**fields)


def test_report() -> None:
    # 50 updates in 10 s: 5 updates/s, 80 samples/s; 100,000 updates take
    # 20,000 s = 5:33:20
    assert format_dry_run_report(_result()).splitlines() == [
        (
            "Dry run finished. Timed 50 updates after 10 warmup updates, which took "
            "12.3 s (data loader startup, plus compiling and CUDA graph recording when they're on)."
        ),
        "  Speed: 5.00 updates/s, 80.0 samples/s (16 image pairs per update)",
        "  Data wait: 5% of the timed updates were spent waiting for the data loader",
        (
            "  Peak VRAM: 3.50 GB of the 16.00 GB on the NVIDIA GeForce RTX 5080 "
            "(the measure the training log shows)"
        ),
        (
            "  Time for total_iter (100,000 updates) at this speed: 5:33:20, without "
            "saves and validation"
        ),
        (
            "Validation wasn't run, so its memory and time aren't included. Nothing "
            "was written to experiments or tb_logger."
        ),
    ]


@pytest.mark.parametrize(
    ("unsettled", "line"),
    [
        (
            False,
            (
                "  The timed updates include the discriminator's R1/R2 penalty, which "
                "runs once every 16 updates"
            ),
        ),
        (
            True,
            (
                "  The timed updates include the discriminator's R1/R2 penalty, which "
                "runs once every 16 updates; it was still warming up (or recording its "
                "CUDA graph) when the warmup ended, so that is in the timed updates too"
            ),
        ),
    ],
)
def test_report_names_the_gan_penalty(unsettled: bool, line: str) -> None:
    report = format_dry_run_report(
        _result(penalty_interval=16, penalty_unsettled=unsettled)
    )
    # right after the speed
    assert report.splitlines()[2] == line


def test_report_says_when_the_graph_trial_was_unfinished() -> None:
    report = format_dry_run_report(_result(trial_unfinished=True))
    assert "use_cuda_graph: auto hadn't decided yet" in report.splitlines()[0]


class _FakeModel:
    """Counts optimizer steps; raises out of memory at a given step, keeps a
    CUDA graph auto trial running until a given update, and can have SRModel's
    R1/R2 penalty on every 16th update, with or without a CUDA graph."""

    def __init__(
        self,
        oom_at: int | None = None,
        trial_until: int = 0,
        penalty: bool = False,
        graph: bool = True,
    ) -> None:
        self.device = torch.device("cpu")
        self.accum_iters = 2
        self.steps = 0
        self.oom_at = oom_at
        self.trial_until = trial_until
        self.update = 0
        self.cuda_graph_step = self if graph else None
        # CudaGraphStep's
        self.enabled = True
        self.warmup_steps = 3
        # SRModel's
        self.net_d = object() if penalty else None
        self.d_r1_weight = 1.0 if penalty else 0.0
        self.d_r2_weight = 0.0
        self.d_reg_interval = 16
        self.nonfinite = False
        self.logs_read = 0

    @property
    def auto_trial(self) -> object | None:
        return object() if self.update < self.trial_until else None

    def set_current_iter(self, update: int) -> None:
        self.update = update

    def feed_data(self, data: object) -> None:
        pass

    def optimize_parameters(self, update: int, micro: int, apply: bool) -> None:
        self.steps += 1
        if self.steps == self.oom_at:
            raise torch.OutOfMemoryError("CUDA out of memory.")

    def update_learning_rate(self, update: int, warmup_iter: int) -> None:
        pass

    def get_current_log(self) -> dict[str, float]:
        # SRModel's check_nonfinite_losses raises after too many NaN/Inf losses
        if self.nonfinite:
            raise RuntimeError("Training failed: NaN/Inf found in loss.")
        self.logs_read += 1
        return {}


def _batches() -> Any:
    while True:
        yield 0, 0, {}


def _run(model: _FakeModel, updates: int = 3) -> DryRunResult:
    return run_dry_run(
        model, _batches(), updates, -1, 4, "image pairs", 1000, get_root_logger()
    )


def test_counts_updates_after_warmup() -> None:
    model = _FakeModel()
    result = _run(model)
    assert (result.warmup_updates, result.updates) == (MIN_WARMUP_UPDATES, 3)
    # accum_iters microbatches per update
    assert model.steps == (MIN_WARMUP_UPDATES + 3) * 2


def test_warmup_waits_for_the_graph_trial() -> None:
    model = _FakeModel(trial_until=MIN_WARMUP_UPDATES + 5)
    result = _run(model)
    assert result.warmup_updates == MIN_WARMUP_UPDATES + 5
    assert not result.trial_unfinished


def test_out_of_memory_exits_with_a_message(caplog: pytest.LogCaptureFixture) -> None:
    # the second microbatch of update 4
    model = _FakeModel(oom_at=8)
    with pytest.raises(SystemExit) as exc:
        _run(model)
    assert exc.value.code == 1
    assert any(
        m.startswith("Dry run: out of GPU memory in update 4. This config doesn't fit")
        and "Lower batch_size_per_gpu" in m
        for m in caplog.messages
    )


def _config(num_gpu: int | str) -> dict[str, Any]:
    """SPAN fidelity on the sample data, with validation and the tb logger on."""
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["name"] = NAME
    cfg["num_gpu"] = num_gpu
    cfg["use_amp"] = num_gpu != 0
    for dataset in cfg["datasets"].values():
        for key in ("dataroot_gt", "dataroot_lq"):
            dataset[key] = [osp.join(ROOT, p) for p in dataset[key]]
    train = cfg["datasets"]["train"]
    train["num_worker_per_gpu"] = 0
    train["batch_size_per_gpu"] = 2
    train["lq_size"] = 32
    train["pin_memory"] = num_gpu != 0
    cfg["val"].update(val_enabled=True, val_freq=1, save_img=True)
    cfg["logger"]["use_tb_logger"] = True
    return cfg


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() if p.is_file() else b""
        for p in sorted(root.rglob("*"))
    }


def _dry_run_writes_nothing(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    num_gpu: int | str,
) -> None:
    from traiNNer.training import train_pipeline

    cfg_path = tmp_path / f"{NAME}.yml"
    cfg_path.write_text(yaml.safe_dump(_config(num_gpu)))
    # an earlier run of the same name: a real start archives these folders
    for folder in ("experiments", "tb_logger"):
        (tmp_path / folder / NAME).mkdir(parents=True)
        (tmp_path / folder / NAME / "earlier.txt").write_text("earlier run")
    before = _tree(tmp_path)

    # --auto_resume looks for states relative to the working directory
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["", "-opt", str(cfg_path), "--auto_resume", "--dry-run", "2"]
    )
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    # `python train.py` has the repo folder first on sys.path, and training
    # imports from scripts/ there; the `pytest` command doesn't add it.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    # Set the traiNNer logger up again inside train_pipeline, as in a fresh
    # process: otherwise get_root_logger returns the logger an earlier test set
    # up and never gets to open a log file. caplog's handler sits on the logger
    # itself, since the set-up logger doesn't propagate.
    monkeypatch.setattr(logger_module, "initialized_logger", {})
    monkeypatch.setattr(logging.getLogger("traiNNer"), "handlers", [caplog.handler])
    with caplog.at_level(logging.INFO, logger="traiNNer"):
        train_pipeline(str(tmp_path))

    assert _tree(tmp_path) == before
    report = next(m for m in caplog.messages if m.startswith("Dry run finished."))
    assert "Timed 2 updates after" in report
    assert (
        "Dry run: the resume state isn't loaded; the dry run starts from update 0."
        in caplog.messages
    )


def test_dry_run_writes_nothing_cpu(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """On CPU, with training's CUDA check and GPU-only setup calls stubbed out."""
    import traiNNer.training

    monkeypatch.setattr(traiNNer.training, "require_cuda", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda fraction: None
    )
    monkeypatch.setattr(traiNNer.training, "get_env_info", lambda: "env info")
    _dry_run_writes_nothing(tmp_path, monkeypatch, caplog, num_gpu=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_dry_run_writes_nothing_gpu(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _dry_run_writes_nothing(tmp_path, monkeypatch, caplog, num_gpu="auto")


def test_dry_run_rejects_distributed(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """torchrun would start one dry run per GPU; it's refused before any setup."""
    import traiNNer.training
    from traiNNer.training import train_pipeline
    from traiNNer.utils import options

    cfg_path = tmp_path / f"{NAME}.yml"
    cfg_path.write_text(yaml.safe_dump(_config(0)))
    monkeypatch.setattr(traiNNer.training, "require_cuda", lambda: None)
    monkeypatch.setattr(options, "init_dist", lambda launcher, **kwargs: None)
    monkeypatch.setattr(options, "get_dist_info", lambda: (0, 2))
    monkeypatch.setattr(
        sys, "argv", ["", "-opt", str(cfg_path), "--launcher", "pytorch", "--dry-run"]
    )
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    with pytest.raises(ValueError, match="--dry-run measures a single GPU"):
        train_pipeline(str(tmp_path))
    assert not os.path.exists(tmp_path / "experiments")


def test_dry_run_rejects_several_gpus(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """num_gpu above 1 without torchrun means DataParallel, where the peak VRAM
    would only be the first GPU's; it's refused before any setup."""
    import traiNNer.training
    from traiNNer.training import train_pipeline

    cfg_path = tmp_path / f"{NAME}.yml"
    cfg_path.write_text(yaml.safe_dump(_config(2)))
    monkeypatch.setattr(traiNNer.training, "require_cuda", lambda: None)
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path), "--dry-run"])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    with pytest.raises(ValueError, match="but num_gpu is 2"):
        train_pipeline(str(tmp_path))
    assert not os.path.exists(tmp_path / "experiments")


@pytest.mark.parametrize(
    ("graph", "trial_until", "warmup"),
    [
        # the first penalty update, at 16
        (False, 0, 16),
        # with a CUDA graph, its 4th run records it, at 64
        (True, 0, 64),
        # the run at 16 is during the auto trial, which may record again, so
        # 32, 48, 64 and 80
        (True, 20, 80),
    ],
)
def test_warmup_and_timing_cover_the_gan_penalty(
    graph: bool, trial_until: int, warmup: int
) -> None:
    model = _FakeModel(penalty=True, graph=graph, trial_until=trial_until)
    result = _run(model)
    assert result.warmup_updates == warmup
    assert not result.penalty_unsettled
    # rounded up from 3 to a whole penalty interval
    assert (result.updates, result.penalty_interval) == (16, 16)


def test_penalty_warmup_is_capped(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(dry_run, "MAX_WARMUP_UPDATES", 40)
    result = _run(_FakeModel(penalty=True))
    assert result.warmup_updates == 40
    assert result.penalty_unsettled


def test_reads_the_losses_once() -> None:
    model = _FakeModel()
    _run(model)
    assert model.logs_read == 1


def test_nonfinite_losses_stop_the_dry_run() -> None:
    model = _FakeModel()
    model.nonfinite = True
    with pytest.raises(RuntimeError, match="NaN/Inf"):
        _run(model)


def test_timing_lasts_a_minimum_duration(monkeypatch: MonkeyPatch) -> None:
    """3 updates are asked for, but each takes 1 s on a fake clock, so the timing
    goes on until 5 s have passed."""
    clock = [0.0]
    model = _FakeModel()
    optimize = model.optimize_parameters

    def slow_optimize(update: int, micro: int, apply: bool) -> None:
        optimize(update, micro, apply)
        clock[0] += 0.5  # 2 microbatches per update

    monkeypatch.setattr(model, "optimize_parameters", slow_optimize)
    monkeypatch.setattr(dry_run.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(dry_run, "MIN_TIMED_SECONDS", 5.0)
    result = _run(model)
    assert (result.updates, result.measured_s) == (5, 5.0)
