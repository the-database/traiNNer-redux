"""A resume keeps the scheduler settings from the config and only restores progress."""

import logging
import sys
from collections.abc import Container
from os import path as osp
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pytest import LogCaptureFixture, MonkeyPatch
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config
from traiNNer.utils.logger import get_root_logger

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))

SAVE_ITER = 60
END_ITER = 120
LR = 5e-4


@pytest.fixture
def caplog(caplog: LogCaptureFixture, monkeypatch: MonkeyPatch) -> LogCaptureFixture:
    """caplog that also sees the traiNNer logger, which doesn't propagate once set up."""
    monkeypatch.setattr(get_root_logger(), "propagate", True)
    caplog.set_level(logging.INFO, logger="traiNNer")
    return caplog


def _warnings(caplog: LogCaptureFixture) -> str:
    """The messages logged at WARNING level or above."""
    return "\n".join(
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    )


def _model(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    name: str,
    scheduler: dict[str, Any] | None,
    lr: float = LR,
    warmup_iter: int = -1,
    d_lr: float | None = None,
    total_iter: int = END_ITER,
    restart_scheduler: bool | None = None,
) -> SRModel:
    """An SRModel from the SPAN template, with a discriminator and its own
    optimizer (optimizer 2) if ``d_lr`` is given."""
    template = "SPAN_fidelity" if d_lr is None else "SPAN_gan"
    with open(osp.join(ROOT, f"options/_templates/train/SPAN/{template}.yml")) as f:
        cfg = yaml.safe_load(f)
    if d_lr is not None:
        cfg["train"]["optim_d"]["lr"] = d_lr
        cfg["train"]["losses"] = [
            {"type": "l1loss", "loss_weight": 1.0},
            {"type": "ganloss", "gan_type": "vanilla", "loss_weight": 0.1},
        ]
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["train"]["scheduler"] = scheduler
    cfg["train"]["optim_g"]["lr"] = lr
    cfg["train"]["warmup_iter"] = warmup_iter
    cfg["train"]["total_iter"] = total_iter
    if restart_scheduler is not None:
        cfg["train"]["restart_scheduler"] = restart_scheduler
    cfg_path = tmp_path / f"{name}.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None
    opt.path.training_states = str(tmp_path / f"states_{name}")
    Path(opt.path.training_states).mkdir()
    return SRModel(opt)


def _lr(model: SRModel, optimizer: int = 0) -> float:
    return model.optimizers[optimizer].param_groups[0]["lr"]


def _run(
    model: SRModel,
    first: int,
    last: int,
    optimizer: int = 0,
    skip_d: Container[int] = (),
) -> list[float]:
    """The lr of ``optimizer`` in effect for each step from ``first`` to ``last``,
    stepping the schedule the way the training loop does. At the iterations in
    ``skip_d``, the discriminator's step is skipped, as adaptive_d does."""
    assert model.opt.train is not None
    lrs = []
    for current_iter in range(first, last + 1):
        lrs.append(_lr(model, optimizer))
        if len(model.optimizers) > 1:
            model.optimizers_skipped[-1] = current_iter in skip_d
        model.update_learning_rate(current_iter, model.opt.train.warmup_iter)
    return lrs


def _load_state(model: SRModel, current_iter: int) -> Any:
    model.save_training_state(1, current_iter)
    return torch.load(
        Path(model.opt.path.training_states or "") / f"{current_iter}.state",
        map_location="cpu",
        weights_only=False,
    )


def _saved_state(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    scheduler: dict[str, Any] | None,
    lr: float = LR,
    warmup_iter: int = -1,
    total_iter: int = END_ITER,
) -> Any:
    model = _model(
        tmp_path,
        monkeypatch,
        "first",
        scheduler,
        lr,
        warmup_iter,
        total_iter=total_iter,
    )
    _run(model, 1, SAVE_ITER)
    return _load_state(model, SAVE_ITER)


def _resumed_and_fresh(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    old: dict[str, Any] | None,
    new: dict[str, Any] | None,
    old_lr: float = LR,
    new_lr: float = LR,
    warmup_iter: int = -1,
) -> tuple[list[float], list[float], list[float]]:
    """lr sequences for steps SAVE_ITER+1..END_ITER: after resuming a state saved
    with ``old`` into a config with ``new``; for a fresh run with ``new``; and the
    full fresh run, to check the test schedule actually changes."""
    state = _saved_state(tmp_path, monkeypatch, old, old_lr, warmup_iter)
    resumed = _model(tmp_path, monkeypatch, "resumed", new, new_lr, warmup_iter)
    resumed.resume_training(state)
    resumed_lrs = _run(resumed, SAVE_ITER + 1, END_ITER)
    fresh = _model(tmp_path, monkeypatch, "fresh", new, new_lr, warmup_iter)
    fresh_all = _run(fresh, 1, END_ITER)
    return resumed_lrs, fresh_all[SAVE_ITER:], fresh_all


def _multistep(milestones: list[int]) -> dict[str, Any]:
    return {"type": "MultiStepLR", "milestones": milestones, "gamma": 0.5}


# Schedulers that can be set up from a YAML config.
SCHEDULERS: dict[str, dict[str, Any]] = {
    "ConstantLR": {"type": "ConstantLR", "factor": 0.5, "total_iters": 80},
    "LinearLR": {"type": "LinearLR", "start_factor": 0.2, "total_iters": 80},
    "ExponentialLR": {"type": "ExponentialLR", "gamma": 0.99},
    "CyclicLR": {
        "type": "CyclicLR",
        "base_lr": 1e-5,
        "max_lr": 1e-3,
        "step_size_up": 20,
        "cycle_momentum": False,
    },
    "StepLR": {"type": "StepLR", "step_size": 25, "gamma": 0.5},
    "MultiStepLR": _multistep([40, 80]),
    "OneCycleLR": {"type": "OneCycleLR", "max_lr": 1e-3, "total_steps": END_ITER + 1},
    "PolynomialLR": {"type": "PolynomialLR", "total_iters": 100, "power": 2.0},
    "CosineAnnealingWarmRestarts": {
        "type": "CosineAnnealingWarmRestarts",
        "T_0": 10,
        "T_mult": 2,
    },
    "CosineAnnealingLR": {"type": "CosineAnnealingLR", "T_max": 100},
    "CosineAnnealingWarmupLR": {
        "type": "CosineAnnealingWarmupLR",
        "total_iters": 100,
        "warmup_iters": 10,
    },
    "CosineAnnealingRestartLR": {
        "type": "CosineAnnealingRestartLR",
        "periods": [50, 100],
        "restart_weights": [1, 0.5],
        "eta_min": 1e-6,
    },
    "KneeLR": {"type": "KneeLR", "explore_ratio": 0.3},
    "WarmupStableDecayLR": {
        "type": "WarmupStableDecayLR",
        "num_warmup_steps": 10,
        "num_stable_steps": 40,
        "num_decay_steps": 60,
    },
}


@pytest.mark.parametrize("name", SCHEDULERS)
def test_unchanged_config_resumes_as_before(
    name: str, tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """With the same config, a resume loads the saved state as is and continues
    exactly like an uninterrupted run. This also checks that a scheduler's progress
    is never mistaken for a changed setting."""
    scheduler = SCHEDULERS[name]
    state = _saved_state(tmp_path, monkeypatch, dict(scheduler))
    resumed = _model(tmp_path, monkeypatch, "resumed", dict(scheduler))
    resumed.resume_training(state)
    assert resumed.schedulers[0].last_epoch == SAVE_ITER
    resumed_lrs = _run(resumed, SAVE_ITER + 1, END_ITER)
    full = _run(_model(tmp_path, monkeypatch, "full", dict(scheduler)), 1, END_ITER)
    assert resumed_lrs == full[SAVE_ITER:]
    assert "changed" not in caplog.text
    assert "is now" not in caplog.text


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # moved before the resume iteration: the decay applies now
        pytest.param([80, 100], [30, 100], id="milestone_moved_earlier"),
        # moved after it: the lr goes back up to the undecayed value
        pytest.param([30, 100], [80, 100], id="milestone_moved_later"),
        pytest.param([30, 50], [20, 90, 110], id="milestones_added"),
    ],
)
def test_changed_milestones_apply(
    old: list[int],
    new: list[int],
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
) -> None:
    resumed, fresh, fresh_all = _resumed_and_fresh(
        tmp_path, monkeypatch, _multistep(old), _multistep(new)
    )
    assert resumed == fresh
    old_all = _run(_model(tmp_path, monkeypatch, "old", _multistep(old)), 1, END_ITER)
    assert old_all[SAVE_ITER] != fresh_all[SAVE_ITER]
    assert f"MultiStepLR setting milestones changed from {old} to {new}." in _warnings(
        caplog
    )
    assert (
        f"MultiStepLR learning rate at iter {SAVE_ITER} is now "
        f"{fresh_all[SAVE_ITER]:.6g} (was {old_all[SAVE_ITER]:.6g})"
        in _warnings(caplog)
    )


@pytest.mark.parametrize(
    ("old", "new", "log"),
    [
        pytest.param(
            {"type": "CosineAnnealingLR", "T_max": 200},
            {"type": "CosineAnnealingLR", "T_max": 80},
            "CosineAnnealingLR setting T_max changed from 200 to 80.",
            id="cosine_t_max",
        ),
        pytest.param(
            SCHEDULERS["CosineAnnealingRestartLR"],
            {**SCHEDULERS["CosineAnnealingRestartLR"], "periods": [40, 100]},
            "CosineAnnealingRestartLR setting periods changed from [50, 100] to "
            "[40, 100].",
            id="cosine_restart_periods",
        ),
        pytest.param(
            {"type": "StepLR", "step_size": 25, "gamma": 0.5},
            {"type": "StepLR", "step_size": 25, "gamma": 0.8},
            "StepLR setting gamma changed from 0.5 to 0.8.",
            id="step_gamma",
        ),
        pytest.param(
            SCHEDULERS["MultiStepLR"],
            {"type": "CosineAnnealingLR", "T_max": 100},
            "Scheduler changed from MultiStepLR to CosineAnnealingLR.",
            id="different_type",
        ),
    ],
)
def test_changed_scheduler_settings_apply(
    old: dict[str, Any],
    new: dict[str, Any],
    log: str,
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
) -> None:
    resumed, fresh, _ = _resumed_and_fresh(tmp_path, monkeypatch, dict(old), dict(new))
    assert resumed == fresh
    assert log in _warnings(caplog)


def test_changed_wsd_settings_apply(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """WarmupStableDecayLR's settings aren't in its saved state, so the change is
    found from the lr it gives."""
    old = SCHEDULERS["WarmupStableDecayLR"]
    new = {**old, "num_stable_steps": 20}
    resumed, fresh, _ = _resumed_and_fresh(tmp_path, monkeypatch, dict(old), new)
    assert resumed == fresh
    assert (
        "LambdaLR settings changed: the configured schedule gives a different "
        f"learning rate at iter {SAVE_ITER} than the saved one." in _warnings(caplog)
    )


def test_changed_milestones_with_warmup(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """The replayed schedule includes warmup_iter, like the training loop."""
    resumed, fresh, _ = _resumed_and_fresh(
        tmp_path,
        monkeypatch,
        _multistep([100]),
        _multistep([10, 50]),
        warmup_iter=20,
    )
    assert resumed == fresh
    assert "milestones changed" in _warnings(caplog)


@pytest.mark.parametrize(
    "scheduler",
    [
        pytest.param(_multistep([30, 100]), id="MultiStepLR"),
        pytest.param(None, id="none"),
    ],
)
def test_changed_base_lr_applies(
    scheduler: dict[str, Any] | None,
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
) -> None:
    """A changed optimizer lr is used, scaled by the schedule."""
    resumed, fresh, _ = _resumed_and_fresh(
        tmp_path,
        monkeypatch,
        None if scheduler is None else dict(scheduler),
        None if scheduler is None else dict(scheduler),
        old_lr=5e-4,
        new_lr=1e-4,
    )
    assert resumed == fresh
    if scheduler is None:
        assert "AdamW (optimizer 1) learning rate changed from 0.0005 to 0.0001." in (
            _warnings(caplog)
        )
    else:
        assert (
            "MultiStepLR setting base_lrs changed from [0.0005] to [0.0001]."
            in _warnings(caplog)
        )
        assert (
            f"MultiStepLR learning rate at iter {SAVE_ITER} is now 5e-05 (was 0.00025)"
            in _warnings(caplog)
        )


@pytest.mark.parametrize("restart_scheduler", [True, False])
def test_restart_scheduler_is_ignored(
    restart_scheduler: bool,
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
) -> None:
    """restart_scheduler is deprecated: setting it logs a warning, and the resume
    applies the changed milestones like the default."""
    state = _saved_state(tmp_path, monkeypatch, _multistep([30, 100]))
    resumed = _model(
        tmp_path,
        monkeypatch,
        "resumed",
        _multistep([80, 100]),
        restart_scheduler=restart_scheduler,
    )
    assert (
        "restart_scheduler is ignored and can be deleted from the config"
        in _warnings(caplog)
    )
    resumed.resume_training(state)
    resumed_lrs = _run(resumed, SAVE_ITER + 1, END_ITER)
    fresh = _model(tmp_path, monkeypatch, "fresh", _multistep([80, 100]))
    assert resumed_lrs == _run(fresh, 1, END_ITER)[SAVE_ITER:]
    assert "MultiStepLR setting milestones changed" in _warnings(caplog)


def test_restart_scheduler_unset_logs_nothing(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    _model(tmp_path, monkeypatch, "model", _multistep([30, 100]))
    assert "restart_scheduler" not in caplog.text


@pytest.mark.parametrize(
    ("old_total_iter", "old_lr", "log"),
    [
        pytest.param(
            100,
            LR,
            f"KneeLR: total_iter changed from 100 to {END_ITER}, and KneeLR takes "
            "total_steps from it.",
            id="total_iter",
        ),
        pytest.param(
            END_ITER,
            1e-3,
            "KneeLR: optim_g lr changed from 0.001 to 0.0005, and KneeLR takes "
            "peak_lr from it.",
            id="optim_g_lr",
        ),
    ],
)
def test_kneelr_change_names_the_cause(
    old_total_iter: int,
    old_lr: float,
    log: str,
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
) -> None:
    """KneeLR takes total_steps from total_iter and peak_lr from the optim_g lr,
    so a change there is logged as the cause, not as KneeLR settings the user
    didn't touch."""
    scheduler = SCHEDULERS["KneeLR"]
    state = _saved_state(
        tmp_path, monkeypatch, dict(scheduler), old_lr, total_iter=old_total_iter
    )
    resumed = _model(tmp_path, monkeypatch, "resumed", dict(scheduler))
    resumed.resume_training(state)
    fresh = _model(tmp_path, monkeypatch, "fresh", dict(scheduler))
    fresh_all = _run(fresh, 1, END_ITER)
    assert _run(resumed, SAVE_ITER + 1, END_ITER) == fresh_all[SAVE_ITER:]
    warnings = _warnings(caplog)
    assert log in warnings
    for derived in ("total_steps", "peak_lr", "explore_steps", "decay_steps"):
        assert f"setting {derived}" not in warnings
    assert f"KneeLR learning rate at iter {SAVE_ITER} is now" in warnings


def test_key_on_one_side_is_not_a_change(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """A state_dict key that only the saved state or only the new scheduler has,
    as after a torch update, isn't a changed setting. States saved before the
    scheduler types were recorded still resume."""
    scheduler = _multistep([40, 80])
    state = _saved_state(tmp_path, monkeypatch, dict(scheduler))
    state["schedulers"][0]["added_by_a_newer_torch"] = 1
    del state["schedulers"][0]["gamma"]
    state.pop("scheduler_types", None)
    resumed = _model(tmp_path, monkeypatch, "resumed", dict(scheduler))
    resumed.resume_training(state)
    resumed_lrs = _run(resumed, SAVE_ITER + 1, END_ITER)
    full = _run(_model(tmp_path, monkeypatch, "full", dict(scheduler)), 1, END_ITER)
    assert resumed_lrs == full[SAVE_ITER:]
    assert "changed" not in caplog.text
    assert "is now" not in caplog.text


def test_changed_milestones_saved_inside_warmup(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """A state saved during warmup takes the new milestones after warmup ends."""
    resumed, fresh, _ = _resumed_and_fresh(
        tmp_path,
        monkeypatch,
        _multistep([100]),
        _multistep([90, 110]),
        warmup_iter=80,
    )
    assert resumed == fresh
    assert "MultiStepLR setting milestones changed from [100] to [90, 110]." in (
        _warnings(caplog)
    )


def test_changed_d_lr_applies(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """With a discriminator, each optimizer's scheduler is resumed on its own, and
    a changed optim_d lr is used."""
    scheduler = _multistep([30, 100])
    first = _model(tmp_path, monkeypatch, "first", dict(scheduler), d_lr=1e-4)
    _run(first, 1, SAVE_ITER)
    state = _load_state(first, SAVE_ITER)
    resumed = _model(tmp_path, monkeypatch, "resumed", dict(scheduler), d_lr=2e-4)
    resumed.resume_training(state)
    assert _lr(resumed) == LR * 0.5  # optimizer 1 (G) is unchanged
    fresh = _model(tmp_path, monkeypatch, "fresh", dict(scheduler), d_lr=2e-4)
    assert (
        _run(resumed, SAVE_ITER + 1, END_ITER, optimizer=1)
        == (_run(fresh, 1, END_ITER, optimizer=1)[SAVE_ITER:])
    )
    assert (
        "MultiStepLR (optimizer 2) setting base_lrs changed from [0.0001] to [0.0002]."
        in _warnings(caplog)
    )
    assert (
        f"MultiStepLR (optimizer 2) learning rate at iter {SAVE_ITER} is now 0.0001 "
        "(was 5e-05)." in _warnings(caplog)
    )
    assert "MultiStepLR (optimizer 1)" not in caplog.text


def test_changed_milestones_with_skipped_d_steps(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """The D scheduler doesn't step when adaptive_d skips D, so it lags the
    iteration. Warmup still follows the iteration, in the replay as in training."""
    warmup_iter = 55
    skip_d = range(1, 11)
    old, new = _multistep([30, 100]), _multistep([50, 100])
    first = _model(
        tmp_path, monkeypatch, "first", old, warmup_iter=warmup_iter, d_lr=1e-3
    )
    _run(first, 1, SAVE_ITER, skip_d=skip_d)
    state = _load_state(first, SAVE_ITER)
    assert state["schedulers"][1]["last_epoch"] == SAVE_ITER - len(skip_d)

    resumed = _model(
        tmp_path, monkeypatch, "resumed", new, warmup_iter=warmup_iter, d_lr=1e-3
    )
    resumed.resume_training(state)
    fresh = _model(
        tmp_path, monkeypatch, "fresh", new, warmup_iter=warmup_iter, d_lr=1e-3
    )
    fresh_all = _run(fresh, 1, END_ITER, optimizer=1, skip_d=skip_d)
    assert fresh_all[SAVE_ITER] == 5e-4
    assert _run(resumed, SAVE_ITER + 1, END_ITER, optimizer=1) == fresh_all[SAVE_ITER:]
    assert "MultiStepLR (optimizer 2) setting milestones changed" in _warnings(caplog)
