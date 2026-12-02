"""The best validation metrics survive saving and resuming the training state."""

import logging
import sys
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


@pytest.fixture
def caplog(caplog: LogCaptureFixture, monkeypatch: MonkeyPatch) -> LogCaptureFixture:
    """caplog that also sees the traiNNer logger. That logger doesn't propagate
    once it's set up, so without this the result depends on test order."""
    monkeypatch.setattr(get_root_logger(), "propagate", True)
    return caplog


def _model(
    tmp_path: Path, monkeypatch: MonkeyPatch, metrics: dict[str, Any], name: str
) -> SRModel:
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["val"]["metrics"] = metrics
    cfg["use_amp"] = False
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


def _load_state(model: SRModel, current_iter: int) -> Any:
    return torch.load(
        Path(model.opt.path.training_states or "") / f"{current_iter}.state",
        map_location="cpu",
        weights_only=True,
    )


def _resume(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    metrics: dict[str, Any],
    name: str,
    state: Any,
) -> SRModel:
    model = _model(tmp_path, monkeypatch, metrics, name)
    model.resume_training(state)
    return model


PSNR = {"type": "calculate_psnr", "crop_border": 4}
# val_dataset_identity of each val dataset
VAL = {"dataroot_gt": ["val/hr"], "dataroot_lq": ["val/lr"], "num_images": 10}
OTHER = {"dataroot_gt": ["other/hr"], "dataroot_lq": None, "num_images": 5}
LPIPS = {"type": "calculate_lpips", "better": "lower"}


def _empty(better: str) -> dict[str, Any]:
    return {"val": float("-inf") if better == "higher" else float("inf"), "iter": -1}


def _val_iter(entry: dict[str, Any]) -> dict[str, Any]:
    return {"val": entry["val"], "iter": entry["iter"]}


def _saved_model(tmp_path: Path, monkeypatch: MonkeyPatch) -> SRModel:
    """A model whose "val" dataset has bests psnr 31.5 @ 2000, lpips 0.12 @ 3000."""
    model = _model(tmp_path, monkeypatch, {"psnr": PSNR, "lpips": LPIPS}, "first")
    model._initialize_best_metric_results("val", VAL)  # noqa: SLF001
    # metric values reach the table as 0-dim tensors
    model._update_best_metric_result("val", "psnr", torch.tensor(31.5), 2000)  # noqa: SLF001
    model._update_best_metric_result("val", "lpips", torch.tensor(0.12), 3000)  # noqa: SLF001
    return model


def test_best_metrics_survive_resume(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    model = _saved_model(tmp_path, monkeypatch)
    # stored as plain floats, not (GPU) tensors
    assert type(model.best_metric_results["val"]["psnr"]["val"]) is float
    model.save_training_state(1, 4000)

    state = _load_state(model, 4000)
    assert state["best_metric_results"]["val"]["psnr"] == {
        "better": "higher",
        "options": PSNR,
        "dataset": VAL,
        "val": 31.5,
        "iter": 2000,
    }

    # The resumed config flips lpips's direction and adds ssim.
    resumed_metrics = {
        "psnr": PSNR,
        "lpips": {"type": "calculate_lpips", "better": "higher"},
        "ssim": {"type": "calculate_ssim", "crop_border": 4},
    }
    resumed = _resume(tmp_path, monkeypatch, resumed_metrics, "resumed", state)
    with caplog.at_level(logging.INFO, logger="traiNNer"):
        resumed._initialize_best_metric_results("val", VAL)  # noqa: SLF001
    resets = [m for m in caplog.messages if "Starting the best" in m]
    # the direction change is named as such, and the old value is rounded
    assert len(resets) == 1
    assert "best lpips on val over: its direction" in resets[0]
    assert "(0.1200 @ 3000 iter)" in resets[0]
    best = resumed.best_metric_results["val"]
    # kept: same metric, same direction, same options
    assert _val_iter(best["psnr"]) == {"val": 31.5, "iter": 2000}
    # direction changed: the old best no longer means anything, start over
    assert _val_iter(best["lpips"]) == _empty("higher")
    # new metric: starts empty
    assert _val_iter(best["ssim"]) == _empty("higher")
    # a later, better value still replaces the resumed one
    resumed._update_best_metric_result("val", "psnr", 32.0, 5000)  # noqa: SLF001
    assert best["psnr"]["iter"] == 5000


@pytest.mark.parametrize(
    ("metric", "changed"),
    [
        ("lpips", {"type": "calculate_dists", "better": "lower"}),
        ("lpips", {"type": "calculate_lpips", "net": "vgg", "better": "lower"}),
        ("psnr", {"type": "calculate_psnr", "crop_border": 2}),
        ("psnr", {"type": "calculate_psnr", "crop_border": 4, "test_y_channel": True}),
    ],
)
def test_changed_metric_options_start_over(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
    metric: str,
    changed: dict[str, Any],
) -> None:
    model = _saved_model(tmp_path, monkeypatch)
    model.save_training_state(1, 4000)
    metrics = {"psnr": PSNR, "lpips": LPIPS, metric: changed}
    resumed = _resume(
        tmp_path, monkeypatch, metrics, "resumed", _load_state(model, 4000)
    )
    with caplog.at_level(logging.INFO, logger="traiNNer"):
        resumed._initialize_best_metric_results("val", VAL)  # noqa: SLF001
    best = resumed.best_metric_results["val"]
    assert _val_iter(best[metric]) == _empty(changed.get("better", "higher"))
    other = "psnr" if metric == "lpips" else "lpips"
    assert best[other]["iter"] != -1
    # the reset is logged once, naming the metric and why
    resets = [m for m in caplog.messages if "Starting the best" in m]
    assert len(resets) == 1
    assert f"best {metric} on val over" in resets[0]
    assert "options changed" in resets[0]


@pytest.mark.parametrize(
    "changed",
    [
        {**VAL, "dataroot_gt": ["elsewhere/hr"]},
        {**VAL, "dataroot_lq": ["elsewhere/lr"]},
        {**VAL, "num_images": 11},
    ],
)
def test_changed_val_dataset_starts_over(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
    changed: dict[str, Any],
) -> None:
    model = _saved_model(tmp_path, monkeypatch)
    model._initialize_best_metric_results("other", OTHER)  # noqa: SLF001
    model._update_best_metric_result("other", "psnr", 28.0, 1000)  # noqa: SLF001
    model.save_training_state(1, 4000)
    state = _load_state(model, 4000)
    assert state["best_metric_results"]["val"]["psnr"]["dataset"] == VAL

    metrics = {"psnr": PSNR, "lpips": LPIPS}
    resumed = _resume(tmp_path, monkeypatch, metrics, "resumed", state)
    # same name, other images: every metric of that dataset starts over
    with caplog.at_level(logging.INFO, logger="traiNNer"):
        resumed._initialize_best_metric_results("val", changed)  # noqa: SLF001
        resumed._initialize_best_metric_results("other", OTHER)  # noqa: SLF001
    best = resumed.best_metric_results
    assert _val_iter(best["val"]["psnr"]) == _empty("higher")
    assert _val_iter(best["val"]["lpips"]) == _empty("lower")
    assert _val_iter(best["other"]["psnr"]) == {"val": 28.0, "iter": 1000}
    # one line per dropped best, naming the metric and the reason
    resets = sorted(m for m in caplog.messages if "Starting the best" in m)
    assert len(resets) == 2
    assert "best lpips on val over: its dataset changed" in resets[0]
    assert "best psnr on val over: its dataset changed" in resets[1]


def test_reset_line_names_every_reason(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    model = _saved_model(tmp_path, monkeypatch)
    model.save_training_state(1, 4000)
    # lpips: other options and the other direction; psnr: other options
    metrics = {
        "psnr": {"type": "calculate_psnr", "crop_border": 2},
        "lpips": {"type": "calculate_dists", "better": "higher"},
    }
    resumed = _resume(
        tmp_path, monkeypatch, metrics, "resumed", _load_state(model, 4000)
    )
    with caplog.at_level(logging.INFO, logger="traiNNer"):
        # and the val dataset has other images
        resumed._initialize_best_metric_results("val", {**VAL, "num_images": 11})  # noqa: SLF001
    resets = sorted(m for m in caplog.messages if "Starting the best" in m)
    assert len(resets) == 2
    assert "lpips on val over: its direction, options and dataset changed" in resets[0]
    assert "(0.1200 @ 3000 iter)" in resets[0]
    assert "psnr on val over: its options and dataset changed" in resets[1]
    assert "(31.5000 @ 2000 iter)" in resets[1]


def test_dropped_metric_and_removed_dataset(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = _saved_model(tmp_path, monkeypatch)
    model._initialize_best_metric_results("other", OTHER)  # noqa: SLF001
    model._update_best_metric_result("other", "psnr", 28.0, 1000)  # noqa: SLF001
    model.save_training_state(1, 4000)

    # lpips is no longer validated, and only "val" is validated after the resume
    resumed = _resume(
        tmp_path, monkeypatch, {"psnr": PSNR}, "resumed", _load_state(model, 4000)
    )
    resumed._initialize_best_metric_results("val", VAL)  # noqa: SLF001
    assert set(resumed.best_metric_results) == {"val"}
    assert set(resumed.best_metric_results["val"]) == {"psnr"}
    assert _val_iter(resumed.best_metric_results["val"]["psnr"]) == {
        "val": 31.5,
        "iter": 2000,
    }


def test_resume_save_resume_keeps_unvalidated_bests(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = _saved_model(tmp_path, monkeypatch)
    model._initialize_best_metric_results("other", OTHER)  # noqa: SLF001
    model._update_best_metric_result("other", "psnr", 28.0, 1000)  # noqa: SLF001
    model.save_training_state(1, 4000)

    # save right after the resume, before any validation (a checkpoint on the same
    # iteration as a validation, or Ctrl+C)
    metrics = {"psnr": PSNR, "lpips": LPIPS}
    second = _resume(tmp_path, monkeypatch, metrics, "second", _load_state(model, 4000))
    second.save_training_state(1, 5000)
    assert (
        _load_state(second, 5000)["best_metric_results"]
        == _load_state(model, 4000)["best_metric_results"]
    )

    # after validating only "val", "other" is still carried over unchanged
    third = _resume(tmp_path, monkeypatch, metrics, "third", _load_state(second, 5000))
    third._initialize_best_metric_results("val", VAL)  # noqa: SLF001
    third._update_best_metric_result("val", "psnr", 32.0, 6000)  # noqa: SLF001
    third.save_training_state(1, 6000)

    fourth = _resume(tmp_path, monkeypatch, metrics, "fourth", _load_state(third, 6000))
    fourth._initialize_best_metric_results("val", VAL)  # noqa: SLF001
    fourth._initialize_best_metric_results("other", OTHER)  # noqa: SLF001
    best = fourth.best_metric_results
    assert _val_iter(best["val"]["psnr"]) == {"val": 32.0, "iter": 6000}
    assert best["val"]["lpips"]["val"] == pytest.approx(0.12)
    assert best["val"]["lpips"]["iter"] == 3000
    assert _val_iter(best["other"]["psnr"]) == {"val": 28.0, "iter": 1000}


def test_old_states_without_best_metrics_still_resume(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    metrics = {"psnr": {"type": "calculate_psnr", "crop_border": 4}}
    model = _model(tmp_path, monkeypatch, metrics, "old")
    model.save_training_state(1, 1000)
    state = _load_state(model, 1000)
    assert "best_metric_results" not in state
    model.resume_training(state)
    model._initialize_best_metric_results("val", VAL)  # noqa: SLF001
    assert model.best_metric_results["val"]["psnr"]["iter"] == -1
