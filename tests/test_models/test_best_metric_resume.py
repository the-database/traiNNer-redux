"""The best validation metrics survive saving and resuming the training state."""

import sys
from os import path as osp
from pathlib import Path
from typing import Any

import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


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


def test_best_metrics_survive_resume(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    metrics = {
        "psnr": {"type": "calculate_psnr", "crop_border": 4},
        "lpips": {"type": "calculate_lpips", "better": "lower"},
    }
    model = _model(tmp_path, monkeypatch, metrics, "first")
    model._initialize_best_metric_results("val")  # noqa: SLF001
    # metric values reach the table as 0-dim tensors
    model._update_best_metric_result("val", "psnr", torch.tensor(31.5), 2000)  # noqa: SLF001
    model._update_best_metric_result("val", "lpips", torch.tensor(0.12), 3000)  # noqa: SLF001
    model.save_training_state(1, 4000)

    state = torch.load(
        Path(model.opt.path.training_states or "") / "4000.state",
        map_location="cpu",
        weights_only=True,
    )
    assert state["best_metric_results"]["val"]["psnr"] == {
        "better": "higher",
        "val": 31.5,
        "iter": 2000,
    }

    # The resumed config drops lpips, flips ssim's direction and adds a metric.
    resumed_metrics = {
        "psnr": {"type": "calculate_psnr", "crop_border": 4},
        "lpips": {"type": "calculate_lpips", "better": "higher"},
        "ssim": {"type": "calculate_ssim", "crop_border": 4},
    }
    resumed = _model(tmp_path, monkeypatch, resumed_metrics, "resumed")
    resumed.resume_training(state)
    resumed._initialize_best_metric_results("val")  # noqa: SLF001
    best = resumed.best_metric_results["val"]
    # kept: same metric, same direction
    assert best["psnr"] == {"better": "higher", "val": 31.5, "iter": 2000}
    # direction changed: the old best no longer means anything, start over
    assert best["lpips"] == {"better": "higher", "val": float("-inf"), "iter": -1}
    # new metric: starts empty
    assert best["ssim"] == {"better": "higher", "val": float("-inf"), "iter": -1}
    # a later, better value still replaces the resumed one
    resumed._update_best_metric_result("val", "psnr", 32.0, 5000)  # noqa: SLF001
    assert best["psnr"]["iter"] == 5000


def test_old_states_without_best_metrics_still_resume(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    metrics = {"psnr": {"type": "calculate_psnr", "crop_border": 4}}
    model = _model(tmp_path, monkeypatch, metrics, "old")
    model.save_training_state(1, 1000)
    state = torch.load(
        Path(model.opt.path.training_states or "") / "1000.state",
        map_location="cpu",
        weights_only=True,
    )
    assert "best_metric_results" not in state
    model.resume_training(state)
    model._initialize_best_metric_results("val")  # noqa: SLF001
    assert model.best_metric_results["val"]["psnr"]["iter"] == -1
