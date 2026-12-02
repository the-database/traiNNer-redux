"""A checkpoint saved on a validation update holds that validation's best metrics."""

import sys
from os import path as osp
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.models.base_model import BaseModel
from traiNNer.utils.config import Config

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training needs CUDA")
@pytest.mark.parametrize(
    ("total_iter", "save_freq", "validations", "saves"),
    [
        # save and validate every 2
        (4, 2, [2, 4], [2, 4]),
        # total 7, validate every 2, save every 3: 6 does both, and 7 is the
        # final save followed by the final validation
        (7, 3, [2, 4, 6, 7], [3, 6, 7]),
    ],
)
def test_state_holds_best_from_validation_at_same_update(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    total_iter: int,
    save_freq: int,
    validations: list[int],
    saves: list[int],
) -> None:
    from traiNNer.training import train_pipeline

    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["name"] = "best_at_save"
    cfg["manual_seed"] = 0
    cfg["use_amp"] = False
    for dataset in cfg["datasets"].values():
        for key in ("dataroot_gt", "dataroot_lq"):
            dataset[key] = [osp.join(ROOT, p) for p in dataset[key]]
    train = cfg["datasets"]["train"]
    train["num_worker_per_gpu"] = 0
    train["batch_size_per_gpu"] = 2
    train["lq_size"] = 32
    cfg["train"]["total_iter"] = total_iter
    cfg["val"].update(
        val_enabled=True,
        val_freq=2,
        save_img=False,
        metrics_enabled=True,
        metrics={"psnr": {"type": "calculate_psnr", "crop_border": 4}},
    )
    cfg["logger"].update(
        print_freq=2, save_checkpoint_freq=save_freq, use_tb_logger=False
    )
    cfg_path = tmp_path / "best_at_save.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    experiment = tmp_path / "experiments" / "best_at_save"
    states = experiment / "training_states"

    # every value validation reports, as (update, psnr)
    reported: list[tuple[int, float]] = []
    # for each validation at a save update: (state on disk, weights on disk) as
    # the validation starts
    on_disk: dict[int, tuple[bool, bool]] = {}
    update_best = BaseModel._update_best_metric_result  # noqa: SLF001

    def record(
        self: BaseModel, dataset: str, metric: str, val: Any, current_iter: int
    ) -> None:
        if current_iter in saves:
            on_disk[current_iter] = (
                (states / f"{current_iter}.state").is_file(),
                any((experiment / "models").glob(f"*_{current_iter}.*")),
            )
        reported.append((current_iter, float(val)))
        update_best(self, dataset, metric, val, current_iter)

    monkeypatch.setattr(BaseModel, "_update_best_metric_result", record)
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    train_pipeline(str(tmp_path))

    assert [it for it, _ in reported] == validations
    # N.state and the weights were saved before the validation at N started, so a
    # crash during it loses nothing
    assert on_disk == {n: (True, True) for n in saves if n in validations}
    for n in saves:
        state = torch.load(states / f"{n}.state", map_location="cpu", weights_only=True)
        entry = state["best_metric_results"]["Val Dataset"]["psnr"]
        # the best over every validation up to and including the one at n
        best_iter, best_val = max(
            ((it, v) for it, v in reported if it <= n), key=lambda r: (r[1], r[0])
        )
        assert (entry["iter"], entry["val"]) == (best_iter, best_val)
        assert entry["dataset"]["num_images"] == 3
