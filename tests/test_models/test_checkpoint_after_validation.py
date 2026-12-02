"""A checkpoint saved on a validation update holds that validation's best metrics."""

import signal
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
from traiNNer.utils.logger import get_root_logger

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


def _config(total_iter: int, save_freq: int) -> dict[str, Any]:
    """SPAN fidelity on the sample data, validating every 2 updates."""
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["name"] = "best_at_save"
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
    return cfg


@pytest.fixture
def caplog(
    caplog: pytest.LogCaptureFixture, monkeypatch: MonkeyPatch
) -> pytest.LogCaptureFixture:
    """caplog that also sees the traiNNer logger. That logger doesn't propagate
    once it's set up, so without this the result depends on test order."""
    monkeypatch.setattr(get_root_logger(), "propagate", True)
    return caplog


def _train(tmp_path: Path, monkeypatch: MonkeyPatch, cfg: dict[str, Any]) -> Path:
    """Run train_pipeline on cfg; returns the training_states folder."""
    from traiNNer.training import train_pipeline

    cfg_path = tmp_path / "best_at_save.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    train_pipeline(str(tmp_path))
    return tmp_path / "experiments" / "best_at_save" / "training_states"


def _best(states: Path, n: int) -> tuple[int, float]:
    state = torch.load(states / f"{n}.state", map_location="cpu", weights_only=True)
    entry = state["best_metric_results"]["Val Dataset"]["psnr"]
    return entry["iter"], entry["val"]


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

    cfg = _config(total_iter, save_freq)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training needs CUDA")
@pytest.mark.parametrize(
    ("stop_at", "message", "states_left"),
    [
        # validation at 4, which doesn't save: it finishes, then 4 is saved
        (4, "Finishing the current validation, then saving and stopping.", [3, 4]),
        # the final validation at 7: it finishes, and 7.state gets its best
        (7, "Finishing the final validation, then saving its best metrics.", [3, 6, 7]),
    ],
)
def test_ctrl_c_during_a_validation(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stop_at: int,
    message: str,
    states_left: list[int],
) -> None:
    reported: list[tuple[int, float]] = []
    update_best = BaseModel._update_best_metric_result  # noqa: SLF001

    def record(
        self: BaseModel, dataset: str, metric: str, val: Any, current_iter: int
    ) -> None:
        if current_iter == stop_at:
            _ctrl_c()
        reported.append((current_iter, float(val)))
        update_best(self, dataset, metric, val, current_iter)

    monkeypatch.setattr(BaseModel, "_update_best_metric_result", record)
    states = _train(tmp_path, monkeypatch, _config(7, 3))

    assert message in caplog.messages
    assert [it for it, _ in reported] == ([2, 4] if stop_at == 4 else [2, 4, 6, 7])
    assert sorted(int(p.stem) for p in states.glob("*.state")) == states_left
    best = max(reported, key=lambda r: (r[1], r[0]))
    assert _best(states, stop_at) == best


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training needs CUDA")
def test_failed_final_rewrite_only_warns(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    save_state = BaseModel.save_training_state
    writes: list[int] = []

    def save_training_state(self: BaseModel, epoch: int, current_iter: int) -> None:
        writes.append(current_iter)
        # the second write of 7.state is the rewrite after the final validation
        if writes.count(7) == 2:
            raise OSError("disk full")
        save_state(self, epoch, current_iter)

    reported: list[tuple[int, float]] = []
    update_best = BaseModel._update_best_metric_result  # noqa: SLF001

    def record(
        self: BaseModel, dataset: str, metric: str, val: Any, current_iter: int
    ) -> None:
        reported.append((current_iter, float(val)))
        update_best(self, dataset, metric, val, current_iter)

    monkeypatch.setattr(BaseModel, "save_training_state", save_training_state)
    monkeypatch.setattr(BaseModel, "_update_best_metric_result", record)
    # finishes without raising
    states = _train(tmp_path, monkeypatch, _config(7, 3))

    assert writes.count(7) == 2
    assert any(
        "Couldn't write the best metrics from the final validation into 7.state" in m
        for m in caplog.messages
    )
    # 7.state is the one written before the final validation: the best up to 6
    assert [it for it, _ in reported] == [2, 4, 6, 7]
    before_final = max(
        ((it, v) for it, v in reported if it <= 6), key=lambda r: (r[1], r[0])
    )
    assert _best(states, 7) == before_final


def _ctrl_c() -> None:
    """What Ctrl+C does: call the handler training installed for SIGINT."""
    handler = signal.getsignal(signal.SIGINT)
    assert callable(handler)
    handler(signal.SIGINT, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training needs CUDA")
@pytest.mark.parametrize(
    ("save_at", "write", "validations", "states_left"),
    [
        # 3 saves and doesn't validate
        (3, 1, [2], [3]),
        # 6 saves and validates: the validation is skipped
        (6, 1, [2, 4], [3, 6]),
        # the rewrite of 6.state after the validation at 6
        (6, 2, [2, 4, 6], [3, 6]),
    ],
)
def test_ctrl_c_during_a_save(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    save_at: int,
    write: int,
    validations: list[int],
    states_left: list[int],
) -> None:
    save_state = BaseModel.save_training_state
    writes: list[int] = []
    reported: list[int] = []
    update_best = BaseModel._update_best_metric_result  # noqa: SLF001

    def save_training_state(self: BaseModel, epoch: int, current_iter: int) -> None:
        save_state(self, epoch, current_iter)
        writes.append(current_iter)
        if current_iter == save_at and writes.count(save_at) == write:
            _ctrl_c()

    def record(
        self: BaseModel, dataset: str, metric: str, val: Any, current_iter: int
    ) -> None:
        reported.append(current_iter)
        update_best(self, dataset, metric, val, current_iter)

    monkeypatch.setattr(BaseModel, "save_training_state", save_training_state)
    monkeypatch.setattr(BaseModel, "_update_best_metric_result", record)
    states = _train(tmp_path, monkeypatch, _config(7, 3))

    assert "Finishing the current save, then stopping." in caplog.messages
    assert reported == validations
    assert sorted(int(p.stem) for p in states.glob("*.state")) == states_left
    # 6.state is written again only when its validation ran
    assert writes.count(save_at) == write


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training needs CUDA")
def test_ctrl_c_once_training_is_finishing(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from traiNNer.models.sr_model import SRModel

    save = SRModel.save
    reported: list[tuple[int, float]] = []
    update_best = BaseModel._update_best_metric_result  # noqa: SLF001

    def save_latest(self: SRModel, epoch: int, current_iter: int) -> None:
        save(self, epoch, current_iter)
        if current_iter == -1:  # the "latest" weights, written after the loop
            _ctrl_c()

    def record(
        self: BaseModel, dataset: str, metric: str, val: Any, current_iter: int
    ) -> None:
        reported.append((current_iter, float(val)))
        update_best(self, dataset, metric, val, current_iter)

    monkeypatch.setattr(SRModel, "save", save_latest)
    monkeypatch.setattr(BaseModel, "_update_best_metric_result", record)
    states = _train(tmp_path, monkeypatch, _config(7, 3))

    assert (
        "Training is already finishing; its last saves and validation will complete."
        in caplog.messages
    )
    # the final validation still runs, and 7.state gets its best
    assert [it for it, _ in reported] == [2, 4, 6, 7]
    assert _best(states, 7) == max(reported, key=lambda r: (r[1], r[0]))
