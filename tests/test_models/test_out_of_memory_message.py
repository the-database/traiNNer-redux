"""Running out of GPU memory in training logs what to lower, and the error still
reaches the caller."""

import sys
from os import path as osp
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config
from traiNNer.utils.logger import get_root_logger
from traiNNer.utils.redux_options import ReduxOptions

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


@pytest.fixture
def caplog(
    caplog: pytest.LogCaptureFixture, monkeypatch: MonkeyPatch
) -> pytest.LogCaptureFixture:
    """caplog that also sees the traiNNer logger, which doesn't propagate once
    it's set up."""
    monkeypatch.setattr(get_root_logger(), "propagate", True)
    return caplog


def _config() -> dict[str, Any]:
    """SPAN fidelity on the sample data, on the CPU, validating every 2 updates."""
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["name"] = "oom_message"
    cfg["num_gpu"] = 0
    cfg["use_amp"] = False
    for dataset in cfg["datasets"].values():
        for key in ("dataroot_gt", "dataroot_lq"):
            dataset[key] = [osp.join(ROOT, p) for p in dataset[key]]
        dataset["pin_memory"] = False
    train = cfg["datasets"]["train"]
    train["num_worker_per_gpu"] = 0
    train["batch_size_per_gpu"] = 2
    train["accum_iter"] = 3
    train["lq_size"] = 32
    cfg["train"]["total_iter"] = 4
    cfg["val"].update(val_enabled=True, val_freq=2, save_img=False)
    cfg["logger"].update(print_freq=100, save_checkpoint_freq=100, use_tb_logger=False)
    return cfg


def _train(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    from traiNNer.training import train_pipeline

    cfg_path = tmp_path / "oom_message.yml"
    cfg_path.write_text(yaml.safe_dump(_config()))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    # train_pipeline refuses to start without CUDA; with num_gpu 0 the model and
    # its data stay on the CPU, so CI can run this
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda *a, **k: None
    )
    monkeypatch.setattr("traiNNer.training.get_env_info", lambda: "")
    # `python train.py` has the repo folder first on sys.path, and training
    # imports from scripts/ there; the `pytest` command doesn't add it.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    train_pipeline(str(tmp_path))


def _oom(*args: object, **kwargs: object) -> None:
    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB.")


def test_out_of_memory_in_an_update(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(SRModel, "optimize_parameters", _oom)
    with pytest.raises(torch.OutOfMemoryError, match=r"Tried to allocate 2\.00 GiB"):
        _train(tmp_path, monkeypatch)

    assert caplog.messages[-1] == (
        "Out of GPU memory in update 1. To fit: lower batch_size_per_gpu (now 2) "
        "and raise accum_iter (now 3) to keep the same effective batch "
        "(batch_size_per_gpu x accum_iter); lower lq_size (now 32); turn on "
        "use_amp."
    )
    # the traceback is still logged, right before the message
    assert caplog.records[-2].exc_info is not None
    assert caplog.records[-2].exc_info[0] is torch.OutOfMemoryError


# the updates before it skip the optimizer step
@pytest.mark.filterwarnings("ignore:Detected call of `lr_scheduler.step\\(\\)`")
def test_out_of_memory_in_a_validation(
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # the updates before it do nothing, so that faking CUDA's presence doesn't
    # reach the optimizer
    monkeypatch.setattr(SRModel, "optimize_parameters", lambda *a, **k: None)
    monkeypatch.setattr(SRModel, "validation", _oom)
    with pytest.raises(torch.OutOfMemoryError):
        _train(tmp_path, monkeypatch)

    assert caplog.messages[-1] == (
        "Out of GPU memory during the validation at update 2. Set tile_size under "
        "val to validate in tiles (SR models only), or use smaller validation "
        "images."
    )


def test_message_names_the_gpu_and_the_rank(monkeypatch: MonkeyPatch) -> None:
    from traiNNer.training import out_of_memory_message

    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(name=f"GPU{i}", total_memory=16 * gib),
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda i: 15.5 * gib)
    opt = SimpleNamespace(
        dist=True,
        rank=1,
        datasets={
            "train": SimpleNamespace(
                batch_size_per_gpu=64, accum_iter=1, lq_size=(96, 64)
            )
        },
        use_amp=True,
        use_cuda_graph="auto",
        network_g={"type": "span"},
        network_d={"type": "dunet"},
        train=SimpleNamespace(
            aux_crop_size=0,
            losses=[
                {"type": "ganloss", "loss_weight": 0.1},
                {"type": "perceptualloss", "loss_weight": 0.03},
            ],
        ),
    )

    message = out_of_memory_message(
        cast(ReduxOptions, opt), torch.device("cuda"), 41, None
    )

    assert message == (
        "Out of GPU memory in update 42 on rank 1. PyTorch had allocated up to "
        "15.50 GB on GPU 1, GPU1 (16.00 GB in total, shared with any other program "
        "using it), when the next allocation failed. To fit: lower "
        "batch_size_per_gpu (now 64) and raise accum_iter (now 1) to keep the same "
        "effective batch (batch_size_per_gpu x accum_iter); lower lq_size (now "
        "96x64); set use_cuda_graph to false (now auto); use a lighter "
        "discriminator or feature losses, or set aux_crop_size under train."
    )


@pytest.mark.parametrize(
    ("losses", "network", "aux_crop_size", "hint"),
    [
        # pixel losses only: neither lighter losses nor aux_crop_size would help
        ([("charbonnierloss", 1.0)], "network_g", 0, []),
        ([("charbonnierloss", 1.0), ("perceptualloss", 0)], "network_g", 0, []),
        (
            [("charbonnierloss", 1.0), ("perceptualloss", 0.03)],
            "network_g",
            0,
            ["use lighter feature losses, or set aux_crop_size under train"],
        ),
        (
            [("ganloss", 0.1)],
            "network_g",
            0,
            ["use a lighter discriminator, or set aux_crop_size under train"],
        ),
        (
            [("ganloss", 0.1), ("DISTSLoss", 0.25)],
            "network_g",
            0,
            [
                (
                    "use a lighter discriminator or feature losses, or set "
                    "aux_crop_size under train"
                )
            ],
        ),
        # a negative weight still turns the loss on
        (
            [("charbonnierloss", 1.0), ("perceptualloss", -0.03)],
            "network_g",
            0,
            ["use lighter feature losses, or set aux_crop_size under train"],
        ),
        # already cropping
        (
            [("ganloss", 0.1), ("perceptualloss", 0.03)],
            "network_g",
            128,
            ["use a lighter discriminator or feature losses"],
        ),
        # the autoencoder model rejects aux_crop_size
        (
            [("perceptualloss", 0.03)],
            "network_ae",
            0,
            ["use lighter feature losses"],
        ),
    ],
)
def test_aux_crop_size_is_only_suggested_where_it_crops(
    losses: list[tuple[str, float]],
    network: str,
    aux_crop_size: int,
    hint: list[str],
) -> None:
    from traiNNer.training import _lighter_losses_hint

    opt = SimpleNamespace(
        network_g=None,
        network_ae=None,
        network_d={"type": "dunet"} if any(t == "ganloss" for t, _ in losses) else None,
        train=SimpleNamespace(
            aux_crop_size=aux_crop_size,
            losses=[{"type": t, "loss_weight": w} for t, w in losses],
        ),
    )
    setattr(opt, network, {"type": "span"})
    assert _lighter_losses_hint(cast(ReduxOptions, opt)) == hint
