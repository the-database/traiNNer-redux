"""With compile_mode max-autotune or reduce-overhead, torch.compile records the
networks and losses as CUDA graphs, which reuse their output memory from one run
to the next. Without telling torch when a training step begins, GAN training
crashed at its first step with "accessing tensor output of CUDAGraphs that has
been overwritten by a subsequent run". SRModel now calls
torch.compiler.cudagraph_mark_step_begin() once per optimizer update: not per
microbatch, because the gradients accumulated over an update's microbatches live
in that memory too."""

import sys
from os import path as osp
from pathlib import Path

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


@pytest.mark.parametrize(
    ("compile_mode", "accum", "marks"),
    [
        # once per optimizer update, before its first microbatch
        ("max-autotune", 1, 3),
        ("max-autotune", 2, 3),
        ("reduce-overhead", 2, 3),
        # modes without CUDA graphs don't need it
        ("max-autotune-no-cudagraphs", 2, 0),
        ("default", 1, 0),
    ],
)
def test_cudagraph_step_is_marked_once_per_update(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    compile_mode: str,
    accum: int,
    marks: int,
) -> None:
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_S_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    # only the step marks matter here, so keep the CPU step cheap
    cfg["train"]["losses"] = [{"type": "l1loss", "loss_weight": 1.0}]
    cfg["datasets"]["train"]["accum_iter"] = accum
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["use_compile"] = True
    cfg["compile_mode"] = compile_mode
    cfg_path = tmp_path / "compile.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None

    # run eagerly on the CPU: count the step marks instead of compiling
    monkeypatch.setattr(torch, "compile", lambda obj, *_a, **_k: obj)
    # (update, microbatch) at each mark
    calls: list[tuple[int, int]] = []
    current = [0, 0]
    model = SRModel(opt)
    monkeypatch.setattr(
        torch.compiler,
        "cudagraph_mark_step_begin",
        lambda: calls.append((current[0], current[1])),
    )

    data = {"lq": torch.rand(2, 3, 16, 16), "gt": torch.rand(2, 3, 64, 64)}
    for update in range(1, 4):
        for microbatch in range(1, accum + 1):
            current[:] = [update, microbatch]
            model.feed_data(data)  # pyright: ignore[reportArgumentType]
            model.optimize_parameters(update, microbatch % accum, microbatch == accum)

    # one mark per update, each before the update's first microbatch: a mark at a
    # later microbatch would let the accumulated gradients be overwritten
    assert calls == [(update, 1) for update in range(1, marks + 1)]


def test_teacher_output_is_not_an_inference_tensor(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """The teacher runs under inference_mode. Its output, used as the target, is
    cloned outside it: an inference tensor can't be saved for the losses' backward,
    and with use_compile a compiled teacher's output is CUDA graph memory that the
    next update overwrites."""
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_S_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["losses"] = [{"type": "l1loss", "loss_weight": 1.0}]
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["network_g_teacher"] = {"type": "span_s"}
    teacher = tmp_path / "teacher.safetensors"
    cfg["path"]["pretrain_network_g_teacher"] = str(teacher)
    cfg_path = tmp_path / "teacher.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None

    from safetensors.torch import save_file
    from traiNNer.archs import build_network

    save_file(
        build_network({"type": "span_s", "scale": opt.scale}).state_dict(), teacher
    )
    model = SRModel(opt)
    model.feed_data({"lq": torch.rand(2, 3, 16, 16)})  # pyright: ignore[reportArgumentType]
    assert model.gt is not None
    assert not model.gt.is_inference()
    # and a training step with it as the target runs
    model.optimize_parameters(1, 0, True)
