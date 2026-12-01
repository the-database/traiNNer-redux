"""use_cuda_graph: auto through SRModel, on a GPU: the trial's accumulation period,
when Triton LayerNorm is switched in and out, and that training runs as with
use_cuda_graph: false once eager is kept."""

import sys
from os import path as osp
from pathlib import Path

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from torch import nn
from traiNNer.models.sr_model import SRModel
from traiNNer.ops.layer_norm import TritonLayerNorm
from traiNNer.utils.config import Config
from traiNNer.utils.cuda_graph import AutoTrial

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))
ACCUM = 2


def _model(tmp_path: Path, monkeypatch: MonkeyPatch, mode: bool | str) -> SRModel:
    tmpl = osp.join(ROOT, "options/_templates/train/DAT/DAT_light_fidelity.yml")
    with open(tmpl) as f:
        cfg = yaml.safe_load(f)
    cfg["scale"] = 2
    cfg["use_cuda_graph"] = mode
    cfg["use_amp"] = True
    cfg["amp_bf16"] = True
    cfg["use_compile"] = False
    cfg["datasets"]["train"]["accum_iter"] = ACCUM
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["train"]["ema_decay"] = 0
    cfg_path = tmp_path / "dat.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.path.pretrain_network_g = None
    return SRModel(opt)


def _layer_norms(model: SRModel) -> set[type]:
    return {
        type(m)
        for m in model.get_bare_model(model.net_g).modules()
        if isinstance(m, nn.LayerNorm)
    }


def _update(model: SRModel, it: int) -> None:
    for a in range(ACCUM):
        model.feed_data(
            {"lq": torch.rand(2, 3, 32, 32), "gt": torch.rand(2, 3, 64, 64)}  # pyright: ignore[reportArgumentType]
        )
        model.optimize_parameters(it, a, a == ACCUM - 1)


def test_true_switches_to_triton_layer_norm_at_setup(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = _model(tmp_path, monkeypatch, True)
    assert model.cuda_graph_step is not None
    assert model.cuda_graph_step.auto_trial is None
    assert _layer_norms(model) == {TritonLayerNorm}
    model.release_cuda_graphs()


@pytest.mark.parametrize("keep_graph", [True, False])
def test_auto_times_eager_without_triton_and_keeps_the_faster_mode(
    tmp_path: Path, monkeypatch: MonkeyPatch, keep_graph: bool
) -> None:
    model = _model(tmp_path, monkeypatch, "auto")
    step = model.cuda_graph_step
    assert step is not None
    assert step.auto_trial is not None
    assert step.auto_trial.period == ACCUM
    # the eager steps are timed on PyTorch's LayerNorm
    assert _layer_norms(model) == {nn.LayerNorm}

    # force the outcome; fewer timed steps
    trial = AutoTrial(
        steps=2, min_speedup=0.0 if keep_graph else 1e9, period=ACCUM, max_windows=1
    )
    step.auto_trial = trial
    seen: list[tuple[bool, set[type]]] = []
    for it in range(1, 15):
        _update(model, it)
        seen.append((trial.eager_done, _layer_norms(model)))
    assert step.auto_trial is None  # decided
    assert len(trial.calls) == 2  # both keys of an update were timed
    # Triton comes in only once the eager steps are timed
    assert all(lns == {nn.LayerNorm} for done, lns in seen if not done)
    assert any(lns == {TritonLayerNorm} for _, lns in seen)
    assert step.enabled is keep_graph
    assert model._graph_step_active is keep_graph  # noqa: SLF001
    if keep_graph:
        assert _layer_norms(model) == {TritonLayerNorm}
    else:
        # back to PyTorch's LayerNorm, and gradients are freed after each update
        # as with use_cuda_graph: false
        assert _layer_norms(model) == {nn.LayerNorm}
        assert all(p.grad is None for p in model.net_g.parameters() if p.requires_grad)
    assert model.output is not None
    assert torch.isfinite(model.output).all()
    model.release_cuda_graphs()
