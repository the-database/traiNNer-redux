"""DIS2 / TFDATv2 behaviour that goes through SRModel: checkpoint conversion in
load_network under strict loading, the DataParallel guard for the flow aux loss,
and how the CUDA graph step follows the end of the flow-aux anneal."""

import sys
from collections.abc import Callable, Hashable
from os import path as osp
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import yaml
from ema_pytorch import EMA
from pytest import MonkeyPatch
from torch import nn
from torch.nn.parallel import DataParallel
from traiNNer.archs.conv3xc import Conv3XC
from traiNNer.archs.dis2_arch import DIS2, ECB, dis2_fast
from traiNNer.archs.tfdatv2_arch import tfdatv2
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config
from traiNNer.utils.cuda_graph import CudaGraphStep
from traiNNer.utils.redux_options import PathOptions, ReduxOptions, ValOptions

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))

SMALL_TFDATV2: dict[str, Any] = {
    "clip_size": 3,
    "embed_dim": 24,
    "num_groups": 1,
    "depth_per_group": 2,
    "num_heads": 2,
    "window_size": 4,
    "mid_dim": 16,
    "flow_base_ch": 8,
}


def _save(net: nn.Module, path: Path) -> str:
    torch.save({"params": net.state_dict()}, path)
    return str(path)


def _test_model(network_g: dict[str, Any], ckpt: str, strict: bool = True) -> SRModel:
    return SRModel(
        ReduxOptions(
            name="load",
            scale=2,
            num_gpu=0,
            path=PathOptions(pretrain_network_g=ckpt, strict_load_g=strict),
            network_g=network_g,
        )
    )


def test_tfdat_v1_with_v2_checkpoint_names_tfdatv2_under_strict_load(
    tmp_path: Path,
) -> None:
    v2 = tfdatv2(scale=2, **SMALL_TFDATV2)
    ckpt = _save(v2, tmp_path / "v2.pth")
    v1_opts = {
        "type": "tfdat",
        "embed_dim": 24,
        "num_groups": 1,
        "depth_per_group": 2,
        "num_heads": 2,
        "window_size": 4,
        "flow_base_ch": 8,
    }
    with pytest.raises(RuntimeError, match="type: tfdatv2"):
        _test_model(v1_opts, ckpt, strict=True)


def test_dis2_deploy_fuses_training_checkpoint_under_strict_load(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    train_net = dis2_fast(scale=2, num_features=16, num_convs=2).eval()
    ckpt = _save(train_net, tmp_path / "train.pth")
    model = _test_model(
        {"type": "dis2_fast", "num_features": 16, "num_convs": 2, "deploy": True},
        ckpt,
        strict=True,
    )
    net = model.net_g
    assert isinstance(net, DIS2)
    assert net.head.deploy
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        torch.testing.assert_close(net(x), train_net(x), rtol=1e-4, atol=1e-4)


def test_dis2_training_checkpoint_loads_and_fuses_for_inference(
    tmp_path: Path,
) -> None:
    # deploy: false, not training: SRModel loads the training form, then fuses it
    torch.manual_seed(0)
    train_net = dis2_fast(scale=2, num_features=16, num_convs=2).eval()
    ckpt = _save(train_net, tmp_path / "train.pth")
    model = _test_model({"type": "dis2_fast", "num_features": 16, "num_convs": 2}, ckpt)
    assert isinstance(model.net_g, DIS2)
    assert model.net_g.head.deploy


@pytest.mark.parametrize("strict", [True, False])
def test_dis2_training_form_rejects_fused_checkpoint_in_load_network(
    tmp_path: Path, strict: bool
) -> None:
    fused = dis2_fast(scale=2, num_features=16, num_convs=2).switch_to_deploy()
    ckpt = _save(fused, tmp_path / "fused.pth")
    with pytest.raises(RuntimeError, match="already fused"):
        _test_model(
            {"type": "dis2_fast", "num_features": 16, "num_convs": 2}, ckpt, strict
        )


def test_spanf3_is_not_switched_to_deploy_by_srmodel() -> None:
    model = SRModel(
        ReduxOptions(
            name="spanf3",
            scale=2,
            num_gpu=0,
            path=PathOptions(),
            network_g={"type": "spanf3"},
        )
    )
    assert model.net_g is not None
    convs = [m for m in model.net_g.modules() if isinstance(m, Conv3XC)]
    assert convs
    # switch_to_deploy() would have deleted the training branches
    assert all(hasattr(m, "conv") for m in convs)


def test_validation_cache_reaches_dis2_through_wrappers() -> None:
    model = SRModel(
        ReduxOptions(
            name="cache",
            scale=2,
            num_gpu=0,
            path=PathOptions(),
            network_g={"type": "compact", "num_feat": 8, "num_conv": 1},
        )
    )
    net = dis2_fast(scale=2, num_features=16, num_convs=2)
    ema = EMA(net, beta=0.9)
    wrappers: list[tuple[nn.Module, nn.Module]] = [
        (net, net),
        (ema, cast(nn.Module, ema.ema_model)),
    ]
    if _can_wrap_dataparallel():
        wrappers.append((DataParallel(net), net))
    for wrapped, inner in wrappers:
        assert isinstance(inner, DIS2)
        with model._inference_cache(wrapped):  # noqa: SLF001
            assert inner.head._cache_rep  # noqa: SLF001
        assert not inner.head._cache_rep  # noqa: SLF001
    # compiled models keep re-fusing: the cache is Python-side state
    compiled = cast(nn.Module, torch.compile(net))
    with model._inference_cache(compiled):  # noqa: SLF001
        assert not net.head._cache_rep  # noqa: SLF001


def test_validation_pass_fuses_dis2_once_for_every_image(
    monkeypatch: MonkeyPatch,
) -> None:
    # nondist_validation holds the cache around its loop, through the
    # eval()/train() toggles test() makes around each image when there's no EMA
    model = SRModel(
        ReduxOptions(
            name="cache",
            scale=2,
            num_gpu=0,
            path=PathOptions(),
            network_g={"type": "compact", "num_feat": 8, "num_conv": 1},
            val=ValOptions(val_enabled=True, save_img=False),
        )
    )
    net = dis2_fast(scale=2, num_features=16, num_convs=2)
    model.net_g = net
    model.net_g_ema = None
    monkeypatch.setattr(model.opt, "is_train", True)
    fusions = 0
    original = ECB.rep_params

    def counting(self: ECB) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal fusions
        fusions += 1
        return original(self)

    monkeypatch.setattr(ECB, "rep_params", counting)
    n_ecbs = sum(isinstance(m, ECB) for m in net.modules())
    lq = torch.rand(1, 3, 8, 8)
    with model._inference_cache(model._inference_net()):  # noqa: SLF001
        for _ in range(3):
            model.feed_data({"lq": lq})  # pyright: ignore[reportArgumentType]
            model.test()
            assert net.training  # restored after each image
    assert fusions == n_ecbs
    with torch.no_grad():
        torch.testing.assert_close(model.output, net.eval()(lq), rtol=0, atol=0)

    # and nondist_validation really holds it around the loop
    seen: list[bool] = []
    monkeypatch.setattr(
        model,
        "_nondist_validation",
        lambda *_: seen.append(net.head._cache_rep),  # noqa: SLF001
    )
    model.nondist_validation(cast(Any, None), 0, None, False, False)
    assert seen == [True]
    assert not net.head._cache_rep  # noqa: SLF001


def _can_wrap_dataparallel() -> bool:
    # DataParallel raises IndexError when CUDA is available but reports no
    # devices (CUDA_VISIBLE_DEVICES set to empty)
    return not torch.cuda.is_available() or torch.cuda.device_count() > 0


@pytest.mark.skipif(not _can_wrap_dataparallel(), reason="CUDA has no devices")
def test_dataparallel_with_flow_aux_loss_raises_until_annealed(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # num_gpu > 1 without torchrun wraps net_g in DataParallel; on a CPU-only
    # machine DataParallel just holds the module, which is enough for the check
    monkeypatch.setattr(
        SRModel, "model_to_device", lambda self, net, compile=False: DataParallel(net)
    )
    model, _ = _train_model(tmp_path, monkeypatch)  # anneals over 3 iterations
    with pytest.raises(ValueError, match="DataParallel"):
        model.set_current_iter(1)
    # a validation pass that raised leaves self.is_train False; still checked
    model.is_train = False
    with pytest.raises(ValueError, match="DataParallel"):
        model.set_current_iter(2)
    # a run resumed after the anneal no longer computes the loss
    model.set_current_iter(3)


@pytest.mark.skipif(not _can_wrap_dataparallel(), reason="CUDA has no devices")
def test_inference_net_unwraps_dataparallel() -> None:
    # Through DataParallel every forward runs on fresh replicas, which would
    # fuse DIS2 again on each one instead of using the validation cache.
    model = SRModel(
        ReduxOptions(
            name="cache",
            scale=2,
            num_gpu=0,
            path=PathOptions(),
            network_g={"type": "compact", "num_feat": 8, "num_conv": 1},
        )
    )
    net = dis2_fast(scale=2, num_features=16, num_convs=2)
    model.net_g = DataParallel(net)
    model.net_g_ema = None
    assert model._inference_net() is net  # noqa: SLF001


class _FakeGraphStep:
    """Stands in for CudaGraphStep: runs the step eagerly and records the keys."""

    def __init__(self) -> None:
        self.keys: list[Hashable] = []
        self.resets = 0
        self.enabled = True

    def __call__(
        self, key: Hashable, inputs: dict[str, torch.Tensor], fn: Callable[..., Any]
    ) -> Any:
        self.keys.append(key)
        return fn(inputs)

    def reset(self) -> None:
        self.resets += 1

    def close(self) -> None:
        pass


def _train_model(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> tuple[SRModel, _FakeGraphStep]:
    tmpl = osp.join(ROOT, "options/_templates/train/TFDATv2/TFDATv2_fidelity.yml")
    with open(tmpl) as f:
        cfg = yaml.safe_load(f)
    cfg["scale"] = 2
    cfg["use_amp"] = False
    cfg["datasets"]["train"]["clip_size"] = 3
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["train"]["ema_decay"] = 0
    cfg["network_g"] = {
        "type": "tfdatv2",
        **SMALL_TFDATV2,
        "flow_aux_weight": 0.1,
        "flow_aux_anneal_iters": 3,
    }
    cfg_path = tmp_path / "tfdatv2.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None
    model = SRModel(opt)
    fake = _FakeGraphStep()
    model.cuda_graph_step = cast(CudaGraphStep, fake)
    return model, fake


def _step(model: SRModel, update: int) -> None:
    model.set_current_iter(update)  # as training.py does before each update
    model.feed_data(
        {"lq": torch.rand(1, 3, 3, 16, 16), "gt": torch.rand(1, 3, 32, 32)}  # pyright: ignore[reportArgumentType]
    )
    model.optimize_parameters(update, 0, True)


def test_graph_step_is_rerecorded_without_flow_loss_after_anneal(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model, fake = _train_model(tmp_path, monkeypatch)
    logged: list[set[str]] = []
    for update in range(1, 6):
        _step(model, update)
        logged.append(set(model.get_current_log()))
        model.reset_current_log()
    # weight 0.1 * (1 - it/3): > 0 for it 1, 2; 0 from it 3 on
    # (apply_gradient, aux_state, d_reg): no GAN here, so never a penalty step
    assert fake.keys == [(True, True, False)] * 2 + [(True, False, False)] * 3
    assert fake.resets == 1
    assert ["l_g_flow_aux" in keys for keys in logged] == [True] * 2 + [False] * 3


def test_graph_step_resumed_after_anneal_never_records_flow_loss(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model, fake = _train_model(tmp_path, monkeypatch)
    for update in (10, 11):
        _step(model, update)
        assert "l_g_flow_aux" not in model.get_current_log()
    assert fake.keys == [(True, False, False)] * 2
    assert fake.resets == 0
