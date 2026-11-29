"""reuse_d_fake_forward drops one of the three discriminator forwards per iteration.
The generator's gradients don't change, and the discriminator's only change by its
spectral norm running one power iteration fewer."""

import sys
from os import path as osp
from pathlib import Path

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from torch.nn.utils.parametrizations import _SpectralNorm
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config
from traiNNer.utils.types import DataFeed

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


def _model(
    tmp_path: Path, monkeypatch: MonkeyPatch, reuse: bool, accum_iter: int
) -> SRModel:
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_S_gan.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["datasets"]["train"]["accum_iter"] = accum_iter
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["train"]["reuse_d_fake_forward"] = reuse
    cfg_path = tmp_path / f"reuse_{reuse}.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None
    opt.path.pretrain_network_d = None
    torch.manual_seed(0)
    return SRModel(opt)


def _count_d_forwards(model: SRModel) -> list[int]:
    calls = [0]
    assert model.net_d is not None
    model.net_d.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    return calls


def _capture_grads(model: SRModel) -> list[list[torch.Tensor]]:
    """The gradients each optimizer steps with: generator, then discriminator.
    Compared before Adam, whose first step moves even a near-zero gradient by lr."""
    grads: list[list[torch.Tensor]] = [[], []]
    for slot, optimizer in enumerate(model.optimizers[:2]):

        def hook(opt: torch.optim.Optimizer, *_: object, slot: int = slot) -> None:
            grads[slot] = [
                p.grad.detach().clone()
                for group in opt.param_groups
                for p in group["params"]
                if p.grad is not None
            ]

        optimizer.register_step_pre_hook(hook)
    return grads


def _assert_grads_close(
    actual: list[torch.Tensor], expected: list[torch.Tensor], rel: float
) -> None:
    assert len(actual) == len(expected) > 0
    scale = max(g.abs().max().item() for g in expected)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, rtol=0, atol=rel * scale)


@pytest.mark.parametrize(
    ("accum_iter", "freeze_power_iteration"), [(1, True), (2, True), (1, False)]
)
def test_reuse_d_fake_forward_matches_default(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    accum_iter: int,
    freeze_power_iteration: bool,
) -> None:
    models = {
        reuse: _model(tmp_path, monkeypatch, reuse, accum_iter)
        for reuse in (False, True)
    }
    base, reuse = models[False], models[True]
    assert base.net_d is not None and reuse.net_d is not None
    reuse.net_d.load_state_dict(base.net_d.state_dict())
    reuse.net_g.load_state_dict(base.net_g.state_dict())
    if freeze_power_iteration:
        # spectral norm in eval mode keeps u and v, so every D forward uses the same
        # weights and the only remaining difference is rounding
        for net in (base.net_d, reuse.net_d):
            for m in net.modules():
                if isinstance(m, _SpectralNorm):
                    m.eval()

    forwards = {k: _count_d_forwards(m) for k, m in models.items()}
    grads = {k: _capture_grads(m) for k, m in models.items()}
    torch.manual_seed(1)
    batches: list[DataFeed] = [
        {"lq": torch.rand(2, 3, 16, 16), "gt": torch.rand(2, 3, 64, 64)}
        for _ in range(accum_iter)
    ]
    for model in models.values():
        for i, batch in enumerate(batches):
            model.feed_data(batch)
            model.optimize_parameters(1, i, i == accum_iter - 1)

    assert forwards[False][0] == 3 * accum_iter
    assert forwards[True][0] == 2 * accum_iter

    # The generator's GAN loss sees the same D weights and spectral-norm state in
    # both, so its gradients match to rounding.
    _assert_grads_close(grads[True][0], grads[False][0], rel=1e-5)

    # With the power iteration frozen, D's gradients match to rounding too. Otherwise
    # D's fake term sees spectral norm one power iteration earlier; the init already
    # ran 15, so the change is small (about 1e-3 of the largest gradient here). A
    # leak of the generator's loss into D's gradients would be far larger.
    _assert_grads_close(
        grads[True][1], grads[False][1], rel=1e-5 if freeze_power_iteration else 1e-2
    )

    log_base, log_reuse = base.get_current_log(), reuse.get_current_log()
    for key in ("l_g_gan", "l_g_total", "l_d_real", "l_d_fake"):
        torch.testing.assert_close(
            torch.as_tensor(log_reuse[key]),
            torch.as_tensor(log_base[key]),
            rtol=1e-4,
            atol=1e-6,
        )
