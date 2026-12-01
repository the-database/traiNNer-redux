"""reuse_d_fake_forward drops one of the three discriminator forwards per iteration.
The generator's gradients don't change, and the discriminator's only change by its
spectral norm running one power iteration fewer."""

import sys
from collections.abc import Iterable
from os import path as osp
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler
from torch.nn.utils.parametrizations import _SpectralNorm
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.config import Config
from traiNNer.utils.types import DataFeed

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


def _model(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    reuse: bool,
    accum_iter: int,
    network_d: str | None = None,
    aux_crop_size: int = 0,
) -> SRModel:
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_S_gan.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["datasets"]["train"]["accum_iter"] = accum_iter
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["train"]["reuse_d_fake_forward"] = reuse
    cfg["train"]["aux_crop_size"] = aux_crop_size
    if network_d is not None:
        cfg["network_d"] = {"type": network_d}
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


def _pair(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    accum_iter: int = 1,
    network_d: str | None = None,
    freeze_power_iteration: bool = True,
    aux_crop_size: int = 0,
) -> dict[bool, SRModel]:
    """The default and the reuse model, with the same weights."""
    models = {
        reuse: _model(
            tmp_path, monkeypatch, reuse, accum_iter, network_d, aux_crop_size
        )
        for reuse in (False, True)
    }
    base, reuse = models[False], models[True]
    assert base.net_d is not None and reuse.net_d is not None
    reuse.net_d.load_state_dict(base.net_d.state_dict())
    reuse.net_g.load_state_dict(base.net_g.state_dict())
    if freeze_power_iteration:
        for net in (base.net_d, reuse.net_d):
            # Spectral norm in eval keeps u and v, so every D forward uses the same
            # weights and the only remaining difference is rounding. The
            # parametrized spectral norm is its own module; the older
            # torch.nn.utils.spectral_norm hook checks the conv's training flag, so
            # the whole D goes to eval for that (these Ds have no BN or dropout).
            if any(isinstance(m, _SpectralNorm) for m in net.modules()):
                for m in net.modules():
                    if isinstance(m, _SpectralNorm):
                        m.eval()
            else:
                net.eval()
    return models


def _count_d_forwards(model: SRModel) -> list[int]:
    calls = [0]
    assert model.net_d is not None
    model.net_d.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    return calls


def _capture_grads(model: SRModel) -> list[list[list[Tensor]]]:
    """The gradients each optimizer steps with, per step: generator, then
    discriminator. Compared before Adam, whose first step moves even a near-zero
    gradient by lr."""
    grads: list[list[list[Tensor]]] = [[], []]
    for slot, optimizer in enumerate(model.optimizers[:2]):

        def hook(opt: torch.optim.Optimizer, *_: object, slot: int = slot) -> None:
            grads[slot].append(
                [
                    p.grad.detach().clone()
                    for group in opt.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
            )

        optimizer.register_step_pre_hook(hook)
    return grads


def _assert_grads_close(
    actual: list[Tensor], expected: list[Tensor], rel: float
) -> None:
    assert len(actual) == len(expected) > 0
    scale = max(g.abs().max().item() for g in expected)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, rtol=0, atol=rel * scale)


def _batches(iters: int, accum_iter: int) -> list[list[DataFeed]]:
    torch.manual_seed(1)
    return [
        [
            {"lq": torch.rand(2, 3, 16, 16), "gt": torch.rand(2, 3, 64, 64)}
            for _ in range(accum_iter)
        ]
        for _ in range(iters)
    ]


def _train(models: Iterable[SRModel], batches: list[list[DataFeed]]) -> None:
    for model in models:
        # the same aux_crop_size windows for every model
        torch.manual_seed(2)
        for it, micro in enumerate(batches, start=1):
            for i, batch in enumerate(micro):
                model.feed_data(batch)
                model.optimize_parameters(it, i, i == len(micro) - 1)


def _params(net: nn.Module) -> list[Tensor]:
    return [p.detach().clone() for p in net.parameters()]


@pytest.mark.parametrize(
    ("accum_iter", "freeze_power_iteration", "aux_crop_size"),
    [(1, True, 0), (2, True, 0), (1, False, 0), (1, True, 32), (2, True, 32)],
)
def test_reuse_d_fake_forward_matches_default(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    accum_iter: int,
    freeze_power_iteration: bool,
    aux_crop_size: int,
) -> None:
    # With aux_crop_size, D runs on the window of the full-size detached copy, so
    # the GAN gradient handed back to the output is output-shaped (zero outside
    # the window) and the backward is the same as without it.
    models = _pair(
        tmp_path,
        monkeypatch,
        accum_iter,
        freeze_power_iteration=freeze_power_iteration,
        aux_crop_size=aux_crop_size,
    )
    base, reuse = models[False], models[True]
    forwards = {k: _count_d_forwards(m) for k, m in models.items()}
    grads = {k: _capture_grads(m) for k, m in models.items()}
    # Two iterations when the power iteration is frozen, so the second one runs on
    # weights both modes have stepped. Unfrozen, D's first-step gradients already
    # differ slightly, and Adam would carry that into the second iteration.
    iters = 2 if freeze_power_iteration else 1
    _train(models.values(), _batches(iters, accum_iter))

    assert forwards[False][0] == 3 * accum_iter * iters
    assert forwards[True][0] == 2 * accum_iter * iters

    for step in range(iters):
        # The generator's GAN loss sees the same D weights and spectral-norm state
        # in both, so its gradients match to rounding.
        _assert_grads_close(grads[True][0][step], grads[False][0][step], rel=1e-5)

        # With the power iteration frozen, D's gradients match to rounding too.
        # Otherwise D's fake term sees spectral norm one power iteration earlier;
        # DUnet's init already ran 15, so the change is small (about 1e-3 of the
        # largest gradient here). A leak of the generator's loss into D's
        # gradients would be far larger.
        _assert_grads_close(
            grads[True][1][step],
            grads[False][1][step],
            rel=1e-5 if freeze_power_iteration else 1e-2,
        )

    log_base, log_reuse = base.get_current_log(), reuse.get_current_log()
    for key in ("l_g_gan", "l_g_total", "l_d_real", "l_d_fake"):
        torch.testing.assert_close(
            torch.as_tensor(log_reuse[key]),
            torch.as_tensor(log_base[key]),
            rtol=1e-4,
            atol=1e-6,
        )


def test_reuse_d_fake_forward_old_spectral_norm_d(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A discriminator with the older torch.nn.utils.spectral_norm, in eval so the
    power iteration doesn't run: both modes give the same gradients."""
    models = _pair(tmp_path, monkeypatch, network_d="patchgandiscriminatorsn")
    net_d = models[True].net_d
    assert net_d is not None
    assert not any(isinstance(m, _SpectralNorm) for m in net_d.modules()), (
        "expected the old-style spectral norm"
    )
    grads = {k: _capture_grads(m) for k, m in models.items()}
    _train(models.values(), _batches(1, 1))
    _assert_grads_close(grads[True][0][0], grads[False][0][0], rel=1e-5)
    _assert_grads_close(grads[True][1][0], grads[False][1][0], rel=1e-5)


def test_reuse_d_fake_forward_with_loss_scale(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """With a GradScaler at 1024, the unscaled gradients each optimizer steps with
    still match."""
    models = _pair(tmp_path, monkeypatch)
    for model in models.values():
        model.use_loss_scaling = True
        model.scaler_g = GradScaler("cpu", init_scale=1024.0)
        model.scaler_d = GradScaler("cpu", init_scale=1024.0)
    grads = {k: _capture_grads(m) for k, m in models.items()}
    _train(models.values(), _batches(1, 1))
    for slot in (0, 1):
        _assert_grads_close(grads[True][slot][0], grads[False][slot][0], rel=1e-5)
    # The step really ran scaled: the scaler kept its scale, so no inf was found.
    for model in models.values():
        assert model.scaler_g is not None
        assert model.scaler_g.get_scale() == 1024.0


class _NaNLoss(nn.Module):
    loss_weight = 1.0

    def forward(self, output: Tensor, *_: Any, **__: Any) -> Tensor:
        return output.sum() * float("nan")


def test_reuse_d_fake_forward_nonfinite_loss(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A non-finite generator loss skips the generator step the same way in both
    modes, and D still updates the same way."""
    models = _pair(tmp_path, monkeypatch)
    label = next(k for k in models[False].losses if k not in ("l_g_gan", "l_g_ldl"))
    before_g = {k: _params(m.net_g) for k, m in models.items()}
    for model in models.values():
        model.losses[label] = _NaNLoss()
    _train(models.values(), _batches(1, 1))

    for reuse, model in models.items():
        # the generator step was skipped
        for a, b in zip(_params(model.net_g), before_g[reuse], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert int(model.nonfinite_steps.item()) == 1
    base_d, reuse_d = models[False].net_d, models[True].net_d
    assert base_d is not None and reuse_d is not None
    for a, b in zip(_params(reuse_d), _params(base_d), strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
