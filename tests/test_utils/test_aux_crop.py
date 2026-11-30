import sys
from os import path as osp
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from torch import nn
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.aux_crop import apply_window, aux_window, check_aux_crop_size
from traiNNer.utils.config import Config
from traiNNer.utils.types import DataFeed

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


def test_off_draws_no_random_numbers() -> None:
    # aux_crop_size 0 must leave training exactly as before, RNG sequence included
    x = torch.rand(2, 3, 64, 64)
    state = torch.random.get_rng_state()
    assert aux_window(0, x) is None
    assert aux_window(64, x) is None  # patch not larger than the window
    assert torch.equal(torch.random.get_rng_state(), state)


def test_window_is_a_contiguous_crop_with_gradient() -> None:
    torch.manual_seed(0)
    x = torch.rand(2, 3, 64, 48, requires_grad=True)
    window = aux_window(32, x)
    assert window is not None
    rows, cols = window
    top, left = int(rows[0]), int(cols[0])
    assert rows.tolist() == list(range(top, top + 32))
    assert cols.tolist() == list(range(left, left + 32))
    crop = apply_window(x, window)
    torch.testing.assert_close(crop, x[..., top : top + 32, left : left + 32])
    crop.sum().backward()
    assert x.grad is not None
    # gradient only inside the window
    assert x.grad[..., top : top + 32, left : left + 32].eq(1).all()
    assert x.grad.sum() == 2 * 3 * 32 * 32


def test_window_spans_the_whole_patch_over_many_draws() -> None:
    torch.manual_seed(0)
    x = torch.zeros(1, 1, 40, 40)
    tops = set()
    for _ in range(200):
        window = aux_window(16, x)
        assert window is not None
        tops.add(int(window[0][0]))
    assert tops == set(range(40 - 16 + 1))


def test_rectangular_patch_smaller_than_window_on_one_side() -> None:
    x = torch.rand(1, 3, 24, 64)
    window = aux_window(32, x)
    assert window is not None
    assert apply_window(x, window).shape == (1, 3, 24, 32)


@pytest.mark.parametrize("size", [-16, 8, 24])
def test_size_must_be_a_multiple_of_16(size: int) -> None:
    with pytest.raises(ValueError, match="multiple of 16"):
        check_aux_crop_size(size)


def _gan_model(tmp_path: Path, monkeypatch: MonkeyPatch, aux: int) -> SRModel:
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_S_gan.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["train"]["aux_crop_size"] = aux
    cfg_path = tmp_path / f"aux{aux}.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None
    opt.path.pretrain_network_d = None
    return SRModel(opt)


def _record_input_sizes(module: nn.Module, sizes: list[tuple[int, int]]) -> None:
    def hook(_m: nn.Module, args: tuple[Any, ...]) -> None:
        sizes.append(tuple(args[0].shape[-2:]))

    module.register_forward_pre_hook(hook)


def test_only_feature_losses_and_d_see_the_window(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = _gan_model(tmp_path, monkeypatch, aux=32)
    assert model.net_d is not None
    assert model._aux_crop_labels == {"l_g_perceptual"}  # noqa: SLF001
    seen: dict[str, list[tuple[int, int]]] = {"d": []}
    _record_input_sizes(model.net_d, seen["d"])
    for label, loss in model.losses.items():
        seen[label] = []
        _record_input_sizes(loss, seen[label])

    torch.manual_seed(0)
    data: DataFeed = {"lq": torch.rand(2, 3, 16, 16), "gt": torch.rand(2, 3, 64, 64)}
    model.feed_data(data)
    model.optimize_parameters(1, 0, True)

    # generator GAN forward, then D real and fake: all on the window
    assert seen["d"] == [(32, 32)] * 3
    assert seen["l_g_perceptual"] == [(32, 32)]
    # pixel, SSIM and color losses see the whole patch
    for label in ("l_g_mssim", "l_g_hsluv"):
        assert seen[label] == [(64, 64)], label
    assert torch.isfinite(torch.as_tensor(model.get_current_log()["l_g_total"]))


def test_off_runs_the_full_patch_everywhere(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = _gan_model(tmp_path, monkeypatch, aux=0)
    assert model.net_d is not None
    sizes: list[tuple[int, int]] = []
    _record_input_sizes(model.net_d, sizes)
    data: DataFeed = {"lq": torch.rand(2, 3, 16, 16), "gt": torch.rand(2, 3, 64, 64)}
    model.feed_data(data)
    model.optimize_parameters(1, 0, True)
    assert sizes == [(64, 64)] * 3
