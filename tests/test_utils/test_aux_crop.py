import sys
from os import path as osp
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch
import yaml
from pytest import MonkeyPatch
from torch import Tensor, nn
from traiNNer.models import sr_model
from traiNNer.models.ae_model import AEModel
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.aux_crop import Window, apply_window, aux_window
from traiNNer.utils.config import Config
from traiNNer.utils.options import derive_train_patch_size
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


def test_window_keeps_channels_last() -> None:
    x = torch.rand(2, 3, 64, 64).contiguous(memory_format=torch.channels_last)
    out = apply_window(x, aux_window(32, x))
    assert out.is_contiguous(memory_format=torch.channels_last)
    y = torch.rand(2, 3, 64, 64)
    assert apply_window(y, aux_window(32, y)).is_contiguous()


def _load_opt(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    aux: int,
    edit: Any = None,
) -> Any:
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_S_gan.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["train"]["aux_crop_size"] = aux
    if edit is not None:
        edit(cfg)
    cfg_path = tmp_path / f"aux{aux}.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0
    opt.path.pretrain_network_g = None
    opt.path.pretrain_network_d = None
    # as train.py does before building the model
    derive_train_patch_size(
        opt.datasets["train"], opt.scale, opt.high_order_degradation
    )
    return opt


def _gan_model(
    tmp_path: Path, monkeypatch: MonkeyPatch, aux: int, edit: Any = None
) -> SRModel:
    return SRModel(_load_opt(tmp_path, monkeypatch, aux, edit))


@pytest.mark.parametrize("size", [-16, 8, 24])
def test_size_must_be_a_multiple_of_16(
    tmp_path: Path, monkeypatch: MonkeyPatch, size: int
) -> None:
    # checked by the schema, for every model class
    with pytest.raises(msgspec.ValidationError, match="aux_crop_size"):
        _load_opt(tmp_path, monkeypatch, size)


def test_ae_model_rejects_it() -> None:
    fake = SimpleNamespace(
        net_ae=nn.Identity(),
        opt=SimpleNamespace(train=SimpleNamespace(aux_crop_size=32)),
    )
    with pytest.raises(ValueError, match="aux_crop_size"):
        AEModel.init_training_settings(fake)  # pyright: ignore[reportArgumentType]


def _record_log(monkeypatch: MonkeyPatch, level: str) -> list[str]:
    messages: list[str] = []
    logger = sr_model.get_root_logger()
    real_log = getattr(logger, level)

    def log(msg: str, *args: Any, **kwargs: Any) -> None:
        messages.append(msg % args if args else msg)
        real_log(msg, *args, **kwargs)

    monkeypatch.setattr(logger, level, log)
    return messages


def _record_warnings(monkeypatch: MonkeyPatch) -> list[str]:
    return _record_log(monkeypatch, "warning")


def test_not_smaller_than_the_patch_warns_and_turns_off(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    warnings = _record_warnings(monkeypatch)
    # the template's HR patch is 256 (lq_size 64 at 4x)
    model = _gan_model(tmp_path, monkeypatch, aux=256)
    assert model.aux_crop_size == 0
    assert any("aux_crop_size 256 has no effect" in w for w in warnings), warnings


def test_nothing_to_crop_warns_and_draws_nothing(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    def pixel_losses_only(cfg: dict[str, Any]) -> None:
        cfg["train"]["losses"] = [
            {"type": "l1loss", "loss_weight": 1.0},
            {"type": "msssiml1loss", "loss_weight": 1.0},
        ]
        cfg.pop("network_d", None)
        cfg["train"].pop("optim_d", None)

    warnings = _record_warnings(monkeypatch)
    model = _gan_model(tmp_path, monkeypatch, aux=32, edit=pixel_losses_only)
    assert model.aux_crop_size == 0
    assert any("there's no GAN loss" in w for w in warnings), warnings

    data: DataFeed = {"lq": torch.rand(2, 3, 16, 16), "gt": torch.rand(2, 3, 64, 64)}
    model.feed_data(data)
    state = torch.random.get_rng_state()
    calls: list[int] = []
    real_aux_window = sr_model.aux_window

    def spy(size: int, like: Tensor) -> Window | None:
        calls.append(size)
        return real_aux_window(size, like)

    monkeypatch.setattr(sr_model, "aux_window", spy)
    model.optimize_parameters(1, 0, True)
    assert calls == [0]
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize(
    ("network_d", "size"),
    [
        ({"type": "vggstylediscriminator", "input_size": 128}, 64),
        # accepts 128 (below), but not 64 or 32
        ({"type": "multiscalepatchgandiscriminatorsn"}, 64),
        ({"type": "multiscalepatchgandiscriminatorsn"}, 32),
    ],
)
def test_window_the_discriminator_rejects_fails_at_setup(
    tmp_path: Path, monkeypatch: MonkeyPatch, network_d: dict[str, Any], size: int
) -> None:
    def use_d(cfg: dict[str, Any]) -> None:
        cfg["network_d"] = network_d

    with pytest.raises(ValueError, match=r"discriminator .* fails on the"):
        _gan_model(tmp_path, monkeypatch, aux=size, edit=use_d)


def test_window_the_discriminator_accepts_passes_setup(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    def use_d(cfg: dict[str, Any]) -> None:
        cfg["network_d"] = {"type": "multiscalepatchgandiscriminatorsn"}

    model = _gan_model(tmp_path, monkeypatch, aux=128, edit=use_d)
    assert model.aux_crop_size == 128


def _record_d_checks(monkeypatch: MonkeyPatch) -> list[tuple[int, ...]]:
    """The input shape of every setup check of the discriminator."""
    shapes: list[tuple[int, ...]] = []
    real_d_in_channels = SRModel._d_in_channels  # noqa: SLF001

    def spy(self: SRModel, net_d: nn.Module) -> int:
        net_d.register_forward_pre_hook(
            lambda _m, args: shapes.append(tuple(args[0].shape))
        )
        return real_d_in_channels(self, net_d)

    monkeypatch.setattr(SRModel, "_d_in_channels", spy)
    return shapes


def test_one_channel_discriminator_passes_setup(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # a D for color: y data takes 1 channel, and the check must feed it 1
    def gray_d(cfg: dict[str, Any]) -> None:
        cfg["network_d"] = {"type": "dunet", "num_in_ch": 1}

    shapes = _record_d_checks(monkeypatch)
    model = _gan_model(tmp_path, monkeypatch, aux=32, edit=gray_d)
    assert model.aux_crop_size == 32
    assert shapes == [(1, 1, 32, 32)]


@pytest.mark.parametrize("color", [None, "y"])
def test_d_in_channels_falls_back_to_3(color: str | None) -> None:
    # a D without a Conv2d gets 3 channels: paired training data has 3 even
    # with color: y
    fake = SimpleNamespace(
        opt=SimpleNamespace(datasets={"train": SimpleNamespace(color=color)})
    )
    assert SRModel._d_in_channels(fake, nn.Identity()) == 3  # pyright: ignore[reportArgumentType] # noqa: SLF001


def test_d_in_channels_skips_a_lazy_conv() -> None:
    # a LazyConv2d reports 0 input channels until its first forward
    # and takes any count, so a later conv's in_channels doesn't apply
    net_d = nn.Sequential(nn.LazyConv2d(8, 3), nn.Conv2d(8, 8, 3))
    assert SRModel._d_in_channels(SimpleNamespace(), net_d) == 3  # pyright: ignore[reportArgumentType] # noqa: SLF001


def test_out_of_memory_in_the_check_is_not_reported_as_a_bad_size(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = _gan_model(tmp_path, monkeypatch, aux=0)
    assert model.net_d is not None

    def oom(*_args: Any) -> None:
        raise torch.OutOfMemoryError("CUDA out of memory")

    model.net_d.register_forward_pre_hook(oom)
    model.aux_crop_size = 32
    with pytest.raises(torch.OutOfMemoryError):
        model._check_d_accepts(32, 32)  # noqa: SLF001
    assert model.net_d.training


def test_non_square_gt_size_not_smaller_than_the_window_warns(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # lq_size [32, 16] at 4x: a 128x64 (width x height) HR patch
    def rect(cfg: dict[str, Any]) -> None:
        cfg["datasets"]["train"]["lq_size"] = [32, 16]

    warnings = _record_warnings(monkeypatch)
    model = _gan_model(tmp_path, monkeypatch, aux=128, edit=rect)
    assert model.opt.datasets["train"].gt_size == (128, 64)
    assert model.aux_crop_size == 0
    assert any("isn't smaller than the 128x64 HR patch" in w for w in warnings), (
        warnings
    )


def test_non_square_gt_size_checks_d_on_the_rectangular_window(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # lq_size [64, 20] at 4x: 256x80 (width x height), so a 128x80 window
    def rect(cfg: dict[str, Any]) -> None:
        cfg["datasets"]["train"]["lq_size"] = [64, 20]

    info = _record_log(monkeypatch, "info")
    shapes = _record_d_checks(monkeypatch)
    model = _gan_model(tmp_path, monkeypatch, aux=128, edit=rect)
    assert model.aux_crop_size == 128
    assert shapes == [(1, 3, 80, 128)]
    assert any("one random 128x80 (width x height) window" in m for m in info), info


def test_non_square_window_the_discriminator_rejects_fails_at_setup(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # lq_size [64, 21] at 4x: an 84 px high window, which dunet rejects
    def rect(cfg: dict[str, Any]) -> None:
        cfg["datasets"]["train"]["lq_size"] = [64, 21]

    with pytest.raises(ValueError, match=r"fails on the 128x84 \(width x height\)"):
        _gan_model(tmp_path, monkeypatch, aux=128, edit=rect)


@pytest.mark.parametrize(
    ("loss_type", "label"),
    [
        ("contextualloss", "l_g_contextual"),
        ("perceptualanimeloss", "l_g_perceptualanime"),
        ("linedistillerloss", "l_g_linedistiller"),
    ],
)
def test_new_feature_losses_are_cropped(
    tmp_path: Path, monkeypatch: MonkeyPatch, loss_type: str, label: str
) -> None:
    # perceptualanimeloss calls .cuda() on its extractor; build it on the CPU
    monkeypatch.setattr(nn.Module, "cuda", lambda self, *_a, **_k: self)

    def one_feature_loss(cfg: dict[str, Any]) -> None:
        cfg["train"]["losses"] = [
            {"type": "l1loss", "loss_weight": 1.0},
            {"type": loss_type, "loss_weight": 1.0},
        ]
        cfg.pop("network_d", None)
        cfg["train"].pop("optim_d", None)

    info = _record_log(monkeypatch, "info")
    model = _gan_model(tmp_path, monkeypatch, aux=32, edit=one_feature_loss)
    assert model._aux_crop_labels == {label}  # noqa: SLF001
    assert model.aux_crop_size == 32
    # one cropped loss and no GAN: "sees", not "see"
    assert any(f"aux_crop_size 32: {label} sees one random" in m for m in info), info


def test_info_line_lists_several_cropped_losses(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    def two_feature_losses(cfg: dict[str, Any]) -> None:
        cfg["train"]["losses"] = [
            {"type": "perceptualloss", "loss_weight": 1.0},
            {"type": "distsloss", "loss_weight": 1.0},
        ]
        cfg.pop("network_d", None)
        cfg["train"].pop("optim_d", None)

    info = _record_log(monkeypatch, "info")
    _gan_model(tmp_path, monkeypatch, aux=32, edit=two_feature_losses)
    assert any(
        "aux_crop_size 32: l_g_dists and l_g_perceptual see one random" in m
        for m in info
    ), info


def test_setup_check_leaves_the_discriminator_unchanged(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    model = _gan_model(tmp_path, monkeypatch, aux=0)
    assert model.net_d is not None
    before = {k: v.clone() for k, v in model.net_d.state_dict().items()}
    state = torch.random.get_rng_state()
    model._check_d_accepts(32, 32)  # noqa: SLF001
    after = model.net_d.state_dict()
    assert before.keys() == after.keys()
    for k, v in before.items():
        assert torch.equal(v, after[k]), k
    assert model.net_d.training
    assert torch.equal(torch.random.get_rng_state(), state)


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

    # the window the step draws, the generator's output, and every D input
    windows: list[Window] = []
    real_aux_window = sr_model.aux_window

    def spy(size: int, like: Tensor) -> Window | None:
        window = real_aux_window(size, like)
        assert window is not None
        windows.append(window)
        return window

    monkeypatch.setattr(sr_model, "aux_window", spy)
    outputs: list[Tensor] = []
    model.net_g.register_forward_hook(
        lambda _m, _a, out: outputs.append(out.detach().clone())
    )
    d_inputs: list[Tensor] = []
    model.net_d.register_forward_pre_hook(
        lambda _m, args: d_inputs.append(args[0].detach().clone())
    )
    perceptual_inputs: list[Tensor] = []
    model.losses["l_g_perceptual"].register_forward_pre_hook(
        lambda _m, args: perceptual_inputs.append(args[1].detach().clone())
    )

    torch.manual_seed(0)
    gt = torch.rand(2, 3, 64, 64)
    data: DataFeed = {"lq": torch.rand(2, 3, 16, 16), "gt": gt}
    model.feed_data(data)
    model.optimize_parameters(1, 0, True)

    # generator GAN forward, then D real and fake: all on the window
    assert seen["d"] == [(32, 32)] * 3
    assert seen["l_g_perceptual"] == [(32, 32)]

    # ... and on the same window: G's term and D's fake term on the output's
    # window, D's real term and the perceptual target on gt's
    (window,) = windows
    rows, cols = window
    top, left = int(rows[0]), int(cols[0])

    def crop(x: Tensor) -> Tensor:
        return x[..., top : top + 32, left : left + 32]

    (output,) = outputs
    g_in, d_real_in, d_fake_in = d_inputs
    torch.testing.assert_close(g_in, crop(output))
    torch.testing.assert_close(d_real_in, crop(gt))
    torch.testing.assert_close(d_fake_in, crop(output))
    torch.testing.assert_close(perceptual_inputs[0], crop(gt))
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
