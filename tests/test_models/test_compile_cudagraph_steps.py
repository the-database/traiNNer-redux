"""With compile_mode max-autotune or reduce-overhead, torch.compile records the
networks and losses as CUDA graphs, which reuse their output memory from one run
to the next. Without telling torch when a training step begins, GAN training
crashed at its first step with "accessing tensor output of CUDAGraphs that has
been overwritten by a subsequent run". SRModel now calls
torch.compiler.cudagraph_mark_step_begin() once per optimizer update: not per
microbatch, because the gradients accumulated over an update's microbatches live
in that memory too. AEModel, which compiles its network the same way, does the
same."""

import sys
from os import path as osp
from pathlib import Path

import pytest
import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.models.ae_model import AEModel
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


@pytest.mark.parametrize(
    ("compile_mode", "accum", "marks"),
    [
        ("max-autotune", 1, 3),
        ("reduce-overhead", 2, 3),
        ("max-autotune-no-cudagraphs", 2, 0),
    ],
)
def test_autoencoder_cudagraph_step_is_marked_once_per_update(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    compile_mode: str,
    accum: int,
    marks: int,
) -> None:
    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_S_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg.pop("network_g")
    cfg["network_ae"] = {
        "type": "autoencoder",
        "decoder_opt": {"type": "span_s"},
        "freeze_decoder": False,
        "freeze_encoder": False,
    }
    cfg["train"]["optim_ae"] = cfg["train"].pop("optim_g")
    cfg["train"]["losses"] = [{"type": "l1loss", "loss_weight": 1.0}]
    cfg["datasets"]["train"]["accum_iter"] = accum
    cfg["datasets"].pop("val", None)
    cfg["val"]["val_enabled"] = False
    cfg["use_amp"] = False
    cfg["use_compile"] = True
    cfg["compile_mode"] = compile_mode
    cfg_path = tmp_path / "compile_ae.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    opt, _ = Config.load_config_from_file(ROOT, is_train=True)
    opt.num_gpu = 0

    monkeypatch.setattr(torch, "compile", lambda obj, *_a, **_k: obj)
    calls: list[tuple[int, int]] = []
    current = [0, 0]
    model = AEModel(opt)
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


@pytest.mark.parametrize("compiling", [False, True])
def test_hat_caches_are_not_kept_while_compiling(
    monkeypatch: MonkeyPatch, compiling: bool
) -> None:
    """HAT and HATX cache the window permutations and region masks they build in a
    forward. While being compiled, those tensors are CUDA graph outputs under
    max-autotune or reduce-overhead, whose memory a later step reuses, so they're
    built but not kept then."""
    from traiNNer.archs.hat_arch import HAB
    from traiNNer.archs.hatx_arch import HybridAttention

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    hab = HAB(16, (16, 16), num_heads=2, window_size=8, shift_size=4)
    attn = HybridAttention(16, num_heads=2, window_size=8, channel=False)
    first = hab._window_perms(16, 16, torch.device("cpu"))  # noqa: SLF001
    region = attn._region(16, 16, 4, torch.device("cpu"), False)  # noqa: SLF001
    perms = attn._perms(16, 16, 4, torch.device("cpu"))  # noqa: SLF001
    # the same values either way
    assert torch.equal(first[1][first[0]], torch.arange(16 * 16))
    assert region.shape[-1] == region.shape[-2]
    assert torch.equal(perms[1][perms[0]], torch.arange(16 * 16))
    assert (len(hab._perms) == 0) == compiling  # noqa: SLF001
    assert (len(attn._cache) == 0) == compiling  # noqa: SLF001


@pytest.mark.parametrize("compiling", [False, True])
def test_dat_region_cache_is_not_kept_while_compiling(
    monkeypatch: MonkeyPatch, compiling: bool
) -> None:
    """DAT caches the region masks it builds for training sizes; like HAT's, they
    aren't kept while being compiled."""
    from traiNNer.archs.dat_arch import Adaptive_Spatial_Attention

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    attn = Adaptive_Spatial_Attention(
        16,
        num_heads=2,
        reso=64,
        split_size=[8, 8],
        shift_size=[1, 2],
        rg_idx=0,
        b_idx=1,
    )
    attn.train()
    regions = attn.calculate_regions(16, 16, torch.device("cpu"))
    assert len(regions) == 2
    assert (len(attn._flex_regions) == 0) == compiling  # noqa: SLF001
