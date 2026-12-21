"""logger.keep_resume_freq deletes old resume points but keeps the newest, every
keep_resume_freq-th one and all weights in models/."""

import sys
from os import path as osp
from pathlib import Path

import msgspec
import pytest
import torch
import yaml
from pytest import MonkeyPatch
from traiNNer.utils.config import Config
from traiNNer.utils.misc import prune_resume_points
from traiNNer.utils.redux_options import LogOptions

ROOT = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir, osp.pardir))


def _touch(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_bytes(b"")


@pytest.mark.parametrize(
    ("keep", "left"),
    [(10, [10, 20, 25]), (0, [25])],
)
def test_prune_keeps_newest_and_multiples(
    tmp_path: Path, keep: int, left: list[int]
) -> None:
    states, resume = tmp_path / "training_states", tmp_path / "resume_models"
    iters = [5, 10, 15, 20, 25]
    _touch(states, *[f"{i}.state" for i in iters])
    _touch(
        resume,
        *[f"{n}_{i}.safetensors" for i in iters for n in ("net_g", "net_d")],
        "net_g_latest.safetensors",
        "notes.txt",
    )

    prune_resume_points(str(states), str(resume), 25, keep)

    assert sorted(int(p.stem) for p in states.iterdir()) == left
    assert sorted(p.name for p in resume.iterdir()) == sorted(
        [f"{n}_{i}.safetensors" for i in left for n in ("net_d", "net_g")]
        + ["net_g_latest.safetensors", "notes.txt"]
    )


def test_prune_leaves_later_updates(tmp_path: Path) -> None:
    """Points after current_iter, from an earlier attempt resumed with
    resume_state, are not this save's to delete."""
    states, resume = tmp_path / "training_states", tmp_path / "resume_models"
    _touch(states, "3.state", "5.state", "7.state")
    _touch(resume, "net_g_3.pth", "net_g_7.pth")
    prune_resume_points(str(states), str(resume), 5, 0)
    assert sorted(p.name for p in states.iterdir()) == ["5.state", "7.state"]
    assert sorted(p.name for p in resume.iterdir()) == ["net_g_7.pth"]


@pytest.mark.parametrize("keep", [-1, 1500])
def test_keep_resume_freq_must_be_multiple(keep: int) -> None:
    with pytest.raises(msgspec.ValidationError, match="keep_resume_freq"):
        msgspec.convert(
            {
                "print_freq": 100,
                "save_checkpoint_freq": 1000,
                "use_tb_logger": False,
                "keep_resume_freq": keep,
            },
            LogOptions,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training needs CUDA")
def test_training_prunes_resume_points(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    from traiNNer.training import train_pipeline

    with open(osp.join(ROOT, "options/_templates/train/SPAN/SPAN_fidelity.yml")) as f:
        cfg = yaml.safe_load(f)
    cfg["name"] = "keep_resume"
    cfg["use_amp"] = False
    train = cfg["datasets"]["train"]
    for key in ("dataroot_gt", "dataroot_lq"):
        train[key] = [osp.join(ROOT, p) for p in train[key]]
    train.update(num_worker_per_gpu=0, batch_size_per_gpu=2, lq_size=32)
    del cfg["datasets"]["val"]
    cfg["val"]["val_enabled"] = False
    cfg["train"]["total_iter"] = 7
    cfg["logger"].update(
        print_freq=1, save_checkpoint_freq=1, keep_resume_freq=3, use_tb_logger=False
    )
    cfg_path = tmp_path / "keep_resume.yml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["", "-opt", str(cfg_path)])
    monkeypatch.setattr(Config, "_config", None)
    monkeypatch.setattr(Config, "_args", None)
    train_pipeline(str(tmp_path))

    exp = tmp_path / "experiments" / "keep_resume"
    assert sorted(int(p.stem) for p in (exp / "training_states").iterdir()) == [
        3,
        6,
        7,
    ]
    assert sorted(p.name for p in (exp / "models" / "resume_models").iterdir()) == [
        "net_g_3.safetensors",
        "net_g_6.safetensors",
        "net_g_7.safetensors",
        "net_g_latest.safetensors",
    ]
    # every EMA checkpoint stays
    assert {p.name for p in (exp / "models").glob("net_g_ema_*")} == {
        *(f"net_g_ema_{i}.safetensors" for i in range(1, 8)),
        "net_g_ema_latest.safetensors",
    }
