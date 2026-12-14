"""Tiny models and image sets for scripts/evaluation/evaluate.py.

The model files are written by the trainer's own save code
(BaseModel.save_network), so they have the layout real runs produce.
"""

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import msgspec
import numpy as np
import pytest
import torch
from traiNNer.archs import build_network
from traiNNer.models.base_model import BaseModel
from traiNNer.utils.img_util import imwrite
from traiNNer.utils.redux_options import ReduxOptions

ROOT = Path(__file__).resolve().parents[2]
SCALE = 2
# a Compact network, which spandrel detects
COMPACT = {"type": "compact", "scale": SCALE, "num_feat": 8, "num_conv": 2}


def _save(net: torch.nn.Module, folder: Path, fmt: str, label: str) -> Path:
    options = msgspec.convert(
        {
            "name": "tiny",
            "scale": SCALE,
            "num_gpu": 0,
            "datasets": {},
            "path": {},
            "logger": {
                "print_freq": 1,
                "save_checkpoint_freq": 1,
                "save_checkpoint_format": fmt,
                "use_tb_logger": False,
            },
        },
        ReduxOptions,
    )
    BaseModel(options).save_network(net, label, str(folder), 5, "params_ema")
    return folder / f"{label}_5.{fmt}"


@pytest.fixture(scope="session")
def models(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Two Compact models with different weights, as .safetensors and .pth."""
    folder = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    first = _save(build_network(COMPACT), folder, "safetensors", "first")
    torch.manual_seed(1)
    second = _save(build_network(COMPACT), folder, "pth", "second")
    return [first, second]


def write_png(path: Path, image: np.ndarray) -> None:
    imwrite(image[:, :, ::-1].copy(), str(path))  # imwrite takes BGR


@pytest.fixture
def image_set(tmp_path: Path) -> dict[str, Path]:
    """Two LR/GT pairs at 2x; the second GT is one pixel too wide, like a
    benchmark image whose size isn't a multiple of the scale."""
    rng = np.random.default_rng(0)
    lr, gt = tmp_path / "lr", tmp_path / "gt"
    lr.mkdir()
    gt.mkdir()
    for name, (h, w), extra in (("a", (12, 10), 0), ("b", (10, 14), 1)):
        small = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        big = np.repeat(np.repeat(small, SCALE, axis=0), SCALE, axis=1)
        if extra:
            big = np.concatenate([big, big[:, -extra:]], axis=1)
        write_png(lr / f"{name}.png", small)
        write_png(gt / f"{name}.png", big)
    return {"lr": lr, "gt": gt, "root": tmp_path}


@pytest.fixture
def evaluate(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """scripts/evaluation/evaluate.py as a module, running on the CPU.

    Loaded from its file, since plain pytest doesn't put the repo root on
    sys.path."""
    name = "evaluate_script"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "evaluation" / "evaluate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield module
    del sys.modules[name]
