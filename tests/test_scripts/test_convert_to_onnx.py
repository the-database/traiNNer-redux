"""convert_to_onnx.py's export function, on the CPU with a tiny video model."""

import importlib.util
import logging
from pathlib import Path
from types import ModuleType, SimpleNamespace

import msgspec
import pytest
import torch
from traiNNer.archs.tfdatv2_arch import tfdatv2
from traiNNer.utils.redux_options import ReduxOptions

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def convert_to_onnx() -> ModuleType:
    """convert_to_onnx.py as a module.

    Loaded from its file, since plain pytest doesn't put the repo root on
    sys.path."""
    spec = importlib.util.spec_from_file_location(
        "convert_to_onnx_script", ROOT / "convert_to_onnx.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wrapped_video_export_keeps_eval_mode(
    convert_to_onnx: ModuleType, tmp_path: Path
) -> None:
    """The network has to stay in eval mode for verify_onnx, which runs it after
    the export: in training mode, drop path makes its output random."""
    shape = (1, 3, 3, 16, 16)
    options = msgspec.convert(
        {
            "name": "tiny",
            "scale": 1,
            "num_gpu": 0,
            "datasets": {},
            "path": {},
            "onnx": {"dtype": "fp32", "shape": "x".join(map(str, shape))},
        },
        ReduxOptions,
    )
    assert options.onnx is not None and options.onnx.wrap_5d_to_4d
    net_g = tfdatv2(
        scale=1,
        clip_size=3,
        embed_dim=24,
        num_groups=1,
        depth_per_group=2,
        num_heads=2,
        window_size=4,
        mid_dim=16,
        flow_base_ch=8,
    ).eval()

    convert_to_onnx.convert_and_save_onnx(
        SimpleNamespace(net_g=net_g),  # the only attribute it reads
        logging.getLogger(__name__),
        options,
        torch.rand(shape),
        (False,) * len(shape),
        str(tmp_path),
        shape,
        "fp32",
    )

    assert not any(module.training for module in net_g.modules())
