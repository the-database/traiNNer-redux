"""Export an ``RVSR`` single streaming step (no look-ahead) to a 7-in / 5-out ONNX graph.

Runtime contract:
    - The caller pads input frames to multiples of ``model.align`` (default 32),
      supplies ``valid_mask`` (1 inside real trunk region, 0 in padded border),
      and crops ``y_t`` back to ``(H_orig * scale, W_orig * scale)``.
    - Cold-start (frame 0 / after seek): pass ``h_prev = 0``; because the step
      output with ``h_prev = 0`` does not depend on the anchor, passing all-zero
      ``x_anchor`` and ``pyr_anchor_0..2`` on frame 0 matches ``init_state`` and
      no separate encode graph is needed.
    - Held-frame reuse: freeze ``(h_prev, x_anchor, pyr_anchor_0..2)`` unchanged
      and reuse the previous ``y_t``.

Inputs:
    - x_t:          (1, 3, H, W)
    - x_anchor:     (1, 3, H, W)
    - pyr_anchor_0: (1, C1, H/2, W/2)
    - pyr_anchor_1: (1, C2, H/4, W/4)
    - pyr_anchor_2: (1, C3, H/8, W/8)
    - h_prev:       (1, C_h, H/M, W/M)   M = 1 for ``memory: lr``, else trunk_stride
    - valid_mask:   (1, 1, H/S, W/S)

Outputs:
    - y_t:          (1, 3, H*scale, W*scale)
    - h_next:       (1, C_h, H/M, W/M)
    - pyr_t_0:      (1, C1, H/2, W/2)
    - pyr_t_1:      (1, C2, H/4, W/4)
    - pyr_t_2:      (1, C3, H/8, W/8)
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file as load_safetensors
from torch import Tensor, nn
from traiNNer.archs import build_network
from traiNNer.archs.rvsr_arch import RVSR


class _RecurrentStepExport(nn.Module):
    def __init__(self, wrapper: RVSR) -> None:
        super().__init__()
        self.wrapper = wrapper

    def forward(
        self,
        x_t: Tensor,
        x_anchor: Tensor,
        pyr_anchor_0: Tensor,
        pyr_anchor_1: Tensor,
        pyr_anchor_2: Tensor,
        h_prev: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        y_t, h_next, pyr_t, _x_warped, _flow_full = self.wrapper.forward_step(
            x_t,
            x_anchor,
            (pyr_anchor_0, pyr_anchor_1, pyr_anchor_2),
            h_prev,
            valid_mask,
        )
        return y_t, h_next, pyr_t[0], pyr_t[1], pyr_t[2]


def export_recurrent_step_onnx(
    model: RVSR,
    out_path: str | Path,
    height: int = 64,
    width: int = 64,
    fp16: bool = True,
    opset: int = 20,
    device: str = "cuda",
) -> Path:
    """Trace and export ``RVSR.forward_step`` to a 7-in / 5-out ONNX file.

    Copies ``model`` before casting so the caller's module is not mutated in place.
    """
    if model.lookahead > 0:
        raise ValueError(
            "a single streaming step has no look-ahead: export a model with lookahead 0"
        )
    if height % model.align != 0 or width % model.align != 0:
        raise ValueError(
            f"Export height/width ({height}x{width}) must be multiples of {model.align}"
        )

    dev = torch.device(
        device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    dtype = torch.float16 if (fp16 and dev.type == "cuda") else torch.float32

    model_copy = copy.deepcopy(model).eval().to(device=dev, dtype=dtype)
    export_mod = _RecurrentStepExport(model_copy).eval()
    s = model_copy.trunk_stride
    m = 1 if model_copy.memory == "lr" else s
    c1 = model_copy.flow_net.enc1[0].out_channels
    c2 = model_copy.flow_net.enc2[0].out_channels
    c3 = model_copy.flow_net.enc3[0].out_channels

    dummy = (
        torch.randn(1, 3, height, width, device=dev, dtype=dtype),
        torch.randn(1, 3, height, width, device=dev, dtype=dtype),
        torch.randn(1, c1, height // 2, width // 2, device=dev, dtype=dtype),
        torch.randn(1, c2, height // 4, width // 4, device=dev, dtype=dtype),
        torch.randn(1, c3, height // 8, width // 8, device=dev, dtype=dtype),
        torch.zeros(
            1,
            model_copy.hidden_channels,
            height // m,
            width // m,
            device=dev,
            dtype=dtype,
        ),
        torch.ones(1, 1, height // s, width // s, device=dev, dtype=dtype),
    )

    input_names = [
        "x_t",
        "x_anchor",
        "pyr_anchor_0",
        "pyr_anchor_1",
        "pyr_anchor_2",
        "h_prev",
        "valid_mask",
    ]
    output_names = ["y_t", "h_next", "pyr_t_0", "pyr_t_1", "pyr_t_2"]
    dynamic_axes = {
        "x_t": {2: "h", 3: "w"},
        "x_anchor": {2: "h", 3: "w"},
        "pyr_anchor_0": {2: "h2", 3: "w2"},
        "pyr_anchor_1": {2: "h4", 3: "w4"},
        "pyr_anchor_2": {2: "h8", 3: "w8"},
        "h_prev": {2: "hm", 3: "wm"},
        "valid_mask": {2: "hs", 3: "ws"},
        "y_t": {2: "h_out", 3: "w_out"},
        "h_next": {2: "hm", 3: "wm"},
        "pyr_t_0": {2: "h2", 3: "w2"},
        "pyr_t_1": {2: "h4", 3: "w4"},
        "pyr_t_2": {2: "h8", 3: "w8"},
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            export_mod,
            dummy,
            str(out_p),
            opset_version=opset,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    return out_p


def _load_checkpoint_sd(path: str) -> dict[str, Tensor]:
    if path.lower().endswith(".safetensors"):
        return load_safetensors(path, device="cpu")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if "params_ema" in sd:
        return sd["params_ema"]
    if "params" in sd:
        return sd["params"]
    return sd


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RVSR forward_step to ONNX")
    parser.add_argument(
        "--opt", type=str, default=None, help="Training YAML config defining network_g"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional .pth or .safetensors checkpoint",
    )
    parser.add_argument("--out", type=str, required=True, help="Output ONNX path")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--gate-kernel-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--opset", type=int, default=20)
    args = parser.parse_args()

    if args.opt:
        with open(args.opt, encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f)
        net_opt = raw_cfg["network_g"]
        if "scale" in raw_cfg and "scale" not in net_opt:
            net_opt = {**net_opt, "scale": raw_cfg["scale"]}
        net = build_network(net_opt)
        assert isinstance(net, RVSR), f"Expected RVSR, got {type(net)}"
        model = net
    else:
        model = RVSR(
            memory="trunk",
            lookahead=0,
            scale=args.scale,
            hidden_channels=args.hidden_channels,
            gate_kernel_size=args.gate_kernel_size,
        )

    if args.checkpoint:
        sd = _load_checkpoint_sd(args.checkpoint)
        sd = model.map_state_dict(sd)
        model.load_state_dict(sd, strict=True)

    out_p = export_recurrent_step_onnx(
        model,
        args.out,
        height=args.height,
        width=args.width,
        fp16=not args.fp32,
        opset=args.opset,
    )
    print(
        f"Exported recurrent step ONNX to {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
