from pathlib import Path

import onnx
import pytest
import torch

from scripts.onnx.export_recurrent_onnx import export_recurrent_step_onnx
from traiNNer.archs.fdat_arch import fdat_tiny
from traiNNer.archs.recurrent_wrapper_arch import RecurrentWrapper, recurrent_wrapper
from traiNNer.data.stateful_video_sampler import (
    StatefulVideoBatchSampler,
    compute_held_skip_mask,
)


def test_step0_warmstart_sisr_equivalence() -> None:
    torch.manual_seed(0)
    sisr = fdat_tiny(
        scale=2,
        embed_dim=96,
        num_groups=2,
        depth_per_group=2,
        num_heads=3,
        ffn_expansion_ratio=2.0,
        unshuffle_mod=True,
    ).eval()

    rec = recurrent_wrapper(scale=2, hidden_channels=32, gate_kernel_size=1).eval()
    mapped = rec.map_state_dict(sisr.state_dict())
    assert all(k.startswith("backbone.") for k in mapped)
    res = rec.load_state_dict(mapped, strict=False)
    assert not res.unexpected_keys

    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        y_sisr = sisr(x)
        y_rec = rec(x.unsqueeze(1))[:, 0]

    assert torch.allclose(y_sisr, y_rec, atol=1e-5), (
        f"Max diff: {(y_sisr - y_rec).abs().max().item()}"
    )


def test_state_bounded_and_border_masked() -> None:
    torch.manual_seed(1)
    rec = recurrent_wrapper(scale=2, hidden_channels=16, gate_kernel_size=1).eval()
    # Non-multiple of 32 (50x70 -> padded to 64x96, trunk LR/2 = 32x48, valid = 25x35)
    x = torch.randn(1, 3, 3, 50, 70)
    with torch.no_grad():
        y_seq, state = rec.forward_sequence(x)

    assert y_seq.shape == (1, 3, 3, 100, 140)
    assert state.h.abs().max().item() <= 1.0 + 1e-6
    # Padded border in trunk space must be strictly zero
    assert (state.h[:, :, 25:, :] == 0).all()
    assert (state.h[:, :, :, 35:] == 0).all()


def test_anchor_freeze_on_held_frame() -> None:
    torch.manual_seed(2)
    rec = recurrent_wrapper(scale=2, hidden_channels=16, gate_kernel_size=1).eval()
    x0 = torch.randn(1, 1, 3, 64, 64)
    x1 = x0 + 0.001 * torch.randn_like(x0)

    with torch.no_grad():
        y0, st0 = rec.forward_sequence(x0)
        skip = torch.tensor([[True]])
        y1, st1 = rec.forward_sequence(x1, state=st0, skip_mask=skip)

    assert torch.equal(y0[:, 0], y1[:, 0])
    assert torch.equal(st0.h, st1.h)
    assert torch.equal(st0.x_anchor, st1.x_anchor)
    for p0, p1 in zip(st0.pyr_anchor, st1.pyr_anchor, strict=True):
        assert torch.equal(p0, p1)


def test_gradient_flow_with_checkpoint_and_aux_loss() -> None:
    torch.manual_seed(3)
    rec = recurrent_wrapper(scale=2, hidden_channels=16, gate_kernel_size=1).train()
    x = torch.randn(1, 3, 3, 64, 64)
    gt = torch.randn(1, 3, 3, 128, 128)

    y_seq, state = rec.forward_sequence(x, use_checkpoint=True)
    aux = rec.get_aux_losses(current_iter=0)
    assert "l_g_flow_aux" in aux

    loss = (y_seq - gt).abs().mean() + aux["l_g_flow_aux"]
    loss.backward()

    # Flow net must receive non-zero gradient despite zero-init fuse_in
    flow_grads = [
        p.grad.abs().sum().item()
        for p in rec.flow_net.parameters()
        if p.grad is not None
    ]
    assert len(flow_grads) > 0 and sum(flow_grads) > 0.0
    assert rec.fuse_in.weight.grad is not None and torch.isfinite(rec.fuse_in.weight.grad).all()
    assert state.detach().h.requires_grad is False


def test_stateful_sampler_and_held_skip_mask() -> None:
    scenes = {
        f"scene_{i}": [(f"lq_{i}_{j}.png", f"hr_{i}_{j}.png") for j in range(20)]
        for i in range(4)
    }
    sampler = StatefulVideoBatchSampler(
        scenes=scenes,
        batch_size=2,
        window_len=4,
        accum_iters=2,
        reset_prob=0.0,
        cut_prob=0.0,
        batches_per_epoch=4,
        seed=42,
    )
    batches = list(sampler)
    assert len(batches) == 4
    # Micro-batch 0 uses slots (0, 1), micro-batch 1 uses slots (2, 3), micro-batch 2 resumes (0, 1)
    assert [s.slot_id for s in batches[0]] == [0, 1]
    assert [s.slot_id for s in batches[1]] == [2, 3]
    assert [s.slot_id for s in batches[2]] == [0, 1]
    assert batches[0][0].aug_seed == batches[2][0].aug_seed
    assert batches[0][0].reset_steps[0] is True
    assert batches[2][0].reset_steps[0] is False

    # Held skip mask respects max_run and never skips step 0 or reset steps
    static = torch.full((10, 3, 16, 16), 0.5)
    reset = torch.zeros(10, dtype=torch.bool)
    reset[5] = True
    skips = compute_held_skip_mask(static, reset_mask=reset, luma_thresh=0.004, max_run=3)
    assert skips.tolist() == [False, True, True, True, False, False, True, True, True, False]


def test_onnx_step_export(tmp_path: Path) -> None:
    rec = recurrent_wrapper(scale=2, hidden_channels=32, gate_kernel_size=1).eval()
    out_path = export_recurrent_step_onnx(
        rec,
        tmp_path / "rec_step.onnx",
        height=64,
        width=64,
        fp16=torch.cuda.is_available(),
        opset=20,
    )
    model_proto = onnx.load(str(out_path))
    onnx.checker.check_model(model_proto)
    assert len(model_proto.graph.input) == 7
    assert len(model_proto.graph.output) == 5
