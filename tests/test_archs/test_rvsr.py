import itertools
from pathlib import Path
from typing import Any

import onnx
import pytest
import torch
from scripts.onnx.export_recurrent_onnx import export_recurrent_step_onnx
from traiNNer.archs.fdat_arch import fdat_tiny
from traiNNer.archs.rvsr_arch import recurrent_wrapper, rvsr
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
    assert (
        rec.fuse_in.weight.grad is not None
        and torch.isfinite(rec.fuse_in.weight.grad).all()
    )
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
    assert sampler.num_samples == 8
    assert [s.slot_id for s in batches[0]] == [0, 1]
    assert [s.slot_id for s in batches[1]] == [2, 3]
    assert [s.slot_id for s in batches[2]] == [0, 1]
    assert batches[0][0].aug_seeds[-1] == batches[2][0].aug_seeds[0]
    assert batches[0][0].reset_steps[0] is True
    assert batches[2][0].reset_steps[0] is False

    # set_epoch(epoch, start_index=...) reduces remaining batches cleanly
    sampler.set_epoch(1, start_index=4)
    assert len(sampler) == 2

    # Held skip mask: 2-frame look-ahead never skips last 2 frames, respects max_run and resets
    static = torch.full((12, 3, 16, 16), 0.5)
    reset = torch.zeros(12, dtype=torch.bool)
    reset[6] = True
    skips = compute_held_skip_mask(static, reset_mask=reset, max_run=3)
    assert skips[0].item() is False
    assert skips[6].item() is False
    assert skips[10].item() is False and skips[11].item() is False  # 2-frame look-ahead
    assert skips[1:4].tolist() == [True, True, True]

    # Localized 8x8 moving block must NOT be skipped (tile-max catches it)
    moving = torch.full((8, 3, 32, 32), 0.5)
    for t in range(8):
        x0 = (t * 4) % 24
        moving[t, :, 0:8, x0 : x0 + 8] = 1.0
    assert not compute_held_skip_mask(moving).any()

    # A slow fade (2 RGB levels/frame: luma moves 1-2 code values, under T) must NOT
    # be skipped: the fade guard catches it. Frames are compared as libaji sees them,
    # as 8-bit limited-range NV12, so a sub-code-value fade is not representable.
    fade = torch.stack(
        [torch.full((3, 16, 16), 0.5 + t * (2.0 / 255.0)) for t in range(8)]
    )
    assert not compute_held_skip_mask(fade).any()

    # Regional 16x16 fade (2 levels/frame in one region) must NOT be skipped (4x4 luma grid)
    reg_fade = torch.full((24, 3, 64, 64), 0.5)
    for t in range(24):
        reg_fade[t, :, :16, :16] = 0.5 + t * (2.0 / 255.0)
    assert int(compute_held_skip_mask(reg_fade).sum().item()) == 0

    # Noisy holds on threes (~1-level uniform noise) SHOULD skip most held frames
    gen = torch.Generator().manual_seed(7)
    base_draws = [torch.full((3, 32, 32), 0.2 + 0.08 * i) for i in range(8)]
    noisy_threes = []
    for t in range(24):
        noise = (torch.rand((3, 32, 32), generator=gen) - 0.5) * (1.0 / 255.0)
        noisy_threes.append((base_draws[t // 3] + noise).clamp(0.0, 1.0))
    noisy_seq = torch.stack(noisy_threes)
    noisy_skips = int(compute_held_skip_mask(noisy_seq).sum().item())
    assert noisy_skips >= 10, (
        f"Expected noisy holds on threes to skip >= 10, got {noisy_skips}"
    )

    # Look-ahead frames past out_len allow skipping the last steps of a window
    static_with_la = torch.full((8, 3, 16, 16), 0.5)
    skips_la = compute_held_skip_mask(static_with_la, out_len=6)
    assert skips_la.shape == (6,)
    assert skips_la[4].item() is True and skips_la[5].item() is True

    # Per-plane worst tile: a blue-only +7 level change over one chroma tile (16x16
    # luma pixels at 4:2:0) must NOT be skipped. Luma moves under one code value;
    # Cb moves ~3 code values, over T, in its own 8x8 chroma tile.
    blue_shift = torch.full((8, 3, 32, 32), 0.5)
    blue_shift[1:, 2, :16, :16] += 7.0 / 255.0
    assert not compute_held_skip_mask(blue_shift)[1].item()


def test_paired_video_dataset_stream_spec(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image
    from traiNNer.data.paired_video_dataset import PairedVideoDataset
    from traiNNer.utils.redux_options import DatasetOptions

    d_hr = tmp_path / "hr"
    d_lr = tmp_path / "lr"
    d_hr.mkdir()
    d_lr.mkdir()
    # 20-frame static scene (so full-frame held trace skips frames 1..17)
    base = np.full((64, 64, 3), 120, dtype=np.uint8)
    for f in range(20):
        Image.fromarray(base).save(d_hr / f"s00_{f:04d}.png")
        Image.fromarray(base[::2, ::2]).save(d_lr / f"s00_{f:04d}.png")

    opt = DatasetOptions(
        name="test_stream",
        type="PairedVideoDataset",
        phase="train",
        scale=2,
        dataroot_gt=[str(d_hr)],
        dataroot_lq=[str(d_lr)],
        clip_size=1,
        temporal_window=4,
        gt_size=32,
        use_hflip=True,
        use_rot=True,
    )
    ds = PairedVideoDataset(opt)
    sampler = StatefulVideoBatchSampler(
        scenes=ds.frames,
        batch_size=1,
        window_len=4,
        accum_iters=1,
        reset_prob=0.0,
        cut_prob=0.0,
        held_skip_prob=1.0,
        long_span_prob=1.0,
        batches_per_epoch=6,
        seed=0,
    )
    batches = list(sampler)
    sample0 = ds[batches[0][0]]
    assert sample0["lq"].shape == (4, 3, 16, 16)
    assert sample0["gt"].shape == (4, 3, 32, 32)
    # At least one continuing window must carry a hold right into step 0!
    saw_cross_window_hold = False
    for b in batches[1:]:
        spec = b[0]
        if not spec.reset_steps[0] and not spec.cut_steps[0]:
            s = ds[spec]
            if s["skip_mask"][0].item():
                saw_cross_window_hold = True
                break
    assert saw_cross_window_hold
    # Disk cache file was written under lr/.held_traces_v3/
    cache_files = list((d_lr / ".held_traces_v3").glob("*.json"))
    assert len(cache_files) == 1


def test_gap_reset_across_window_boundary() -> None:
    # Scene with HR gap between frame 3 and frame 5 (frame 4 has hr=None)
    frames = [(f"lq_{j}.png", None if j == 4 else f"hr_{j}.png") for j in range(12)]
    sampler = StatefulVideoBatchSampler(
        scenes={"s0": frames},
        batch_size=1,
        window_len=4,
        accum_iters=1,
        reset_prob=0.0,
        cut_prob=0.0,
        batches_per_epoch=20,
        seed=0,
    )
    prev_step: tuple[str, int] | None = None
    saw_gap = False
    for batch in sampler:
        spec = batch[0]
        for idx, cur_step in enumerate(spec.steps):
            if prev_step is not None and not spec.cut_steps[idx]:
                s_prev, f_prev = prev_step
                s_cur, f_cur = cur_step
                if s_cur == s_prev and f_cur != f_prev + 1:
                    saw_gap = True
                    assert spec.reset_steps[idx] is True
            prev_step = cur_step
    assert saw_gap


def test_cut_mask_excludes_flow_aux_loss() -> None:
    torch.manual_seed(5)
    rec = recurrent_wrapper(scale=2, hidden_channels=16, gate_kernel_size=1).train()
    x = torch.randn(1, 2, 3, 64, 64)
    cut_mask = torch.tensor([[False, True]])
    rec.forward_sequence(x, cut_mask=cut_mask)
    # Step 0 is cold-start (excluded) and step 1 is a cut (excluded) -> no flow aux loss
    assert rec.get_aux_losses(0) == {}


def test_all_skipped_window_and_uniform_span_deciles() -> None:
    # 1. All-skipped window returns detached carried y_prev without crashing
    torch.manual_seed(6)
    rec = recurrent_wrapper(scale=2, hidden_channels=16, gate_kernel_size=1).train()
    x0 = torch.randn(1, 1, 3, 64, 64)
    _, st0 = rec.forward_sequence(x0)
    st0 = st0.detach()

    x_held = x0.repeat(1, 3, 1, 1, 1)
    all_skip = torch.ones(1, 3, dtype=torch.bool)
    y_held, st1 = rec.forward_sequence(x_held, state=st0, skip_mask=all_skip)
    assert not y_held.requires_grad
    assert torch.equal(st1.h, st0.h)
    assert rec.get_aux_losses(0) == {}

    # 2. Uniform decile coverage with long_span_prob=0.2 (max/min decile ratio < 1.25)
    scenes = {
        f"s{i}": [(f"lq_{i}_{j}.png", f"hr_{i}_{j}.png") for j in range(100)]
        for i in range(10)
    }
    sampler = StatefulVideoBatchSampler(
        scenes=scenes,
        batch_size=4,
        window_len=6,
        accum_iters=1,
        reset_prob=0.1,
        cut_prob=0.05,
        held_skip_prob=0.0,
        long_span_prob=0.2,
        batches_per_epoch=500,
        seed=123,
        precompute_held_traces=False,
    )
    deciles = [0] * 10
    for batch in sampler:
        for spec in batch:
            for _sk, fidx in spec.steps:
                deciles[min(9, fidx // 10)] += 1
    assert max(deciles) / max(1, min(deciles)) < 1.25, f"Decile skew: {deciles}"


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


# Small configs of each backbone RVSR can wrap.
_BACKBONES = {
    "fdat_tiny": {
        "type": "fdat_tiny",
        "embed_dim": 32,
        "num_groups": 1,
        "depth_per_group": 1,
        "num_heads": 2,
        "unshuffle_mod": True,
    },
    "spanf3": {
        "type": "spanf3",
        "feature_channels": 32,
        "num_blocks": 2,
        "unshuffle_mod": True,
    },
    "spanf3_full": {
        "type": "spanf3",
        "feature_channels": 32,
        "num_blocks": 2,
        "unshuffle_mod": False,
    },
    "hat": {
        "type": "hat_s",
        "embed_dim": 48,
        "depths": [1],
        "num_heads": [2],
        "window_size": 8,
        "img_size": 32,
        "upsampler": "pixelshuffle",
    },
    "dat": {
        "type": "dat",
        "embed_dim": 48,
        "depth": [1],
        "num_heads": [2],
        "split_size": [4, 8],
        "img_size": 32,
        "expansion_factor": 2.0,
    },
    "flashrelay_tiny": {
        "type": "flashrelay_tiny",
        "dim": 64,
        "depths": [1, 1, 1],
        "synth_depth": 1,
        "exit_depth": 1,
        "far_heads": 1,
        "atd": False,
        "qk_gain": True,
    },
    "flashrelay": {"type": "flashrelay", "arch_version": 2, "qk_gain": True},
}


def _split_owners() -> dict[str, set[str]]:
    """Every registered arch name -> the classes (module.qualname) that implement the RVSR
    split among the network classes in its module (empty: no split)."""
    import sys

    from traiNNer.utils.registry import (
        ARCH_REGISTRY,
        SPANDREL_REGISTRY,
        TESTARCH_REGISTRY,
    )

    out: dict[str, set[str]] = {}
    for reg in (SPANDREL_REGISTRY, ARCH_REGISTRY, TESTARCH_REGISTRY):
        for name, fn in reg:
            owners: set[str] = set()
            for c in vars(sys.modules[fn.__module__]).values():
                if not (isinstance(c, type) and issubclass(c, torch.nn.Module)):
                    continue
                fns = [
                    getattr(c, a, None)
                    for a in ("extract_features", "forward_body", "forward_tail")
                ]
                if all(callable(f) for f in fns):
                    f0: Any = fns[0]
                    owners.add(f"{f0.__module__}.{f0.__qualname__.rsplit('.', 1)[0]}")
            out[name] = owners
    return out


def test_rvsr_backbones_list_matches_archs() -> None:
    """arch_info.RVSR_BACKBONES names exactly the archs with the RVSR split, and every
    class implementing it for them has a test config here."""
    from traiNNer.archs import build_network
    from traiNNer.archs.arch_info import RVSR_BACKBONES

    assert build_network  # importing traiNNer.archs registers every arch

    owners = _split_owners()
    assert not RVSR_BACKBONES - owners.keys(), "unknown names in RVSR_BACKBONES"
    missing = sorted(n for n, o in owners.items() if o and n not in RVSR_BACKBONES)
    extra = sorted(n for n in RVSR_BACKBONES if not owners[n])
    assert not missing, (
        f"archs with the RVSR split missing from RVSR_BACKBONES: {missing}"
    )
    assert not extra, f"RVSR_BACKBONES archs without the split: {extra}"
    tested = set().union(*(owners[str(c["type"])] for c in _BACKBONES.values()))
    untested = sorted(set().union(*(owners[n] for n in RVSR_BACKBONES)) - tested)
    assert not untested, f"RVSR backbone classes without a test config: {untested}"


def test_rvsr_refuses_backbone_without_split() -> None:
    with pytest.raises(TypeError, match=r"Supported: .*flashrelay"):
        recurrent_wrapper(backbone={"type": "span", "scale": 2})


@pytest.mark.parametrize("name", list(_BACKBONES))
def test_backbone_split_matches_forward(name: str) -> None:
    from traiNNer.archs import build_network

    torch.manual_seed(0)
    net: Any = build_network({**_BACKBONES[name], "scale": 2}).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        y = net(x)
        y_split = net.forward_tail(net.forward_body(net.extract_features(x)), x)
    assert torch.allclose(y, y_split, atol=1e-6), (
        f"{name}: max diff {(y - y_split).abs().max().item()}"
    )


@pytest.mark.parametrize("name", list(_BACKBONES))
def test_wrapper_steps_any_backbone(name: str) -> None:
    torch.manual_seed(0)
    rec = recurrent_wrapper(
        backbone=dict(_BACKBONES[name]), scale=2, hidden_channels=16
    ).eval()
    for p in (
        rec.parameters()
    ):  # the zero-initialised fusion and flow heads, so the state matters
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    x = torch.rand(1, 3, 3, 64, 64)
    with torch.no_grad():
        y = rec(x)
    assert y.shape == (1, 3, 3, 128, 128)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("alignment", ["flow", "dcn"])
def test_v2_step0_sisr_equivalence_and_state(alignment: str) -> None:
    from traiNNer.archs.rvsr_arch import recurrent_wrapper_v2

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
    rec = recurrent_wrapper_v2(scale=2, hidden_channels=16, alignment=alignment).eval()
    res = rec.load_state_dict(rec.map_state_dict(sisr.state_dict()), strict=False)
    assert not res.unexpected_keys
    x = torch.randn(1, 3, 3, 64, 64)
    with torch.no_grad():
        y = rec(x)
        y_sisr = torch.stack([sisr(x[:, t]) for t in range(3)], 1)
    # fuse_in is zero-initialised: every frame equals SISR until training
    assert torch.allclose(y, y_sisr, atol=1e-5), (y - y_sisr).abs().max().item()
    with torch.no_grad():
        _, state = rec.forward_sequence(torch.randn(1, 3, 3, 50, 70))
    # memory at LR resolution (padded 64x96), zero outside the 50x70 picture
    assert state.h.shape == (1, 16, 64, 96)
    assert (state.h[:, :, 50:] == 0).all() and (state.h[:, :, :, 70:] == 0).all()
    assert state.h.abs().max() > 0


@pytest.mark.parametrize("alignment", ["flow", "dcn"])
def test_v2_gradients_reach_memory_path(alignment: str) -> None:
    from traiNNer.archs.rvsr_arch import recurrent_wrapper_v2

    torch.manual_seed(1)
    rec = recurrent_wrapper_v2(scale=2, hidden_channels=16, alignment=alignment).train()
    torch.nn.init.normal_(rec.fuse_in.weight, std=1e-2)  # as after some training
    y = rec(torch.randn(2, 3, 3, 64, 64), use_checkpoint=True)
    y.mean().backward()
    names = ["reset_gate.weight", "state_cand.weight", "lr_embed.0.weight"]
    if alignment == "dcn":
        # the offset head is zero-initialised: only its last layer learns first
        names += ["dcn_weight", "dcn_offset.4.weight"]
    params = dict(rec.named_parameters())
    for n in names:
        g = params[n].grad
        assert g is not None and g.abs().sum() > 0, n


def _v3_pair(lookahead: int = 2) -> tuple[Any, Any]:
    from traiNNer.archs.rvsr_arch import (
        recurrent_wrapper_v2,
        recurrent_wrapper_v3,
    )

    torch.manual_seed(0)
    v2 = recurrent_wrapper_v2(scale=2, hidden_channels=16).eval()
    torch.nn.init.normal_(v2.fuse_in.weight, std=1e-2)  # as after some training
    v3 = recurrent_wrapper_v3(scale=2, hidden_channels=16, lookahead=lookahead).eval()
    res = v3.load_state_dict(v2.state_dict(), strict=False)
    assert not res.unexpected_keys
    assert all(k.startswith(("look_", "fuse_look")) for k in res.missing_keys)
    return v2, v3


def test_v3_is_v2_at_init() -> None:
    v2, v3 = _v3_pair()
    x = torch.randn(1, 6, 3, 64, 64)
    reset = torch.zeros(1, 6, dtype=torch.bool)
    reset[0, 3] = True
    with torch.no_grad():
        y2, s2 = v2.forward_sequence(x[:, :4], reset_mask=reset[:, :4])
        y3, s3 = v3.forward_sequence(x, reset_mask=reset, n_out=4)
    # the look-ahead fusion is zero-initialised: a v2 (arm C) checkpoint loads
    # into v3 and gives exactly v2's output
    assert y3.shape == (1, 4, 3, 128, 128)
    assert torch.allclose(y2, y3, atol=1e-5)
    assert torch.allclose(s2.h, s3.h, atol=1e-5)


def test_v3_lookahead_reach_and_scene_boundary() -> None:
    _, v3 = _v3_pair(lookahead=2)
    torch.nn.init.normal_(v3.fuse_look.weight, std=1e-2)  # as after some training
    x = torch.randn(1, 7, 3, 64, 64)

    def run(xx: torch.Tensor, reset: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            return v3.forward_sequence(xx, reset_mask=reset)[0]

    y = run(x)
    x5 = x.clone()
    x5[:, 5] += 1.0
    y5 = run(x5)
    # frame 5 is within reach of frames 3 and 4 (and later), not of 0..2
    assert torch.equal(y[:, :3], y5[:, :3])
    assert not torch.allclose(y[:, 3], y5[:, 3])
    # a reset at frame 4 (new scene): frames 0..3 never see frames 4.. ahead
    reset = torch.zeros(1, 7, dtype=torch.bool)
    reset[0, 0] = reset[0, 4] = True
    yr, yr5 = run(x, reset), run(x5, reset)
    assert torch.equal(yr[:, :4], yr5[:, :4])
    # ...while the new scene's first frame sees its next frames
    assert not torch.allclose(yr[:, 4], yr5[:, 4])


def test_v3_overlapping_windows_match_one_pass() -> None:
    _, v3 = _v3_pair(lookahead=2)
    torch.nn.init.normal_(v3.fuse_look.weight, std=1e-2)
    x = torch.randn(1, 10, 3, 64, 64)
    with torch.no_grad():
        y_all, _ = v3.forward_sequence(x)
        # stream in windows of 3 output frames plus 2 look-ahead frames
        outs, state, p = [], None, 0
        while p < 10:
            n = min(3, 10 - p)
            y, state = v3.forward_sequence(x[:, p : p + n + 2], state=state, n_out=n)
            outs.append(y)
            p += n
    assert torch.allclose(torch.cat(outs, 1), y_all, atol=1e-5)


def test_v3_gradients_reach_lookahead_branch() -> None:
    _, v3 = _v3_pair(lookahead=2)
    v3.train()
    torch.nn.init.normal_(v3.fuse_look.weight, std=1e-2)
    y = v3(torch.randn(2, 5, 3, 64, 64), use_checkpoint=True, n_out=3)
    assert y.shape[1] == 3
    y.mean().backward()
    params = dict(v3.named_parameters())
    for n in [
        "fuse_look.weight",
        "look_gate.weight",
        "look_cand.weight",
        "look_update.weight",
        "look_reset.weight",
        "look_embed.0.weight",
        "reset_gate.weight",
    ]:
        g = params[n].grad
        assert g is not None and g.abs().sum() > 0, n


def test_sampler_lookahead_windows_overlap() -> None:
    scenes = {
        f"scene_{i}": [(f"lq_{i}_{j}.png", f"hr_{i}_{j}.png") for j in range(40)]
        for i in range(3)
    }
    sampler = StatefulVideoBatchSampler(
        scenes=scenes,
        batch_size=2,
        window_len=5,
        reset_prob=0.3,
        cut_prob=0.3,
        batches_per_epoch=30,
        seed=3,
        precompute_held_traces=False,
        lookahead=2,
    )
    batches = list(sampler)
    for slot in range(2):
        wins = [b[slot] for b in batches]
        for w in wins:
            assert len(w.steps) == 7
        for a, b in itertools.pairwise(wins):
            # the next window starts where this one's output ends: its first
            # two frames are this window's look-ahead, flags and all
            for f in (
                "steps",
                "aug_seeds",
                "reset_steps",
                "cut_steps",
                "skip_steps",
                "seg_starts",
            ):
                assert getattr(a, f)[5:] == getattr(b, f)[:2], f
        # the output frames form one continuous stream
        stream = [s for w in wins for s in w.steps[:5]]
        resets = [r for w in wins for r in w.reset_steps[:5]]
        cuts = [c for w in wins for c in w.cut_steps[:5]]
        for i in range(1, len(stream)):
            if not (resets[i] or cuts[i]) and stream[i][0] == stream[i - 1][0]:
                assert stream[i][1] == stream[i - 1][1] + 1


def test_onnx_step_export_lr_memory(tmp_path: Path) -> None:
    from traiNNer.archs.rvsr_arch import rvsr

    rec = rvsr(scale=2, hidden_channels=16, lookahead=0).eval()
    out_path = export_recurrent_step_onnx(
        rec, tmp_path / "rvsr_step.onnx", height=64, width=64, fp16=False, opset=20
    )
    model_proto = onnx.load(str(out_path))
    onnx.checker.check_model(model_proto)
    h_prev = next(i for i in model_proto.graph.input if i.name == "h_prev")
    # the memory is at the full (padded) LR resolution
    dims = [d.dim_value for d in h_prev.type.tensor_type.shape.dim]
    assert dims[:2] == [1, 16]
    with pytest.raises(ValueError, match="look-ahead"):
        export_recurrent_step_onnx(
            rvsr(scale=2, hidden_channels=16).eval(), tmp_path / "x.onnx"
        )


def test_rvsr_fast_is_rvsr_defaults() -> None:
    from traiNNer.archs.rvsr_arch import rvsr, rvsr_fast

    torch.manual_seed(0)
    fast = rvsr_fast(scale=2).eval()
    torch.manual_seed(1)
    full = rvsr(scale=2).eval()
    full.load_state_dict(fast.state_dict(), strict=True)
    x = torch.rand(1, 5, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(fast(x, n_out=2), full(x, n_out=2))
    # the preset fixes the design: its options are not open
    with pytest.raises(TypeError):
        rvsr_fast(scale=2, lookahead=6)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("legacy", "options"),
    [
        (
            {"type": "recurrent_wrapper"},
            {
                "memory": "trunk",
                "hidden_channels": 32,
                "gate_kernel_size": 1,
                "lookahead": 0,
            },
        ),
        ({"type": "recurrent_wrapper_v2"}, {"lookahead": 0}),
        (
            {"type": "recurrent_wrapper_v2", "alignment": "dcn"},
            {"lookahead": 0, "alignment": "dcn"},
        ),
        ({"type": "recurrent_wrapper_v3", "lookahead": 6}, {"lookahead": 6}),
    ],
)
def test_pilot_checkpoints_load_into_rvsr(
    legacy: dict[str, Any], options: dict[str, Any]
) -> None:
    from traiNNer.archs import build_network

    old = build_network({**legacy, "scale": 2})
    new = build_network({"type": "rvsr", "scale": 2, **options})
    new.load_state_dict(old.state_dict(), strict=True)


def test_rvsr_rejects_dcn_without_lr_memory() -> None:
    from traiNNer.archs.rvsr_arch import rvsr

    with pytest.raises(ValueError, match="dcn"):
        rvsr(memory="trunk", alignment="dcn")


def test_fb_cues() -> None:
    from traiNNer.archs.rvsr_arch import fb_cues

    h, w = 8, 10
    fw = torch.zeros(1, 2, h, w)
    fw[:, 0] = 1.5  # sample 1.5 px to the right
    cues = fb_cues(fw, -fw)  # consistent reverse flow
    assert cues.shape == (1, 2, h, w)
    assert cues[:, 0].abs().max() < 1e-6
    assert cues[0, 1, :, : w - 2].sum() == 0  # inside the frame
    assert (cues[0, 1, :, w - 1] == 1).all()  # samples past the right edge
    # an inconsistent reverse flow: a 3 px round trip
    assert torch.allclose(
        fb_cues(fw, fw)[0, 0, :, : w - 2], torch.log1p(torch.tensor(3.0))
    )


def test_fb_cue_option() -> None:
    from traiNNer.archs.rvsr_arch import rvsr

    with pytest.raises(ValueError, match="fb_cue"):
        rvsr(memory="trunk", fb_cue=True)
    torch.manual_seed(0)
    rec = rvsr(scale=2, hidden_channels=16, lookahead=2, fb_cue=True).train()
    assert rec.reset_gate.in_channels == 16 + 5 + 16
    x = torch.rand(2, 5, 3, 32, 32)
    reset = torch.zeros(2, 5, dtype=torch.bool)
    reset[1, 2] = True
    y, _ = rec.forward_sequence(x, reset_mask=reset, n_out=3)
    assert y.shape == (2, 3, 3, 64, 64)
    y.mean().backward()
    assert rec.reset_gate.weight.grad is not None
    # starts as exact SISR like every other design
    rec.eval()
    with torch.no_grad():
        y, _ = rec.forward_sequence(x, reset_mask=reset, n_out=3)
        sisr = torch.stack([rec.backbone(x[:, t]) for t in range(3)], 1)
    assert torch.allclose(y, sisr, atol=1e-5), (y - sisr).abs().max().item()


def test_trunk_memory_with_lookahead() -> None:
    from traiNNer.archs.rvsr_arch import rvsr

    torch.manual_seed(0)
    rec = rvsr(scale=2, memory="trunk", hidden_channels=16, lookahead=2).train()
    for name in ("fuse_in", "fuse_look"):
        torch.nn.init.normal_(getattr(rec, name).weight, std=1e-2)
    y = rec(torch.randn(1, 5, 3, 64, 64), n_out=3)
    assert y.shape == (1, 3, 3, 128, 128)
    y.mean().backward()
    for n, p in rec.named_parameters():
        if n.startswith(("look_", "fuse_look", "fuse_in", "reset_gate")):
            assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_rvsr_lookahead_from_config() -> None:
    from traiNNer.archs.rvsr_arch import rvsr_lookahead

    assert rvsr_lookahead(None) == 0
    assert rvsr_lookahead({"type": "fdat_tiny"}) == 0
    assert rvsr_lookahead({"type": "rvsr"}) == 3
    assert rvsr_lookahead({"type": "rvsr", "lookahead": 0}) == 0
    assert rvsr_lookahead({"type": "rvsr_fast"}) == 3
    assert rvsr_lookahead({"type": "recurrent_wrapper_v2"}) == 0
    assert rvsr_lookahead({"type": "recurrent_wrapper_v3", "lookahead": 6}) == 6


def test_dense_flow_loss() -> None:
    from traiNNer.archs.rvsr_arch import dense_flow_loss

    target = torch.zeros(2, 3, 8, 8)
    target[:, 0] = 1.5
    target[:, 2] = 1.0
    target[1, 2, :, :4] = 0.0  # left half invalid
    flow = torch.zeros(2, 2, 8, 8)
    flow[:, 0] = 1.5
    assert dense_flow_loss(flow, target).item() < 1e-2
    flow[1, 0, :, :4] = 9.0  # wrong only where invalid
    assert dense_flow_loss(flow, target).item() < 1e-2
    flow[0, 0] = 0.0
    assert abs(dense_flow_loss(flow, target).item() - 1.5 * 64 / 96) < 1e-2


def test_layer_flow_supervises_flow_net() -> None:
    from traiNNer.archs.rvsr_arch import rvsr

    torch.manual_seed(0)
    rec = rvsr(scale=2, hidden_channels=16, lookahead=0, flow_sup_weight=0.1).train()
    x = torch.rand(2, 4, 3, 32, 32)
    lf = torch.zeros(2, 4, 3, 32, 32)
    lf[:, 1:, 0] = 1.0
    lf[0, 1:, 2] = 1.0  # stream 0 has a known layer flow, stream 1 none
    _y, _ = rec.forward_sequence(x, layer_flow=lf)
    assert rec.flow_sup_loss is not None and rec.flow_sup_loss.item() > 0
    rec.flow_sup_loss.backward()
    grads = [p.grad for p in rec.flow_net.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)
    # no known pixels anywhere: no supervision
    rec.zero_grad()
    lf[:, :, 2] = 0
    rec.forward_sequence(x, layer_flow=lf)
    assert rec.flow_sup_loss is None


def test_flashrelay_tiny_rvsr_fuse_all() -> None:
    """FR tiny's `rvsr_fuse_all` is the plain FR tiny RVSR at init (zero-initialised convs),
    learns (gradients reach both new convs once the memory contributes), and moves the output."""
    torch.manual_seed(0)
    cfg = dict(_BACKBONES["flashrelay_tiny"])
    plain = recurrent_wrapper(backbone=cfg, scale=2, hidden_channels=16).train()
    for (
        p
    ) in plain.parameters():  # the zero-initialised fusion, so the memory contributes
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    fuse = recurrent_wrapper(
        backbone={**cfg, "rvsr_fuse_all": True}, scale=2, hidden_channels=16
    ).train()
    res = fuse.load_state_dict(plain.state_dict(), strict=False)
    new = {"backbone.rvsr_full.weight", "backbone.rvsr_full.bias"}
    new |= {"backbone.rvsr_side.weight", "backbone.rvsr_side.bias"}
    assert set(res.missing_keys) == new and not res.unexpected_keys
    x = torch.rand(1, 3, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(fuse(x), plain(x), atol=1e-6)
    fuse(x).mean().backward()
    bb = fuse.backbone
    for m in (bb.rvsr_full, bb.rvsr_side):
        assert m.weight.grad is not None and m.weight.grad.abs().sum() > 0
    with torch.no_grad():
        torch.nn.init.normal_(bb.rvsr_full.weight, std=0.02)
        torch.nn.init.normal_(bb.rvsr_side.weight, std=0.02)
        assert (fuse(x) - plain(x)).abs().max() > 1e-4


def test_flashrelay_tiny_rvsr_early() -> None:
    """FR tiny's `rvsr_early` adds the aligned memory to the stem input: the plain model's
    weights load with only the new conv missing, its output matches the plain model when that
    conv is zeroed, the memory moves the output once it isn't, and gradients reach the conv."""
    torch.manual_seed(0)
    cfg = dict(_BACKBONES["flashrelay_tiny"])
    plain = rvsr(backbone=cfg, scale=2, hidden_channels=16).train()
    for (
        p
    ) in plain.parameters():  # the zero-initialised fusion, so the memory contributes
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    early = rvsr(
        backbone={**cfg, "rvsr_early": 16}, scale=2, hidden_channels=16
    ).train()
    res = early.load_state_dict(plain.state_dict(), strict=False)
    new = {"backbone.rvsr_early_in.weight", "backbone.rvsr_early_in.bias"}
    assert set(res.missing_keys) == new and not res.unexpected_keys
    conv = early.backbone.rvsr_early_in
    x = torch.rand(1, 3, 3, 64, 64)
    with torch.no_grad():
        w = conv.weight.clone()
        conv.weight.zero_()
        assert torch.allclose(early(x), plain(x), atol=1e-6)
        conv.weight.copy_(w)
        assert (early(x) - plain(x)).abs().max() > 1e-4
    early(x).mean().backward()
    assert conv.weight.grad is not None and conv.weight.grad.abs().sum() > 0


def test_rvsr_early_needs_matching_hidden() -> None:
    cfg = dict(_BACKBONES["flashrelay_tiny"])
    with pytest.raises(ValueError, match="rvsr_early"):
        rvsr(backbone={**cfg, "rvsr_early": 8}, scale=2, hidden_channels=16)


def test_rvsr_memory_norm() -> None:
    """`memory_norm` RMS-normalises the deep features entering the memory update: the state
    candidate's input is unit scale per pixel whatever the backbone's scale, and it trains."""
    torch.manual_seed(0)
    cfg = dict(_BACKBONES["flashrelay_tiny"])
    net = rvsr(backbone=cfg, scale=2, hidden_channels=16, memory_norm=True).train()
    for p in net.parameters():  # the zero-initialised fusion, so the memory contributes
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.02)
    seen: list[Tensor] = []
    net.state_cand.register_forward_hook(lambda m, i, o: seen.append(i[0]))
    x = torch.rand(1, 3, 3, 64, 64)
    net(x).mean().backward()
    deep = seen[0][:, : seen[0].shape[1] - 16]
    rms = deep.square().mean(dim=1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)
    assert net.state_cand.weight.grad is not None
    assert net.state_cand.weight.grad.abs().sum() > 0
