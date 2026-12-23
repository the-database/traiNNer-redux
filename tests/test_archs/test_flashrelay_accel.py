"""FlashRelay's CUDA bf16 training path (the accel ops), for full FlashRelay and FlashRelay tiny."""

from typing import Any

import pytest
import torch
from traiNNer.archs.flashrelay_arch import flashrelay
from traiNNer.archs.flashrelay_tiny_arch import flashrelay_tiny
from traiNNer.ops.flashrelay_accel import _packed_sdpa, is_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_available()),
    reason="needs CUDA and the FlashRelay extension",
)


def _train_step(model: torch.nn.Module) -> None:
    model.cuda().train()
    x = torch.rand(2, 3, 128, 128, device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        y = model(x)
    y.float().mean().backward()
    assert torch.isfinite(y).all()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("arch_version", [1, 2, 3, 4])
def test_flashrelay_bf16_train_step(arch_version: int) -> None:
    torch.manual_seed(0)
    _train_step(flashrelay(scale=2, arch_version=arch_version))


def test_flashrelay_tiny_bf16_train_step() -> None:
    """FR tiny's far windows go through the full model's `_packed_sdpa` with a bare scale."""
    torch.manual_seed(0)
    _train_step(
        flashrelay_tiny(
            scale=2,
            dim=64,
            depths=[4, 4, 4],
            synth_depth=3,
            exit_depth=2,
            far_heads=1,
            atd=False,
            v2_ablate=["spectral", "ln", "wn"],
            qk_gain=True,
        )
    )


def test_packed_sdpa_centring_keeps_forward() -> None:
    """Centring K and V in training (a block) matches the plain attention (a bare scale)."""

    class Blk:
        scale = 32**-0.5
        training = True

    q, k, v = (torch.randn(2, 4, 1024, 32, device="cuda") for _ in range(3))
    k, v = k + 3.0, v - 2.0  # a shared offset, which the centring removes
    torch.testing.assert_close(
        _packed_sdpa(q, k, v, Blk()),
        _packed_sdpa(q, k, v, Blk.scale),
        rtol=1e-4,
        atol=1e-4,
    )


def test_flashrelay_v3_loads_and_folds() -> None:
    """v3 checkpoints rebuild a config-built model as v3, and folding keeps the output."""
    import copy

    from traiNNer.archs.flashrelay_arch import FlashRelay, flashrelay

    torch.manual_seed(0)
    m = flashrelay(scale=2, arch_version=3).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        y = m(x)
        cfg = flashrelay(scale=2)
        cfg.load_state_dict(cfg.map_state_dict(m.state_dict()))
        assert cfg.arch_version == 3
        torch.testing.assert_close(cfg.eval()(x), y, rtol=0, atol=0)
        folded = copy.deepcopy(m).fold_for_export().fold_weight_norms()
        torch.testing.assert_close(
            FlashRelay.from_state_dict(folded.state_dict()).eval()(x), y, rtol=0, atol=0
        )


def test_flashrelay_v4_warm_starts_from_v3() -> None:
    """A locked v4 model loads v3 weights, saves as v4, and its two-origin exit tower changes the output."""
    from traiNNer.archs.flashrelay_arch import FlashRelay, flashrelay

    torch.manual_seed(0)
    v3 = flashrelay(scale=2, arch_version=3).eval()
    with torch.no_grad():
        for p in v3.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    x = torch.rand(1, 3, 64, 64)
    v4 = flashrelay(scale=2, arch_version=4)
    v4.load_state_dict(v4.map_state_dict(v3.state_dict()))
    assert v4.arch_version == 4 and v4.dual_tower
    sd = v4.state_dict()
    assert sd["_flashrelay_schema"].tolist() == [4, 0, 0]
    with torch.no_grad():
        y4 = v4.eval()(x)
        assert not torch.allclose(y4, v3(x))
        cfg = flashrelay(scale=2)
        cfg.load_state_dict(cfg.map_state_dict(sd))
        assert cfg.arch_version == 4
        torch.testing.assert_close(cfg.eval()(x), y4, rtol=0, atol=0)
        torch.testing.assert_close(
            FlashRelay.from_state_dict(sd).eval()(x), y4, rtol=0, atol=0
        )


@pytest.mark.parametrize("arch_version", [2, 3])
def test_flashrelay_head_zero_sum_has_no_fixed_subpixel_pattern(
    arch_version: int,
) -> None:
    """With head_zero_sum, a constant head input gives the same value on all four sub-pixels (no grid)."""
    torch.manual_seed(0)
    m = flashrelay(scale=2, arch_version=arch_version, head_zero_sum=True).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        head = m.phase_head
        x = torch.ones(1, head.in_conv.in_channels, 12, 12)
        out = head(x[:, :32], x[:, 32:48], x[:, 48:])[..., 3:-3, 3:-3].reshape(
            1, 3, 4, 6, 6
        )
        torch.testing.assert_close(
            out - out.mean(2, keepdim=True), torch.zeros_like(out), rtol=0, atol=1e-5
        )
        m.phase_head.zero_sum = False
        out = head(x[:, :32], x[:, 32:48], x[:, 48:])[..., 3:-3, 3:-3].reshape(
            1, 3, 4, 6, 6
        )
        assert (out - out.mean(2, keepdim=True)).abs().max() > 1e-3


def test_flashrelay_tail_zero_sum_has_no_fixed_subpixel_pattern() -> None:
    """With tail_zero_sum, a constant tail input gives the same value on all four sub-pixels; the block mean
    still follows the input."""
    torch.manual_seed(0)
    m = flashrelay(scale=2, arch_version=3, tail_zero_sum=True).eval()
    with torch.no_grad():
        m.tail_last.weight.normal_(0, 0.05)
        m.tail_last.bias.normal_(0, 0.05)
        x = torch.ones(1, 32, 12, 12)
        out = m.tail_out(x)[..., 3:-3, 3:-3].reshape(1, 3, 4, 6, 6)
        torch.testing.assert_close(
            out - out.mean(2, keepdim=True), torch.zeros_like(out), rtol=0, atol=1e-5
        )
        ref = m.tail_last(x)[..., 3:-3, 3:-3].reshape(1, 3, 4, 6, 6)
        torch.testing.assert_close(out.mean(2), ref.mean(2), rtol=0, atol=1e-5)
        m.tail_zero_sum = False
        out = m.tail_out(x)[..., 3:-3, 3:-3].reshape(1, 3, 4, 6, 6)
        assert (out - out.mean(2, keepdim=True)).abs().max() > 1e-3


def test_flashrelay_pu_zero_sum_highpass() -> None:
    """The PU2 unpack high-pass turns a constant per-position pattern into flat 2x2 blocks and keeps the
    block mean."""
    from torch.nn import functional
    from traiNNer.archs.flashrelay_arch import _pu_detail_highpass

    torch.manual_seed(0)
    x = torch.randn(1, 8, 1, 1).expand(1, 8, 9, 9).contiguous()
    y = functional.pixel_shuffle(_pu_detail_highpass(x), 2)[..., 6:-6, 6:-6].reshape(
        1, 2, 3, 2, 3, 2
    )
    ref = functional.pixel_shuffle(x, 2)[..., 6:-6, 6:-6].reshape(1, 2, 3, 2, 3, 2)
    blk = y.mean((3, 5), keepdim=True)
    torch.testing.assert_close(y, blk.expand_as(y), rtol=0, atol=1e-6)
    torch.testing.assert_close(blk, ref.mean((3, 5), keepdim=True), rtol=0, atol=1e-6)
    m = flashrelay(
        scale=2,
        arch_version=3,
        head_zero_sum=True,
        tail_zero_sum=True,
        pu_zero_sum=True,
    ).eval()
    with torch.no_grad():
        assert m(torch.rand(1, 3, 32, 32)).shape == (1, 3, 64, 64)


def test_flashrelay_tiny_grid_fix_has_no_fixed_subpixel_pattern() -> None:
    """FR tiny's grid_fix: a constant tail/head input gives the same value on all four sub-pixels."""
    torch.manual_seed(0)
    m = flashrelay_tiny(scale=2, grid_fix=True).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        x = torch.ones(1, m.tail_last.in_channels, 12, 12)
        out = m.tail_out(x)[..., 3:-3, 3:-3].reshape(1, 3, 4, 6, 6)
        torch.testing.assert_close(
            out - out.mean(2, keepdim=True), torch.zeros_like(out), rtol=0, atol=1e-5
        )
        head = m.phase_head
        xh = torch.ones(1, head.in_conv.in_channels, 12, 12)
        c = m.tail_last.in_channels
        out = head(xh[:, :c], xh[:, c : c + 16], xh[:, c + 16 :])[
            ..., 3:-3, 3:-3
        ].reshape(1, 3, 4, 6, 6)
        torch.testing.assert_close(
            out - out.mean(2, keepdim=True), torch.zeros_like(out), rtol=0, atol=1e-5
        )
        assert m(torch.rand(1, 3, 32, 32)).shape == (1, 3, 64, 64)


@pytest.mark.parametrize(("arch_version", "tent"), [(2, False), (3, False), (3, True)])
def test_flashrelay_grid_fix_has_no_fixed_subpixel_pattern(
    arch_version: int, tent: bool
) -> None:
    """grid_fix: a constant input to the head or the tail conv gives the same value on all four sub-pixels,
    and a non-constant one still gets per-sub-pixel detail."""
    torch.manual_seed(0)
    m = flashrelay(
        scale=2,
        arch_version=arch_version,
        grid_fix=7,
        grid_fix_pu=3,
        grid_fix_tent=tent,
    ).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        head = m.phase_head
        x = torch.ones(1, head.in_conv.in_channels, 40, 40)
        for raw in (m.tail_out(x[:, :32]), head(x[:, :32], x[:, 32:48], x[:, 48:])):
            out = raw[..., 14:-14, 14:-14].reshape(1, 3, 4, 12, 12)
            torch.testing.assert_close(
                out - out.mean(2, keepdim=True),
                torch.zeros_like(out),
                rtol=0,
                atol=1e-5,
            )
        out = m.tail_out(torch.randn(1, 32, 12, 12)).reshape(1, 3, 4, 12, 12)
        assert (out - out.mean(2, keepdim=True)).abs().max() > 1e-3
        assert m(torch.rand(1, 3, 32, 32)).shape == (1, 3, 64, 64)


def test_flashrelay_grid_fix_out_removes_every_fixed_pattern() -> None:
    """grid_fix_out: any period-4 pattern in the residual is removed; other content keeps its detail."""
    m = flashrelay(scale=2, arch_version=3, grid_fix_out=7).eval()
    r = torch.randn(1, 3, 4, 4).repeat(1, 1, 16, 16)
    out = m.out_hp(r)
    torch.testing.assert_close(
        out, r.mean((2, 3), keepdim=True).expand_as(r), rtol=0, atol=1e-5
    )
    r = torch.randn(1, 3, 62, 66)
    out = m.out_hp(r)
    assert out.shape == r.shape
    assert out.std() > 0.9 * r.std()
    with torch.no_grad():
        assert m(torch.rand(1, 3, 33, 31)).shape == (1, 3, 66, 62)


def test_flashrelay_chan_attn_loads_v3_weights_unchanged_and_sees_the_whole_image() -> (
    None
):
    torch.manual_seed(0)
    base = flashrelay(scale=2, arch_version=3).eval()
    with torch.no_grad():
        for p in base.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    m = flashrelay(scale=2, arch_version=3, chan_attn=True).eval()
    assert m.map_state_dict(base.state_dict()).keys() == m.state_dict().keys()
    m.load_state_dict(base.state_dict(), strict=True)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(m(x), base(x), rtol=0, atol=0)
        ca = m.chan_attn[0]
        ca.proj.weight.normal_()
        t = torch.randn(1, 8, 8, 128)
        far = t.clone()
        far[:, 7, 7] += 5 * torch.randn(128)
        assert (ca(far)[:, 0, 0] - ca(t)[:, 0, 0]).abs().max() > 1e-4


def test_flashrelay_chan_blocks_load_v3_weights_unchanged_and_train() -> None:
    torch.manual_seed(0)
    base = flashrelay(scale=2, arch_version=3).eval()
    with torch.no_grad():
        for p in base.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    m = flashrelay(scale=2, arch_version=3, chan_blocks=2).eval()
    assert [list(g.chan) for g in m.groups] == [
        [str(len(g.blocks) // 2 - 1), str(len(g.blocks) - 1)] for g in m.groups
    ]
    m.load_state_dict(base.state_dict(), strict=True)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(m(x), base(x), rtol=0, atol=0)
    cb = m.groups[0].chan["2"]
    with torch.no_grad():
        for g in (cb.gate1, cb.gate2):
            g.fill_(0.05)
    m(x).square().mean().backward()
    for n, p in cb.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_flashrelay_chan_gate_init_is_for_training_from_scratch() -> None:
    m = flashrelay(scale=2, arch_version=3, chan_blocks=1, chan_gate_init=1.0)
    m.load_state_dict(m.state_dict(), strict=True)
    with pytest.raises(ValueError, match="from scratch"):
        m.load_state_dict(flashrelay(scale=2, arch_version=3).state_dict())


_SWAP = [[0, 1, 2, 3], [0, 1, 2], [2, 3, 4, 5], [0, 1, 2], [3, 4, 5, 6]]


def _swapped(**kw: Any) -> Any:
    return flashrelay(
        scale=2,
        arch_version=3,
        chan_blocks=2,
        chan_gate_init=1.0,
        trunk_keep=_SWAP,
        **kw,
    )


def test_flashrelay_trunk_keep_swaps_blocks_for_channel_blocks() -> None:
    full = flashrelay(scale=2, arch_version=3)
    every = flashrelay(
        scale=2, arch_version=3, trunk_keep=[range(len(g.blocks)) for g in full.groups]
    )
    every.load_state_dict(full.state_dict(), strict=True)
    m = _swapped()
    assert [len(g.blocks) for g in m.groups] == [4, 3, 4, 3, 4]
    assert [list(g.chan) for g in m.groups] == [
        ["1", "3"],
        ["0", "2"],
        ["1", "3"],
        ["0", "2"],
        ["1", "3"],
    ]
    assert [g.iet_roles for g in m.groups] == [
        {},
        {},
        {0: "seed", 1: "reuse", 3: "explore"},
        {},
        {1: "seed", 3: "explore"},
    ]
    assert m.groups[1].blocks[2].smooth_q_gate is not None
    for new, old in enumerate(_SWAP[4]):
        a, b = m.groups[4].blocks[new], full.groups[4].blocks[old]
        assert (a.n_near, a.near_shift, a.far_shift) == (
            b.n_near,
            b.near_shift,
            b.far_shift,
        )
    m.load_state_dict(_swapped().state_dict(), strict=True)
    for bad in (
        [[0, 1, 2]],
        [[0, 1], *_SWAP[1:]],
        [*_SWAP[:2], [3, 4, 5], *_SWAP[3:]],
        [[0, 2, 1], *_SWAP[1:]],
    ):
        with pytest.raises(ValueError, match="trunk_keep"):
            flashrelay(scale=2, arch_version=3, trunk_keep=bad)


def test_flashrelay_base_blur_keeps_gradients_and_drops_noise() -> None:
    torch.manual_seed(0)
    m = flashrelay(scale=2, arch_version=3, base_blur=3.0)
    plain = flashrelay(scale=2, arch_version=3)
    ramp = torch.linspace(0.2, 0.8, 64).expand(1, 3, 64, 64).contiguous()
    a, b = m.output_base(ramp), plain.output_base(ramp)
    torch.testing.assert_close(a[..., 24:-24], b[..., 24:-24], rtol=0, atol=1e-5)
    noise = 0.1 * torch.randn(1, 3, 64, 64)
    assert m.output_base(noise).std() < 0.15 * plain.output_base(noise).std()
    with torch.no_grad():  # the initial network adds nothing
        torch.testing.assert_close(m.eval()(ramp), a, rtol=0, atol=1e-6)


def test_flashrelay_restore_branch_has_no_fixed_pattern_and_any_size() -> None:
    from traiNNer.archs.flashrelay_arch import RestoreUNet

    torch.manual_seed(0)
    net = RestoreUNet(128, [1, 2, 1])
    flat = torch.randn(1, 1, 1, 128).expand(1, 64, 64, 128)
    with torch.no_grad():
        y = (net(flat) - flat)[:, 24:-24, 24:-24]
        torch.testing.assert_close(y, y[:, :1, :1].expand_as(y), rtol=0, atol=1e-5)
        assert y.abs().mean() > 1e-3  # the branch is open from the start
        m = _swapped(restore_blocks=[1, 2, 1]).eval()
        assert m(torch.rand(1, 3, 70, 90)).shape == (1, 3, 140, 180)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("extra", [{"base_blur": 3.0}, {"restore_blocks": [1, 2, 1]}])
def test_flashrelay_trunk_keep_accel_matches_the_reference(
    extra: dict[str, Any],
) -> None:
    from traiNNer.ops import flashrelay_accel as accel

    if not accel.ensure_loaded(allow_jit=False):
        pytest.skip("FlashRelay CUDA kernels not built")
    torch.manual_seed(0)
    m = _swapped(grid_fix=15, grid_fix_pu=7, **extra).cuda().train()
    with torch.no_grad():  # the initial network outputs plain bicubic
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    x = torch.rand(2, 3, 128, 128, device="cuda")
    res = []
    for ready, amp in ((False, False), (False, True), (True, True)):
        m._cuda_accel_ready = ready  # noqa: SLF001
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            y = m(x)
        (y.float() - 0.5).square().mean().backward()
        res.append(
            (
                y.detach().float(),
                torch.cat(
                    [
                        p.grad.float().flatten()
                        for p in m.parameters()
                        if p.grad is not None
                    ]
                ),
            )
        )
    (y0, g0), (y1, g1), (y2, g2) = res
    assert g0.numel() == g1.numel() == g2.numel()
    assert (y2 - y0).norm() <= 1.5 * (y1 - y0).norm() + 1e-3 * y0.norm()
    assert (g2 - g0).norm() <= 1.5 * (g1 - g0).norm() + 1e-2 * g0.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flashrelay_fused_channel_block_matches_the_module() -> None:
    from traiNNer.archs.flashrelay_arch import ChannelBlock
    from traiNNer.ops import flashrelay_accel as accel

    if not accel.ensure_loaded(allow_jit=False):
        pytest.skip("FlashRelay CUDA kernels not built")
    torch.manual_seed(0)
    cb = ChannelBlock(128, gate_init=1.0).cuda()
    x = torch.randn(2, 24, 32, 128, device="cuda")
    w = torch.randn_like(x)
    res = []
    for fused in (None, False, True):  # FP32 reference, bf16 module, bf16 fused
        cb.zero_grad(set_to_none=True)
        z = (x if fused is None else x.bfloat16()).requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=fused is not None):
            y = accel._fast_channel_block(cb, z) if fused else cb(z)  # noqa: SLF001
        (y.float() * w).sum().backward()
        assert z.grad is not None
        grads = [p.grad.float() for p in cb.parameters() if p.grad is not None]
        assert len(grads) == len(list(cb.parameters()))
        res.append([y.detach().float(), z.grad.float(), *grads])
        x = x.detach()
    ref, module, fast = res
    for r, a, b in zip(ref, module, fast, strict=True):
        base = (a - r).norm() / r.norm()
        assert (b - r).norm() / r.norm() <= 1.5 * base + 5e-3
