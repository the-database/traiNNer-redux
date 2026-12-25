"""FlashRelay's fused training kernels against plain PyTorch, both compared with fp32."""

import pytest
import torch
from traiNNer.archs import flashrelay_arch
from traiNNer.archs.flashrelay_arch import FlashRelay


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("size", [(64, 64), (128, 128), (50, 41)])
@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("phase_lock", [False, True])
def test_fused_kernels_match_plain_pytorch(
    size: tuple[int, int], check: bool, phase_lock: bool
) -> None:
    torch.manual_seed(0)
    model = FlashRelay(use_check=check, phase_lock=phase_lock).cuda().train()
    if not model._cuda_accel_ready:  # noqa: SLF001
        pytest.skip("the fused kernels aren't built")
    assert flashrelay_arch._CUDA_ACCEL is not None  # noqa: SLF001
    with (
        torch.no_grad()
    ):  # the output layers start at zero, which would hide the body's gradients
        for p in model.parameters():
            p.add_(torch.randn_like(p), alpha=0.01)
    x = torch.rand(1, 3, *size, device="cuda")
    target = torch.rand(1, 3, size[0] * 2, size[1] * 2, device="cuda")

    def run(amp: bool, fused: bool) -> tuple[torch.Tensor, torch.Tensor]:
        model._cuda_accel_ready = fused  # noqa: SLF001
        model.zero_grad()
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = model(x)
        (out.float() - target).square().mean().backward()
        grads = [p.grad.flatten() for p in model.parameters() if p.grad is not None]
        assert len(grads) == len(list(model.parameters()))
        return out.detach().float(), torch.cat(grads)

    exact, fused, plain = run(False, False), run(True, True), run(True, False)
    for e, f, p in zip(exact, fused, plain, strict=True):
        assert f.shape == e.shape
        assert (f - e).norm() <= 1.5 * (p - e).norm() + 1e-3 * e.norm()


def _noisy(phase_lock: bool) -> FlashRelay:
    torch.manual_seed(0)
    model = FlashRelay(phase_lock=phase_lock).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p), alpha=0.05)
    return model


@torch.inference_mode()
def test_phase_lock_keeps_flat_features_flat() -> None:
    def spread(model: FlashRelay) -> list[float]:
        flat = torch.randn(1, 1, 1, 128).expand(1, 8, 8, 128)
        head = model.phase_head
        lifts = [
            torch.pixel_shuffle(m(flat).permute(0, 3, 1, 2), 2)
            for m in (model.side_unpack, model.priv_proj)
        ]
        lifts.append(
            torch.pixel_shuffle(model.tail_unpack(flat.permute(0, 3, 1, 2)), 2)
        )
        lifts.append(head.tap_origin0(flat))
        t, prime, p, full = (
            torch.randn(1, c, 1, 1).expand(1, c, 16, 16) for c in (32, 32, 16, 16)
        )
        # in_conv and the gate pad with zeros, so only the inside is flat there
        lifts.append(
            torch.pixel_shuffle(model.predict_y(t, prime, p, full), 2)[..., 8:-8, 8:-8]
        )
        return [float(y.std((-2, -1)).max()) for y in lifts]

    assert max(spread(_noisy(True))) < 1e-5
    assert min(spread(_noisy(False))) > 1e-3


@torch.inference_mode()
@pytest.mark.parametrize("phase_lock", [False, True])
def test_export_matches(phase_lock: bool) -> None:
    model = _noisy(phase_lock)
    x = torch.rand(1, 3, 40, 44)
    assert (model.prepare_for_export()(x) - model(x)).abs().max() < 1e-3
