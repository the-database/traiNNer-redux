import copy

import pytest
import torch
from traiNNer.archs import flashrelayfull_arch
from traiNNer.archs.flashrelayfull_arch import FlashRelayFull


@pytest.mark.parametrize(("dim", "depth"), [(128, 1), (192, 2)])
def test_prepare_for_export_keeps_the_output(dim: int, depth: int) -> None:
    torch.manual_seed(0)
    model = FlashRelayFull(scale=2, dim=dim, depth=depth).eval()
    with torch.inference_mode():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
        x = torch.rand(1, 3, 34, 41)
        expected = model(x)
        folded = copy.deepcopy(model).prepare_for_export()
        assert expected.shape == (1, 3, 68, 82)
        torch.testing.assert_close(folded(x), expected, atol=1e-4, rtol=1e-4)
    with pytest.raises(RuntimeError, match="raw weights"):
        folded.train()


def test_checkpointing_keeps_the_gradients() -> None:
    torch.manual_seed(0)
    model = FlashRelayFull(scale=2, dim=128).train()
    x = torch.rand(1, 3, 32, 32)
    grads = []
    for check in (False, True):
        model.use_check = check
        model.zero_grad()
        model(x).square().mean().backward()
        grads.append(
            torch.cat(
                [p.grad.flatten() for p in model.parameters() if p.grad is not None]
            )
        )
    torch.testing.assert_close(grads[1], grads[0], atol=1e-5, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dim", [128, 192])
@pytest.mark.parametrize("size", [(64, 64), (50, 41)])
@pytest.mark.parametrize("check", [False, True])
def test_fused_kernels_match_plain_pytorch(
    monkeypatch: pytest.MonkeyPatch, dim: int, size: tuple[int, int], check: bool
) -> None:
    accel = flashrelayfull_arch._accel  # noqa: SLF001
    if accel is None or not accel.is_available():
        pytest.skip("the fused kernels aren't built")
    torch.manual_seed(0)
    model = FlashRelayFull(scale=2, dim=dim, use_check=check).cuda().train()
    x = torch.rand(1, 3, *size, device="cuda")
    target = torch.rand(1, 3, size[0] * 2, size[1] * 2, device="cuda")

    def run(amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
        model.zero_grad()
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            out = model(x)
        (out.float() - target).square().mean().backward()
        grads = [p.grad.flatten() for p in model.parameters() if p.grad is not None]
        return out.detach().float(), torch.cat(grads)

    exact = run(amp=False)  # fp32 always runs on plain PyTorch
    fused = run(amp=True)
    monkeypatch.setattr(flashrelayfull_arch, "_fused", lambda x, training: None)
    plain = run(amp=True)
    for e, f, p in zip(exact, fused, plain, strict=True):
        assert f.shape == e.shape
        assert (f - e).norm() <= 1.5 * (p - e).norm() + 1e-3 * e.norm()
