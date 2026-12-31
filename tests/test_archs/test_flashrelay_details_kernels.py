"""FlashRelay details on the fused training kernels against plain PyTorch, both compared with fp32."""

from collections.abc import Callable

import pytest
import torch
from torch import nn
from traiNNer.archs.flashrelay_details_arch import (
    flashrelay_denoise_w8,
    flashrelay_details,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("size", [(64, 64), (128, 128), (50, 41)])
@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("arch", [flashrelay_details, flashrelay_denoise_w8])
def test_fused_kernels_match_plain_pytorch(
    arch: Callable[..., nn.Module], size: tuple[int, int], check: bool
) -> None:
    torch.manual_seed(0)
    model = arch(use_check=check).cuda().train()
    if not model._cuda_accel_ready:  # noqa: SLF001
        pytest.skip("the fused kernels aren't built")
    with torch.no_grad():
        # the output layers start at zero, which would hide the body's gradients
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
