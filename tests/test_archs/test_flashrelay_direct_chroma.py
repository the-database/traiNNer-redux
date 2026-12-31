"""FlashRelay's optional direct colour residual."""

import copy

import torch
from torch import Tensor
from traiNNer.archs.flashrelay_arch import FlashRelay


def _luma(x: Tensor) -> Tensor:
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def test_direct_chroma_starts_neutral_and_keeps_luma() -> None:
    torch.manual_seed(0)
    old = FlashRelay().eval()
    new = FlashRelay(direct_chroma=True).eval()
    extra = {k: v for k, v in new.state_dict().items() if k not in old.state_dict()}
    assert sorted(extra) == ["finish.tint.bias", "finish.tint.coeff"]
    new.load_state_dict({**old.state_dict(), **extra})
    x = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        base = old(x)
        torch.testing.assert_close(new(x), base, rtol=0, atol=0)
        assert new.finish.tint is not None
        torch.nn.init.normal_(new.finish.tint.coeff, std=0.01)
        out = new(x)
        folded = copy.deepcopy(new).prepare_for_export()(x)
    assert (out - base).abs().max() > 1e-3
    torch.testing.assert_close(_luma(out), _luma(base), rtol=0, atol=1e-5)
    torch.testing.assert_close(folded, out, rtol=0, atol=1e-3)


def test_direct_chroma_gets_gradient_at_the_start() -> None:
    torch.manual_seed(0)
    net = FlashRelay(direct_chroma=True).train()
    net(torch.rand(1, 3, 32, 32)).square().mean().backward()
    assert net.finish.tint is not None
    assert net.finish.tint.coeff.grad is not None
    assert net.finish.tint.coeff.grad.abs().sum() > 0
