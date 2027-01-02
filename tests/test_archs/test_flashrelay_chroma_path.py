"""FlashRelay's optional free colour path."""

import copy

import pytest
import torch
from torch import Tensor
from torch.nn.functional import conv2d, interpolate
from traiNNer.archs.flashrelay_arch import FlashRelay, NearestConvUp


def _luma(x: Tensor) -> Tensor:
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


@pytest.mark.parametrize("mode", ["add", "only", "rgb"])
def test_chroma_path_starts_neutral(mode: str) -> None:
    torch.manual_seed(0)
    old = FlashRelay().eval()
    new = FlashRelay(chroma_path=mode).eval()
    own = {k: v for k, v in new.state_dict().items() if k.startswith("chroma.")}
    new.load_state_dict({**old.state_dict(), **own})
    x = torch.rand(1, 3, 33, 30)
    with torch.inference_mode():
        base = old(x)
        if mode != "only":
            torch.testing.assert_close(new(x), base, rtol=0, atol=0)
        assert new.chroma is not None
        torch.nn.init.normal_(new.chroma.out.weight, std=0.1)
        out = new(x)
        folded = copy.deepcopy(new).prepare_for_export()(x)
    assert (out - base).abs().max() > 1e-3
    if mode != "rgb":
        torch.testing.assert_close(_luma(out), _luma(base), rtol=0, atol=1e-5)
    torch.testing.assert_close(folded, out, rtol=0, atol=1e-3)


def test_chroma_detach_keeps_colour_out_of_the_body() -> None:
    torch.manual_seed(0)
    net = FlashRelay(chroma_path="only", chroma_detach=True)
    assert net.chroma is not None
    torch.nn.init.normal_(net.chroma.out.weight, std=0.01)
    out = net(torch.rand(1, 3, 32, 32)).float()
    (out - _luma(out)[:, None]).square().mean().backward()  # colour only
    for name, p in net.named_parameters():
        grad = 0.0 if p.grad is None else p.grad.abs().max().item()
        if name.startswith("chroma."):
            assert grad > 0, name
        else:
            assert grad < 1e-6, name


def test_transpose_head_draws_the_image_without_a_bicubic() -> None:
    torch.manual_seed(0)
    net = FlashRelay(head="transpose").eval()
    x = torch.rand(1, 3, 33, 30)
    with torch.inference_mode():
        out = net(x)
        folded = copy.deepcopy(net).prepare_for_export()(x)
        torch.nn.init.zeros_(net.finish.out.weight)
        empty = net(x)
    assert out.shape == (1, 3, 66, 60)
    torch.testing.assert_close(folded, out, rtol=0, atol=1e-3)
    assert empty.abs().max() == 0  # nothing of the input is added to the output
    net.train()
    net(torch.rand(1, 3, 32, 32)).square().mean().backward()


def test_nearest_head_is_nearest_and_conv_and_keeps_flat_areas_flat() -> None:
    up = NearestConvUp(8, 5).double()
    x = torch.rand(2, 8, 6, 7, dtype=torch.float64)
    want = conv2d(interpolate(x, scale_factor=2, mode="nearest"), up.weight, up.bias, padding=1)
    torch.testing.assert_close(up(x), want)
    net = FlashRelay(head="nearest")
    assert sum(p.numel() for p in net.parameters()) < sum(p.numel() for p in FlashRelay(head="transpose").parameters())
    y = net.finish(torch.rand(1, 128, 1, 1).expand(-1, -1, 12, 12), 48, 48)[..., 8:-8, 8:-8]
    assert y.shape[1] == 3 and (y - y[..., :1, :1]).abs().max() < 1e-5
