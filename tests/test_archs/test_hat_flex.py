import copy
from collections.abc import Iterator

import pytest
import torch
from torch import Tensor
from traiNNer.archs.hat_arch import HAT, hat_s

HAS_FLEX = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


@pytest.fixture
def no_tf32() -> Iterator[None]:
    """float32 matmuls and convs without TF32, restored afterwards for the tests that follow."""
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.backends.cudnn.allow_tf32 = saved[1]


def run(net: HAT, x: Tensor) -> tuple[Tensor, Tensor]:
    """The net's output, and a loss on its body features: a fixed random projection of the
    attention blocks' output. Nothing between the attention and this loss has a kink (the tail's
    LeakyReLU or an L1 loss) for float32 noise to put on either side, which would flip that
    element's gradient and swamp the comparison."""
    feats: list[Tensor] = []
    hook = net.conv_after_body.register_forward_pre_hook(
        lambda _m, a: feats.append(a[0])
    )
    try:
        out = net(x)
    finally:
        hook.remove()
    f = feats[0]
    gen = torch.Generator(f.device).manual_seed(2)
    w = torch.randn(f.shape, generator=gen, device=f.device).to(f.dtype)
    return out, (f * w).sum()


def small_hat(window_size: int) -> HAT:
    torch.manual_seed(0)
    net = HAT(
        upscale=2,
        embed_dim=60,
        depths=(2, 2),
        num_heads=(6, 6),
        window_size=window_size,
        mlp_ratio=2.0,
        drop_path_rate=0.0,
    )
    with torch.no_grad():  # trained-looking bias tables, so the bias path matters
        for m in net.modules():
            table = getattr(m, "relative_position_bias_table", None)
            if isinstance(table, torch.Tensor):
                table.normal_(0, 0.5)
    return net


def rel(a: Tensor, b: Tensor) -> float:
    return float((a - b).norm() / b.norm())


@pytest.mark.skipif(not HAS_FLEX, reason="needs a CUDA GPU (sm_80+)")
@pytest.mark.parametrize(
    ("window_size", "size"), [(8, 24), (16, 32), (16, 48), (32, 64)]
)
@pytest.mark.usefixtures("no_tf32")
def test_flex_matches_stock(window_size: int, size: int) -> None:
    """FlexAttention computes the stock attention: outputs and every gradient up to the body's
    output, the bias tables' included (window 8 and 16 cover the padding to 128-token blocks, the OCA's negative indices)."""
    stock = small_hat(window_size).cuda().train()
    stock.attn_impl = "stock"
    flex = copy.deepcopy(stock)
    flex.attn_impl = "flex"
    torch.manual_seed(1)
    x = torch.rand(2, 3, size, size, device="cuda")
    (ys, loss_s), (yf, loss_f) = run(stock, x), run(flex, x)
    loss_s.backward()
    loss_f.backward()
    assert rel(yf, ys) < 1e-5
    grads = dict(stock.named_parameters())
    for name, p in flex.named_parameters():
        g = grads[name].grad
        if g is None:  # the tail, after the loss
            assert p.grad is None, name
            continue
        assert p.grad is not None, name
        if g.norm() > 1e-6:
            assert rel(p.grad, g) < 1e-3, name


def test_auto_uses_flex_only_while_training() -> None:
    net = small_hat(16)
    x = torch.rand(1, 3, 32, 32)
    assert not net.eval().use_flex(x)
    assert not net.train().use_flex(x)  # CPU tensor
    if HAS_FLEX:
        assert net.cuda().train().use_flex(x.cuda())
        assert not net.eval().use_flex(x.cuda())
        net.attn_impl = "stock"
        assert not net.train().use_flex(x.cuda())


def test_attn_impl_stays_out_of_checkpoints() -> None:
    net = hat_s(scale=2, attn_impl="stock")
    assert net.attn_impl == "stock"
    assert "attn_impl" not in net.hyperparameters
    assert set(net.state_dict()) == set(hat_s(scale=2).state_dict())
    with pytest.raises(ValueError):
        hat_s(scale=2, attn_impl="fast")  # pyright: ignore[reportArgumentType]
