import copy
from collections.abc import Iterator

import pytest
import torch
from torch import Tensor, nn
from traiNNer.archs.dat_arch import DAT, DynamicPosBias, dat_2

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


def run(net: DAT, x: Tensor) -> tuple[Tensor, Tensor]:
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


def small_dat(split_size: tuple[int, int]) -> DAT:
    # depth 4 + 2: group 0's block 2 and group 1's block 0 are the shifted spatial blocks.
    # embed_dim 120: the position bias MLP is embed_dim // 32 wide, and at width 1 its LayerNorm
    # outputs zeros, so the bias table would be all zeros and its indexing untested.
    torch.manual_seed(0)
    net = DAT(
        upscale=2,
        embed_dim=120,
        depth=(4, 2),
        num_heads=(6, 6),
        split_size=split_size,
        expansion_factor=2.0,
        drop_path_rate=0.0,
    )
    with torch.no_grad():  # trained-looking bias tables, so the bias path matters
        for m in net.modules():
            if isinstance(m, DynamicPosBias):
                last = m.pos3[-1]
                assert isinstance(last, nn.Linear)
                last.weight.normal_(0, 0.5)
    return net


def rel(a: Tensor, b: Tensor) -> float:
    return float((a - b).detach().norm() / b.detach().norm())


@pytest.mark.skipif(not HAS_FLEX, reason="needs a CUDA GPU (sm_80+)")
@pytest.mark.parametrize(
    ("split_size", "size"), [((4, 8), 32), ((8, 8), 32), ((4, 8), 36)]
)
@pytest.mark.usefixtures("no_tf32")
def test_flex_matches_stock(split_size: tuple[int, int], size: int) -> None:
    """FlexAttention computes the stock spatial attention: outputs and every gradient up to the
    body's output, the dynamic position bias MLP's included, at least as close to a float64 run as the stock path
    (rectangular and square windows, the shifted blocks, and a size the windows don't divide)."""
    base = small_dat(split_size).cuda().train()
    nets = {}
    for name, impl, dtype in (
        ("stock", "stock", torch.float32),
        ("flex", "flex", torch.float32),
        ("ref", "stock", torch.float64),
    ):
        nets[name] = copy.deepcopy(base).to(dtype)
        nets[name].attn_impl = impl
    torch.manual_seed(1)
    x = torch.rand(2, 3, size, size, device="cuda")
    outs = {}
    for name, net in nets.items():
        dtype = next(net.parameters()).dtype
        outs[name], loss = run(net, x.to(dtype))
        loss.backward()
    assert rel(outs["flex"].double(), outs["ref"]) < 1e-5
    params = {name: dict(net.named_parameters()) for name, net in nets.items()}
    for name, p64 in params["ref"].items():
        g64, gs, gf = p64.grad, params["stock"][name].grad, params["flex"][name].grad
        if g64 is None:  # the tail, after the loss
            assert gs is None and gf is None, name
            continue
        assert gs is not None and gf is not None, name
        if g64.norm() < 1e-9:
            continue
        # 1e-3: float32 noise on gradients that are sums of terms which nearly cancel (the
        # interaction branches' biases); a wrong bias, mask or window is off by far more
        assert rel(gf.double(), g64) < 1.5 * rel(gs.double(), g64) + 1e-3, name


def test_auto_uses_flex_only_while_training() -> None:
    net = small_dat((4, 8))
    x = torch.rand(1, 3, 32, 32)
    assert not net.eval().use_flex(x)
    assert not net.train().use_flex(x)  # CPU tensor
    if HAS_FLEX:
        assert net.cuda().train().use_flex(x.cuda())
        assert not net.eval().use_flex(x.cuda())
        net.attn_impl = "stock"
        assert not net.train().use_flex(x.cuda())


def test_attn_impl_stays_out_of_checkpoints() -> None:
    net = dat_2(scale=2, attn_impl="stock")
    assert net.attn_impl == "stock"
    assert "attn_impl" not in net.hyperparameters
    assert set(net.state_dict()) == set(dat_2(scale=2).state_dict())
    with pytest.raises(ValueError):
        dat_2(scale=2, attn_impl="fast")  # pyright: ignore[reportArgumentType]
