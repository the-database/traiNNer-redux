from collections.abc import Callable
from pathlib import Path

import msgspec
import pytest
import torch
from traiNNer.archs.dis2_arch import DIS2, dis2_balanced, dis2_fast
from traiNNer.archs.tfdat_arch import tfdat
from traiNNer.utils.redux_options import ReduxOptions


@pytest.mark.parametrize("factory", [dis2_fast, dis2_balanced])
@pytest.mark.parametrize("scale", [1, 2, 4])
def test_dis2_forward_and_deploy_equivalence(
    factory: Callable[..., DIS2], scale: int
) -> None:
    torch.manual_seed(0)
    model = factory(scale=scale, num_features=16, num_convs=4).eval()
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        y_train_graph = model(x)
        assert y_train_graph.shape == (1, 3, 16 * scale, 16 * scale)
        model.switch_to_deploy()
        y_deploy = model(x)
    torch.testing.assert_close(y_deploy, y_train_graph, atol=1e-4, rtol=1e-4)


def test_dis2_deploy_preserves_dtype() -> None:
    model = dis2_fast(scale=2, num_features=16, num_convs=2).to(torch.bfloat16)
    model.switch_to_deploy()
    for p in model.parameters():
        assert p.dtype == torch.bfloat16


def test_tfdat_forward_and_aux_loss_annealing() -> None:
    torch.manual_seed(0)
    model = tfdat(
        scale=2,
        clip_size=3,
        embed_dim=24,
        num_groups=1,
        depth_per_group=2,
        num_heads=2,
        window_size=4,
        mid_dim=16,
        flow_base_ch=8,
        flow_aux_weight=0.1,
        flow_aux_anneal_iters=100,
    )
    model.train()
    x = torch.rand(1, 3, 3, 16, 16)
    y = model(x)
    assert y.shape == (1, 3, 32, 32)

    aux0 = model.get_aux_losses(0)
    assert "l_g_flow_aux" in aux0
    assert aux0["l_g_flow_aux"].item() > 0

    aux50 = model.get_aux_losses(50)
    torch.testing.assert_close(aux50["l_g_flow_aux"], aux0["l_g_flow_aux"] * 0.5)

    aux100 = model.get_aux_losses(100)
    assert aux100 == {}

    # Also verify 4D (B, T*C, H, W) stacked-channel input
    model.eval()
    with torch.no_grad():
        y4d = model(x.reshape(1, 9, 16, 16))
    assert y4d.shape == (1, 3, 32, 32)


def test_dis2_and_tfdat_templates_decode() -> None:
    root = Path("options/_templates")
    templates = list(root.glob("**/DIS2/*.yml")) + list(root.glob("**/TFDAT/*.yml"))
    assert len(templates) == 18
    for tmpl in templates:
        opt = msgspec.yaml.decode(tmpl.read_bytes(), type=ReduxOptions, strict=True)
        assert opt.network_g is not None
