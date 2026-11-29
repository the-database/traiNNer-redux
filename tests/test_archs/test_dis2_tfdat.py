import copy
from collections.abc import Callable
from pathlib import Path

import msgspec
import onnx
import pytest
import torch
from traiNNer.archs.dis2_arch import DIS2, dis2_balanced, dis2_fast
from traiNNer.archs.tfdat_arch import tfdat
from traiNNer.archs.tfdatv2_arch import tfdatv2
from traiNNer.utils.redux_options import ReduxOptions


@pytest.mark.parametrize("factory", [dis2_fast, dis2_balanced])
@pytest.mark.parametrize("scale", [1, 2, 4])
def test_dis2_forward_and_deploy_equivalence(
    factory: Callable[..., DIS2], scale: int
) -> None:
    torch.manual_seed(0)
    model = factory(scale=scale, num_features=16, num_convs=4)
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        model.train()
        y_train_graph = model(x)
        assert y_train_graph.shape == (1, 3, 16 * scale, 16 * scale)

        model.eval()
        y_eval_fused = model(x)
        torch.testing.assert_close(y_eval_fused, y_train_graph, atol=1e-4, rtol=1e-4)

        model.switch_to_deploy()
        y_deploy = model(x)
    torch.testing.assert_close(y_deploy, y_train_graph, atol=1e-4, rtol=1e-4)


def test_dis2_deploy_preserves_dtype() -> None:
    model = dis2_fast(scale=2, num_features=16, num_convs=2).to(torch.bfloat16)
    model.switch_to_deploy()
    for p in model.parameters():
        assert p.dtype == torch.bfloat16


def test_dis2_3to1_channels_and_deploy_loads_train_ckpt() -> None:
    torch.manual_seed(0)
    train_model = dis2_fast(
        in_channels=3, out_channels=1, scale=2, num_features=16, num_convs=2
    ).eval()
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        y_train = train_model(x)
    assert y_train.shape == (1, 1, 32, 32)

    deploy_model = dis2_fast(
        in_channels=3,
        out_channels=1,
        scale=2,
        num_features=16,
        num_convs=2,
        deploy=True,
    ).eval()
    deploy_model.load_state_dict(train_model.state_dict())
    with torch.no_grad():
        y_deploy = deploy_model(x)
    torch.testing.assert_close(y_deploy, y_train, atol=1e-4, rtol=1e-4)


def test_dis2_fused_onnx_export(tmp_path: Path) -> None:
    model = dis2_fast(scale=2, num_features=16, num_convs=2).eval().switch_to_deploy()
    x = torch.randn(1, 3, 16, 16)
    onnx_path = tmp_path / "dis2_fast.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (x,),
            str(onnx_path),
            dynamo=False,
            opset_version=18,
            input_names=["input"],
            output_names=["output"],
        )
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)


def test_tfdatv2_forward_aux_annealing_and_deepcopy() -> None:
    torch.manual_seed(0)
    model = tfdatv2(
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

    # Must be deepcopy-able immediately after a training forward
    cloned = copy.deepcopy(model)
    assert cloned.flow_aux_loss is None

    aux0 = model.get_aux_losses(0)
    assert "l_g_flow_aux" in aux0
    assert aux0["l_g_flow_aux"].item() > 0

    aux50 = model.get_aux_losses(50)
    torch.testing.assert_close(aux50["l_g_flow_aux"], aux0["l_g_flow_aux"] * 0.5)

    aux100 = model.get_aux_losses(100)
    assert aux100 == {}

    # CUDA-graph style buffer updates must mutate in place and reach 0 at anneal end
    buf_ptr = model._flow_aux_weight_buf.data_ptr()  # noqa: SLF001
    model.set_current_iter(50)
    assert model._flow_aux_weight_buf.data_ptr() == buf_ptr  # noqa: SLF001
    assert model._flow_aux_weight_buf.item() == pytest.approx(0.05)  # noqa: SLF001
    assert model.get_aux_losses(None)["l_g_flow_aux"].item() == pytest.approx(
        aux50["l_g_flow_aux"].item()
    )

    model.set_current_iter(100)
    assert model._flow_aux_weight_buf.data_ptr() == buf_ptr  # noqa: SLF001
    assert model._flow_aux_weight_buf.item() == 0.0  # noqa: SLF001
    assert model.get_aux_losses(None)["l_g_flow_aux"].item() == 0.0
    # Eager mode skips computing aux term after anneal ends
    _ = model(x)
    assert model.flow_aux_loss is None

    # Also verify 4D (B, T*C, H, W) stacked-channel input
    model.eval()
    with torch.no_grad():
        y4d = model(x.reshape(1, 9, 16, 16))
    assert y4d.shape == (1, 3, 32, 32)


def test_tfdat_v1_rejects_v2_checkpoint() -> None:
    v1 = tfdat(
        scale=2,
        embed_dim=24,
        num_groups=1,
        depth_per_group=2,
        num_heads=2,
        window_size=4,
        flow_base_ch=8,
    )
    v2 = tfdatv2(
        scale=2,
        clip_size=3,
        embed_dim=24,
        num_groups=1,
        depth_per_group=2,
        num_heads=2,
        window_size=4,
        mid_dim=16,
        flow_base_ch=8,
    )
    with pytest.raises(RuntimeError, match="tfdatv2"):
        v1.load_state_dict(v2.state_dict())


def test_dis2_and_tfdatv2_templates_decode() -> None:
    root = Path(__file__).resolve().parents[2] / "options/_templates"
    dis2_templates = list(root.glob("**/DIS2/*.yml"))
    tfdatv2_templates = list(root.glob("**/TFDATv2/*.yml"))
    assert dis2_templates
    assert tfdatv2_templates
    assert list(root.glob("**/TFDAT/*.yml")) == []
    for tmpl in dis2_templates + tfdatv2_templates:
        opt = msgspec.yaml.decode(tmpl.read_bytes(), type=ReduxOptions, strict=True)
        assert opt.network_g is not None
