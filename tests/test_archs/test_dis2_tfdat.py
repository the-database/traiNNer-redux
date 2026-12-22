import copy
import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from traiNNer.archs.dis2_arch import DIS2, ECB, SeqConv3x3, dis2_balanced, dis2_fast
from traiNNer.archs.tfdat_arch import tfdat
from traiNNer.archs.tfdatv2_arch import TFDATv2, tfdatv2
from traiNNer.utils.redux_options import ReduxOptions

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _loop_rep_params(ecb: ECB) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-channel-loop fusion the vectorised rep_params replaced."""
    assert ecb.conv3x3.bias is not None and ecb.conv1x1.bias is not None
    k = ecb.conv3x3.weight.clone() + F.pad(ecb.conv1x1.weight, (1, 1, 1, 1))
    b = ecb.conv3x3.bias.clone() + ecb.conv1x1.bias
    rk, rb = ecb.conv1x1_3x3.rep_params()
    k, b = k + rk, b + rb
    for br in (ecb.conv1x1_sbx, ecb.conv1x1_sby, ecb.conv1x1_lpl):
        tmp = br.scale * br.mask
        k1 = torch.zeros(br.out_channels, br.out_channels, 3, 3)
        for i in range(br.out_channels):
            k1[i, i] = tmp[i, 0]
        k = k + F.conv2d(k1, br.k0.permute(1, 0, 2, 3))
        ones = torch.ones(1, br.out_channels, 3, 3) * br.b0.view(1, -1, 1, 1)
        b = b + F.conv2d(ones, k1).view(-1) + br.bias
    if ecb.with_idt:
        for i in range(ecb.out_channels):
            k[i, i, 1, 1] += 1.0
    return k, b


def test_dis2_vectorised_rep_params_matches_loop_fusion() -> None:
    torch.manual_seed(0)
    model = dis2_fast(scale=3, num_features=16, num_convs=3)
    with torch.no_grad():
        # non-trivial edge-branch weights (they start near zero)
        for m in model.modules():
            if isinstance(m, SeqConv3x3) and m.seq_type != "conv1x1-conv3x3":
                m.scale.normal_()
                m.bias.normal_()
        ecbs = [m for m in model.modules() if isinstance(m, ECB)]
        assert any(e.with_idt for e in ecbs) and not all(e.with_idt for e in ecbs)
        for ecb in ecbs:
            k, b = ecb.rep_params()
            k_ref, b_ref = _loop_rep_params(ecb)
            torch.testing.assert_close(k, k_ref, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(b, b_ref, rtol=1e-6, atol=1e-6)


def _dis2_eval_inputs() -> tuple[DIS2, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    model = dis2_fast(scale=2, num_features=16, num_convs=3).eval()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        ref = model(x)
    return model, x, ref


def test_dis2_cache_rep_params_is_exact_and_scoped() -> None:
    model, x, ref = _dis2_eval_inputs()
    ecbs = [m for m in model.modules() if isinstance(m, ECB)]
    with torch.inference_mode(), model.cache_rep_params():
        for _ in range(2):  # second pass reuses the cache
            torch.testing.assert_close(model(x), ref, rtol=0, atol=0)
        assert all(e._rep_cache is not None for e in ecbs)  # noqa: SLF001
    assert all(e._rep_cache is None and not e._cache_rep for e in ecbs)  # noqa: SLF001

    # train()/eval() inside the block keep the cache (a validation pass toggles
    # the mode around each image); outside a block they drop it
    with torch.no_grad(), model.cache_rep_params():
        model(x)
        model.train()
        model.eval()
        assert all(e._rep_cache is not None for e in ecbs)  # noqa: SLF001
        torch.testing.assert_close(model(x), ref, rtol=0, atol=0)
    with torch.no_grad():
        model(x)
        model.train().eval()
        assert all(e._rep_cache is None for e in ecbs)  # noqa: SLF001


def test_dis2_load_state_dict_drops_cache_inside_block() -> None:
    model, x, _ = _dis2_eval_inputs()
    other = dis2_fast(scale=2, num_features=16, num_convs=3).eval()
    with torch.no_grad():
        expected = other(x)
    with torch.inference_mode(), model.cache_rep_params():
        model(x)
        model.load_state_dict(other.state_dict())
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)


def test_dis2_cache_rep_params_follows_weight_changes_outside_block() -> None:
    model, x, _ = _dis2_eval_inputs()
    with torch.inference_mode(), model.cache_rep_params():
        model(x)
    # ema_pytorch-style in-place update through .data (bumps no version counter)
    for p in model.parameters():
        p.data.mul_(0.5)
    with torch.no_grad():
        expected = model(x)  # uncached: fuses the current weights
    with torch.inference_mode(), model.cache_rep_params():
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)


def test_dis2_cache_rep_params_keeps_autograd_working() -> None:
    model, x, ref = _dis2_eval_inputs()
    with model.cache_rep_params():
        with torch.inference_mode():
            model(x)  # cache built under inference_mode
        # with grad enabled the cache is bypassed, so backward works (twice:
        # a shared cached graph would fail on the second backward)
        for _ in range(2):
            y = model(x.requires_grad_())
            y.mean().backward()
            torch.testing.assert_close(y.detach(), ref, rtol=1e-6, atol=1e-6)
    assert all(p.grad is not None for p in model.parameters())


def test_dis2_deepcopy_inside_cache_block() -> None:
    model, x, ref = _dis2_eval_inputs()
    with torch.no_grad(), model.cache_rep_params():
        model(x)
        clone = copy.deepcopy(model)
    # the copy lives outside the block, so it must not carry the cache along:
    # it would go stale once the copy's weights change
    for m in clone.modules():
        if isinstance(m, ECB):
            assert not m._cache_rep  # noqa: SLF001
            assert m._rep_cache is None  # noqa: SLF001
    with torch.no_grad():
        torch.testing.assert_close(clone(x), ref, rtol=0, atol=0)
        for p in clone.parameters():
            p.data.mul_(0.5)
        assert not torch.equal(clone(x), ref)


def test_dis2_fuse_on_load_non_integer_depth_multiplier() -> None:
    # 16 * 2.3 = 36.8 -> 36 in the head but 27 * 2.3 = 62.1 -> 62 in the tail,
    # so a multiplier guessed from the head's shape doesn't fit the tail
    torch.manual_seed(0)
    train_model = DIS2(num_features=16, num_convs=2, scale=3, depth_multiplier=2.3)
    train_model.eval()
    x = torch.rand(1, 3, 12, 12)
    with torch.no_grad():
        ref = train_model(x)
    # the deploy config doesn't repeat the training-time multiplier
    deploy_model = DIS2(num_features=16, num_convs=2, scale=3, deploy=True).eval()
    deploy_model.load_state_dict(train_model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(deploy_model(x), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("strict", [True, False])
def test_dis2_training_form_rejects_fused_checkpoint(strict: bool) -> None:
    fused = dis2_fast(num_features=16, num_convs=2).switch_to_deploy()
    train_model = dis2_fast(num_features=16, num_convs=2)
    with pytest.raises(RuntimeError, match="already fused"):
        train_model.load_state_dict(fused.state_dict(), strict=strict)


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
    # After the anneal nothing is returned, even for a stale loss from an
    # earlier forward, so no 0-weighted (or 0 * inf) term is summed or logged
    assert model.aux_loss_state is False
    assert model.get_aux_losses(None) == {}
    # The forward skips computing the aux term after the anneal ends
    _ = model(x)
    assert model.flow_aux_loss is None

    # Also verify 4D (B, T*C, H, W) stacked-channel input
    model.eval()
    with torch.no_grad():
        y4d = model(x.reshape(1, 9, 16, 16))
    assert y4d.shape == (1, 3, 32, 32)


def _small_tfdatv2(scale: int) -> TFDATv2:
    """Small, but with the default window size, which sets the size it pads to."""
    torch.manual_seed(0)
    return tfdatv2(
        scale=scale,
        embed_dim=24,
        num_groups=1,
        depth_per_group=2,
        num_heads=2,
        mid_dim=16,
        flow_base_ch=8,
    ).eval()


def _load_converter() -> Any:
    path = REPO_ROOT / "convert_to_onnx.py"
    spec = importlib.util.spec_from_file_location("convert_to_onnx", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_tfdatv2_dynamic_onnx_export(tmp_path: Path, scale: int) -> None:
    """Traced at the size convert_to_onnx.py picks for a dynamic height and width. If
    the model pads at that size, it also crops, and the crop hides the channel count."""
    converter = _load_converter()
    (n, t, c, h, w), _ = converter.parse_input_shape("1x5x3xHxW", "tfdatv2")
    model = _small_tfdatv2(scale)
    wrapped = converter.VideoModelExportWrapper(model, num_frames=t, channels=c).eval()
    path = str(tmp_path / "tfdatv2.onnx")
    axes = {2: "height", 3: "width"}
    torch.onnx.export(
        wrapped,
        (torch.rand(n, t * c, h, w),),
        path,
        dynamo=False,
        opset_version=18,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": axes, "output": axes},
    )
    channels = onnx.load(path).graph.output[0].type.tensor_type.shape.dim[1]
    assert channels.dim_value == 3  # Vapourkit refuses an unresolved channel count

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for size in ((32, 64), (96, 64)):
        x = torch.rand(n, t * c, *size)
        got = session.run(None, {"input": x.numpy()})[0]
        assert isinstance(got, np.ndarray)
        with torch.no_grad():
            np.testing.assert_allclose(got, model(x).numpy(), atol=1e-4)


def test_tfdatv2_pads_and_crops_unaligned_sizes() -> None:
    with torch.no_grad():
        assert _small_tfdatv2(1)(torch.rand(1, 15, 16, 40)).shape == (1, 3, 16, 40)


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
    root = REPO_ROOT / "options/_templates"
    dis2_templates = list(root.glob("**/DIS2/*.yml"))
    tfdatv2_templates = list(root.glob("**/TFDATv2/*.yml"))
    assert dis2_templates
    assert tfdatv2_templates
    assert list(root.glob("**/TFDAT/*.yml")) == []
    for tmpl in dis2_templates + tfdatv2_templates:
        opt = msgspec.yaml.decode(tmpl.read_bytes(), type=ReduxOptions, strict=True)
        assert opt.network_g is not None
