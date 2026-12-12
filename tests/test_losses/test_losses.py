from collections.abc import Callable
from typing import Any, TypedDict

import pytest
import torch
from torch import Tensor, nn
from traiNNer.losses.adists_loss import ADISTSLoss
from traiNNer.losses.basic_loss import (
    CharbonnierLoss,
    ColorLoss,
    FFTLoss,
    HSLuvLoss,
    L1Loss,
    LumaLoss,
    MSELoss,
)
from traiNNer.losses.contextual_loss import ContextualLoss
from traiNNer.losses.cosim_loss import CosimLoss
from traiNNer.losses.dists_loss import DISTSLoss
from traiNNer.losses.flip_loss import FLIPLoss
from traiNNer.losses.gan_loss import GANLoss, MultiScaleGANLoss
from traiNNer.losses.ldl_loss import LDLLoss, get_local_weights
from traiNNer.losses.mssim_loss import MSSIMLoss, SSIMLoss
from traiNNer.losses.perceptual_loss import (
    VGG19_CONV_LAYER_WEIGHTS,
    VGG19_RELU_LAYER_WEIGHTS,
    PerceptualLoss,
)
from traiNNer.losses.sobel_edge_loss import SobelEdgeLoss

LOSS_FUNCTIONS = [
    L1Loss(
        1.0,
    ),
    CharbonnierLoss(
        1.0,
    ),
    MSELoss(
        1.0,
    ),
    MSSIMLoss(1.0),
    HSLuvLoss(1.0, criterion="charbonnier"),
    ColorLoss(1.0, criterion="charbonnier"),
    LumaLoss(1.0, criterion="charbonnier"),
    FFTLoss(1.0),
    SobelEdgeLoss(1.0),
    PerceptualLoss(
        1.0,
    ),
    ADISTSLoss(
        1.0,
    ),
    DISTSLoss(
        1.0,
    ),
    LDLLoss(
        1.0,
    ),
]

EPSILON = 1e-5  # torch.finfo(torch.float32).eps


class TestLossData(TypedDict):
    device: str
    black_image: Tensor
    dtype: torch.dtype


@pytest.fixture
def data() -> TestLossData:
    device = "cpu"
    input_shape = (1, 3, 16, 16)
    use_fp16 = False
    dtype = torch.float16 if use_fp16 else torch.float32
    return {
        "device": device,
        "dtype": dtype,
        "black_image": torch.zeros(input_shape, device=device, dtype=dtype),
    }


class TestLosses:
    @pytest.mark.parametrize("loss_class", [L1Loss, MSELoss, CharbonnierLoss])
    def test_pixellosses(self, loss_class: Callable) -> None:
        """Test loss: pixel losses"""

        pred = torch.rand((1, 3, 4, 4), dtype=torch.float32)
        target = torch.rand((1, 3, 4, 4), dtype=torch.float32)
        loss = loss_class(loss_weight=1.0, reduction="mean")
        out = loss(pred, target, weight=None)
        assert isinstance(out, torch.Tensor)
        assert out.shape == torch.Size([])

        # -------------------- test with other reduction -------------------- #
        # reduction = none
        loss = loss_class(loss_weight=1.0, reduction="none")
        out = loss(pred, target, weight=None)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 3, 4, 4)
        # test with spatial weights
        weight = torch.rand((1, 3, 4, 4), dtype=torch.float32)
        out = loss(pred, target, weight=weight)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (1, 3, 4, 4)

        # reduction = sum
        loss = loss_class(loss_weight=1.0, reduction="sum")
        out = loss(pred, target, weight=None)
        assert isinstance(out, torch.Tensor)
        assert out.shape == torch.Size([])

        # -------------------- test unsupported loss reduction -------------------- #
        with pytest.raises(ValueError):
            loss_class(loss_weight=1.0, reduction="unknown")

    @pytest.mark.parametrize(
        "loss_fn",
        [pytest.param(loss_fn, id=f"{loss_fn}") for loss_fn in LOSS_FUNCTIONS],
    )
    def test_black_vs_black(self, data: TestLossData, loss_fn: nn.Module) -> None:
        if isinstance(loss_fn, LDLLoss):
            loss_value = loss_fn(
                data["black_image"], data["black_image"], data["black_image"]
            )
        else:
            loss_value = loss_fn(data["black_image"], data["black_image"])

        if type(loss_value) is tuple:
            assert loss_value[0] <= EPSILON
        elif isinstance(loss_value, dict):
            for k, v in loss_value.items():
                assert v <= EPSILON, k
        else:
            assert loss_value <= EPSILON

    @pytest.mark.parametrize(
        "criterion",
        ["pd+l1", "fd+l1", "pd", "fd", "l1", "charbonnier"],
    )
    def test_perceptual_loss(self, criterion: str) -> None:
        # Set random seed for reproducibility
        torch.manual_seed(42)

        batch_size = 1
        num_channels = 3
        height = 128
        width = 128

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Generate random input tensors
        x = torch.randn((batch_size, num_channels, height, width), device=device)
        y = torch.randn((batch_size, num_channels, height, width), device=device)

        # Initialize both versions of the loss
        perceptual_loss_fn = PerceptualLoss(1.0, criterion=criterion).to(device=device)  # type: ignore

        if "pd" in criterion or "fd" in criterion:
            # relu layer weights
            assert (
                len(
                    set(VGG19_RELU_LAYER_WEIGHTS.keys())
                    - set(perceptual_loss_fn.vgg.stages.keys())
                )
                == 0
            )
        if "l1" in criterion or "charbonnier" in criterion:
            # conv layer weights
            assert (
                len(
                    set(VGG19_CONV_LAYER_WEIGHTS.keys())
                    - set(perceptual_loss_fn.vgg.stages.keys())
                )
                == 0
            )

        if "+" in criterion:
            assert len(perceptual_loss_fn.vgg.stages) == len(
                VGG19_CONV_LAYER_WEIGHTS
            ) + len(VGG19_RELU_LAYER_WEIGHTS)
        else:
            assert len(perceptual_loss_fn.vgg.stages) == len(VGG19_CONV_LAYER_WEIGHTS)

        # Compute losses
        _loss = perceptual_loss_fn(x, y)

    @pytest.mark.parametrize(
        "loss_fn",
        [pytest.param(loss_fn, id=f"{loss_fn}") for loss_fn in LOSS_FUNCTIONS],
    )
    def test_batch_size(self, data: TestLossData, loss_fn: nn.Module) -> None:
        pred = torch.rand(1, 3, 16, 16)
        gt = torch.rand(1, 3, 16, 16)

        if isinstance(loss_fn, LDLLoss):
            loss_value = loss_fn(pred, gt, gt)
        else:
            loss_value = loss_fn(pred, gt)

        pred2 = torch.cat([pred, pred], dim=0)
        gt2 = torch.cat([gt, gt], dim=0)

        if isinstance(loss_fn, LDLLoss):
            loss_value2 = loss_fn(pred2, gt2, gt2)
        else:
            loss_value2 = loss_fn(pred2, gt2)

        if isinstance(loss_value, dict):
            for key, val in loss_value.items():
                assert torch.allclose(val, loss_value2[key], atol=1e-6)
        else:
            assert torch.allclose(loss_value, loss_value2, atol=1e-6)

    def test_msssim(self) -> None:
        white = torch.ones(1, 3, 256, 256)
        black = torch.zeros(1, 3, 256, 256)
        gray128 = torch.full_like(black, 128 / 255)
        gray130 = torch.full_like(black, 130 / 255)
        white253 = torch.full_like(black, 253 / 255)
        black2 = torch.full_like(black, 2 / 255)
        white222 = torch.full_like(black, 222 / 255)
        black26 = torch.full_like(black, 26 / 255)

        loss_fn = MSSIMLoss(1.0, include_luminance=False)
        hsluv_fn = HSLuvLoss(1.0)

        print(loss_fn(white253, white))  # should be near 0
        print(loss_fn(gray128, gray130))  # should be near 0
        print(loss_fn(black, black2))  # should be near 0 but mssim fails
        print(loss_fn(white222, white))  # shouldn't be near 0 but mssim fails
        print(loss_fn(black, black26))  # should be near 0 but mssim fails

        print(hsluv_fn(white253, white))
        print(hsluv_fn(gray128, gray130))
        print(hsluv_fn(black, black2))
        print(hsluv_fn(white222, white))
        print(hsluv_fn(black, black26))

    def test_cosim(self) -> None:
        pred = torch.rand(1, 3, 64, 64)
        gt = torch.rand(1, 3, 64, 64)

        mssim_fn = MSSIMLoss(1.0)
        cosim_fn = CosimLoss(1.0, cosim_lambda=10)

        print(mssim_fn(pred, gt))
        print(cosim_fn(pred, gt))

    def test_ssim(self) -> None:
        torch.manual_seed(1024)
        dim = 16
        pred = torch.rand(1, 3, dim, dim)
        gt = torch.rand(1, 3, dim, dim)

        ssim_fn = SSIMLoss(1.0)
        print("ssim", ssim_fn(pred, gt))

    def test_msssimlum(self) -> None:
        # white = torch.ones(1, 3, 256, 256)
        black = torch.zeros(1, 3, 256, 256)
        # gray128 = torch.full_like(black, 128 / 255)
        # gray130 = torch.full_like(black, 130 / 255)
        # white253 = torch.full_like(black, 253 / 255)
        # black2 = torch.full_like(black, 2 / 255)
        # white222 = torch.full_like(black, 222 / 255)
        black26 = torch.full_like(black, 26 / 255)
        pred = black26
        gt = black

        mssimlum_fn = MSSIMLoss(1.0, include_luminance=True)
        mssimnolum_fn = MSSIMLoss(1.0, include_luminance=False)

        print(mssimlum_fn(pred, gt))
        print(mssimnolum_fn(pred, gt))

    def test_flip_inference_mode_then_train_backward(self) -> None:
        loss_fn = FLIPLoss(1.0)
        ref = torch.rand(1, 3, 16, 16)
        with torch.inference_mode():
            _ = loss_fn(torch.rand(1, 3, 16, 16), ref)

        pred = torch.rand(1, 3, 16, 16, requires_grad=True)
        loss = loss_fn(pred, ref)
        loss.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()

    @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
    def test_fft_loss_matches_two_fft_reference(self, reduction: str) -> None:
        torch.manual_seed(0)
        pred = torch.rand(2, 3, 32, 32)
        target = torch.rand(2, 3, 32, 32)
        # fp64 reference: the residual FFT rounds differently from two fp32 FFTs.
        p = torch.fft.rfft2(pred.double())
        t = torch.fft.rfft2(target.double())
        ref = torch.nn.functional.l1_loss(
            torch.stack([p.real, p.imag], dim=-1),
            torch.stack([t.real, t.imag], dim=-1),
            reduction=reduction,
        )
        actual = FFTLoss(1.0, reduction=reduction)(pred, target)
        assert actual.shape == ref.shape
        torch.testing.assert_close(actual.double(), ref, rtol=1e-5, atol=1e-5)

    def test_sobel_edge_loss_matches_per_image_reference(self) -> None:
        torch.manual_seed(0)
        pred = torch.rand(2, 3, 32, 32)
        gt = torch.rand(2, 3, 32, 32)
        loss_fn = SobelEdgeLoss(1.0)
        sx, sy = loss_fn.sobel_xy[0:1], loss_fn.sobel_xy[1:2]

        def edges(img: Tensor) -> Tensor:
            luma = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
            return torch.cat(
                [
                    torch.nn.functional.conv2d(luma, sx, padding=1),
                    torch.nn.functional.conv2d(luma, sy, padding=1),
                ],
                dim=1,
            )

        ref = torch.nn.functional.mse_loss(edges(pred), edges(gt))
        torch.testing.assert_close(loss_fn(pred, gt), ref, rtol=1e-5, atol=1e-8)

    def test_multiscale_gan_loss_list_input(self) -> None:
        torch.manual_seed(0)
        loss_fn = MultiScaleGANLoss(1.0, gan_type="vanilla")
        single = torch.randn(2, 1, 8, 8)
        nested = [torch.randn(2, 1, 4, 4)] * 2
        out = loss_fn([single, nested], True)
        ref = (
            GANLoss.forward(loss_fn, single, True).mean()
            + GANLoss.forward(loss_fn, nested[-1], True).mean()
        ) / 2
        torch.testing.assert_close(out, ref)

    def test_ldl_local_weights_flat_region_precision(self) -> None:
        torch.manual_seed(0)
        residual = torch.full((1, 1, 24, 24), 1.0) + torch.randn(1, 1, 24, 24) * 1e-4
        pad = 3
        ref_unfold = (
            torch.nn.functional.pad(residual, [pad, pad, pad, pad], mode="reflect")
            .unfold(2, 7, 1)
            .unfold(3, 7, 1)
            .var(dim=(-1, -2), unbiased=True, keepdim=True)
            .squeeze(-1)
            .squeeze(-1)
        )
        actual = get_local_weights(residual, 7)
        torch.testing.assert_close(actual, ref_unfold, atol=1e-10, rtol=1e-4)

    @pytest.mark.parametrize("pattern", ["two_levels", "ramp"])
    def test_ldl_local_weights_nonuniform_offset(self, pattern: str) -> None:
        # The per-image mean shift only removes a uniform offset. With offsets that
        # vary across the image, avg_pool's E[x^2] - E[x]^2 keeps about 1e-6
        # absolute error against unfold (8e-7 measured here), which is well below
        # the variances LDL thresholds on.
        torch.manual_seed(0)
        noise = 1e-4 * torch.randn(1, 1, 48, 48)
        if pattern == "two_levels":
            base = torch.cat(
                [torch.full((1, 1, 48, 24), 1.0), torch.full((1, 1, 48, 24), -1.0)],
                dim=-1,
            )
        else:
            base = torch.linspace(-1, 1, 48).view(1, 1, 1, 48).expand(1, 1, 48, 48)
        residual = base + noise
        pad = 3
        ref_unfold = (
            torch.nn.functional.pad(
                residual.double(), [pad, pad, pad, pad], mode="reflect"
            )
            .unfold(2, 7, 1)
            .unfold(3, 7, 1)
            .var(dim=(-1, -2), unbiased=True)
        )
        actual = get_local_weights(residual, 7).double()
        torch.testing.assert_close(actual, ref_unfold, atol=2e-6, rtol=0)

    def test_contextual_loss_default_layers_are_used(self) -> None:
        # conv3_2-style names used to be dropped, which left the defaults empty
        # and the loss always 0
        loss_fn = ContextualLoss(1.0)
        assert set(loss_fn.layer_weights) == {"conv3_2", "conv4_2"}
        assert ContextualLoss(1.0, layer_weights={"conv_3_2": 1.0}).layer_weights == {
            "conv3_2": 1.0
        }
        torch.manual_seed(0)
        pred = torch.rand(1, 3, 32, 32)
        gt = torch.rand(1, 3, 32, 32)
        assert loss_fn(pred, gt) > 0

    def test_contextual_loss_runs_in_fp32_under_autocast(self) -> None:
        loss_fn = ContextualLoss(1.0, distance_type="l2")
        torch.manual_seed(0)
        pred = torch.rand(1, 3, 32, 32)
        gt = torch.rand(1, 3, 32, 32)
        expected = loss_fn(pred, gt)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = loss_fn(pred, gt)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected)


def test_adists_does_not_swallow_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from traiNNer.losses import adists_loss

    loss = ADISTSLoss(1.0)
    x, y = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    # small feature maps fall back to global statistics, large ones still work
    assert torch.isfinite(loss(x, y))
    assert torch.isfinite(loss(x[..., :24, :24], y[..., :24, :24]))

    conv2d = adists_loss.F.conv2d

    windows = {id(w) for w in loss.windows}

    def out_of_memory(*args: Any, **kwargs: Any) -> torch.Tensor:
        # only the windowed statistics, which used to sit in a bare except
        if id(args[1]) in windows:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return conv2d(*args, **kwargs)

    monkeypatch.setattr(adists_loss.F, "conv2d", out_of_memory)
    with pytest.raises(torch.OutOfMemoryError):
        loss(x, y)
