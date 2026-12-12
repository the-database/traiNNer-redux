import numpy as np
import pytest
import torch
from traiNNer.metrics import psnr_ssim
from traiNNer.metrics.psnr_ssim import calculate_psnr, calculate_ssim


def test_calculate_psnr() -> None:
    """Test metric: calculate_psnr"""

    # mismatched image shapes
    with pytest.raises(AssertionError):
        calculate_psnr(np.ones((16, 16)), np.ones((10, 10)), crop_border=0)

    # wrong input order
    with pytest.raises(ValueError):
        calculate_psnr(
            np.ones((16, 16)), np.ones((16, 16)), crop_border=1, input_order="WRONG"
        )

    out = calculate_psnr(
        np.ones((10, 10, 3)),
        np.ones((10, 10, 3)) * 2,
        crop_border=1,
        test_y_channel=True,
    )
    assert isinstance(out, float)

    # test float inf
    out = calculate_psnr(np.ones((10, 10, 3)), np.ones((10, 10, 3)), crop_border=0)
    assert out == float("inf")


def test_calculate_ssim() -> None:
    """Test metric: calculate_ssim"""

    # mismatched image shapes
    with pytest.raises(AssertionError):
        calculate_ssim(np.ones((16, 16)), np.ones((10, 10)), crop_border=0)

    # wrong input order
    with pytest.raises(ValueError):
        calculate_ssim(
            np.ones((16, 16)), np.ones((16, 16)), crop_border=1, input_order="WRONG"
        )

    out = calculate_ssim(
        np.ones((10, 10, 3)),
        np.ones((10, 10, 3)) * 2,
        crop_border=1,
        test_y_channel=True,
    )
    assert isinstance(out, float)


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _pair(shape: tuple[int, ...], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, shape, dtype=np.uint8)
    noise = rng.integers(-20, 21, img.shape)
    return img, np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def _cpu_and_cuda(img: np.ndarray, img2: np.ndarray, **kwargs) -> tuple[float, float]:
    cpu = calculate_ssim(img, img2, **kwargs)
    return cpu, calculate_ssim(img, img2, device=torch.device("cuda"), **kwargs)


@needs_cuda
@pytest.mark.parametrize("test_y_channel", [False, True])
@pytest.mark.parametrize(
    ("shape", "band_values"),
    [
        ((64, 48, 3), None),
        ((37, 53, 3), None),  # odd sizes
        ((37, 53), None),  # grayscale
        ((101, 29, 3), 64),  # many bands, the last one short
        ((101, 29), 64),
    ],
)
def test_calculate_ssim_on_cuda_matches_cpu(
    shape: tuple[int, ...],
    band_values: int | None,
    test_y_channel: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if test_y_channel and len(shape) == 2:
        pytest.skip("the Y channel needs RGB")
    if band_values is not None:
        monkeypatch.setattr(psnr_ssim, "SSIM_BAND_VALUES", band_values)
    cpu, gpu = _cpu_and_cuda(
        *_pair(shape), crop_border=4, test_y_channel=test_y_channel
    )
    assert abs(cpu - gpu) < 1e-12


@needs_cuda
def test_calculate_ssim_on_cuda_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Under 11 pixels after the crop, the GPU's valid convolution has no output.
    np.testing.assert_equal(*_cpu_and_cuda(*_pair((14, 30, 3)), crop_border=2))

    def out_of_memory(*args: object) -> float:
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(psnr_ssim, "_ssim_cuda", out_of_memory)
    cpu, gpu = _cpu_and_cuda(*_pair((40, 40, 3)), crop_border=4)
    assert cpu == gpu

    def cudnn_alloc_failed(*args: object) -> float:
        raise RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED")

    monkeypatch.setattr(psnr_ssim, "_ssim_cuda", cudnn_alloc_failed)
    cpu, gpu = _cpu_and_cuda(*_pair((40, 40, 3)), crop_border=4)
    assert cpu == gpu

    def other_error(*args: object) -> float:
        raise RuntimeError("some other CUDA error")

    monkeypatch.setattr(psnr_ssim, "_ssim_cuda", other_error)
    with pytest.raises(RuntimeError, match="some other"):
        _cpu_and_cuda(*_pair((40, 40, 3)), crop_border=4)
