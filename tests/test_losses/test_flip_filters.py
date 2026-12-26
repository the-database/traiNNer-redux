"""FLIPLoss filters with 1D passes. They must equal the 2D filters of the FLIP paper."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F  # noqa: N812
from traiNNer.losses.flip_loss import (
    FLIPLoss,
    _feature_filters_1d,
    _spatial_filters_1d,
    feature_detection,
)

PPD = FLIPLoss().pixels_per_degree


def _grid(r: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))


@pytest.mark.parametrize("ppd", [PPD, 30.0])
def test_contrast_sensitivity_filters_match_2d(ppd: float) -> None:
    g, by_1 = _spatial_filters_1d(ppd)
    r = int(np.ceil(3 * np.sqrt(0.04 / (2 * np.pi**2)) * ppd))
    assert g.shape == (4, 2 * r + 1)
    x, y = _grid(r)
    z = (x**2 + y**2) / ppd**2

    def csf(*terms: tuple[float, float]) -> np.ndarray:
        k = sum(a * np.sqrt(np.pi / b) * np.exp(-(np.pi**2) * z / b) for a, b in terms)
        return np.asarray(k / np.sum(k))

    two_d = [torch.outer(k, k).numpy() for k in g]
    np.testing.assert_allclose(two_d[0], csf((1, 0.0047)), atol=1e-7)
    np.testing.assert_allclose(two_d[1], csf((1, 0.0053)), atol=1e-7)
    np.testing.assert_allclose(
        by_1 * two_d[2] + (1 - by_1) * two_d[3],
        csf((34.1, 0.04), (13.5, 0.025)),
        atol=1e-7,
    )


@pytest.mark.parametrize("ppd", [PPD, 30.0])
def test_feature_filters_match_2d(ppd: float) -> None:
    sd = 0.5 * 0.082 * ppd
    r = int(np.ceil(3 * sd))
    x, y = _grid(r)
    g = np.exp(-(x**2 + y**2) / (2 * sd * sd))
    img = torch.rand(2, 1, 40, 48, generator=torch.Generator().manual_seed(0))
    padded = F.pad(img, (r, r, r, r), mode="replicate")
    found = feature_detection(img, *_feature_filters_1d(ppd))
    for raw, out in zip((-x * g, (x**2 / (sd * sd) - 1) * g), found, strict=True):
        k = np.where(raw < 0, raw / -raw[raw < 0].sum(), raw / raw[raw > 0].sum())
        w = torch.tensor(np.stack((k, k.T))[:, None], dtype=torch.float32)
        torch.testing.assert_close(out, F.conv2d(padded, w), atol=2e-6, rtol=1e-4)
