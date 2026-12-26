# ruff: noqa
# type: ignore
"""FLIP metric functions"""
#################################################################################
# Copyright (c) 2020-2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# SPDX-FileCopyrightText: Copyright (c) 2020-2024 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: BSD-3-Clause
#################################################################################

# Visualizing and Communicating Errors in Rendered Images
# Ray Tracing Gems II, 2021,
# by Pontus Andersson, Jim Nilsson, and Tomas Akenine-Moller.
# Pointer to the chapter: https://research.nvidia.com/publication/2021-08_Visualizing-and-Communicating.

# Visualizing Errors in Rendered High Dynamic Range Images
# Eurographics 2021,
# by Pontus Andersson, Jim Nilsson, Peter Shirley, and Tomas Akenine-Moller.
# Pointer to the paper: https://research.nvidia.com/publication/2021-05_HDR-FLIP.

# FLIP: A Difference Evaluator for Alternating Images
# High Performance Graphics 2020,
# by Pontus Andersson, Jim Nilsson, Tomas Akenine-Moller,
# Magnus Oskarsson, Kalle Astrom, and Mark D. Fairchild.
# Pointer to the paper: https://research.nvidia.com/publication/2020-07_FLIP.

# Code by Pontus Ebelin (formerly Andersson), Jim Nilsson, and Tomas Akenine-Moller.

from functools import lru_cache
import sys

import numpy as np
import torch
from torch import nn

from traiNNer.utils.registry import LOSS_REGISTRY


@lru_cache(maxsize=8)
def _cached_illuminants(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode(False):
        ref = torch.tensor(
            [[[0.950428545]], [[1.000000000]], [[1.088900371]]], device=device
        )
        inv = torch.tensor(
            [[[1.052156925]], [[1.000000000]], [[0.918357670]]], device=device
        )
        return ref, inv


@lru_cache(maxsize=16)
def _cached_xyz_matrix(to_xyz: bool, device: torch.device) -> torch.Tensor:
    if to_xyz:
        a11 = 10135552 / 24577794
        a12 = 8788810 / 24577794
        a13 = 4435075 / 24577794
        a21 = 2613072 / 12288897
        a22 = 8788810 / 12288897
        a23 = 887015 / 12288897
        a31 = 1425312 / 73733382
        a32 = 8788810 / 73733382
        a33 = 70074185 / 73733382
    else:
        a11 = 3.241003275
        a12 = -1.537398934
        a13 = -0.498615861
        a21 = -0.969224334
        a22 = 1.875930071
        a23 = 0.041554224
        a31 = 0.055639423
        a32 = -0.204011202
        a33 = 1.057148933
    with torch.inference_mode(False):
        return torch.tensor(
            [[a11, a12, a13], [a21, a22, a23], [a31, a32, a33]],
            dtype=torch.float32,
            device=device,
        )


@lru_cache(maxsize=16)
def _cached_cmax(qc: float, eps: float) -> float:
    with torch.inference_mode(False), torch.no_grad():
        green = hunt_adjustment(
            color_space_transform(
                torch.tensor([[[0.0]], [[1.0]], [[0.0]]]).unsqueeze(0), "linrgb2lab"
            )
        )
        blue = hunt_adjustment(
            color_space_transform(
                torch.tensor([[[0.0]], [[0.0]], [[1.0]]]).unsqueeze(0), "linrgb2lab"
            )
        )
        return float(torch.pow(hyab(green, blue, eps), qc).item())


@LOSS_REGISTRY.register()
class FLIPLoss(nn.Module):
    """Class for computing LDR FLIP loss"""

    def __init__(
        self,
        loss_weight: float = 1.0,
        pixels_per_degree: float = (0.7 * 3840 / 0.7) * np.pi / 180,
    ) -> None:
        """Init"""
        super().__init__()
        self.qc = 0.7
        self.qf = 0.5
        self.pc = 0.4
        self.pt = 0.95
        self.eps = 1e-4
        self.pixels_per_degree = pixels_per_degree
        self.loss_weight = loss_weight
        self.cmax = _cached_cmax(self.qc, self.eps)
        # filters are built once here: torch.compile would otherwise trace NumPy code
        csf, self.by_1 = _spatial_filters_1d(pixels_per_degree)
        rows, cols = _feature_filters_1d(pixels_per_degree)
        self.csf = nn.Buffer(csf, persistent=False)
        self.feature_rows = nn.Buffer(rows, persistent=False)
        self.feature_cols = nn.Buffer(cols, persistent=False)

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type="cuda")  # pyright: ignore[reportPrivateImportUsage] # https://github.com/pytorch/pytorch/issues/131765
    def forward(
        self,
        test,
        reference,
    ):
        """
        Computes the LDR-FLIP error map between two LDR images,
        assuming the images are observed at a certain number of
        pixels per degree of visual angle

        :param test: test tensor (with NxCxHxW layout with values in the range [0, 1] in the sRGB color space)
        :param reference: reference tensor (with NxCxHxW layout with values in the range [0, 1] in the sRGB color space)
        :param pixels_per_degree: float describing the number of pixels per degree of visual angle of the observer,
                                                          default corresponds to viewing the images on a 0.7 meters wide 4K monitor at 0.7 meters from the display
        :return: float containing the mean FLIP error (in the range [0,1]) between the LDR reference and test images in the batch
        """
        # LDR-FLIP expects non-NaN values in [0,1] as input
        reference = torch.clamp(reference, 0, 1)
        reference_opponent = color_space_transform(reference, "srgb2ycxcz")
        test = torch.clamp(test, 0, 1)
        test_opponent = color_space_transform(test, "srgb2ycxcz")

        deltaE = compute_ldrflip(
            test_opponent,
            reference_opponent,
            (self.csf, self.by_1),
            (self.feature_rows, self.feature_cols),
            self.cmax,
            self.qc,
            self.qf,
            self.pc,
            self.pt,
            self.eps,
        )

        return torch.mean(deltaE)


def compute_ldrflip(
    test, reference, csf, feature_filters, cmax, qc, qf, pc, pt, eps
):
    """
    Computes the LDR-FLIP error map between two LDR images,
    assuming the images are observed at a certain number of
    pixels per degree of visual angle

    :param reference: reference tensor (with NxCxHxW layout with values in the YCxCz color space)
    :param test: test tensor (with NxCxHxW layout with values in the YCxCz color space)
    :param csf: 1D factors of the contrast sensitivity filters, see _spatial_filters_1d
    :param feature_filters: 1D factors of the edge and point detectors, see _feature_filters_1d
    :param cmax: float containing the exponentiated, maximum HyAB difference between two colors
    :param qc: float describing the q_c exponent in the LDR-FLIP color pipeline (see FLIP paper for details)
    :param qf: float describing the q_f exponent in the LDR-FLIP feature pipeline (see FLIP paper for details)
    :param pc: float describing the p_c exponent in the LDR-FLIP color pipeline (see FLIP paper for details)
    :param pt: float describing the p_t exponent in the LDR-FLIP color pipeline (see FLIP paper for details)
    :param eps: float containing a small value used to improve training stability
    :return: tensor containing the per-pixel FLIP errors (with Nx1xHxW layout and values in the range [0, 1]) between LDR reference and test images
    """
    # --- Color pipeline ---
    # Spatial filtering
    filtered_reference = spatial_filter(reference, *csf)
    preprocessed_reference = hunt_adjustment(
        color_space_transform(filtered_reference, "linrgb2lab")
    )
    filtered_test = spatial_filter(test, *csf)

    # Perceptually Uniform Color Space
    preprocessed_test = hunt_adjustment(
        color_space_transform(filtered_test, "linrgb2lab")
    )

    # Color metric
    deltaE_hyab = hyab(preprocessed_reference, preprocessed_test, eps)
    power_deltaE_hyab = torch.pow(deltaE_hyab, qc)
    deltaE_c = redistribute_errors(power_deltaE_hyab, cmax, pc, pt)

    # --- Feature pipeline ---
    # Extract and normalize Yy component
    ref_y = (reference[:, 0:1, :, :] + 16) / 116
    edges_reference, points_reference = feature_detection(ref_y, *feature_filters)
    test_y = (test[:, 0:1, :, :] + 16) / 116

    # Edge and point detection
    edges_test, points_test = feature_detection(test_y, *feature_filters)

    # Feature metric
    deltaE_f = torch.max(
        torch.abs(
            torch.linalg.vector_norm(edges_reference, dim=1, keepdim=True)
            - torch.linalg.vector_norm(edges_test, dim=1, keepdim=True)
        ),
        torch.abs(
            torch.linalg.vector_norm(points_test, dim=1, keepdim=True)
            - torch.linalg.vector_norm(points_reference, dim=1, keepdim=True)
        ),
    )
    deltaE_f = torch.clamp(deltaE_f, min=eps)  # clamp to stabilize training
    deltaE_f = torch.pow(((1 / np.sqrt(2)) * deltaE_f), qf)

    # --- Final error ---
    return torch.pow(deltaE_c, 1 - deltaE_f)


def _spatial_filters_1d(pixels_per_degree):
    """
    1D factors of the spatial contrast sensitivity filters, whose width depends on
    the number of pixels per degree of visual angle of the observer. The achromatic
    and red-green filters are Gaussians and the blue-yellow filter is the sum of two,
    so filtering rows and then columns gives the 2D result with far fewer samples.

    :param pixels_per_degree: float indicating number of pixels per degree of visual angle
    :return: 4 x (2r+1) Gaussians (A, RG, BY 1, BY 2) that each sum to 1, and the
             share of BY 1 in the blue-yellow filter
    """
    b = np.array([0.0047, 0.0053, 0.04, 0.025])  # A, RG, BY 1, BY 2
    a_by = np.array([34.1, 13.5])

    # Determine evaluation domain
    r = int(np.ceil(3 * np.sqrt(b.max() / (2 * np.pi**2)) * pixels_per_degree))
    x = np.arange(-r, r + 1) / pixels_per_degree

    # Generate weights
    g = np.exp(-(np.pi**2) * x**2 / b[:, None])
    total = g.sum(axis=1, keepdims=True)
    by = a_by * np.sqrt(np.pi / b[2:]) * total[2:, 0] ** 2
    return torch.tensor(g / total, dtype=torch.float32), float(by[0] / by.sum())


def spatial_filter(img, g, by_1):
    """
    Filters an image with channel specific spatial contrast sensitivity functions
    and clips result to the unit cube in linear RGB

    :param img: image tensor to filter (with NxCxHxW layout in the YCxCz color space)
    :param g: 1D Gaussians for A, RG, BY 1 and BY 2
    :param by_1: float containing the share of BY 1 in the blue-yellow filter
    :return: input image (with NxCxHxW layout) transformed to linear RGB after filtering with spatial contrast sensitivity functions
    """
    r = g.shape[1] // 2

    # Prepare image for convolution
    img_pad = nn.functional.pad(img, (r, r, r, r), mode="replicate")

    # Rows, then columns; the blue-yellow channel once per Gaussian
    x = torch.cat((img_pad, img_pad[:, 2:3]), dim=1)
    x = nn.functional.conv2d(x, g[:, None, None, :], groups=4)
    x = nn.functional.conv2d(x, g[:, None, :, None], groups=4)
    img_tilde_opponent = torch.cat(
        (x[:, 0:2], by_1 * x[:, 2:3] + (1 - by_1) * x[:, 3:4]), dim=1
    )

    # Transform to linear RGB for clamp
    img_tilde_linear_rgb = color_space_transform(img_tilde_opponent, "ycxcz2linrgb")

    # Clamp to RGB box
    return torch.clamp(img_tilde_linear_rgb, 0.0, 1.0)


def hunt_adjustment(img):
    """
    Applies Hunt-adjustment to an image

    :param img: image tensor to adjust (with NxCxHxW layout in the L*a*b* color space)
    :return: Hunt-adjusted image tensor (with NxCxHxW layout in the Hunt-adjusted L*A*B* color space)
    """
    # Extract luminance component
    L = img[:, 0:1, :, :]

    # Apply Hunt adjustment
    return torch.cat((L, (0.01 * L) * img[:, 1:3, :, :]), dim=1)


def hyab(reference, test, eps):
    delta = reference - test
    # Clamp the VALUE not the squared value, cleaner gradient
    L_diff = torch.abs(delta[:, 0:1, :, :])
    # Protect norm computation
    ab_delta = delta[:, 1:3, :, :]
    ab_norm_sq = (ab_delta**2).sum(dim=1, keepdim=True)
    ab_norm = torch.sqrt(ab_norm_sq + eps)  # eps inside sqrt, not clamp outside
    return L_diff + ab_norm


def redistribute_errors(power_deltaE_hyab, cmax, pc, pt):
    """
    Redistributes exponentiated HyAB errors to the [0,1] range

    :param power_deltaE_hyab: float tensor (with Nx1xHxW layout) containing the exponentiated HyAb distance
    :param cmax: float containing the exponentiated, maximum HyAB difference between two colors in Hunt-adjusted L*A*B* space
    :param pc: float containing the cmax multiplier p_c (see FLIP paper)
    :param pt: float containing the target value, p_t, for p_c * cmax (see FLIP paper)
    :return: image tensor (with Nx1xHxW layout) containing redistributed per-pixel HyAB distances (in range [0,1])
    """
    # Re-map error to 0-1 range. Values between 0 and
    # pccmax are mapped to the range [0, pt],
    # while the rest are mapped to the range (pt, 1]
    pccmax = pc * cmax
    deltaE_c = torch.where(
        power_deltaE_hyab < pccmax,
        (pt / pccmax) * power_deltaE_hyab,
        pt + ((power_deltaE_hyab - pccmax) / (cmax - pccmax)) * (1.0 - pt),
    )

    return deltaE_c


def _feature_filters_1d(pixels_per_degree):
    """1D factors of the edge and point detectors: rows give the smoothed image and its
    first and second derivative, columns give edge x, edge y, point x and point y."""
    w = 0.082
    sd = 0.5 * w * pixels_per_degree
    radius = int(np.ceil(3 * sd))
    x = np.arange(-radius, radius + 1)
    g = np.exp(-(x**2) / (2 * sd * sd))
    edge = -x * g
    point = (x**2 / (sd * sd) - 1) * g
    # the signs depend on x alone, so scaling positive and negative weights to a sum
    # of 1 each works in 1D as well
    edge, point = (
        np.where(k < 0, k / -k[k < 0].sum(), k / k[k > 0].sum()) for k in (edge, point)
    )
    g = g / g.sum()
    zero = np.zeros_like(g)
    rows = np.stack((g, edge, point))[:, None, None, :]
    cols = np.stack(
        ((zero, g, zero), (edge, zero, zero), (zero, zero, g), (point, zero, zero))
    )[..., None]
    return (
        torch.tensor(rows, dtype=torch.float32),
        torch.tensor(cols, dtype=torch.float32),
    )


def feature_detection(img_y, rows, cols):
    """
    Detects edges and points (features) in the achromatic image

    :param imgy: achromatic image tensor (with Nx1xHxW layout, containing normalized Y-values from YCxCz)
    :param rows, cols: 1D filters from _feature_filters_1d
    :return: two image tensors (with Nx2xHxW layout, with values in range [0,1]) containing large values where edges and points were detected
    """
    r = rows.shape[3] // 2

    # Detect features
    padded = nn.functional.pad(img_y, (r, r, r, r), mode="replicate")
    features = nn.functional.conv2d(padded, rows)
    features = nn.functional.conv2d(features, cols)
    return features[:, 0:2], features[:, 2:4]


def color_space_transform(input_color, fromSpace2toSpace):
    """
    Transforms inputs between different color spaces

    :param input_color: tensor of colors to transform (with NxCxHxW layout)
    :param fromSpace2toSpace: string describing transform
    :return: transformed tensor (with NxCxHxW layout)
    """
    dim = input_color.size()
    device = input_color.device

    # Assume D65 standard illuminant
    reference_illuminant, inv_reference_illuminant = _cached_illuminants(device)

    if fromSpace2toSpace == "srgb2linrgb":
        limit = 0.04045
        transformed_color = torch.where(
            input_color > limit,
            torch.pow((torch.clamp(input_color, min=limit) + 0.055) / 1.055, 2.4),
            input_color / 12.92,
        )  # clamp to stabilize training

    elif fromSpace2toSpace == "linrgb2srgb":
        limit = 0.0031308
        transformed_color = torch.where(
            input_color > limit,
            1.055 * torch.pow(torch.clamp(input_color, min=limit), (1.0 / 2.4)) - 0.055,
            12.92 * input_color,
        )

    elif fromSpace2toSpace in ["linrgb2xyz", "xyz2linrgb"]:
        A = _cached_xyz_matrix(fromSpace2toSpace == "linrgb2xyz", device)
        input_color = input_color.view(dim[0], dim[1], dim[2] * dim[3])  # NC(HW)
        transformed_color = torch.matmul(A, input_color)
        transformed_color = transformed_color.view(dim[0], dim[1], dim[2], dim[3])

    elif fromSpace2toSpace == "xyz2ycxcz":
        input_color = torch.mul(input_color, inv_reference_illuminant)
        y = 116 * input_color[:, 1:2, :, :] - 16
        cx = 500 * (input_color[:, 0:1, :, :] - input_color[:, 1:2, :, :])
        cz = 200 * (input_color[:, 1:2, :, :] - input_color[:, 2:3, :, :])
        transformed_color = torch.cat((y, cx, cz), 1)

    elif fromSpace2toSpace == "ycxcz2xyz":
        y = (input_color[:, 0:1, :, :] + 16) / 116
        cx = input_color[:, 1:2, :, :] / 500
        cz = input_color[:, 2:3, :, :] / 200

        x = y + cx
        z = y - cz
        transformed_color = torch.cat((x, y, z), 1)

        transformed_color = torch.mul(transformed_color, reference_illuminant)

    elif fromSpace2toSpace == "xyz2lab":
        input_color = torch.mul(input_color, inv_reference_illuminant)
        delta = 6 / 29
        delta_square = delta * delta
        delta_cube = delta * delta_square
        factor = 1 / (3 * delta_square)

        clamped_term = torch.pow(
            torch.clamp(input_color, min=delta_cube), 1.0 / 3.0
        ).to(dtype=input_color.dtype)
        div = (factor * input_color + (4 / 29)).to(dtype=input_color.dtype)
        input_color = torch.where(
            input_color > delta_cube, clamped_term, div
        )  # clamp to stabilize training

        L = 116 * input_color[:, 1:2, :, :] - 16
        a = 500 * (input_color[:, 0:1, :, :] - input_color[:, 1:2, :, :])
        b = 200 * (input_color[:, 1:2, :, :] - input_color[:, 2:3, :, :])

        transformed_color = torch.cat((L, a, b), 1)

    elif fromSpace2toSpace == "lab2xyz":
        y = (input_color[:, 0:1, :, :] + 16) / 116
        a = input_color[:, 1:2, :, :] / 500
        b = input_color[:, 2:3, :, :] / 200

        x = y + a
        z = y - b

        xyz = torch.cat((x, y, z), 1)
        delta = 6 / 29
        delta_square = delta * delta
        factor = 3 * delta_square
        xyz = torch.where(xyz > delta, torch.pow(xyz, 3), factor * (xyz - 4 / 29))

        transformed_color = torch.mul(xyz, reference_illuminant)

    elif fromSpace2toSpace == "srgb2xyz":
        transformed_color = color_space_transform(input_color, "srgb2linrgb")
        transformed_color = color_space_transform(transformed_color, "linrgb2xyz")
    elif fromSpace2toSpace == "srgb2ycxcz":
        transformed_color = color_space_transform(input_color, "srgb2linrgb")
        transformed_color = color_space_transform(transformed_color, "linrgb2xyz")
        transformed_color = color_space_transform(transformed_color, "xyz2ycxcz")
    elif fromSpace2toSpace == "linrgb2ycxcz":
        transformed_color = color_space_transform(input_color, "linrgb2xyz")
        transformed_color = color_space_transform(transformed_color, "xyz2ycxcz")
    elif fromSpace2toSpace == "srgb2lab":
        transformed_color = color_space_transform(input_color, "srgb2linrgb")
        transformed_color = color_space_transform(transformed_color, "linrgb2xyz")
        transformed_color = color_space_transform(transformed_color, "xyz2lab")
    elif fromSpace2toSpace == "linrgb2lab":
        transformed_color = color_space_transform(input_color, "linrgb2xyz")
        transformed_color = color_space_transform(transformed_color, "xyz2lab")
    elif fromSpace2toSpace == "ycxcz2linrgb":
        transformed_color = color_space_transform(input_color, "ycxcz2xyz")
        transformed_color = color_space_transform(transformed_color, "xyz2linrgb")
    elif fromSpace2toSpace == "lab2srgb":
        transformed_color = color_space_transform(input_color, "lab2xyz")
        transformed_color = color_space_transform(transformed_color, "xyz2linrgb")
        transformed_color = color_space_transform(transformed_color, "linrgb2srgb")
    elif fromSpace2toSpace == "ycxcz2lab":
        transformed_color = color_space_transform(input_color, "ycxcz2xyz")
        transformed_color = color_space_transform(transformed_color, "xyz2lab")
    else:
        sys.exit(f"Error: The color transform {fromSpace2toSpace} is not defined!")

    return transformed_color
