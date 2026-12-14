import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pyvips
import torch
from cv2.typing import MatLike
from torch import Tensor

from traiNNer.utils.zip_util import (
    has_cached_or_existing_zip,
    read_zip_member,
    split_zip_path,
)

if TYPE_CHECKING:
    from traiNNer.utils.file_client import FileClient

# Bytes of a zip member vips_image_size reads first. PNG, JPEG and WebP keep
# their size near the start of the file, after any EXIF and ICC data.
ZIP_HEADER_BYTES = 256 * 1024


def img2batchedtensor(
    img: np.ndarray,
    device: torch.device,
    float32: bool = True,
    from_bgr: bool = False,
) -> Tensor:
    return img2tensor(img, float32=float32, from_bgr=from_bgr).to(device).unsqueeze(0)


# def img2tensor(
#     img: np.ndarray,
#     color: bool = True,
#     bgr2rgb: bool = True,
#     float32: bool = True,
# ) -> Tensor:
#     """Numpy array to tensor.

#     Args:
#         imgs (list[ndarray] | ndarray): Input images.
#         bgr2rgb (bool): Whether to change bgr to rgb.
#         float32 (bool): Whether to change to float32.

#     Returns:
#         list[tensor] | tensor: Tensor images. If returned results only have
#             one element, just return tensor.
#     """

#     # def _totensor(img: np.ndarray, color: bool, bgr2rgb: bool, float32: bool) -> Tensor:
#     if color:
#         if img.ndim == 2:
#             # Gray to RGB and to BGR are the same.
#             img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
#         elif img.shape[2] == 4:
#             img = img[:, :, :3]  # remove alpha channel
#         elif img.shape[2] == 3 and bgr2rgb:
#             img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         out = torch.from_numpy(img.transpose(2, 0, 1))
#     else:
#         if img.ndim >= 3 and img.shape[2] == 3:
#             if bgr2rgb:
#                 img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#             else:
#                 img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#         out = torch.from_numpy(img[None, ...])

#     if float32:
#         out = tensor2float32(out)
#     return out


def img2tensor(
    img: np.ndarray,
    float32: bool = True,
    from_bgr: bool = False,
) -> Tensor:
    # standardize input to 3 channel RGB format
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        # remove alpha channel if present
        img = img[:, :, :3]

    if from_bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    out = torch.from_numpy(img.transpose(2, 0, 1))

    # Convert to float32 if requested.
    if float32:
        out = tensor2float32(out)
    return out


def tensor2float32(tensor: Tensor) -> Tensor:
    """
    Convert a PyTorch tensor to float32 and adjust the range correctly.

    Args:
        tensor (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: Tensor converted to float32.
    """

    if torch.is_floating_point(tensor):
        tensor = tensor.clamp(0.0, 1.0)
    elif torch.is_complex(tensor):
        raise ValueError("Unsupported tensor dtype.", tensor.dtype)
    else:
        max_val = torch.iinfo(tensor.dtype).max
        tensor = tensor.to(dtype=torch.float32)
        tensor.div_(max_val)

    return tensor


def same_dtype(tensors: Sequence[Tensor]) -> list[Tensor]:
    """``tensors`` with any uint8 ones made float32 by tensor2float32 when their
    dtypes differ, so a stack of 8-bit and 16-bit images keeps every value in [0, 1]
    instead of promoting the 8-bit ones to 0-255 floats."""
    if len({t.dtype for t in tensors}) <= 1:
        return list(tensors)
    return [tensor2float32(t) if t.dtype == torch.uint8 else t for t in tensors]


def batch_to_device(
    tensor: Tensor,
    device: torch.device,
    memory_format: torch.memory_format = torch.preserve_format,
) -> Tensor:
    """Move a batch tensor to ``device`` without blocking, in ``memory_format`` when
    it is 4-D. A uint8 image batch from the training loader becomes float32 in
    [0, 1] there, with the same values tensor2float32 gives on the CPU."""
    tensor = tensor.to(
        device,
        memory_format=memory_format if tensor.ndim == 4 else torch.preserve_format,
        non_blocking=True,
    )
    if tensor.dtype == torch.uint8:
        # A float32 tensor divisor, not the number: CUDA multiplies by the
        # reciprocal of a Python scalar, which is 1 ulp off the CPU's division for
        # half the values. Dividing the uint8 tensor directly gives float32.
        tensor = tensor / torch.full((), 255.0, device=tensor.device)
    return tensor


def img2float32(image: np.ndarray) -> np.ndarray:
    """
    Convert a NumPy image to float32 and adjust the range correctly.

    Args:
        image (np.ndarray): Input image as a NumPy array.

    Returns:
        np.ndarray: Image converted to float32.
    """

    image = image.astype(np.float32)

    if np.issubdtype(image.dtype, np.integer):
        max_val = np.iinfo(image.dtype).max
        image /= max_val
    elif np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0.0, 1.0)
    else:
        raise ValueError("Unsupported image dtype.", image.dtype)

    return image


# def imgs2tensors(
#     imgs: list[np.ndarray],
#     color: bool = True,
#     bgr2rgb: bool = True,
#     float32: bool = True,
# ) -> list[Tensor]:
#     """Numpy array to tensor.

#     Args:
#         imgs (list[ndarray] | ndarray): Input images.
#         bgr2rgb (bool): Whether to change bgr to rgb.
#         float32 (bool): Whether to change to float32.

#     Returns:
#         list[tensor] | tensor: Tensor images. If returned results only have
#             one element, just return tensor.
#     """

#     return [img2tensor(img, color, bgr2rgb, float32) for img in imgs]


# def tensors2imgs(
#     tensors: list[Tensor],
#     rgb2bgr: bool = True,
#     out_type: np.dtype = np.uint8,  # type: ignore
#     min_max: tuple[int, int] = (0, 1),
# ) -> list[np.ndarray]:
#     """Convert torch Tensors into image numpy arrays.

#     After clamping to [min, max], values will be normalized to [0, 1].

#     Args:
#         tensor (Tensor or list[Tensor]): Accept shapes:
#             1) 4D mini-batch Tensor of shape (B x 3/1 x H x W);
#             2) 3D Tensor of shape (3/1 x H x W);
#             3) 2D Tensor of shape (H x W).
#             Tensor channel should be in RGB order.
#         rgb2bgr (bool): Whether to change rgb to bgr.
#         out_type (numpy type): output types. If ``np.uint8``, transform outputs
#             to uint8 type with range [0, 255]; otherwise, float type with
#             range [0, 1]. Default: ``np.uint8``.
#         min_max (tuple[int]): min and max values for clamp.

#     Returns:
#         (Tensor or list): 3D ndarray of shape (H x W x C) OR 2D ndarray of
#         shape (H x W). The channel order is BGR.
#     """
#     return [tensor2img(x, rgb2bgr, out_type, min_max) for x in tensors]


# def tensor2img(
#     tensor: Tensor,
#     rgb2bgr: bool = True,
#     out_type: np.dtype = np.uint8,  # type: ignore
#     min_max: tuple[int, int] = (0, 1),
# ) -> np.ndarray:
#     """Convert torch Tensors into image numpy arrays.

#     After clamping to [min, max], values will be normalized to [0, 1].

#     Args:
#         tensor (Tensor or list[Tensor]): Accept shapes:
#             1) 4D mini-batch Tensor of shape (B x 3/1 x H x W);
#             2) 3D Tensor of shape (3/1 x H x W);
#             3) 2D Tensor of shape (H x W).
#             Tensor channel should be in RGB order.
#         rgb2bgr (bool): Whether to change rgb to bgr.
#         out_type (numpy type): output types. If ``np.uint8``, transform outputs
#             to uint8 type with range [0, 255]; otherwise, float type with
#             range [0, 1]. Default: ``np.uint8``.
#         min_max (tuple[int]): min and max values for clamp.

#     Returns:
#         (Tensor or list): 3D ndarray of shape (H x W x C) OR 2D ndarray of
#         shape (H x W). The channel order is BGR.
#     """

#     _tensor = tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
#     _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])

#     n_dim = _tensor.dim()
#     if n_dim == 4:
#         img_np = make_grid(
#             _tensor, nrow=int(math.sqrt(_tensor.size(0))), normalize=False
#         ).numpy()
#         img_np = img_np.transpose(1, 2, 0)
#         if rgb2bgr:
#             img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
#     elif n_dim == 3:
#         img_np = _tensor.numpy()
#         img_np = img_np.transpose(1, 2, 0)
#         if img_np.shape[2] == 1:  # gray image
#             img_np = np.squeeze(img_np, axis=2)
#         elif rgb2bgr:
#             img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
#     elif n_dim == 2:
#         img_np = _tensor.numpy()
#     else:
#         raise TypeError(
#             f"Only support 4D, 3D or 2D tensor. But received with dimension: {n_dim}"
#         )
#     if out_type == np.uint8:
#         # Unlike MATLAB, numpy.unit8() WILL NOT round by default.
#         img_np = (img_np * 255.0).round()
#     img_np = img_np.astype(out_type)

#     return img_np


def tensor2img(
    tensor: Tensor,
    to_bgr: bool = True,
    out_type: np.dtype = np.uint8,  # type: ignore
    min_max: tuple[int, int] = (0, 1),
) -> np.ndarray:
    _tensor = tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
    _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])

    n_dim = _tensor.dim()
    if n_dim == 4:
        # imported here: torchvision takes 1.5 s to import, which every DataLoader
        # worker would pay on Windows
        from torchvision.utils import make_grid

        img_np = make_grid(
            _tensor, nrow=int(math.sqrt(_tensor.size(0))), normalize=False
        ).numpy()
        img_np = img_np.transpose(1, 2, 0)
    elif n_dim == 3:
        img_np = _tensor.numpy()
        img_np = img_np.transpose(1, 2, 0)
        if img_np.shape[2] == 1:  # gray image
            img_np = np.squeeze(img_np, axis=2)
    elif n_dim == 2:
        img_np = _tensor.numpy()
    else:
        raise TypeError(
            f"Only support 4D, 3D or 2D tensor. But received with dimension: {n_dim}"
        )

    if to_bgr:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    if out_type == np.uint8:
        # Unlike MATLAB, numpy.unit8() WILL NOT round by default.
        img_np = (img_np * 255.0).round()
    img_np = img_np.astype(out_type)

    return img_np


def tensor2img_fast(
    tensor: Tensor, rgb2bgr: bool = True, min_max: tuple[int, int] = (0, 1)
) -> np.ndarray:
    """This implementation is slightly faster than tensor2img.
    It now only supports torch tensor with shape (1, c, h, w).

    Args:
        tensor (Tensor): Now only support torch tensor with (1, c, h, w).
        rgb2bgr (bool): Whether to change rgb to bgr. Default: True.
        min_max (tuple[int]): min and max values for clamp.
    """
    output = tensor.squeeze(0).detach().clamp_(*min_max).permute(1, 2, 0)
    output = (output - min_max[0]) / (min_max[1] - min_max[0]) * 255
    output = output.type(torch.uint8).cpu().numpy()
    if rgb2bgr:
        output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    return output


def imfrombytes(content: bytes, flag: str = "color", float32: bool = False) -> MatLike:
    """Read an image from bytes.

    Args:
        content (bytes): Image bytes got from files or other streams.
        flag (str): Flags specifying the color type of a loaded image,
            candidates are `color`, `grayscale` and `unchanged`.
        float32 (bool): Whether to change to float32., If True, will also norm
            to [0, 1]. Default: False.

    Returns:
        ndarray: Loaded image array.
    """
    img_np = np.frombuffer(content, np.uint8)
    imread_flags = {
        "color": cv2.IMREAD_COLOR,
        "grayscale": cv2.IMREAD_GRAYSCALE,
        "unchanged": cv2.IMREAD_UNCHANGED,
    }

    img = cv2.imdecode(img_np, imread_flags[flag])
    assert img is not None

    if float32:
        img = img.astype(np.float32) / 255.0
    return img


def _vips_to_srgb(img: object) -> pyvips.Image:
    assert isinstance(img, pyvips.Image)
    # Only invoke LittleCMS when an ICC profile is embedded or the image is not
    # already 8/16-bit sRGB/grayscale; avoids per-pixel lcms2 work on plain sRGB
    # PNGs. Other formats (float, int16/int32 TIFFs) still go through the transform,
    # which also converts them to uchar/ushort as master does.
    if (
        img.get_typeof("icc-profile-data") != 0
        or img.format not in ("uchar", "ushort")
        or img.bands not in (1, 3, 4)
        or img.interpretation
        not in (
            "srgb",
            "b-w",
            "rgb16",
            "grey16",
        )
    ):
        # This might be a bottleneck if training at 32+ bpc is attempted; icc_transform docs only mention 8/16 bit
        depth = 16 if img.format in ["ushort", "short"] else 8
        img = img.icc_transform("srgb", depth=depth)  # type: ignore
        assert isinstance(img, pyvips.Image)
    return img


def vipsimfrombuffer(buf: bytes) -> pyvips.Image:
    img = pyvips.Image.new_from_buffer(buf, "", access="sequential", fail=True)
    return _vips_to_srgb(img)


def vipsimfrompath(path: str) -> pyvips.Image:
    split = split_zip_path(path)
    if split is not None and has_cached_or_existing_zip(split[0]):
        return vipsimfrombuffer(read_zip_member(*split))
    img = pyvips.Image.new_from_file(path, access="sequential", fail=True)
    return _vips_to_srgb(img)


def vips_image_size(path: str) -> tuple[int, int]:
    """(width, height) of the image at ``path``, as ``vipsimfrompath`` reads it.

    Reads only the header, no pixels. A zip member is read from its first
    ``ZIP_HEADER_BYTES`` bytes, or whole if its header isn't in them.
    """
    split = split_zip_path(path)
    if split is not None and has_cached_or_existing_zip(split[0]):
        try:
            img = pyvips.Image.new_from_buffer(
                read_zip_member(*split, limit=ZIP_HEADER_BYTES), ""
            )
        except pyvips.Error:
            img = pyvips.Image.new_from_buffer(read_zip_member(*split), "")
    else:
        img = pyvips.Image.new_from_file(path)
    assert isinstance(img, pyvips.Image)
    return int(img.width), int(img.height)


def vipsimread(path: str, file_client: "FileClient | None") -> pyvips.Image:
    """Read an image from the dataset's io_backend: LMDB, or files on disk."""
    if file_client is not None and file_client.backend == "lmdb":
        return vipsimfrombuffer(file_client.get(path))
    return vipsimfrompath(path)


def imwrite(
    img: np.ndarray,
    file_path: str,
    params: Sequence[int] | None = None,
    auto_mkdir: bool = True,
) -> None:
    """Write image to file.

    Args:
        img (ndarray): Image array to be written.
        file_path (str): Image file path.
        params (None or list): Same as opencv's :func:`imwrite` interface.
        auto_mkdir (bool): If the parent folder of `file_path` does not exist,
            whether to create it automatically.

    Returns:
        bool: Successful or not.
    """
    if auto_mkdir:
        dir_name = os.path.abspath(os.path.dirname(file_path))
        os.makedirs(dir_name, exist_ok=True)
    if params:
        cv_save_image(file_path, img, params)
    else:
        cv_save_image(file_path, img, [])


# https://github.com/chaiNNer-org/chaiNNer/blob/171a31244064e0d90b9456b8ec0aebb80fe26511/backend/src/nodes/impl/image_utils.py#L330
def split_file_path(path: Path | str) -> tuple[Path, str, str]:
    """
    Returns the base directory, file name, and extension of the given file path.
    """
    base, ext = os.path.splitext(path)
    dirname, basename = os.path.split(base)
    return Path(dirname), basename, ext


# https://github.com/chaiNNer-org/chaiNNer/blob/171a31244064e0d90b9456b8ec0aebb80fe26511/backend/src/nodes/impl/image_utils.py#L330
def cv_save_image(path: Path | str, img: np.ndarray, params: Sequence[int]) -> None:
    """
    A light wrapper around `cv2.imwrite` to support non-ASCII paths.
    """

    # We can't actually use `cv2.imwrite`, because it:
    # 1. Doesn't support non-ASCII paths
    # 2. Silently fails without doing anything if the path is invalid

    _, _, extension = split_file_path(path)
    _, buf_img = cv2.imencode(f".{extension}", img, params)
    with open(path, "wb") as outf:
        outf.write(buf_img)  # type: ignore


def crop_border(
    imgs: np.ndarray | list[np.ndarray], crop_border: int
) -> np.ndarray | list[np.ndarray]:
    """Crop borders of images.

    Args:
        imgs (list[ndarray] | ndarray): Images with shape (h, w, c).
        crop_border (int): Crop border for each end of height and weight.

    Returns:
        list[ndarray]: Cropped images.
    """
    if crop_border == 0:
        return imgs
    elif isinstance(imgs, list):
        return [
            v[crop_border:-crop_border, crop_border:-crop_border, ...] for v in imgs
        ]
    else:
        return imgs[crop_border:-crop_border, crop_border:-crop_border, ...]


def img2rgb(image: np.ndarray) -> np.ndarray:
    """
    Convert a NumPy array image to RGB.

    Parameters:
        image (np.ndarray): The input image array.
                            Expected shape: (H, W), (H, W, 1), (H, W, 3), or (H, W, 4+).
                            The array should have dtype=np.uint8 or similar.

    Returns:
        np.ndarray: RGB image with shape (H, W, 3).
    """

    # preprocessing for grayscale case
    if image.ndim == 3 and image.shape[2] == 1:
        image = image.squeeze(-1)

    # rgb
    if image.ndim == 3 and image.shape[2] == 3:
        return image

    # rgba
    elif image.ndim == 3 and image.shape[2] > 3:
        return image[:, :, :3]

    # grayscale
    elif image.ndim == 2:
        return np.stack((image,) * 3, axis=-1)

    else:
        raise ValueError(
            "Unsupported image shape: expected (H, W), (H, W, 1), (H, W, 3), or (H, W, 4+)"
        )


# torchvision.transforms.functional's versions of these two, without importing
# torchvision (1.5 s, paid by every DataLoader worker on Windows)


def normalize_(tensor: Tensor, mean: list[float], std: list[float]) -> Tensor:
    """In-place ``(tensor - mean) / std`` per channel of a (..., C, H, W) tensor."""
    m = torch.as_tensor(mean, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    s = torch.as_tensor(std, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    return tensor.sub_(m).div_(s)


def rgb_to_grayscale(img: Tensor, num_output_channels: int = 1) -> Tensor:
    """ITU-R 601-2 luma of a (..., 3, H, W) tensor, as (..., 1, H, W) or repeated to
    3 channels. A 1-channel input is returned as a copy."""
    if img.shape[-3] == 3:
        r, g, b = img.unbind(dim=-3)
        gray = (0.2989 * r + 0.587 * g + 0.114 * b).to(img.dtype).unsqueeze(dim=-3)
    else:
        gray = img.clone()
    if num_output_channels == 3:
        return gray.expand(img.shape)
    return gray
