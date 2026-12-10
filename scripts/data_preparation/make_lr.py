"""Make the LR (low resolution) images of a paired dataset by downscaling HR images.

    python scripts/data_preparation/make_lr.py --input datasets/train/hr --output datasets/train/lr --scale 4

Every image below ``--input`` is downscaled by ``--scale`` and written to the same
path below ``--output``, with the same file name, so the HR and LR folders pair
the way training pairs them. Images are read the way training reads them (with
libvips, converting images with an ICC profile to sRGB), and channels and bit
depth are kept: an RGBA or 16-bit HR image gives an RGBA or 16-bit LR image.

The LR image is ``width // scale`` by ``height // scale``. When the HR size isn't
a multiple of the scale, training rejects the pair; the summary lists those images.

Each image is resampled in two passes (rows, then columns) with float32 pixels,
the way the ``resize`` crate behind ``chainner_ext.resize`` does it; the kernel is
widened by the scale, so downscaling averages every HR pixel. Edges are handled by
using only the taps inside the image and renormalizing.

Options that add degradations, applied in this order after the resize:

* ``--chroma-subsample``: 4:2:0 chroma subsampling, as in video and most JPEGs.
* ``--jpeg-quality Q``: JPEG compression at quality Q.

Existing outputs are skipped, so an interrupted run resumes where it stopped; pass
``--overwrite`` to make them again.
"""

# Imports only the standard library, numpy, OpenCV and pyvips, so worker processes
# don't load torch (see _common.py).
import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyvips
from _common import (
    EXAMPLES,
    PoolBrokenError,
    Report,
    add_workers_argument,
    destination_key,
    list_folder,
    load_array,
    pool_broken_message,
    run_jobs,
    save_array,
    split_images,
)

Kernel = Callable[[np.ndarray], np.ndarray]


def cubic_bc(b: float, c: float) -> Kernel:
    """Mitchell-Netravali cubic with parameters B and C, evaluated in float32."""
    p = [np.float32(v) for v in (12 - 9 * b - 6 * c, -18 + 12 * b + 6 * c, 6 - 2 * b)]
    q = [
        np.float32(v)
        for v in (-b - 6 * c, 6 * b + 30 * c, -12 * b - 48 * c, 8 * b + 24 * c)
    ]
    six = np.float32(6)

    def kernel(x: np.ndarray) -> np.ndarray:
        a = np.abs(x)
        near = (p[0] * a * a * a + p[1] * a * a + p[2]) / six
        far = (q[0] * a * a * a + q[1] * a * a + q[2] * a + q[3]) / six
        return np.where(a < 1, near, np.where(a < 2, far, np.float32(0)))

    return kernel


def lanczos3(x: np.ndarray) -> np.ndarray:
    return np.where(np.abs(x) < 3, np.sinc(x) * np.sinc(x / 3), 0).astype(np.float32)


def triangle(x: np.ndarray) -> np.ndarray:
    return np.maximum(1 - np.abs(x), 0).astype(np.float32)


def box(x: np.ndarray) -> np.ndarray:
    return ((x >= -0.5) & (x < 0.5)).astype(np.float32)


def point(x: np.ndarray) -> np.ndarray:
    return np.ones_like(x, dtype=np.float32)


# name: (kernel, support radius in source pixels before widening, description)
FILTERS: dict[str, tuple[Kernel, float, str]] = {
    "catrom": (
        cubic_bc(0.0, 0.5),
        2.0,
        "bicubic Catmull-Rom, the filter of the old create_lrs_* scripts",
    ),
    "mitchell": (cubic_bc(1 / 3, 1 / 3), 2.0, "bicubic Mitchell-Netravali, softer"),
    "lanczos": (lanczos3, 3.0, "Lanczos with 3 lobes, sharper"),
    "linear": (triangle, 1.0, "bilinear (triangle)"),
    "box": (box, 0.5, "box: the average of each scale x scale block"),
    "nearest": (point, 0.0, "nearest neighbor: one HR pixel per LR pixel"),
}


def resample_weights(
    src: int, dst: int, kernel: Kernel, support: float
) -> tuple[np.ndarray, np.ndarray]:
    """Source indices and float32 weights for each output pixel along one axis.

    Follows ``calc_coeffs`` of the ``resize`` crate (0.8): output pixel ``x`` is
    centered on source position ``(x + 0.5) * ratio - 0.5``, the kernel is widened
    by the ratio when downscaling, taps outside the image are left out, and the
    weights are normalized to sum to 1. Short windows are padded with zero weights.
    """
    ratio = src / dst
    scale = max(ratio, 1.0)
    radius = np.ceil(support * scale)
    centers = (np.arange(dst, dtype=np.float64) + 0.5) * ratio - 0.5
    start = np.clip(np.ceil(centers - radius), 0, src - 1).astype(np.int64)
    end = np.clip(np.floor(centers + radius), 0, src - 1).astype(np.int64)
    end = np.maximum(end, start)
    taps = int((end - start).max()) + 1
    idx = start[:, None] + np.arange(taps)[None, :]
    valid = idx <= end[:, None]
    idx = np.where(valid, idx, start[:, None])
    x = ((idx - centers[:, None]) / scale).astype(np.float32)
    k = np.where(valid, kernel(x), np.float32(0)).astype(np.float64)
    total = k.sum(axis=1, keepdims=True)
    return idx, (k / total).astype(np.float32)


def resample_axis(img: np.ndarray, size: int, axis: int, name: str) -> np.ndarray:
    kernel, support, _ = FILTERS[name]
    idx, weights = resample_weights(img.shape[axis], size, kernel, support)
    shape = [1, 1, 1]
    shape[axis] = size
    out = np.zeros(
        [size if a == axis else n for a, n in enumerate(img.shape)], np.float32
    )
    # taps added one at a time in order, in float32, as the resize crate does
    for k in range(idx.shape[1]):
        out += weights[:, k].reshape(shape) * np.take(img, idx[:, k], axis=axis)
    return out


def resize(img: np.ndarray, width: int, height: int, name: str) -> np.ndarray:
    """Resize an HWC float32 image: rows first, then columns."""
    return resample_axis(resample_axis(img, width, 1, name), height, 0, name)


def chroma_subsample_420(rgb: np.ndarray) -> np.ndarray:
    """4:2:0 chroma subsampling of an RGB uint8/uint16 image with even sides.

    Same steps as the old create_lrs_bicubic_chroma_subsample_downscale.py: YCrCb
    with OpenCV, Cr and Cb halved in each direction and scaled back up with
    bilinear interpolation (INTER_LINEAR_EXACT).
    """
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    h, w = ycc.shape[:2]
    for ch in (1, 2):
        small = cv2.resize(
            ycc[:, :, ch], (w // 2, h // 2), interpolation=cv2.INTER_LINEAR_EXACT
        )
        ycc[:, :, ch] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR_EXACT)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def jpeg_round_trip(arr: np.ndarray, quality: int) -> np.ndarray:
    """Compress the color channels as a JPEG in memory and decode them again."""
    color = arr[:, :, :3] if arr.shape[2] >= 3 else arr[:, :, :1]
    img: Any = pyvips.Image.new_from_array(np.ascontiguousarray(color))
    img = img.copy(interpretation="srgb" if color.shape[2] == 3 else "b-w")
    decoded: Any = pyvips.Image.new_from_buffer(img.jpegsave_buffer(Q=quality), "")
    out = arr.copy()
    pixels = decoded.numpy()
    out[:, :, : color.shape[2]] = pixels.reshape(color.shape)
    return out


@dataclass(frozen=True)
class Settings:
    scale: int
    filter: str
    chroma_subsample: bool
    jpeg_quality: int | None


def save_options(dst: Path, settings: Settings) -> dict[str, Any]:
    suffix = dst.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return {"Q": settings.jpeg_quality or 95}
    if suffix == ".webp":
        return {"lossless": True}
    return {}


def make_lr(src: Path, dst: Path, settings: Settings) -> tuple[bool, bool]:
    """Write the LR image of ``src`` to ``dst``.

    Returns whether the HR size is a multiple of the scale, and whether chroma
    subsampling was skipped because the image is grayscale.
    """
    hr = load_array(src)
    h, w, channels = hr.shape
    scale = settings.scale
    if settings.jpeg_quality is not None and hr.dtype != np.uint8:
        raise ValueError("--jpeg-quality needs 8-bit images; this one is 16-bit")
    out_h, out_w = h // scale, w // scale
    if out_h < 1 or out_w < 1:
        raise ValueError(f"{w}x{h} is smaller than the scale")
    chroma = settings.chroma_subsample and channels >= 3
    if chroma:
        # pad the bottom and right so the LR sides are even, as the old script did
        align = 2 * scale
        hr = cv2.copyMakeBorder(
            hr, 0, -h % align, 0, -w % align, borderType=cv2.BORDER_REFLECT
        )
        if hr.ndim == 2:
            hr = hr[:, :, None]

    maxval = 65535 if hr.dtype == np.uint16 else 255
    if scale == 1:
        lr = hr.copy()
    else:
        pixels = hr.astype(np.float32) / np.float32(maxval)
        lr_float = resize(
            pixels, hr.shape[1] // scale, hr.shape[0] // scale, settings.filter
        )
        lr = np.rint(np.clip(lr_float, 0, 1) * maxval).astype(hr.dtype)
    if chroma:
        lr[:, :, :3] = chroma_subsample_420(np.ascontiguousarray(lr[:, :, :3]))
        lr = lr[:out_h, :out_w]
    if settings.jpeg_quality is not None and dst.suffix.lower() not in (
        ".jpg",
        ".jpeg",
    ):
        lr = jpeg_round_trip(lr, settings.jpeg_quality)
    save_array(lr, dst, **save_options(dst, settings))
    return h % scale == 0 and w % scale == 0, settings.chroma_subsample and not chroma


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Downscale every image in a folder to make the LR images of a "
        "paired dataset. Keeps subfolders and file names.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="filters:\n"
        + "\n".join(f"  {name:9} {desc}" for name, (_, _, desc) in FILTERS.items()),
    )
    parser.add_argument("--input", type=Path, required=True, help="folder of HR images")
    parser.add_argument(
        "--output", type=Path, required=True, help="folder for the LR images"
    )
    parser.add_argument(
        "--scale", type=int, required=True, help="downscaling factor, such as 2 or 4"
    )
    parser.add_argument(
        "--filter",
        choices=FILTERS,
        default="catrom",
        help="resampling filter (default: catrom); see the list below",
    )
    parser.add_argument(
        "--chroma-subsample",
        action="store_true",
        help="apply 4:2:0 chroma subsampling to each LR image after the resize "
        "(color images only)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        metavar="Q",
        help="JPEG-compress each LR image at quality Q (1-100), after chroma "
        "subsampling. Files keep their format: a .png LR file stores the "
        "compressed pixels losslessly, a .jpg one is saved at quality Q. 8-bit "
        "images only",
    )
    parser.add_argument(
        "--png",
        action="store_true",
        help="save every LR image as .png (same name, new extension). Without it, "
        "each LR image keeps its HR image's format: .jpg files are saved at "
        "quality 95 (or --jpeg-quality), .webp files losslessly",
    )
    add_workers_argument(parser)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="make LR images that already exist again (without it they're skipped)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be written, without reading or writing images",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=f"list every file in the summary (default: the first {EXAMPLES} of each kind)",
    )
    args = parser.parse_args()

    if args.scale < 1:
        parser.error("--scale must be at least 1")
    if args.jpeg_quality is not None and not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if not args.input.is_dir():
        parser.error(f"input folder not found: {args.input}")
    if args.scale == 1 and not (args.chroma_subsample or args.jpeg_quality):
        parser.error(
            "--scale 1 without --chroma-subsample or --jpeg-quality would only copy "
            "the images"
        )
    if args.output.resolve() == args.input.resolve():
        parser.error("--output must be a different folder from --input")

    listing = list_folder(args.input)
    images, others = split_images(listing.names)
    report = Report()
    for name in others:
        report.add("Skipped: not an image file", str(listing.path(name)))
    for name in listing.broken:
        report.add("Skipped: neither a file nor a folder", str(listing.path(name)))

    jobs: list[tuple[Path, Path]] = []
    by_key: dict[str, list[str]] = {}
    for name in images:
        dst = args.output.joinpath(*name.split("/"))
        if args.png:
            dst = dst.with_suffix(".png")
        by_key.setdefault(destination_key(dst), []).append(name)
        jobs.append((listing.path(name), dst))
    clashes = [names for names in by_key.values() if len(names) > 1]
    if clashes:
        print(
            "These files would be written to the same LR file. Rename or remove all "
            "but one of each group:",
            file=sys.stderr,
        )
        for names in clashes:
            print("  " + ", ".join(names), file=sys.stderr)
        return 2

    todo = [(s, d) for s, d in jobs if args.overwrite or not d.exists()]
    skipped = len(jobs) - len(todo)
    settings = Settings(
        args.scale, args.filter, args.chroma_subsample, args.jpeg_quality
    )
    limit = None if args.verbose else EXAMPLES

    if args.dry_run:
        for src, dst in todo:
            print(f"{src} -> {dst}")
        print(
            f"Dry run: {len(todo)} LR images would be written, {skipped} skipped "
            "because they exist"
            + ("" if skipped == 0 else " (--overwrite makes them again)")
            + "."
        )
        if report:
            print(report.render(limit))
        return 0

    def failed(index: int, reason: str) -> None:
        report.add("Failed", f"{todo[index][0]}: {reason}")

    written = 0
    try:
        for i, (multiple, gray) in run_jobs(
            make_lr, [(s, d, settings) for s, d in todo], args.workers, failed
        ):
            written += 1
            src = todo[i][0]
            if not multiple:
                report.add(
                    f"HR size isn't a multiple of {args.scale}: the LR image was made, "
                    "but training rejects the pair until the HR image is cropped to "
                    f"{args.scale} times the LR size",
                    str(src),
                )
            if gray:
                report.add(
                    "Grayscale: no chroma to subsample, so --chroma-subsample did "
                    "nothing",
                    str(src),
                )
    except PoolBrokenError as exc:
        print(
            pool_broken_message(
                exc,
                "LR images written so far are kept, and running the same command "
                "again makes the rest.",
            ),
            file=sys.stderr,
        )
        return 1

    print(
        f"{written} LR images written, {skipped} skipped because they exist"
        + (" (--overwrite makes them again)" if skipped else "")
        + f", {len(report.groups.get('Failed', []))} failed."
    )
    if report:
        print(report.render(limit))
    return 1 if "Failed" in report.groups else 0


if __name__ == "__main__":
    sys.exit(main())
