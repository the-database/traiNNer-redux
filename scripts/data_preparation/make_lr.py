"""Make the LR (low resolution) images of a paired dataset by downscaling HR images.

    python scripts/data_preparation/make_lr.py --input datasets/train/hr --output datasets/train/lr --scale 4

Every image below ``--input`` (``.v`` files too) is downscaled by ``--scale`` and
saved as PNG below ``--output``, at the same path and with the same name without the
extension, so the two folders pair the way training pairs them. Files and folders
whose name starts with a dot are skipped, as training skips them. Images are read
as training reads them, and the LR images keep their channels and bit depth
(grayscale with alpha becomes RGBA, as training reads it).

The resize is training's own (``resize_pt``, the resize of ``lq_resize_mode``),
with the same ``--filter`` choices. The LR image is ``width // scale`` by
``height // scale``; when the HR size isn't a multiple of the scale, it's made
from the top-left crop of the HR image that validation compares. Training rejects
such pairs, so the script lists how many there were at the end.

Existing LR images are skipped, so an interrupted run resumes where it stopped;
``--overwrite`` makes them again.
"""

import argparse
import itertools
import os
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyvips
import torch

# Use the traiNNer next to this script, not an older installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from traiNNer.data.degradations import resize_pt
from traiNNer.dataset_files import is_image_name, walk
from traiNNer.utils.img_util import vipsimfrompath

# the choices of lq_resize_mode
FILTERS = ("bicubic", "bilinear", "nearest-exact", "lanczos", "area")

# a temporary is named ".<LR file name>" + this, in the LR file's folder
PARTIAL = ".make_lr-partial"


def load(path: Path) -> np.ndarray:
    """The image as training reads it: HWC, uint8 or uint16."""
    img: Any = vipsimfrompath(str(path))
    arr = img.numpy()
    return arr[:, :, None] if arr.ndim == 2 else arr


def save(arr: np.ndarray, dst: Path) -> None:
    """Save as PNG to a temporary beside ``dst`` and rename it to ``dst`` when
    complete, so a stopped run never leaves a partial image under the final name."""
    if arr.dtype == np.uint16:
        interpretation = "rgb16" if arr.shape[2] >= 3 else "grey16"
    else:
        interpretation = "srgb" if arr.shape[2] >= 3 else "b-w"
    img: Any = pyvips.Image.new_from_array(np.ascontiguousarray(arr))
    tmp = dst.with_name(f".{dst.name}{PARTIAL}")
    try:
        img.copy(interpretation=interpretation).pngsave(str(tmp))
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def chroma_subsample_420(rgb: np.ndarray) -> np.ndarray:
    """4:2:0 chroma subsampling of RGB with even sides, as the old
    create_lrs_bicubic_chroma_subsample_downscale.py did it."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    h, w = ycc.shape[:2]
    for ch in (1, 2):
        half = cv2.resize(
            ycc[:, :, ch], (w // 2, h // 2), interpolation=cv2.INTER_LINEAR_EXACT
        )
        ycc[:, :, ch] = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR_EXACT)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def make_lr(hr: np.ndarray, scale: int, mode: str, chroma: bool) -> np.ndarray:
    """The LR image of an HWC uint8/uint16 HR image."""
    h, w = hr.shape[0] // scale, hr.shape[1] // scale
    if h < 1 or w < 1:
        raise ValueError(f"{hr.shape[1]}x{hr.shape[0]} is smaller than the scale")
    # validation compares the top-left crop of this size
    hr = hr[: h * scale, : w * scale]
    # images without color have no chroma to subsample
    chroma = (
        chroma
        and hr.shape[2] >= 3
        and not (
            np.array_equal(hr[:, :, 0], hr[:, :, 1])
            and np.array_equal(hr[:, :, 0], hr[:, :, 2])
        )
    )
    if chroma:
        # pad bottom and right so the LR sides are even, as the old script did
        align = 2 * scale
        hr = cv2.copyMakeBorder(
            hr, 0, -h * scale % align, 0, -w * scale % align, cv2.BORDER_REFLECT
        )
    if scale == 1:
        lr = hr.copy()
    else:
        # in torch rather than numpy: its allocator reuses the large buffers
        top = 65535 if hr.dtype == np.uint16 else 255
        img = torch.from_numpy(hr).permute(2, 0, 1)[None].float().div_(top)
        size = (hr.shape[0] // scale, hr.shape[1] // scale)
        out = resize_pt(img.contiguous(), mode, size=size)
        out = out.mul_(top).round_().clamp_(0, top)[0].permute(1, 2, 0)
        lr = out.numpy().astype(hr.dtype)
    if chroma:
        lr[:, :, :3] = chroma_subsample_420(np.ascontiguousarray(lr[:, :, :3]))
        lr = lr[:h, :w]
    return lr


def reason(exc: Exception) -> str:
    """The first line of an error; for libvips errors, of its detail (such as
    ``vipspng: libpng read error``)."""
    text = str(exc)
    if isinstance(exc, pyvips.Error) and exc.detail and exc.detail.strip():
        text = exc.detail
    return (text.strip().splitlines() or [type(exc).__name__])[0]


def list_images(root: Path) -> tuple[list[Path], int]:
    """The images below ``root``, and the number of other files. Files and folders
    whose name starts with a dot are left out, as training leaves them out."""
    images: list[Path] = []
    others = 0
    for folder, files in walk(root):
        for name in files:
            if is_image_name(name):
                images.append(Path(folder, name))
            else:
                others += 1
    return images, others


def remove_partials(root: Path) -> None:
    """Delete the temporaries a stopped run left below ``root``."""
    for folder, _, files in os.walk(root):
        for name in files:
            if name.startswith(".") and name.endswith(PARTIAL):
                Path(folder, name).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Downscale every image in a folder to make the LR images of a "
        "paired dataset, saved as PNG with the same subfolders and names."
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
        default="bicubic",
        help="resize filter, the same as training's lq_resize_mode (default: "
        "bicubic, the Catmull-Rom filter of the old create_lrs_* scripts)",
    )
    parser.add_argument(
        "--chroma-subsample",
        action="store_true",
        help="apply 4:2:0 chroma subsampling to each LR image after the resize "
        "(color images only)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="threads that read and save images (default: the number of CPUs); "
        "the resize uses torch's threads",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="make LR images that already exist again (without it they're skipped)",
    )
    args = parser.parse_args(argv)

    if args.scale < 1 or args.workers < 1:
        parser.error("--scale and --workers must be at least 1")
    if args.scale == 1 and not args.chroma_subsample:
        parser.error("--scale 1 without --chroma-subsample would only copy the images")
    if not args.input.is_dir():
        parser.error(f"input folder not found: {args.input}")
    src_root, out_root = args.input.resolve(), args.output.resolve()
    if out_root == src_root or src_root in out_root.parents:
        parser.error("--output must be outside --input")

    jobs: list[tuple[Path, Path]] = []
    by_key: dict[str, list[Path]] = {}
    sources, others = list_images(args.input)
    for src in sources:
        dst = (args.output / src.relative_to(args.input)).with_suffix(".png")
        by_key.setdefault(os.path.normcase(dst), []).append(src)
        jobs.append((src, dst))
    if not jobs:
        print(f"No images found in {args.input}", file=sys.stderr)
        return 1
    clashes = [srcs for srcs in by_key.values() if len(srcs) > 1]
    if clashes:
        print("These images would make the same LR file:", file=sys.stderr)
        for srcs in clashes:
            print("  " + ", ".join(map(str, srcs)), file=sys.stderr)
        return 2

    if args.output.is_dir():
        remove_partials(args.output)
    todo = [(s, d) for s, d in jobs if args.overwrite or not d.exists()]
    failed: list[str] = []
    # HR images whose size isn't a multiple of the scale, with that size
    uneven: list[tuple[Path, int, int]] = []
    window = 2 * args.workers

    def wait(saves: deque[tuple[Path, Future[None]]], keep: int) -> None:
        while len(saves) > keep:
            src, future = saves.popleft()
            try:
                future.result()
            except (pyvips.Error, OSError) as exc:
                failed.append(f"{src}: {reason(exc)}")

    with ThreadPoolExecutor(args.workers) as pool:
        loads: deque[tuple[Path, Path, Future[np.ndarray]]] = deque()
        saves: deque[tuple[Path, Future[None]]] = deque()
        upcoming = iter(todo)
        for done in range(1, len(todo) + 1):
            for src, dst in itertools.islice(upcoming, window - len(loads)):
                loads.append((src, dst, pool.submit(load, src)))
            src, dst, loaded = loads.popleft()
            try:
                hr = loaded.result()
                lr = make_lr(hr, args.scale, args.filter, args.chroma_subsample)
                dst.parent.mkdir(parents=True, exist_ok=True)
            except (pyvips.Error, OSError, ValueError, RuntimeError) as exc:
                failed.append(f"{src}: {reason(exc)}")
                continue
            if hr.shape[0] % args.scale or hr.shape[1] % args.scale:
                uneven.append((src, hr.shape[1], hr.shape[0]))
            saves.append((src, pool.submit(save, lr, dst)))
            wait(saves, window)
            if done % 500 == 0:
                print(f"{done}/{len(todo)} processed", flush=True)
        wait(saves, 0)

    skipped = len(jobs) - len(todo)
    print(
        f"{len(todo) - len(failed)} LR images written, {skipped} skipped because "
        "they exist"
        + (" (--overwrite makes them again)" if skipped else "")
        + f", {len(failed)} failed."
    )
    if others:
        print(f"Files skipped because they aren't images: {others}")
    for line in failed:
        print(f"Failed: {line}")
    if uneven:
        src, w, h = uneven[0]
        print(
            f"Warning: the width or height of {len(uneven)} HR images isn't a "
            f"multiple of {args.scale}, such as {src} ({w}x{h}, LR "
            f"{w // args.scale}x{h // args.scale}). Training rejects these pairs: "
            f"crop the HR images to multiples of {args.scale}, then run again with "
            "--overwrite. Validation crops them to fit."
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
