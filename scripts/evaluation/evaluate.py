"""Compare models on an image set with the metrics that training validation uses.

Run one or more models on a folder of LR images, score the outputs against the GT
images and print each model's mean PSNR and SSIM:

    python scripts/evaluation/evaluate.py --lr datasets/val/dataset1/lr \\
        --gt datasets/val/dataset1/hr --model 4x_a.safetensors 4x_b.pth

The architecture and scale of a ``--model`` file are detected with spandrel, the
library chaiNNer loads models with. For an architecture spandrel doesn't know, run
``test.py`` with a test config instead.

``--sr`` scores images that already exist (for example the outputs of another
program) against ``--gt`` without running a model.

PSNR and SSIM are computed by ``traiNNer.metrics`` on the same 8-bit RGB images
that validation scores, so with the same ``crop_border`` and Y-channel setting the
numbers match the ones validation logs. Images are paired by name the way paired
datasets pair them, and a GT image that is larger than LR x scale by less than
``scale`` pixels is cropped to that size, as validation does.
"""

from __future__ import annotations

import argparse
import math
import os
import posixpath
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import torch

METRICS = {"psnr": "calculate_psnr", "ssim": "calculate_ssim"}
# characters Windows doesn't allow in file names
UNSAFE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class InputError(Exception):
    """A mistake in the inputs: reported without a traceback, exit code 1."""


@dataclass
class Item:
    key: str  # path relative to --gt without extension, with "/" separators
    gt: str
    lr: str | None


@dataclass
class Source:
    """One row of the results table: a model, or a folder of existing outputs."""

    label: str
    description: str
    scale: int = 1
    run: Callable[[torch.Tensor], torch.Tensor] | None = None
    module: torch.nn.Module | None = None  # the network inside ``run``
    sr_paths: dict[str, str] = field(default_factory=dict)  # GT path -> SR path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare models on an image set with the metrics that "
        "training validation uses.",
        epilog='See "Compare models on an image set" in '
        "docs/source/getting_started.md for examples.",
    )
    inputs = parser.add_argument_group("images")
    inputs.add_argument(
        "--gt",
        required=True,
        metavar="DIR",
        help="Folder (or uncompressed .zip) of ground truth images. Subfolders "
        "are included.",
    )
    inputs.add_argument(
        "--lr",
        metavar="DIR",
        help="Folder (or uncompressed .zip) of LR input images for --model, "
        "paired with the GT images by name without extension.",
    )
    models = parser.add_argument_group("what to score (give at least one)")
    models.add_argument(
        "--model",
        nargs="+",
        action="extend",
        metavar="FILE",
        default=[],
        help="Model file(s) (.pth or .safetensors) to run on the LR images. The "
        "architecture and scale are detected with spandrel. Each is a row in the "
        "table.",
    )
    models.add_argument(
        "--sr",
        nargs="+",
        action="extend",
        metavar="DIR",
        default=[],
        help="Folder(s) of existing output images to score against --gt without "
        "running a model, paired with the GT images by name without extension. "
        "Each folder is a row in the table.",
    )
    scoring = parser.add_argument_group("metrics")
    scoring.add_argument(
        "--crop-border",
        type=int,
        default=4,
        metavar="N",
        help="Pixels left out at each edge for PSNR and SSIM, like crop_border in "
        "the validation metrics (default: 4, the value in the config templates).",
    )
    scoring.add_argument(
        "--y-channel",
        action="store_true",
        help="Compute PSNR and SSIM on the Y channel of YCbCr, like "
        "test_y_channel: true. Default: RGB.",
    )
    output = parser.add_argument_group("outputs")
    output.add_argument(
        "--save-outputs",
        type=Path,
        metavar="DIR",
        help="Save each model's output images as lossless PNG in DIR/<model>/, "
        "keeping the GT folder structure.",
    )
    output.add_argument(
        "--crops",
        type=int,
        default=0,
        metavar="N",
        help="Save N comparison crops per image to --crop-dir: the LR image "
        "enlarged with nearest neighbor, each model's output and the GT side by "
        "side at native resolution, as lossless PNG. The crops are taken where "
        "the GT has the most detail.",
    )
    output.add_argument(
        "--crop-size",
        type=int,
        default=128,
        metavar="PX",
        help="Size of each comparison crop in output pixels (default: 128).",
    )
    output.add_argument(
        "--crop-dir",
        type=Path,
        metavar="DIR",
        help="Folder for the --crops images.",
    )
    run = parser.add_argument_group("inference (runs on a CUDA GPU if there is one)")
    precision = run.add_mutually_exclusive_group()
    precision.add_argument(
        "--fp16",
        action="store_true",
        help="Run the models with fp16 autocast, like validation with use_amp: true.",
    )
    precision.add_argument(
        "--bf16",
        action="store_true",
        help="Run the models with bf16 autocast, like validation with use_amp: "
        "true and amp_bf16: true.",
    )
    run.add_argument(
        "--tile",
        type=int,
        default=0,
        metavar="PX",
        help="Run the models on tiles of this many LR pixels, to fit large images "
        "in memory, like tile_size in the val section (default: 0, whole images).",
    )
    run.add_argument(
        "--tile-overlap",
        type=int,
        default=8,
        metavar="PX",
        help="Overlap between tiles in LR pixels, like tile_overlap (default: 8).",
    )
    args = parser.parse_args(argv)
    if not (args.model or args.sr):
        parser.error("give at least one --model or --sr.")
    if args.model and not args.lr:
        parser.error("--model needs --lr, the images to run the models on.")
    if args.crops and args.crop_dir is None:
        parser.error("--crops needs --crop-dir, the folder to save them in.")
    if args.tile_overlap < 0:
        parser.error("--tile-overlap must be 0 or more.")
    if args.tile and args.tile_overlap >= args.tile:
        parser.error("--tile-overlap must be smaller than --tile.")
    return args


def relative_key(path: str, root: str) -> str:
    """``path`` relative to ``root``, without extension, with ``/`` separators.

    A zip member's key is its path inside the archive.
    """
    from traiNNer.utils.zip_util import split_zip_path

    zip_split = split_zip_path(path)
    if zip_split is not None:
        rel = zip_split[1]
    else:
        rel = os.path.relpath(path, root)
        if rel == os.pardir or rel.startswith(os.pardir + os.sep):
            raise InputError(f"{path} is not inside {root}")
    head, tail = posixpath.split(rel.replace("\\", "/").strip("/"))
    stem = os.path.splitext(tail)[0]
    return posixpath.join(head, stem) if head else stem


def pair(folder: str, gt: str, key: str) -> dict[str, str]:
    """GT path -> path in ``folder``, paired the way paired datasets pair them."""
    from traiNNer.data.data_util import paired_paths_from_folder

    try:
        pairs = paired_paths_from_folder(([folder], [gt]), (key, "gt"), "{}")
    except (ValueError, AssertionError, OSError) as exc:
        raise InputError(
            f"--{key} {folder} and --gt {gt} don't pair up: {exc}"
        ) from exc
    return {p["gt_path"]: p[f"{key}_path"] for p in pairs}


def pick_device() -> torch.device:
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    print("No CUDA GPU found: running on the CPU, which is much slower.")
    return torch.device("cpu")


def safe_label(name: str, taken: set[str]) -> str:
    label = UNSAFE_NAME.sub("_", name).strip(" .") or "model"
    candidate = label
    n = 2
    while candidate.lower() in taken:
        candidate = f"{label}-{n}"
        n += 1
    taken.add(candidate.lower())
    return candidate


def load_model(path: str, taken: set[str], fp16: bool, bf16: bool) -> Source:
    from spandrel import ImageModelDescriptor, ModelLoader, UnsupportedModelError

    try:
        descriptor = ModelLoader().load_from_file(path)
    except UnsupportedModelError as exc:
        raise InputError(
            f"spandrel doesn't recognize the architecture of {path}. Run test.py "
            "with a test config for it instead."
        ) from exc
    except Exception as exc:  # torch and safetensors raise many kinds
        raise InputError(f"can't read {path}: {exc}") from exc
    if not isinstance(descriptor, ImageModelDescriptor):
        raise InputError(f"{path} is not an image-to-image model.")
    if fp16 and not descriptor.supports_half:
        raise InputError(f"{path} doesn't support fp16; try --bf16.")
    if bf16 and not descriptor.supports_bfloat16:
        raise InputError(f"{path} doesn't support bf16.")
    descriptor.eval()
    return Source(
        label=safe_label(Path(path).stem, taken),
        description=f"{descriptor.architecture.name} {descriptor.scale}x, {path}",
        scale=descriptor.scale,
        run=descriptor,
        module=descriptor.model,
    )


def read_rgb8(path: str) -> np.ndarray:
    """An image as validation scores it: 8-bit RGB, 16-bit images rounded."""
    from traiNNer.utils.img_util import img2rgb, img2tensor, tensor2img, vipsimfrompath

    image = img2rgb(vipsimfrompath(path).numpy())
    if image.dtype.name == "uint8":
        return image
    return tensor2img(img2tensor(image, float32=True), to_bgr=False)


def fit_gt(gt: np.ndarray, output: np.ndarray, scale: int, what: str) -> np.ndarray:
    """``gt`` cropped to the output size at the bottom and right, if it is larger
    by less than ``scale`` pixels, as validation does."""
    (oh, ow), (gh, gw) = output.shape[:2], gt.shape[:2]
    if not (0 <= gh - oh < scale and 0 <= gw - ow < scale):
        raise InputError(
            f"{what} is {ow}x{oh} but the GT is {gw}x{gh}: check that the "
            "images and models belong together."
        )
    return gt[:oh, :ow]


def detail_positions(
    reference: np.ndarray, size: int, count: int
) -> list[tuple[int, int]]:
    """Top-left corners of ``count`` non-overlapping ``size`` squares with the
    highest variance in ``reference`` (H x W x C), the most detailed regions."""
    import cv2
    import numpy as np

    h, w = reference.shape[:2]
    size = min(size, h, w)
    gray = reference.astype(np.float32).mean(axis=2)
    mean = cv2.boxFilter(gray, -1, (size, size), normalize=True)
    mean_sq = cv2.boxFilter(gray * gray, -1, (size, size), normalize=True)
    variance = mean_sq - mean * mean
    # boxFilter centers the window: keep centers whose square is inside the image
    half = size // 2
    valid = variance[half : h - size + half + 1, half : w - size + half + 1].copy()
    positions: list[tuple[int, int]] = []
    while len(positions) < count and valid.size and np.isfinite(valid).any():
        y, x = np.unravel_index(int(np.nanargmax(valid)), valid.shape)
        positions.append((int(x), int(y)))
        valid[
            max(0, y - size + 1) : y + size, max(0, x - size + 1) : x + size
        ] = -np.inf
    return positions


def crop_strip(panels: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """Crops side by side with a label band above each, pixels unscaled."""
    import cv2
    import numpy as np

    band, gap = 18, 4
    h = max(p.shape[0] for _, p in panels)
    widths = [p.shape[1] for _, p in panels]
    strip = np.full(
        (h + band, sum(widths) + gap * (len(panels) - 1), 3), 255, dtype=np.uint8
    )
    x = 0
    for (label, panel), width in zip(panels, widths, strict=True):
        strip[band : band + panel.shape[0], x : x + width] = panel
        text = label.encode("ascii", "replace").decode()
        while (
            text
            and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0] > width
        ):
            text = text[:-1]
        cv2.putText(
            strip, text, (x + 2, band - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1
        )
        x += width + gap
    return strip


def write_png(path: Path, rgb: np.ndarray) -> None:
    import cv2
    from traiNNer.utils.img_util import imwrite

    imwrite(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), str(path))


def run_model(
    source: Source,
    lr_path: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    tile: int,
    tile_overlap: int,
) -> np.ndarray:
    import torch
    from traiNNer.models.sr_model import infer_tiled
    from traiNNer.utils.img_util import img2rgb, img2tensor, tensor2img, vipsimfrompath

    assert source.run is not None
    lq = img2tensor(img2rgb(vipsimfrompath(lr_path).numpy()), float32=True)
    lq = lq.unsqueeze(0).to(device)
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device.type,
            dtype=amp_dtype or torch.float32,
            enabled=amp_dtype is not None,
        ),
    ):
        if tile > 0:
            out = infer_tiled(source.run, lq, tile, tile_overlap, source.scale)
        else:
            out = source.run(lq)
    return tensor2img(out, to_bgr=False)


def format_table(sources: list[Source], means: dict[str, dict[str, float]]) -> str:
    rows = [["model", *METRICS]]
    rows += [[s.label, *(f"{means[s.label][m]:.4f}" for m in METRICS)] for s in sources]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = [
        "  ".join(
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
            for i, cell in enumerate(row)
        )
        for row in rows
    ]
    lines.insert(1, "-" * len(lines[0]))
    return "\n".join(lines)


def evaluate(args: argparse.Namespace) -> None:
    import torch
    from traiNNer.metrics import calculate_metric

    lr_paths = pair(args.lr, args.gt, "lr") if args.model else {}
    sr_pairs = [pair(folder, args.gt, "sr") for folder in args.sr]
    gt_paths = sorted(lr_paths or sr_pairs[0])
    for paths in sr_pairs:
        if sorted(paths) != gt_paths:
            raise InputError("the --lr and --sr folders pair with different GT files.")
    if not gt_paths:
        raise InputError(f"no images found in {args.gt}")
    items = [Item(relative_key(p, args.gt), p, lr_paths.get(p)) for p in gt_paths]

    device = pick_device() if args.model else torch.device("cpu")
    amp_dtype = torch.float16 if args.fp16 else torch.bfloat16 if args.bf16 else None
    if (
        args.bf16
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise InputError("--bf16: this GPU doesn't support bf16.")

    taken: set[str] = set()
    # loaded on the CPU; each moves to the device only while it runs
    sources = [load_model(p, taken, args.fp16, args.bf16) for p in args.model]
    scales = {s.scale for s in sources}
    if len(scales) > 1:
        raise InputError(
            "the models have different scales: "
            + ", ".join(f"{s.label} {s.scale}x" for s in sources)
        )
    scale = next(iter(scales)) if sources else 1
    for folder, paths in zip(args.sr, sr_pairs, strict=True):
        sources.append(
            Source(
                label=safe_label(Path(folder).resolve().name, taken),
                description=f"existing images in {folder}",
                # with --model, GT that is larger by less than the scale is
                # cropped for these images too
                scale=scale,
                sr_paths=paths,
            )
        )

    metric_opts: dict[str, dict[str, Any]] = {
        name: {
            "type": metric_type,
            "crop_border": args.crop_border,
            "test_y_channel": args.y_channel,
        }
        for name, metric_type in METRICS.items()
    }

    print(f"{len(items)} images, device {device}")
    for source in sources:
        print(f"  {source.label}: {source.description}")

    crops: dict[str, list[tuple[int, int]]] = {}
    crop_panels: dict[tuple[str, int], list[tuple[str, np.ndarray]]] = {}

    def add_crops(key: str, label: str, image: np.ndarray) -> None:
        for n, (x, y) in enumerate(crops[key]):
            size = min(args.crop_size, image.shape[0], image.shape[1])
            # copy, so the panel doesn't keep the whole image alive
            panel = image[y : y + size, x : x + size].copy()
            crop_panels.setdefault((key, n), []).append((label, panel))

    def lr_and_gt(item: Item) -> tuple[np.ndarray | None, np.ndarray]:
        """The LR image enlarged to LR x scale and the GT cropped to that size."""
        gt = read_rgb8(item.gt)
        if item.lr is None:
            return None, gt
        import cv2

        lr = read_rgb8(item.lr)
        size = (lr.shape[1] * scale, lr.shape[0] * scale)
        lr = cv2.resize(lr, size, interpolation=cv2.INTER_NEAREST)
        return lr, gt[: size[1], : size[0]]

    if args.crops:
        # positions and the LR panel first, so every strip starts with the LR
        for item in items:
            lr, reference = lr_and_gt(item)
            # corners on the LR pixel grid, so the LR panel shows whole pixels
            crops[item.key] = [
                (x - x % scale, y - y % scale)
                for x, y in detail_positions(reference, args.crop_size, args.crops)
            ]
            if lr is not None:
                add_crops(item.key, "LR (nearest)", lr)

    started = time.perf_counter()
    per_image: dict[str, list[dict[str, float]]] = {s.label: [] for s in sources}
    for source in sources:
        source_start = time.perf_counter()
        if source.module is not None:
            source.module.to(device)
        for i, item in enumerate(items, 1):
            if sys.stdout.isatty():
                print(f"\r{source.label}: {i}/{len(items)}", end="", flush=True)
            if source.run is not None:
                assert item.lr is not None
                output = run_model(
                    source, item.lr, device, amp_dtype, args.tile, args.tile_overlap
                )
                what = f"the output of {source.label} for {item.lr}"
            else:
                path = source.sr_paths[item.gt]
                output = read_rgb8(path)
                what = path
            gt = fit_gt(read_rgb8(item.gt), output, source.scale, what)
            if args.save_outputs is not None and source.run is not None:
                write_png(args.save_outputs / source.label / f"{item.key}.png", output)
            if args.crops:
                add_crops(item.key, source.label, output)
            data = {"img": output, "img2": gt}
            per_image[source.label].append(
                {
                    name: float(calculate_metric(data, opt, device))
                    for name, opt in metric_opts.items()
                }
            )
        if sys.stdout.isatty():
            print("\r", end="")
        print(
            f"{source.label}: {len(items)} images in "
            f"{time.perf_counter() - source_start:.1f} s"
        )
        if source.run is not None:
            # free the model before the next one runs
            source.run = None
            source.module = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.crops:
        for item in items:
            add_crops(item.key, "GT", lr_and_gt(item)[1])
        for (key, n), panels in crop_panels.items():
            x, y = crops[key][n]
            write_png(
                args.crop_dir / f"{key}_crop{n + 1}_x{x}_y{y}.png", crop_strip(panels)
            )
        print(f"Wrote {len(crop_panels)} comparison crops to {args.crop_dir}")
    if args.save_outputs is not None and args.model:
        print(f"Wrote the outputs to {args.save_outputs}")

    means = {
        label: {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}
        for label, rows in per_image.items()
    }
    settings = (
        f"crop_border {args.crop_border}, {'Y channel' if args.y_channel else 'RGB'}"
    )
    print()
    print(f"Mean over {len(items)} images ({settings}), higher is better")
    print(format_table(sources, means))
    if any(math.isinf(v) for row in means.values() for v in row.values()):
        print("inf: the output is identical to the GT, so PSNR is infinite.")
    print(f"Done in {time.perf_counter() - started:.1f} s.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        evaluate(args)
    except InputError as exc:
        sys.stdout.flush()  # keep the error after what was printed before it
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
