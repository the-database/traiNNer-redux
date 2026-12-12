"""Cut large images into tiles, so each training sample decodes less.

Training decodes a whole image to take one crop from it, so a large image costs far
more than the crop it provides. Tiling the images once makes each read small. Tiles
of a few times the training crop size keep most of the variety:

    python scripts/data_preparation/tile_dataset.py --input datasets/train/hr --output datasets/train/hr_tiles --size 512

For a paired dataset, tile HR and LR together, so each LR tile is cut at the
matching position and the two tile folders still pair:

    python scripts/data_preparation/tile_dataset.py --input datasets/train/hr --output datasets/train/hr_tiles --lr datasets/train/lr --lr-output datasets/train/lr_tiles --scale 4 --size 512

``--size`` and ``--step`` are in HR pixels. Tiles start every ``--step`` pixels from
the top left corner (by default the step is the size, so tiles don't overlap). When
a strip at the right or bottom edge is left over, one more tile is cut flush with
that edge, overlapping its neighbor; strips ``--min-size`` pixels wide or narrower
are dropped instead. Images smaller than one tile are skipped and listed.

Images are read as training reads them (images with an ICC profile are converted to
sRGB; ``.v`` files work too) and tiles are saved as PNG, keeping channels and bit
depth. Tiles are named ``<name>_s001.png``, ``<name>_s002.png``, ... row by row, in
the same subfolder as their image. LR tiles get their HR image's name, so the tile
folders pair with the default ``filename_tmpl``. Files and folders whose name starts
with a dot are skipped, as training skips them.

Existing tiles are skipped, so an interrupted run resumes where it stopped; pass
``--overwrite`` to cut them again. Skipping goes by tile name, so resuming needs the
same settings (``--size``, ``--step``, ``--min-size`` and ``--scale``).
"""

# Imports only pyvips, the standard library and traiNNer.dataset_files, so it
# starts quickly and its threads don't load torch.
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyvips

# Use the traiNNer next to this script, not an older installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from traiNNer.dataset_files import is_image_name, walk

# a temporary is named ".<tile name>" + this, in the tile's folder
PARTIAL = ".tile-partial"


@dataclass(frozen=True)
class Settings:
    size: int
    step: int
    min_size: int
    scale: int
    overwrite: bool


@dataclass(frozen=True)
class Job:
    src: Path
    out_dir: Path
    stem: str
    lr_src: Path | None = None
    lr_out_dir: Path | None = None


def vipsimfrompath(path: str) -> pyvips.Image:
    """Load an image as training does.

    Same as ``traiNNer.utils.img_util.vipsimfrompath`` for files on disk, copied so
    this script doesn't import torch.
    """
    img: Any = pyvips.Image.new_from_file(path, access="sequential", fail=True)
    if (
        img.get_typeof("icc-profile-data") != 0
        or img.format not in ("uchar", "ushort")
        or img.bands not in (1, 3, 4)
        or img.interpretation not in ("srgb", "b-w", "rgb16", "grey16")
    ):
        depth = 16 if img.format in ["ushort", "short"] else 8
        img = img.icc_transform("srgb", depth=depth)
    return img


def starts(length: int, size: int, step: int, min_size: int) -> list[int]:
    """Tile start positions along one side of ``length`` pixels."""
    if length < size:
        return []
    out = list(range(0, length - size + 1, step))
    if length - (out[-1] + size) > min_size:
        out.append(length - size)
    return out


def tile_name(folder: Path, stem: str, index: int) -> Path:
    return folder / f"{stem}_s{index:03d}.png"


def save(img: Any, dst: Path) -> None:
    """Save as PNG to a temporary beside ``dst`` and rename it to ``dst`` when
    complete, so a stopped run never leaves a partial tile under the final name."""
    if img.format == "ushort":
        interpretation = "rgb16" if img.bands >= 3 else "grey16"
    else:
        interpretation = "srgb" if img.bands >= 3 else "b-w"
    tmp = dst.with_name(f".{dst.name}{PARTIAL}")
    try:
        img.copy(interpretation=interpretation).pngsave(str(tmp))
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def tile_image(job: Job, s: Settings) -> tuple[int, int] | None:
    """Cut one image (and its LR image) into tiles.

    Returns the tiles written and the tiles skipped because they exist, or None
    when the image is smaller than one tile. Raises ValueError when the LR image
    isn't ``scale`` times smaller.
    """
    # the headers give the sizes without decoding the pixels
    hr: Any = pyvips.Image.new_from_file(str(job.src))
    w, h = hr.width, hr.height
    if job.lr_src is not None:
        lr_head: Any = pyvips.Image.new_from_file(str(job.lr_src))
        lw, lh = lr_head.width, lr_head.height
        if (lw * s.scale, lh * s.scale) != (w, h):
            raise ValueError(
                f"HR is {w}x{h} but LR is {lw}x{lh}, not {s.scale} times smaller"
            )
    boxes = [
        (x, y)
        for y in starts(h, s.size, s.step, s.min_size)
        for x in starts(w, s.size, s.step, s.min_size)
    ]
    if not boxes:
        return None
    todo = []
    for index, box in enumerate(boxes, 1):
        dst = tile_name(job.out_dir, job.stem, index)
        lr_dst = None
        if job.lr_out_dir is not None:
            lr_dst = tile_name(job.lr_out_dir, job.stem, index)
        if s.overwrite or not dst.exists() or (lr_dst and not lr_dst.exists()):
            todo.append((box, dst, lr_dst))
    if not todo:
        return 0, len(boxes)

    # decoded once into memory, since the tiles are read in any order
    hr = vipsimfrompath(str(job.src)).copy_memory()
    job.out_dir.mkdir(parents=True, exist_ok=True)
    lr: Any = None
    if job.lr_src is not None and job.lr_out_dir is not None:
        lr = vipsimfrompath(str(job.lr_src)).copy_memory()
        job.lr_out_dir.mkdir(parents=True, exist_ok=True)
    lsize = s.size // s.scale
    for (x, y), dst, lr_dst in todo:
        save(hr.crop(x, y, s.size, s.size), dst)
        if lr is not None and lr_dst is not None:
            save(lr.crop(x // s.scale, y // s.scale, lsize, lsize), lr_dst)
    return len(todo), len(boxes) - len(todo)


def list_images(root: Path) -> tuple[dict[str, list[Path]], int]:
    """Images below ``root`` by their relative stem (``sub/a`` for ``sub/a.png``),
    and the number of other files. Files and folders whose name starts with a dot
    are left out, as training leaves them out."""
    images: dict[str, list[Path]] = {}
    others = 0
    for folder, files in walk(root):
        for name in files:
            if not is_image_name(name):
                others += 1
                continue
            path = Path(folder, name)
            stem = path.relative_to(root).with_suffix("").as_posix()
            # a.png and A.png are one name on Windows
            images.setdefault(os.path.normcase(stem), []).append(path)
    return dict(sorted(images.items())), others


def remove_partials(root: Path) -> None:
    """Delete the temporaries a stopped run left below ``root``."""
    for folder, _, files in os.walk(root):
        for name in files:
            if name.startswith(".") and name.endswith(PARTIAL):
                Path(folder, name).unlink(missing_ok=True)


def reason(exc: Exception) -> str:
    """The first line of an error; for libvips errors, of its detail."""
    text = str(exc)
    if isinstance(exc, pyvips.Error) and exc.detail and exc.detail.strip():
        text = exc.detail
    return (text.strip().splitlines() or [type(exc).__name__])[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cut every image in a folder into tiles saved as PNG, keeping "
        "subfolders. With --lr, cut the matching LR images at the matching positions."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="folder of (HR) images"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="folder for the tiles"
    )
    parser.add_argument(
        "--size", type=int, required=True, help="tile width and height, in HR pixels"
    )
    parser.add_argument(
        "--step",
        type=int,
        help="distance between the starts of neighboring tiles, in HR pixels "
        "(default: --size, so tiles don't overlap)",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=0,
        help="leftover strips at the right and bottom edges this many pixels wide "
        "or narrower are dropped; wider ones get one more tile flush with the edge "
        "(default: 0)",
    )
    paired = parser.add_argument_group("paired datasets")
    paired.add_argument(
        "--lr", type=Path, help="folder of LR images that pair with --input"
    )
    paired.add_argument("--lr-output", type=Path, help="folder for the LR tiles")
    paired.add_argument(
        "--scale", type=int, help="how many times larger the HR images are than the LR"
    )
    paired.add_argument(
        "--filename-tmpl",
        default="{}",
        help="name of each LR file, with {} standing for the HR file's name without "
        "extension, such as {}x4 (default: {}). LR tiles get the HR name",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="threads that cut images (default: the number of CPUs)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="cut tiles that already exist again (without it they're skipped)",
    )
    args = parser.parse_args(argv)

    step = args.step if args.step is not None else args.size
    is_paired = args.lr is not None
    if args.size < 1 or step < 1 or args.workers < 1 or args.min_size < 0:
        parser.error(
            "--size, --step and --workers must be at least 1, --min-size at least 0"
        )
    if not args.input.is_dir():
        parser.error(f"input folder not found: {args.input}")
    if is_paired:
        if args.lr_output is None or args.scale is None:
            parser.error("--lr needs --lr-output and --scale")
        if not args.lr.is_dir():
            parser.error(f"LR folder not found: {args.lr}")
        if args.scale < 1:
            parser.error("--scale must be at least 1")
        if args.size % args.scale or step % args.scale:
            parser.error(
                f"--size and --step must be multiples of --scale ({args.scale}), so "
                "LR tiles start on whole pixels"
            )
        if "{}" not in args.filename_tmpl:
            parser.error(f"--filename-tmpl {args.filename_tmpl!r} needs a {{}}")
        if args.output.resolve() == args.lr_output.resolve():
            parser.error(
                "--output and --lr-output must be different folders: HR and LR "
                "tiles have the same names, so the LR tiles would replace the HR ones"
            )
    elif args.lr_output is not None or args.scale is not None:
        parser.error("--lr-output and --scale are for paired datasets, with --lr")
    inputs = [args.input] + ([args.lr] if is_paired else [])
    outputs = [args.output] + ([args.lr_output] if is_paired else [])
    for out in outputs:
        for folder in inputs:
            out_root, in_root = out.resolve(), folder.resolve()
            if out_root == in_root or in_root in out_root.parents:
                parser.error(
                    f"the output folder {out} must be outside the input folder "
                    f"{folder}: a second run would cut the tiles into tiles"
                )

    hr_images, others = list_images(args.input)
    if not hr_images:
        print(f"No images found in {args.input}", file=sys.stderr)
        return 1
    lr_images: dict[str, list[Path]] = {}
    if is_paired:
        lr_images, lr_others = list_images(args.lr)
        others += lr_others
    clashes = [p for p in (*hr_images.values(), *lr_images.values()) if len(p) > 1]
    if clashes:
        print("These images have the same name; keep one of each:", file=sys.stderr)
        for paths in clashes:
            print("  " + ", ".join(map(str, paths)), file=sys.stderr)
        return 2

    jobs: list[Job] = []
    hr_only: list[Path] = []
    paired_lr: set[str] = set()
    for (src,) in hr_images.values():
        stem = src.relative_to(args.input).with_suffix("").as_posix()
        folder, _, name = stem.rpartition("/")
        out_dir = args.output / folder
        if args.lr_output is None:
            jobs.append(Job(src, out_dir, name))
            continue
        lr_name = args.filename_tmpl.format(name)
        lr_key = os.path.normcase(f"{folder}/{lr_name}" if folder else lr_name)
        if lr_key not in lr_images:
            hr_only.append(src)
            continue
        paired_lr.add(lr_key)
        jobs.append(
            Job(src, out_dir, name, lr_images[lr_key][0], args.lr_output / folder)
        )
    lr_only = [p for key, (p,) in lr_images.items() if key not in paired_lr]

    for out in outputs:
        if out.is_dir():
            remove_partials(out)
    settings = Settings(args.size, step, args.min_size, args.scale or 1, args.overwrite)
    written = existing = images = 0
    small: list[Path] = []
    failed: list[str] = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(tile_image, job, settings) for job in jobs]
        for done, (job, future) in enumerate(zip(jobs, futures, strict=True), 1):
            try:
                result = future.result()
            except (pyvips.Error, OSError, ValueError) as exc:
                failed.append(f"{job.src}: {reason(exc)}")
                continue
            if result is None:
                small.append(job.src)
            else:
                images += 1
                written += result[0]
                existing += result[1]
            if done % 500 == 0:
                print(f"{done}/{len(jobs)} images processed", flush=True)

    tiles = "tile pairs" if is_paired else "tiles"
    print(
        f"{images} images tiled: {written} {tiles} written, {existing} skipped "
        "because they exist"
        + (" (--overwrite cuts them again)" if existing else "")
        + "."
    )
    for title, items in (
        (f"Smaller than one tile ({args.size}x{args.size}), skipped", small),
        ("HR images without an LR image, skipped", hr_only),
        ("LR images without an HR image, skipped", lr_only),
        ("Failed", failed),
    ):
        if items:
            print(f"{title} ({len(items)}):")
            for item in items:
                print(f"  {item}")
    if others:
        print(f"Files skipped because they aren't images: {others}")
    if not images:
        print("No image could be tiled.", file=sys.stderr)
        return 1
    return 1 if failed or hr_only or lr_only else 0


if __name__ == "__main__":
    sys.exit(main())
