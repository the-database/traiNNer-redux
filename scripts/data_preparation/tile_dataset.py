"""Cut large images into tiles, so training reads less data per crop.

Training crops a small patch from each image it reads, and decoding a large PNG
to crop 256x256 pixels out of it is slow. Tiling the images once makes each read
small. Tiles of a few times the training patch size keep most of the variety:

    python scripts/data_preparation/tile_dataset.py --input datasets/train/hr --output datasets/train/hr_tiles --size 512

For a paired dataset, tile HR and LR together so the tiles still pair:

    python scripts/data_preparation/tile_dataset.py --input datasets/train/hr --output datasets/train/hr_tiles --lr datasets/train/lr --lr-output datasets/train/lr_tiles --scale 4 --size 512

``--size`` and ``--step`` are in HR pixels. Tiles start every ``--step`` pixels
from the top left corner (the default step equals the size, so tiles don't
overlap). When a strip at the right or bottom edge is left over, one more tile is
cut flush with that edge, overlapping its neighbor, so the whole image is used;
strips narrower than ``--min-size`` are dropped instead. Images smaller than one
tile are skipped and listed in the summary.

Tiles are named ``<name>_s001.png``, ``<name>_s002.png``, ... (row by row) in the
same subfolder as their image, and LR tiles get their HR image's name, so the two
tile folders pair with the default ``filename_tmpl``. Tiles are always saved as
PNG, which is lossless: JPEG and WebP inputs aren't compressed a second time.
Channels and bit depth are kept.

``--skip-flat T`` drops tiles whose luma has a standard deviation below T, in
8-bit levels (0-255): nearly blank tiles such as sky or a flat background teach a
model little. Luma is 0.299 R + 0.587 G + 0.114 B, alpha is ignored, and in paired
mode the HR tile decides and the LR tile is dropped with it.

Existing tiles are skipped, so an interrupted run resumes where it stopped; pass
``--overwrite`` to cut them again.
"""

# Imports only the standard library, numpy and pyvips, so worker processes don't
# load torch (see _common.py).
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyvips
from _common import (
    EXAMPLES,
    Listing,
    PoolBrokenError,
    Report,
    add_workers_argument,
    destination_key,
    list_folder,
    load_array,
    pair_names,
    pool_broken_message,
    run_jobs,
    save_array,
    split_images,
    stem_of,
)

SMALL = "Skipped: smaller than one tile"
FAILED = "Skipped: can't be tiled"
HR_ONLY = "Skipped: HR image without an LR image"
LR_ONLY = "Skipped: LR image without an HR image"
SAME_NAME = "Skipped: another file has the same name"
# groups that make the exit status 1: the tiles don't cover the dataset as given
FAILING = (FAILED, HR_ONLY, LR_ONLY, SAME_NAME)

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float64)


@dataclass(frozen=True)
class Settings:
    size: int
    step: int
    min_size: int
    scale: int
    skip_flat: float | None
    overwrite: bool


def starts(length: int, size: int, step: int, min_size: int) -> list[int]:
    """Tile start positions along one side of ``length`` pixels."""
    if length < size:
        return []
    out = list(range(0, length - size + 1, step))
    leftover = length - (out[-1] + size)
    if leftover > 0 and leftover >= min_size:
        out.append(length - size)
    return out


def tile_boxes(width: int, height: int, s: Settings) -> list[tuple[int, int]]:
    """Top left corners ``(x, y)`` of the tiles of an image, row by row."""
    return [
        (x, y)
        for y in starts(height, s.size, s.step, s.min_size)
        for x in starts(width, s.size, s.step, s.min_size)
    ]


def flatness(tile: np.ndarray) -> float:
    """Standard deviation of the tile's luma, in 8-bit levels."""
    pixels = tile.astype(np.float64)
    if tile.dtype == np.uint16:
        pixels /= 257
    luma = pixels[:, :, :3] @ LUMA if tile.shape[2] >= 3 else pixels[:, :, 0]
    return float(luma.std())


def tile_name(dst_dir: Path, stem: str, index: int) -> Path:
    return dst_dir / f"{stem}_s{index:03d}.png"


def tile_image(
    hr_src: Path,
    hr_dir: Path,
    stem: str,
    s: Settings,
    lr_src: Path | None = None,
    lr_dir: Path | None = None,
) -> tuple[int, int, int] | None:
    """Cut one image (and its LR image) into tiles.

    Returns tiles written, tiles skipped because they exist, and tiles dropped by
    ``--skip-flat``, or None when the image is smaller than one tile. Raises
    ValueError when the LR image isn't ``scale`` times smaller.
    """
    hr = load_array(hr_src)
    h, w = hr.shape[:2]
    lr = None
    if lr_src is not None:
        lr = load_array(lr_src)
        lh, lw = lr.shape[:2]
        if (lw * s.scale, lh * s.scale) != (w, h):
            raise ValueError(
                f"HR is {w}x{h} but LR is {lw}x{lh}, not {s.scale} times smaller"
            )
    boxes = tile_boxes(w, h, s)
    if not boxes:
        return None
    written = existing = flat = 0
    lsize = s.size // s.scale
    for index, (x, y) in enumerate(boxes, 1):
        tile = hr[y : y + s.size, x : x + s.size]
        if s.skip_flat is not None and flatness(tile) < s.skip_flat:
            flat += 1
            continue
        hr_dst = tile_name(hr_dir, stem, index)
        lr_dst = tile_name(lr_dir, stem, index) if lr_dir is not None else None
        if not s.overwrite and hr_dst.exists() and (lr_dst is None or lr_dst.exists()):
            existing += 1
            continue
        save_array(tile, hr_dst)
        if lr is not None and lr_dst is not None:
            lx, ly = x // s.scale, y // s.scale
            save_array(lr[ly : ly + lsize, lx : lx + lsize], lr_dst)
        written += 1
    return written, existing, flat


def count_tiles(path: Path, s: Settings) -> int:
    """Tiles an image gives, from its header only (for --dry-run)."""
    img: Any = pyvips.Image.new_from_file(str(path))
    return len(tile_boxes(img.width, img.height, s))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cut every image in a folder into tiles saved as PNG, keeping "
        "subfolders. With --lr, cut the matching LR images into matching tiles.",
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
        "(default: --size, so tiles don't overlap; smaller values overlap them)",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=0,
        help="leftover strips at the right and bottom edges narrower than this many "
        "pixels are dropped; wider ones get one more tile flush with the edge, "
        "overlapping its neighbor (default: 0, every leftover strip gets a tile)",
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
        "extension, such as {}x4 for DIV2K (default: {}). LR tiles get the HR name",
    )
    parser.add_argument(
        "--skip-flat",
        type=float,
        metavar="T",
        help="drop tiles whose luma has a standard deviation below T, in 8-bit "
        "levels (0-255); for example 2 drops nearly blank tiles. Off by default",
    )
    add_workers_argument(parser)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="cut tiles that already exist again (without it they're skipped)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="count the tiles from the image headers without writing them "
        "(--skip-flat isn't applied, since it needs the pixels)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=f"list every file in the summary (default: the first {EXAMPLES} of each kind)",
    )
    args = parser.parse_args()

    step = args.step if args.step is not None else args.size
    is_paired = args.lr is not None
    if args.size < 1 or step < 1 or args.min_size < 0:
        parser.error("--size and --step must be at least 1, --min-size at least 0")
    if not args.input.is_dir():
        parser.error(f"input folder not found: {args.input}")
    if args.output.resolve() == args.input.resolve():
        parser.error("--output must be a different folder from --input")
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
        if args.lr_output.resolve() in (args.output.resolve(), args.lr.resolve()):
            parser.error("--lr-output must differ from --output and --lr")
        if "{}" not in args.filename_tmpl:
            parser.error(f"--filename-tmpl {args.filename_tmpl!r} needs a {{}}")
    elif args.lr_output is not None or args.scale is not None:
        parser.error("--lr-output and --scale are for paired datasets, with --lr")
    if args.skip_flat is not None and args.skip_flat <= 0:
        parser.error("--skip-flat must be above 0")

    settings = Settings(
        args.size, step, args.min_size, args.scale or 1, args.skip_flat, args.overwrite
    )
    report = Report()
    hr_listing = list_folder(args.input)
    hr_images, others = split_images(hr_listing.names)
    for name in others:
        report.add("Skipped: not an image file", str(hr_listing.path(name)))
    for name in hr_listing.broken:
        report.add("Skipped: hidden file or broken link", str(hr_listing.path(name)))

    # (hr name, lr name or None)
    sources: list[tuple[str, str | None]]
    lr_listing: Listing | None = None
    if is_paired:
        lr_listing = list_folder(args.lr)
        lr_images, _ = split_images(lr_listing.names)
        pairing = pair_names(lr_images, hr_images, args.filename_tmpl)
        for name in pairing.hr_only:
            report.add(HR_ONLY, str(hr_listing.path(name)))
        for name in pairing.lr_only:
            report.add(LR_ONLY, str(lr_listing.path(name)))
        for name, kept in pairing.hr_shadowed + pairing.lr_shadowed:
            report.add(SAME_NAME, f"{name} ({kept} is used)")
        sources = [(hr, lr) for lr, hr in pairing.pairs]
    else:
        sources = [(name, None) for name in hr_images]

    # two images with one stem (a.png, a.jpg) would write the same tiles
    by_key: dict[str, list[str]] = {}
    for hr_name, _ in sources:
        by_key.setdefault(destination_key(stem_of(hr_name)), []).append(hr_name)
    clashes = [names for names in by_key.values() if len(names) > 1]
    if clashes:
        print(
            "These images would write the same tiles. Rename or remove all but one of "
            "each group:",
            file=sys.stderr,
        )
        for names in clashes:
            print("  " + ", ".join(names), file=sys.stderr)
        return 2

    def out_dir(root: Path, name: str) -> Path:
        return root.joinpath(*name.split("/")[:-1])

    lr_output = Path(args.lr_output or args.output)
    jobs = []
    for hr_name, lr_name in sources:
        stem = stem_of(hr_name).split("/")[-1]
        job: tuple[Any, ...] = (
            hr_listing.path(hr_name),
            out_dir(args.output, hr_name),
            stem,
            settings,
        )
        if lr_name is not None and lr_listing is not None:
            job += (lr_listing.path(lr_name), out_dir(lr_output, hr_name))
        jobs.append(job)
    limit = None if args.verbose else EXAMPLES

    if args.dry_run:
        total = 0
        for job in jobs:
            try:
                count = count_tiles(job[0], settings)
            except pyvips.Error:
                report.add("Can't be read", str(job[0]))
                continue
            if count == 0:
                report.add(SMALL, str(job[0]))
            total += count
        print(
            f"Dry run: {len(jobs)} images would give {total} tiles"
            + (" (before --skip-flat)." if args.skip_flat is not None else ".")
        )
        if report:
            print(report.render(limit))
        return 0

    def failed(index: int, reason: str) -> None:
        report.add(FAILED, f"{jobs[index][0]}: {reason}")

    written = existing = flat = images = 0
    try:
        for i, result in run_jobs(tile_image, jobs, args.workers, failed):
            if result is None:
                report.add(SMALL, str(jobs[i][0]))
                continue
            w, e, f = result
            images += 1
            written += w
            existing += e
            flat += f
    except PoolBrokenError as exc:
        print(
            pool_broken_message(
                exc,
                "Tiles written so far are kept, and running the same command again "
                "cuts the rest.",
            ),
            file=sys.stderr,
        )
        return 1

    tiles = "tile pairs" if is_paired else "tiles"
    line = f"{images} images tiled: {written} {tiles} written"
    line += f", {existing} skipped because they exist"
    if existing:
        line += " (--overwrite cuts them again)"
    if args.skip_flat is not None:
        line += (
            f", {flat} dropped as flat (luma standard deviation below {args.skip_flat})"
        )
    print(line + ".")
    if report:
        print(report.render(limit))
    return 1 if any(g in report.groups for g in FAILING) else 0


if __name__ == "__main__":
    sys.exit(main())
