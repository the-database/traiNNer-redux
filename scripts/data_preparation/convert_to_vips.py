"""Convert an image folder to libvips' native ``.v`` format for faster training.

A ``.v`` file stores uncompressed pixels that libvips memory-maps, so the training
loader reads a crop without decoding the whole image, and all loader workers share one
copy in the OS page cache. Files are larger than PNG: about the raw pixel size.

Each image is converted the way training loads it (``vipsimfrompath``, which applies
any embedded ICC profile), so the pixels the loader sees are unchanged. The folder
structure and file stems are kept, so paired HR/LR folders still match. Convert both
the HR and LR folders, then point ``dataroot_gt``/``dataroot_lq`` at the new folders.

    python scripts/data_preparation/convert_to_vips.py datasets/train/hr datasets/train/hr_v

Existing outputs are skipped, so an interrupted run resumes where it stopped. After
the source images change, pass ``--overwrite`` to convert them all again.
"""

import argparse
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from traiNNer.utils.config_lint import usable_cpus
from traiNNer.utils.img_util import vipsimfrompath

IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".avif", ".jxl",
}  # fmt: skip

# ProcessPoolExecutor raises ValueError above this many workers on Windows.
WINDOWS_MAX_WORKERS = 61


def clamp_workers(workers: int) -> int:
    workers = max(workers, 1)
    if sys.platform == "win32":
        workers = min(workers, WINDOWS_MAX_WORKERS)
    return workers


def find_sources(input_dir: Path, output_dir: Path) -> list[tuple[Path, Path]]:
    """Image files under input_dir, each with its .v destination.

    Skips names starting with a dot (such as macOS ``._x.png`` files), which the
    training loader skips too. Raises ValueError when two sources share a
    destination, such as ``a.png`` and ``a.jpg``: only one could be kept, and HR and
    LR folders could keep different ones and mispair.
    """
    jobs = []
    by_dst: dict[str, list[Path]] = defaultdict(list)
    for src in sorted(input_dir.rglob("*")):
        if (
            src.name.startswith(".")
            or not src.is_file()
            or src.suffix.lower() not in IMAGE_EXTS
        ):
            continue
        dst = (output_dir / src.relative_to(input_dir)).with_suffix(".v")
        # normcase: names differing only by case collide on Windows
        by_dst[os.path.normcase(dst)].append(src)
        jobs.append((src, dst))
    duplicates = [srcs for srcs in by_dst.values() if len(srcs) > 1]
    if duplicates:
        lines = [
            (
                "These files would be converted to the same .v file. Rename or remove "
                "all but one of each group, in both the HR and LR folders:"
            )
        ]
        lines += [
            "  " + ", ".join(str(s.relative_to(input_dir)) for s in srcs)
            for srcs in duplicates
        ]
        raise ValueError("\n".join(lines))
    return jobs


def convert(src: Path, dst: Path, tmp_dir: Path) -> None:
    # Written in a folder beside the output, then renamed into place: the dataset
    # loader reads every file in the output folder, so an interrupted run must not
    # leave a partial image there. vipssave needs the .v extension.
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{os.getpid()}_{dst.name}"
    try:
        img: Any = vipsimfrompath(str(src))  # pyvips's methods are generated, untyped
        img.vipssave(str(tmp))
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an image folder to libvips .v files for faster training."
    )
    parser.add_argument("input", type=Path, help="folder of images")
    parser.add_argument("output", type=Path, help="folder for the .v files")
    parser.add_argument(
        "--workers", type=int, default=usable_cpus() or 1, help="processes to use"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="convert files whose .v output already exists, such as after the "
        "source images changed (without it, existing outputs are skipped)",
    )
    args = parser.parse_args()

    try:
        sources = find_sources(args.input, args.output)
    except ValueError as exc:
        sys.exit(str(exc))
    jobs = [(s, d) for s, d in sources if args.overwrite or not d.exists()]
    if not jobs:
        print(
            "Nothing to convert."
            + (
                " Every image already has a .v file; pass --overwrite to convert "
                "them again."
                if sources
                else ""
            )
        )
        return

    output = args.output.resolve()
    tmp_dir = output.parent / f".{output.name}.converting"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    failed: list[tuple[Path, str]] = []
    try:
        with ProcessPoolExecutor(max_workers=clamp_workers(args.workers)) as pool:
            futures = [pool.submit(convert, src, dst, tmp_dir) for src, dst in jobs]
            for i, ((src, _), future) in enumerate(zip(jobs, futures, strict=True), 1):
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001 - reported in the summary
                    reason = str(exc).strip().splitlines() or [type(exc).__name__]
                    failed.append((src, reason[0]))
                if i % 500 == 0 or i == len(futures):
                    print(f"{i}/{len(futures)} processed")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"{len(jobs) - len(failed)} converted, {len(failed)} failed.")
    if failed:
        print("These files could not be read and were skipped:")
        for src, reason in failed:
            print(f"  {src}: {reason}")
        sys.exit(1)


if __name__ == "__main__":
    main()
