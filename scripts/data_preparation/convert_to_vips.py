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

# This script imports only pyvips, the standard library and traiNNer.dataset_files.
# On Windows each worker re-imports it, and importing the rest of traiNNer would load
# torch in every worker, about 1.8 GiB of commit memory each (and about 9 s before
# --help prints).
import argparse
import math
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pyvips

# Use the traiNNer next to this script, not an older installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from traiNNer.dataset_files import VIPS_EXTS, is_image_name, walk

# ProcessPoolExecutor raises ValueError above this many workers on Windows.
WINDOWS_MAX_WORKERS = 61

CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def usable_cpus() -> int | None:
    """Logical CPUs this process may run on.

    Same as ``traiNNer.utils.config_lint.usable_cpus`` (a test checks they agree),
    copied so that not even the parent process imports torch.
    """
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        cpus = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count()
    try:
        quota, period = CGROUP_CPU_MAX.read_text().split()[:2]
        if quota != "max":
            limit = max(math.ceil(int(quota) / int(period)), 1)
            cpus = min(cpus, limit) if cpus else limit
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return cpus


def clamp_workers(workers: int) -> int:
    workers = max(workers, 1)
    if sys.platform == "win32":
        workers = min(workers, WINDOWS_MAX_WORKERS)
    return workers


def vipsimfrompath(path: str) -> pyvips.Image:
    """Load an image as training does.

    Same as ``traiNNer.utils.img_util.vipsimfrompath`` (a test checks they agree),
    copied so the worker processes don't import torch.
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


def destination_key(dst: Path) -> str:
    """A key that's equal for two paths naming the same file.

    Windows and macOS volumes are case-insensitive by default, so names that differ
    only by case collide there.
    """
    key = os.path.normcase(dst)
    return key.lower() if sys.platform in ("win32", "darwin") else key


def find_sources(input_dir: Path, output_dir: Path) -> list[tuple[Path, Path]]:
    """Image files under input_dir, each with its .v destination.

    Skips files and folders whose name starts with a dot (such as macOS ``._x.png``
    files), which the training loader skips too, and files that are ``.v`` already.
    Raises ValueError when two sources share a destination, such as ``a.png`` and
    ``a.jpg``: only one could be kept, and HR and LR folders could keep different
    ones and mispair.
    """
    jobs = []
    by_dst: dict[str, list[Path]] = defaultdict(list)
    for folder, names in walk(input_dir):
        for name in names:
            if not is_image_name(name) or name.lower().endswith(VIPS_EXTS):
                continue
            src = Path(folder, name)
            dst = (output_dir / src.relative_to(input_dir)).with_suffix(".v")
            by_dst[destination_key(dst)].append(src)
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

    if not args.input.is_dir():
        sys.exit(f"Input folder not found: {args.input}")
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
    broken: BrokenProcessPool | None = None
    try:
        with ProcessPoolExecutor(max_workers=clamp_workers(args.workers)) as pool:
            futures = [pool.submit(convert, src, dst, tmp_dir) for src, dst in jobs]
            for i, ((src, _), future) in enumerate(zip(jobs, futures, strict=True), 1):
                try:
                    future.result()
                except BrokenProcessPool as exc:
                    # every remaining file would fail the same way, so stop here
                    broken = exc
                    break
                except Exception as exc:  # noqa: BLE001 - reported in the summary
                    reason = str(exc).strip().splitlines() or [type(exc).__name__]
                    failed.append((src, reason[0]))
                if i % 500 == 0 or i == len(futures):
                    print(f"{i}/{len(futures)} processed")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if broken is None:
        print(f"{len(jobs) - len(failed)} converted, {len(failed)} failed.")
    if failed:
        print("These files could not be read and were skipped:")
        for src, reason in failed:
            print(f"  {src}: {reason}")
    if broken is not None:
        sys.exit(
            f"A conversion process stopped unexpectedly ({broken}). This can happen "
            "when the system runs low on memory; try fewer --workers. Files "
            "converted so far are kept, and running the same command again "
            "converts the rest."
        )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
