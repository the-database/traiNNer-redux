"""Convert an image folder to libvips' native ``.v`` format for faster training.

A ``.v`` file stores uncompressed pixels that libvips memory-maps, so the training
loader reads a crop without decoding the whole image, and all loader workers share one
copy in the OS page cache. Files are larger than PNG: about the raw pixel size.

Each image is converted the way training loads it (``vipsimfrompath``, which applies
any embedded ICC profile), so the pixels the loader sees are unchanged. The folder
structure and file stems are kept, so paired HR/LR folders still match. Convert both
the HR and LR folders, then point ``dataroot_gt``/``dataroot_lq`` at the new folders.

    python scripts/data_preparation/convert_to_vips.py datasets/train/hr datasets/train/hr_v
"""

import argparse
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from traiNNer.utils.img_util import vipsimfrompath

IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".avif", ".jxl",
}  # fmt: skip


def convert(src: Path, dst: Path, tmp_dir: Path) -> None:
    # Written in a folder beside the output, then renamed into place: the dataset
    # loader reads every file in the output folder, so an interrupted run must not
    # leave a partial image there. vipssave needs the .v extension.
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{os.getpid()}_{dst.name}"
    img: Any = vipsimfrompath(str(src))  # pyvips's methods are generated, untyped
    img.vipssave(str(tmp))
    os.replace(tmp, dst)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an image folder to libvips .v files for faster training."
    )
    parser.add_argument("input", type=Path, help="folder of images")
    parser.add_argument("output", type=Path, help="folder for the .v files")
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1, help="processes to use"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="convert files that already exist"
    )
    args = parser.parse_args()

    jobs = []
    for src in sorted(args.input.rglob("*")):
        if src.is_file() and src.suffix.lower() in IMAGE_EXTS:
            dst = (args.output / src.relative_to(args.input)).with_suffix(".v")
            if args.overwrite or not dst.exists():
                jobs.append((src, dst))
    if not jobs:
        print("Nothing to convert.")
        return

    output = args.output.resolve()
    tmp_dir = output.parent / f".{output.name}.converting"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(convert, src, dst, tmp_dir) for src, dst in jobs]
            for i, future in enumerate(futures, 1):
                future.result()
                if i % 500 == 0 or i == len(futures):
                    print(f"{i}/{len(futures)} converted")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
