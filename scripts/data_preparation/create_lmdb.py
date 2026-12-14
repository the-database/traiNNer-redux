import argparse
import os
import sys
from os import path as osp
from pathlib import Path

# Use the traiNNer next to this script, not an older installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from traiNNer.dataset_files import VIPS_EXTS, is_image_name
from traiNNer.utils import scandir
from traiNNer.utils.lmdb_util import make_lmdb_from_files


def prepare_keys_folder(folder_path: str) -> tuple[list[str], list[str]]:
    """Prepare image path list and keys for any folder of images.

    Subfolders are included, and files and folders whose name starts with a dot
    are left out, as training leaves them out. The key is the path relative to
    folder_path, with ``/`` separators and without extension, the same name a
    folder dataset reports for the image.
    """
    print("Reading image path list ...")
    img_path_list = sorted(
        path for path in scandir(folder_path, recursive=True) if is_image_name(path)
    )
    if not img_path_list:
        raise SystemExit(f"No images found in {folder_path}.")
    vips_files = [path for path in img_path_list if path.lower().endswith(VIPS_EXTS)]
    if vips_files:
        raise SystemExit(
            f"{vips_files[0]}: libvips .v files can only be read from disk, "
            "convert them to PNG first."
        )
    keys = [osp.splitext(path)[0].replace(os.sep, "/") for path in img_path_list]

    seen: dict[str, str] = {}
    for path, key in zip(img_path_list, keys, strict=True):
        if key in seen:
            raise SystemExit(
                f"{seen[key]} and {path} would share the LMDB key {key}; rename one."
            )
        seen[key] = path
    return img_path_list, keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Pack a folder of images into an LMDB for io_backend type lmdb. The files "
            "are stored unchanged. "
            "For paired datasets, run it once for the HR folder and once for the LR "
            "folder: both folders need the same file names."
        )
    )
    parser.add_argument(
        "--input", required=True, help="Folder of images, subfolders included."
    )
    parser.add_argument(
        "--output", required=True, help="LMDB folder to create, ending in .lmdb."
    )
    args = parser.parse_args()

    if not osp.isdir(args.input):
        parser.error(f"{args.input} is not a folder")
    output = args.output.rstrip("/\\")
    if not output.lower().endswith(".lmdb"):
        parser.error("--output must end with .lmdb")
    img_path_list, keys = prepare_keys_folder(args.input)
    make_lmdb_from_files(args.input, output, img_path_list, keys)
