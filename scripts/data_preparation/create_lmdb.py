import argparse
import os
import sys
from os import path as osp

from traiNNer.utils import scandir
from traiNNer.utils.lmdb_util import make_lmdb_from_files, make_lmdb_from_imgs
from traiNNer.utils.zip_util import is_image_name


def prepare_keys_folder(folder_path: str) -> tuple[list[str], list[str]]:
    """Prepare image path list and keys for any folder of images.

    Subfolders are included. The key is the path relative to folder_path,
    with ``/`` separators and without extension, the same name a folder dataset
    reports for the image.
    """
    print("Reading image path list ...")
    img_path_list = sorted(
        path for path in scandir(folder_path, recursive=True) if is_image_name(path)
    )
    if not img_path_list:
        raise SystemExit(f"No images found in {folder_path}.")
    vips_files = [
        path for path in img_path_list if path.lower().endswith((".v", ".vips"))
    ]
    if vips_files:
        raise SystemExit(
            f"{vips_files[0]}: libvips .v files can only be read from disk, "
            "convert them to PNG first."
        )
    keys = [osp.splitext(path)[0].replace(os.sep, "/") for path in img_path_list]

    seen: dict[str, str] = {}
    for path, key in zip(img_path_list, keys, strict=True):
        if not key.isascii():
            raise SystemExit(f"LMDB keys must be ASCII, rename {path}.")
        if key in seen:
            raise SystemExit(
                f"{seen[key]} and {path} would share the LMDB key {key}; rename one."
            )
        seen[key] = path
    return img_path_list, keys


def create_lmdb_for_div2k() -> None:
    """Create lmdb files for DIV2K dataset.

    Usage:
        Before running this script, cut the images into tiles with `tile_dataset.py`.
        Typically, there are four folders to be processed for DIV2K dataset.

            * DIV2K_train_HR_sub
            * DIV2K_train_LR_bicubic/X2_sub
            * DIV2K_train_LR_bicubic/X3_sub
            * DIV2K_train_LR_bicubic/X4_sub

        Remember to modify opt configurations according to your settings.
    """
    # HR images
    folder_path = "datasets/DIV2K/DIV2K_train_HR_sub"
    lmdb_path = "datasets/DIV2K/DIV2K_train_HR_sub.lmdb"
    img_path_list, keys = prepare_keys_div2k(folder_path)
    make_lmdb_from_imgs(folder_path, lmdb_path, img_path_list, keys)

    # LRx2 images
    folder_path = "datasets/DIV2K/DIV2K_train_LR_bicubic/X2_sub"
    lmdb_path = "datasets/DIV2K/DIV2K_train_LR_bicubic_X2_sub.lmdb"
    img_path_list, keys = prepare_keys_div2k(folder_path)
    make_lmdb_from_imgs(folder_path, lmdb_path, img_path_list, keys)

    # LRx3 images
    folder_path = "datasets/DIV2K/DIV2K_train_LR_bicubic/X3_sub"
    lmdb_path = "datasets/DIV2K/DIV2K_train_LR_bicubic_X3_sub.lmdb"
    img_path_list, keys = prepare_keys_div2k(folder_path)
    make_lmdb_from_imgs(folder_path, lmdb_path, img_path_list, keys)

    # LRx4 images
    folder_path = "datasets/DIV2K/DIV2K_train_LR_bicubic/X4_sub"
    lmdb_path = "datasets/DIV2K/DIV2K_train_LR_bicubic_X4_sub.lmdb"
    img_path_list, keys = prepare_keys_div2k(folder_path)
    make_lmdb_from_imgs(folder_path, lmdb_path, img_path_list, keys)


def prepare_keys_div2k(folder_path: str) -> tuple[list[str], list[str]]:
    """Prepare image path list and keys for DIV2K dataset.

    Args:
        folder_path (str): Folder path.

    Returns:
        list[str]: Image path list.
        list[str]: Key list.
    """
    print("Reading image path list ...")
    img_path_list = sorted(scandir(folder_path, suffix="png", recursive=False))
    keys = [img_path.split(".png")[0] for img_path in sorted(img_path_list)]

    return img_path_list, keys


def create_lmdb_for_reds() -> None:
    """Create lmdb files for REDS dataset.

    Usage:
        Before run this script, please run :file:`merge_reds_train_val.py`.
        We take two folders for example:

            * train_sharp
            * train_sharp_bicubic

        Remember to modify opt configurations according to your settings.
    """
    # train_sharp
    folder_path = "datasets/REDS/train_sharp"
    lmdb_path = "datasets/REDS/train_sharp_with_val.lmdb"
    img_path_list, keys = prepare_keys_reds(folder_path)
    make_lmdb_from_imgs(
        folder_path, lmdb_path, img_path_list, keys, multiprocessing_read=True
    )

    # train_sharp_bicubic
    folder_path = "datasets/REDS/train_sharp_bicubic"
    lmdb_path = "datasets/REDS/train_sharp_bicubic_with_val.lmdb"
    img_path_list, keys = prepare_keys_reds(folder_path)
    make_lmdb_from_imgs(
        folder_path, lmdb_path, img_path_list, keys, multiprocessing_read=True
    )


def prepare_keys_reds(folder_path: str) -> tuple[list[str], list[str]]:
    """Prepare image path list and keys for REDS dataset.

    Args:
        folder_path (str): Folder path.

    Returns:
        list[str]: Image path list.
        list[str]: Key list.
    """
    print("Reading image path list ...")
    img_path_list = sorted(scandir(folder_path, suffix="png", recursive=True))
    keys = [v.split(".png")[0] for v in img_path_list]  # example: 000/00000000

    return img_path_list, keys


def create_lmdb_for_vimeo90k() -> None:
    """Create lmdb files for Vimeo90K dataset.

    Usage:
        Remember to modify opt configurations according to your settings.
    """
    # GT
    folder_path = "datasets/vimeo90k/vimeo_septuplet/sequences"
    lmdb_path = "datasets/vimeo90k/vimeo90k_train_GT_only4th.lmdb"
    train_list_path = "datasets/vimeo90k/vimeo_septuplet/sep_trainlist.txt"
    img_path_list, keys = prepare_keys_vimeo90k(folder_path, train_list_path, "gt")
    make_lmdb_from_imgs(
        folder_path, lmdb_path, img_path_list, keys, multiprocessing_read=True
    )

    # LQ
    folder_path = "datasets/vimeo90k/vimeo_septuplet_matlabLRx4/sequences"
    lmdb_path = "datasets/vimeo90k/vimeo90k_train_LR7frames.lmdb"
    train_list_path = "datasets/vimeo90k/vimeo_septuplet/sep_trainlist.txt"
    img_path_list, keys = prepare_keys_vimeo90k(folder_path, train_list_path, "lq")
    make_lmdb_from_imgs(
        folder_path, lmdb_path, img_path_list, keys, multiprocessing_read=True
    )


def prepare_keys_vimeo90k(
    folder_path: str, train_list_path: str, mode: str
) -> tuple[list[str], list[str]]:
    """Prepare image path list and keys for Vimeo90K dataset.

    Args:
        folder_path (str): Folder path.
        train_list_path (str): Path to the official train list.
        mode (str): One of 'gt' or 'lq'.

    Returns:
        list[str]: Image path list.
        list[str]: Key list.
    """
    print("Reading image path list ...")
    with open(train_list_path) as fin:
        train_list = [line.strip() for line in fin]

    img_path_list = []
    keys = []
    for line in train_list:
        folder, sub_folder = line.split("/")
        img_path_list.extend(
            [osp.join(folder, sub_folder, f"im{j + 1}.png") for j in range(7)]
        )
        keys.extend([f"{folder}/{sub_folder}/im{j + 1}" for j in range(7)])

    if mode == "gt":
        print("Only keep the 4th frame for the gt mode.")
        img_path_list = [v for v in img_path_list if v.endswith("im4.png")]
        keys = [v for v in keys if v.endswith("/im4")]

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
    parser.add_argument("--input", help="Folder of images, subfolders included.")
    parser.add_argument("--output", help="LMDB folder to create, ending in .lmdb.")
    parser.add_argument(
        "--dataset",
        type=str,
        help=(
            "Instead of --input/--output, convert one of the BasicSR layouts under "
            "datasets/: 'DIV2K', 'REDS' or 'Vimeo90K'."
        ),
    )
    args = parser.parse_args()

    if args.input is not None or args.output is not None:
        if args.input is None or args.output is None or args.dataset is not None:
            parser.error("use --input and --output together, without --dataset")
        if not osp.isdir(args.input):
            parser.error(f"{args.input} is not a folder")
        if not args.output.rstrip("/\\").endswith(".lmdb"):
            parser.error("--output must end with .lmdb")
        img_path_list, keys = prepare_keys_folder(args.input)
        make_lmdb_from_files(args.input, args.output.rstrip("/\\"), img_path_list, keys)
        sys.exit(0)

    if args.dataset is None:
        parser.error("give --input and --output, or --dataset")
    dataset = args.dataset.lower()
    if dataset == "div2k":
        create_lmdb_for_div2k()
    elif dataset == "reds":
        create_lmdb_for_reds()
    elif dataset == "vimeo90k":
        create_lmdb_for_vimeo90k()
    else:
        raise ValueError("Wrong dataset.")
