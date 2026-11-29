import posixpath
from concurrent.futures import ThreadPoolExecutor
from os import path as osp

import numpy as np

from traiNNer.utils import get_root_logger, scandir
from traiNNer.utils.zip_util import (
    common_root_prefix,
    is_zip_archive,
    list_zip_members,
    make_zip_path,
)


def _join_root_and_rel(root: str, rel: str, is_zip: bool | None = None) -> str:
    if is_zip is None:
        is_zip = is_zip_archive(root)
    if is_zip:
        return make_zip_path(root, rel)
    return osp.join(root, rel)


def _strip_prefix(name: str, prefix: str | None) -> str:
    norm = name.replace("\\", "/")
    if prefix and norm.startswith(prefix):
        return norm[len(prefix) :]
    return norm


def check_missing_paths(missing_from_paths: set[str], key: str, folder: str) -> None:
    if len(missing_from_paths) == 0:
        return

    missing_subset = sorted(missing_from_paths)[:10]
    raise ValueError(
        f"{len(missing_from_paths)} files are missing from {key}_paths ({folder}). The first few missing files are:\n"
        + "\n".join(missing_subset)
    )


def generate_frame_indices(
    crt_idx: int, max_frame_num: int, num_frames: int, padding: str = "reflection"
) -> list[int]:
    """Generate an index list for reading `num_frames` frames from a sequence
    of images.

    Args:
        crt_idx (int): Current center index.
        max_frame_num (int): Max number of the sequence of images (from 1).
        num_frames (int): Reading num_frames frames.
        padding (str): Padding mode, one of
            'replicate' | 'reflection' | 'reflection_circle' | 'circle'
            Examples: current_idx = 0, num_frames = 5
            The generated frame indices under different padding mode:
            replicate: [0, 0, 0, 1, 2]
            reflection: [2, 1, 0, 1, 2]
            reflection_circle: [4, 3, 0, 1, 2]
            circle: [3, 4, 0, 1, 2]

    Returns:
        list[int]: A list of indices.
    """
    assert num_frames % 2 == 1, "num_frames should be an odd number."
    assert padding in (
        "replicate",
        "reflection",
        "reflection_circle",
        "circle",
    ), f"Wrong padding mode: {padding}."

    max_frame_num = max_frame_num - 1  # start from 0
    num_pad = num_frames // 2

    indices = []
    for i in range(crt_idx - num_pad, crt_idx + num_pad + 1):
        if i < 0:
            if padding == "replicate":
                pad_idx = 0
            elif padding == "reflection":
                pad_idx = -i
            elif padding == "reflection_circle":
                pad_idx = crt_idx + num_pad - i
            else:
                pad_idx = num_frames + i
        elif i > max_frame_num:
            if padding == "replicate":
                pad_idx = max_frame_num
            elif padding == "reflection":
                pad_idx = max_frame_num * 2 - i
            elif padding == "reflection_circle":
                pad_idx = (crt_idx - num_pad) - (i - max_frame_num)
            else:
                pad_idx = i - num_frames
        else:
            pad_idx = i
        indices.append(pad_idx)
    return indices


def paired_paths_from_lmdb(
    folders: tuple[list[str], list[str]], keys: tuple[str, str]
) -> list[dict[str, str]]:
    """Generate paired paths from LMDB files for multiple folder pairs, optimized for large datasets.

    Args:
        folders (tuple[list[str], list[str]]): Two lists of folder paths.
            The first list is for input folders, and the second is for GT folders.
        keys (tuple[list[str], list[str]]): Two lists of keys identifying folders.
            The first list corresponds to input folders, and the second to GT folders.
            Note that these keys are different from LMDB keys.

    Returns:
        list[dict[str, str]]: A list of dictionaries containing paired LMDB paths.
    """
    input_folders, gt_folders = folders
    input_key, gt_key = keys
    paired_paths = []

    assert len(input_folders) == len(gt_folders), (
        "The lengths of input_folders and gt_folders must be the same."
    )

    def process_folder_pair(
        input_folder: str, gt_folder: str, input_key: str, gt_key: str
    ) -> list[dict[str, str]]:
        if not (input_folder.endswith(".lmdb") and gt_folder.endswith(".lmdb")):
            raise ValueError(
                f"{input_key} folder and {gt_key} folder should both be in LMDB formats. "
                f"Received {input_key}: {input_folder}; {gt_key}: {gt_folder}"
            )

        input_meta_file = osp.join(input_folder, "meta_info.txt")
        gt_meta_file = osp.join(gt_folder, "meta_info.txt")

        with open(input_meta_file) as fin_input, open(gt_meta_file) as fin_gt:
            input_lmdb_keys = {line.split(".")[0] for line in fin_input}
            gt_lmdb_keys = {line.split(".")[0] for line in fin_gt}

        if input_lmdb_keys != gt_lmdb_keys:
            raise ValueError(
                f"Keys in {input_key}_folder and {gt_key}_folder are different."
            )

        return [
            {f"{input_key}_path": lmdb_key, f"{gt_key}_path": lmdb_key}
            for lmdb_key in sorted(input_lmdb_keys)
        ]

    with ThreadPoolExecutor() as executor:
        future_paths = executor.map(
            process_folder_pair,
            input_folders,
            gt_folders,
            input_key,
            gt_key,
        )

        for paths in future_paths:
            paired_paths.extend(paths)

    return paired_paths


def paired_paths_from_meta_info_file(
    folders: tuple[list[str], list[str]],
    keys: tuple[str, str],
    meta_info_file: str,
    filename_tmpl: str,
) -> list[dict[str, str]]:
    """Generate paired paths from a meta information file.

    Each line in the meta information file contains the image names and
    image shape (usually for gt), separated by white space.

    Example of a meta information file:
    ```
    0001_s001.png (480,480,3)
    0001_s002.png (480,480,3)
    ```

    Args:
        folders (tuple[list[str], list[str]]): Two lists of folder paths.
            The first list is for input folders, and the second is for GT folders.
        keys (tuple[list[str], list[str]]): Two lists of keys identifying folders.
            The first list corresponds to input folders, and the second to GT folders.
        meta_info_file (str): Path to the meta information file.
        filename_tmpl (str): Template for each filename. Note that the
            template excludes the file extension. Usually the filename_tmpl is
            for files in the input folders.

    Returns:
        list[dict[str, str]]: A list of dictionaries containing paired paths.
    """
    input_folders, gt_folders = folders
    input_key, gt_key = keys
    paired_paths = []

    assert len(input_folders) == len(gt_folders), (
        "The lengths of input_folders and gt_folders must be the same."
    )

    with open(meta_info_file) as fin:
        gt_names = [line.strip().split(" ")[0] for line in fin]

    def process_paths(
        input_folder: str, gt_folder: str, input_key: str, gt_key: str
    ) -> list[dict[str, str]]:
        paths = []
        for gt_name in gt_names:
            basename, ext = osp.splitext(osp.basename(gt_name))
            input_name = f"{filename_tmpl.format(basename)}{ext}"
            input_path = osp.join(input_folder, input_name)
            gt_path = osp.join(gt_folder, gt_name)
            paths.append({f"{input_key}_path": input_path, f"{gt_key}_path": gt_path})
        return paths

    with ThreadPoolExecutor() as executor:
        results = executor.map(
            process_paths, input_folders, gt_folders, input_key, gt_key
        )

    for res in results:
        paired_paths.extend(res)

    return paired_paths


def paired_paths_from_folder(
    folders: tuple[list[str], list[str]],
    keys: tuple[str, str],
    filename_tmpl: str,
) -> list[dict[str, str]]:
    """Generate paired paths from multiple folders.

    Args:
        folders (tuple[list[str], list[str]]): Two lists of folder paths.
            The first list is for input folders, and the second is for GT folders.
        keys (tuple[list[str], list[str]]): Two lists of keys identifying folders.
            The first list corresponds to input folders, and the second to GT folders.
        filename_tmpl (str): Template for each filename. Note that the template
            excludes the file extension. Usually, the filename_tmpl is for files
            in the input folders.

    Returns:
        list[dict[str, str]]: A list of dictionaries containing paired paths.
    """
    input_folders, gt_folders = folders
    input_key, gt_key = keys
    paired_paths = []

    input_is_zip = [is_zip_archive(f) for f in input_folders]
    gt_is_zip = [is_zip_archive(f) for f in gt_folders]

    def scan_folder(args: tuple[str, bool]) -> list[str]:
        folder, is_zip = args
        if is_zip:
            return list_zip_members(folder)
        return list(scandir(folder, recursive=True))

    with ThreadPoolExecutor() as executor:
        folder_scans = list(
            executor.map(
                scan_folder,
                list(
                    zip(
                        input_folders + gt_folders,
                        input_is_zip + gt_is_zip,
                        strict=True,
                    )
                ),
            )
        )

    input_scans = folder_scans[: len(input_folders)]
    gt_scans = folder_scans[len(input_folders) :]

    for (
        input_folder,
        gt_folder,
        is_in_zip,
        is_gt_zip,
        input_names,
        gt_names,
    ) in zip(
        input_folders,
        gt_folders,
        input_is_zip,
        gt_is_zip,
        input_scans,
        gt_scans,
        strict=False,
    ):
        if input_folder == gt_folder:
            logger = get_root_logger()
            logger.warning(
                "%s and %s datasets have the same path, this may be unintentional: %s",
                input_key,
                gt_key,
                gt_folder,
            )

        input_prefix = common_root_prefix(input_names) if is_in_zip else None
        gt_prefix = common_root_prefix(gt_names) if is_gt_zip else None
        if input_prefix and not is_gt_zip:
            gt_folder_root = common_root_prefix(
                [name.replace("\\", "/") for name in gt_names]
            )
            if gt_folder_root == input_prefix:
                input_prefix = None
        if gt_prefix and not is_in_zip:
            in_folder_root = common_root_prefix(
                [name.replace("\\", "/") for name in input_names]
            )
            if in_folder_root == gt_prefix:
                gt_prefix = None

        gt_stem_to_name: dict[str, str] = {
            osp.splitext(_strip_prefix(f, gt_prefix))[0]: f for f in gt_names
        }
        input_stem_to_name: dict[str, str] = {
            osp.splitext(_strip_prefix(f, input_prefix))[0]: f for f in input_names
        }

        gt_stems = set(gt_stem_to_name.keys())
        input_stems = set(input_stem_to_name.keys())

        if filename_tmpl == "{}":
            missing_from_gt = input_stems - gt_stems
            missing_from_input = gt_stems - input_stems

            check_missing_paths(missing_from_gt, gt_key, gt_folder)
            check_missing_paths(missing_from_input, input_key, input_folder)

            assert len(input_stems) == len(gt_stems), (
                f"{input_key} and {gt_key} datasets have different number of images: "
                f"{len(input_stems)}, {len(gt_stems)}."
            )

            for stem in sorted(gt_stems):
                paired_paths.append(
                    {
                        f"{input_key}_path": _join_root_and_rel(
                            input_folder, input_stem_to_name[stem], is_zip=is_in_zip
                        ),
                        f"{gt_key}_path": _join_root_and_rel(
                            gt_folder, gt_stem_to_name[stem], is_zip=is_gt_zip
                        ),
                    }
                )
        else:
            for gt_name in sorted(gt_names):
                gt_rel = _strip_prefix(gt_name, gt_prefix)
                gt_dir = posixpath.dirname(gt_rel)
                gt_basename = osp.splitext(posixpath.basename(gt_rel))[0]

                templated_basename = filename_tmpl.format(gt_basename)
                input_stem = (
                    f"{gt_dir}/{templated_basename}" if gt_dir else templated_basename
                )

                if input_stem in input_stem_to_name:
                    paired_paths.append(
                        {
                            f"{input_key}_path": _join_root_and_rel(
                                input_folder,
                                input_stem_to_name[input_stem],
                                is_zip=is_in_zip,
                            ),
                            f"{gt_key}_path": _join_root_and_rel(
                                gt_folder, gt_name, is_zip=is_gt_zip
                            ),
                        }
                    )

    return paired_paths


def paths_from_folder(folder: str) -> list[str]:
    """Generate paths from a folder or uncompressed (Store) ZIP archive.

    Args:
        folder (str): Folder path or ``.zip`` archive path.

    Returns:
        list[str]: Sorted list of file paths (or virtual ZIP paths).
    """
    if is_zip_archive(folder):
        return [make_zip_path(folder, rel) for rel in list_zip_members(folder)]
    paths = sorted(scandir(folder, recursive=True))
    paths = [osp.join(folder, path) for path in paths]
    return paths


def paths_from_lmdb(folders: list[str]) -> list[str]:
    """Generate flattened list of paths from multiple LMDB folders.

    Args:
        folders (list[str]): List of LMDB folder paths.

    Returns:
        list[str]: Flattened list of paths from all LMDB folders.
    """

    def process_folder(folder: str) -> list[str]:
        if not folder.endswith(".lmdb"):
            raise ValueError(f"Folder {folder} should be in LMDB format.")

        meta_info_file = osp.join(folder, "meta_info.txt")
        with open(meta_info_file) as fin:
            return [line.split(".")[0] for line in fin]

    with ThreadPoolExecutor() as executor:
        paths = [
            path
            for folder_paths in executor.map(process_folder, folders)
            for path in folder_paths
        ]

    return paths


def generate_gaussian_kernel(kernel_size: int = 13, sigma: float = 1.6) -> np.ndarray:
    """Generate Gaussian kernel used in `duf_downsample`.

    Args:
        kernel_size (int): Kernel size. Default: 13.
        sigma (float): Sigma of the Gaussian kernel. Default: 1.6.

    Returns:
        np.array: The Gaussian kernel.
    """
    from scipy.ndimage import filters

    kernel = np.zeros((kernel_size, kernel_size))
    # set element at the middle to one, a dirac delta
    kernel[kernel_size // 2, kernel_size // 2] = 1
    # gaussian-smooth the dirac, resulting in a gaussian filter
    return filters.gaussian_filter(kernel, sigma)  # type: ignore
