import posixpath
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from os import path as osp

import numpy as np

from traiNNer.utils import get_root_logger, scandir
from traiNNer.utils.zip_util import (
    is_image_name,
    is_zip_archive,
    list_zip_members,
    make_zip_path,
    role_wrappers_match,
    wrapper_prefixes,
)


def _join_root_and_rel(root: str, rel: str, is_zip: bool | None = None) -> str:
    if is_zip is None:
        is_zip = is_zip_archive(root)
    if is_zip:
        return make_zip_path(root, rel)
    return osp.join(root, rel)


def strip_wrapper(names: list[str], prefix: str) -> list[tuple[str, str]]:
    """Return ``(relative_name, raw_name)`` for each name under ``prefix``.

    Relative names use ``/`` separators. Names outside ``prefix`` (stray files
    at the archive root) are dropped.
    """
    if not prefix:
        return [(name.replace("\\", "/"), name) for name in names]
    plen = len(prefix)
    return [(name[plen:], name) for name in names if name.startswith(prefix)]


def select_wrapper_prefixes(
    names: tuple[list[str], list[str]],
    roots: tuple[str, str],
    is_zip: tuple[bool, bool],
    score: Callable[[str, str], tuple[bool, int]],
) -> tuple[tuple[str, str], str]:
    """Choose wrapper folders to strip from two datasets before pairing them.

    ``score(prefix_a, prefix_b)`` returns ``(all_paired, pair_count)`` for names
    with those prefixes stripped. Unstripped names are kept whenever they pair
    completely. Otherwise wrapper folders of zip archives are stripped only
    when the two wrapper paths differ only in their HR/LR role (``hr/`` vs
    ``lr/``, ``train_HR/`` vs ``train_LR/``, ``HR/`` vs ``LR/x4/``; see
    :func:`role_wrappers_match`), and only if that pairs more files. Folders
    such as ``scene1/`` vs ``scene2/`` are never stripped, so archives holding
    different content still fail to pair.

    Returns the chosen ``(prefix_a, prefix_b)`` and a hint for error messages.
    """
    best = ("", "")
    best_score = score(*best)
    if best_score[0]:
        return best, ""

    options: list[list[str]] = []
    for side_names, side_is_zip in zip(names, is_zip, strict=True):
        options.append([""] + (wrapper_prefixes(side_names) if side_is_zip else []))

    candidates = sorted(
        (
            (a, b)
            for a in options[0]
            for b in options[1]
            if (a or b) and role_wrappers_match(a, b)
        ),
        key=lambda c: c[0].count("/") + c[1].count("/"),
    )
    for candidate in candidates:
        candidate_score = score(*candidate)
        if candidate_score > best_score:
            best, best_score = candidate, candidate_score

    stray_hint = _stray_root_images_hint(
        names, roots, is_zip, options, score, best_score
    )
    if best != ("", ""):
        get_root_logger().warning(
            "Stripped wrapper folder(s) to pair %s with %s: %r from %s, %r from %s.",
            roots[0],
            roots[1],
            best[0],
            roots[0],
            best[1],
            roots[1],
        )
        return best, stray_hint
    full = (options[0][-1], options[1][-1])
    if (full[0] or full[1]) and role_wrappers_match(*full):
        # the whole wrappers could be stripped; the files themselves do not pair
        return best, stray_hint
    # only hint when stripping the blocked wrappers would pair more files
    if not any(
        score(a, b) > best_score for a in options[0] for b in options[1] if a or b
    ):
        return best, stray_hint
    blocked = [
        f"'{side_options[-1]}' in {root}"
        for side_options, root in zip(options, roots, strict=True)
        if len(side_options) > 1
    ]
    return best, (
        "\nWrapper folder(s) "
        + ", ".join(blocked)
        + " were not stripped, because wrapper folders are only stripped "
        "automatically when the two sides' folder names differ only in their "
        "HR/LR role (hr/ vs lr/, train_HR/ vs train_LR/, frames/ vs frames_lr/, "
        "DIV2K_train_HR/ vs DIV2K_train_LR_bicubic/X4/; role names are hr, lr, "
        "gt, lq, hq, input, target, ...). A scale folder such as x4/ can stand "
        "for the LR folder (hr/ vs x4/) or be one extra folder on one side "
        "(HR/ vs LR/x4/). A dataroot cannot point to a folder inside a zip, so "
        "re-create the archive without the wrapper folder, or with the wrapper "
        "folder named after its role (hr/, lr/)."
    ) + stray_hint


def _stray_root_images_hint(
    names: tuple[list[str], list[str]],
    roots: tuple[str, str],
    is_zip: tuple[bool, bool],
    options: list[list[str]],
    score: Callable[[str, str], tuple[bool, int]],
    best_score: tuple[bool, int],
) -> str:
    """Explain image files at a zip's root that kept its wrapper from being found.

    Wrapper folders are only detected when every image is inside them, so a
    ``cover.jpg`` next to ``LR/x4/`` turns detection off. Returns a hint when
    stripping the wrapper of the other files would pair more files.
    """
    notes = []
    for side in (0, 1):
        if not is_zip[side] or len(options[side]) > 1:
            continue
        stray = sorted(n for n in names[side] if "/" not in n and is_image_name(n))
        nested = wrapper_prefixes(n for n in names[side] if "/" in n)
        if not stray or not nested:
            continue

        def ordered(own: str, other: str, side: int = side) -> tuple[str, str]:
            return (own, other) if side == 0 else (other, own)

        # pair counts first: pairing every file of a small subfolder isn't
        # better than pairing more of the top-level files
        if any(
            role_wrappers_match(*ordered(own, other))
            and score(*ordered(own, other))[::-1] > best_score[::-1]
            for own in nested
            for other in options[1 - side]
        ):
            notes.append(
                f"\n{roots[side]} has {len(stray)} image file(s) at the top level "
                f"({', '.join(stray[:3])}), so '{nested[-1]}' wasn't detected as a "
                "wrapper folder. Wrapper folders are only detected when every "
                "image in the zip is inside them, so remove the top-level images "
                "from the archive."
            )
    return "".join(notes)


# Files that sit next to images but are never images. They are left out before
# pairing. Everything else is kept: the loader reads images by their content,
# not their extension, so a file isn't dropped just for an unfamiliar extension.
_SIDECAR_NAMES = ("thumbs.db", "desktop.ini", "license", "readme", "copying")
_SIDECAR_EXTS = (
    ".txt",
    ".md",
    ".json",
    ".csv",
    ".yml",
    ".yaml",
    ".xml",
    ".ini",
    ".db",
    ".log",
)


def _is_sidecar(name: str) -> bool:
    # folder scans on Windows use backslashes
    base = posixpath.basename(name.replace("\\", "/")).lower()
    return (
        base in _SIDECAR_NAMES or base.startswith(".") or base.endswith(_SIDECAR_EXTS)
    )


def _templated_stem(stem: str, filename_tmpl: str) -> str:
    stem_dir = posixpath.dirname(stem)
    templated = filename_tmpl.format(posixpath.basename(stem))
    return f"{stem_dir}/{templated}" if stem_dir else templated


def check_missing_paths(
    missing_from_paths: set[str], key: str, folder: str, hint: str = ""
) -> None:
    if len(missing_from_paths) == 0:
        return

    missing_subset = sorted(missing_from_paths)[:10]
    raise ValueError(
        f"{len(missing_from_paths)} files are missing from {key}_paths ({folder}). The first few missing files are:\n"
        + "\n".join(missing_subset)
        + hint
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
        # sorted, so pairing doesn't depend on the filesystem's listing order
        # (zip listings are already sorted)
        return sorted(scandir(folder, recursive=True))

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
        input_scan,
        gt_scan,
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

        # Sidecar files such as Thumbs.db or a caption next to each image never
        # pair. Leave them out on both sides: with "{}" a sidecar on one side would
        # count as a missing file, and with a template one could take an image's
        # stem (0001x4.txt next to 0001x4.png).
        gt_names = [name for name in gt_scan if not _is_sidecar(name)]
        input_names = [name for name in input_scan if not _is_sidecar(name)]
        for names, folder in ((gt_names, gt_folder), (input_names, input_folder)):
            if names and not any(is_image_name(name) for name in names):
                get_root_logger().warning(
                    "None of the %d files in %s has a familiar image extension "
                    "(%s). They're paired anyway, since images are read by their "
                    "content, but a file that isn't an image fails when it's read.",
                    len(names),
                    folder,
                    ", ".join(sorted(names)[:3]) + (", ..." if len(names) > 3 else ""),
                )

        # Scoring tries many wrapper combinations, and each side has only a few
        # wrappers, so build each side's map once per wrapper. On a 200k-file zip
        # a rejected deep wrapper otherwise takes several seconds per pairing.
        stem_maps: dict[tuple[int, str], dict[str, str]] = {}

        def stem_map(
            names: list[str],
            prefix: str,
            stem_maps: dict[tuple[int, str], dict[str, str]] = stem_maps,
        ) -> dict[str, str]:
            key = (id(names), prefix)
            if key not in stem_maps:
                mapping: dict[str, str] = {}
                for rel, raw in strip_wrapper(names, prefix):
                    stem = osp.splitext(rel)[0]
                    # when an image shares its stem with another file, such as
                    # 0001.png and 0001.xmp, the image is the one that pairs;
                    # otherwise the later name in sorted order wins, so the
                    # result doesn't depend on the order the folder is listed in
                    held = mapping.get(stem)
                    if held is None or (is_image_name(raw), raw) > (
                        is_image_name(held),
                        held,
                    ):
                        mapping[stem] = raw
                stem_maps[key] = mapping
            return stem_maps[key]

        templated: dict[str, list[str]] = {}

        def templated_stems(
            names: list[str],
            prefix: str,
            templated: dict[str, list[str]] = templated,
        ) -> list[str]:
            """The LR stems the GT files under ``prefix`` look for, built once."""
            if prefix not in templated:
                templated[prefix] = [
                    _templated_stem(stem, filename_tmpl)
                    for stem in stem_map(names, prefix)
                ]
            return templated[prefix]

        def score(
            in_prefix: str,
            gt_prefix: str,
            input_names: list[str] = input_names,
            gt_names: list[str] = gt_names,
        ) -> tuple[bool, int]:
            in_map = stem_map(input_names, in_prefix)
            gt_map = stem_map(gt_names, gt_prefix)
            if filename_tmpl == "{}":
                matched = len(in_map.keys() & gt_map.keys())
                return matched == len(in_map) == len(gt_map), matched
            matched = sum(
                stem in in_map for stem in templated_stems(gt_names, gt_prefix)
            )
            return matched == len(gt_map), matched

        (input_prefix, gt_prefix), hint = select_wrapper_prefixes(
            (input_names, gt_names),
            (input_folder, gt_folder),
            (is_in_zip, is_gt_zip),
            score,
        )

        gt_stem_to_name = stem_map(gt_names, gt_prefix)
        input_stem_to_name = stem_map(input_names, input_prefix)

        gt_stems = set(gt_stem_to_name.keys())
        input_stems = set(input_stem_to_name.keys())

        if filename_tmpl == "{}":
            missing_from_gt = input_stems - gt_stems
            missing_from_input = gt_stems - input_stems

            check_missing_paths(missing_from_gt, gt_key, gt_folder, hint)
            check_missing_paths(missing_from_input, input_key, input_folder, hint)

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
            # a non-image file that shares its stem with an image, such as
            # 0001.xmp next to 0001.png, isn't paired as a second GT file
            gt_items = sorted(
                (
                    (rel, raw)
                    for rel, raw in strip_wrapper(gt_names, gt_prefix)
                    if is_image_name(raw)
                    or not is_image_name(gt_stem_to_name[osp.splitext(rel)[0]])
                ),
                key=lambda item: item[1],
            )
            unpaired = sorted(
                stem
                for stem in (
                    _templated_stem(osp.splitext(gt_rel)[0], filename_tmpl)
                    for gt_rel, _ in gt_items
                )
                if stem not in input_stem_to_name
            )
            if unpaired:
                # Raise when nothing pairs or when stripping a wrapper would
                # pair more; otherwise skip the GT files without an LR match.
                if hint or len(unpaired) == len(gt_items):
                    check_missing_paths(set(unpaired), input_key, input_folder, hint)
                get_root_logger().warning(
                    "Skipping %d of %d %s files that have no matching %s file in %s "
                    "(filename_tmpl %r). The first few missing %s files are: %s",
                    len(unpaired),
                    len(gt_items),
                    gt_key,
                    input_key,
                    input_folder,
                    filename_tmpl,
                    input_key,
                    ", ".join(unpaired[:5]),
                )

            for gt_rel, gt_name in gt_items:
                input_stem = _templated_stem(osp.splitext(gt_rel)[0], filename_tmpl)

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
