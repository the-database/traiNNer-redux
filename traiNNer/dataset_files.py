"""Which files in a dataset folder are images, for training and the data preparation
scripts alike.

Imports only the standard library, so the scripts that avoid torch
(``tile_dataset.py``, ``convert_to_vips.py``) can use it: importing this module
loads neither ``traiNNer.utils`` nor torch.
"""

import os
import posixpath
from collections.abc import Iterator

# Image extensions, in any letter case. Training reads images by their content, so
# for paired folders this only decides which of two files with one stem pairs and
# which compressed zip entries are errors; the data preparation scripts process
# these files and count the rest as "not images".
IMAGE_EXTS = (
    ".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".bmp", ".tif", ".tiff",
    ".tga", ".avif", ".jxl", ".exr", ".gif", ".hdr", ".pfm", ".pbm", ".pgm",
    ".ppm", ".pnm", ".heic", ".heif", ".jp2", ".j2k", ".qoi", ".svg",
    ".v", ".vips",  # libvips' native format, from convert_to_vips.py
    ".apng", ".mpo", ".hif",
)  # fmt: skip

# libvips' native format, which libvips reads only from a file on disk
VIPS_EXTS = (".v", ".vips")

# the frames video datasets read
VIDEO_FRAME_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".v")

# Files that sit next to images but are never images. Folder datasets leave them
# out before pairing and keep everything else, since a file isn't dropped just for
# an unfamiliar extension.
SIDECAR_NAMES = ("thumbs.db", "desktop.ini", "license", "readme", "copying")
SIDECAR_EXTS = (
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


def is_image_name(name: str) -> bool:
    """True if ``name`` has an image extension."""
    return name.lower().endswith(IMAGE_EXTS)


def is_hidden(path: str) -> bool:
    """True if a file or folder in ``path`` has a name starting with a dot, such as
    ``.DS_Store``, macOS' ``._a.png`` or anything in ``.thumbs/``. Every scan skips
    these: they hold metadata, never data.

    ``path`` is relative to the dataset folder, with ``/`` or ``\\`` separators.
    """
    return any(
        part.startswith(".") and part not in (".", "..")
        for part in path.replace("\\", "/").split("/")
    )


def is_sidecar(path: str) -> bool:
    """True for a hidden file or one that is never an image, such as
    ``Thumbs.db`` or a caption ``0001.txt``. ``path`` is as for ``is_hidden``."""
    base = posixpath.basename(path.replace("\\", "/")).lower()
    return base in SIDECAR_NAMES or base.endswith(SIDECAR_EXTS) or is_hidden(path)


def walk(
    root: str | os.PathLike[str], followlinks: bool = False
) -> Iterator[tuple[str, list[str]]]:
    """``os.walk`` without hidden files and folders: yields each folder below
    ``root`` (``root`` included) with its file names, sorted."""
    for folder, dirs, files in os.walk(root, followlinks=followlinks):
        dirs[:] = sorted(d for d in dirs if not is_hidden(d))
        yield folder, sorted(f for f in files if not is_hidden(f))
