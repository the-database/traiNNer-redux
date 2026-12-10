"""Code shared by check_dataset.py, make_lr.py and tile_dataset.py.

This module imports only the standard library, numpy and pyvips. On Windows each
worker process re-imports the script it runs, and importing traiNNer would load
torch in every worker (about 1.8 GiB of commit memory each). The few trainer rules
the scripts need are copied here instead, and tests/test_scripts/test_data_preparation.py
checks that the copies agree with the trainer.
"""

import math
import os
import posixpath
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyvips

# Same as traiNNer.utils.zip_util._MEDIA_EXTS: names the trainer treats as images.
IMAGE_EXTS = (
    ".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".bmp", ".tif", ".tiff",
    ".tga", ".avif", ".jxl", ".exr", ".gif", ".hdr", ".pfm", ".pbm", ".pgm",
    ".ppm", ".pnm", ".heic", ".heif", ".jp2", ".j2k", ".qoi", ".svg", ".v",
    ".vips", ".apng", ".mpo", ".hif",
)  # fmt: skip

# Same as _SIDECAR_NAMES and _SIDECAR_EXTS in traiNNer.data.data_util: files that
# paired folder datasets leave out before pairing.
SIDECAR_NAMES = ("thumbs.db", "desktop.ini", "license", "readme", "copying")
SIDECAR_EXTS = (
    ".txt", ".md", ".json", ".csv", ".yml", ".yaml", ".xml", ".ini", ".db", ".log",
)  # fmt: skip

# ProcessPoolExecutor raises ValueError above this many workers on Windows.
WINDOWS_MAX_WORKERS = 61

CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")

# Problem lists print this many examples unless --verbose is given.
EXAMPLES = 10


def is_image_name(name: str) -> bool:
    return name.lower().endswith(IMAGE_EXTS)


def is_sidecar(name: str) -> bool:
    base = posixpath.basename(name.replace("\\", "/")).lower()
    return base in SIDECAR_NAMES or base.startswith(".") or base.endswith(SIDECAR_EXTS)


def usable_cpus() -> int | None:
    """Logical CPUs this process may run on.

    Same as ``traiNNer.utils.config_lint.usable_cpus`` (a test checks they agree).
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


def default_workers() -> int:
    return clamp_workers(usable_cpus() or 1)


def clamp_workers(workers: int) -> int:
    workers = max(workers, 1)
    if sys.platform == "win32":
        workers = min(workers, WINDOWS_MAX_WORKERS)
    return workers


def add_workers_argument(parser: Any) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="processes that read and write images (default: the CPUs this "
        f"process may use; at most {WINDOWS_MAX_WORKERS} on Windows)",
    )


def vipsimfrompath(path: str) -> pyvips.Image:
    """Load an image as training does.

    Same as ``traiNNer.utils.img_util.vipsimfrompath`` for files outside a zip
    (a test checks they agree): images with an ICC profile, or that aren't 8 or
    16-bit sRGB or grayscale, are converted to sRGB.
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


def load_array(path: Path) -> np.ndarray:
    """The image's pixels as training reads them: HWC, uint8 or uint16."""
    img: Any = vipsimfrompath(str(path))
    arr = img.numpy()
    return arr[:, :, None] if arr.ndim == 2 else arr


def save_array(arr: np.ndarray, dst: Path, **options: Any) -> None:
    """Write an HWC uint8/uint16 array, replacing ``dst`` only once it's complete.

    The output folders are training folders, which load every file in them, so an
    interrupted run must not leave a half-written image under the final name (it
    would also be skipped as already done on the next run). The temporary name
    starts with a dot, which the trainer skips.
    """
    channels = arr.shape[2]
    if arr.dtype == np.uint16:
        interpretation = "grey16" if channels <= 2 else "rgb16"
    else:
        interpretation = "b-w" if channels <= 2 else "srgb"
    img: Any = pyvips.Image.new_from_array(np.ascontiguousarray(arr))
    img = img.copy(interpretation=interpretation)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.partial{dst.suffix}")
    try:
        img.write_to_file(str(tmp), **options)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def destination_key(path: Path | str) -> str:
    """A key that's equal for two paths naming the same file.

    Windows and macOS volumes are case-insensitive by default, so names that differ
    only by case collide there.
    """
    key = os.path.normcase(path)
    return key.lower() if sys.platform in ("win32", "darwin") else key


@dataclass
class Listing:
    """Files below a folder, as the trainer's ``scandir(recursive=True)`` finds them.

    ``names`` are relative paths with ``/`` separators, sorted. ``broken`` lists
    the entries that the trainer's folder scan stops on with an error: files whose
    names start with a dot (such as ``.DS_Store``) and entries that are neither
    files nor folders, such as links to missing files. The scan tries to open
    them as folders.
    """

    root: Path
    names: list[str] = field(default_factory=list)
    broken: list[str] = field(default_factory=list)

    def path(self, name: str) -> Path:
        return self.root.joinpath(*name.split("/"))


def list_folder(root: Path) -> Listing:
    """Every file below ``root``; files whose names start with a dot go to
    ``broken``. Folders whose names start with a dot are searched, as the trainer
    does."""
    listing = Listing(root)

    def walk(folder: Path, prefix: str) -> None:
        with os.scandir(folder) as entries:
            for entry in entries:
                rel = prefix + entry.name
                if not entry.name.startswith(".") and entry.is_file():
                    listing.names.append(rel)
                elif entry.is_dir():
                    walk(Path(entry.path), rel + "/")
                else:
                    listing.broken.append(rel)

    walk(root, "")
    listing.names.sort()
    listing.broken.sort()
    return listing


def split_images(names: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split names into images and other files, by extension."""
    images, others = [], []
    for name in names:
        (images if is_image_name(name) else others).append(name)
    return images, others


def stem_of(name: str) -> str:
    return posixpath.splitext(name)[0]


def templated_stem(stem: str, filename_tmpl: str) -> str:
    """The LR stem an HR stem pairs with (``filename_tmpl`` applies to the file name)."""
    stem_dir = posixpath.dirname(stem)
    templated = filename_tmpl.format(posixpath.basename(stem))
    return f"{stem_dir}/{templated}" if stem_dir else templated


@dataclass
class Pairing:
    """How the trainer pairs two folders (``paired_paths_from_folder``).

    ``pairs`` holds ``(lr_name, hr_name)``. ``hr_only`` and ``lr_only`` are names
    without a partner. ``lr_shadowed`` and ``hr_shadowed`` hold files the trainer
    leaves out because another file in the same folder has the same name without
    the extension (for example ``a.jpg`` when ``a.png`` exists), each with the name
    that was used. ``lr_used`` and ``hr_used`` are the names left after that.
    """

    pairs: list[tuple[str, str]] = field(default_factory=list)
    hr_only: list[str] = field(default_factory=list)
    lr_only: list[str] = field(default_factory=list)
    lr_shadowed: list[tuple[str, str]] = field(default_factory=list)
    hr_shadowed: list[tuple[str, str]] = field(default_factory=list)
    lr_used: list[str] = field(default_factory=list)
    hr_used: list[str] = field(default_factory=list)
    sidecars: list[str] = field(default_factory=list)


def stem_map(names: Sequence[str]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Each stem's file, as the trainer picks it, and the files it leaves out.

    When two files share a stem, an image wins over a non-image; otherwise the
    later name in sorted order wins.
    """
    mapping: dict[str, str] = {}
    for name in names:
        stem = stem_of(name)
        held = mapping.get(stem)
        if held is None or (is_image_name(name), name) > (is_image_name(held), held):
            mapping[stem] = name
    return mapping, [
        (name, mapping[stem_of(name)])
        for name in names
        if name != mapping[stem_of(name)]
    ]


def pair_names(
    lr_names: Sequence[str], hr_names: Sequence[str], filename_tmpl: str = "{}"
) -> Pairing:
    """Pair two folder listings the way the trainer pairs folders (not zips).

    Files are matched by their path below the folder without the extension. With
    a ``filename_tmpl`` other than ``{}``, each HR file looks for the LR file named
    by the template, and LR files no HR file asks for are not used.
    """
    result = Pairing()
    lr_kept, hr_kept = [], []
    for names, kept in ((lr_names, lr_kept), (hr_names, hr_kept)):
        for name in names:
            (result.sidecars if is_sidecar(name) else kept).append(name)
    lr_map, lr_shadowed = stem_map(lr_kept)
    hr_map, hr_shadowed = stem_map(hr_kept)

    result.lr_shadowed = lr_shadowed
    result.lr_used = sorted(lr_map.values())
    if filename_tmpl == "{}":
        result.hr_shadowed = hr_shadowed
        result.hr_used = sorted(hr_map.values())
        for stem in sorted(hr_map.keys() & lr_map.keys()):
            result.pairs.append((lr_map[stem], hr_map[stem]))
        result.hr_only = sorted(hr_map[s] for s in hr_map.keys() - lr_map.keys())
        result.lr_only = sorted(lr_map[s] for s in lr_map.keys() - hr_map.keys())
        return result

    # every HR image is used, even two that share a stem (a.png and a.jpg); only
    # a non-image next to an image with its stem (a.xmp next to a.png) is left out
    used_lr: set[str] = set()
    for name in hr_kept:
        kept = hr_map[stem_of(name)]
        if not is_image_name(name) and is_image_name(kept):
            result.hr_shadowed.append((name, kept))
            continue
        result.hr_used.append(name)
        lr_stem = templated_stem(stem_of(name), filename_tmpl)
        if lr_stem in lr_map:
            result.pairs.append((lr_map[lr_stem], name))
            used_lr.add(lr_stem)
        else:
            result.hr_only.append(name)
    result.lr_only = sorted(lr_map[s] for s in lr_map.keys() - used_lr)
    return result


def case_duplicates(names: Iterable[str]) -> list[list[str]]:
    """Groups of names whose stems differ only by letter case.

    Such files can't sit side by side on Windows and macOS, which ignore case, so
    copying the folder there keeps only one of them.
    """
    groups: dict[str, set[str]] = defaultdict(set)
    for name in names:
        groups[stem_of(name).casefold()].add(stem_of(name))
    by_stem: dict[str, list[str]] = defaultdict(list)
    for name in names:
        by_stem[stem_of(name)].append(name)
    return [
        sorted(n for stem in stems for n in by_stem[stem])
        for _, stems in sorted(groups.items())
        if len(stems) > 1
    ]


def parse_size(text: str) -> tuple[int, int]:
    """A patch or tile size: ``N`` for a square, or ``WxH``."""
    try:
        parts = [int(p) for p in text.lower().split("x")]
    except ValueError:
        parts = []
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2 or min(parts) < 1:
        raise ValueError(f"{text!r} is not a size such as 128 or 128x96")
    return parts[0], parts[1]


@dataclass
class Report:
    """Problems grouped under a heading each, printed with the first few examples."""

    groups: dict[str, list[str]] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)

    def add(self, heading: str, item: str) -> None:
        if heading not in self.groups:
            self.groups[heading] = []
            self.order.append(heading)
        self.groups[heading].append(item)

    def __bool__(self) -> bool:
        return bool(self.groups)

    def render(self, limit: int | None) -> str:
        lines = []
        for heading in self.order:
            items = self.groups[heading]
            lines.append(f"{heading}: {len(items)}")
            shown = items if limit is None else items[:limit]
            lines += [f"  {item}" for item in shown]
            if len(items) > len(shown):
                lines.append(
                    f"  ... and {len(items) - len(shown)} more (--verbose lists all)"
                )
        return "\n".join(lines)


class PoolBrokenError(Exception):
    """A worker process died, so the remaining jobs can't run."""


def run_jobs(
    func: Callable[..., Any],
    jobs: Sequence[tuple[Any, ...]],
    workers: int,
    on_error: Callable[[int, str], None],
    progress_every: int = 500,
) -> Iterator[tuple[int, Any]]:
    """Run ``func(*job)`` for each job in worker processes.

    Yields ``(index, result)`` in job order. An exception from one job is passed to
    ``on_error(index, first line of the message)`` and the rest go on. If a worker
    process dies (usually from running out of memory), every remaining job would
    fail the same way, so this raises PoolBrokenError once instead.
    """
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=clamp_workers(workers)) as pool:
        futures: list[Future[Any]] = [pool.submit(func, *job) for job in jobs]
        try:
            for i, future in enumerate(futures):
                try:
                    yield i, future.result()
                except BrokenProcessPool as exc:
                    raise PoolBrokenError(str(exc)) from exc
                except Exception as exc:  # noqa: BLE001 - reported in the summary
                    on_error(i, first_line(exc))
                done = i + 1
                if done % progress_every == 0 and done < len(futures):
                    print(f"{done}/{len(futures)} processed", flush=True)
        finally:
            for future in futures:
                future.cancel()


def first_line(exc: BaseException) -> str:
    """The first line of an error message. For libvips errors that is the reason
    (such as ``vipspng: libpng read error``), not the step that failed."""
    text = str(exc)
    if isinstance(exc, pyvips.Error) and exc.detail and exc.detail.strip():
        text = exc.detail
    lines = text.strip().splitlines()
    return lines[0] if lines else type(exc).__name__


def pool_broken_message(exc: PoolBrokenError, rerun: str) -> str:
    return (
        f"A worker process stopped unexpectedly ({exc}). This can happen when the "
        f"system runs low on memory; try fewer --workers. {rerun}"
    )
