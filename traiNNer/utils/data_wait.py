"""Measure how much of training is spent waiting for the data loader.

The training loop times each ``next(batches)``. If the loader keeps up, its prefetch
queue is full and the call returns at once. If not, the GPU sits idle while the call
blocks. ``MessageLogger`` reports the waiting time as a share of each logging window
and warns, once, when the loader keeps the GPU waiting.
"""

import os
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

# A window counts as starved at or above this share of its time spent waiting.
STARVED_SHARE = 0.2
# Starved windows (after the first, warmup window) before warning.
STARVED_WINDOWS = 3
# Healthy windows in a row that reset the count when each had a save or validation.
HEALTHY_PAUSED_WINDOWS = 2
# Images whose median pixel count is at least this many crops get the tiling hint.
TILE_HINT_RATIO = 16


class DataWaitMeter:
    """Accumulates the time spent inside ``with meter:`` since the last take().

    The training loop uses one for waiting on the data loader and one for
    checkpoint saves and validation, which it leaves out of the logging window.
    """

    def __init__(self) -> None:
        self.waited = 0.0
        self._start = 0.0

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.waited += time.perf_counter() - self._start

    def take(self) -> float:
        waited, self.waited = self.waited, 0.0
        return waited


class StarvationWarning:
    """Decides when to warn: once per run, after STARVED_WINDOWS starved windows
    with no healthy reading between them.

    A window with a save or validation in it is ``paused``: the loader refilled its
    queue during the pause, so the window reads lower than the steady state. A
    starved paused window counts. A single healthy paused window doesn't reset the
    count, so a run that validates every other window can still be warned, but
    HEALTHY_PAUSED_WINDOWS of them in a row do, as does one healthy window without
    a pause.
    """

    def __init__(self) -> None:
        self.streak = 0
        self.healthy_paused = 0
        self.warned = False

    def update(self, share: float, paused: bool = False) -> bool:
        if share >= STARVED_SHARE:
            self.streak += 1
            self.healthy_paused = 0
        elif paused:
            self.healthy_paused += 1
            if self.healthy_paused >= HEALTHY_PAUSED_WINDOWS:
                self.streak = 0
        else:
            self.streak = 0
            self.healthy_paused = 0
        if self.warned or self.streak < STARVED_WINDOWS:
            return False
        self.warned = True
        return True


@dataclass(frozen=True)
class LoaderSetup:
    """What the starvation warning knows about the training data, so it only
    suggests changes that would make a difference."""

    workers: int | None = None
    # hint about images much larger than the crop, if they are
    size_hint: str | None = None
    # the sampled training images are already libvips .v files
    vips: bool = False
    # decoded_cache_mib setting; None when the dataset has no decoded cache
    decoded_cache_mib: int | None = None


def _dataset_entries(dataset: Any) -> Sequence[Any]:
    """The dataset's list of samples, in whichever form the dataset keeps it."""
    # RealESRGANPairedDataset keeps its samples in the PairedImageDataset inside it
    inner = getattr(dataset, "paired_dataset", None)
    if inner is not None:
        return _dataset_entries(inner)
    paths = getattr(dataset, "paths", None)
    if paths:
        return paths
    # PairedVideoDataset: (lr_paths, hr_path) per clip
    clips = getattr(dataset, "clips", None)
    if clips:
        return clips
    # SingleVideoDataset: scene -> frame paths
    frames = getattr(dataset, "frames", None)
    if isinstance(frames, dict):
        return [f for scene in frames.values() for f in scene]
    return []


def _entry_path(entry: Any) -> Any:
    """The HR (or only) image path of one sample."""
    if isinstance(entry, dict):  # paired image datasets
        return entry.get("gt_path")
    if isinstance(entry, tuple | list) and entry:  # video clips: HR path last
        return entry[-1]
    return entry  # OTF and single datasets: a plain path


def _image_paths(dataset: Any, limit: int) -> list[str]:
    """Up to ``limit`` training image paths, spread over the dataset.

    LMDB keys and other entries that aren't files on disk are left out.
    """
    entries = _dataset_entries(dataset)
    if not entries:
        return []
    step = max(len(entries) // limit, 1)
    out = []
    for entry in entries[::step][:limit]:
        path = _entry_path(entry)
        if isinstance(path, str) and os.path.isfile(path):
            out.append(path)
    return out


def disk_crop(
    dataset: Any, gt_size: int | tuple[int, int] | None
) -> int | tuple[int, int]:
    """The size each training sample reads from one image on disk."""
    # matched by class name (subclasses included) rather than imported: the
    # dataset modules import traiNNer.utils, which imports this module
    names = {cls.__name__ for cls in type(dataset).__mro__}
    crop = gt_size or 0
    # RealESRGANDataset pads its crop by 32 before degrading it, and
    # RealESRGANPairedDataset reads each GT through one as well as its paired crop
    if names & {"RealESRGANDataset", "RealESRGANPairedDataset"} and isinstance(
        crop, int
    ):
        crop += 32
    return crop


def hr_size_hint(paths: Sequence[str], crop: int | tuple[int, int]) -> str | None:
    """A remedy hint when the training images are much larger than the crop.

    ``crop`` is the size read from each image on disk, as an int (square) or
    (width, height). Reads only the image headers. Each sample decodes a whole image
    to take one crop, so a large image-to-crop ratio makes decoding the loader's
    main cost. Never raises: files libvips can't read are left out.
    """
    try:
        import pyvips

        crop_w, crop_h = (crop, crop) if isinstance(crop, int) else crop
        if crop_w <= 0 or crop_h <= 0:
            return None
        sizes = []
        for path in paths:
            try:
                img: Any = pyvips.Image.new_from_file(path)  # header only, lazy
                sizes.append((int(img.width), int(img.height)))
            except Exception:  # noqa: BLE001, S112 - an unreadable file drops only itself
                continue
        if not sizes:
            return None
        width = statistics.median(w for w, _ in sizes)
        height = statistics.median(h for _, h in sizes)
        ratio = (width * height) / (crop_w * crop_h)
    except Exception:  # noqa: BLE001 - a hint must never stop training
        return None
    if ratio < TILE_HINT_RATIO:
        return None
    return (
        f"The training images are about {width:.0f}x{height:.0f} for a "
        f"{crop_w}x{crop_h} crop, so each sample decodes about {ratio:.0f}x the "
        "pixels it uses. Cutting them into tiles first "
        "(scripts/data_preparation/extract_subimages.py) makes each sample much "
        "cheaper to load."
    )


def describe_loader(
    dataset: Any,
    crop: int | tuple[int, int],
    workers: int | None,
    decoded_cache_mib: int | None,
    limit: int = 16,
) -> LoaderSetup:
    """Look at up to ``limit`` training images. Never raises."""
    try:
        paths = _image_paths(dataset, limit)
    except Exception:  # noqa: BLE001 - a hint must never stop training
        paths = []
    # a .v crop reads only the crop's pixels, so large .v images cost little
    decoded = [p for p in paths if not p.lower().endswith(".v")]
    vips = bool(paths) and not decoded
    return LoaderSetup(
        workers=workers,
        size_hint=hr_size_hint(decoded, crop) if decoded else None,
        vips=vips,
        decoded_cache_mib=decoded_cache_mib,
    )


def starvation_message(share: float, setup: LoaderSetup) -> str:
    lines = [
        (
            f"Training spends {share:.0%} of its time waiting for the data loader, "
            "so the GPU is idle for that share. Options:"
        ),
    ]
    if setup.size_hint:
        lines.append(f"  - {setup.size_hint}")
    now = "" if setup.workers is None else f" (now {setup.workers})"
    lines.append(
        f"  - Raise datasets.train.num_worker_per_gpu{now} if the CPU has free cores."
    )
    if not setup.vips:
        lines.append(
            "  - Store the images in a format that needs no decoding, such as "
            "libvips '.v' files (scripts/data_preparation/convert_to_vips.py)."
        )
        if setup.decoded_cache_mib == 0:
            lines.append(
                "  - datasets.train.decoded_cache_mib keeps decoded images in "
                "memory, which helps when the whole dataset fits."
            )
        elif setup.decoded_cache_mib:
            lines.append(
                "  - datasets.train.decoded_cache_mib is "
                f"{setup.decoded_cache_mib} MiB per worker. It helps most when "
                "every worker's cache holds the whole dataset."
            )
    return "\n".join(lines)
