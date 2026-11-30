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
from typing import Any, Self

# A window counts as starved at or above this share of its time spent waiting.
STARVED_SHARE = 0.2
# Consecutive starved windows (after the first, warmup window) before warning.
STARVED_WINDOWS = 3


class DataWaitMeter:
    """Accumulates the time spent blocked on the data loader since the last take()."""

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
    """Decides when to warn: STARVED_WINDOWS starved windows in a row, once per run."""

    def __init__(self) -> None:
        self.streak = 0
        self.warned = False

    def update(self, share: float) -> bool:
        self.streak = self.streak + 1 if share >= STARVED_SHARE else 0
        if self.warned or self.streak < STARVED_WINDOWS:
            return False
        self.warned = True
        return True


def _image_paths(dataset: Any, limit: int) -> list[str]:
    paths: Sequence[Any] = getattr(dataset, "paths", None) or []
    if not paths:
        return []
    step = max(len(paths) // limit, 1)
    out = []
    for entry in paths[::step][:limit]:
        path = entry.get("gt_path") if isinstance(entry, dict) else entry
        if isinstance(path, str) and os.path.isfile(path):
            out.append(path)
    return out


def hr_size_hint(
    dataset: Any, gt_size: int | tuple[int, int], limit: int = 16
) -> str | None:
    """A remedy hint when the training images are much larger than the crop.

    Reads only the headers of up to ``limit`` images, spread over the dataset.
    Each sample decodes a whole image to take one crop, so a large image-to-crop
    ratio makes decoding the loader's main cost.
    """
    try:
        import pyvips

        sizes = []
        for path in _image_paths(dataset, limit):
            img: Any = pyvips.Image.new_from_file(path)  # header only, lazy
            sizes.append((img.width, img.height))
    except Exception:  # noqa: BLE001 - a hint must never stop training
        return None
    if not sizes:
        return None
    crop_w, crop_h = (gt_size, gt_size) if isinstance(gt_size, int) else gt_size
    width = statistics.median(w for w, _ in sizes)
    height = statistics.median(h for _, h in sizes)
    ratio = (width * height) / (crop_w * crop_h)
    if ratio < 16:
        return None
    return (
        f"The training images are about {width:.0f}x{height:.0f} for a "
        f"{crop_w}x{crop_h} crop, so each sample decodes about {ratio:.0f}x the "
        "pixels it uses. Cutting them into tiles first "
        "(scripts/data_preparation/extract_subimages.py) makes each sample much "
        "cheaper to load."
    )


def starvation_message(share: float, workers: int | None, hint: str | None) -> str:
    lines = [
        (
            f"Training spends {share:.0%} of its time waiting for the data loader, "
            "so the GPU is idle for that share. Options:"
        ),
    ]
    if hint:
        lines.append(f"  - {hint}")
    if workers is not None:
        lines.append(
            f"  - Raise datasets.train.num_worker_per_gpu (now {workers}) if the "
            "CPU has free cores."
        )
    lines.append(
        "  - Store the images in a format that needs no decoding, such as libvips "
        "'.v' files (scripts/data_preparation/convert_to_vips.py)."
    )
    lines.append(
        "  - For paired datasets, datasets.train.decoded_cache_mib keeps decoded "
        "images in memory, which helps when the whole dataset fits."
    )
    return "\n".join(lines)
