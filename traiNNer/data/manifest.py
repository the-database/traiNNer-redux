"""Paired dataset manifests: weighted LR/HR pair lists in one text file.

A manifest replaces a folder of symlinks that repeats images to set the share of
each category in an epoch. Each line names one pair once with its repeat count:

    count<TAB>lq_path<TAB>gt_path[<TAB>group]

Lines starting with ``#`` and blank lines are skipped. Relative paths are
resolved against the manifest's own folder. ``group`` is an optional label used
only to log each category's share of the epoch.
"""

import os
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from os import path as osp
from typing import overload

import numpy as np

from traiNNer.utils import get_root_logger

PairPaths = dict[str, str]


class ManifestPaths(Sequence[PairPaths]):
    """The expanded pair list, indexed without storing each repeat.

    ``paths[i]`` is the pair at position ``i`` of the expanded list, where each
    pair appears ``count`` times in a row; ``len(paths)`` is the sum of counts.
    """

    def __init__(
        self,
        lq_paths: list[str],
        gt_paths: list[str],
        counts: Sequence[int],
        groups: list[str] | None = None,
    ) -> None:
        assert len(lq_paths) == len(gt_paths) == len(counts)
        self.lq_paths = lq_paths
        self.gt_paths = gt_paths
        self.groups = groups
        # ends[k] is one past the last expanded index of pair k
        self.ends = np.cumsum(np.asarray(counts, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.ends[-1]) if len(self.ends) else 0

    def pair_index(self, index: int) -> int:
        """The manifest line (pair) that expanded index ``index`` falls in."""
        n = len(self)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError(f"index {index} out of range for {n} samples")
        return int(np.searchsorted(self.ends, index, side="right"))

    @overload
    def __getitem__(self, index: int) -> PairPaths: ...
    @overload
    def __getitem__(self, index: slice) -> list[PairPaths]: ...
    def __getitem__(self, index: int | slice) -> PairPaths | list[PairPaths]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        k = self.pair_index(index)
        return {"lq_path": self.lq_paths[k], "gt_path": self.gt_paths[k]}

    def __iter__(self) -> Iterator[PairPaths]:
        start = 0
        for k, end in enumerate(self.ends.tolist()):
            pair = {"lq_path": self.lq_paths[k], "gt_path": self.gt_paths[k]}
            for _ in range(end - start):
                yield pair
            start = end

    @property
    def num_pairs(self) -> int:
        return len(self.lq_paths)

    def group_counts(self) -> dict[str, int]:
        """Samples per group, in order of first appearance."""
        if self.groups is None:
            return {}
        counts = np.diff(self.ends, prepend=0)
        out: Counter[str] = Counter()
        for group, count in zip(self.groups, counts.tolist(), strict=True):
            out[group] += count
        return dict(out)


def _resolve(path: str, base: str) -> str:
    path = osp.expanduser(path)
    if not osp.isabs(path):
        path = osp.join(base, path)
    return osp.normpath(path)


def read_manifest(manifest_path: str, check_files: bool = True) -> ManifestPaths:
    """Parse a manifest file into a :class:`ManifestPaths`.

    Raises ``ValueError`` on a malformed line, a count below 1, an empty
    manifest, or (with ``check_files``) files that don't exist.
    """
    manifest_path = osp.expanduser(manifest_path)
    if not osp.isfile(manifest_path):
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    base = osp.dirname(osp.abspath(manifest_path))

    lq_paths: list[str] = []
    gt_paths: list[str] = []
    counts: list[int] = []
    groups: list[str] = []
    any_group = False

    with open(manifest_path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) not in (3, 4):
                raise ValueError(
                    f"{manifest_path}:{lineno}: expected 3 or 4 tab-separated "
                    f"fields (count, lq_path, gt_path[, group]), got {len(fields)}"
                )
            try:
                count = int(fields[0])
            except ValueError:
                raise ValueError(
                    f"{manifest_path}:{lineno}: count {fields[0]!r} is not an integer"
                ) from None
            if count < 1:
                raise ValueError(
                    f"{manifest_path}:{lineno}: count must be at least 1, got {count}"
                )
            if not fields[1] or not fields[2]:
                raise ValueError(f"{manifest_path}:{lineno}: empty path")
            counts.append(count)
            lq_paths.append(_resolve(fields[1], base))
            gt_paths.append(_resolve(fields[2], base))
            if len(fields) == 4 and fields[3]:
                groups.append(fields[3])
                any_group = True
            else:
                groups.append("")

    if not counts:
        raise ValueError(f"Manifest {manifest_path} lists no image pairs.")

    if check_files:
        unique = sorted(set(lq_paths) | set(gt_paths))
        # threads hide per-file latency on network drives; local disks barely care
        with ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2)) as ex:
            exists = list(ex.map(osp.isfile, unique, chunksize=1024))
        missing = [p for p, ok in zip(unique, exists, strict=True) if not ok]
        if missing:
            raise ValueError(
                f"{len(missing)} files listed in {manifest_path} are missing. "
                "The first few are:\n" + "\n".join(missing[:10])
            )

    return ManifestPaths(
        lq_paths,
        gt_paths,
        counts,
        [g or "(none)" for g in groups] if any_group else None,
    )


def log_manifest(paths: ManifestPaths, manifest_path: str) -> None:
    logger = get_root_logger()
    total = len(paths)
    logger.info(
        "Manifest %s: %s pairs, %s samples per epoch.",
        manifest_path,
        f"{paths.num_pairs:,}",
        f"{total:,}",
    )
    for group, count in paths.group_counts().items():
        logger.info("  %s: %s (%.2f%%)", group, f"{count:,}", 100 * count / total)
