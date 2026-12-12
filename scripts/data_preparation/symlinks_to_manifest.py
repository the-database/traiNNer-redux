"""Convert a paired dataset of symlinks into a manifest file.

Datasets that repeat images to weight their categories often do it with a folder of
symlinks, one per repeat. With millions of links that costs real disk space: a
symlink whose target path is longer than about 60 bytes takes a whole filesystem
block on ext4. A manifest lists each unique pair once with its repeat count:

    count<TAB>lq_path<TAB>gt_path<TAB>group

and the dataset reads it with ``manifest: path/to/file.tsv`` in place of
``dataroot_gt`` and ``dataroot_lq``. Each epoch then holds the same samples as the
symlink folders did.

    python scripts/data_preparation/symlinks_to_manifest.py \\
        --gt datasets/train/mix/hr --lq datasets/train/mix/lr -o datasets/train/mix.tsv

Files are paired by their path below ``--gt`` and ``--lq`` without the extension,
the same way folder datasets pair them, and files and folders whose name starts
with a dot are skipped, as there. Links are followed to their final target, and
pairs that resolve to the same two files are counted together. Regular files count
once. The group column is the folder the HR target sits in (``--group gt``, the
default), the LR target's folder (``--group lq``), or left out (``--group none``),
written relative to the folder all those targets share. The dataset only uses it to
log each group's share of an epoch.

The symlink folders are left in place: delete them once training from the manifest
works.
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

# Use the traiNNer next to this script, not an older installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from traiNNer.dataset_files import is_image_name, walk


def scan(root: str) -> dict[str, str]:
    """Image files below ``root``, keyed by relative path without extension. Files
    and folders whose name starts with a dot are left out, as training leaves them
    out."""
    out: dict[str, str] = {}
    for dirpath, filenames in walk(root, followlinks=True):
        rel_dir = os.path.relpath(dirpath, root)
        for name in filenames:
            if not is_image_name(name):
                continue
            stem = os.path.splitext(name)[0]
            key = stem if rel_dir == "." else f"{rel_dir}/{stem}".replace(os.sep, "/")
            path = os.path.join(dirpath, name)
            if key in out:
                sys.exit(f"Error: {out[key]} and {path} have the same name.")
            out[key] = path
    return out


class Resolver:
    """Follows links to their final file, resolving each folder only once.

    ``os.path.realpath`` checks every component of every path; datasets hold
    millions of links into a few hundred folders, so the folders are cached.
    """

    def __init__(self) -> None:
        self.dirs: dict[str, str] = {}

    def __call__(self, path: str) -> str:
        current = path
        for _ in range(40):
            if not os.path.islink(current):
                break
            target = os.readlink(current)
            # Windows returns targets as \\?\C:\... or \\?\UNC\server\...
            if target.startswith("\\\\?\\UNC\\"):
                target = "\\\\" + target[8:]
            elif target.startswith("\\\\?\\"):
                target = target[4:]
            current = os.path.join(os.path.dirname(current), target)
        else:
            sys.exit(f"Error: too many levels of links at {path}.")
        folder, name = os.path.split(current)
        real_dir = self.dirs.get(folder)
        if real_dir is None:
            real_dir = self.dirs[folder] = os.path.realpath(folder)
        real = os.path.join(real_dir, name)
        if not os.path.isfile(real):
            sys.exit(f"Error: {path} points to {real}, which is not a file.")
        return real


def build(gt_root: str, lq_root: str, group: str) -> Counter[tuple[str, str, str]]:
    gt = scan(gt_root)
    lq = scan(lq_root)
    if not gt:
        sys.exit(f"Error: no images found in {gt_root}.")
    missing_lq = sorted(gt.keys() - lq.keys())
    missing_gt = sorted(lq.keys() - gt.keys())
    for missing, which, other in (
        (missing_lq, "LR", lq_root),
        (missing_gt, "HR", gt_root),
    ):
        if missing:
            sys.exit(
                f"Error: {len(missing)} files have no {which} match in {other}, "
                "for example:\n  " + "\n  ".join(missing[:10])
            )

    resolve = Resolver()
    pairs: Counter[tuple[str, str]] = Counter(
        (resolve(lq[key]), resolve(gt[key])) for key in gt
    )
    del gt, lq

    side = {"lq": 0, "gt": 1}.get(group)
    if side is None:
        return Counter({(lq_p, gt_p, ""): n for (lq_p, gt_p), n in pairs.items()})
    folders = {os.path.dirname(pair[side]) for pair in pairs}
    root = os.path.commonpath(folders)
    labels = {}
    for folder in folders:
        label = os.path.relpath(folder, root).replace(os.sep, "/")
        labels[folder] = os.path.basename(folder) if label == "." else label
    return Counter(
        {
            (lq_p, gt_p, labels[os.path.dirname((lq_p, gt_p)[side])]): n
            for (lq_p, gt_p), n in pairs.items()
        }
    )


def write(
    counts: Counter[tuple[str, str, str]], out: Path, relative: bool, group: str
) -> None:
    base = str(out.resolve().parent)

    def fmt(p: str) -> str:
        if not relative:
            return p
        try:
            return os.path.relpath(p, base)
        except ValueError:
            # Windows: no relative path leads to another drive.
            sys.exit(
                f"Error: --relative can't write {p} relative to {base}, because "
                "they're on different drives. Save the manifest on the same drive "
                "as the images, or leave out --relative."
            )

    lines = [
        "# count\tlq_path\tgt_path" + ("\tgroup" if group != "none" else ""),
    ]
    for (lq, gt, label), count in sorted(
        counts.items(), key=lambda kv: (kv[0][2], kv[0][0])
    ):
        fields = [str(count), fmt(lq), fmt(gt)]
        if group != "none":
            fields.append(label)
        for f in fields:
            if "\t" in f or "\n" in f:
                sys.exit(f"Error: path {f!r} contains a tab or newline.")
        lines.append("\t".join(fields))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gt", type=Path, required=True, help="HR (GT) folder")
    parser.add_argument("--lq", type=Path, required=True, help="LR (LQ) folder")
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="manifest to write"
    )
    parser.add_argument(
        "--group",
        choices=("gt", "lq", "none"),
        default="gt",
        help="group column: the HR target's folder (default), the LR target's, or none",
    )
    parser.add_argument(
        "--relative",
        action="store_true",
        help="write paths relative to the manifest's folder instead of absolute "
        "(on Windows, the images must be on the same drive as the manifest)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing manifest"
    )
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        sys.exit(f"Error: {args.output} exists. Pass --overwrite to replace it.")

    counts = build(str(args.gt), str(args.lq), args.group)
    write(counts, args.output, args.relative, args.group)

    total = sum(counts.values())
    print(f"Wrote {args.output}: {len(counts):,} pairs, {total:,} samples per epoch.")
    if args.group != "none":
        by_group: Counter[str] = Counter()
        for (_, _, label), count in counts.items():
            by_group[label] += count
        for label, count in sorted(by_group.items(), key=lambda kv: -kv[1]):
            print(f"  {label:40s} {count:12,}  {100 * count / total:6.2f}%")


if __name__ == "__main__":
    main()
