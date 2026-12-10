"""Check a training dataset for problems before you train on it.

Paired datasets (HR and LR folders):

    python scripts/data_preparation/check_dataset.py --hr datasets/train/hr --lr datasets/train/lr --scale 4 --lq-size 64

HR-only datasets, for on-the-fly degradations or a GT-only dataset:

    python scripts/data_preparation/check_dataset.py --hr datasets/train/hr --gt-size 256

or the training dataset of a config (``datasets: train:``):

    python scripts/data_preparation/check_dataset.py -opt options/train/SPAN/my_config.yml

The folders are listed and paired with the same rules as the trainer: files match
by their path below the folder without the extension, ``filename_tmpl`` names the
LR file of each HR file, and sidecar files such as ``Thumbs.db`` or ``readme.txt``
are left out. Every image is decoded in full, the way training loads it, so
truncated or corrupt files are found too.

Problems, which make training stop or train on something else than you meant:
files without a partner, files with the same name apart from the extension or
letter case, unreadable files, HR images that aren't exactly ``scale`` times their
LR image, images smaller than the patch size, an HR patch size that isn't a
multiple of the scale, and pairs where one image is grayscale and the other is
color. Notes, which training handles but you may not
expect: images with an alpha channel (training drops it) and grayscale images
(training converts them to RGB).

With -opt, a RealESRGANPairedDataset is checked as a paired dataset, and its HR
folders also the way its on-the-fly half reads them: HR images smaller than
``gt_size + 32`` (the half pads them with black), and sidecar files or files with
the same name apart from the extension, which pairing leaves out but the
on-the-fly half reads, since it lists every file in ``dataroot_gt``.

Exit status: 0 when no problems were found, 1 when there were problems (or the
check stopped early), 2 when the command line or config can't be used.

Zip datasets aren't read: check the folders before you zip them. Datasets that use
``meta_info`` or the lmdb backend aren't supported either.
"""

# This script imports only the standard library, pyvips and pyyaml, so worker
# processes don't load torch (see _common.py).
import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from _common import (
    EXAMPLES,
    Listing,
    PoolBrokenError,
    Report,
    add_workers_argument,
    case_duplicates,
    is_sidecar,
    list_folder,
    pair_names,
    parse_size,
    pool_broken_message,
    run_jobs,
    stem_of,
    templated_stem,
    vipsimfrompath,
)

PAIRED_TYPES = ("pairedimagedataset", "realesrganpaireddataset")
HR_ONLY_TYPES = ("realesrgandataset", "singlegtdataset")
# The on-the-fly dataset crops gt_size + this many pixels before degrading, and
# pads smaller images (traiNNer/data/realesrgan_dataset.py).
OTF_TYPE = "realesrgandataset"
OTF_MARGIN = 32
# Builds a paired dataset and an on-the-fly dataset on the same dataroot_gt
# (traiNNer/data/realesrgan_paired_dataset.py).
PAIRED_OTF_TYPE = "realesrganpaireddataset"

UNREADABLE = "Files that can't be read as images"
SAME_NAME = "Files with the same name apart from the extension or letter case"
BROKEN = "Hidden files (names starting with a dot) and broken links: the trainer's folder scan stops with an error on them"
OTF_EXTRA = (
    "Files in the HR folder that pairing leaves out but the on-the-fly half of "
    "RealESRGANPairedDataset reads (it lists every file in dataroot_gt)"
)
RATIO = "Pairs where the HR image isn't exactly scale times the LR image (training stops on them)"
GRAY_COLOR = "Pairs where one image is grayscale and the other is color"
ALPHA = "Images with an alpha channel (training drops the alpha channel)"
GRAY = "Grayscale images (training converts them to RGB)"


class UsageError(Exception):
    """The command line or config can't be used; exit status 2."""


@dataclass
class Dataset:
    """What to check, from the command line or a config."""

    hr: list[Path] = field(default_factory=list)
    lr: list[Path] = field(default_factory=list)
    manifest: Path | None = None
    scale: int | None = None
    filename_tmpl: str = "{}"
    lq_size: tuple[int, int] | None = None
    gt_size: tuple[int, int] | None = None
    # HR images must be this many pixels larger than the HR patch
    margin: int = 0
    # an on-the-fly dataset also reads every file in the HR folders of a paired
    # dataset (RealESRGANPairedDataset)
    otf_reads_hr: bool = False


def expand_home(path: Path) -> Path:
    """``~`` expanded as the trainer's ``osp.expanduser`` does it.

    Unlike ``Path.expanduser``, this leaves ``~user`` of an unknown user as it is
    instead of raising, so the path is then reported as not found.
    """
    return Path(os.path.expanduser(path))


def inspect(path: str) -> tuple[int, int, int]:
    """Decode the whole image as training loads it; return width, height, bands."""
    img: Any = vipsimfrompath(path)
    img.avg()  # reads every pixel, so a truncated file fails here
    return img.width, img.height, img.bands


def size_option(value: Any, key: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int) and value > 0:
        return value, value
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int) and v > 0 for v in value)
    ):
        return value[0], value[1]
    raise UsageError(f"{key} must be a number or [width, height], not {value!r}")


def from_config(path: Path) -> Dataset:
    """The training dataset of a config file. Paths are used as train.py uses
    them: relative to the current folder, with ``~`` expanded in dataroot_gt and
    dataroot_lq."""
    try:
        with open(path, encoding="utf-8") as f:
            opt = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        raise UsageError(f"Can't read the config {path}: {exc}") from exc
    try:
        train = opt["datasets"]["train"]
    except (KeyError, TypeError):
        raise UsageError(f"{path} has no datasets: train: section.") from None
    if not isinstance(train, dict):
        raise UsageError(
            f"The datasets: train: section of {path} is empty or not a mapping."
        )
    kind = str(train.get("type", "")).lower()
    if train.get("meta_info") is not None:
        raise UsageError(
            "The training dataset uses meta_info, which this script doesn't read. "
            "Check its folders with --hr and --lr instead."
        )
    io_backend = train.get("io_backend") or {}
    if not isinstance(io_backend, dict) or io_backend.get("type", "disk") != "disk":
        raise UsageError("Only datasets with io_backend type disk can be checked.")
    if kind not in PAIRED_TYPES + HR_ONLY_TYPES:
        raise UsageError(
            f"Dataset type {train.get('type')!r} isn't supported; this script checks "
            f"{', '.join(PAIRED_TYPES + HR_ONLY_TYPES)}."
        )

    def folders(key: str) -> list[Path]:
        value = train.get(key)
        if value is None:
            return []
        values = value if isinstance(value, list) else [value]
        if not all(isinstance(v, str) for v in values):
            raise UsageError(
                f"{key} must be a folder or a list of folders, not {value!r}"
            )
        return [expand_home(Path(v)) for v in values]

    manifest = train.get("manifest")
    if manifest is not None and not isinstance(manifest, str):
        raise UsageError(f"manifest must be a file path, not {manifest!r}")
    filename_tmpl = train.get("filename_tmpl", "{}")
    if not isinstance(filename_tmpl, str):
        raise UsageError(
            f"filename_tmpl must be text such as '{{}}x4', not {filename_tmpl!r}"
        )

    ds = Dataset(
        hr=folders("dataroot_gt"),
        lr=folders("dataroot_lq") if kind in PAIRED_TYPES else [],
        manifest=Path(manifest) if manifest else None,
        scale=opt.get("scale"),
        filename_tmpl=filename_tmpl,
        lq_size=size_option(train.get("lq_size"), "lq_size"),
        gt_size=size_option(train.get("gt_size"), "gt_size"),
        margin=OTF_MARGIN if kind in (OTF_TYPE, PAIRED_OTF_TYPE) else 0,
        otf_reads_hr=kind == PAIRED_OTF_TYPE,
    )
    if not isinstance(ds.scale, int) or ds.scale < 1:
        raise UsageError(f"{path} has no valid top-level scale.")
    if ds.manifest is not None and (ds.hr or ds.lr):
        raise UsageError(
            "The training dataset sets both manifest and dataroot_gt/dataroot_lq, "
            "which training rejects."
        )
    if ds.manifest is None and not ds.hr:
        raise UsageError("The training dataset sets no dataroot_gt or manifest.")
    if kind == PAIRED_OTF_TYPE and ds.manifest is not None:
        raise UsageError(
            f"The {train.get('type')} dataset needs dataroot_gt: its on-the-fly "
            "half lists dataroot_gt and doesn't read a manifest."
        )
    if kind in PAIRED_TYPES and ds.manifest is None and not ds.lr:
        raise UsageError(f"The {train.get('type')} dataset sets no dataroot_lq.")
    if ds.lq_size and ds.gt_size:
        raise UsageError("The training dataset sets both lq_size and gt_size.")
    return ds


def from_args(args: argparse.Namespace) -> Dataset:
    ds = Dataset(
        hr=args.hr or [],
        lr=args.lr or [],
        manifest=args.manifest,
        scale=args.scale,
        filename_tmpl=args.filename_tmpl,
        lq_size=args.lq_size,
        gt_size=args.gt_size,
    )
    if ds.manifest is not None and (ds.hr or ds.lr):
        raise UsageError("Use either --manifest or --hr/--lr, not both.")
    if ds.manifest is None and not ds.hr:
        raise UsageError(
            "Give --hr (and --lr for a paired dataset), --manifest or -opt."
        )
    if ds.lr and not ds.hr:
        raise UsageError("--lr needs --hr.")
    if (ds.lr or ds.manifest) and ds.scale is None:
        raise UsageError("Paired datasets need --scale.")
    if ds.lq_size and ds.gt_size:
        raise UsageError("Give either --lq-size or --gt-size, not both.")
    return ds


def validate(ds: Dataset) -> None:
    if ds.scale is not None and ds.scale < 1:
        raise UsageError("The scale must be at least 1.")
    if ds.lr and len(ds.lr) != len(ds.hr):
        raise UsageError(
            f"{len(ds.hr)} HR folders but {len(ds.lr)} LR folders: the trainer pairs "
            "the first HR folder with the first LR folder, and so on."
        )
    for folder in ds.hr + ds.lr:
        if folder.suffix.lower() == ".zip":
            raise UsageError(
                f"{folder} is a zip archive, which this script doesn't read. Check "
                "the folders before you zip them."
            )
        if not folder.is_dir():
            raise UsageError(f"Folder not found: {folder}")
    if ds.manifest is not None and not expand_home(ds.manifest).is_file():
        raise UsageError(f"Manifest file not found: {ds.manifest}")
    if "{}" not in ds.filename_tmpl:
        raise UsageError(f"filename_tmpl {ds.filename_tmpl!r} needs a {{}}.")
    try:
        ds.filename_tmpl.format("x")
    except (IndexError, KeyError, ValueError):
        raise UsageError(
            f"filename_tmpl {ds.filename_tmpl!r} can't be filled in: use one {{}} "
            "and no other braces."
        ) from None
    if ds.lq_size and ds.scale is None:
        raise UsageError("--lq-size on an HR-only dataset needs --scale.")


def read_manifest(path: Path, report: Report) -> list[tuple[Path, Path]]:
    """Pairs from a manifest, as ``traiNNer.data.manifest.read_manifest`` reads it.

    Lines the trainer rejects are reported instead of stopping the check.
    """
    path = expand_home(path)
    # the folder the manifest's path names, without following a symlinked
    # manifest to its target, as the trainer does
    base = Path(os.path.dirname(os.path.abspath(path)))
    pairs = []
    heading = "Manifest lines that training rejects"
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            where = f"line {lineno}"
            if len(fields) not in (3, 4):
                report.add(
                    heading,
                    f"{where}: {len(fields)} tab-separated fields, expected count, "
                    "lq_path, gt_path and an optional group",
                )
                continue
            try:
                count = int(fields[0])
            except ValueError:
                report.add(heading, f"{where}: count {fields[0]!r} isn't a number")
                continue
            if count < 1:
                report.add(heading, f"{where}: count {count} is below 1")
                continue
            if not fields[1] or not fields[2]:
                report.add(heading, f"{where}: empty path")
                continue
            lr, hr = (base / expand_home(Path(p)) for p in fields[1:3])
            pairs.append((lr, hr))
    if not pairs and heading not in report.groups:
        report.add(heading, "the manifest lists no image pairs")
    return pairs


def list_side(folder: Path, report: Report) -> Listing:
    listing = list_folder(folder)
    for name in listing.broken:
        report.add(BROKEN, str(listing.path(name)))
    return listing


def check_names(
    listing: Listing,
    names: list[str],
    shadowed: list[tuple[str, str]],
    report: Report,
) -> None:
    """Report files the trainer leaves out or uses twice because of their names."""
    for name, kept in shadowed:
        report.add(
            SAME_NAME,
            f"{listing.path(name)} (training uses {listing.path(kept).name} instead)",
        )
    stems: dict[str, list[str]] = {}
    for name in names:
        stems.setdefault(stem_of(name), []).append(name)
    for group in stems.values():
        if len(group) > 1:
            report.add(
                SAME_NAME,
                ", ".join(str(listing.path(n)) for n in group)
                + " (all are used: likely the same image more than once)",
            )
    for group in case_duplicates(names):
        report.add(
            SAME_NAME,
            ", ".join(str(listing.path(n)) for n in group)
            + " (only letter case differs: Windows and macOS keep only one)",
        )


def case_hint(stem: str, others: dict[str, tuple[str, str]]) -> str:
    """A hint naming the used file whose stem matches ``stem`` apart from case.

    ``others`` maps each casefolded stem to that stem and its file name.
    """
    other_stem, name = others.get(stem.casefold(), (stem, ""))
    return f" (letter case differs from {name})" if other_stem != stem else ""


def collect_pairs(
    ds: Dataset, report: Report, notes: list[str]
) -> tuple[list[tuple[Path, Path]], list[Path]]:
    """Pairs to check and HR-only images to check."""
    if ds.manifest is not None:
        pairs = read_manifest(ds.manifest, report)
        heading = "Files listed in the manifest that don't exist"
        for path in sorted({p for pair in pairs for p in pair}):
            if not path.is_file():
                report.add(heading, str(path))
        return [p for p in pairs if p[0].is_file() and p[1].is_file()], []

    if not ds.lr:
        singles: list[Path] = []
        for folder in ds.hr:
            listing = list_side(folder, report)
            check_names(listing, listing.names, [], report)
            singles += [listing.path(n) for n in listing.names]
        return [], singles

    pairs: list[tuple[Path, Path]] = []
    templated = ds.filename_tmpl != "{}"
    for hr_folder, lr_folder in zip(ds.hr, ds.lr, strict=True):
        hr = list_side(hr_folder, report)
        lr = list_side(lr_folder, report)
        pairing = pair_names(lr.names, hr.names, ds.filename_tmpl)
        if pairing.sidecars:
            notes.append(
                f"{len(pairing.sidecars)} sidecar files (such as "
                f"{pairing.sidecars[0]}) in {hr_folder} or {lr_folder} are left "
                "out, as training does."
            )
        check_names(lr, pairing.lr_used, pairing.lr_shadowed, report)
        check_names(hr, pairing.hr_used, pairing.hr_shadowed, report)
        if ds.otf_reads_hr:
            # the on-the-fly half has no sidecar filter or same-stem rule
            for name in [n for n in hr.names if is_sidecar(n)]:
                report.add(OTF_EXTRA, f"{hr.path(name)} (a sidecar file)")
            for name, kept in pairing.hr_shadowed:
                report.add(
                    OTF_EXTRA,
                    f"{hr.path(name)} (same name as {hr.path(kept).name} apart "
                    "from the extension)",
                )
        # only files that pairing uses: not sidecars or files left out for
        # another file with the same name apart from the extension
        lr_stems = {stem_of(n).casefold(): (stem_of(n), n) for n in pairing.lr_used}
        hr_stems = {stem_of(n).casefold(): (stem_of(n), n) for n in pairing.hr_used}
        if templated and pairing.hr_only and not pairing.pairs:
            # training raises when no HR file in a folder pair finds its LR file
            hr_heading = (
                f"HR files with no LR file named by filename_tmpl "
                f"{ds.filename_tmpl!r} (none pair, so training stops with an error)"
            )
            lr_heading = (
                "LR files that no HR file pairs with (training doesn't use them)"
            )
        elif templated:
            hr_heading = (
                f"HR files with no LR file named by filename_tmpl "
                f"{ds.filename_tmpl!r} (training skips them)"
            )
            lr_heading = (
                "LR files that no HR file pairs with (training doesn't use them)"
            )
        else:
            hr_heading = "HR files with no LR file (training stops with an error)"
            lr_heading = "LR files with no HR file (training stops with an error)"
        for name in pairing.hr_only:
            want = templated_stem(stem_of(name), ds.filename_tmpl)
            report.add(hr_heading, f"{hr.path(name)}{case_hint(want, lr_stems)}")
        hr_wanted: dict[str, tuple[str, str]] = {}
        for name in pairing.hr_used:
            want = templated_stem(stem_of(name), ds.filename_tmpl)
            hr_wanted[want.casefold()] = (want, name)
        for name in pairing.lr_only:
            hint = case_hint(stem_of(name), hr_wanted if templated else hr_stems)
            report.add(lr_heading, f"{lr.path(name)}{hint}")
        pairs += [(lr.path(a), hr.path(b)) for a, b in pairing.pairs]
    return pairs, []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check a training dataset for problems before training. Exit "
        "status: 0 no problems, 1 problems found, 2 unusable command line or config.",
    )
    source = parser.add_argument_group("dataset (give --hr, --manifest or -opt)")
    source.add_argument(
        "--hr",
        type=Path,
        nargs="+",
        help="HR (dataroot_gt) folders. Without --lr, they're checked as an "
        "HR-only dataset (on-the-fly degradations or a GT-only dataset)",
    )
    source.add_argument(
        "--lr",
        type=Path,
        nargs="+",
        help="LR (dataroot_lq) folders, paired with the --hr folders in order",
    )
    source.add_argument(
        "--manifest", type=Path, help="manifest file listing the pairs (TSV)"
    )
    source.add_argument(
        "-opt",
        type=Path,
        help="training config: check its datasets: train: section, with its scale, "
        "filename_tmpl and lq_size or gt_size. Can't be combined with the options above "
        "or below in this group",
    )
    source.add_argument("--scale", type=int, help="upscaling factor of the dataset")
    source.add_argument(
        "--filename-tmpl",
        default="{}",
        help="name of each LR file, with {} standing for the HR file's name without "
        "extension, such as {}x4 for DIV2K (default: {})",
    )
    sizes = source.add_mutually_exclusive_group()
    sizes.add_argument(
        "--lq-size",
        type=parse_size,
        metavar="SIZE",
        help="training patch size in LR pixels (N or WxH), as lq_size in a config",
    )
    sizes.add_argument(
        "--gt-size",
        type=parse_size,
        metavar="SIZE",
        help="training patch size in HR pixels (N or WxH), as gt_size in a config. "
        "The on-the-fly (RealESRGAN) dataset crops gt_size + 32 pixels, so for it "
        "give gt_size + 32 here, or use -opt, which adds the 32",
    )
    add_workers_argument(parser)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=f"list every file with a problem (default: the first {EXAMPLES} of each kind)",
    )
    parser.add_argument(
        "--report", type=Path, help="also write the full list of problems to this file"
    )
    args = parser.parse_args()

    try:
        if args.opt is not None:
            given = [
                f"--{k.replace('_', '-')}"
                for k in ("hr", "lr", "manifest", "scale", "lq_size", "gt_size")
                if getattr(args, k) is not None
            ]
            if args.filename_tmpl != "{}":
                given.append("--filename-tmpl")
            if given:
                raise UsageError(f"-opt can't be combined with {', '.join(given)}.")
            ds = from_config(args.opt)
        else:
            ds = from_args(args)
        validate(ds)
    except UsageError as exc:
        parser.print_usage(sys.stderr)
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = Report()
    notes: list[str] = []
    pairs, singles = collect_pairs(ds, report, notes)

    files = sorted({p for pair in pairs for p in pair} | set(singles))
    info: dict[Path, tuple[int, int, int]] = {}

    def failed(index: int, reason: str) -> None:
        report.add(UNREADABLE, f"{files[index]}: {reason}")

    print(f"Reading {len(files)} images...", flush=True)
    try:
        for i, result in run_jobs(
            inspect, [(str(f),) for f in files], args.workers, failed
        ):
            info[files[i]] = result
    except PoolBrokenError as exc:
        print(
            pool_broken_message(exc, "The check stopped before every image was read."),
            file=sys.stderr,
        )
        return 1

    alpha = [f for f in files if f in info and info[f][2] in (2, 4)]
    gray = [f for f in files if f in info and info[f][2] in (1, 2)]

    lq_patch = ds.lq_size
    gt_patch = ds.gt_size
    if (
        ds.scale is not None
        and gt_patch
        and (gt_patch[0] % ds.scale or gt_patch[1] % ds.scale)
    ):
        report.add(
            "Patch size: the HR patch isn't a multiple of the scale (training stops "
            "when it crops the HR patch)",
            f"gt_size {gt_patch[0]}x{gt_patch[1]}, scale {ds.scale}",
        )
    if ds.scale is not None:
        if lq_patch is None and gt_patch is not None:
            lq_patch = (gt_patch[0] // ds.scale, gt_patch[1] // ds.scale)
        if gt_patch is None and lq_patch is not None:
            gt_patch = (lq_patch[0] * ds.scale, lq_patch[1] * ds.scale)

    for lr, hr in pairs:
        if lr not in info or hr not in info:
            continue
        (lw, lh, lb), (hw, hh, hb) = info[lr], info[hr]
        assert ds.scale is not None
        if (hw, hh) != (lw * ds.scale, lh * ds.scale):
            report.add(
                RATIO,
                f"{hr} is {hw}x{hh}, {lr} is {lw}x{lh} "
                f"(expected HR {lw * ds.scale}x{lh * ds.scale})",
            )
        if lq_patch and (lw < lq_patch[0] or lh < lq_patch[1]):
            report.add(
                f"LR images smaller than the {lq_patch[0]}x{lq_patch[1]} LR patch "
                "(training stops on them)",
                f"{lr} is {lw}x{lh}",
            )
        if (lb in (1, 2)) != (hb in (1, 2)):
            report.add(
                GRAY_COLOR,
                f"{hr} is {'grayscale' if hb in (1, 2) else 'color'}, "
                f"{lr} is {'grayscale' if lb in (1, 2) else 'color'}",
            )
    if gt_patch:
        need = (gt_patch[0] + ds.margin, gt_patch[1] + ds.margin)
        if ds.margin:
            small = (
                f"{'HR images' if ds.otf_reads_hr else 'Images'} smaller than "
                f"{need[0]}x{need[1]}, the HR patch plus {ds.margin} pixels that "
                "the on-the-fly dataset crops before degrading (training pads them "
                "with black)"
            )
        else:
            small = (
                f"Images smaller than the {gt_patch[0]}x{gt_patch[1]} HR patch "
                "(training pads them with black)"
            )
        # the on-the-fly half of RealESRGANPairedDataset crops the HR images too
        sized = singles + ([hr for _, hr in pairs] if ds.otf_reads_hr else [])
        for path in sized:
            if path in info:
                w, h, _ = info[path]
                if w < need[0] or h < need[1]:
                    report.add(small, f"{path} is {w}x{h}")
    if not files and not report:
        report.add(
            "No images found", ", ".join(str(f) for f in ds.hr) or str(ds.manifest)
        )

    note_report = Report()
    for path in alpha:
        note_report.add(ALPHA, str(path))
    for path in gray:
        note_report.add(GRAY, str(path))

    what = f"{len(pairs)} pairs" if (ds.lr or ds.manifest) else f"{len(singles)} images"
    limit = None if args.verbose else EXAMPLES
    lines = [f"Checked {what} ({len(info)} of {len(files)} files read)."]
    lines += notes
    if note_report:
        lines += ["", "Notes:", note_report.render(limit)]
    if report:
        lines += ["", "Problems:", report.render(limit)]
        kinds = len(report.groups)
        lines += ["", f"Found {kinds} kind{'s' if kinds > 1 else ''} of problem."]
    else:
        lines += ["", "No problems found."]
    print("\n".join(lines))

    if args.report is not None:
        full = [lines[0], *notes]
        if note_report:
            full += ["", "Notes:", note_report.render(None)]
        full += (
            ["", "Problems:", report.render(None)]
            if report
            else ["", "No problems found."]
        )
        args.report.write_text("\n".join(full) + "\n", encoding="utf-8")
        print(f"Full report written to {args.report}")
    return 1 if report else 0


if __name__ == "__main__":
    sys.exit(main())
