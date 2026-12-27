import random
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from typing import Any

import numpy as np
import pyvips
import torch

from traiNNer.data.base_dataset import BaseDataset
from traiNNer.data.content_augment import (
    ContentAugProbs,
    apply_content_aug,
    sample_content_aug,
    to_unit_float,
)
from traiNNer.data.data_util import (
    lmdb_image_sizes,
    paired_paths_from_folder,
    paired_paths_from_lmdb,
    paired_paths_from_meta_info_file,
)
from traiNNer.data.ijn_degrade import HALFTONES, LinedPairs
from traiNNer.data.manifest import ManifestPaths, log_manifest, read_manifest
from traiNNer.data.transforms import (
    augment_np_pair,
    get_vips_dtype,
    paired_random_crop_vips,
    patch_wh,
)
from traiNNer.utils import get_root_logger
from traiNNer.utils.img_util import (
    img2rgb,
    normalize_,
    vips_image_size,
    vipsimread,
)
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.registry import DATASET_REGISTRY
from traiNNer.utils.types import DataFeed
from traiNNer.utils.zip_util import close_zip_payloads

# Pairs listed by name in the size error; the rest are only counted.
LISTED_PAIRS = 5
# Threads reading image headers. Most of the time is spent waiting on the disk.
HEADER_THREADS = 16


def _size_problem(
    lq_path: str,
    gt_path: str,
    scale: int,
    lq_patch: tuple[int, int],
    size_of: Callable[[str], tuple[int, int]],
) -> str | None:
    """Why ``paired_random_crop_vips`` would reject this pair, or None."""
    try:
        lq_w, lq_h = size_of(lq_path)
        gt_w, gt_h = size_of(gt_path)
    except (pyvips.Error, OSError, KeyError) as exc:
        first_line = str(exc).strip().splitlines()[0]
        return f"can't read the image size ({first_line}): LR {lq_path}, HR {gt_path}"
    if gt_w != lq_w * scale or gt_h != lq_h * scale:
        return (
            f"HR {gt_w}x{gt_h} is not {scale}x LR {lq_w}x{lq_h}: "
            f"LR {lq_path}, HR {gt_path}"
        )
    if lq_w < lq_patch[0] or lq_h < lq_patch[1]:
        return (
            f"LR {lq_w}x{lq_h} is smaller than the {lq_patch[0]}x{lq_patch[1]} "
            f"LR crop: {lq_path}"
        )
    return None


def check_pair_sizes(
    pairs: Iterable[tuple[str, str]],
    scale: int,
    gt_size: int | tuple[int, int],
    name: str,
    size_of: Callable[[str], tuple[int, int]] = vips_image_size,
) -> None:
    """Raise if a training pair can't be cropped, listing the first few.

    ``pairs`` are (lq_path, gt_path). ``size_of`` gives an image's (width,
    height); by default it reads only the image header. Checks what
    ``paired_random_crop_vips`` checks for every crop: HR exactly ``scale`` times
    LR, and LR at least the LR crop (``gt_size // scale``) in both dimensions.
    """
    gt_w, gt_h = patch_wh(gt_size)
    lq_patch = (gt_w // scale, gt_h // scale)
    pairs = list(dict.fromkeys(pairs))
    start = time.perf_counter()
    with ThreadPoolExecutor(HEADER_THREADS) as pool:
        found = pool.map(
            _size_problem,
            [lq for lq, _ in pairs],
            [gt for _, gt in pairs],
            repeat(scale),
            repeat(lq_patch),
            repeat(size_of),
        )
        problems = [p for p in found if p is not None]
    # Leave no zip open in the main process: workers open their own.
    close_zip_payloads()
    get_root_logger().info(
        "Dataset %s: checked the image sizes of %d pairs in %.1f s. "
        "Set check_image_sizes: false in this dataset to skip the check.",
        name,
        len(pairs),
        time.perf_counter() - start,
    )
    if not problems:
        return
    listed = "\n".join(f"  - {p}" for p in problems[:LISTED_PAIRS])
    more = (
        f"\n  ... and {len(problems) - LISTED_PAIRS} more"
        if len(problems) > LISTED_PAIRS
        else ""
    )
    raise ValueError(
        f"Dataset {name}: {len(problems)} of {len(pairs)} training pairs can't be "
        f"cropped. Each HR image must be exactly {scale}x its LR image, and each "
        f"LR image at least {lq_patch[0]}x{lq_patch[1]} (the LR crop, lq_size).\n"
        f"{listed}{more}\n"
        "Fix or remove these pairs, or lower lq_size."
    )


@DATASET_REGISTRY.register()
class PairedImageDataset(BaseDataset):
    """Paired image dataset for image restoration.

    Read LQ (Low Quality, e.g. LR (Low Resolution), blurry, noisy, etc) and GT image pairs.

    The pairs come from the first of these that applies:

    1. **manifest**: Read weighted pairs from a manifest file. If opt['manifest'] is set.
    2. **lmdb**: Read the keys of LMDB folders. If opt['io_backend'] type is lmdb.
    3. **meta_info**: Pair the names a meta information file lists. \
        If opt['meta_info'] is set.
    4. **folder**: Scan folders and zip archives and pair their files by name.

    Args:
        opt (dict): Config for train datasets. It contains the following keys:
        dataroot_gt (str): Data root path for gt.
        dataroot_lq (str): Data root path for lq.
        meta_info (str): Path for meta information file.
        io_backend (dict): IO backend type and other kwarg.
        filename_tmpl (str): Template for each filename. Note that the template excludes the file extension.
            Default: '{}'.
        gt_size (int): Cropped patched size for gt patches.
        use_hflip (bool): Use horizontal flips.
        use_rot (bool): Use rotation (use vertical flip and transposing h and w for implementation).
        scale (bool): Scale, which will be added automatically.
        phase (str): 'train' or 'val'.
    """

    def __init__(self, opt: DatasetOptions) -> None:
        super().__init__(opt)
        self._decoded: OrderedDict[str, tuple[pyvips.Image, int]] = OrderedDict()
        self._decoded_bytes = 0
        self.mean = opt.mean
        self.std = opt.std
        self.color = opt.color != "y"
        self.lined: LinedPairs | None = None
        if opt.line_sources is not None and opt.phase == "train":
            if opt.scale != 2:
                raise ValueError(f"line_sources needs scale 2, got {opt.scale}")
            self.lined = LinedPairs(
                opt.line_sources, opt.line_prob, opt.remake_prob, opt.line_flat_prob
            )
            if self.lined.has_halftone and (
                self.mean is not None or ContentAugProbs.from_opt(opt).any
            ):
                raise ValueError(
                    "line_sources with halftones can't be used with mean, std or content augmentation"
                )

        if opt.manifest is not None:
            self._init_manifest(opt)
            return

        assert isinstance(opt.dataroot_lq, list), (
            f"dataroot_lq must be defined for dataset {opt.name}"
        )
        assert isinstance(opt.dataroot_gt, list), (
            f"dataroot_gt must be defined for dataset {opt.name}"
        )

        self.filename_tmpl = opt.filename_tmpl
        self.gt_folder, self.lq_folder = opt.dataroot_gt, opt.dataroot_lq

        if self.io_backend_opt["type"] == "lmdb":
            self.io_backend_opt["db_paths"] = [*self.lq_folder, *self.gt_folder]
            self.io_backend_opt["client_keys"] = [*self.lq_folder, *self.gt_folder]
            self.paths = paired_paths_from_lmdb(
                (self.lq_folder, self.gt_folder), ("lq", "gt")
            )
        elif self.opt.meta_info is not None:
            self.paths = paired_paths_from_meta_info_file(
                (self.lq_folder, self.gt_folder),
                ("lq", "gt"),
                self.opt.meta_info,
                self.filename_tmpl,
            )
        else:
            self.paths = paired_paths_from_folder(
                (self.lq_folder, self.gt_folder), ("lq", "gt"), self.filename_tmpl
            )
        self._check_sizes()

    def _check_sizes(self) -> None:
        """Fail at startup on pairs every training crop would reject. Validation
        isn't cropped. LMDB sizes come from each LMDB's meta_info.txt."""
        if self.opt.phase != "train" or not self.opt.check_image_sizes:
            return
        assert self.opt.scale is not None
        assert self.opt.gt_size is not None
        if isinstance(self.paths, ManifestPaths):
            pairs = zip(self.paths.lq_paths, self.paths.gt_paths, strict=True)
        else:
            pairs = ((p["lq_path"], p["gt_path"]) for p in self.paths)
        size_of: Callable[[str], tuple[int, int]] = vips_image_size
        if self.io_backend_opt["type"] == "lmdb":
            sizes = lmdb_image_sizes(list(self.io_backend_opt["db_paths"]))
            size_of = sizes.__getitem__
            # a meta_info.txt without sizes leaves those pairs unchecked
            pairs = ((lq, gt) for lq, gt in pairs if lq in sizes and gt in sizes)
        check_pair_sizes(
            pairs, self.opt.scale, self.opt.gt_size, self.opt.name, size_of
        )

    def _init_manifest(self, opt: DatasetOptions) -> None:
        assert opt.manifest is not None
        if opt.phase != "train":
            raise ValueError(
                f"Dataset {opt.name}: manifest is supported for training datasets "
                "only. Use dataroot_gt and dataroot_lq for validation."
            )
        if opt.dataroot_gt is not None or opt.dataroot_lq is not None:
            raise ValueError(
                f"Dataset {opt.name}: set either manifest or dataroot_gt/dataroot_lq, not both."
            )
        if opt.meta_info is not None:
            raise ValueError(
                f"Dataset {opt.name}: manifest and meta_info can't be used together."
            )
        if self.io_backend_opt["type"] != "disk":
            raise ValueError(
                f"Dataset {opt.name}: manifest needs io_backend type disk, "
                f"not {self.io_backend_opt['type']}."
            )
        self.filename_tmpl = opt.filename_tmpl
        self.paths = read_manifest(opt.manifest)
        log_manifest(self.paths, opt.manifest)
        self._check_sizes()

    def __getstate__(self) -> dict[str, Any]:
        # Spawned workers open their own handles and fill their own cache.
        return {
            **vars(self),
            "file_client": None,
            "_decoded": OrderedDict(),
            "_decoded_bytes": 0,
        }

    def _read_image(self, path: str) -> pyvips.Image:
        cached = self._decoded.get(path)
        if cached is not None:
            self._decoded.move_to_end(path)
            return cached[0]

        image = vipsimread(path, self.get_file_client())
        limit = self.opt.decoded_cache_mib * 2**20
        # A .v file is memory-mapped, so a crop reads only its own pixels. Copying
        # the whole image into the cache would read more on every miss.
        if (
            limit
            and self.opt.phase == "train"
            and self.io_backend_opt["type"] == "disk"
            and not path.lower().endswith(".v")
        ):
            size = (
                int(image.width)
                * int(image.height)
                * int(image.bands)
                * np.dtype(get_vips_dtype(image)).itemsize
            )
            if size <= limit:
                while self._decoded_bytes + size > limit:
                    _, (_, evicted) = self._decoded.popitem(last=False)
                    self._decoded_bytes -= evicted
                try:
                    image = image.copy_memory()
                except pyvips.Error as exc:
                    raise OSError(
                        f"Could not decode {path} into the image cache: {exc}"
                    ) from exc
                self._decoded[path] = (image, size)
                self._decoded_bytes += size
        return image

    def __getitem__(self, index: int) -> DataFeed:
        scale = self.opt.scale
        assert scale is not None
        gt_path = self.paths[index]["gt_path"]
        lq_path = self.paths[index]["lq_path"]
        vips_img_gt = self._read_image(gt_path)
        vips_img_lq = self._read_image(lq_path)

        halftone: tuple[np.ndarray, tuple[int, ...]] | None = None

        # augmentation for training
        if self.opt.phase == "train":
            assert self.opt.gt_size is not None
            assert self.opt.use_hflip is not None
            assert self.opt.use_rot is not None

            # Decide flip/rotation before cropping so we can crop first (preserving
            # libvips sequential PNG streaming) and augment only the small patch.
            # Only rotate 90 degrees if the rotated crop fits the image.
            gt_patch_w, gt_patch_h = patch_wh(self.opt.gt_size)
            rot90_fits = (
                vips_img_lq.height >= gt_patch_w // scale
                and vips_img_lq.width >= gt_patch_h // scale
            )
            do_hflip = self.opt.use_hflip and random.random() < 0.5
            do_vflip = self.opt.use_rot and random.random() < 0.5
            do_rot90 = self.opt.use_rot and rot90_fits and random.random() < 0.5

            crop_size: tuple[int, int] = (
                (gt_patch_h, gt_patch_w) if do_rot90 else (gt_patch_w, gt_patch_h)
            )
            source = self.lined.pick(lq_path) if self.lined else None
            if self.lined and source and source[1] in HALFTONES:
                size = (crop_size[0] // scale, crop_size[1] // scale)
                img_gt, halftone_hr, place = self.lined.halftone(
                    self._read_image(source[0]), vips_img_lq, size, draw=source[2]
                )
                img_lq = np.zeros((size[1], size[0], 3), np.uint8)
                flips = (int(do_hflip), int(do_vflip), int(do_rot90))
                halftone = (
                    halftone_hr,
                    (HALFTONES.index(source[1]), *place, *flips),
                )
            elif self.lined and source:
                size = (crop_size[0] // scale, crop_size[1] // scale)
                img_gt, img_lq = self.lined.make(
                    self._read_image(source[0]),
                    vips_img_lq,
                    source[1],
                    size,
                    draw=source[2],
                )
            else:
                img_gt, img_lq = paired_random_crop_vips(
                    vips_img_gt, vips_img_lq, crop_size, scale, lq_path, gt_path
                )
            img_gt, img_lq = augment_np_pair(
                (img_gt, img_lq),
                force_hflip=do_hflip,
                force_vflip=do_vflip,
                force_rot90=do_rot90,
            )

            assert isinstance(img_gt, np.ndarray)
            assert isinstance(img_lq, np.ndarray)

            probs = ContentAugProbs.from_opt(self.opt)
            if probs.any:
                rng = np.random.default_rng(random.getrandbits(64))
                aug = sample_content_aug(rng, probs)
                if aug.active:
                    img_gt, img_lq = apply_content_aug(
                        aug,
                        to_unit_float(img_gt),
                        to_unit_float(img_lq),
                        rng,
                        probs.size_scale,
                    )
                    assert img_lq is not None
        else:
            img_gt = img2rgb(vips_img_gt.numpy())
            img_lq = img2rgb(vips_img_lq.numpy())

        # crop the unmatched GT images during validation or testing, especially for SR benchmark datasets
        # TODO: It is better to update the datasets, rather than force to crop
        if self.opt.phase != "train":
            img_gt = img_gt[0 : img_lq.shape[0] * scale, 0 : img_lq.shape[1] * scale, :]

        # BGR to RGB, HWC to CHW, numpy to tensor
        img_gt_tensor = self.to_tensor(img_gt)
        img_lq_tensor = self.to_tensor(img_lq)

        # normalize
        if self.mean is not None and self.std is not None:
            normalize_(img_lq_tensor, self.mean, self.std)
            normalize_(img_gt_tensor, self.mean, self.std)

        out: DataFeed = {
            "lq": img_lq_tensor,
            "gt": img_gt_tensor,
            "lq_path": lq_path,
            "gt_path": gt_path,
        }
        if self.lined and self.lined.has_halftone:
            # the model makes these LRs on the GPU; the same size for every sample, so they can be batched
            assert self.opt.gt_size is not None
            w, h = (s // scale for s in patch_wh(self.opt.gt_size))
            side = LinedPairs.halftone_side(w) * LinedPairs.halftone_side(h)
            hr = np.zeros(side * 16 * 3, np.uint8)
            place = np.zeros(12, np.int64)
            if halftone is not None:
                crop = halftone[0]
                hr[: crop.size] = crop.ravel()
                place[:] = (*crop.shape[:2], *halftone[1])
            out["halftone_hr"] = torch.from_numpy(hr)
            out["halftone_place"] = torch.from_numpy(place)
        return out

    def __len__(self) -> int:
        return len(self.paths)

    @property
    def label(self) -> str:
        return "image pairs"
