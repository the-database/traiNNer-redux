# https://github.com/Demetter/TSCUNet_Trainer/blob/main/Train_TSCUNet.py
import os
import posixpath
import random

import torch

from traiNNer.data.base_dataset import BaseDataset
from traiNNer.data.data_util import select_wrapper_prefixes, strip_wrapper
from traiNNer.data.stateful_video_sampler import StreamSpec, compute_held_skip_mask
from traiNNer.data.transforms import (
    augment_np,
    augment_np_pair,
    paired_random_crop_vips,
    patch_wh,
    single_crop_vips,
)
from traiNNer.utils.file_client import FileClient
from traiNNer.utils.img_util import img2rgb, img2tensor, vipsimfrompath
from traiNNer.utils.logger import get_root_logger
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.registry import DATASET_REGISTRY
from traiNNer.utils.types import DataFeed
from traiNNer.utils.zip_util import (
    is_zip_archive,
    list_zip_members,
    make_zip_path,
)

_VIDEO_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".v")


def _list_video_files(root: str, is_zip: bool) -> list[str]:
    if is_zip:
        return list_zip_members(root, suffix=_VIDEO_IMAGE_EXTS)
    return sorted(f for f in os.listdir(root) if f.lower().endswith(_VIDEO_IMAGE_EXTS))


def _join_video_path(root: str, member: str, is_zip: bool) -> str:
    if is_zip:
        return make_zip_path(root, member)
    return os.path.join(root, member)


def _video_pair_score(
    lr_files: list[str], hr_files: list[str], lr_prefix: str, hr_prefix: str
) -> tuple[bool, int]:
    lr_rels = {rel for rel, _ in strip_wrapper(lr_files, lr_prefix)}
    hr_rels = {rel for rel, _ in strip_wrapper(hr_files, hr_prefix)}
    matched = len(lr_rels & hr_rels)
    return matched == len(lr_rels), matched


@DATASET_REGISTRY.register()
class PairedVideoDataset(BaseDataset):
    def __init__(self, opt: DatasetOptions) -> None:
        super().__init__(opt)

        assert opt.dataroot_lq is not None
        assert opt.dataroot_gt is not None
        assert opt.clip_size is not None

        assert isinstance(opt.dataroot_lq, list), (
            f"dataroot_lq must be defined for dataset {opt.name}"
        )
        assert isinstance(opt.dataroot_gt, list), (
            f"dataroot_gt must be defined for dataset {opt.name}"
        )

        self.file_client = None
        self.io_backend_opt = opt.io_backend
        self.dataroot_lq = opt.dataroot_lq
        self.dataroot_gt = opt.dataroot_gt
        self.clip_size = opt.clip_size
        self.temporal_window = opt.temporal_window
        if self.temporal_window < 1:
            raise ValueError(
                f"temporal_window must be >= 1, got {self.temporal_window}"
            )
        if self.temporal_window > 1 and opt.phase != "train":
            # Validation and testing run the network once on one clip and
            # compare one frame: extra frames would reach the network as a
            # clip of the wrong length.
            get_root_logger().warning(
                "temporal_window %d is ignored for the %s dataset %s: it only "
                "applies to training. Using temporal_window 1.",
                self.temporal_window,
                opt.phase,
                opt.name,
            )
            self.temporal_window = 1
        self.gt_size = opt.gt_size
        self.clips: list[tuple[list[str], str]] = []  # (lr_paths, center_hr_path)
        self.clip_hr_paths: list[list[str]] = []  # all temporal_window HR paths
        self.frames: dict[str, list[tuple[str, str | None]]] = {}
        self.index_mapping: list[tuple[str, int]] = []

        logger = get_root_logger()

        total_clips = 0
        total_scenes = 0
        total_lr_frames = self.clip_size + self.temporal_window - 1
        half_clip = self.clip_size // 2

        for i, lq_path in enumerate(self.dataroot_lq):
            gt_path = self.dataroot_gt[i]
            lq_is_zip = is_zip_archive(lq_path)
            gt_is_zip = is_zip_archive(gt_path)

            lr_files = _list_video_files(lq_path, lq_is_zip)

            if not lr_files:
                continue

            hr_files = _list_video_files(gt_path, gt_is_zip)
            (lr_prefix, hr_prefix), hint = select_wrapper_prefixes(
                (lr_files, hr_files),
                (lq_path, gt_path),
                (lq_is_zip, gt_is_zip),
                lambda lp, hp, lr=lr_files, hr=hr_files: _video_pair_score(
                    lr, hr, lp, hp
                ),
            )
            lr_pairs = strip_wrapper(lr_files, lr_prefix)
            hr_rel_to_raw = dict(strip_wrapper(hr_files, hr_prefix))
            if not any(rel in hr_rel_to_raw for rel, _ in lr_pairs):
                logger.warning(
                    "No LR frames in %s have a matching HR frame in %s.%s",
                    lq_path,
                    gt_path,
                    hint,
                )

            scenes: dict[str, list[tuple[str, str]]] = {}
            for rel, raw in lr_pairs:
                rel_dir = posixpath.dirname(rel)
                prefix = posixpath.basename(rel).split("_")[0]
                scene_prefix = f"{rel_dir}/{prefix}" if rel_dir else prefix
                if scene_prefix not in scenes:
                    scenes[scene_prefix] = []
                scenes[scene_prefix].append((rel, raw))

            for scene_prefix, scene_entries in scenes.items():
                full_scene_key = f"{lq_path}_{scene_prefix}"

                if full_scene_key not in self.frames:
                    self.frames[full_scene_key] = [
                        (
                            _join_video_path(lq_path, raw, lq_is_zip),
                            _join_video_path(gt_path, hr_rel_to_raw[rel], gt_is_zip)
                            if rel in hr_rel_to_raw
                            else None,
                        )
                        for rel, raw in scene_entries
                    ]

                n_frames = len(scene_entries)
                n_clips = n_frames - total_lr_frames + 1
                scene_clips = 0

                for start_idx in range(max(n_clips, 0)):
                    hr_rels = [
                        scene_entries[start_idx + half_clip + k][0]
                        for k in range(self.temporal_window)
                    ]

                    if all(rel in hr_rel_to_raw for rel in hr_rels):
                        lr_paths = [
                            _join_video_path(
                                lq_path, scene_entries[start_idx + j][1], lq_is_zip
                            )
                            for j in range(total_lr_frames)
                        ]
                        hr_paths = [
                            _join_video_path(gt_path, hr_rel_to_raw[rel], gt_is_zip)
                            for rel in hr_rels
                        ]
                        self.clips.append(
                            (lr_paths, hr_paths[self.temporal_window // 2])
                        )
                        self.clip_hr_paths.append(hr_paths)

                        self.index_mapping.append((full_scene_key, start_idx))

                        scene_clips += 1

                if scene_clips > 0:
                    total_scenes += 1
                    total_clips += scene_clips

        logger.info(
            "Found %d valid file pairs across %d scenes.",
            total_clips,
            total_scenes,
        )

        if opt.phase == "train" and total_scenes < 100:
            logger.warning(
                "Number of scene pairs is low: %d, training quality may be impacted. Please use more scene pairs for best training results.",
                total_scenes,
            )

    def __len__(self) -> int:
        return len(self.clips)

    def _getitem_stream(self, spec: StreamSpec) -> DataFeed:
        """Load a T-frame stateful TBPTT window with deterministic per-stream crop/aug."""
        scale = self.opt.scale
        assert scale is not None

        lr_clip: list[torch.Tensor] = []
        hr_clip: list[torch.Tensor] = []
        lq_paths: list[str] = []
        hr_paths: list[str] = []

        last_seed: int | None = None
        force_x: int | None = None
        force_y: int | None = None
        force_hflip: bool | None = None
        force_vflip: bool | None = None
        force_rot90: bool | None = None
        crop_lq_w, crop_lq_h = 0, 0
        crop_gt_w, crop_gt_h = 0, 0
        lq_w, lq_h = 0, 0
        gt_w, gt_h = 0, 0

        if self.opt.phase == "train":
            assert self.gt_size is not None
            gt_w, gt_h = patch_wh(self.gt_size)
            lq_w, lq_h = gt_w // scale, gt_h // scale

        for step_idx, (scene_key, frame_idx) in enumerate(spec.steps):
            lq_path, hr_path = self.frames[scene_key][frame_idx]
            assert hr_path is not None
            lq_paths.append(lq_path)
            hr_paths.append(hr_path)

            vips_img_lq = vipsimfrompath(lq_path)
            vips_img_gt = vipsimfrompath(hr_path)

            if self.opt.phase == "train":
                h_lq: int = vips_img_lq.height  # pyright: ignore[reportAssignmentType]
                w_lq: int = vips_img_lq.width  # pyright: ignore[reportAssignmentType]
                step_seed = spec.aug_seeds[step_idx]
                if force_x is None or step_seed != last_seed:
                    last_seed = step_seed
                    rng = random.Random(step_seed)
                    rot90_fits = h_lq >= lq_w and w_lq >= lq_h
                    force_rot90 = (
                        self.opt.use_rot and rot90_fits and rng.random() < 0.5
                    )
                    force_hflip = self.opt.use_hflip and rng.random() < 0.5
                    force_vflip = self.opt.use_rot and rng.random() < 0.5
                    if force_rot90:
                        crop_lq_w, crop_lq_h = lq_h, lq_w
                        crop_gt_w, crop_gt_h = gt_h, gt_w
                    else:
                        crop_lq_w, crop_lq_h = lq_w, lq_h
                        crop_gt_w, crop_gt_h = gt_w, gt_h
                    if h_lq < crop_lq_h or w_lq < crop_lq_w:
                        raise ValueError(
                            f"LQ ({h_lq}, {w_lq}) is smaller than patch size "
                            f"({crop_lq_h}, {crop_lq_w}). Please remove {lq_path}."
                        )
                    force_y = rng.randint(0, h_lq - crop_lq_h)
                    force_x = rng.randint(0, w_lq - crop_lq_w)

                assert force_x is not None and force_y is not None
                # Clamp crop origin if a mid-window cut jumped to a smaller scene
                cur_x = min(force_x, max(0, w_lq - crop_lq_w))
                cur_y = min(force_y, max(0, h_lq - crop_lq_h))
                img_gt, img_lq = paired_random_crop_vips(
                    vips_img_gt,
                    vips_img_lq,
                    (crop_gt_w, crop_gt_h),
                    scale,
                    lq_path,
                    hr_path,
                    cur_x,
                    cur_y,
                )
                img_gt, img_lq = augment_np_pair(
                    (img_gt, img_lq),
                    force_hflip=force_hflip,
                    force_vflip=force_vflip,
                    force_rot90=force_rot90,
                )
            else:
                img_lq = img2rgb(vips_img_lq.numpy())
                img_gt = img2rgb(vips_img_gt.numpy())

            lr_clip.append(img2tensor(img_lq, from_bgr=False, float32=True))
            hr_clip.append(img2tensor(img_gt, from_bgr=False, float32=True))

        lq_tensor = torch.stack(lr_clip)
        gt_tensor = torch.stack(hr_clip)
        reset_mask = torch.tensor(spec.reset_steps, dtype=torch.bool)
        cut_mask = torch.tensor(spec.cut_steps, dtype=torch.bool)

        if spec.held_skip_prob > 0 and (
            spec.held_skip_prob >= 1.0 or random.random() < spec.held_skip_prob
        ):
            # Load up to 2 look-ahead LQ frames (same crop/aug as last step) so
            # core/held v2 can evaluate holds across window boundaries.
            if spec.lookahead_steps:
                la_clip: list[torch.Tensor] = []
                for la_scene, la_idx in spec.lookahead_steps:
                    la_lq_path, _ = self.frames[la_scene][la_idx]
                    vips_la = vipsimfrompath(la_lq_path)
                    if self.opt.phase == "train":
                        assert force_x is not None and force_y is not None
                        la_h: int = vips_la.height  # pyright: ignore[reportAssignmentType]
                        la_w: int = vips_la.width  # pyright: ignore[reportAssignmentType]
                        cur_x = min(force_x, max(0, la_w - crop_lq_w))
                        cur_y = min(force_y, max(0, la_h - crop_lq_h))
                        img_la = single_crop_vips(
                            vips_la, (crop_lq_w, crop_lq_h), cur_x, cur_y, la_lq_path
                        )
                        img_la = augment_np(
                            img_la,
                            force_hflip=force_hflip,
                            force_vflip=force_vflip,
                            force_rot90=force_rot90,
                            randomize=False,
                        )
                    else:
                        img_la = img2rgb(vips_la.numpy())
                    la_clip.append(img2tensor(img_la, from_bgr=False, float32=True))
                lq_for_held = torch.cat([lq_tensor, torch.stack(la_clip)], dim=0)
            else:
                lq_for_held = lq_tensor

            skip_mask = compute_held_skip_mask(
                lq_for_held,
                reset_mask=reset_mask,
                tile_thresh=spec.held_tile_thresh,
                fade_thresh=spec.held_fade_thresh,
                max_run=spec.held_max_run,
                out_len=len(spec.steps),
            )
        else:
            skip_mask = torch.zeros(len(spec.steps), dtype=torch.bool)

        return {
            "lq": lq_tensor,
            "gt": gt_tensor,
            "reset_mask": reset_mask,
            "skip_mask": skip_mask,
            "cut_mask": cut_mask,
            "stream_slot": spec.slot_id,
            "scene_key": spec.steps[0][0],
            "gt_path": hr_paths[0],
            "lq_path": lq_paths[0],
        }

    def __getitem__(self, idx: int | StreamSpec) -> DataFeed:
        if isinstance(idx, StreamSpec):
            return self._getitem_stream(idx)
        scale = self.opt.scale
        assert scale is not None
        assert self.clip_size > 0

        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop("type"), **self.io_backend_opt
            )

        lr_paths, _ = self.clips[idx]
        hr_paths = self.clip_hr_paths[idx]
        half_clip = self.clip_size // 2
        total_lr_frames = len(lr_paths)

        lr_clip = []
        hr_clip = []

        force_x = None
        force_y = None
        force_hflip = None
        force_vflip = None
        force_rot90 = None
        lq_w, lq_h = 0, 0
        gt_w, gt_h = 0, 0
        crop_lq_w, crop_lq_h = 0, 0
        crop_gt_w, crop_gt_h = 0, 0

        if self.opt.phase == "train":
            assert self.gt_size is not None
            gt_w, gt_h = patch_wh(self.gt_size)
            lq_w, lq_h = gt_w // scale, gt_h // scale

        for i in range(total_lr_frames):
            lq_path = lr_paths[i]
            vips_img_lq = vipsimfrompath(lq_path)
            hr_offset = i - half_clip
            has_hr = 0 <= hr_offset < self.temporal_window

            if self.opt.phase == "train":
                assert self.gt_size is not None

                if force_x is None:
                    h_lq: int = vips_img_lq.height  # pyright: ignore[reportAssignmentType]
                    w_lq: int = vips_img_lq.width  # pyright: ignore[reportAssignmentType]
                    # only rotate 90 degrees if the crop still fits the rotated
                    # frame, which can fail for rectangular or full-frame crops
                    rot90_fits = h_lq >= lq_w and w_lq >= lq_h
                    force_rot90 = (
                        self.opt.use_rot and rot90_fits and random.random() < 0.5
                    )
                    force_hflip = self.opt.use_hflip and random.random() < 0.5
                    force_vflip = self.opt.use_rot and random.random() < 0.5
                    if force_rot90:
                        crop_lq_w, crop_lq_h = lq_h, lq_w
                        crop_gt_w, crop_gt_h = gt_h, gt_w
                    else:
                        crop_lq_w, crop_lq_h = lq_w, lq_h
                        crop_gt_w, crop_gt_h = gt_w, gt_h
                    if h_lq < crop_lq_h or w_lq < crop_lq_w:
                        raise ValueError(
                            f"LQ ({h_lq}, {w_lq}) is smaller than patch size "
                            f"({crop_lq_h}, {crop_lq_w}). Please remove {lq_path}."
                        )
                    force_y = random.randint(0, h_lq - crop_lq_h)
                    force_x = random.randint(0, w_lq - crop_lq_w)

                # Crop first (keeping libvips sequential PNG streaming), then augment the small patch.
                if has_hr:
                    hr_path = hr_paths[hr_offset]
                    vips_img_gt = vipsimfrompath(hr_path)
                    img_gt, img_lq = paired_random_crop_vips(
                        vips_img_gt,
                        vips_img_lq,
                        (crop_gt_w, crop_gt_h),
                        scale,
                        lq_path,
                        hr_path,
                        force_x,
                        force_y,
                    )
                    img_gt, img_lq = augment_np_pair(
                        (img_gt, img_lq),
                        force_hflip=force_hflip,
                        force_vflip=force_vflip,
                        force_rot90=force_rot90,
                    )
                    hr_clip.append(
                        img2tensor(
                            img_gt,
                            from_bgr=False,
                            float32=True,
                        )
                    )
                else:
                    assert force_hflip is not None
                    assert force_vflip is not None
                    assert force_rot90 is not None
                    assert force_y is not None
                    img_lq = single_crop_vips(
                        vips_img_lq, (crop_lq_w, crop_lq_h), force_x, force_y, lq_path
                    )
                    img_lq = augment_np(
                        img_lq,
                        force_hflip,
                        force_vflip,
                        force_rot90,
                        randomize=False,
                    )
            else:
                img_lq = img2rgb(vips_img_lq.numpy())
                if has_hr:
                    vips_img_gt = vipsimfrompath(hr_paths[hr_offset])
                    img_gt = img2rgb(vips_img_gt.numpy())
                    hr_clip.append(
                        img2tensor(
                            img_gt,
                            from_bgr=False,
                            float32=True,
                        )
                    )

            img_lq = img2tensor(
                img_lq,
                from_bgr=False,
                float32=True,
            )
            lr_clip.append(img_lq)

        gt_tensor = hr_clip[0] if self.temporal_window == 1 else torch.stack(hr_clip)
        center_hr_idx = self.temporal_window // 2
        center_lr_idx = half_clip + center_hr_idx

        scene_key = self.index_mapping[idx][0]
        return {
            "lq": torch.stack(lr_clip),
            "gt": gt_tensor,
            "scene_key": scene_key,
            "gt_path": hr_paths[center_hr_idx],
            "lq_path": lr_paths[center_lr_idx],
        }

    @property
    def label(self) -> str:
        if self.temporal_window > 1:
            return (
                f"{self.clip_size}-frame sequence pairs "
                f"(temporal_window={self.temporal_window})"
            )
        return f"{self.clip_size}-frame sequence pairs"
