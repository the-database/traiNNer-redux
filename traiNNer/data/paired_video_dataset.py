# https://github.com/Demetter/TSCUNet_Trainer/blob/main/Train_TSCUNet.py
import dataclasses
import hashlib
import os
import posixpath
import random
from typing import cast

import cv2
import numpy as np
import torch

from traiNNer.data.base_dataset import BaseDataset
from traiNNer.data.camera_motion import (
    CameraOptions,
    CameraPath,
    hflip_flow,
    sample_camera,
)
from traiNNer.data.content_augment import (
    ContentAug,
    ContentAugProbs,
    apply_content_aug,
    apply_content_aug_lr_only,
    sample_content_aug,
    seeded_rng,
    to_unit_float,
)
from traiNNer.data.data_util import select_wrapper_prefixes, strip_wrapper
from traiNNer.data.layer_motion import (
    LayerOptions,
    LayerPath,
    composite,
    make_cel,
    sample_layer,
)
from traiNNer.data.layer_motion import backward_flow as layer_backward_flow
from traiNNer.data.stateful_video_sampler import (
    StreamSpec,
    _held_diff_255,
    held_frame_from_rgb,
    load_or_compute_held_trace,
)
from traiNNer.data.transforms import (
    augment_np,
    augment_np_pair,
    paired_random_crop_vips,
    patch_wh,
    single_crop_vips,
)
from traiNNer.data.video_degradations import (
    ArtMap,
    DVDDegrader,
    sample_dvd_params,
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

_VIDEO_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".v")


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

        self.otf_dvd = opt.recurrent_lq_degradation == "dvd"
        self.content_probs = ContentAugProbs.from_opt(opt)
        if opt.phase != "train":
            self.content_probs = ContentAugProbs()
        self._content_cache: dict[int, ContentAug] = {}
        self._dvd: DVDDegrader | None = None
        self._scene_sizes: dict[str, tuple[int, int]] = {}
        self._hold_anchors: dict[str, list[int]] = {}
        self.camera = CameraOptions(
            prob=opt.recurrent_camera_prob,
            still_prob=opt.recurrent_camera_still_prob,
            max_speed=opt.recurrent_camera_max_speed,
            zoom_prob=opt.recurrent_camera_zoom_prob,
            max_zoom=opt.recurrent_camera_max_zoom,
        )
        self.layer = LayerOptions(
            prob=opt.recurrent_layer_prob,
            static_camera_prob=opt.recurrent_layer_static_camera_prob,
        )
        if self.otf_dvd:
            self._init_hr_only(opt)
            return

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

    def _init_hr_only(self, opt: DatasetOptions) -> None:
        """Scenes from HR frames alone; LR is synthesized per stream."""
        if opt.phase != "train":
            raise ValueError(
                "recurrent_lq_degradation: dvd is for training datasets; "
                "validate on real LR."
            )
        roots = opt.dataroot_gt
        if isinstance(roots, str):
            roots = [roots]
        assert roots, f"dataroot_gt must be defined for dataset {opt.name}"
        if opt.use_rot:
            get_root_logger().warning(
                "use_rot is ignored with recurrent_lq_degradation: dvd: DVD "
                "artefacts are axis- and line-order-specific."
            )
        self.dataroot_gt = roots
        self.dataroot_lq = []
        self.clip_size = opt.clip_size or 1
        self.temporal_window = opt.temporal_window
        self.gt_size = opt.gt_size
        self.clips = []
        self.clip_hr_paths = []
        self.frames = {}
        self.index_mapping = []
        for gt_path in roots:
            is_zip = is_zip_archive(gt_path)
            scenes: dict[str, list[str]] = {}
            for raw in _list_video_files(gt_path, is_zip):
                rel_dir = posixpath.dirname(raw)
                prefix = posixpath.basename(raw).split("_")[0]
                key = f"{rel_dir}/{prefix}" if rel_dir else prefix
                scenes.setdefault(key, []).append(raw)
            for prefix, raws in scenes.items():
                paths = [_join_video_path(gt_path, r, is_zip) for r in raws]
                key = f"{gt_path}_{prefix}"
                # (lq, hr): the sampler reads held traces from the first entry
                self.frames[key] = [(p, p) for p in paths]
                for i, p in enumerate(paths):
                    self.clips.append(([p], p))
                    self.clip_hr_paths.append([p])
                    self.index_mapping.append((key, i))
        get_root_logger().info(
            "Found %d HR frames across %d scenes (DVD LR synthesized on the fly).",
            len(self.clips),
            len(self.frames),
        )

    def __len__(self) -> int:
        return len(self.clips)

    # --- on-the-fly DVD LR ------------------------------------------------

    def _hr_path(self, scene_key: str, idx: int) -> str:
        path = self.frames[scene_key][idx][1]
        assert path is not None
        return path

    def _scene_size(self, scene_key: str) -> tuple[int, int]:
        size = self._scene_sizes.get(scene_key)
        if size is None:
            img = vipsimfrompath(self._hr_path(scene_key, 0))
            size = (int(img.width), int(img.height))  # pyright: ignore[reportArgumentType]
            self._scene_sizes[scene_key] = size
        return size

    def _hold_anchor(self, scene_key: str, idx: int) -> int:
        """The last non-held frame at or before idx in the scene's proxy trace."""
        anchors = self._hold_anchors.get(scene_key)
        if anchors is None:
            assert self.opt.scale is not None
            trace = load_or_compute_held_trace(
                scene_key,
                [lq for lq, _ in self.frames[scene_key]],
                tile_thresh=self.opt.recurrent_held_tile_thresh,
                fade_thresh=self.opt.recurrent_held_fade_thresh,
                max_run=self.opt.recurrent_held_max_run,
                proxy_scale=self.opt.scale,
            )
            anchors = []
            last = 0
            for i, held in enumerate(trace):
                if not held:
                    last = i
                anchors.append(last)
            self._hold_anchors[scene_key] = anchors
        return anchors[idx]

    def _content_aug(self, aug_seed: int) -> ContentAug:
        """Content augmentations held for one stream (one augmentation seed)."""
        if not self.content_probs.any:
            return ContentAug()
        hit = self._content_cache.get(aug_seed)
        if hit is None:
            if len(self._content_cache) > 4096:
                self._content_cache.clear()
            hit = sample_content_aug(
                seeded_rng("content", aug_seed), self.content_probs
            )
            self._content_cache[aug_seed] = hit
        return hit

    def _getitem_stream_dvd(self, spec: StreamSpec) -> DataFeed:
        scale = self.opt.scale
        assert scale is not None and self.gt_size is not None
        if self._dvd is None:
            self._dvd = DVDDegrader()
        gt_w, gt_h = patch_wh(self.gt_size)
        lr_w, lr_h = gt_w // scale, gt_h // scale
        if lr_w % 2 or lr_h % 2 or lr_w * scale != gt_w or lr_h * scale != gt_h:
            raise ValueError(
                f"gt_size {gt_w}x{gt_h} must be an even multiple of scale {scale} "
                "for 4:2:0 LR"
            )
        m = 8  # LR-px context around the crop for blur, halo and codec edges
        rw, rh = lr_w + 2 * m, lr_h + 2 * m
        n_steps = len(spec.steps)
        segs = list(spec.seg_starts)
        if len(segs) != n_steps:  # older specs: anchor at resets and cuts
            segs, cur = [], spec.steps[0][1]
            for (_, idx), r, c in zip(
                spec.steps, spec.reset_steps, spec.cut_steps, strict=True
            ):
                cur = idx if r or c else cur
                segs.append(cur)

        lr_out: list[np.ndarray] = [np.empty(0)] * n_steps
        gt_out: list[np.ndarray] = [np.empty(0)] * n_steps
        flips: list[bool] = [False] * n_steps
        cams: list[CameraPath | None] = [None] * n_steps
        lays: list[tuple[LayerPath, np.ndarray] | None] = [None] * n_steps
        hr_paths: list[str] = []
        prev0: np.ndarray | None = None  # frame before step 0, for the veto
        t = 0
        while t < n_steps:
            aug = spec.aug_seeds[t]
            u = t
            while u < n_steps and spec.aug_seeds[u] == aug:
                u += 1
            seed = int.from_bytes(
                hashlib.blake2b(f"dvd|{aug}".encode(), digest_size=8).digest(),
                "little",
            )
            params = sample_dvd_params(
                seed,
                self.opt.recurrent_dvd_clean_prob,
                self.opt.recurrent_dvd_composite_prob,
                self.opt.recurrent_dvd_line_wobble_prob,
                self.opt.recurrent_dvd_line_wobble_lines_only,
            )
            content = self._content_aug(aug)
            hflip = (
                self.opt.use_hflip and random.Random(f"dvd-flip|{aug}").random() < 0.5
            )
            cache: dict[tuple[str, int], np.ndarray] = {}
            scene_cams: dict[str, CameraPath | None] = {}
            scene_layers: dict[str, LayerPath | None] = {}
            scene_cels: dict[str, np.ndarray] = {}

            def camera(
                scene_key: str,
                aug: int = aug,
                scene_cams: dict = scene_cams,
                scene_layers: dict = scene_layers,
            ) -> CameraPath | None:
                if scene_key not in scene_cams:
                    cam = sample_camera(
                        random.Random(f"camera|{aug}|{scene_key}"),
                        self.camera,
                        self._scene_size(scene_key),
                        (rw * scale, rh * scale),
                        scale,
                        len(self.frames[scene_key]),
                    )
                    lp = None
                    if cam is not None and cam.still and self.layer.prob > 0:
                        lrng = random.Random(f"layer|{aug}|{scene_key}")
                        lp = sample_layer(
                            lrng, self.layer, (rw * scale, rh * scale), scale
                        )
                        if (
                            lp is not None
                            and lrng.random() < self.layer.static_camera_prob
                        ):
                            cam = dataclasses.replace(cam, vx=0.0, vy=0.0, vlz=0.0)
                    scene_cams[scene_key] = cam
                    scene_layers[scene_key] = lp
                return scene_cams[scene_key]

            def layer(
                scene_key: str,
                aug: int = aug,
                camera=camera,  # noqa: ANN001
                scene_layers: dict = scene_layers,
                scene_cels: dict = scene_cels,
            ) -> tuple[LayerPath, np.ndarray] | None:
                cam = camera(scene_key)
                lp = scene_layers.get(scene_key)
                if cam is None or lp is None:
                    return None
                if scene_key not in scene_cels:
                    # the cel: a crop of another frame of the scene
                    lrng = random.Random(f"layer-cel|{aug}|{scene_key}")
                    n = len(self.frames[scene_key])
                    src = (cam.still_idx + lrng.randrange(1, n)) % n if n > 1 else 0
                    w, h = self._scene_size(scene_key)
                    cw, ch = min(lp.cel_w, w), min(lp.cel_h, h)
                    img = vipsimfrompath(self._hr_path(scene_key, src)).crop(
                        lrng.randint(0, w - cw), lrng.randint(0, h - ch), cw, ch
                    )
                    arr = img2rgb(img.numpy())
                    peak = 65535.0 if arr.dtype == np.uint16 else 255.0
                    crop = np.ascontiguousarray(arr, dtype=np.float32) / peak
                    if (cw, ch) != (lp.cel_w, lp.cel_h):
                        crop = cv2.resize(
                            crop, (lp.cel_w, lp.cel_h), interpolation=cv2.INTER_LINEAR
                        )
                    scene_cels[scene_key] = make_cel(lrng, crop)
                return lp, scene_cels[scene_key]

            def noise_key(scene_key: str, idx: int, camera=camera) -> int:  # noqa: ANN001
                # a camera move changes every frame: fresh noise and grain
                return idx if camera(scene_key) else self._hold_anchor(scene_key, idx)

            # only window frames are kept for the GT; lead frames of a GOP
            # are mastered once and dropped
            keep = set(spec.steps[t:u])

            def origin(scene_key: str, aug: int = aug) -> tuple[int, int]:
                w, h = self._scene_size(scene_key)
                max_x, max_y = w // scale - rw, h // scale - rh
                if max_x < 0 or max_y < 0:
                    raise ValueError(
                        f"Scene {scene_key} ({w}x{h}) is too small for gt_size "
                        f"{gt_w}x{gt_h} plus a {m * scale} px margin."
                    )
                rng = random.Random(f"dvd-crop|{aug}|{scene_key}")
                return rng.randint(0, max_x), rng.randint(0, max_y)

            def load_hr(
                scene_key: str,
                idx: int,
                cache: dict[tuple[str, int], np.ndarray] = cache,
                keep: set[tuple[str, int]] = keep,
                origin=origin,  # noqa: ANN001
                content: ContentAug = content,
                aug: int = aug,
                camera=camera,  # noqa: ANN001
                noise_key=noise_key,  # noqa: ANN001
                layer=layer,  # noqa: ANN001
            ) -> np.ndarray:
                hit = cache.get((scene_key, idx))
                if hit is not None:
                    return hit
                cam = camera(scene_key)
                if cam is not None:
                    x0, y0, cw, ch = cam.footprint(idx)
                    img = vipsimfrompath(self._hr_path(scene_key, cam.source_idx(idx)))
                    img = img.crop(x0, y0, cw, ch)
                else:
                    x0, y0 = origin(scene_key)
                    img = vipsimfrompath(self._hr_path(scene_key, idx))
                    img = img.crop(x0 * scale, y0 * scale, rw * scale, rh * scale)
                arr = img2rgb(img.numpy())
                peak = 65535.0 if arr.dtype == np.uint16 else 255.0
                out = np.ascontiguousarray(arr, dtype=np.float32) / peak
                if cam is not None:
                    out = cam.render(out, idx, (x0, y0))
                    lay = layer(scene_key)
                    if lay is not None:
                        out = composite(lay[0], lay[1], out, idx)
                if content.active:
                    # on the HR before mastering, so grain and overlays are
                    # degraded with the picture; held frames share grain
                    out, _ = apply_content_aug(
                        content,
                        out,
                        None,
                        seeded_rng("grain", aug, scene_key, noise_key(scene_key, idx)),
                        self.content_probs.size_scale,
                    )
                if (scene_key, idx) in keep:
                    cache[(scene_key, idx)] = out
                return out

            def run_end(scene_key: str, _idx: int) -> int:
                return len(self.frames[scene_key])

            def art_map(
                scene_key: str,
                idx: int,
                camera=camera,  # noqa: ANN001
            ) -> ArtMap | None:
                cam = camera(scene_key)
                return None if cam is None else cam.art_map(idx, scale)

            lrs = self._dvd.window(
                spec.steps[t:u],
                seed,
                (rw, rh),
                load_hr,
                run_end,
                segs[t:u],
                params,
                noise_key=noise_key,
                art_map=art_map,
            )
            if t == 0 and spec.skip_steps[0]:
                scene_key, idx = spec.steps[0]
                if idx - 1 >= segs[0]:
                    prev0 = self._dvd.window(
                        [(scene_key, idx - 1)],
                        seed,
                        (rw, rh),
                        load_hr,
                        run_end,
                        [segs[0]],
                        params,
                        noise_key=noise_key,
                        art_map=art_map,
                    )[0][m : m + lr_h, m : m + lr_w]
            for k in range(t, u):
                scene_key, idx = spec.steps[k]
                lr_out[k] = lrs[k - t][m : m + lr_h, m : m + lr_w]
                gt_out[k] = load_hr(scene_key, idx)[
                    m * scale : (m + lr_h) * scale, m * scale : (m + lr_w) * scale
                ]
                flips[k] = hflip
                cams[k] = camera(scene_key)
                lays[k] = layer(scene_key)
                hr_paths.append(self._hr_path(scene_key, idx))
            t = u

        # Held-frame skips come from a clean proxy; drop a skip when the
        # synthetic crop visibly changed from the previous frame. Tile
        # differences on a crop roughly bound the full frame's; the fade test
        # on a small crop can over-veto (fine at gt_size >= 256).
        skips = [s and cams[k] is None for k, s in enumerate(spec.skip_steps)]
        # Exact backward flow to the previous frame on still camera streams:
        # (valid, r, tx, ty), flow(p) = (r - 1) * p + (tx, ty) on the LR crop
        cam_flow = torch.zeros((n_steps, 4))
        cam_flow[:, 1] = 1.0
        # ... and per-pixel on moving-layer streams, (fx, fy, valid) on the LR
        # crop; their cam_flow stays invalid (the layer breaks the one motion)
        layer_flow = (
            torch.zeros((n_steps, 3, lr_h, lr_w)) if self.layer.prob > 0 else None
        )
        for k, ((_scene_key, idx), cam) in enumerate(
            zip(spec.steps, cams, strict=True)
        ):
            if (
                cam is None
                or not cam.still
                or spec.reset_steps[k]
                or spec.cut_steps[k]
                or segs[k] >= idx  # opens a segment: no previous frame
            ):
                continue
            lay = lays[k]
            if lay is not None:
                assert layer_flow is not None
                f = layer_backward_flow(
                    lay[0], lay[1], cam, idx, idx - 1, scale, m, (lr_w, lr_h)
                )
                if flips[k]:
                    f = f[:, :, ::-1].copy()
                    f[0] = -f[0]
                layer_flow[k] = torch.from_numpy(f)
                continue
            r, tx, ty = cam.backward_flow(idx, idx - 1, scale, m)
            if flips[k]:
                tx = hflip_flow(r, tx, lr_w)
            cam_flow[k] = torch.tensor((1.0, r, tx, ty))
        for k in range(n_steps):
            if not skips[k]:
                continue
            prev = lr_out[k - 1] if k > 0 else prev0
            if prev is None:  # step 0 opens its segment: nothing to hold
                skips[k] = False
                continue
            d, f = _held_diff_255(
                held_frame_from_rgb(lr_out[k]), held_frame_from_rgb(prev)
            )
            if (
                d > self.opt.recurrent_held_tile_thresh
                or f > self.opt.recurrent_held_fade_thresh
            ):
                skips[k] = False

        def to_tensor(x: np.ndarray, flip: bool) -> torch.Tensor:
            if flip:
                x = x[:, ::-1]
            return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

        lq = torch.stack([to_tensor(x, f) for x, f in zip(lr_out, flips, strict=True)])
        gt = torch.stack([to_tensor(x, f) for x, f in zip(gt_out, flips, strict=True)])
        extra = {} if layer_flow is None else {"layer_flow": layer_flow}
        return {
            **extra,
            "lq": lq.float(),
            "gt": gt.float(),
            "reset_mask": torch.tensor(spec.reset_steps, dtype=torch.bool),
            "skip_mask": torch.tensor(skips, dtype=torch.bool),
            "cut_mask": torch.tensor(spec.cut_steps, dtype=torch.bool),
            "cam_flow": cam_flow,
            "stream_slot": spec.slot_id,
            "scene_key": spec.steps[0][0],
            "gt_path": hr_paths[0],
            "lq_path": hr_paths[0],
        }

    def _getitem_index_dvd(self, idx: int) -> DataFeed:
        """One clip for single-frame and sliding-window archs: a short stream
        around the indexed frame, so it carries real GOP context (it can be
        an I, P or B frame, after up to a GOP of predicted frames)."""
        scene_key, i = self.index_mapping[idx]
        n_scene = len(self.frames[scene_key])
        n_lr = self.clip_size + self.temporal_window - 1
        if n_scene < n_lr:
            raise ValueError(
                f"Scene {scene_key} has {n_scene} frames; clip_size + "
                f"temporal_window - 1 = {n_lr} are needed."
            )
        first = min(max(i - n_lr // 2, 0), n_scene - n_lr)
        aug = random.getrandbits(63)
        # encode from a random earlier frame: the window lands anywhere in a GOP
        seg = max(0, first - random.Random(f"dvd-lead|{aug}").randint(0, 30))
        spec = StreamSpec(
            slot_id=0,
            steps=tuple((scene_key, first + k) for k in range(n_lr)),
            aug_seeds=(aug,) * n_lr,
            reset_steps=(True,) + (False,) * (n_lr - 1),
            cut_steps=(False,) * n_lr,
            skip_steps=(False,) * n_lr,
            seg_starts=(seg,) * n_lr,
        )
        s = self._getitem_stream_dvd(spec)
        lq, gt = s.get("lq"), s.get("gt")
        assert lq is not None and gt is not None
        half_clip = self.clip_size // 2
        gt = gt[half_clip : half_clip + self.temporal_window]
        hr_path = self._hr_path(
            scene_key, first + half_clip + self.temporal_window // 2
        )
        feed = {
            # a 1-frame clip is a plain image pair, as single-frame archs take it
            "lq": lq[0] if n_lr == 1 else lq,
            "gt": gt[0] if self.temporal_window == 1 else gt,
            "scene_key": scene_key,
            "gt_path": hr_path,
            "lq_path": hr_path,
        }
        return cast(DataFeed, feed)

    def _getitem_stream(self, spec: StreamSpec) -> DataFeed:
        """Load a T-frame stateful TBPTT window with deterministic per-stream crop/aug."""
        scale = self.opt.scale
        assert scale is not None

        lr_clip: list[torch.Tensor] = []
        hr_clip: list[torch.Tensor] = []
        lq_paths: list[str] = []
        hr_paths: list[str] = []

        last_seed: int | None = None
        grain_key: tuple[str, int] = spec.steps[0]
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
                    force_rot90 = self.opt.use_rot and rot90_fits and rng.random() < 0.5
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
                content = self._content_aug(spec.aug_seeds[step_idx])
                if content.active:
                    # a held step repeats the previous frame, grain included
                    if step_idx == 0 or not spec.skip_steps[step_idx]:
                        grain_key = (scene_key, frame_idx)
                    img_gt, img_lq = apply_content_aug(
                        content,
                        to_unit_float(img_gt),
                        to_unit_float(img_lq),
                        seeded_rng("grain", spec.aug_seeds[step_idx], *grain_key),
                        self.content_probs.size_scale,
                    )
                    assert img_lq is not None
            else:
                img_lq = img2rgb(vips_img_lq.numpy())
                img_gt = img2rgb(vips_img_gt.numpy())

            lr_clip.append(img2tensor(img_lq, from_bgr=False, float32=True))
            hr_clip.append(img2tensor(img_gt, from_bgr=False, float32=True))

        lq_tensor = torch.stack(lr_clip)
        gt_tensor = torch.stack(hr_clip)
        reset_mask = torch.tensor(spec.reset_steps, dtype=torch.bool)
        cut_mask = torch.tensor(spec.cut_steps, dtype=torch.bool)
        skip_mask = torch.tensor(spec.skip_steps, dtype=torch.bool)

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
            if self.otf_dvd:
                return self._getitem_stream_dvd(idx)
            return self._getitem_stream(idx)
        if self.otf_dvd:
            return self._getitem_index_dvd(idx)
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
        content = ContentAug()
        clip_seed = 0
        if self.opt.phase == "train" and self.content_probs.any:
            clip_seed = random.getrandbits(64)
            content = sample_content_aug(
                seeded_rng("content", clip_seed), self.content_probs
            )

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
                    if content.active:
                        img_gt, img_lq = apply_content_aug(
                            content,
                            to_unit_float(img_gt),
                            to_unit_float(img_lq),
                            seeded_rng("grain", clip_seed, i),
                            self.content_probs.size_scale,
                        )
                        assert img_lq is not None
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
                    if content.active:
                        img_lq = apply_content_aug_lr_only(
                            content,
                            to_unit_float(img_lq),
                            scale,
                            seeded_rng("grain", clip_seed, i),
                            self.content_probs.size_scale,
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
