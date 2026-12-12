from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import random
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Sampler

from traiNNer.utils.img_util import img2rgb, vipsimfrompath


def recurrent_lookahead(network_g: dict | None) -> int:
    """Frames of look-ahead a recurrent generator reads past each output
    frame (``recurrent_wrapper_v3``'s ``lookahead``, default 3; 0 otherwise)."""
    if (
        not network_g
        or str(network_g.get("type", "")).lower() != "recurrent_wrapper_v3"
    ):
        return 0
    return max(0, int(network_g.get("lookahead", 3)))


@dataclass(frozen=True)
class StreamSpec:
    """One batch slot's T-frame window request for stateful TBPTT (plus the
    sampler's look-ahead frames, which the next window outputs)."""

    slot_id: int
    # List of (scene_key, frame_idx) pairs of length T
    steps: tuple[tuple[str, int], ...]
    # Per-step aug seed (only changes on a reset step -> never shifts crop mid-stream)
    aug_seeds: tuple[int, ...]
    reset_steps: tuple[bool, ...]
    cut_steps: tuple[bool, ...]
    # Precomputed full-frame held-frame skip flags (False on reset/cut steps)
    skip_steps: tuple[bool, ...]
    # Per-step raw index where the step's segment began: the last reset, cut,
    # scene roll or frame gap (a decoder starts a fresh GOP there)
    seg_starts: tuple[int, ...] = ()


# BT.601 / BT.709 limited-range RGB -> YCbCr, as mpv guesses an untagged source
# (``guess_colorimetry`` in libaji's encode.c): BT.601 when the frame is
# narrower than 1280 and at most 576 lines tall, else BT.709.
_YUV_COEFFS = {
    "601": (0.299, 0.114),
    "709": (0.2126, 0.0722),
}


@dataclass(frozen=True)
class HeldFrame:
    """A frame as libaji's ``aji_frame_diff`` sees it: 8-bit NV12 planes.

    ``y`` is luma and ``c`` the interleaved CbCr plane at ``ceil(H/2) x
    ceil(W/2)``, as uint8 code values (limited range), each zero-padded to whole
    8x8 tiles (the padding cancels in every difference). ``y_tiles`` holds each
    luma tile's sum, for the signed region means."""

    height: int
    width: int
    y: np.ndarray
    c: np.ndarray
    y_tiles: np.ndarray

    @property
    def size(self) -> tuple[int, int]:
        return self.height, self.width


def _pad_to_tiles(p: np.ndarray) -> np.ndarray:
    h, w = p.shape[:2]
    ph, pw = -h % 8, -w % 8
    if ph or pw:
        p = np.pad(p, [(0, ph), (0, pw)] + [(0, 0)] * (p.ndim - 2))
    return np.ascontiguousarray(p)


def _tile_sum(p: np.ndarray) -> np.ndarray:
    """Per-8x8-tile sums of a tile-padded ``(H8, W8[, C])`` plane, as int32."""
    h, w = p.shape[:2]
    # two single-axis sums: much faster in numpy than one over axes (1, 3)
    rows = p.reshape(h, w // 8, 8, *p.shape[2:]).sum(axis=2, dtype=np.int32)
    return rows.reshape(h // 8, 8, w // 8, *p.shape[2:]).sum(axis=1, dtype=np.int32)


def held_frame_from_rgb(rgb: Tensor | np.ndarray) -> HeldFrame:
    """Convert an RGB frame to the 8-bit limited-range NV12 planes libaji compares.

    Takes a ``(3, H, W)`` tensor in ``[0, 1]``, or an ``(H, W, 3)`` array: float
    in ``[0, 1]``, or uint8/uint16 code values."""
    if isinstance(rgb, Tensor):
        arr = rgb.detach().float().cpu().permute(1, 2, 0).numpy()
        full = 1.0
    else:
        arr = np.asarray(rgb)
        full = (
            float(np.iinfo(arr.dtype).max)
            if np.issubdtype(arr.dtype, np.integer)
            else 1.0
        )
    arr = arr[..., :3]
    if full == 1.0:
        arr = np.clip(arr, 0.0, 1.0)
    src = np.ascontiguousarray(arr, dtype=np.float32)
    h, w = src.shape[:2]
    kr, kb = _YUV_COEFFS["601" if (w < 1280 and h <= 576) else "709"]
    kg = 1.0 - kr - kb
    k = 1.0 / full
    # rows give Y' (with its +16 offset), 224*Cb and 224*Cr from RGB values
    m = np.array(
        [
            [219.0 * kr * k, 219.0 * kg * k, 219.0 * kb * k, 16.0],
            [
                -112.0 * kr / (1.0 - kb) * k,
                -112.0 * kg / (1.0 - kb) * k,
                112.0 * k,
                0.0,
            ],
            [
                112.0 * k,
                -112.0 * kg / (1.0 - kr) * k,
                -112.0 * kb / (1.0 - kr) * k,
                0.0,
            ],
        ],
        dtype=np.float32,
    )
    y8 = np.rint(cv2.transform(src, m[:1])).astype(np.uint8)  # (H, W)
    chroma = cv2.transform(src, m[1:])  # (H, W, 2) float32
    # 4:2:0 chroma: mean of each 2x2 block (edge blocks over their own pixels)
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    if h % 2 or w % 2:
        pad = ((0, h2 * 2 - h), (0, w2 * 2 - w))
        chroma = np.pad(chroma, (*pad, (0, 0)))
        cnt = np.pad(np.ones((h, w), np.float32), pad)
        cnt = (cnt[0::2, 0::2] + cnt[0::2, 1::2]) + (cnt[1::2, 0::2] + cnt[1::2, 1::2])
        cnt = cnt[..., None]
    else:
        cnt = np.float32(4.0)
    sub = (chroma[0::2, 0::2] + chroma[0::2, 1::2]) + (
        chroma[1::2, 0::2] + chroma[1::2, 1::2]
    )
    sub /= cnt
    c8 = np.rint(sub + 128.0).astype(np.uint8)
    yp = _pad_to_tiles(y8)
    return HeldFrame(
        height=h,
        width=w,
        y=yp,
        c=_pad_to_tiles(c8),
        y_tiles=_tile_sum(yp),
    )


@functools.lru_cache(maxsize=64)
def _diff_layout(
    h: int, w: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For an ``h x w`` frame: the float32 ``1/pixels`` of each luma tile and each
    chroma tile, the 4x4 region of each luma tile, and each region's pixel count
    (``aji_frame_diff_tile_inv`` and ``aji_frame_diff_regions``)."""

    def _inv(hh: int, ww: int) -> np.ndarray:
        ty, tx = (hh + 7) // 8, (ww + 7) // 8
        ny = np.minimum(8, hh - np.arange(ty) * 8)
        nx = np.minimum(8, ww - np.arange(tx) * 8)
        return np.float32(1.0) / (ny[:, None] * nx[None, :]).astype(np.float32)

    ty, tx = (h + 7) // 8, (w + 7) // 8
    region = ((np.arange(ty) * 4) // ty)[:, None] * 4 + ((np.arange(tx) * 4) // tx)[
        None, :
    ]

    def _spans(tiles: int, dim: int) -> list[int]:
        out = []
        for i in range(4):
            lo = (i * tiles + 3) // 4
            hi = ((i + 1) * tiles + 3) // 4
            out.append(min(hi * 8, dim) - lo * 8 if hi > lo else 0)
        return out

    sx, sy = _spans(tx, w), _spans(ty, h)
    npx = np.array([sy[iy] * sx[ix] for iy in range(4) for ix in range(4)], np.int64)
    return _inv(h, w), _inv((h + 1) // 2, (w + 1) // 2)[..., None], region.ravel(), npx


def _held_diff_255(a: HeldFrame | Tensor, b: HeldFrame | Tensor) -> tuple[float, float]:
    """``(D(a, b), fade(a, b))`` exactly as libaji's ``aji_frame_diff`` on NV12.

    - ``D``: the largest 8x8-tile mean ``|b - a|`` over the luma plane and each
      chroma component in 8x8 tiles at chroma resolution (``k_tile_diff``),
      in float32 as the kernel computes it.
    - ``fade``: the largest ``|signed mean (b - a)|`` of luma over a 4x4 grid of
      regions that follow 8x8 tile edges (``aji_frame_diff_regions``).
    """
    if isinstance(a, Tensor):
        a = held_frame_from_rgb(a)
    if isinstance(b, Tensor):
        b = held_frame_from_rgb(b)
    inv_y, inv_c, region, npx = _diff_layout(a.height, a.width)
    d_y = (_tile_sum(cv2.absdiff(a.y, b.y)).astype(np.float32) * inv_y).max()
    d_c = (_tile_sum(cv2.absdiff(a.c, b.c)).astype(np.float32) * inv_c).max()

    signed = np.bincount(
        region,
        weights=(b.y_tiles - a.y_tiles).ravel().astype(np.float64),
        minlength=16,
    )
    means = [
        abs(float(np.float32(signed[i] / npx[i]))) for i in range(16) if npx[i] > 0
    ]
    return float(max(d_y, d_c)), max(means, default=0.0)


def compute_held_skip_mask(
    lq_seq: Tensor,
    reset_mask: Tensor | None = None,
    tile_thresh: float = 2.5,
    fade_thresh: float = 0.15,
    max_run: int = 24,
    out_len: int | None = None,
) -> Tensor:
    """Line-for-line Python port of ``core/held.cpp`` (rule version 2) on ``(N, 3, H, W)``.

    Args:
        lq_seq: Frames ``(N, 3, H, W)`` in ``[0, 1]``.
        reset_mask: Optional bool tensor ``(out_len,)`` or ``(N,)``; resets anchor.
        tile_thresh: ``T`` (default 2.5 in 8-bit levels).
        fade_thresh: ``F`` (default 0.15 in 8-bit levels).
        max_run: Maximum consecutive reused frames (default 24).
        out_len: Number of output steps to return (defaults to ``lq_seq.shape[0]``).
    """
    n_total = lq_seq.shape[0]
    t_out = n_total if out_len is None else min(out_len, n_total)
    skip = torch.zeros(t_out, dtype=torch.bool)
    if t_out <= 1:
        return skip
    frames = [held_frame_from_rgb(lq_seq[i]) for i in range(n_total)]

    def _is_reset(idx: int) -> bool:
        if reset_mask is None or idx >= reset_mask.shape[0]:
            return False
        return bool(reset_mask[idx])

    def _ahead(
        anchor_idx: int, p_idx: int, d_ap: float, n_idx: int
    ) -> tuple[bool, float, float]:
        d_an, f_an = _held_diff_255(frames[anchor_idx], frames[n_idx])
        d_pn, _ = _held_diff_255(frames[p_idx], frames[n_idx])
        if d_an > tile_thresh and d_pn <= tile_thresh:
            return False, d_an, f_an
        if d_an > 1.5 * max(d_ap, d_pn, 0.5):
            return False, d_an, f_an
        return True, d_an, f_an

    anchor_idx = 0
    skip_run = 0
    next_known = False
    next_d = 0.0
    next_fade = 0.0
    next_id = -1

    for t in range(1, t_out):
        if _is_reset(t):
            anchor_idx = t
            skip_run = 0
            next_known = False
            continue

        known = next_known and t == next_id
        d_ap = next_d
        f_ap = next_fade
        next_known = False

        can_skip = False
        if (
            skip_run < max_run
            and (t + 2) < n_total
            and not _is_reset(t + 1)
            and not _is_reset(t + 2)
        ):
            if not known:
                d_ap, f_ap = _held_diff_255(frames[anchor_idx], frames[t])
            if d_ap <= tile_thresh and f_ap <= fade_thresh:
                ok1, d_an, f_an = _ahead(anchor_idx, t, d_ap, t + 1)
                if ok1:
                    ok2, _, _ = _ahead(anchor_idx, t, d_ap, t + 2)
                    if ok2:
                        can_skip = True
                        next_known = True
                        next_d = d_an
                        next_fade = f_an
                        next_id = t + 1

        if can_skip:
            skip[t] = True
            skip_run += 1
        else:
            anchor_idx = t
            skip_run = 0
            next_known = False

    return skip


def _load_full_lq_frame(path: str, proxy_scale: int | None = None) -> HeldFrame:
    """A scene frame as the held rule sees it. With ``proxy_scale`` the path is
    an HR frame and is area-downscaled by that factor first (a clean proxy of
    the LR the model will see, for datasets that degrade on the fly)."""
    img = img2rgb(vipsimfrompath(path).numpy())
    if proxy_scale is not None and proxy_scale > 1:
        h, w = img.shape[:2]
        img = cv2.resize(
            img,
            (max(1, w // proxy_scale), max(1, h // proxy_scale)),
            interpolation=cv2.INTER_AREA,
        )
    return held_frame_from_rgb(img)


def compute_held_trace_for_paths(
    lq_paths: list[str],
    tile_thresh: float = 2.5,
    fade_thresh: float = 0.15,
    max_run: int = 24,
    proxy_scale: int | None = None,
) -> list[bool]:
    """Streaming full-frame ``core/held`` v2 trace over a scene's LQ frame paths.

    Keeps at most 4 frames in memory (anchor, p, n1, n2) so arbitrarily long
    scenes can be precomputed once at dataset init with minimal RAM.
    """
    n = len(lq_paths)
    trace = [False] * n
    if n <= 3:
        return trace

    def _ahead(
        anchor_img: HeldFrame, p_img: HeldFrame, d_ap: float, n_img: HeldFrame
    ) -> tuple[bool, float, float]:
        d_an, f_an = _held_diff_255(anchor_img, n_img)
        d_pn, _ = _held_diff_255(p_img, n_img)
        if d_an > tile_thresh and d_pn <= tile_thresh:
            return False, d_an, f_an
        if d_an > 1.5 * max(d_ap, d_pn, 0.5):
            return False, d_an, f_an
        return True, d_an, f_an

    anchor_img = _load_full_lq_frame(lq_paths[0], proxy_scale)
    # Sliding buffer of frames [t, t+1, t+2]
    buf: dict[int, HeldFrame] = {
        1: _load_full_lq_frame(lq_paths[1], proxy_scale),
        2: _load_full_lq_frame(lq_paths[2], proxy_scale),
    }
    skip_run = 0
    next_known = False
    next_d = 0.0
    next_fade = 0.0
    next_id = -1

    for t in range(1, n):
        p_img = buf.pop(t)
        if t + 2 < n and (t + 2) not in buf:
            buf[t + 2] = _load_full_lq_frame(lq_paths[t + 2], proxy_scale)

        known = next_known and t == next_id
        d_ap = next_d
        f_ap = next_fade
        next_known = False

        can_skip = False
        if skip_run < max_run and (t + 2) < n:
            n1_img = buf[t + 1]
            n2_img = buf[t + 2]
            if (
                anchor_img.size == p_img.size
                and p_img.size == n1_img.size
                and p_img.size == n2_img.size
            ):
                if not known:
                    d_ap, f_ap = _held_diff_255(anchor_img, p_img)
                if d_ap <= tile_thresh and f_ap <= fade_thresh:
                    ok1, d_an, f_an = _ahead(anchor_img, p_img, d_ap, n1_img)
                    if ok1:
                        ok2, _, _ = _ahead(anchor_img, p_img, d_ap, n2_img)
                        if ok2:
                            can_skip = True
                            next_known = True
                            next_d = d_an
                            next_fade = f_an
                            next_id = t + 1

        if can_skip:
            trace[t] = True
            skip_run += 1
        else:
            anchor_img = p_img
            skip_run = 0
            next_known = False

    return trace


def _held_trace_cache_path(
    scene_key: str,
    lq_paths: list[str],
    tile_thresh: float,
    fade_thresh: float,
    max_run: int,
    proxy_scale: int | None = None,
) -> Path | None:
    """Compute a deterministic cache file path keyed by paths, sizes, mtimes and params."""
    first = lq_paths[0]
    h = hashlib.sha256()
    h.update(f"v3-nv12|T={tile_thresh}|F={fade_thresh}|M={max_run}|".encode())
    if proxy_scale is not None and proxy_scale > 1:
        h.update(f"proxy-area/{proxy_scale}|".encode())
    if "::" in first:
        zip_file = first.split("::", 1)[0]
        if not os.path.exists(zip_file):
            return None
        st = os.stat(zip_file)
        h.update(f"{zip_file}|{st.st_size}|{st.st_mtime_ns}|".encode())
        for p in lq_paths:
            h.update(p.encode("utf-8", errors="replace"))
            h.update(b"\n")
        cache_dir = Path(zip_file).parent / ".held_traces_v3"
    else:
        if not os.path.exists(first):
            return None
        for p in lq_paths:
            try:
                st = os.stat(p)
                h.update(
                    f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode(
                        "utf-8", errors="replace"
                    )
                )
            except OSError:
                return None
        cache_dir = Path(first).parent / ".held_traces_v3"

    safe_key = "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in scene_key[-40:]
    )
    return cache_dir / f"{safe_key}_{h.hexdigest()[:16]}.json"


def load_or_compute_held_trace(
    scene_key: str,
    lq_paths: list[str],
    tile_thresh: float = 2.5,
    fade_thresh: float = 0.15,
    max_run: int = 24,
    proxy_scale: int | None = None,
) -> list[bool]:
    """Load a cached per-scene held trace if valid, else compute and persist it."""
    cache_path = _held_trace_cache_path(
        scene_key, lq_paths, tile_thresh, fade_thresh, max_run, proxy_scale
    )
    if cache_path is None:
        logging.getLogger("traiNNer").warning(
            "Held trace skipped for scene '%s': first LQ path '%s' does not exist.",
            scene_key,
            lq_paths[0],
        )
        return [False] * len(lq_paths)

    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            trace = data.get("trace")
            if isinstance(trace, list) and len(trace) == len(lq_paths):
                return [bool(x) for x in trace]
        except (OSError, ValueError):
            # unreadable or corrupt cache file: recompute and rewrite it
            pass

    trace = compute_held_trace_for_paths(
        lq_paths,
        tile_thresh=tile_thresh,
        fade_thresh=fade_thresh,
        max_run=max_run,
        proxy_scale=proxy_scale,
    )
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(
            f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        tmp.write_text(json.dumps({"trace": trace}), encoding="utf-8")
        os.replace(tmp, cache_path)
    except OSError as exc:
        logging.getLogger("traiNNer").warning(
            "Failed to write held trace cache '%s': %s", cache_path, exc
        )
    return trace


@dataclass
class _SlotCursor:
    scene_key: str
    pos: int  # index into scene_indices[scene_key]
    end_pos: int  # stream end bound
    aug_seed: int
    prev_raw_idx: int | None = None
    prev_was_cut: bool = False
    is_long_span: bool = False
    needs_reset: bool = True
    seg_start: int = 0


class StatefulVideoBatchSampler(Sampler[list[StreamSpec]]):
    """Per-slot streaming batch sampler for classic stateful TBPTT.

    Each micro-batch slot (``batch_size * accum_iters`` total independent slots)
    streams consecutive ``window_len``-frame windows from long video scenes with
    a fixed spatial crop / flip / rotation seed per scene.

    - Partitions scenes across DDP ranks and mixes ``rank`` into the RNG seed.
    - Draws span starts uniformly from ``[-(span-1), n-1]`` clipped to ``[0, n]``
      (with occasional full-scene spans) for balanced visit frequency across
      every decile of long scenes.
    - Tracks ``prev_raw_idx`` on the cursor to reset across unpaired frame gaps
      even at window boundaries.
    - Precomputes full-frame ``core/held`` v2 skip traces per scene once at init
      so holds match inference and cross window boundaries seamlessly.
    """

    def __init__(
        self,
        scenes: dict[str, list[tuple[str, str | None]]],
        batch_size: int,
        window_len: int,
        accum_iters: int = 1,
        num_replicas: int = 1,
        rank: int = 0,
        reset_prob: float = 0.1,
        cut_prob: float = 0.05,
        held_skip_prob: float = 1.0,
        held_tile_thresh: float = 2.5,
        held_fade_thresh: float = 0.15,
        held_max_run: int = 24,
        long_span_prob: float = 0.2,
        batches_per_epoch: int = 1000,
        seed: int = 0,
        precompute_held_traces: bool = True,
        held_proxy_scale: int | None = None,
        lookahead: int = 0,
    ) -> None:
        super().__init__()
        valid_scenes: dict[str, list[int]] = {}
        for k, frames in sorted(scenes.items()):
            paired_indices = [i for i, (_lq, hr) in enumerate(frames) if hr is not None]
            if len(paired_indices) >= 2:
                valid_scenes[k] = paired_indices

        all_keys = sorted(valid_scenes.keys())
        if not all_keys:
            raise ValueError(
                "StatefulVideoBatchSampler requires at least one scene with >= 2 paired frames."
            )

        if len(all_keys) < num_replicas:
            logging.getLogger("traiNNer").warning(
                "StatefulVideoBatchSampler has fewer scenes (%d) than DDP ranks (%d); "
                "ranks will share scenes with distinct seeds.",
                len(all_keys),
                num_replicas,
            )

        rank_keys = all_keys[rank::num_replicas] or all_keys
        self.scene_indices: dict[str, list[int]] = {
            k: valid_scenes[k] for k in rank_keys
        }
        self.scene_keys: list[str] = rank_keys

        # Precompute (with disk cache + thread pool) full-frame core/held v2 traces per scene
        self.held_traces: dict[str, list[bool]] = {}
        # proxy traces also key hold noise in on-the-fly datasets, so build
        # them even without skips (workers would otherwise decode whole scenes)
        if precompute_held_traces and (held_skip_prob > 0 or held_proxy_scale):
            max_workers = min(8, max(1, os.cpu_count() or 4), len(rank_keys))
            if max_workers > 1 and len(rank_keys) > 1:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {
                        k: pool.submit(
                            load_or_compute_held_trace,
                            k,
                            [lq for lq, _hr in scenes[k]],
                            held_tile_thresh,
                            held_fade_thresh,
                            held_max_run,
                            held_proxy_scale,
                        )
                        for k in rank_keys
                    }
                    for k, fut in futures.items():
                        self.held_traces[k] = fut.result()
            else:
                for k in rank_keys:
                    self.held_traces[k] = load_or_compute_held_trace(
                        k,
                        [lq for lq, _hr in scenes[k]],
                        tile_thresh=held_tile_thresh,
                        fade_thresh=held_fade_thresh,
                        max_run=held_max_run,
                        proxy_scale=held_proxy_scale,
                    )
        else:
            for k in rank_keys:
                self.held_traces[k] = [False] * len(scenes[k])

        self.batch_size = batch_size
        self.window_len = window_len
        self.lookahead = max(0, lookahead)
        self.accum_iters = max(1, accum_iters)
        self.num_slots = self.batch_size * self.accum_iters
        self.rank = rank
        self.num_replicas = num_replicas
        self.reset_prob = reset_prob
        self.cut_prob = cut_prob
        self.held_skip_prob = held_skip_prob
        self.long_span_prob = long_span_prob
        self.batches_per_epoch = max(1, batches_per_epoch)
        self.seed = seed
        self.epoch = 0
        self.start_index = 0

    @property
    def num_samples(self) -> int:
        return self.batches_per_epoch * self.batch_size

    def set_epoch(self, epoch: int, start_index: int = 0) -> None:
        self.epoch = epoch
        self.start_index = max(0, start_index)

    def __len__(self) -> int:
        skip_batches = self.start_index // self.batch_size
        return max(1, self.batches_per_epoch - skip_batches)

    def _pick_span(self, key: str, rng: random.Random) -> tuple[int, int, bool]:
        """Pick a span with uniform per-frame coverage across every decile,
        plus occasional long/full-scene spans exempt from mid-window cuts."""
        n = len(self.scene_indices[key])
        is_long = rng.random() < self.long_span_prob
        if is_long:
            span = n
        else:
            min_span = min(n, max(self.window_len * 2, 16))
            max_span = min(n, max(self.window_len * 8, 64))
            span = rng.randint(min_span, max_span)
        # Draw raw start from [-(span-1), n-1] and clip to [0, n]: uniform per frame!
        raw_start = rng.randint(-(span - 1), n - 1)
        start = max(0, raw_start)
        end = min(n, raw_start + span)
        if end <= start:
            end = min(n, start + 1)
        return start, end, is_long

    def _new_slot(self, rng: random.Random) -> _SlotCursor:
        key = rng.choice(self.scene_keys)
        start, end, is_long = self._pick_span(key, rng)
        return _SlotCursor(
            scene_key=key,
            pos=start,
            end_pos=end,
            aug_seed=rng.randint(0, 2**31 - 1),
            prev_raw_idx=None,
            prev_was_cut=False,
            is_long_span=is_long,
            needs_reset=True,
        )

    def _gen_chunk(
        self, cur: _SlotCursor, rng: random.Random
    ) -> list[tuple[tuple[str, int], int, bool, bool, bool, int]]:
        """Advance one slot by ``window_len`` steps: (step, aug seed, reset,
        cut, skip, segment start) per step."""
        if not cur.needs_reset and rng.random() < self.reset_prob:
            cur.needs_reset = True
            cur.aug_seed = rng.randint(0, 2**31 - 1)

        cut_step = (
            rng.randint(1, self.window_len - 1)
            if (
                self.window_len > 1
                and not cur.is_long_span
                and rng.random() < self.cut_prob
            )
            else -1
        )

        use_held = self.held_skip_prob >= 1.0 or (
            self.held_skip_prob > 0 and rng.random() < self.held_skip_prob
        )

        out: list[tuple[tuple[str, int], int, bool, bool, bool, int]] = []
        for t in range(self.window_len):
            is_cut = False
            if t == cut_step:
                next_key = rng.choice(self.scene_keys)
                start, end, is_long = self._pick_span(next_key, rng)
                cur.scene_key = next_key
                cur.pos = start
                cur.end_pos = end
                cur.is_long_span = is_long
                cur.prev_raw_idx = None
                is_cut = True

            indices = self.scene_indices[cur.scene_key]
            if cur.pos >= cur.end_pos or cur.pos >= len(indices):
                cur.scene_key = rng.choice(self.scene_keys)
                indices = self.scene_indices[cur.scene_key]
                start, end, is_long = self._pick_span(cur.scene_key, rng)
                cur.pos = start
                cur.end_pos = end
                cur.is_long_span = is_long
                do_reset = rng.random() < 0.5
                cur.needs_reset = cur.needs_reset or do_reset
                if cur.needs_reset:
                    cur.aug_seed = rng.randint(0, 2**31 - 1)
                else:
                    is_cut = True
                cur.prev_raw_idx = None

            raw_idx = indices[cur.pos]
            if (
                cur.prev_raw_idx is not None
                and raw_idx != cur.prev_raw_idx + 1
                and not cur.needs_reset
            ):
                cur.needs_reset = True
                cur.aug_seed = rng.randint(0, 2**31 - 1)

            step_reset = cur.needs_reset
            step_cut = is_cut and not step_reset
            if use_held and not step_reset and not step_cut and not cur.prev_was_cut:
                step_skip = self.held_traces[cur.scene_key][raw_idx]
            else:
                step_skip = False

            if step_reset or step_cut:
                cur.seg_start = raw_idx
            out.append(
                (
                    (cur.scene_key, raw_idx),
                    cur.aug_seed,
                    step_reset,
                    step_cut,
                    step_skip,
                    cur.seg_start,
                )
            )

            cur.prev_was_cut = step_cut
            cur.needs_reset = False
            cur.prev_raw_idx = raw_idx
            cur.pos += 1
        return out

    def __iter__(self) -> Iterator[list[StreamSpec]]:
        rng = random.Random(
            self.seed + self.epoch * 10007 + self.rank * 100003 + self.start_index * 31
        )
        slots = [self._new_slot(rng) for _ in range(self.num_slots)]
        # steps generated ahead of each slot's next window: a window is the
        # next window_len + lookahead steps, and advances by window_len, so
        # consecutive windows of a slot overlap by the look-ahead
        pending: list[list[tuple[tuple[str, int], int, bool, bool, bool, int]]] = [
            [] for _ in range(self.num_slots)
        ]
        need = self.window_len + self.lookahead
        n_batches = len(self)

        for batch_idx in range(n_batches):
            micro_idx = batch_idx % self.accum_iters
            slot_offset = micro_idx * self.batch_size
            batch_specs: list[StreamSpec] = []

            for local_i in range(self.batch_size):
                slot_id = slot_offset + local_i
                queue = pending[slot_id]
                while len(queue) < need:
                    queue.extend(self._gen_chunk(slots[slot_id], rng))
                win = queue[:need]
                del queue[: self.window_len]
                batch_specs.append(
                    StreamSpec(
                        slot_id=slot_id,
                        steps=tuple(w[0] for w in win),
                        aug_seeds=tuple(w[1] for w in win),
                        reset_steps=tuple(w[2] for w in win),
                        cut_steps=tuple(w[3] for w in win),
                        skip_steps=tuple(w[4] for w in win),
                        seg_starts=tuple(w[5] for w in win),
                    )
                )

            yield batch_specs
