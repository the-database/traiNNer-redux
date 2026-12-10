from __future__ import annotations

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

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Sampler

from traiNNer.utils.img_util import img2rgb, img2tensor, vipsimfrompath


@dataclass(frozen=True)
class StreamSpec:
    """One batch slot's T-frame window request for stateful TBPTT."""

    slot_id: int
    # List of (scene_key, frame_idx) pairs of length T
    steps: tuple[tuple[str, int], ...]
    # Per-step aug seed (only changes on a reset step -> never shifts crop mid-stream)
    aug_seeds: tuple[int, ...]
    reset_steps: tuple[bool, ...]
    cut_steps: tuple[bool, ...]
    # Precomputed full-frame held-frame skip flags (False on reset/cut steps)
    skip_steps: tuple[bool, ...]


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

    ``y`` is ``(H, W)`` luma and ``c`` the ``(ceil(H/2), ceil(W/2), 2)``
    interleaved CbCr plane, both as int32 code values (limited range).
    """

    y: np.ndarray
    c: np.ndarray

    @property
    def size(self) -> tuple[int, int]:
        return self.y.shape[0], self.y.shape[1]


def held_frame_from_rgb(rgb: Tensor | np.ndarray) -> HeldFrame:
    """Convert an RGB frame in ``[0, 1]`` (``(3, H, W)`` tensor or ``(H, W, 3)``
    array) to the 8-bit limited-range NV12 planes libaji compares."""
    if isinstance(rgb, Tensor):
        arr = rgb.detach().float().cpu().permute(1, 2, 0).numpy()
    else:
        arr = np.asarray(rgb, dtype=np.float32)
    arr = np.clip(arr.astype(np.float64), 0.0, 1.0)
    h, w = arr.shape[:2]
    kr, kb = _YUV_COEFFS["601" if (w < 1280 and h <= 576) else "709"]
    kg = 1.0 - kr - kb
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    yl = kr * r + kg * g + kb * b
    cb = (b - yl) / (2.0 * (1.0 - kb))
    cr = (r - yl) / (2.0 * (1.0 - kr))
    y8 = np.rint(16.0 + 219.0 * yl).astype(np.int32)
    # 4:2:0 chroma: mean of each 2x2 block (edge blocks over their own pixels)
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    pad = ((0, h2 * 2 - h), (0, w2 * 2 - w))
    cnt = np.pad(np.ones((h, w)), pad).reshape(h2, 2, w2, 2).sum(axis=(1, 3))

    def _sub(p: np.ndarray) -> np.ndarray:
        return np.pad(p, pad).reshape(h2, 2, w2, 2).sum(axis=(1, 3)) / cnt

    c8 = np.stack(
        [
            np.rint(128.0 + 224.0 * _sub(cb)),
            np.rint(128.0 + 224.0 * _sub(cr)),
        ],
        axis=-1,
    ).astype(np.int32)
    return HeldFrame(y=y8, c=c8)


def _tile_sums(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-8x8-tile sums of ``d`` (``(H, W)`` or ``(H, W, C)``) and pixel counts."""
    h, w = d.shape[:2]
    ty, tx = (h + 7) // 8, (w + 7) // 8
    pad = [(0, ty * 8 - h), (0, tx * 8 - w)] + [(0, 0)] * (d.ndim - 2)
    dp = np.pad(d, pad)
    sums = dp.reshape(ty, 8, tx, 8, *d.shape[2:]).sum(axis=(1, 3))
    ny = np.minimum(8, h - np.arange(ty) * 8)
    nx = np.minimum(8, w - np.arange(tx) * 8)
    return sums, (ny[:, None] * nx[None, :])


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
    dy = b.y - a.y
    dc = b.c - a.c

    m = np.float32(0.0)
    for plane in (np.abs(dy), np.abs(dc)):
        sums, n = _tile_sums(plane)
        inv = np.float32(1.0) / n.astype(np.float32)
        if plane.ndim == 3:
            inv = inv[..., None]
        means = sums.astype(np.float32) * inv
        m = max(m, np.float32(means.max()))

    # 4x4 luma region grid: region rx holds the tiles tx with tx * 4 // tiles_x == rx
    h, w = dy.shape
    ssum, _ = _tile_sums(dy)
    ty, tx = ssum.shape
    ry = (np.arange(ty) * 4) // ty
    rx = (np.arange(tx) * 4) // tx
    region = np.zeros((4, 4), dtype=np.int64)
    np.add.at(region, (ry[:, None], rx[None, :]), ssum.astype(np.int64))

    def _spans(tiles: int, dim: int) -> list[int]:
        out = []
        for i in range(4):
            lo = (i * tiles + 3) // 4
            hi = ((i + 1) * tiles + 3) // 4
            end = min(hi * 8, dim)
            out.append(end - lo * 8 if hi > lo else 0)
        return out

    sx, sy = _spans(tx, w), _spans(ty, h)
    fade = 0.0
    for iy in range(4):
        for ix in range(4):
            npx = sx[ix] * sy[iy]
            if npx > 0:
                fade = max(fade, abs(float(np.float32(region[iy, ix] / npx))))
    return float(m), fade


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


def _load_full_lq_frame(path: str) -> HeldFrame:
    img = img2rgb(vipsimfrompath(path).numpy())
    return held_frame_from_rgb(img2tensor(img, from_bgr=False, float32=True))


def compute_held_trace_for_paths(
    lq_paths: list[str],
    tile_thresh: float = 2.5,
    fade_thresh: float = 0.15,
    max_run: int = 24,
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

    anchor_img = _load_full_lq_frame(lq_paths[0])
    # Sliding buffer of frames [t, t+1, t+2]
    buf: dict[int, HeldFrame] = {
        1: _load_full_lq_frame(lq_paths[1]),
        2: _load_full_lq_frame(lq_paths[2]),
    }
    skip_run = 0
    next_known = False
    next_d = 0.0
    next_fade = 0.0
    next_id = -1

    for t in range(1, n):
        p_img = buf.pop(t)
        if t + 2 < n and (t + 2) not in buf:
            buf[t + 2] = _load_full_lq_frame(lq_paths[t + 2])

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
) -> Path | None:
    """Compute a deterministic cache file path keyed by paths, sizes, mtimes and params."""
    first = lq_paths[0]
    h = hashlib.sha256()
    h.update(f"v3-nv12|T={tile_thresh}|F={fade_thresh}|M={max_run}|".encode())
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
) -> list[bool]:
    """Load a cached per-scene held trace if valid, else compute and persist it."""
    cache_path = _held_trace_cache_path(
        scene_key, lq_paths, tile_thresh, fade_thresh, max_run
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
        if precompute_held_traces and held_skip_prob > 0:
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
                    )
        else:
            for k in rank_keys:
                self.held_traces[k] = [False] * len(scenes[k])

        self.batch_size = batch_size
        self.window_len = window_len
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

    def __iter__(self) -> Iterator[list[StreamSpec]]:
        rng = random.Random(
            self.seed + self.epoch * 10007 + self.rank * 100003 + self.start_index * 31
        )
        slots = [self._new_slot(rng) for _ in range(self.num_slots)]
        n_batches = len(self)

        for batch_idx in range(n_batches):
            micro_idx = batch_idx % self.accum_iters
            slot_offset = micro_idx * self.batch_size
            batch_specs: list[StreamSpec] = []

            for local_i in range(self.batch_size):
                slot_id = slot_offset + local_i
                cur = slots[slot_id]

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

                steps: list[tuple[str, int]] = []
                aug_seeds: list[int] = []
                resets: list[bool] = []
                cuts: list[bool] = []
                skips: list[bool] = []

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
                    if (
                        use_held
                        and not step_reset
                        and not step_cut
                        and not cur.prev_was_cut
                    ):
                        step_skip = self.held_traces[cur.scene_key][raw_idx]
                    else:
                        step_skip = False

                    steps.append((cur.scene_key, raw_idx))
                    aug_seeds.append(cur.aug_seed)
                    resets.append(step_reset)
                    cuts.append(step_cut)
                    skips.append(step_skip)

                    cur.prev_was_cut = step_cut
                    cur.needs_reset = False
                    cur.prev_raw_idx = raw_idx
                    cur.pos += 1

                batch_specs.append(
                    StreamSpec(
                        slot_id=slot_id,
                        steps=tuple(steps),
                        aug_seeds=tuple(aug_seeds),
                        reset_steps=tuple(resets),
                        cut_steps=tuple(cuts),
                        skip_steps=tuple(skips),
                    )
                )

            yield batch_specs
