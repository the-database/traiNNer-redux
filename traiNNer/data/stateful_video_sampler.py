from __future__ import annotations

import logging
import random
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from torch.utils.data import Sampler


@dataclass(frozen=True)
class StreamSpec:
    """One batch slot's T-frame window request for stateful TBPTT."""

    slot_id: int
    # List of (scene_key, frame_idx) pairs of length T
    steps: tuple[tuple[str, int], ...]
    # Per-step aug seed (only changes on a reset step -> never shifts crop mid-stream)
    aug_seeds: tuple[int, ...]
    reset_steps: tuple[bool, ...]
    held_skip_prob: float = 0.0
    held_tile_thresh: float = 2.5
    held_fade_thresh: float = 0.15
    held_max_run: int = 24


def _tile_max_diff_255(a: Tensor, b: Tensor, tile: int = 8) -> tuple[float, float]:
    """Compute (tile_max_mean_abs_diff, global_mean_shift) in 8-bit [0..255] levels.

    Matches libaji's core/held v2 metric:
    - Per-pixel mean |a - b| across all channels, pooled over 8x8 tiles -> max tile value.
    - Global signed mean shift |mean(a - b)| across all channels for fade detection.
    """
    diff = (a - b) * 255.0
    fade = float(diff.mean().abs().item())
    abs_diff = diff.abs().mean(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, H, W)
    _, _, h, w = abs_diff.shape
    if h >= tile and w >= tile:
        pooled = F.avg_pool2d(abs_diff, kernel_size=tile, stride=tile)
        tile_max = float(pooled.max().item())
    else:
        tile_max = float(abs_diff.mean().item())
    return tile_max, fade


def compute_held_skip_mask(
    lq_seq: Tensor,
    reset_mask: Tensor | None = None,
    tile_thresh: float = 2.5,
    fade_thresh: float = 0.15,
    max_run: int = 24,
) -> Tensor:
    """Compute a per-step held-frame skip mask ``(T,)`` on ``(T, 3, H, W)`` in [0, 1].

    Ports libaji's ``core/held`` v2 rule:
    - Max over 8x8 tiles of mean |diff| across all channels (T = 2.5 levels).
    - Global fade guard (F = 0.15 levels).
    - 2-frame look-ahead: never skips the last 2 frames of a sequence, and refuses
      to hold if the next 2 frames are trending away from the anchor.
    - Never skips step 0 or any reset step, and caps consecutive holds at ``max_run``.
    """
    t_len = lq_seq.shape[0]
    skip = torch.zeros(t_len, dtype=torch.bool)
    # 2-frame look-ahead requires t + 2 < t_len to hold frame t
    if t_len <= 3:
        return skip

    anchor_idx = 0
    run_len = 0

    for t in range(1, t_len):
        if reset_mask is not None and bool(reset_mask[t]):
            anchor_idx = t
            run_len = 0
            continue

        # 2-frame look-ahead: never skip last two frames
        if t + 2 >= t_len:
            anchor_idx = t
            run_len = 0
            continue

        # Also don't look across a reset inside the look-ahead window
        if reset_mask is not None and (
            bool(reset_mask[t + 1]) or bool(reset_mask[t + 2])
        ):
            anchor_idx = t
            run_len = 0
            continue

        d0, f0 = _tile_max_diff_255(lq_seq[t], lq_seq[anchor_idx])
        if d0 <= tile_thresh and f0 <= fade_thresh and run_len < max_run:
            # Look-ahead trend guard: if both t+1 and t+2 drift monotonically away
            # above fade/tile thresholds, treat as motion/fade onset rather than hold.
            d1, f1 = _tile_max_diff_255(lq_seq[t + 1], lq_seq[anchor_idx])
            d2, f2 = _tile_max_diff_255(lq_seq[t + 2], lq_seq[anchor_idx])
            trending_fade = (f0 > 0.0) and (f1 > f0) and (f2 > f1) and (f2 > fade_thresh)
            trending_motion = (d1 > d0) and (d2 > d1) and (d2 > tile_thresh)
            if not trending_fade and not trending_motion:
                skip[t] = True
                run_len += 1
                continue

        anchor_idx = t
        run_len = 0

    return skip


@dataclass
class _SlotCursor:
    scene_key: str
    pos: int  # index into scene_indices[scene_key]
    aug_seed: int
    needs_reset: bool = True


class StatefulVideoBatchSampler(Sampler[list[StreamSpec]]):
    """Per-slot streaming batch sampler for classic stateful TBPTT.

    Each micro-batch slot (``batch_size * accum_iters`` total independent slots)
    streams consecutive ``window_len``-frame windows from long video scenes with
    a fixed spatial crop / flip / rotation seed per scene.

    - Partitions scenes across DDP ranks and mixes ``rank`` into the RNG seed.
    - Starts new slots / rolls at a random frame so scene tails are trained evenly.
    - Resets automatically across unpaired frame gaps.
    - Only rotates ``aug_seed`` together with ``reset=True`` (never mid-stream).
    - Exposes ``num_samples`` and ``set_epoch(epoch, start_index=0)`` for
      ``training_batches`` compatibility.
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
        held_skip_prob: float = 0.25,
        held_tile_thresh: float = 2.5,
        held_fade_thresh: float = 0.15,
        held_max_run: int = 24,
        batches_per_epoch: int = 1000,
        seed: int = 0,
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

        self.batch_size = batch_size
        self.window_len = window_len
        self.accum_iters = max(1, accum_iters)
        self.num_slots = self.batch_size * self.accum_iters
        self.rank = rank
        self.num_replicas = num_replicas
        self.reset_prob = reset_prob
        self.cut_prob = cut_prob
        self.held_skip_prob = held_skip_prob
        self.held_tile_thresh = held_tile_thresh
        self.held_fade_thresh = held_fade_thresh
        self.held_max_run = held_max_run
        self.batches_per_epoch = max(1, batches_per_epoch)
        self.seed = seed
        self.epoch = 0
        self.start_index = 0

    @property
    def num_samples(self) -> int:
        return self.batches_per_epoch * self.batch_size

    def set_epoch(self, epoch: int, start_index: int = 0) -> None:
        self.epoch = epoch
        # On resume, restart stream slots cleanly from h = 0 for remaining batches
        self.start_index = max(0, start_index)

    def __len__(self) -> int:
        skip_batches = self.start_index // self.batch_size
        return max(1, self.batches_per_epoch - skip_batches)

    def _new_slot(self, rng: random.Random) -> _SlotCursor:
        key = rng.choice(self.scene_keys)
        indices = self.scene_indices[key]
        max_start = max(0, len(indices) - self.window_len)
        return _SlotCursor(
            scene_key=key,
            pos=rng.randint(0, max_start),
            aug_seed=rng.randint(0, 2**31 - 1),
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

                # Random cold-start reset at window boundary (also rotates aug_seed)
                if not cur.needs_reset and rng.random() < self.reset_prob:
                    cur.needs_reset = True
                    cur.aug_seed = rng.randint(0, 2**31 - 1)

                # Optional mid-window hard cut inside the graded window (gate-only cut)
                cut_step = (
                    rng.randint(1, self.window_len - 1)
                    if (self.window_len > 1 and rng.random() < self.cut_prob)
                    else -1
                )

                steps: list[tuple[str, int]] = []
                aug_seeds: list[int] = []
                resets: list[bool] = []
                prev_raw_idx: int | None = None

                for t in range(self.window_len):
                    if t == cut_step:
                        # Switch scene without resetting state; keep aug_seed consistent
                        next_key = rng.choice(self.scene_keys)
                        next_indices = self.scene_indices[next_key]
                        cur.scene_key = next_key
                        cur.pos = rng.randint(0, max(0, len(next_indices) - 1))
                        cur.needs_reset = False
                        prev_raw_idx = None

                    indices = self.scene_indices[cur.scene_key]
                    if cur.pos >= len(indices):
                        # Scene exhausted: roll to a new scene at a random start frame
                        cur.scene_key = rng.choice(self.scene_keys)
                        indices = self.scene_indices[cur.scene_key]
                        cur.pos = rng.randint(
                            0, max(0, len(indices) - self.window_len)
                        )
                        do_reset = rng.random() < 0.5
                        cur.needs_reset = do_reset
                        if do_reset:
                            cur.aug_seed = rng.randint(0, 2**31 - 1)
                        prev_raw_idx = None

                    raw_idx = indices[cur.pos]
                    # Break/reset across unpaired frame gaps
                    if (
                        prev_raw_idx is not None
                        and raw_idx != prev_raw_idx + 1
                        and not cur.needs_reset
                    ):
                        cur.needs_reset = True
                        cur.aug_seed = rng.randint(0, 2**31 - 1)

                    steps.append((cur.scene_key, raw_idx))
                    aug_seeds.append(cur.aug_seed)
                    resets.append(cur.needs_reset)
                    cur.needs_reset = False
                    prev_raw_idx = raw_idx
                    cur.pos += 1

                batch_specs.append(
                    StreamSpec(
                        slot_id=slot_id,
                        steps=tuple(steps),
                        aug_seeds=tuple(aug_seeds),
                        reset_steps=tuple(resets),
                        held_skip_prob=self.held_skip_prob,
                        held_tile_thresh=self.held_tile_thresh,
                        held_fade_thresh=self.held_fade_thresh,
                        held_max_run=self.held_max_run,
                    )
                )

            yield batch_specs
