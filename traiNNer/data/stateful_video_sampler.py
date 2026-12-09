from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import Sampler


@dataclass(frozen=True)
class StreamSpec:
    """One batch slot's T-frame window request for stateful TBPTT."""

    slot_id: int
    # List of (scene_key, frame_idx) pairs of length T
    steps: tuple[tuple[str, int], ...]
    aug_seed: int
    reset_steps: tuple[bool, ...]
    held_skip_prob: float = 0.0
    held_luma_thresh: float = 0.004
    held_max_run: int = 24


def compute_held_skip_mask(
    lq_seq: Tensor,
    reset_mask: Tensor | None = None,
    luma_thresh: float = 0.004,
    max_run: int = 24,
) -> Tensor:
    """Compute a per-step held-frame skip mask ``(T,)`` on a degraded LQ clip ``(T, 3, H, W)``.

    Mirrors ``core/held``'s luma-diff reuse rule with a ``max_run`` cap (default 24).
    Never skips step 0 or any step where ``reset_mask[t]`` is True.
    """
    t_len = lq_seq.shape[0]
    skip = torch.zeros(t_len, dtype=torch.bool)
    if t_len <= 1:
        return skip

    # BT.709 luma in [0, 1]
    luma = (
        0.2126 * lq_seq[:, 0] + 0.7152 * lq_seq[:, 1] + 0.0722 * lq_seq[:, 2]
    )  # (T, H, W)
    anchor_idx = 0
    run_len = 0

    for t in range(1, t_len):
        if reset_mask is not None and bool(reset_mask[t]):
            anchor_idx = t
            run_len = 0
            continue
        mean_diff = float((luma[t] - luma[anchor_idx]).abs().mean().item())
        if mean_diff <= luma_thresh and run_len < max_run:
            skip[t] = True
            run_len += 1
        else:
            anchor_idx = t
            run_len = 0

    return skip


@dataclass
class _SlotCursor:
    scene_key: str
    frame_idx: int
    aug_seed: int
    needs_reset: bool = True


class StatefulVideoBatchSampler(Sampler[list[StreamSpec]]):
    """Per-slot streaming batch sampler for classic stateful TBPTT.

    Each micro-batch slot (``batch_size * accum_iters`` total independent slots)
    streams consecutive ``window_len``-frame windows from long video scenes with
    a fixed spatial crop / flip / rotation seed per scene.

    - Partitions scenes across DDP ranks.
    - Resets individual slots randomly with ``reset_prob`` for cold-start coverage.
    - Rolls into a new scene with ``cut_prob`` *without* resetting (so cuts land
      inside the graded window and train the ConvGRU reset gate).
    - Resets all slots cleanly on ``set_epoch`` / resume.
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
        held_luma_thresh: float = 0.004,
        held_max_run: int = 24,
        batches_per_epoch: int = 1000,
        seed: int = 0,
    ) -> None:
        super().__init__()
        # Keep only scenes with paired HR frames and length >= 2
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

        # Partition scenes across DDP ranks (fall back to all keys if fewer scenes than ranks)
        rank_keys = all_keys[rank::num_replicas] or all_keys
        self.scene_indices: dict[str, list[int]] = {
            k: valid_scenes[k] for k in rank_keys
        }
        self.scene_keys: list[str] = rank_keys

        self.batch_size = batch_size
        self.window_len = window_len
        self.accum_iters = max(1, accum_iters)
        self.num_slots = self.batch_size * self.accum_iters
        self.reset_prob = reset_prob
        self.cut_prob = cut_prob
        self.held_skip_prob = held_skip_prob
        self.held_luma_thresh = held_luma_thresh
        self.held_max_run = held_max_run
        self.batches_per_epoch = batches_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.batches_per_epoch

    def _new_slot(self, rng: random.Random) -> _SlotCursor:
        key = rng.choice(self.scene_keys)
        return _SlotCursor(
            scene_key=key,
            frame_idx=0,
            aug_seed=rng.randint(0, 2**31 - 1),
            needs_reset=True,
        )

    def __iter__(self) -> Iterator[list[StreamSpec]]:
        rng = random.Random(self.seed + self.epoch * 10007)
        slots = [self._new_slot(rng) for _ in range(self.num_slots)]

        for batch_idx in range(self.batches_per_epoch):
            micro_idx = batch_idx % self.accum_iters
            slot_offset = micro_idx * self.batch_size
            batch_specs: list[StreamSpec] = []

            for local_i in range(self.batch_size):
                slot_id = slot_offset + local_i
                cur = slots[slot_id]

                # Random cold-start reset at window boundary
                if not cur.needs_reset and rng.random() < self.reset_prob:
                    cur.needs_reset = True

                # Optional mid-window hard cut (no reset -> trains ConvGRU reset gate)
                cut_step = (
                    rng.randint(1, self.window_len - 1)
                    if (self.window_len > 1 and rng.random() < self.cut_prob)
                    else -1
                )

                steps: list[tuple[str, int]] = []
                resets: list[bool] = []
                aug_seed = cur.aug_seed

                for t in range(self.window_len):
                    if t == cut_step:
                        # Switch to a different scene without resetting state
                        next_key = rng.choice(self.scene_keys)
                        cur.scene_key = next_key
                        cur.frame_idx = 0
                        cur.needs_reset = False

                    indices = self.scene_indices[cur.scene_key]
                    if cur.frame_idx >= len(indices):
                        # Scene exhausted: roll to a new scene
                        cur.scene_key = rng.choice(self.scene_keys)
                        cur.frame_idx = 0
                        cur.aug_seed = rng.randint(0, 2**31 - 1)
                        # Half the time hard-reset, half the time let gate handle cut
                        cur.needs_reset = rng.random() < 0.5
                        indices = self.scene_indices[cur.scene_key]

                    steps.append((cur.scene_key, indices[cur.frame_idx]))
                    resets.append(cur.needs_reset)
                    cur.needs_reset = False
                    cur.frame_idx += 1

                batch_specs.append(
                    StreamSpec(
                        slot_id=slot_id,
                        steps=tuple(steps),
                        aug_seed=aug_seed,
                        reset_steps=tuple(resets),
                        held_skip_prob=self.held_skip_prob,
                        held_luma_thresh=self.held_luma_thresh,
                        held_max_run=self.held_max_run,
                    )
                )

            yield batch_specs
