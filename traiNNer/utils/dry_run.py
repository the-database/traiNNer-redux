"""train.py --dry-run: time a few training updates and report whether the config
fits in VRAM and how long the full run would take.

The training loop in traiNNer/training.py builds everything as for a real run,
then hands its batches to run_dry_run instead of training. It writes nothing to
experiments or tb_logger, and no log file. Debug options that save images still
save them to the debug folder.
"""

import datetime as dt
import time
from collections.abc import Iterator
from dataclasses import dataclass
from logging import Logger
from typing import Any

import torch

from traiNNer.utils.data_wait import DataWaitMeter

# Updates always counted as warmup: the first ones include the data loader's
# startup, torch.compile, cuDNN autotuning and the warmup before CUDA graph
# recording (CudaGraphStep.warmup_steps).
MIN_WARMUP_UPDATES = 10
# use_cuda_graph: auto times eager steps and then graph replays before it decides;
# the warmup waits for that decision, up to this many updates.
MAX_WARMUP_UPDATES = 300

GB = 1024**3


@dataclass
class DryRunResult:
    warmup_updates: int
    warmup_s: float
    # the CUDA graph auto trial was still running when the warmup ended
    trial_unfinished: bool
    updates: int
    measured_s: float
    data_wait_s: float
    samples_per_update: int
    sample_label: str
    total_iter: int
    peak_vram_bytes: int
    # (device name, total memory in bytes), or None on CPU
    device: tuple[str, int] | None


def graph_trial_running(model: Any) -> bool:
    """Whether use_cuda_graph: auto is still timing eager steps against replays."""
    step = getattr(model, "cuda_graph_step", None)
    return step is not None and step.auto_trial is not None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_dry_run(
    model: Any,
    batches: Iterator[tuple[int, int, Any]],
    updates: int,
    warmup_iter: int,
    samples_per_update: int,
    sample_label: str,
    total_iter: int,
    logger: Logger,
) -> DryRunResult:
    """Run the warmup, then time ``updates`` optimizer updates.

    Exits with status 1 after logging a message if the GPU runs out of memory.
    """
    data_wait = DataWaitMeter()
    update = 0

    def run_update() -> None:
        nonlocal update
        update += 1
        model.set_current_iter(update)
        for microbatch in range(1, model.accum_iters + 1):
            with data_wait:
                _, _, train_data = next(batches)
            model.feed_data(train_data)
            model.optimize_parameters(
                update,
                microbatch % model.accum_iters,
                microbatch == model.accum_iters,
            )
        model.update_learning_rate(update, warmup_iter=warmup_iter)

    logger.info(
        "Dry run: warming up for at least %d updates, then timing %d updates.",
        MIN_WARMUP_UPDATES,
        updates,
    )
    try:
        start = time.perf_counter()
        while update < MIN_WARMUP_UPDATES or (
            graph_trial_running(model) and update < MAX_WARMUP_UPDATES
        ):
            run_update()
        _sync(model.device)
        measure_start = time.perf_counter()
        warmup_updates = update
        trial_unfinished = graph_trial_running(model)
        data_wait.take()
        for _ in range(updates):
            run_update()
        _sync(model.device)
        measured_s = time.perf_counter() - measure_start
    except torch.OutOfMemoryError:
        logger.error(
            out_of_memory_message(update, model.device), extra={"markup": False}
        )
        raise SystemExit(1) from None

    return DryRunResult(
        warmup_updates=warmup_updates,
        warmup_s=measure_start - start,
        trial_unfinished=trial_unfinished,
        updates=updates,
        measured_s=measured_s,
        data_wait_s=data_wait.take(),
        samples_per_update=samples_per_update,
        sample_label=sample_label,
        total_iter=total_iter,
        peak_vram_bytes=torch.cuda.max_memory_allocated()
        if model.device.type == "cuda"
        else 0,
        device=_device_info(model.device),
    )


def _device_info(device: torch.device) -> tuple[str, int] | None:
    if device.type != "cuda":
        return None
    props = torch.cuda.get_device_properties(device)
    return props.name, props.total_memory


def _on_device(device: tuple[str, int] | None) -> str:
    if device is None:
        return ""
    name, total = device
    return f" of the {total / GB:.2f} GB on the {name}"


def out_of_memory_message(update: int, device: torch.device) -> str:
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    info = _device_info(device)
    on_device = (
        ""
        if info is None
        else f" on the {info[0]} ({info[1] / GB:.2f} GB, shared with any other "
        "program using it)"
    )
    return (
        f"Dry run: out of GPU memory in update {update}. This config doesn't fit"
        f"{on_device}: PyTorch had allocated up to {peak / GB:.2f} GB when the "
        "next allocation failed. Lower batch_size_per_gpu or the crop size "
        "(lq_size or gt_size) and try again."
    )


def format_dry_run_report(r: DryRunResult) -> str:
    updates_per_s = r.updates / r.measured_s
    samples_per_s = updates_per_s * r.samples_per_update
    data_share = min(r.data_wait_s / r.measured_s, 1.0)
    total = dt.timedelta(seconds=int(r.total_iter / updates_per_s))
    warmup_note = (
        "; use_cuda_graph: auto hadn't decided yet, so the timed updates include "
        "part of its trial"
        if r.trial_unfinished
        else ""
    )
    return "\n".join(
        [
            (
                f"Dry run finished. Timed {r.updates:,} updates after "
                f"{r.warmup_updates:,} warmup updates, which took {r.warmup_s:.1f} s "
                f"(data loader startup, plus compiling and CUDA graph recording when they're on){warmup_note}."
            ),
            (
                f"  Speed: {updates_per_s:.2f} updates/s, {samples_per_s:.1f} "
                f"samples/s ({r.samples_per_update:,} {r.sample_label} per update)"
            ),
            (
                f"  Data wait: {data_share:.0%} of the timed updates were spent "
                "waiting for the data loader"
            ),
            (
                f"  Peak VRAM: {r.peak_vram_bytes / GB:.2f} GB{_on_device(r.device)} "
                "(the measure the training log shows)"
            ),
            (
                f"  Time for total_iter ({r.total_iter:,} updates) at this speed: "
                f"{total}, without saves and validation"
            ),
            (
                "Validation wasn't run, so its memory and time aren't included. "
                "Nothing was written to experiments or tb_logger."
            ),
        ]
    )
