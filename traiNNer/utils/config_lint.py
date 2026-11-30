"""Warnings for training configs that run, but not the way the user likely meant.

Each check only fires when the config is clearly off, so the warnings stay rare.
"""

import os

from traiNNer.utils.redux_options import ReduxOptions


def unreachable_milestones(scheduler: dict | None, total_iters: int) -> list[int]:
    """Scheduler milestones that training ends before reaching.

    A milestone exactly at total_iter is left alone: some templates use one to keep
    the learning rate constant.
    """
    if not scheduler:
        return []
    milestones = scheduler.get("milestones") or []
    return [int(m) for m in milestones if int(m) > total_iters]


def loader_workers_per_node(opt: ReduxOptions, num_worker_per_gpu: int) -> int:
    """Loader workers this machine runs: one set per GPU process."""
    assert isinstance(opt.num_gpu, int)
    processes = (opt.world_size or 1) if opt.dist else max(opt.num_gpu, 1)
    return num_worker_per_gpu * processes


def lint_training_config(opt: ReduxOptions, total_iters: int) -> list[str]:
    warnings = []
    assert opt.train is not None
    unreachable = unreachable_milestones(opt.train.scheduler, total_iters)
    if unreachable:
        warnings.append(
            f"train.scheduler.milestones {unreachable} are past total_iter "
            f"({total_iters:,}), so training ends before the learning rate drops "
            "there."
        )
    train_set = opt.datasets.get("train")
    cpus = os.cpu_count()
    if train_set is not None and train_set.num_worker_per_gpu and cpus:
        workers = loader_workers_per_node(opt, train_set.num_worker_per_gpu)
        if workers > cpus:
            warnings.append(
                f"The data loader runs {workers} worker processes on a CPU with "
                f"{cpus} logical cores. Workers past the core count compete for "
                "the CPU instead of loading faster; lower "
                "datasets.train.num_worker_per_gpu."
            )
    return warnings
