"""Warnings for training configs that run, but not the way the user likely meant.

Each check only fires when the config is clearly off, so the warnings stay rare.
"""

import math
import os
from pathlib import Path

import torch

from traiNNer.utils.redux_options import ReduxOptions

CGROUP_CPU_MAX = Path("/sys/fs/cgroup/cpu.max")


def usable_cpus() -> int | None:
    """Logical CPUs this process may run on.

    Respects CPU affinity (taskset, and Windows processor groups on Python 3.13+)
    and a cgroup v2 CPU quota such as ``docker run --cpus``, which os.cpu_count()
    ignores.
    """
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        cpus = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count()
    try:
        quota, period = CGROUP_CPU_MAX.read_text().split()[:2]
        if quota != "max":
            limit = max(math.ceil(int(quota) / int(period)), 1)
            cpus = min(cpus, limit) if cpus else limit
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return cpus


def worker_sets_per_node(opt: ReduxOptions) -> int:
    """Multiplier from num_worker_per_gpu to loader workers on this machine."""
    assert isinstance(opt.num_gpu, int)
    if not opt.dist:
        return max(opt.num_gpu, 1)  # DataParallel: one loader, workers x num_gpu
    local = os.environ.get("LOCAL_WORLD_SIZE")  # set by torchrun
    if local and local.isdigit():
        return int(local)
    # Without torchrun, assume one node, which can't run more ranks than GPUs. This
    # undercounts when each rank sees one GPU through CUDA_VISIBLE_DEVICES, so it
    # can miss a warning but never gives a wrong one.
    world_size = opt.world_size or 1
    return min(world_size, torch.cuda.device_count() or world_size)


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
    return num_worker_per_gpu * worker_sets_per_node(opt)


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
    cpus = usable_cpus()
    if train_set is not None and train_set.num_worker_per_gpu and cpus:
        workers = loader_workers_per_node(opt, train_set.num_worker_per_gpu)
        if workers > cpus:
            warnings.append(
                f"The data loader runs {workers} worker processes on a CPU with "
                f"{cpus} usable logical cores. Workers past the core count compete for "
                "the CPU instead of loading faster; lower "
                "datasets.train.num_worker_per_gpu."
            )
    return warnings
