from collections.abc import Iterable
from typing import Any, Literal, NotRequired, TypedDict

from torch import Tensor
from torch.optim.optimizer import StateDict
from torch.utils.data import Dataset, Sampler
from torch.utils.data.dataloader import _collate_fn_t, _worker_init_fn_t


class DataFeed(TypedDict):
    lq: NotRequired[Tensor]
    lq_path: NotRequired[str]
    gt: NotRequired[Tensor]
    gt_path: NotRequired[str]
    kernel1: NotRequired[Tensor]
    kernel2: NotRequired[Tensor]
    sinc_kernel: NotRequired[Tensor]
    lq_resize_mode: NotRequired[str]
    halftone_hr: NotRequired[Tensor]
    halftone_place: NotRequired[Tensor]


class TrainingState(TypedDict):
    epoch: int
    iter: int
    samples_in_epoch: NotRequired[int]
    optimizers: list[StateDict]
    schedulers: list[StateDict]
    # Class names of the schedulers, so a resume can tell a changed type.
    scheduler_types: NotRequired[list[str]]
    scaler_g: NotRequired[StateDict]
    scaler_d: NotRequired[StateDict]
    scaler_ae: NotRequired[StateDict]
    ema_step: NotRequired[Tensor]
    # {dataset: {metric: {"better": "higher" | "lower", "options": dict,
    #                     "dataset": dict, "val": float, "iter": int}}}
    # "options" is the metric's config without "better", and "dataset" holds the val
    # dataset's dataroots and image count; a resume keeps an entry only if all three
    # still match.
    best_metric_results: NotRequired[dict[str, dict[str, dict[str, Any]]]]


class DataLoaderArgs(TypedDict):
    dataset: Dataset
    batch_size: NotRequired[int | None]
    shuffle: NotRequired[bool | None]
    sampler: NotRequired[Sampler | Iterable | None]
    batch_sampler: NotRequired[Sampler[list] | Iterable[list]]
    num_workers: NotRequired[int]
    collate_fn: NotRequired[_collate_fn_t | None]
    pin_memory: NotRequired[bool]
    drop_last: NotRequired[bool]
    timeout: NotRequired[float]
    worker_init_fn: NotRequired[_worker_init_fn_t | None]
    prefetch_factor: NotRequired[int | None]
    persistent_workers: NotRequired[bool]
    pin_memory_device: NotRequired[str]
    multiprocessing_context: NotRequired[Any]


PixelFormat = Literal["rgb", "y", "uv", "yuv444"]
