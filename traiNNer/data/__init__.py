import importlib
import random
import signal
from functools import partial
from os import path as osp
from typing import Any

import numpy as np
import torch
import torch.utils.data
from torch.utils.data import default_collate
from torch.utils.data.dataset import Dataset

from traiNNer.data.base_dataset import BaseDataset
from traiNNer.data.data_sampler import EnlargedSampler
from traiNNer.data.parallel_spawn import parallel_spawn_context
from traiNNer.data.prefetch_dataloader import DataLoader, PrefetchDataLoader
from traiNNer.utils import get_root_logger, scandir
from traiNNer.utils.dist_util import get_dist_info
from traiNNer.utils.img_util import same_dtype
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.registry import DATASET_REGISTRY
from traiNNer.utils.rng import RNG
from traiNNer.utils.types import DataLoaderArgs
from traiNNer.utils.win_qos import disable_power_throttling

__all__ = ["build_dataloader", "build_dataset"]

# automatically scan and import dataset modules for registry
# scan all the files under the data folder with '_dataset' in file names
data_folder = osp.dirname(osp.abspath(__file__))
# Sorted so the registries are filled in the same order on every platform
# (os.scandir order differs between filesystems).
dataset_filenames = sorted(
    osp.splitext(osp.basename(v))[0]
    for v in scandir(data_folder)
    if v.endswith("_dataset.py")
)
# import all the dataset modules
_dataset_modules = [
    importlib.import_module(f"traiNNer.data.{file_name}")
    for file_name in dataset_filenames
]


def build_dataset(dataset_opt: DatasetOptions) -> BaseDataset:
    """Build dataset from options.

    Args:
        dataset_opt (dict): Configuration for dataset. It must contain:
            name (str): Dataset name.
            type (str): Dataset type.
    """
    logger = get_root_logger()
    logger.info("Building Dataset %s...", dataset_opt.name)

    dataset = DATASET_REGISTRY.get(dataset_opt.type)(dataset_opt)

    logger.info(
        "Dataset [bold]%s[/bold] - %s is built.",
        dataset.__class__.__name__,
        dataset_opt.name,
        extra={"markup": True},
    )
    return dataset


def build_dataloader(
    dataset: Dataset,
    dataset_opt: DatasetOptions,
    num_gpu: int = 1,
    dist: bool = False,
    sampler: EnlargedSampler | None = None,
    seed: int | None = None,
    batch_sampler: torch.utils.data.Sampler | None = None,
) -> PrefetchDataLoader | torch.utils.data.DataLoader:
    """Build dataloader.

    Args:
        dataset (torch.utils.data.Dataset): Dataset.
        dataset_opt (dict): Dataset options. It contains the following keys:
            phase (str): 'train' or 'val'.
            num_worker_per_gpu (int): Number of workers for each GPU.
            batch_size_per_gpu (int): Training batch size for each GPU.
        num_gpu (int): Number of GPUs. Used only in the train phase.
            Default: 1.
        dist (bool): Whether in distributed training. Used only in the train
            phase. Default: False.
        sampler (torch.utils.data.sampler): Data sampler. Default: None.
        seed (int | None): Seed. Default: None
    """
    rank, _ = get_dist_info()
    if dataset_opt.phase == "train":
        assert dataset_opt.batch_size_per_gpu is not None
        assert dataset_opt.num_worker_per_gpu is not None

        if dist:  # distributed training
            batch_size = dataset_opt.batch_size_per_gpu
            num_workers = dataset_opt.num_worker_per_gpu
        else:  # non-distributed training
            multiplier = 1 if num_gpu == 0 else num_gpu
            batch_size = dataset_opt.batch_size_per_gpu * multiplier
            num_workers = dataset_opt.num_worker_per_gpu * multiplier
        dataloader_args: DataLoaderArgs
        if batch_sampler is not None:
            dataloader_args = {
                "dataset": dataset,
                "batch_sampler": batch_sampler,
                "num_workers": num_workers,
            }
        else:
            dataloader_args = {
                "dataset": dataset,
                "batch_size": batch_size,
                "shuffle": False,
                "num_workers": num_workers,
                "sampler": sampler,
                "drop_last": True,
            }
            if sampler is None:
                dataloader_args["shuffle"] = True
        if isinstance(dataset, BaseDataset):
            # Before the workers start: spawned ones get a pickled copy.
            dataset.keep_uint8()
            dataloader_args["collate_fn"] = collate_images
        dataloader_args["worker_init_fn"] = partial(
            worker_init_fn,
            rank=rank,
            seed=seed,
        )

        if num_workers > 0:
            dataloader_args["prefetch_factor"] = dataset_opt.prefetch_factor
            dataloader_args["persistent_workers"] = dataset_opt.persistent_workers
            mp_context = parallel_spawn_context()
            if mp_context is not None:
                dataloader_args["multiprocessing_context"] = mp_context
    elif dataset_opt.phase in ["val", "test"]:  # validation
        dataloader_args = {
            "dataset": dataset,
            "batch_size": 1,
            "shuffle": False,
            "num_workers": 0,
        }
    else:
        raise ValueError(
            f"Wrong dataset phase: {dataset_opt.phase}. Supported ones are 'train', 'val' and 'test'."
        )

    dataloader_args["pin_memory"] = dataset_opt.pin_memory
    prefetch_mode = dataset_opt.prefetch_mode
    if prefetch_mode == "cpu":  # CPUPrefetcher
        num_prefetch_queue = dataset_opt.num_prefetch_queue
        logger = get_root_logger()
        logger.info(
            "Use %s prefetch dataloader: num_prefetch_queue = %d",
            prefetch_mode,
            num_prefetch_queue,
        )
        return PrefetchDataLoader(
            num_prefetch_queue=num_prefetch_queue, **dataloader_args
        )
    else:
        # prefetch_mode=None: Normal dataloader
        # prefetch_mode='cuda': dataloader for CUDAPrefetcher
        return DataLoader(**dataloader_args)


def collate_images(batch: list[Any]) -> Any:
    """default_collate, after making the uint8 images of a key float32 when other
    samples in the batch have 16-bit or float ones (see same_dtype)."""
    if isinstance(batch[0], dict):
        for key, value in batch[0].items():
            if isinstance(value, torch.Tensor):
                values = same_dtype([sample[key] for sample in batch])
                for sample, v in zip(batch, values, strict=True):
                    sample[key] = v
    return default_collate(batch)


def limit_worker_threads() -> None:
    """Run one thread per library in a DataLoader worker.

    Each worker is its own process, and OpenCV and torch each start a thread pool
    sized to every core in it, so N workers would oversubscribe the CPU N times over.
    The workers already run in parallel with each other. pyvips and the BLAS
    libraries are limited through WORKER_THREAD_ENV, since they size their pools when
    they load.
    """
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    disable_power_throttling()


def worker_init_fn(
    worker_id: int,
    rank: int,
    seed: int | None,
) -> None:
    # The trainer handles console interrupts and finishes its accumulation window.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    limit_worker_threads()
    if seed is None:
        return
    # Distinct from every other worker's and from the ranks' own [seed, rank].
    worker_seed = [seed, rank, worker_id + 1]
    legacy_seed = int(np.random.SeedSequence(worker_seed).generate_state(1)[0])
    np.random.seed(legacy_seed)  # noqa: NPY002
    random.seed(legacy_seed)
    RNG.reseed(worker_seed)
