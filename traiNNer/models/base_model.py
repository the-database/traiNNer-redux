import functools
import json
import os
import stat
import time
import warnings
from abc import abstractmethod
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import torch
from ema_pytorch import EMA
from pytorch_optimizer import get_wsd_schedule
from safetensors.torch import load_file, save_file
from spandrel import ModelLoader, StateDict
from spandrel.architectures.ESRGAN import ESRGAN
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler
from torch.nn.parallel import DataParallel, DistributedDataParallel
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.optim.optimizer import Optimizer, ParamsT
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter

from traiNNer.metrics.net_cache import metric_net_cache
from traiNNer.ops.batchaug import MOA_DEBUG_PATH, BatchAugment
from traiNNer.ops.lq_noise import ChromaSubsample, ColorNoise, RandomHalftone
from traiNNer.ops.photoshop_halftone import PhotoshopHalftone
from traiNNer.ops.thin_lines import ThinLines
from traiNNer.optimizers import build_optimizer
from traiNNer.schedulers.cosineannealingrestartlr_scheduler import (
    CosineAnnealingRestartLR,
)
from traiNNer.schedulers.cosineannealingwarmuplr_scheduler import (
    CosineAnnealingWarmupLR,
)
from traiNNer.schedulers.kneelr_scheduler import KneeLR
from traiNNer.utils import get_root_logger
from traiNNer.utils.cuda_graph import move_tensor_attributes
from traiNNer.utils.dist_util import cpu_barrier, master_only
from traiNNer.utils.logger import clickable_file_path
from traiNNer.utils.misc import is_json_compatible
from traiNNer.utils.redux_options import DatasetOptions, ReduxOptions
from traiNNer.utils.types import DataFeed, TrainingState


def _write_checkpoint(
    path: Path, writer: Callable[[str], None], *, optional: bool = False
) -> None:
    """Publish a complete file so an interrupted save cannot become a resume point."""
    for attempt in range(1, 4):
        try:
            temporary = path.parent / f".{uuid4().hex}.tmp"
            # Exclusive creation uses the process umask just like a normal checkpoint.
            with temporary.open("xb"):
                pass
            try:
                if os.name == "posix" and path.exists():
                    temporary.chmod(stat.S_IMODE(path.stat().st_mode))
                writer(str(temporary))
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            return
        except (OSError, RuntimeError) as exc:
            if attempt == 3:
                if optional:
                    get_root_logger().warning(
                        "Could not update %s. The numbered checkpoint is available: %s",
                        path,
                        exc,
                    )
                    return
                raise
            get_root_logger().warning("Retrying checkpoint %s after %s", path, exc)
            time.sleep(1)


def _metric_options(content: dict[str, Any]) -> dict[str, Any]:
    """A metric's config without ``better``, which is stored and compared on its own.

    A copy, so the saved table never aliases the live config.
    """
    return deepcopy({k: v for k, v in content.items() if k != "better"})


def val_dataset_identity(opt: DatasetOptions, num_images: int) -> dict[str, Any]:
    """What a validation dataset's best metrics were measured on.

    Datasets are keyed by ``name``, which templates all set to the same value, so a
    resume compares these too: pointing the dataroots at other images, or adding or
    removing images, starts that dataset's bests over.
    """
    return {
        "dataroot_gt": None if opt.dataroot_gt is None else list(opt.dataroot_gt),
        "dataroot_lq": None if opt.dataroot_lq is None else list(opt.dataroot_lq),
        "num_images": num_images,
    }


# Keys of a scheduler's state_dict that record how far it has run. All other keys
# are its settings, which come from the training config.
_SCHEDULER_PROGRESS_KEYS = frozenset(
    {
        "last_epoch",
        "_step_count",
        "_last_lr",
        "_get_lr_called_within_step",
        "_is_initial",
        "verbose",
        # CosineAnnealingWarmRestarts
        "T_cur",
        "T_i",
    }
)

# Optimizer param group keys that a scheduler sets when it's created.
_SCHEDULER_GROUP_KEYS = (
    "lr",
    "initial_lr",
    "max_lr",
    "min_lr",
    "max_momentum",
    "base_momentum",
)

# KneeLR takes these settings from elsewhere in the config, unless the scheduler
# block sets them.
_KNEELR_SOURCES = {"total_steps": "total_iter", "peak_lr": "optim_g lr"}
# KneeLR settings computed from total_steps and explore_ratio.
_KNEELR_DERIVED = frozenset({"explore_steps", "decay_steps"})


def _scheduler_settings(state: dict[str, Any]) -> dict[str, Any]:
    """The settings in a scheduler's state_dict, without its progress."""
    settings = {k: v for k, v in state.items() if k not in _SCHEDULER_PROGRESS_KEYS}
    if "_schedulers" in settings:  # SequentialLR, ChainedScheduler
        settings["_schedulers"] = [
            _scheduler_settings(s) for s in settings["_schedulers"]
        ]
    return settings


def _format_setting(value: object) -> str:
    if isinstance(value, Counter):  # MultiStepLR milestones
        return str(sorted(value.elements()))
    return str(value)


def _format_lrs(lrs: Sequence[float | Tensor]) -> str:
    return ", ".join(f"{float(lr):.6g}" for lr in lrs)


def _warmup_lr(initial_lr: float, current_iter: int, warmup_iter: int) -> float:
    """Learning rate during linear warmup."""
    return initial_lr / warmup_iter * current_iter


class BaseModel:
    """Base model."""

    def __init__(self, opt: ReduxOptions) -> None:
        self.opt = opt
        self.device = torch.device("cuda" if opt.num_gpu != 0 else "cpu")
        self.is_train = opt.is_train
        self.schedulers: list[LRScheduler] = []
        self.optimizers: list[Optimizer] = []
        self.optimizers_skipped: list[bool] = []
        self.optimizers_schedule_free: list[bool] = []
        self.batch_augment = None
        self.lq_noise = None
        self.lq_chroma = None
        self.thin_lines = None
        self.lq_halftone = None
        self.photoshop_halftone: PhotoshopHalftone | None = None
        self.log_dict: dict[str, float | Tensor] = {}
        self.l_g_gan_ema = torch.tensor(0.0, device=self.device)
        self.adaptive_d = False
        self.aux_crop_size = 0
        self.reuse_d_fake_forward = False
        self.adaptive_d_ema_decay = 0
        self.adaptive_d_threshold = 1
        self.log_counts: dict[tuple[str, ...], int | Tensor] = {}
        self.with_metrics = (
            opt.val is not None
            and opt.val.val_enabled
            and opt.val.metrics_enabled
            and opt.val.metrics is not None
        )
        self.use_pbar = opt.val is not None and opt.val.pbar
        self.metric_results: dict[str, Any] = {}
        self.best_metric_results: dict[str, Any] = {}
        # best values from a resumed training state, applied per dataset when its
        # record is first created
        self._resumed_best_metric_results: dict[str, dict[str, dict[str, Any]]] = {}
        self.first_val_completed = False
        self.model_loader = ModelLoader()
        # set by models that average gradients themselves inside the training step
        # (GradSync), instead of wrapping networks with DistributedDataParallel
        self.sync_grads_in_step = False
        self.net_g = None
        self.net_g_teacher: nn.Module | None = None
        self.net_g_ema: EMA | None = None
        self.net_d = None
        self.net_ae = None
        self.net_ae_ema: EMA | None = None
        self.use_amp = False
        self.use_channels_last = False
        self.memory_format = torch.preserve_format
        self.amp_dtype = torch.float16
        self.scaler_g: GradScaler | None = None
        self.scaler_d: GradScaler | None = None
        self.scaler_ae: GradScaler | None = None
        # True when the scalers do fp16 loss scaling; set by init_training_settings
        self.use_loss_scaling = False
        self.accum_iters: int = 1
        self.grad_clip: bool = False
        self.grad_clip_max_norm: float = 100.0
        self.current_iter: int = opt.start_iter
        self.samples_in_epoch = 0

    def set_current_iter(self, iter_: int) -> None:
        self.current_iter = iter_

    @contextmanager
    def no_sync(self) -> Iterator[None]:
        """Accumulate local gradients until the final DDP forward and backward."""
        networks: list[nn.Module | None] = [self.net_g, self.net_d, self.net_ae]
        with ExitStack() as stack:
            for network in networks:
                if isinstance(network, DistributedDataParallel):
                    stack.enter_context(network.no_sync())
            yield

    def release_cuda_graphs(self) -> None:
        """Release recorded CUDA graphs, before the process group shuts down."""

    @abstractmethod
    def feed_data(self, data: DataFeed) -> None:
        pass

    @abstractmethod
    def optimize_parameters(
        self, current_iter: int, current_accum_iter: int, apply_gradient: bool
    ) -> None:
        pass

    @abstractmethod
    def get_current_visuals(self) -> dict[str, Any]:
        pass

    @abstractmethod
    def save(
        self,
        epoch: int,
        current_iter: int,
    ) -> None:
        """Save networks and training state."""

    def validation(
        self,
        dataloader: DataLoader,
        current_iter: int,
        tb_logger: SummaryWriter | None,
        save_img: bool = False,
        multi_val_datasets: bool = False,
    ) -> None:
        """Validation function.

        Args:
            dataloader (torch.utils.data.DataLoader): Validation dataloader.
            current_iter (int): Current iteration.
            tb_logger (tensorboard logger): Tensorboard logger.
            save_img (bool): Whether to save images. Default: False.
        """
        # metric networks (TOPIQ, DISTS, LPIPS) are built once per validation pass
        # instead of once per image, and freed when it ends. training.py also enters
        # the cache around all val datasets, so they share one build.
        with metric_net_cache():
            if self.opt.dist:
                self.dist_validation(
                    dataloader, current_iter, tb_logger, save_img, multi_val_datasets
                )
                # Validation runs on rank 0 only. The other ranks wait here instead
                # of inside their next NCCL collective, which would time out.
                cpu_barrier()
            else:
                self.nondist_validation(
                    dataloader, current_iter, tb_logger, save_img, multi_val_datasets
                )

    @abstractmethod
    def dist_validation(
        self,
        dataloader: DataLoader,
        current_iter: int,
        tb_logger: SummaryWriter | None,
        save_img: bool,
        multi_val_datasets: bool,
    ) -> None:
        pass

    @abstractmethod
    def nondist_validation(
        self,
        dataloader: DataLoader,
        current_iter: int,
        tb_logger: SummaryWriter | None,
        save_img: bool,
        multi_val_datasets: bool,
    ) -> None:
        pass

    def _initialize_best_metric_results(
        self, dataset_name: str, dataset: dict[str, Any]
    ) -> None:
        """Initialize the best metric results dict for recording the best metric value and iteration.

        ``dataset`` is the dataset's ``val_dataset_identity``.
        """
        if dataset_name in self.best_metric_results:
            return

        # add a dataset record
        assert self.opt.val is not None
        assert self.opt.val.metrics is not None
        record = {}
        resumed = self._resumed_best_metric_results.get(dataset_name, {})
        for metric, content in self.opt.val.metrics.items():
            better = content.get("better", "higher")
            options = _metric_options(content)
            init_val = float("-inf") if better == "higher" else float("inf")
            record[metric] = {
                "better": better,
                "options": options,
                "dataset": dataset,
                "val": init_val,
                "iter": -1,
            }
            # A resumed run keeps its best values only for metrics it still computes
            # the same way on the same images: same direction, same options (type,
            # net, crop_border, ...) and same dataroots and image count. Otherwise
            # the old best may be unreachable.
            saved = resumed.get(metric)
            if saved is None:
                continue
            changed = [
                reason
                for reason, same in (
                    ("direction", saved.get("better") == better),
                    ("options", saved.get("options") == options),
                    ("dataset", saved.get("dataset") == dataset),
                )
                if not same
            ]
            if changed:
                get_root_logger().info(
                    "Starting the best %s on %s over: its %s changed since the "
                    "saved best (%.4f @ %s iter).",
                    metric,
                    dataset_name,
                    ", ".join(changed[:-1]) + " and " + changed[-1]
                    if len(changed) > 1
                    else changed[0],
                    float(saved["val"]),
                    saved.get("iter"),
                )
            else:
                record[metric]["val"] = float(saved["val"])
                record[metric]["iter"] = int(saved["iter"])
        self.best_metric_results[dataset_name] = record

    def _update_best_metric_result(
        self, dataset_name: str, metric: str, val: float | Tensor, current_iter: int
    ) -> None:
        # a plain float, so the table never holds a GPU tensor
        val = float(val)
        entry = self.best_metric_results[dataset_name][metric]
        if entry["better"] == "higher":
            if val >= entry["val"]:
                entry["val"] = val
                entry["iter"] = current_iter
        elif val <= entry["val"]:
            entry["val"] = val
            entry["iter"] = current_iter

    def check_nonfinite_losses(self) -> None:
        """Called at each log interval; models that skip non-finite steps on the GPU
        read their counters back here."""

    def accumulate_log(
        self,
        values: dict[str, Tensor | float],
        samples: int,
        finite: Tensor | None = None,
    ) -> None:
        # Metrics emitted together share one denominator. Grad norms, for example,
        # only exist on optimizer boundaries. Keep the finite count on-device.
        keys = tuple(values)
        count = self.log_counts.get(keys, 0)
        if finite is None:
            self.log_counts[keys] = count + samples
        else:
            if isinstance(count, int):
                count = torch.full_like(finite, count, dtype=torch.int64)
                self.log_counts[keys] = count
            count.add_(finite, alpha=samples)
        for key, value in values.items():
            val = value.detach().float() if isinstance(value, Tensor) else value
            if finite is not None:
                val = torch.where(finite, val, 0.0)
            total = self.log_dict.get(key)
            if isinstance(total, Tensor):
                total.add_(val, alpha=samples)
            else:
                self.log_dict[key] = (total or 0) + val * samples

    def get_current_log(self) -> dict[str, float | Tensor]:
        self.check_nonfinite_losses()
        samples: dict[str, int] = {}
        for keys, count in self.log_counts.items():
            n = int(count)
            for k in keys:
                samples[k] = samples.get(k, 0) + n
        if self.opt.dist:
            return self._get_current_log_dist(samples)
        return {k: v / samples[k] for k, v in self.log_dict.items() if samples[k]}

    def _get_current_log_dist(
        self, samples: dict[str, int]
    ) -> dict[str, float | Tensor]:
        """Combine raw sums and per-metric sample counts across ranks."""
        local = {k: float(v) for k, v in self.log_dict.items()}
        gathered: list[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, (local, samples))
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for rank_log, rank_counts in gathered:
            for k, v in rank_log.items():
                totals[k] = totals.get(k, 0.0) + v
                counts[k] = counts.get(k, 0) + rank_counts[k]
        return {k: totals[k] / counts[k] for k in totals if counts[k]}

    def reset_current_log(self) -> None:
        self.log_dict.clear()
        self.log_counts.clear()

    def model_to_device(self, net: nn.Module, compile: bool = False) -> nn.Module:
        """Model to device. It also warps models with DistributedDataParallel
        or DataParallel.

        Args:
            net (nn.Module)
        """
        assert isinstance(self.opt.num_gpu, int)
        net = net.to(
            self.device,
            memory_format=self.memory_format,
            non_blocking=True,
        )  # pyright: ignore[reportCallIssue] # https://github.com/pytorch/pytorch/issues/131765
        # constants kept as plain tensors would otherwise be copied to the GPU on every
        # forward, which also can't be recorded in a CUDA graph
        move_tensor_attributes(net, self.device)

        net_name = net.__class__.__name__

        if compile:
            logger = get_root_logger()
            logger.info(
                "Network %s will be compiled with mode %s. The first iteration may take several minutes.",
                net_name,
                self.opt.compile_mode,
            )
            # an arch may load its kernels and move its tables to the GPU first, and
            # may ask for one graph of fixed shape
            prepare = getattr(net, "prepare_for_compile", None)
            if callable(prepare):
                prepare()
            net = torch.compile(  # pyright: ignore[reportAssignmentType]
                net,
                mode=self.opt.compile_mode,
                fullgraph=getattr(net, "compile_fullgraph", False),
                dynamic=getattr(net, "compile_dynamic", None),
            )

        if self.opt.dist:
            if not self.sync_grads_in_step:
                find_unused_parameters = self.opt.find_unused_parameters
                if find_unused_parameters and getattr(net, "is_recurrent", False):
                    # SRModel gives every parameter of a recurrent generator a
                    # gradient in every backward (a zero term), since held-frame
                    # skips leave the gates out of the loss. DDP's unused-parameter
                    # search would mark those parameters ready a second time.
                    get_root_logger().warning(
                        "find_unused_parameters is not used for recurrent network %s; "
                        "every parameter gets a gradient in each step.",
                        net.__class__.__name__,
                    )
                    find_unused_parameters = False
                net = DistributedDataParallel(
                    net,
                    device_ids=[torch.cuda.current_device()],
                    find_unused_parameters=find_unused_parameters,
                )
        elif self.opt.num_gpu > 1:
            net = DataParallel(net)

        return net

    def get_optimizer(
        self,
        params: ParamsT,
        opts: dict[str, Any],
    ) -> Optimizer:
        optimizer = build_optimizer(
            params, opts, capturable=bool(self.opt.use_cuda_graph)
        )

        if hasattr(optimizer, "train"):
            optimizer.train()  # pyright: ignore[reportAttributeAccessIssue]

        return optimizer

    def setup_schedulers(self) -> None:
        # https://github.com/Corpsecreate/neosr/blob/a29e509dae5cd39aea94ac82d1347d2a54e1175c/neosr/models/default.py#L276

        """Set up schedulers."""
        assert self.opt.train is not None
        if self.opt.train.restart_scheduler is not None:
            get_root_logger().warning(
                "restart_scheduler is ignored and can be deleted from the config: "
                "a resume applies the configured scheduler settings and recomputes "
                "the learning rate."
            )
        if self.opt.train.scheduler is not None:
            scheduler_opts = self.opt.train.scheduler
            scheduler_type = scheduler_opts.pop("type")
            # uppercase scheduler_type to make it case insensitive
            sch_typ_upper = scheduler_type.upper()
            sch_map: dict[str, Callable[..., LRScheduler]] = {
                "CONSTANTLR": torch.optim.lr_scheduler.ConstantLR,
                "LINEARLR": torch.optim.lr_scheduler.LinearLR,
                "EXPONENTIALLR": torch.optim.lr_scheduler.ExponentialLR,
                "CYCLICLR": torch.optim.lr_scheduler.CyclicLR,
                "STEPLR": torch.optim.lr_scheduler.StepLR,
                "MULTISTEPLR": torch.optim.lr_scheduler.MultiStepLR,
                "LAMBDALR": torch.optim.lr_scheduler.LambdaLR,
                "MULTIPLICATIVELR": torch.optim.lr_scheduler.MultiplicativeLR,
                "SEQUENTIALLR": torch.optim.lr_scheduler.SequentialLR,
                "CHAINEDSCHEDULER": torch.optim.lr_scheduler.ChainedScheduler,
                "ONECYCLELR": torch.optim.lr_scheduler.OneCycleLR,
                "POLYNOMIALLR": torch.optim.lr_scheduler.PolynomialLR,
                "COSINEANNEALINGWARMRESTARTS": torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
                "COSINEANNEALINGLR": torch.optim.lr_scheduler.CosineAnnealingLR,
                "COSINEANNEALINGWARMUPLR": CosineAnnealingWarmupLR,
                "COSINEANNEALINGRESTARTLR": CosineAnnealingRestartLR,
                "REDUCELRONPLATEAU": torch.optim.lr_scheduler.ReduceLROnPlateau,
                "KNEELR": functools.partial(
                    KneeLR,
                    total_steps=self.opt.train.total_iter,
                    peak_lr=self.opt.train.optim_g["lr"]
                    if self.opt.train.optim_g
                    else 0.001,
                ),
                "WARMUPSTABLEDECAYLR": get_wsd_schedule,
            }
            logger = get_root_logger()
            if sch_typ_upper in sch_map:
                logger.info(
                    "Scheduler [bold]%s[/bold](%s) is created.",
                    scheduler_type,
                    scheduler_opts,
                    extra={"markup": True},
                )
                for _i, optimizer in enumerate(self.optimizers):
                    self.schedulers.append(
                        sch_map[sch_typ_upper](optimizer, **scheduler_opts)
                    )
                    # if self.optimizers_schedule_free[i]:
                    #     logger.warning(
                    #         "Scheduler is ignored when using schedule free optimizer."
                    #     )

            else:
                raise NotImplementedError(
                    f"Scheduler {scheduler_type} is not implemented yet."
                )

    def get_bare_model(
        self, net: DataParallel | DistributedDataParallel | nn.Module
    ) -> nn.Module:
        """Get bare model, especially under wrapping with
        DistributedDataParallel or DataParallel.
        """
        if isinstance(net, DataParallel | DistributedDataParallel):
            net = net.module
        return self.unwrap_compiled_model(net)

    def unwrap_compiled_model(
        self, net: nn.Module | torch._dynamo.OptimizedModule
    ) -> nn.Module:
        if isinstance(net, torch._dynamo.OptimizedModule):  # noqa: SLF001
            return net._orig_mod  # noqa: SLF001
        return net

    @master_only
    def print_network(self, net: nn.Module) -> None:
        """Print the str and parameter number of a network.

        Args:
            net (nn.Module)
        """
        if isinstance(net, DataParallel | DistributedDataParallel):
            net_cls_str = f"{net.__class__.__name__} - {net.module.__class__.__name__}"
        else:
            net_cls_str = f"{net.__class__.__name__}"

        net = self.get_bare_model(net)
        net_str = str(net)
        net_params = sum(x.numel() for x in net.parameters())

        logger = get_root_logger()
        logger.info("Network: %s, with parameters: %s", net_cls_str, f"{net_params:,d}")
        logger.info(net_str)

    def _set_lr(self, lr_groups_l: list[list[float]]) -> None:
        """Set learning rate for warm-up.

        Args:
            lr_groups_l (list): List for lr_groups, each for an optimizer.
        """
        for optimizer, lr_groups in zip(self.optimizers, lr_groups_l, strict=False):
            for param_group, lr in zip(optimizer.param_groups, lr_groups, strict=False):
                param_group["lr"] = lr

    def _get_init_lr(self) -> list[list[float]]:
        """Get the initial lr, which is set by the scheduler."""
        init_lr_groups_l = []
        for optimizer in self.optimizers:
            init_lr_groups_l.append([v["initial_lr"] for v in optimizer.param_groups])
        return init_lr_groups_l

    def update_learning_rate(self, current_iter: int, warmup_iter: int = -1) -> None:
        """Update learning rate.

        Args:
            current_iter (int): Current iteration.
            warmup_iter (int): Warm-up iter numbers. -1 for no warm-up.
                Default: -1.
        """
        for i, scheduler in enumerate(self.schedulers):
            if not self.optimizers_skipped[i]:
                scheduler.step()
        # set up warm-up learning rate
        if current_iter <= warmup_iter:
            # get initial lr for each group
            init_lr_g_l = self._get_init_lr()
            # modify warming-up learning rates
            # currently only support linearly warm up
            warm_up_lr_l = []
            for init_lr_g in init_lr_g_l:
                warm_up_lr_l.append(
                    [_warmup_lr(v, current_iter, warmup_iter) for v in init_lr_g]
                )
            # set learning rate
            self._set_lr(warm_up_lr_l)

    def get_current_learning_rate(self) -> list[float]:
        return [param_group["lr"] for param_group in self.optimizers[0].param_groups]

    @contextmanager
    def _checkpoint_weights(self) -> Iterator[None]:
        # Schedule-free optimizers expose their inference weights in eval mode.
        try:
            for optimizer in self.optimizers:
                if hasattr(optimizer, "eval"):
                    optimizer.eval()  # pyright: ignore[reportAttributeAccessIssue]
            yield
        finally:
            for optimizer in self.optimizers:
                if hasattr(optimizer, "train"):
                    optimizer.train()  # pyright: ignore[reportAttributeAccessIssue]

    @master_only
    def save_network(
        self,
        net: nn.Module,
        net_label: str,
        save_dir: str,
        current_iter: int,
        param_key: str,
    ) -> None:
        """Save networks.

        Args:
            net (nn.Module | list[nn.Module]): Network(s) to be saved.
            net_label (str): Network label.
            current_iter (int): Current iter number.
            param_key (str | list[str]): The parameter key(s) to save network.
                Default: 'params'.
        """
        current_iter_str = "latest" if current_iter == -1 else str(current_iter)
        assert self.opt.logger is not None

        checkpoint_format = self.opt.logger.save_checkpoint_format
        path = Path(save_dir) / f"{net_label}_{current_iter_str}.{checkpoint_format}"
        with self._checkpoint_weights():
            bare_net = self.get_bare_model(net)
            weights = OrderedDict(
                (
                    key.removeprefix("module."),
                    param.to("cpu", memory_format=torch.contiguous_format),
                )
                for key, param in bare_net.state_dict().items()
                if key.removeprefix("module.") not in ("step", "initted")
            )
            metadata = {
                k: v
                for k, v in getattr(bare_net, "hyperparameters", {}).items()
                if is_json_compatible(v)
            }
            if checkpoint_format == "safetensors":
                header = {"metadata": json.dumps(metadata)} if metadata else None
                _write_checkpoint(
                    path,
                    lambda tmp: save_file(weights, tmp, metadata=header),
                    optional=current_iter == -1,
                )
            else:
                payload = (
                    {"metadata": metadata, param_key: weights} if metadata else weights
                )
                _write_checkpoint(
                    path,
                    lambda tmp: torch.save(payload, tmp),
                    optional=current_iter == -1,
                )

    def _print_different_keys_loading(
        self,
        crt_net: nn.Module,
        load_net: dict[str, Any],
        file_path: str,
        strict: bool = True,
    ) -> bool:
        """Print keys with different name or different size when loading models.

        1. Print keys with different names.
        2. If strict=False, print the same key but with different tensor size.
            It also ignore these keys with different sizes (not load).

        Args:
            crt_net (torch model): Current network.
            load_net (dict): Loaded network.
            strict (bool): Whether strictly loaded. Default: True.
        """
        crt_net = self.get_bare_model(crt_net)
        crt_net_state_dict = crt_net.state_dict()
        crt_net_keys = set(crt_net_state_dict.keys())
        load_net_keys = set(load_net.keys())
        valid = True

        logger = get_root_logger()
        if crt_net_keys != load_net_keys:
            current_minus_loaded = crt_net_keys - load_net_keys
            if len(current_minus_loaded) > 0:
                if strict:
                    valid = False
                logger.warning(
                    "Pretrain network is missing %d keys from current network, up to 10 shown:",
                    len(current_minus_loaded),
                )
                for v in sorted(current_minus_loaded)[:10]:
                    logger.warning("    %s", v)
            loaded_minus_current = load_net_keys - crt_net_keys
            if len(loaded_minus_current) > 0:
                if strict:
                    valid = False
                logger.warning(
                    "Current network is missing %d keys from pretrain network, up to 10 shown:",
                    len(loaded_minus_current),
                )
                for v in sorted(loaded_minus_current)[:10]:
                    logger.warning("    %s", v)

        # check the size for the same keys
        if not strict:
            common_keys = crt_net_keys & load_net_keys
            for k in common_keys:
                if crt_net_state_dict[k].size() != load_net[k].size():
                    logger.warning(
                        "Size different, ignore [bold]%s[/bold]: crt_net: "
                        "%s; load_net: %s",
                        k,
                        crt_net_state_dict[k].shape,
                        load_net[k].shape,
                        extra={"markup": True},
                    )
                    load_net[k + ".ignore"] = load_net.pop(k)

            new_common_keys = crt_net_keys & set(load_net.keys())
            if len(new_common_keys) == 0:
                logger.warning(
                    "Pretrain model %s matched %.2f%% of the keys of the currently training model. Pretrain will have no effect and the model will be trained from scratch.",
                    file_path,
                    0,
                )
            elif len(new_common_keys) == len(crt_net_keys):
                logger.info(
                    "Pretrain model %s matched %.2f%% of the keys of the currently training model. Pretrain is loaded in strict mode.",
                    file_path,
                    100,
                )
            else:
                overlap = len(new_common_keys) / len(crt_net_keys) * 100
                logger.info(
                    "Pretrain model %s matched %.2f%% of the keys of the currently training model.",
                    file_path,
                    overlap,
                )
                if overlap == 0:
                    valid = False  # even with strict false, reject 0% match as likely user error
        return valid

    def _map_state_dict(self, net: nn.Module, load_net: StateDict) -> StateDict:
        """Let the arch convert a checkpoint into its own form (``map_state_dict``)
        before the keys are compared, so the comparison and the load both see the
        converted keys."""
        map_state_dict = getattr(self.get_bare_model(net), "map_state_dict", None)
        if callable(map_state_dict):
            load_net = cast(StateDict, map_state_dict(load_net))
        return load_net

    def load_network(
        self,
        net: nn.Module,
        load_path: str,
        strict: bool = True,
        param_key: str | None = "params",
    ) -> None:
        """Load network.

        Args:
            load_path (str): The path of networks to be loaded.
            net (nn.Module): Network.
            strict (bool): Whether strictly loaded.
            param_key (str): The parameter key of loaded network. If set to
                None, use the root 'path'.
                Default: 'params'.
        """
        logger = get_root_logger()

        # TODO refactor, messy hack to support the different ESRGAN versions
        if isinstance(net, ESRGAN):
            load_net_wrapper = self.model_loader.load_from_file(load_path)
            load_net = self._map_state_dict(net, load_net_wrapper.model.state_dict())
            valid = self._print_different_keys_loading(net, load_net, load_path, strict)

            if not valid:
                raise ValueError(
                    f"Unable to load pretrain network due to mismatched state dict keys (see above for missing keys): {load_path}"
                )

            net.load_state_dict(load_net, strict=strict)
            logger.info(
                "Loading %s model from %s, with spandrel.",
                net.__class__.__name__,
                clickable_file_path(Path(load_path).absolute().parent, load_path),
            )
        else:
            net = self.get_bare_model(net)
            if load_path.endswith(".safetensors"):
                # not to "cuda", which safetensors takes as GPU 0 on every rank
                load_net: StateDict = load_file(load_path)
            elif load_path.endswith(".pth"):
                load_net = torch.load(
                    load_path,
                    map_location="cpu",
                    weights_only=True,
                )
            else:
                raise ValueError(f"Unsupported model: {load_path}")

            if param_key is not None:
                if param_key in load_net:
                    load_net = self.remove_common_prefix(load_net[param_key])
                if param_key not in load_net:
                    load_net, new_param_key = self.canonicalize_state_dict(load_net)
                    logger.info(
                        "Loading: %s does not exist, using %s.",
                        param_key,
                        new_param_key,
                    )
                    param_key = new_param_key
            else:
                load_net, param_key = self.canonicalize_state_dict(load_net)

            logger.info(
                "Loading %s model from %s, with param key: [bold]%s[/bold].",
                net.__class__.__name__,
                clickable_file_path(Path(load_path).absolute().parent, load_path),
                param_key,
                extra={"markup": True},
            )

            load_net = self._map_state_dict(net, load_net)
            valid = self._print_different_keys_loading(net, load_net, load_path, strict)

            if not valid:
                raise ValueError(
                    f"Unable to load pretrain network due to mismatched state dict keys (see above for missing keys): {load_path}"
                )

            net.load_state_dict(load_net, strict=strict)

    # https://github.com/chaiNNer-org/spandrel/blob/ebf11bab4bc3fabccc80fcc377eaabb8cecbf8cd/libs/spandrel/spandrel/__helpers/canonicalize.py#L14
    def canonicalize_state_dict(
        self, state_dict: StateDict
    ) -> tuple[StateDict, str | None]:
        """
        Canonicalize a state dict.

        This function is used to canonicalize a state dict, so that it can be
        used for architecture detection and loading.

        This function is not intended to be used in production code.
        """

        used_unwrap_key = None

        # the real state dict might be inside a dict with a known key
        unwrap_keys = [
            "model_state_dict",
            "state_dict",
            "params_ema",
            "params-ema",
            "params",
            "model",
            "net",
        ]
        for unwrap_key in unwrap_keys:
            if unwrap_key in state_dict and isinstance(state_dict[unwrap_key], dict):
                state_dict = state_dict[unwrap_key]
                used_unwrap_key = unwrap_key
                break

        # unwrap single key
        if len(state_dict) == 1:
            single = next(iter(state_dict.values()))
            if isinstance(single, dict):
                state_dict = single

        # remove known common prefixes
        state_dict = self.remove_common_prefix(state_dict, ["module.", "netG."])

        return state_dict, used_unwrap_key

    def remove_common_prefix(
        self, state_dict: StateDict, prefixes: Sequence[str] = ("module.", "netG.")
    ) -> StateDict:
        if len(state_dict) > 0:
            for prefix in prefixes:
                if all(i.startswith(prefix) for i in state_dict):
                    state_dict = {k[len(prefix) :]: v for k, v in state_dict.items()}
        return state_dict

    def load_network_spandrel(
        self, net: nn.Module, load_path: str, strict: bool = True
    ) -> None:
        logger = get_root_logger()
        load_net = self.model_loader.load_from_file(load_path)
        net.load_state_dict(load_net.model.state_dict(), strict=strict)
        logger.info(
            "Loading %s model from %s, with spandrel.",
            net.__class__.__name__,
            load_path,
        )

    @master_only
    def save_training_state(
        self,
        epoch: int,
        current_iter: int,
    ) -> None:
        """Save training states during training, which will be used for
        resuming.

        Args:
            epoch (int): Current epoch.
            current_iter (int): Current iteration.
        """
        assert self.opt.path.training_states is not None

        if current_iter != -1:
            state: TrainingState = {
                "epoch": epoch,
                "iter": current_iter,
                "samples_in_epoch": self.samples_in_epoch,
                "optimizers": [],
                "schedulers": [],
            }

            if self.use_amp:
                if self.scaler_d is not None:
                    state["scaler_d"] = self.scaler_d.state_dict()
                if self.scaler_g is not None:
                    state["scaler_g"] = self.scaler_g.state_dict()
                if self.scaler_ae is not None:
                    state["scaler_ae"] = self.scaler_ae.state_dict()

            with self._checkpoint_weights():
                state["optimizers"] = [o.state_dict() for o in self.optimizers]
                state["schedulers"] = [s.state_dict() for s in self.schedulers]
                state["scheduler_types"] = [type(s).__name__ for s in self.schedulers]
                if self.net_g_ema is not None:
                    state["ema_step"] = self.net_g_ema.step
                elif self.net_ae_ema is not None:
                    state["ema_step"] = self.net_ae_ema.step
                best_metric_results = self._best_metric_results_state()
                if best_metric_results:
                    state["best_metric_results"] = best_metric_results
                path = Path(self.opt.path.training_states) / f"{current_iter}.state"
                _write_checkpoint(path, lambda tmp: torch.save(state, tmp))

    def _best_metric_results_state(self) -> dict[str, dict[str, dict[str, Any]]]:
        """The best metric table to save, as plain Python values.

        Datasets not validated since a resume still have their entries only in
        ``_resumed_best_metric_results``; those are carried over unchanged, so a
        save before the next validation (or a Ctrl+C) doesn't lose them.

        This also carries forward, in every save, datasets (and metrics) that are no
        longer validated at all, such as one that was renamed or removed from the
        config. That's on purpose: the table stays small, and a dataset that comes
        back under its old name, with the same metrics and images, keeps its bests.
        """
        state = {
            dataset: dict(record)
            for dataset, record in self._resumed_best_metric_results.items()
            if dataset not in self.best_metric_results
        }
        for dataset, record in self.best_metric_results.items():
            state[dataset] = {
                metric: {
                    "better": entry["better"],
                    "options": entry["options"],
                    "dataset": entry["dataset"],
                    "val": float(entry["val"]),
                    "iter": int(entry["iter"]),
                }
                for metric, entry in record.items()
            }
        return state

    def resume_training(self, resume_state: TrainingState) -> None:
        """Reload the optimizers and schedulers for resumed training.

        Args:
            resume_state (dict): Resume state.
        """
        assert self.opt.train is not None
        resume_optimizers = resume_state["optimizers"]
        resume_schedulers = resume_state["schedulers"]

        assert len(resume_optimizers) == len(self.optimizers), (
            "Wrong lengths of optimizers"
        )
        assert len(resume_schedulers) == len(self.schedulers), (
            "Wrong lengths of schedulers"
        )

        # What the config gives, before the saved state replaces it.
        config_groups = [
            [{k: g[k] for k in _SCHEDULER_GROUP_KEYS if k in g} for g in o.param_groups]
            for o in self.optimizers
        ]
        config_settings = [_scheduler_settings(s.state_dict()) for s in self.schedulers]

        for i, o in enumerate(resume_optimizers):
            optimizer = self.optimizers[i]
            fused = [g.get("fused") for g in optimizer.param_groups]
            capturable = [g.get("capturable") for g in optimizer.param_groups]
            optimizer.load_state_dict(o)
            # load_state_dict restores capturable too, which use_cuda_graph needs on
            for group, was_capturable in zip(
                optimizer.param_groups, capturable, strict=True
            ):
                if was_capturable:
                    group["capturable"] = True
            # A state saved by a non-fused optimizer would switch fused off again,
            # since load_state_dict restores the saved group settings.
            for group, was_fused in zip(optimizer.param_groups, fused, strict=True):
                if was_fused and not group.get("fused"):
                    group["fused"] = True
                    group["foreach"] = None
                    for p in group["params"]:
                        state = optimizer.state.get(p)
                        if state is not None and "step" in state:
                            state["step"] = state["step"].to(
                                device=p.device, dtype=torch.float32
                            )
            if hasattr(optimizer, "train"):
                optimizer.train()  # pyright: ignore[reportAttributeAccessIssue]

        current_iter = resume_state["iter"]
        # Older states don't record the scheduler types.
        saved_types = resume_state.get("scheduler_types")
        for i, s in enumerate(resume_schedulers):
            self._resume_scheduler(
                i,
                s,
                saved_types[i] if saved_types else None,
                config_settings[i],
                config_groups[i],
                current_iter,
            )
        if not self.schedulers:
            self._resume_constant_lr(config_groups)

        # Only a loss-scaling (fp16) scaler carries state worth restoring. The others
        # stay at scale 1, and states saved from a disabled scaler are empty.
        if self.use_loss_scaling:
            for scaler, state in (
                (self.scaler_g, resume_state.get("scaler_g")),
                (self.scaler_d, resume_state.get("scaler_d")),
                (self.scaler_ae, resume_state.get("scaler_ae")),
            ):
                if scaler is not None and state:
                    scaler.load_state_dict(state)

        self._resumed_best_metric_results = resume_state.get("best_metric_results", {})
        self.best_metric_results = {}

        if "ema_step" in resume_state:
            if self.net_g_ema is not None:
                self.net_g_ema.register_buffer("step", resume_state["ema_step"])
                self.net_g_ema.register_buffer("initted", torch.tensor(True))

            elif self.net_ae_ema is not None:
                self.net_ae_ema.register_buffer("step", resume_state["ema_step"])
                self.net_ae_ema.register_buffer("initted", torch.tensor(True))

    def _resume_scheduler(
        self,
        i: int,
        saved: dict[str, Any],
        saved_type: str | None,
        config_settings: dict[str, Any],
        config_groups: list[dict[str, Any]],
        current_iter: int,
    ) -> None:
        """Restore scheduler ``i`` (of optimizer ``i``) from its saved state, keeping
        the settings from the config.

        Unchanged settings load the saved state as is. Changed ones rebuild the
        state by replaying the configured schedule up to the saved step, so the
        learning rate is the one the new schedule gives at this iteration. Only
        settings in both the saved state and the new scheduler are compared, so a
        torch version that adds or removes a state_dict key isn't a change.
        """
        assert self.opt.train is not None
        scheduler = self.schedulers[i]
        optimizer = self.optimizers[i]
        warmup_iter = self.opt.train.warmup_iter
        logger = get_root_logger()
        which = f" (optimizer {i + 1})" if len(self.schedulers) > 1 else ""
        name = scheduler.__class__.__name__ + which

        type_changed = saved_type is not None and saved_type != type(scheduler).__name__
        saved_settings = _scheduler_settings(saved)
        changed = [
            (key, saved_settings[key], config_settings[key])
            for key in saved_settings
            if key in config_settings and saved_settings[key] != config_settings[key]
        ]
        saved_lrs = [g["lr"] for g in optimizer.param_groups]
        steps = saved["last_epoch"]

        # LambdaLR (WarmupStableDecayLR) doesn't save its lambdas' settings, but
        # its learning rate depends only on the step, so compare that instead.
        lambda_changed = (
            not changed
            and not type_changed
            and isinstance(scheduler, LambdaLR)
            and steps > warmup_iter
            and saved_lrs
            != [
                base_lr * lmbda(steps)
                for lmbda, base_lr in zip(
                    scheduler.lr_lambdas, saved["base_lrs"], strict=True
                )
            ]
        )

        if not changed and not lambda_changed and not type_changed:
            scheduler.load_state_dict(saved)
            return

        if type_changed:
            logger.warning(
                "Scheduler%s changed from %s to %s.",
                which,
                saved_type,
                scheduler.__class__.__name__,
            )
        kneelr_opts = (
            self.opt.train.scheduler or {} if isinstance(scheduler, KneeLR) else None
        )
        for key, old, new in changed:
            if kneelr_opts is not None and key not in kneelr_opts:
                if key in _KNEELR_DERIVED:
                    # follows from total_steps and explore_ratio, whose changes are logged
                    continue
                if key in _KNEELR_SOURCES:
                    logger.warning(
                        "%s: %s changed from %s to %s, and KneeLR takes %s from it.",
                        name,
                        _KNEELR_SOURCES[key],
                        _format_setting(old),
                        _format_setting(new),
                        key,
                    )
                    continue
            logger.warning(
                "%s setting %s changed from %s to %s.",
                name,
                key,
                _format_setting(old),
                _format_setting(new),
            )
        if lambda_changed:
            logger.warning(
                "%s settings changed: the configured schedule gives a different "
                "learning rate at iter %d than the saved one.",
                name,
                current_iter,
            )

        # Start from the state the scheduler was created in, then run the iterations
        # the way update_learning_rate does: warmup follows the iteration, while the
        # scheduler only steps when its optimizer did. adaptive_d can skip D steps,
        # and the saved state doesn't record which ones, so the skipped steps are
        # taken to be the first ones.
        for group, config_group in zip(
            optimizer.param_groups, config_groups, strict=True
        ):
            group.update(config_group)
        skipped = current_iter - steps
        with warnings.catch_warnings():
            # the optimizer hasn't stepped since it was loaded
            warnings.filterwarnings(
                "ignore", message=r"Detected call of `lr_scheduler\.step\(\)`"
            )
            for it in range(1, current_iter + 1):
                if it > skipped:
                    scheduler.step()
                if it <= warmup_iter:
                    for group in optimizer.param_groups:
                        group["lr"] = _warmup_lr(group["initial_lr"], it, warmup_iter)

        logger.warning(
            "%s learning rate at iter %d is now %s (was %s).",
            name,
            current_iter,
            _format_lrs([g["lr"] for g in optimizer.param_groups]),
            _format_lrs(saved_lrs),
        )

    def _resume_constant_lr(self, config_groups: list[list[dict[str, Any]]]) -> None:
        """Without a scheduler, the learning rate is the one in the config."""
        logger = get_root_logger()
        for i, optimizer in enumerate(self.optimizers):
            saved_lrs = [g["lr"] for g in optimizer.param_groups]
            config_lrs = [g["lr"] for g in config_groups[i]]
            if saved_lrs != config_lrs:
                for group, lr in zip(optimizer.param_groups, config_lrs, strict=True):
                    group["lr"] = lr
                logger.warning(
                    "%s (optimizer %d) learning rate changed from %s to %s.",
                    optimizer.__class__.__name__,
                    i + 1,
                    _format_lrs(saved_lrs),
                    _format_lrs(config_lrs),
                )

    def setup_batchaug(self) -> None:
        assert self.opt.train is not None
        logger = get_root_logger()
        if self.opt.train.line_prob > 0:
            self.thin_lines = ThinLines(
                self.opt.train.line_prob, self.opt.scale, self.opt.train.line_flat_prob
            )
        if self.opt.train.lq_chroma_prob > 0:
            self.lq_chroma = ChromaSubsample(self.opt.train.lq_chroma_prob).to(
                self.device
            )
        if self.opt.train.lq_noise_prob > 0:
            self.lq_noise = ColorNoise(
                self.opt.train.lq_noise_prob,
                self.opt.train.lq_noise_sigma,
                self.opt.train.lq_noise_min_chroma,
            ).to(self.device)
        if self.opt.train.lq_halftone_prob > 0:
            self.lq_halftone = RandomHalftone(
                self.opt.train.lq_halftone_prob, self.opt.scale
            ).to(self.device)
        if self.opt.train.line_halftone_profile is not None:
            self.photoshop_halftone = PhotoshopHalftone(
                self.opt.train.line_halftone_profile, self.device
            )
        if self.opt.train.use_moa:
            self.batch_augment = BatchAugment(self.opt.scale, self.opt.train)
            logger.info(
                "Mixture of augmentations (MoA) enabled with augs: %s and probs: %s",
                self.batch_augment.moa_augs,
                self.batch_augment.moa_probs,
            )
            if self.batch_augment.debug:
                logger.info(
                    "MoA debugging enabled. Augmented tiles will be saved to: %s",
                    MOA_DEBUG_PATH,
                )
