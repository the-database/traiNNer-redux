"""The training loop behind train.py."""

import argparse
import datetime as dt
import logging
import math
import os
import signal
import time
from collections.abc import Generator, Iterable
from contextlib import closing, nullcontext
from os import path as osp
from types import FrameType
from typing import Any

import torch
from rich.traceback import install
from torch.distributed import destroy_process_group
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter

from traiNNer.archs.rvsr_arch import RVSR_TYPES, rvsr_lookahead
from traiNNer.data import build_dataloader, build_dataset
from traiNNer.data.data_sampler import EnlargedSampler
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.data.prefetch_dataloader import CPUPrefetcher, CUDAPrefetcher
from traiNNer.data.stateful_video_sampler import (
    StatefulVideoBatchSampler,
)
from traiNNer.metrics.net_cache import metric_net_cache
from traiNNer.models import build_model
from traiNNer.utils import (
    MessageLogger,
    check_resume,
    get_env_info,
    get_root_logger,
    get_time_str,
    init_tb_logger,
    init_wandb_logger,
    make_exp_dirs,
    mkdir_and_rename,
    scandir,
)
from traiNNer.utils.config import Config
from traiNNer.utils.config_lint import lint_training_config
from traiNNer.utils.data_wait import DataWaitMeter, describe_loader, disk_crop
from traiNNer.utils.dist_util import any_rank
from traiNNer.utils.logger import clickable_file_path
from traiNNer.utils.misc import (
    free_space_gb_str,
    loss_type_to_label,
    prune_resume_points,
    set_random_seed,
)
from traiNNer.utils.options import (
    copy_opt_file,
    create_config_from_args,
    derive_train_patch_size,
    diff_user_vs_template,
    format_patch_size,
)
from traiNNer.utils.redux_options import ReduxOptions
from traiNNer.utils.rng import RNG
from traiNNer.utils.types import DataFeed, TrainingState
from traiNNer.utils.win_qos import disable_power_throttling


def init_tb_loggers(opt: ReduxOptions) -> SummaryWriter | None:
    # initialize wandb logger before tensorboard logger to allow proper sync
    assert opt.logger is not None
    assert opt.root_path is not None

    if (opt.logger.wandb is not None) and (opt.logger.wandb.project is not None):
        assert opt.logger.use_tb_logger, "should turn on tensorboard when using wandb"
        init_wandb_logger(opt)
    tb_logger = None
    if opt.logger.use_tb_logger:
        tb_logger = init_tb_logger(
            log_dir=osp.join(opt.root_path, "tb_logger", opt.name)
        )
    return tb_logger


def create_train_val_dataloader(
    opt: ReduxOptions,
    args: argparse.Namespace,
    val_enabled: bool,
    logger: logging.Logger,
) -> tuple[DataLoader | None, EnlargedSampler | None, list[DataLoader], int, int]:
    assert isinstance(opt.num_gpu, int)
    assert opt.world_size is not None
    assert opt.dist is not None

    # create train and val dataloaders
    train_loader, train_sampler, val_loaders, total_epochs, total_iters = (
        None,
        None,
        [],
        0,
        0,
    )
    for phase, dataset_opt in opt.datasets.items():
        if phase == "train":
            assert opt.train is not None
            assert dataset_opt.batch_size_per_gpu is not None

            derive_train_patch_size(dataset_opt, opt.scale, opt.high_order_degradation)

            train_set = build_dataset(dataset_opt)
            if not len(train_set):
                raise ValueError("The training dataset is empty.")
            dataset_enlarge_ratio = dataset_opt.dataset_enlarge_ratio
            if dataset_enlarge_ratio == "auto":
                dataset_enlarge_ratio = max(
                    2000 * dataset_opt.batch_size_per_gpu // len(train_set), 1
                )
            use_stateful_video = (
                opt.network_g is not None
                and str(opt.network_g.get("type", "")).lower() in RVSR_TYPES
                and isinstance(train_set, PairedVideoDataset)
            )
            if use_stateful_video:
                assert dataset_opt.batch_size_per_gpu is not None
                eff_bs = (
                    dataset_opt.batch_size_per_gpu
                    if opt.dist
                    else dataset_opt.batch_size_per_gpu * max(opt.num_gpu, 1)
                )
                window_len = max(dataset_opt.temporal_window, 2)
                stateful_sampler = StatefulVideoBatchSampler(
                    scenes=train_set.frames,
                    batch_size=eff_bs,
                    window_len=window_len,
                    accum_iters=dataset_opt.accum_iter,
                    num_replicas=opt.world_size,
                    rank=opt.rank,
                    reset_prob=dataset_opt.recurrent_reset_prob,
                    cut_prob=dataset_opt.recurrent_cut_prob,
                    held_skip_prob=dataset_opt.recurrent_held_skip_prob,
                    long_span_prob=dataset_opt.recurrent_long_span_prob,
                    held_tile_thresh=dataset_opt.recurrent_held_tile_thresh,
                    held_fade_thresh=dataset_opt.recurrent_held_fade_thresh,
                    held_max_run=dataset_opt.recurrent_held_max_run,
                    batches_per_epoch=max(
                        len(train_set)
                        * dataset_enlarge_ratio
                        // max(eff_bs * opt.world_size, 1),
                        1,
                    ),
                    seed=opt.manual_seed or 0,
                    held_proxy_scale=opt.scale
                    if dataset_opt.recurrent_lq_degradation == "dvd"
                    else None,
                    lookahead=rvsr_lookahead(opt.network_g),
                )
                train_sampler = stateful_sampler  # type: ignore[assignment]
                train_loader = build_dataloader(
                    train_set,
                    dataset_opt,
                    num_gpu=opt.num_gpu,
                    dist=opt.dist,
                    batch_sampler=stateful_sampler,
                    seed=opt.manual_seed,
                )
                effective_batch_size = eff_bs
            else:
                train_sampler = EnlargedSampler(
                    train_set, opt.world_size, opt.rank, dataset_enlarge_ratio
                )
                train_loader = build_dataloader(
                    train_set,
                    dataset_opt,
                    num_gpu=opt.num_gpu,
                    dist=opt.dist,
                    sampler=train_sampler,
                    seed=opt.manual_seed,
                )
                assert train_loader.batch_size is not None
                effective_batch_size = train_loader.batch_size

            batches_per_epoch = len(train_loader)
            if batches_per_epoch == 0:
                raise ValueError("Training needs at least one full batch per rank.")
            if dataset_opt.accum_iter < 1:
                raise ValueError("accum_iter must be positive.")
            opt.switch_iter_per_epoch = len(train_set) // (
                effective_batch_size * dataset_opt.accum_iter * opt.world_size
            )
            total_iters = int(opt.train.total_iter)
            total_epochs = math.ceil(
                total_iters * dataset_opt.accum_iter / batches_per_epoch
            )
            assert dataset_opt.gt_size is not None, "gt_size is required for train set"
            logger.info(
                "Training statistics for [b]%s[/b]:\n"
                "\t%-30s %9s\t%-30s %9s\n"
                "\t%-30s %9s\t%-30s %9s\n"
                "\t%-30s %9s\t%-30s %9s\n"
                "\t%-30s %9s\t%-30s %9s\n"
                "\t%-30s %9s\t%-30s %9s",
                opt.name,
                f"Number of train {train_set.label}:",
                f"{len(train_set):,}",
                "Dataset enlarge ratio:",
                f"{dataset_enlarge_ratio:,}",
                "Batch size per gpu:",
                f"{dataset_opt.batch_size_per_gpu:,}",
                "Accumulate iterations:",
                f"{dataset_opt.accum_iter:,}",
                "HR crop size:",
                format_patch_size(dataset_opt.gt_size),
                "LR crop size:",
                format_patch_size(dataset_opt.lq_size),
                "World size (gpu number):",
                f"{opt.world_size:,}",
                "Microbatches per epoch:",
                f"{batches_per_epoch:,}",
                "Total epochs:",
                f"{total_epochs:,}",
                "Total iters:",
                f"{total_iters:,}",
            )
            if len(train_set) < 100:
                logger.warning(
                    "Number of training %s is low: %d, training quality may be impacted. Please use more training %s for best training results.",
                    train_set.label,
                    len(train_set),
                    train_set.label,
                )
            for warning in lint_training_config(opt, total_iters):
                logger.warning(warning, extra={"markup": False})
        elif phase.split("_")[0] == "val":
            if val_enabled:
                val_set = build_dataset(dataset_opt)
                val_loader = build_dataloader(
                    val_set,
                    dataset_opt,
                    num_gpu=opt.num_gpu,
                    dist=opt.dist,
                    sampler=None,
                    seed=opt.manual_seed,
                )
                logger.info(
                    "Number of val images/folders in %s: %d",
                    dataset_opt.name,
                    len(val_set),
                )
                val_loaders.append(val_loader)
            else:
                logger.info(
                    "Validation is disabled, skip building val dataset %s.",
                    dataset_opt.name,
                )
        else:
            raise ValueError(f"Dataset phase {phase} is not recognized.")

    return train_loader, train_sampler, val_loaders, total_epochs, total_iters


def training_batches(
    loader: Iterable[DataFeed],
    sampler: EnlargedSampler,
    batch_size: int,
    epoch: int,
    samples_in_epoch: int,
) -> Generator[tuple[int, int, DataFeed], None, None]:
    """Stream sampler epochs, resuming before decoding the next unconsumed image."""
    if samples_in_epoch + batch_size > sampler.num_samples:
        epoch += 1
        samples_in_epoch = 0
    while True:
        sampler.set_epoch(epoch, start_index=samples_in_epoch)
        for batch in loader:
            samples_in_epoch += batch_size
            yield epoch, samples_in_epoch, batch
        epoch += 1
        samples_in_epoch = 0


def out_of_memory_message(
    opt: ReduxOptions, device: torch.device, completed: int, doing: str | None
) -> str:
    """What ran out of GPU memory, how much PyTorch had allocated, and the options
    that lower it. completed is the last completed update and doing what ran
    outside an update, as in train_pipeline. GB is 1024**3 bytes, as in the log
    line's peak VRAM."""
    if doing is None:
        where = f"in update {completed + 1}"
    elif doing in ("validation", "final validation"):
        where = f"during the {doing} at update {completed}"
    else:
        where = (
            f"while {'saving' if doing == 'save' else doing} after update {completed}"
        )
    if opt.dist:
        where += f" on rank {opt.rank}"
    message = f"Out of GPU memory {where}."
    if device.type == "cuda":
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        peak = torch.cuda.max_memory_allocated(index) / 1024**3
        message += (
            f" PyTorch had allocated up to {peak:.2f} GB on GPU {index}, "
            f"{props.name} ({props.total_memory / 1024**3:.2f} GB in total, shared "
            "with any other program using it), when the next allocation failed."
        )
    if doing is None:
        train = opt.datasets["train"]
        lower = [
            (
                f"lower batch_size_per_gpu (now {train.batch_size_per_gpu}) and raise "
                f"accum_iter (now {train.accum_iter}) to keep the same effective batch "
                "(batch_size_per_gpu x accum_iter)"
            ),
            f"lower lq_size (now {format_patch_size(train.lq_size)})",
        ]
        if not opt.use_amp:
            lower.append("turn on use_amp")
        if opt.use_cuda_graph is not False:
            lower.append(f"set use_cuda_graph to false (now {opt.use_cuda_graph})")
        lower.extend(_lighter_losses_hint(opt))
        message += f" To fit: {'; '.join(lower)}."
    elif doing in ("validation", "final validation"):
        assert opt.val is not None
        tiles = (
            f"Lower tile_size under val (now {opt.val.tile_size})"
            if opt.val.tile_size > 0
            else "Set tile_size under val"
        )
        message += (
            f" {tiles} to validate in tiles (SR models only), or use smaller "
            "validation images."
        )
    return message


def _lighter_losses_hint(opt: ReduxOptions) -> list[str]:
    """The discriminator and feature losses to lighten, and aux_crop_size where it
    would crop them: on an SR model that has a GAN or feature loss and doesn't
    crop yet (setup_aux_crop turns it off otherwise, and the autoencoder model
    rejects it)."""
    from traiNNer.models.sr_model import AUX_CROP_LOSSES

    feature_types = {cls.__name__.lower() for cls in AUX_CROP_LOSSES}
    losses = [
        loss
        for loss in (opt.train.losses if opt.train is not None else None) or []
        if float(loss.get("loss_weight", 0)) != 0
    ]
    gan = opt.network_d is not None and any(
        loss_type_to_label(loss["type"]) == "l_g_gan" for loss in losses
    )
    feature = any(loss["type"].lower() in feature_types for loss in losses)
    if not gan and not feature:
        return []
    if gan and feature:
        hint = "use a lighter discriminator or feature losses"
    elif gan:
        hint = "use a lighter discriminator"
    else:
        hint = "use lighter feature losses"
    is_sr = opt.network_g is not None
    if is_sr and opt.train is not None and opt.train.aux_crop_size == 0:
        hint += ", or set aux_crop_size under train"
    return [hint]


def load_resume_state(opt: ReduxOptions) -> Any | None:
    resume_state_path = None
    if opt.auto_resume:
        # the same folder the run saves its states in, not one relative to the cwd
        state_path = opt.path.training_states
        assert state_path is not None
        if osp.isdir(state_path):
            states = list(
                scandir(state_path, suffix="state", recursive=False, full_path=False)
            )
            if len(states) != 0:
                states = [
                    [int(x) for x in v.split(".state")[0].split("_")] for v in states
                ]

                resume_state_path = osp.join(
                    state_path, f"{'_'.join([str(x) for x in max(states)])}.state"
                )
                opt.path.resume_state = resume_state_path
    elif opt.path.resume_state:
        resume_state_path = opt.path.resume_state

    if resume_state_path is None:
        resume_state: TrainingState | None = None
    else:
        resume_state = torch.load(
            resume_state_path,
            map_location="cpu",
            weights_only=True,
        )
        assert resume_state is not None

        check_resume(
            opt,
            resume_state["iter"],
        )
    return resume_state


def train_pipeline(root_path: str) -> None:
    disable_power_throttling()
    install()

    # train.py --new creates a config and exits; it doesn't need a GPU
    if create_config_from_args(root_path):
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Please ensure that you have a GPU with CUDA support "
            "and that you have installed the correct CUDA-enabled version of PyTorch. "
            "You can check the installation guide at https://pytorch.org/get-started/locally/"
        )

    # parse options, set distributed setting, set random seed
    opt, args = Config.load_config_from_file(root_path, is_train=True)
    opt.root_path = root_path

    assert opt.train is not None
    assert opt.logger is not None
    keep_resume_freq = opt.logger.keep_resume_freq
    assert opt.manual_seed is not None
    assert opt.rank is not None
    assert opt.path.experiments_root is not None
    assert opt.path.log is not None

    torch.cuda.set_per_process_memory_fraction(fraction=1.0)

    if opt.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)

    if opt.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        torch.backends.cudnn.benchmark = True
    assert opt.manual_seed is not None
    set_random_seed(opt.manual_seed + opt.rank)
    # each rank draws its own on-the-fly degradations
    RNG.reseed([opt.manual_seed, opt.rank])

    # load resume states if necessary
    resume_state = load_resume_state(opt)
    make_exp_dirs(opt, resume_state is not None)
    # mkdir for experiments and logger
    if resume_state is None and opt.logger.use_tb_logger and opt.rank == 0:
        mkdir_and_rename(osp.join(opt.root_path, "tb_logger", opt.name))

    # copy the yml file to the experiment root
    copy_opt_file(args.opt, opt.path.experiments_root)

    # WARNING: should not use get_root_logger in the above codes, including the called functions
    # Otherwise the logger will not be properly initialized
    log_file = osp.join(opt.path.log, f"train_{opt.name}_{get_time_str()}.log")
    logger = get_root_logger(logger_name="traiNNer", log_file=log_file)
    logger.info(get_env_info())
    logger.debug(opt.contents)
    opt.contents = None
    diff, template_name = diff_user_vs_template(args.opt)
    if diff and template_name:
        logger.info("Diff with default config (%s):\n%s", template_name, diff)

    if opt.deterministic:
        logger.info(
            "Training in deterministic mode with manual_seed=%d. Deterministic mode has reduced training speed.",
            opt.manual_seed,
        )
    else:
        logger.info(
            "Training with manual_seed=%d.",
            opt.manual_seed,
        )

    # initialize wandb and tb loggers
    tb_logger = init_tb_loggers(opt)

    # create train and validation dataloaders
    val_enabled = False
    if opt.val:
        val_enabled = opt.val.val_enabled

    train_loader, train_sampler, val_loaders, _, total_iters = (
        create_train_val_dataloader(opt, args, val_enabled, logger)
    )

    if train_loader is None or train_sampler is None:
        raise ValueError(
            "Failed to initialize training dataloader. Make sure train dataset is defined in datasets."
        )

    if opt.fast_matmul:
        torch.backends.cuda.matmul.fp32_precision = "tf32"

    # create model
    model = build_model(opt)
    if model.with_metrics and not any(
        isinstance(
            val_loader.dataset,
            (PairedImageDataset | PairedVideoDataset),
        )
        for val_loader in val_loaders
    ):
        raise ValueError(
            "Validation metrics are enabled, at least one validation dataset must have type PairedImageDataset or PairedVideoDataset."
        )

    if torch.is_anomaly_enabled():
        logger.warning(
            "!!!! Anomaly checking is enabled. This slows down training and should be used for testing only !!!!"
        )

    if resume_state:  # resume training
        model.resume_training(resume_state)  # handle optimizers and schedulers
        logger.info(
            "Resuming training from epoch: %d, iter: %d.",
            resume_state["epoch"],
            resume_state["iter"],
        )
        start_epoch = resume_state["epoch"]
        current_iter = resume_state["iter"]

        model.samples_in_epoch = resume_state.get("samples_in_epoch", 0)
        del resume_state
    else:
        start_epoch = 0
        current_iter = 0

    train_dataset_opt = opt.datasets["train"]
    msg_logger = MessageLogger(
        opt,
        current_iter,
        tb_logger,
        loader_setup=describe_loader(
            train_loader.dataset,
            disk_crop(train_loader.dataset, train_dataset_opt.gt_size),
            train_dataset_opt.num_worker_per_gpu,
            # RealESRGANPairedDataset isn't included: its inner PairedImageDataset
            # uses the cache, but each sample also reads the GT again through its
            # uncached RealESRGANDataset, so the cache can't remove the decoding
            train_dataset_opt.decoded_cache_mib
            if isinstance(train_loader.dataset, PairedImageDataset)
            else None,
        ),
    )
    data_wait = DataWaitMeter()
    # Saves and validation, timed apart and left out of the logged rate
    saving = DataWaitMeter()
    validating = DataWaitMeter()
    train_opt = opt.datasets["train"]
    if train_opt.prefetch_mode == "cuda":
        if not train_opt.pin_memory:
            raise ValueError("Please set pin_memory=True for CUDAPrefetcher.")
        prefetcher = CUDAPrefetcher(train_loader, opt)
    elif train_opt.prefetch_mode in (None, "cpu"):
        prefetcher = CPUPrefetcher(train_loader)
    else:
        raise ValueError(f"Unknown training prefetch mode: {train_opt.prefetch_mode}")

    if val_loaders and (
        opt.val is None or not opt.val.val_freq or opt.val.val_freq < 1
    ):
        raise ValueError("Enabled validation needs a positive val_freq.")
    train_batch_size = (
        train_loader.batch_size
        if train_loader.batch_size is not None
        else getattr(train_sampler, "batch_size", None)
    )
    assert train_batch_size is not None
    assert opt.world_size is not None
    assert model.opt.path.models is not None
    batches = training_batches(
        prefetcher,
        train_sampler,
        train_batch_size,
        start_epoch,
        model.samples_in_epoch,
    )
    samples_per_update = train_batch_size * model.accum_iters * opt.world_size
    start_time = time.monotonic()
    epoch = start_epoch
    last_saved = current_iter
    last_validated = None
    can_recover = False
    stop_requested = False
    interrupted = False

    # what runs outside an optimizer update, for the Ctrl+C message and the
    # out-of-memory message (left set when that step raises): "save" or
    # "validation" during training; after it, "stopping" once a Ctrl+C ended the
    # loop, otherwise "finishing" or "final validation"
    doing: str | None = None

    def request_stop(signum: int, frame: FrameType | None) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            if doing == "final validation":
                logger.info(
                    "Finishing the final validation, then saving its best metrics."
                )
            elif doing == "stopping":
                logger.info("Training is already stopping.")
            elif doing == "finishing":
                logger.info(
                    "Training is already finishing; its last saves and validation "
                    "will complete."
                )
            elif doing == "validation" and (
                not opt.dist or current_iter == total_iters
            ):
                logger.info(
                    "Finishing the current validation, then saving and stopping."
                )
            elif doing == "save" and not opt.dist:
                logger.info("Finishing the current save, then stopping.")
            elif opt.dist:
                logger.info("Stopping together at the next log or checkpoint boundary.")
            else:
                logger.info("Finishing the current optimizer update before saving.")

    def save(step: int, state_only: bool = False) -> None:
        try:
            if state_only:
                model.save_training_state(epoch, step)
            else:
                model.save(epoch if step != -1 else -1, step)
        except Exception:
            if opt.dist:
                any_rank(True)
            raise
        if opt.dist and any_rank(False):
            raise RuntimeError(
                f"A checkpoint write failed on another rank at update {step}."
            )
        if not state_only and step != -1 and keep_resume_freq is not None:
            assert opt.path.training_states is not None
            assert opt.path.resume_models is not None
            prune_resume_points(
                opt.path.training_states,
                opt.path.resume_models,
                step,
                keep_resume_freq,
            )

    def validate(step: int, what: str = "validation") -> None:
        nonlocal doing
        if opt.val is not None:
            # not restored when the validation raises: the failure handler
            # below reads it
            before, doing = doing, what
            # one metric network build per validation pass, shared by all val
            # datasets
            with metric_net_cache():
                for val_loader in val_loaders:
                    model.validation(
                        val_loader,
                        step,
                        tb_logger,
                        opt.val.save_img,
                        len(val_loaders) > 1,
                    )
            doing = before

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    logger.info("Start training from epoch: %d, iter: %d.", epoch, current_iter)
    try:
        with closing(batches):
            for update in range(current_iter + 1, total_iters + 1):
                if stop_requested and not opt.dist:
                    interrupted = True
                    break
                model.set_current_iter(update)
                next_epoch, consumed = epoch, model.samples_in_epoch
                for microbatch in range(1, model.accum_iters + 1):
                    with data_wait:
                        next_epoch, consumed, train_data = next(batches)
                    # A forward can mutate buffers even before the optimizer step.
                    can_recover = False
                    model.feed_data(train_data)
                    apply_gradient = microbatch == model.accum_iters
                    with (
                        model.no_sync()
                        if opt.dist and not apply_gradient
                        else nullcontext()
                    ):
                        model.optimize_parameters(
                            update, microbatch % model.accum_iters, apply_gradient
                        )

                model.update_learning_rate(update, warmup_iter=opt.train.warmup_iter)
                current_iter = update
                epoch, model.samples_in_epoch = next_epoch, consumed
                can_recover = True
                if not opt.dist:
                    interrupted = stop_requested
                elif (
                    update % opt.logger.print_freq == 0
                    or update % opt.logger.save_checkpoint_freq == 0
                    or update == total_iters
                ):
                    interrupted = any_rank(stop_requested)
                if update % opt.logger.print_freq == 0:
                    log_vars = {
                        "epoch": epoch,
                        "iter": update,
                        "lrs": model.get_current_learning_rate(),
                        "samples_per_update": samples_per_update,
                        "data_wait_s": data_wait.take(),
                        "paused_s": {
                            "save": saving.take(),
                            "validation": validating.take(),
                        },
                        **model.get_current_log(),
                    }
                    model.reset_current_log()
                    msg_logger(log_vars)

                if update % opt.logger.save_checkpoint_freq == 0 or interrupted:
                    logger.info(
                        "Saving update %d to %s. Free space: %s",
                        update,
                        clickable_file_path(
                            model.opt.path.models, "experiments folder"
                        ),
                        free_space_gb_str(),
                    )
                    can_recover = False
                    doing = "save"
                    with saving:
                        save(update)
                    doing = None
                    last_saved = update
                if interrupted or (stop_requested and not opt.dist):
                    # a Ctrl+C that came after this update, during its log line
                    # or save, also stops here without validating; the update is
                    # saved above or after the loop
                    interrupted = True
                    break
                if (
                    val_loaders
                    and opt.val
                    and opt.val.val_freq
                    and update % opt.val.val_freq == 0
                ):
                    with validating:
                        validate(update)
                    last_validated = update
                    if last_saved == update:
                        # N.state and the weights were on disk before this
                        # validation started; write N.state again so it holds
                        # this validation's best.
                        doing = "save"
                        with saving:
                            save(update, state_only=True)
                        doing = None

        doing = "stopping" if interrupted else "finishing"
        if current_iter != last_saved:
            can_recover = False
            save(current_iter)
        if not interrupted:
            save(-1)
            if val_loaders and last_validated != current_iter:
                validate(current_iter, "final validation")
                # the last state is already on disk; write it again with this
                # validation's best. If that fails, the finished run and its
                # checkpoint are still fine; only this best is missing from it.
                try:
                    save(current_iter, state_only=True)
                except (OSError, RuntimeError):
                    logger.warning(
                        "Couldn't write the best metrics from the final validation "
                        "into %d.state. The weights and the rest of that state were "
                        "already saved.",
                        current_iter,
                        exc_info=True,
                    )
    except Exception as e:
        if can_recover and not opt.dist:
            try:
                model.save(epoch, current_iter)
                logger.info("Recovered completed update %d.", current_iter)
            except Exception:
                logger.exception(
                    "Recovery checkpoint for update %d failed.", current_iter
                )
        logger.exception("Training failed after completed update %d.", current_iter)
        if isinstance(e, torch.OutOfMemoryError):
            # after the traceback, so it's the last line logged; every rank that
            # ran out logs its own, and none waits on another for it
            logger.error(
                out_of_memory_message(opt, model.device, current_iter, doing),
                extra={"markup": False},
            )
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if tb_logger:
            tb_logger.close()
        if model.opt.dist:
            # a CUDA graph holding NCCL collectives would make this wait forever
            model.release_cuda_graphs()
            destroy_process_group()
    elapsed = dt.timedelta(seconds=int(time.monotonic() - start_time))
    logger.info(
        "Training stopped at update %d. Time consumed: %s", current_iter, elapsed
    )
