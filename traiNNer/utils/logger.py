import datetime as dt
import logging
import shutil
import subprocess
import time
from logging import Logger
from pathlib import Path
from typing import Any

import torch
from rich.logging import RichHandler
from rich.markup import escape
from torch.utils.tensorboard.writer import SummaryWriter

from traiNNer.utils.data_wait import (
    LoaderSetup,
    StarvationWarning,
    starvation_message,
)
from traiNNer.utils.dist_util import get_dist_info, master_only
from traiNNer.utils.misc import free_space_gb_str
from traiNNer.utils.redux_options import ReduxOptions

initialized_logger = {}

# Saves and validation that took at least this many seconds are named in the log line
PAUSE_SHOWN_S = 1.0


class AvgTimer:
    def __init__(self, window: int = 200) -> None:
        self.window = window  # average window
        self.current_time = 0
        self.total_time = 0
        self.count = 0
        self.avg_time = 0
        self.start_time = None
        self.tic = None
        self.toc = None
        self.start()

    def start(self) -> None:
        self.start_time = self.tic = time.time()

    def record(self) -> None:
        if self.tic is None:
            raise ValueError("Must start timing before recording")
        self.count += 1
        self.toc = time.time()
        self.current_time = self.toc - self.tic
        self.total_time += self.current_time
        # calculate average time
        self.avg_time = self.total_time / self.count

        # reset
        if self.count > self.window:
            self.count = 0
            self.total_time = 0

        self.tic = time.time()

    def get_current_time(self) -> float:
        return self.current_time

    def get_avg_time(self) -> float:
        return self.avg_time


class MessageLogger:
    """Message logger for printing.

    Args:
        opt (dict): Config. It contains the following keys:
            name (str): Experiment name.
            logger (dict): Contains 'print_freq' (str) for logger interval.
            train (dict): Contains 'total_iter' (int) for total iterations.
            use_tb_logger (bool): Use tensorboard logger.
        start_iter (int): Start iteration. Default: 1.
        tb_logger (obj:`tb_logger`): Tensorboard logger. Default: None.
    """

    def __init__(
        self,
        opt: ReduxOptions,
        start_iter: int = 1,
        tb_logger: SummaryWriter | None = None,
        loader_setup: LoaderSetup | None = None,
    ) -> None:
        assert opt.logger is not None
        assert opt.train is not None

        self.exp_name = opt.name
        self.interval = opt.logger.print_freq
        self.start_iter = start_iter
        self.max_iters = opt.train.total_iter
        self.use_tb_logger = opt.logger.use_tb_logger
        self.tb_logger = tb_logger

        self.start_time: float | None = None
        self.last_time = time.monotonic()
        self.last_iter = start_iter
        self.logger = get_root_logger()
        # data loader waiting (see traiNNer/utils/data_wait.py)
        if loader_setup is None:
            train_set = opt.datasets.get("train")
            loader_setup = LoaderSetup(
                workers=train_set.num_worker_per_gpu if train_set else None
            )
        self.loader_setup = loader_setup
        self.starvation = StarvationWarning()

    @master_only
    def __call__(self, log_vars: dict[str, Any]) -> None:
        """Format logging message.

        Args:
            log_vars (dict): Contains the following keys:
                epoch (int): Epoch number.
                iter (int): Current iteration.
                lrs (list): List of learning rates.
                samples_per_update (int): Global effective batch size.
                data_wait_s (float): Seconds spent waiting for the data loader.
                paused_s (dict): Seconds spent on each pause (save, validation).
        """
        # epoch, current iteration, and learning rates
        epoch = log_vars.pop("epoch")
        current_iter = log_vars.pop("iter")
        lrs = log_vars.pop("lrs")

        # Construct the base message with epoch, iteration, and learning rates
        message = f"[epoch:{epoch:4,d}, iter:{current_iter:8,d}, lr:("
        message += ", ".join([f"{v:.3e}" for v in lrs]) + ")] "

        # performance, eta
        if "samples_per_update" in log_vars:
            torch.cuda.current_stream().synchronize()
            now = time.monotonic()
            window = now - self.last_time
            # Saves and validation since the last log, left out of the rate and of
            # the data wait share's denominator (the loader refills its queue
            # meanwhile), so both describe training alone.
            pauses: dict[str, float] = log_vars.pop("paused_s", {})
            paused = sum(pauses.values())
            rate = (current_iter - self.last_iter) / max(window - paused, 1e-9)
            samples_per_sec = rate * log_vars.pop("samples_per_update")
            data_wait = log_vars.pop("data_wait_s", None)
            data_share = (
                None
                if data_wait is None
                else min(data_wait / max(window - paused, 1e-9), 1.0)
            )
            self.last_time, self.last_iter = now, current_iter
            warmup = False
            if self.start_time is None:
                warmup = True
                self.start_time, self.start_iter = now, current_iter
                eta_str = "warming up" if current_iter < self.max_iters else "0:00:00"
            else:
                time_sec_avg = (now - self.start_time) / (
                    current_iter - self.start_iter
                )
                eta_sec = time_sec_avg * (self.max_iters - current_iter)
                eta_str = str(dt.timedelta(seconds=int(eta_sec)))
            data_str = "" if data_share is None else f", data wait: {data_share:.0%}"
            message += f"[performance: {rate:.3f} it/s, {samples_per_sec:.1f} samples/s{data_str}] "
            # Shown from PAUSE_SHOWN_S, so the cost of validation and of slow saves
            # stays visible while the usual sub-second save adds nothing
            shown = [f"{k} {t:.1f} s" for k, t in pauses.items() if t >= PAUSE_SHOWN_S]
            if shown:
                message += f"[paused: {', '.join(shown)}] "
            message += f"[eta: {eta_str}] "
            if data_share is not None:
                if self.tb_logger is not None:
                    self.tb_logger.add_scalar(
                        "performance/data_wait", data_share, current_iter
                    )
                # the first window includes worker startup and warmup
                if not warmup and self.starvation.update(data_share, paused > 0):
                    self.logger.warning(
                        starvation_message(data_share, self.loader_setup),
                        extra={"markup": False},
                    )

        # peak VRAM
        message += (
            f"[peak VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB] "
        )

        # Log any additional variables (typically losses)
        for k, v in log_vars.items():
            message += f"{k}: {v:.4e} "
            if self.tb_logger is not None:
                label = k
                if label.startswith("l_"):
                    label = f"losses/{label}"
                elif label.startswith("grad_norm_"):
                    label = f"grad_norms/{label}"
                elif label.startswith("scale_"):
                    label = f"scales/{label}"
                elif label == "entropy":
                    label = "feature_stats/entropy"

                if isinstance(v, float):
                    value = v
                else:
                    value = (
                        v.to(dtype=torch.float32) if v.dtype == torch.bfloat16 else v
                    )
                self.tb_logger.add_scalar(label, value, current_iter)

        # Log the final constructed message
        self.logger.info(message, extra={"markup": False})


@master_only
def init_tb_logger(log_dir: str) -> SummaryWriter:
    tb_logger = SummaryWriter(log_dir=log_dir)
    return tb_logger


@master_only
def init_wandb_logger(opt: ReduxOptions) -> None:
    """We now only use wandb to sync tensorboard log."""
    import wandb  # type: ignore

    assert opt.logger is not None
    assert opt.logger.wandb is not None
    logger = get_root_logger()

    project = opt.logger.wandb.project
    resume_id = opt.logger.wandb.resume_id
    if resume_id:
        wandb_id = resume_id
        resume = "allow"
        logger.warning("Resume wandb logger with id=%s.", wandb_id)
    else:
        wandb_id = wandb.util.generate_id()  # type: ignore
        resume = "never"

    wandb.init(
        id=wandb_id,
        resume=resume,
        name=opt.name,
        config=opt,  # type: ignore
        project=project,
        sync_tensorboard=True,
    )

    logger.info("Use wandb logger with id=%s; project=%s.", wandb_id, project)


def get_root_logger(
    logger_name: str = "traiNNer",
    log_level_console: int = logging.INFO,
    log_level_file: int = logging.DEBUG,
    log_file: str | None = None,
) -> Logger:
    """Get the root logger.
    duf_downsample
        The logger will be initialized if it has not been initialized. By default a
        StreamHandler will be added. If `log_file` is specified, a FileHandler will
        also be added.

        Args:
            logger_name (str): root logger name. Default: 'traiNNer'.
            log_file (str | None): The log filename. If specified, a FileHandler
                will be added to the root logger.
            log_level (int): The root logger level. Note that only the process of
                rank 0 is affected, while other processes will set the level to
                "Error" and be silent most of the time.

        Returns:
            logging.Logger: The root logger.
    """
    logger = logging.getLogger(logger_name)
    # if the logger has been initialized, just return it
    if logger_name in initialized_logger:
        return logger
    format_str = "%(asctime)s %(levelname)s: %(message)s"
    rich_handler = RichHandler(
        markup=True, rich_tracebacks=True, omit_repeated_times=False
    )
    rich_handler.setLevel(log_level_console)
    logger.addHandler(rich_handler)
    logger.propagate = False

    rank, _ = get_dist_info()
    if rank != 0:
        logger.setLevel("ERROR")
    else:
        logger.setLevel(log_level_file)
        if log_file is not None:
            # add file handler
            file_handler = logging.FileHandler(log_file, "w", encoding="utf-8")
            file_handler.setFormatter(logging.Formatter(format_str))
            file_handler.setLevel(log_level_file)
            logger.addHandler(file_handler)
    initialized_logger[logger_name] = True
    return logger


def get_env_info() -> str:
    """Get environment information.

    Currently, only log the software version.
    """
    import torch
    import torchvision

    device_info = torch.cuda.get_device_properties(torch.cuda.current_device())

    # from traiNNer.version import __version__
    msg = "[bold]traiNNer-redux[/]"
    msg += (
        "\nSystem Information: "
        f"\n\tCurrent GPU: "
        f"\n\t\tName: {device_info.name}"
        f"\n\t\tTotal VRAM: {device_info.total_memory / (1024**3):.2f} GB"
        f"\n\t\tCompute Capability: {device_info.major}.{device_info.minor}"
        f"\n\t\tMultiprocessors: {device_info.multi_processor_count}"
        f"\n\tStorage:"
        f"\n\t\tFree Space: {free_space_gb_str()}"
        "\nVersion Information: "
        f"\n\ttraiNNer-redux: {log_git_status()}"
        f"\n\tPyTorch: {torch.__version__}"
        f"\n\tTorchVision: {torchvision.__version__}"
    )
    return msg


def log_git_status() -> str | None:
    logger = get_root_logger()
    if shutil.which("git") is None:
        logger.warning(
            "[yellow]Git is not installed or not available in PATH. "
            "You may have downloaded this repo as a ZIP, which is not recommended. "
            "Please install git, then clone the repo using [bold]git clone[/bold] to ensure easier updates. Please see the %s for more info.[/yellow]",
            clickable_url(
                "https://trainner-redux.readthedocs.io/en/latest/getting_started.html#initial-setup",
                "documentation",
            ),
        )
        return

    # Check if we're inside a Git repo
    try:
        subprocess.check_output(
            ["git", "rev-parse", "--is-inside-work-tree"], stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError:
        logger.warning(
            "[yellow]This directory is not a Git repository. "
            "You may have downloaded this repo as a ZIP file, which is not recommended. "
            "Please clone the repo using [bold]git clone[/bold] to ensure easier updates. Please see the %s for more info.[/yellow]",
            clickable_url(
                "https://trainner-redux.readthedocs.io/en/latest/getting_started.html#initial-setup",
                "documentation",
            ),
        )
        return

    msg = ""

    try:
        # Get commit hash and date
        commit_hash = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )

        commit_date = (
            subprocess.check_output(
                ["git", "show", "-s", "--format=%cd", "--date=iso", commit_hash],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )

        # Check if working directory is clean
        status_output = (
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        dirty_flag = " (dirty)" if status_output else ""

        # Check if local is behind remote
        try:
            subprocess.check_output(
                ["git", "remote", "update"], stderr=subprocess.DEVNULL
            )
            behind_output = subprocess.check_output(
                ["git", "status", "-uno"], stderr=subprocess.DEVNULL
            ).decode("utf-8")

            behind_flag = " ([green]Up to date[/green])"
            if "Your branch is behind" in behind_output:
                behind_flag = " ([yellow]updates available - please use [bold]git pull[/bold] to update[/yellow])"
        except (subprocess.CalledProcessError, OSError):
            behind_flag = ""

        msg += f"\n\t\tGit commit: {commit_hash}{dirty_flag}{behind_flag}"
        msg += f"\n\t\tCommit date: {commit_date}"
        return msg

    except (subprocess.CalledProcessError, OSError) as e:
        logger.warning("Failed to get git information: %s", e)


def clickable_file_path(file_path: str | Path, display_text: str) -> str:
    file_path = str(file_path).replace(" ", "%20")
    out = f"[link=file:///{file_path}]{escape(display_text)}[/link]"
    # print(out)
    return out


def clickable_url(url: str, display_text: str) -> str:
    url = str(url).replace(" ", "%20")
    out = f"[link={url}]{escape(display_text)}[/link]"
    return out
