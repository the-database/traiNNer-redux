import math
import os
import shutil
import warnings
from collections import OrderedDict
from contextlib import AbstractContextManager, nullcontext
from os import path as osp
from typing import Any, cast

import cv2
import torch
from ema_pytorch import EMA
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.nn.parallel import DataParallel, DistributedDataParallel
from torch.nn.utils import clip_grads_with_norm_, get_total_norm
from torch.optim.optimizer import Optimizer
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import TqdmExperimentalWarning
from tqdm.rich import tqdm

from traiNNer.archs import build_network
from traiNNer.archs.arch_info import (
    ARCHS_UNSTABLE_WITH_COMPILE_AND_CHK,
    ARCHS_WITHOUT_FP16,
)
from traiNNer.archs.dis2_arch import DIS2
from traiNNer.data.base_dataset import BaseDataset
from traiNNer.data.degradations import resize_pt
from traiNNer.losses import build_loss
from traiNNer.losses.adists_loss import ADISTSLoss
from traiNNer.losses.basic_loss import HSLuvLoss
from traiNNer.losses.contextual_loss import ContextualLoss
from traiNNer.losses.convnext_perceptual_loss import ConvNeXtPerceptualLoss
from traiNNer.losses.dists_loss import DISTSLoss
from traiNNer.losses.fdl_loss import FDLLoss
from traiNNer.losses.gan_loss import input_gradient_penalty
from traiNNer.losses.line_distiller_loss import LineDistillerLoss
from traiNNer.losses.oklab_wavelet_loss import OklabWaveletLoss
from traiNNer.losses.perceptual_anime_loss import PerceptualAnimeLoss
from traiNNer.losses.perceptual_loss import PerceptualLoss
from traiNNer.losses.resnet_perceptual_loss import ResNetPerceptualLoss
from traiNNer.metrics import calculate_metric
from traiNNer.models.base_model import BaseModel, val_dataset_identity
from traiNNer.utils import get_root_logger, imwrite, tensor2img
from traiNNer.utils.amp_util import (
    grad_scaler_scale,
    guard_nonfinite,
    make_grad_scaler,
    update_grad_scaler,
)
from traiNNer.utils.aux_crop import apply_window, aux_window, window_hw
from traiNNer.utils.color_util import pixelformat2rgb_pt, rgb2pixelformat_pt
from traiNNer.utils.cuda_graph import AutoTrial, CudaGraphStep, supports_cuda_graph
from traiNNer.utils.eco import compute_alpha, eco_synthesize
from traiNNer.utils.grad_sync import GradSync
from traiNNer.utils.logger import clickable_file_path
from traiNNer.utils.misc import loss_type_to_label
from traiNNer.utils.redux_options import ReduxOptions
from traiNNer.utils.types import DataFeed

# Losses that compile_losses compiles: fixed losses where compiling fuses enough
# elementwise work to matter (perceptual 43 -> 19 ms, HSLuv 11 -> 3 ms on the SPAN
# GAN template), with gradients as close to float64 as eager.
# The ResNet, ConvNeXt and Oklab losses of the VGG-free stack gain as much
# (ResNet 32 -> 17 ms and 1.15 -> 0.57 GB, ConvNeXt 46 -> 28 ms and 2.75 -> 1.54 GB,
# Oklab 2.7 -> 1.2 ms and 1.06 -> 0.19 GB at batch 8, 256 px, fp16).
# The discriminator counts as at chance while l_d_real is within D_CHANCE_TOL of
# ln 2; with R1/R2 on, SRModel warns once when that lasts D_CHANCE_ITERS iterations.
D_CHANCE_TOL = 1e-3
D_CHANCE_ITERS = 3000

COMPILED_BY_DEFAULT = (
    PerceptualLoss,
    HSLuvLoss,
    ResNetPerceptualLoss,
    ConvNeXtPerceptualLoss,
    OklabWaveletLoss,
)
# Losses that see the aux_crop_size window (besides the GAN loss): (output, target)
# losses through a feature network that accepts any multiple-of-16 size. AESOPLoss
# isn't one: its autoencoder needs sides divisible by the scale (32 isn't by 3).
AUX_CROP_LOSSES = (
    PerceptualLoss,
    ConvNeXtPerceptualLoss,
    ResNetPerceptualLoss,
    FDLLoss,
    DISTSLoss,
    ADISTSLoss,
    ContextualLoss,
    PerceptualAnimeLoss,
    LineDistillerLoss,
)

# Logged once per update, on the microbatch that applies the gradients
UPDATE_LOG_KEYS = frozenset({"grad_norm_g", "scale_g", "grad_norm_d", "scale_d"})

# (loss_dict, l_g_finite, output) of one training step
TrainStepOutputs = tuple[dict[str, Tensor | float], Tensor | None, Tensor]


class SRModel(BaseModel):
    """Base SR model for single image super-resolution."""

    def __init__(self, opt: ReduxOptions) -> None:
        super().__init__(opt)

        warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)

        # use amp
        self.use_amp = self.opt.use_amp
        self.use_channels_last = self.opt.use_channels_last
        self.memory_format = (
            torch.channels_last
            if self.use_amp and self.use_channels_last
            else torch.preserve_format
        )
        self.amp_dtype = torch.bfloat16 if self.opt.amp_bf16 else torch.float16
        self.use_compile = self.opt.use_compile
        # these compile modes record the networks and losses as CUDA graphs
        self._compile_uses_cudagraphs = self.use_compile and self.opt.compile_mode in (
            "reduce-overhead",
            "max-autotune",
        )
        self._cudagraph_new_update = self._compile_uses_cudagraphs
        self.cuda_graph_step: CudaGraphStep | None = None
        # net_g's aux_loss_state that the current CUDA graph recordings were made with
        self._graph_aux_state: Any = None
        # with use_cuda_graph on several GPUs, the step averages the gradients itself
        # (GradSync) so the collectives can be recorded with it; see grad_sync.py
        self.sync_grads_in_step = bool(self.opt.dist and self.opt.use_cuda_graph)
        self.grad_sync: GradSync | None = None

        # consecutive and total non-finite losses, read by check_nonfinite_losses
        self.nonfinite_streak = torch.zeros((), dtype=torch.int32, device=self.device)
        self.nonfinite_steps = torch.zeros((), dtype=torch.int32, device=self.device)
        # whether every microbatch of the current update so far had a finite loss, and
        # the same for the last completed update. With gradient accumulation one bad
        # microbatch makes the whole update's gradients non-finite, so the update is
        # skipped, and the counters above count updates.
        self.window_finite = torch.ones((), dtype=torch.bool, device=self.device)
        self.update_finite = torch.ones((), dtype=torch.bool, device=self.device)

        # define network
        assert opt.network_g is not None, "network_g must be defined"
        self.net_g = build_network({**opt.network_g, "scale": opt.scale})

        # load pretrained models
        if self.opt.path.pretrain_network_g is not None:
            self.load_network(
                self.net_g,
                self.opt.path.pretrain_network_g,
                self.opt.path.strict_load_g,
                self.opt.path.param_key_g,
            )

        # DIS2's eval forward re-fuses every block on each call, so fuse once for
        # inference. Other reparameterized archs (SPANF3) already run fused
        # convs in eval and are left as they were.
        if not self.is_train and isinstance(self.net_g, DIS2):
            self.net_g.switch_to_deploy()

        if getattr(self.net_g, "is_recurrent", False) and self.opt.use_compile:
            get_root_logger().warning(
                "use_compile is not supported for recurrent models (%s); disabling compilation.",
                opt.network_g["type"],
            )
            self.use_compile = False
            self._compile_uses_cudagraphs = False

        self.net_g = self.model_to_device(self.net_g, compile=self.use_compile)
        if (
            self.opt.use_compile
            and opt.network_g["type"].lower() in ARCHS_UNSTABLE_WITH_COMPILE_AND_CHK
            and opt.network_g.get("use_chk")
        ):
            get_root_logger().warning(
                "use_compile with %s and use_chk has given NaN losses on recent PyTorch "
                "versions (an intermittent compiler bug). If training stops with NaN "
                "losses, turn off use_compile and use use_cuda_graph, which gives a "
                "similar speedup without compiling.",
                opt.network_g["type"],
            )

        # define teacher network
        if opt.network_g_teacher is not None:
            self.net_g_teacher = build_network(
                {**opt.network_g_teacher, "scale": opt.scale}
            )

            assert self.opt.path.pretrain_network_g_teacher is not None, (
                "pretrain_network_g_teacher must be defined when using network_g_teacher"
            )

            self.load_network(
                self.net_g_teacher, self.opt.path.pretrain_network_g_teacher, True, None
            )

            self.net_g_teacher = self.model_to_device(
                self.net_g_teacher, compile=self.opt.use_compile
            )
            self.net_g_teacher.eval()

        self.lq: Tensor | None = None
        self.gt: Tensor | None = None
        self.output: Tensor | None = None
        self._real_hr: Tensor | None = None
        logger = get_root_logger()

        # ECO (Empirical Centroid-oriented Optimization) setup
        self._eco_enabled = opt.train is not None and opt.train.eco.enabled
        self._eco_end_iter = 0
        self._eco_alpha: float = 0.0
        self._eco_mode: str = "full"
        if self._eco_enabled:
            assert opt.train is not None
            eco_cfg = opt.train.eco
            assert self.net_g_teacher is not None, (
                "ECO requires network_g_teacher and pretrain_network_g_teacher"
            )
            assert isinstance(opt.scale, int) and opt.scale >= 2, (
                f"ECO requires integer scale >= 2, got {opt.scale}"
            )
            assert 0.0 < eco_cfg.end_ratio <= 1.0, (
                f"train.eco.end_ratio must be in (0, 1], got {eco_cfg.end_ratio}"
            )
            self._eco_end_iter = int(opt.train.total_iter * eco_cfg.end_ratio)
            self._eco_mode = eco_cfg.mode
            logger.info(
                "ECO enabled%s (mode=%s): alpha ramps linearly 0 -> 1 over "
                "iters [0, %d] (%.2f of total_iter=%d).",
                " + GAN" if opt.network_d is not None else "",
                self._eco_mode,
                self._eco_end_iter,
                eco_cfg.end_ratio,
                opt.train.total_iter,
            )

        if self.use_amp:
            if self.amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                logger.warning(
                    "bf16 was enabled for AMP but the current GPU does not support bf16. Falling back to float16 for AMP. Disable bf16 to hide this warning (amp_bf16: false)."
                )
                self.amp_dtype = torch.float16

            network_g_name = opt.network_g["type"]
            if (
                self.amp_dtype == torch.float16
                and network_g_name.lower() in ARCHS_WITHOUT_FP16
            ):
                if torch.cuda.is_bf16_supported():
                    logger.warning(
                        "AMP with fp16 was enabled but network_g [bold]%s[/bold] does not support fp16. Falling back to bf16.",
                        network_g_name,
                        extra={"markup": True},
                    )
                    self.amp_dtype = torch.bfloat16
                else:
                    logger.warning(
                        "AMP with fp16 was enabled but network_g [bold]%s[/bold] does not support fp16. Disabling AMP.",
                        network_g_name,
                        extra={"markup": True},
                    )
                    self.use_amp = False
        elif self.amp_dtype == torch.bfloat16:
            logger.warning(
                "bf16 was enabled without AMP and will have no effect. Enable AMP to use bf16 (use_amp: true)."
            )

        if self.use_amp:
            logger.info(
                "Using Automatic Mixed Precision (AMP) with fp32 and %s.",
                "bf16" if self.amp_dtype == torch.bfloat16 else "fp16",
            )

            if self.use_channels_last:
                logger.info("Using channels last memory format.")

        if self.opt.fast_matmul:
            logger.info(
                "Fast matrix multiplication and convolution operations (fast_matmul) enabled, trading precision for performance."
            )

        self.is_recurrent: bool = bool(
            getattr(self.get_bare_model(self.net_g), "is_recurrent", False)
        )
        self._recurrent_train_states: dict[tuple[int, ...], Any] = {}
        # frames past each output frame a look-ahead generator reads: training
        # windows carry that many extra frames, which are input only
        self._recurrent_lookahead: int = int(
            getattr(self.get_bare_model(self.net_g), "lookahead", 0)
        )
        self._recurrent_val_state: Any = None
        self._recurrent_val_scene: str | None = None
        self._recurrent_reset_mask: Tensor | None = None
        self._recurrent_skip_mask: Tensor | None = None
        self._recurrent_cut_mask: Tensor | None = None
        self._recurrent_cam_flow: Tensor | None = None
        self._recurrent_layer_flow: Tensor | None = None
        self._recurrent_slot_key: tuple[int, ...] | None = None
        self._recurrent_scene_key: str | None = None
        # Whether any rank had a kept (non-skipped) frame in any microbatch of the
        # current optimizer update; an update without one takes no optimizer step.
        self._recurrent_update_kept: bool = False

        if self.is_train and self.opt.train:
            # define network net_d if GAN is enabled
            self.has_gan = False
            gan_opt = self.opt.train.gan_opt

            if not gan_opt and self.opt.train.losses:
                gan_opts = list(
                    filter(
                        lambda x: x["type"].lower() == "ganloss",
                        self.opt.train.losses,
                    )
                )
                if gan_opts:
                    gan_opt = gan_opts[0]

            if gan_opt and gan_opt.get("loss_weight", 0) != 0:
                self.has_gan = True

            self.net_d = None
            if self.has_gan:
                if self.opt.train.optim_d is None:
                    raise ValueError(
                        "GAN loss requires discriminator optimizer (optim_d). Define optim_d or disable GAN loss."
                    )
                if self.opt.network_d is None:
                    raise ValueError(
                        "GAN loss requires discriminator network (network_d). Define network_d or disable GAN loss."
                    )
                else:
                    self.net_d = build_network(self.opt.network_d)
                    # load pretrained models
                    if self.opt.path.pretrain_network_d is not None:
                        self.load_network(
                            self.net_d,
                            self.opt.path.pretrain_network_d,
                            self.opt.path.strict_load_d,
                            self.opt.path.param_key_d,
                        )
                    # not compiled even with use_compile: for DUnet that costs VRAM
                    # and gains no speed
                    self.net_d = self.model_to_device(self.net_d)

            self.losses = {}
            # labels of the losses that see the aux_crop_size window
            self._aux_crop_labels: set[str] = set()
            # set in init_training_settings
            self.has_temporal_loss = False
            self.d_r1_weight = 0.0
            self.d_r2_weight = 0.0
            self.d_reg_interval = 1
            # whether the R1/R2 penalty's discriminator forward runs under bf16
            # autocast (else fp32); see _d_grad_penalty
            self.d_penalty_bf16 = (
                self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            )
            # for the warning when D stays at chance with R1/R2 on
            self._d_chance_since: int | None = None
            self._d_chance_warned = False

            self.ema_decay = 0
            self.net_g_ema: EMA | None = None

            self.optimizer_g: Optimizer | None = None
            self.optimizer_d: Optimizer | None = None

            self.init_training_settings()

    def init_training_settings(self) -> None:
        self.net_g.train()
        if self.net_d is not None:
            self.net_d.train()

        if self.sync_grads_in_step:
            # before the EMA copies net_g: every rank starts from rank 0's weights
            self.grad_sync = GradSync(
                [
                    self.get_bare_model(net)
                    for net in (self.net_g, self.net_d)
                    if net is not None
                ]
            )

        train_opt = self.opt.train
        assert train_opt is not None

        logger = get_root_logger()

        # fp16 needs loss scaling. Every other dtype still goes through a GradScaler
        # pinned at scale 1: its inf/NaN check lets the optimizer skip a non-finite
        # step on the GPU (fused optimizers take found_inf directly), so the training
        # step never has to read the loss back to the CPU to decide.
        self.use_loss_scaling = self.use_amp and self.amp_dtype == torch.float16
        self.scaler_g = make_grad_scaler(self.use_loss_scaling, self.device.type)
        self.scaler_d = make_grad_scaler(self.use_loss_scaling, self.device.type)

        self.accum_iters = self.opt.datasets["train"].accum_iter

        self.adaptive_d = train_opt.adaptive_d
        self.aux_crop_size = train_opt.aux_crop_size
        self.reuse_d_fake_forward = train_opt.reuse_d_fake_forward
        self.adaptive_d_ema_decay = train_opt.adaptive_d_ema_decay
        self.adaptive_d_threshold = train_opt.adaptive_d_threshold
        self.ema_decay = train_opt.ema_decay

        if self.ema_decay > 0:
            logger.info(
                "Using Exponential Moving Average (EMA) with decay: %s.", self.ema_decay
            )
            assert self.opt.network_g is not None, "network_g must be defined"

            init_net_g_ema = None

            # load pretrained model
            if self.opt.path.pretrain_network_g_ema is not None:
                init_net_g_ema = build_network(
                    {**self.opt.network_g, "scale": self.opt.scale}
                )
                self.load_network(
                    init_net_g_ema,
                    self.opt.path.pretrain_network_g_ema,
                    self.opt.path.strict_load_g,
                    "params_ema",
                )

            # define network net_g with Exponential Moving Average (EMA)
            # net_g_ema is used only for testing on one GPU and saving
            # There is no need to wrap with DistributedDataParallel
            switch_iter = train_opt.ema_switch_iter
            if switch_iter == 0:
                switch_iter = None
            self.net_g_ema = EMA(
                self.get_bare_model(self.net_g),
                ema_model=init_net_g_ema,
                beta=self.ema_decay,
                allow_different_devices=True,
                update_after_step=train_opt.ema_update_after_step,
                update_every=1,
                power=train_opt.ema_power,
                update_model_with_ema_every=switch_iter,
                use_foreach=True,
            ).to(device=self.device, memory_format=self.memory_format)  # pyright: ignore[reportCallIssue]

            assert self.net_g_ema is not None
            # EMA.update() reads these with .item() every step; on the GPU that syncs.
            self.net_g_ema.step = self.net_g_ema.step.to(device=torch.device("cpu"))
            self.net_g_ema.initted = self.net_g_ema.initted.to(
                device=torch.device("cpu")
            )

        self.grad_clip = train_opt.grad_clip
        self.grad_clip_max_norm = train_opt.grad_clip_max_norm
        if self.grad_clip:
            logger.info(
                "Gradient clipping is enabled with max norm=%f.",
                self.grad_clip_max_norm,
            )

        # define losses

        if train_opt.losses is None:
            train_opt.losses = []
            # old loss format
            old_loss_opts = [
                "pixel_opt",
                "mssim_opt",
                "ms_ssim_l1_opt",
                "perceptual_opt",
                "contextual_opt",
                "dists_opt",
                "hr_inversion_opt",
                "dinov2_opt",
                "topiq_opt",
                "pd_opt",
                "fd_opt",
                "ldl_opt",
                "hsluv_opt",
                "gan_opt",
                "color_opt",
                "luma_opt",
                "avg_opt",
                "bicubic_opt",
            ]
            for opt in old_loss_opts:
                loss = getattr(train_opt, opt)
                if loss is not None:
                    train_opt.losses.append(loss)

        for loss in train_opt.losses:
            assert "type" in loss, "all losses must define type"
            assert "loss_weight" in loss, f"{loss['type']} must define loss_weight"
            if float(loss["loss_weight"]) != 0:
                label = loss_type_to_label(loss["type"])
                if label == "l_g_gan":
                    self.has_gan = True
                self.losses[label] = build_loss(loss).to(
                    self.device,
                    memory_format=self.memory_format,
                    non_blocking=True,
                )  # pyright: ignore[reportCallIssue] # https://github.com/pytorch/pytorch/issues/131765
                # decided before compiling, which wraps the module
                if isinstance(self.losses[label], AUX_CROP_LOSSES):
                    self._aux_crop_labels.add(label)

                if self.use_compile:
                    logger.info(
                        "Loss %s will be compiled. The first iteration may take several minutes.",
                        label,
                    )
                    self.losses[label] = torch.compile(
                        self.losses[label], mode=self.opt.compile_mode
                    )  # pyright: ignore[reportArgumentType]
                elif (
                    self.opt.compile_losses
                    and isinstance(self.losses[label], COMPILED_BY_DEFAULT)
                    and self.device.type == "cuda"
                ):
                    # Fuses their elementwise work, at the same accuracy. These losses
                    # don't change between runs, so later runs with the same batch and
                    # patch size reuse the compile cache.
                    logger.info(
                        "Loss %s will be compiled (compile_losses). The first run takes up to a minute longer; later runs reuse the compile cache.",
                        label,
                    )
                    self.losses[label] = torch.compile(self.losses[label])  # pyright: ignore[reportArgumentType]

        assert self.losses, "At least one loss must be defined."

        has_temporal_loss = any(
            getattr(loss, "is_temporal", False) for loss in self.losses.values()
        )
        # whether net_g runs on every temporal_window frame or only the center one
        self.has_temporal_loss = has_temporal_loss
        train_ds = self.opt.datasets.get("train")
        if has_temporal_loss:
            if (
                train_ds is not None
                and train_ds.type.lower() == "pairedvideodataset"
                and train_ds.temporal_window < 2
            ):
                raise ValueError(
                    "Temporal losses (such as SpatioTemporalLoss) require "
                    "datasets.train.temporal_window >= 2 (recommended: 3) when "
                    "using PairedVideoDataset."
                )
        elif train_ds is not None and train_ds.temporal_window > 1:
            logger.warning(
                "datasets.train.temporal_window is %d but no temporal loss (such "
                "as spatiotemporalloss) is enabled, so only the center frame is "
                "trained on and the other %d HR frames per sample are loaded for "
                "nothing. Set temporal_window to 1 or add a temporal loss.",
                train_ds.temporal_window,
                train_ds.temporal_window - 1,
            )

        # R1/R2 gradient penalties of the GAN loss (on by default for rpgan),
        # applied on every d_reg_interval-th discriminator update
        cri_gan = self.losses.get("l_g_gan")
        self.d_r1_weight = float(getattr(cri_gan, "r1_weight", 0.0))
        self.d_r2_weight = float(getattr(cri_gan, "r2_weight", 0.0))
        self.d_reg_interval = int(getattr(cri_gan, "reg_interval", 1))
        if self.net_d is not None and (self.d_r1_weight > 0 or self.d_r2_weight > 0):
            logger.info(
                "Discriminator gradient penalties: R1 weight %g (real images), R2 "
                "weight %g (generated images), on every %s discriminator update.",
                self.d_r1_weight,
                self.d_r2_weight,
                "" if self.d_reg_interval == 1 else f"{self.d_reg_interval}th",
            )

        if not self.has_gan:
            # warn that discriminator network / optimizer won't be used if enabled
            if self.opt.network_d is not None:
                logger.warning(
                    "Discriminator network (network_d) is defined but GAN loss is disabled. Discriminator network will have no effect."
                )

            if train_opt.optim_d is not None:
                logger.warning(
                    "Discriminator optimizer (optim_d) is defined but GAN loss is disabled. Discriminator optimizer will have no effect."
                )

        self.setup_aux_crop()

        # setup batch augmentations
        self.setup_batchaug()

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

        if self.reuse_d_fake_forward and (
            self.net_d is None
            or self.optimizer_d is None
            or self.optimizer_g is None
            or "l_g_gan" not in self.losses
        ):
            logger.warning(
                "reuse_d_fake_forward is on but has no effect: it needs a "
                "discriminator, optim_g, optim_d and a GAN loss."
            )

        if self.opt.use_cuda_graph:
            reason = self._cuda_graph_unsupported_reason()
            if reason is None:
                auto = self.opt.use_cuda_graph == "auto"
                self.cuda_graph_step = CudaGraphStep(
                    self.optimizers,
                    [self.scaler_g, self.scaler_d],
                    auto_trial=AutoTrial(period=self.accum_iters) if auto else None,
                    on_graph=self._apply_graph_only_setup,
                    on_eager=self._undo_graph_only_setup,
                )
                if auto:
                    trial = self.cuda_graph_step.auto_trial
                    assert trial is not None
                    logger.info(
                        "CUDA graph (auto): after %d warmup iterations, eager steps "
                        "are timed in windows of %d until two in a row agree within "
                        "%.0f%% (at most %d windows). Then the training step is "
                        "recorded, after %d more warmup iterations if LayerNorm "
                        "layers switch to Triton kernels, and replays are timed the "
                        "same way. The graph is kept only if replay is at least "
                        "%.0f%% faster per update.",
                        self.cuda_graph_step.warmup_steps,
                        trial.steps,
                        trial.tolerance * 100,
                        trial.max_windows,
                        self.cuda_graph_step.warmup_steps,
                        (trial.min_speedup - 1) * 100,
                    )
                else:
                    logger.info(
                        "CUDA graph enabled: the training step is recorded after %d warmup iterations.",
                        self.cuda_graph_step.warmup_steps,
                    )
                    # with auto, once the eager steps are timed
                    self._apply_graph_only_setup()
                if self.grad_sync is not None:
                    logger.info(
                        "CUDA graph: gradients are averaged across %d GPUs inside the recorded step.",
                        self.grad_sync.world_size,
                    )
            else:
                logger.warning("use_cuda_graph is ignored: %s.", reason)
                if self.grad_sync is not None:
                    logger.warning(
                        "Gradients are averaged after the backward, without "
                        "DistributedDataParallel's overlap with it. Turn off "
                        "use_cuda_graph to train with DistributedDataParallel."
                    )

        # logging features
        # self._setup_feature_hooks()

    def setup_aux_crop(self) -> None:
        """Log what aux_crop_size crops, turn it off where it would do nothing, and
        check that the discriminator accepts the window."""
        size = self.aux_crop_size
        if size <= 0:
            return
        logger = get_root_logger()
        crops_gan = self.net_d is not None and "l_g_gan" in self.losses
        cropped = sorted(self._aux_crop_labels)
        if crops_gan:
            cropped.append("l_g_gan and the discriminator")
        verb = "see" if crops_gan or len(cropped) > 1 else "sees"
        if not crops_gan and len(cropped) > 1:
            cropped[-2:] = [f"{cropped[-2]} and {cropped[-1]}"]
        if not cropped:
            logger.warning(
                "aux_crop_size is %d but has no effect: there's no GAN loss and none "
                "of the losses it crops (%s).",
                size,
                ", ".join(cls.__name__ for cls in AUX_CROP_LOSSES),
            )
            # no window, so no random draws per step
            self.aux_crop_size = 0
            return

        gt_size = self.opt.datasets["train"].gt_size
        if isinstance(gt_size, int):
            h = w = gt_size
        elif gt_size is not None:
            w, h = gt_size  # [width, height]
        else:
            h = w = None
        if h is not None and w is not None and size >= h and size >= w:
            logger.warning(
                "aux_crop_size %d has no effect: it isn't smaller than the %dx%d HR "
                "patch, so every loss sees the whole patch.",
                size,
                w,
                h,
            )
            self.aux_crop_size = 0
            return

        win_h, win_w = (
            window_hw(size, h, w) if h is not None and w is not None else (size, size)
        )
        logger.info(
            "aux_crop_size %d: %s %s one random %dx%d (width x height) window of the "
            "HR patch per iteration, the same for every sample in the batch. The other "
            "losses see the whole patch.",
            size,
            ", ".join(cropped),
            verb,
            win_w,
            win_h,
        )
        if crops_gan:
            self._check_d_accepts(win_h, win_w)

    def _check_d_accepts(self, h: int, w: int) -> None:
        """Run the discriminator once on an h x w input, so a window size it
        doesn't accept fails at startup, not at the first iteration."""
        assert self.net_d is not None and self.opt.network_d is not None
        net_d = self.get_bare_model(self.net_d)
        was_training = net_d.training
        x = torch.zeros(1, self._d_in_channels(net_d), h, w, device=self.device)
        x = x.contiguous(memory_format=self.memory_format)
        # eval: spectral norm skips its power iteration and batch norm keeps its
        # running stats, so the check leaves D's state as it was
        net_d.eval()
        try:
            with torch.no_grad():
                net_d(x)
        except torch.OutOfMemoryError:
            raise  # not a sign that D rejects the size
        except (RuntimeError, AssertionError, ValueError) as e:
            raise ValueError(
                f"aux_crop_size {self.aux_crop_size}: the discriminator "
                f"({self.opt.network_d['type']}) fails on the {w}x{h} (width x "
                f"height) window: {e}. Choose an aux_crop_size it accepts, or set it "
                "to 0."
            ) from e
        finally:
            net_d.train(was_training)

    def _d_in_channels(self, net_d: nn.Module) -> int:
        """The discriminator's input channels: its first conv's, or else 3, since
        paired training data has 3 channels even with color: y. A first conv that
        reports 0 (a LazyConv2d before its first forward) takes any count, so it
        also gets 3."""
        for module in net_d.modules():
            if isinstance(module, nn.Conv2d):
                return module.in_channels if module.in_channels > 0 else 3
        return 3

    def release_cuda_graphs(self) -> None:
        if self.cuda_graph_step is not None:
            self.cuda_graph_step.close()

    def _apply_graph_only_setup(self) -> bool:
        """With the launches recorded once, LayerNorm's Triton kernels pay off;
        torch.compile fuses LayerNorm itself. Returns whether anything changed."""
        if self.use_compile:
            return False
        from traiNNer.ops.layer_norm import use_triton_layer_norm

        n_ln = use_triton_layer_norm(self.get_bare_model(self.net_g))
        if n_ln:
            get_root_logger().info(
                "CUDA graph: %d LayerNorm layers run on Triton kernels.", n_ln
            )
        return n_ln > 0

    def _undo_graph_only_setup(self) -> None:
        """Training continues without the graph (auto kept eager, or recording
        failed). Triton LayerNorm is slower to launch eagerly, so switch it back."""
        from traiNNer.ops.layer_norm import use_torch_layer_norm

        n_ln = use_torch_layer_norm(self.get_bare_model(self.net_g))
        if n_ln:
            get_root_logger().info(
                "CUDA graph: %d LayerNorm layers are back on PyTorch's kernels.",
                n_ln,
            )

    @property
    def _graph_step_active(self) -> bool:
        """The step may be recorded. False once training continues without the
        graph, which then runs as with use_cuda_graph: false."""
        return self.cuda_graph_step is not None and self.cuda_graph_step.enabled

    def _cuda_graph_unsupported_reason(self) -> str | None:
        if self.is_recurrent:
            return "recurrent models keep Python-side state and per-step masks"
        if self.device.type != "cuda":
            return "it needs a CUDA device"
        if not self.opt.dist and (
            isinstance(self.opt.num_gpu, int) and self.opt.num_gpu > 1
        ):
            return "it needs one GPU, or several with distributed training (torchrun)"
        if self.use_compile and self.opt.compile_mode in (
            "reduce-overhead",
            "max-autotune",
        ):
            return f"compile_mode {self.opt.compile_mode} already uses CUDA graphs"
        if self.has_gan and self.adaptive_d:
            return "adaptive_d decides on the CPU whether to update the discriminator"
        for optimizer in self.optimizers:
            reason = supports_cuda_graph(optimizer)
            if reason is not None:
                return reason
        return None

    def _setup_feature_hooks(self) -> None:
        self._feature_entropy = None  # pyright: ignore[reportUninitializedInstanceVariable]

        def entropy_hook(module: nn.Module, input: Tensor, output: Tensor) -> None:
            with torch.no_grad():
                # Handle SPAB output which is a tuple (out, out1, sim_att)
                if isinstance(output, tuple):
                    x = output[0]
                else:
                    x = output

                if x.dim() == 3:  # (B, L, C)
                    x_avg = x.abs().mean(dim=(0, 1))
                else:  # (B, C, H, W)
                    x_avg = x.abs().mean(dim=(0, 2, 3))
                p = torch.softmax(x_avg, dim=0)
                self._feature_entropy = -(p * torch.log(p + 1e-8)).sum().item()

        # Try HAT/DAT style first
        for name, module in self.net_g.named_modules():
            if "layers.5" in name and name.endswith(
                ("blocks.5", "blocks.4", "blocks.3")
            ):
                module.register_forward_hook(entropy_hook)  # pyright: ignore[reportArgumentType]
                print(f"Entropy hook registered on: {name}")
                return

        # Try SPAN style (block_6, block_5, etc.)
        for block_name in ("block_6", "block_5", "block_4"):
            if hasattr(self.net_g, block_name):
                module = getattr(self.net_g, block_name)
                module.register_forward_hook(entropy_hook)
                print(f"Entropy hook registered on: {block_name}")
                return

        # Try RealPLKSR style - feats is a Sequential with PLKBlocks
        if hasattr(self.net_g, "feats") and isinstance(self.net_g.feats, nn.Sequential):
            for i in range(len(self.net_g.feats) - 1, -1, -1):
                if self.net_g.feats[i].__class__.__name__ == "PLKBlock":
                    self.net_g.feats[i].register_forward_hook(entropy_hook)  # pyright: ignore[reportArgumentType, reportAttributeAccessIssue]
                    print(f"Entropy hook registered on: feats[{i}] (PLKBlock)")
                    return

        # Try FDAT style - groups is a Sequential of SimplifiedResidualGroup
        if hasattr(self.net_g, "groups") and isinstance(
            self.net_g.groups, nn.Sequential
        ):
            # Get the last group's last block
            last_group = self.net_g.groups[-1]
            if hasattr(last_group, "blocks") and len(last_group.blocks) > 0:  # pyright: ignore[reportArgumentType]
                last_block = last_group.blocks[-1]  # pyright: ignore[reportIndexIssue]
                last_block.register_forward_hook(entropy_hook)  # pyright: ignore[reportAttributeAccessIssue]
                print(
                    "Entropy hook registered on: groups[-1].blocks[-1] (SimplifiedDATBlock)"
                )
                return

        print("WARNING: Could not find layer to register entropy hook")

    def setup_optimizers(self) -> None:
        train_opt = self.opt.train
        assert train_opt is not None
        # assert train_opt.optim_g is not None
        optim_params = []
        logger = get_root_logger()

        if train_opt.optim_g is not None:
            for k, v in self.net_g.named_parameters():
                if v.requires_grad:
                    optim_params.append(v)
                elif "eval_" in k:
                    pass  # intentionally frozen for reparameterization, skip warning
                else:
                    logger.warning("Params %s will not be optimized.", k)

            self.optimizer_g = self.get_optimizer(optim_params, train_opt.optim_g)
            self.optimizers.append(self.optimizer_g)
            self.optimizers_skipped.append(False)
            self.optimizers_schedule_free.append(
                "SCHEDULEFREE" in train_opt.optim_g["type"].upper()
            )
        else:
            logger.warning("!!! net_g will not be optimized. !!!")

        # optimizer d
        if self.net_d is not None:
            assert train_opt.optim_d is not None
            self.optimizer_d = self.get_optimizer(
                self.net_d.parameters(), train_opt.optim_d
            )
            self.optimizers.append(self.optimizer_d)
            self.optimizers_skipped.append(False)
            self.optimizers_schedule_free.append(
                "SCHEDULEFREE" in train_opt.optim_d["type"].upper()
            )

    def feed_data(self, data: DataFeed) -> None:
        if "lq" not in data:
            # GT-only dataset with per-batch GPU-side LQ synthesis.
            assert "gt" in data and "lq_resize_mode" in data, (
                "lq missing from batch and no `lq_resize_mode` was provided; "
                "either supply LQ images or set `lq_resize_mode` on a GT-only dataset "
                "such as `SingleGtDataset`."
            )
            gt = data["gt"].to(
                self.device,
                memory_format=self.memory_format,
                non_blocking=True,
            )
            h, w = gt.shape[-2:]
            assert h % self.opt.scale == 0 and w % self.opt.scale == 0, (
                f"gt size ({h}x{w}) must be divisible by scale ({self.opt.scale})"
            )
            mode_field = data["lq_resize_mode"]
            mode = mode_field[0] if isinstance(mode_field, list) else mode_field
            self.gt = gt
            self.lq = resize_pt(
                gt,
                size=(h // self.opt.scale, w // self.opt.scale),
                mode=mode,
            ).to(memory_format=self.memory_format)
        else:
            lq_raw = data["lq"]
            self.lq = lq_raw.to(
                self.device,
                memory_format=self.memory_format
                if lq_raw.ndim == 4
                else torch.preserve_format,
                non_blocking=True,
            )
            if (
                self.net_g_teacher is not None
                and not self._eco_enabled
                and self.lq.ndim == 4
            ):
                with torch.inference_mode():
                    teacher_out = self.net_g_teacher(self.lq)
                # Cloned outside inference_mode, as the ECO path does: an inference
                # tensor can't be saved for the losses' backward, and with use_compile
                # a compiled teacher's output is CUDA graph memory that the next
                # update overwrites.
                self.gt = teacher_out.clone(memory_format=self.memory_format)
            elif "gt" in data:
                gt_raw = data["gt"]
                self.gt = gt_raw.to(
                    self.device,
                    memory_format=self.memory_format
                    if gt_raw.ndim == 4
                    else torch.preserve_format,
                    non_blocking=True,
                )

        # Optional recurrent metadata (per-step reset/skip/cut masks, stream slot, scene key)
        if self.is_recurrent:
            rm = data.get("reset_mask")
            sm = data.get("skip_mask")
            cm = data.get("cut_mask")
            cf = data.get("cam_flow")
            self._recurrent_cam_flow = (
                cf.to(self.device, non_blocking=True)
                if isinstance(cf, Tensor)
                else None
            )
            lf = data.get("layer_flow")
            self._recurrent_layer_flow = (
                lf.to(self.device, non_blocking=True)
                if isinstance(lf, Tensor)
                else None
            )
            self._recurrent_reset_mask = (
                rm.to(self.device, non_blocking=True)
                if isinstance(rm, Tensor)
                else None
            )
            self._recurrent_skip_mask = (
                sm.to(self.device, non_blocking=True)
                if isinstance(sm, Tensor)
                else None
            )
            self._recurrent_cut_mask = (
                cm.to(self.device, non_blocking=True)
                if isinstance(cm, Tensor)
                else None
            )
            slot_field = data.get("stream_slot")
            if isinstance(slot_field, Tensor):
                self._recurrent_slot_key = tuple(int(x) for x in slot_field.tolist())
            elif isinstance(slot_field, list | tuple):
                self._recurrent_slot_key = tuple(int(x) for x in slot_field)
            elif isinstance(slot_field, int):
                self._recurrent_slot_key = (slot_field,)
            else:
                self._recurrent_slot_key = None
            sk = data.get("scene_key")
            if isinstance(sk, list | tuple):
                self._recurrent_scene_key = str(sk[0]) if sk else None
            elif sk is not None:
                self._recurrent_scene_key = str(sk)
            else:
                self._recurrent_scene_key = None

        # moa (4D-only)
        if (
            self.is_train
            and self.batch_augment
            and self.gt is not None
            and self.lq.ndim == 4
        ):
            self.gt, self.lq = self.batch_augment(self.gt, self.lq)

        # ECO post-process (no-op if disabled). Must be the last step.
        self._apply_eco()

    def _apply_eco(self) -> None:
        """Apply ECO mixup as a post-process on (self.lq, self.gt).

        When disabled or not in training, leaves self.lq/self.gt untouched and
        resets self._real_hr to None (so no stale tensor leaks into D).

        When enabled, captures the pre-ECO HR into self._real_hr (used as D's
        "real" class by optimize_parameters) and overwrites self.lq/self.gt
        with the teacher-centered mixup pair.
        """
        if not (self.is_train and self._eco_enabled):
            self._real_hr = None
            return

        assert self.lq is not None and self.gt is not None, (
            "ECO post-process requires feed_data to have populated lq and gt"
        )
        assert self.net_g_teacher is not None

        self._eco_alpha = compute_alpha(self.current_iter, self._eco_end_iter)
        self._real_hr = self.gt.clone()

        with torch.inference_mode():
            lq_mix, gt_mix = eco_synthesize(
                self.net_g_teacher,
                self.lq,
                self.gt,
                self._eco_alpha,
                self.opt.scale,
                mode=self._eco_mode,  # type: ignore[arg-type]
            )
        # Tensors from inference_mode cannot participate in autograd; clone defensively.
        self.lq = lq_mix.clone().to(memory_format=self.memory_format)
        self.gt = gt_mix.clone().to(memory_format=self.memory_format)

    def get_current_log(self) -> dict[str, float | Tensor]:
        log = super().get_current_log()
        self._check_d_at_chance(log)
        return log

    def _check_d_at_chance(self, log: dict[str, float | Tensor]) -> None:
        """Warn once when R1/R2 are on and the discriminator has stayed at chance
        (l_d_real within D_CHANCE_TOL of ln 2) for D_CHANCE_ITERS iterations: the
        penalties are then too strong for the recipe and switch the GAN off, which
        otherwise looks like a healthy, quiet discriminator in the logs."""
        # the attributes only exist on a model set up for training
        if getattr(self, "_d_chance_warned", True) or (
            self.d_r1_weight <= 0 and self.d_r2_weight <= 0
        ):
            return
        l_d_real = log.get("l_d_real")
        if l_d_real is None:
            return
        at_chance = abs(float(l_d_real) - math.log(2)) < D_CHANCE_TOL
        if not at_chance:
            self._d_chance_since = None
            return
        if self._d_chance_since is None:
            self._d_chance_since = self.current_iter
        elif self.current_iter - self._d_chance_since >= D_CHANCE_ITERS:
            self._d_chance_warned = True
            get_root_logger().warning(
                "The discriminator has stayed at chance (l_d_real %.4f, ln 2 = "
                "0.6931) for %d iterations with R1/R2 on (r1_weight %g, r2_weight "
                "%g), so the GAN loss is doing almost nothing. The penalties are "
                "likely too strong for this recipe: try 10x lower r1_weight and "
                "r2_weight in the ganloss options.",
                float(l_d_real),
                self.current_iter - self._d_chance_since,
                self.d_r1_weight,
                self.d_r2_weight,
            )

    def check_nonfinite_losses(self) -> None:
        skipped = int(self.nonfinite_steps.item())
        if skipped == 0:
            return
        streak = int(self.nonfinite_streak.item())
        self.nonfinite_steps.zero_()
        if streak > 10:
            raise RuntimeError(
                "Training failed: NaN/Inf found in loss. Try reducing the learning rate. If training still fails, please file an issue: https://github.com/the-database/traiNNer-redux/issues"
            )
        get_root_logger().warning(
            "NaN/Inf in loss on %d update(s) since the last log, skipped those updates",
            skipped,
        )

    def set_current_iter(self, iter_: int) -> None:
        super().set_current_iter(iter_)
        bare = self.get_bare_model(self.net_g)
        fn = getattr(bare, "set_current_iter", None)
        if callable(fn):
            fn(iter_)
        # opt.is_train, not self.is_train, which a validation pass that raised
        # can leave False
        if (
            self.opt.is_train
            and isinstance(self.net_g, DataParallel)
            and getattr(bare, "aux_loss_state", False)
        ):
            # DataParallel runs the forward on per-step replicas, so a loss the
            # arch stores on itself during the forward never reaches the module
            # that get_aux_losses() reads, and would be dropped silently. Checked
            # per iteration rather than at setup, so a run resumed after the
            # loss has annealed away is allowed.
            raise ValueError(
                f"network_g {type(bare).__name__} computes an auxiliary "
                "training loss inside its forward, which is lost with several GPUs "
                "under DataParallel (num_gpu > 1 without torchrun). Train with "
                "torchrun (distributed training), on one GPU, or turn the auxiliary "
                "loss off (flow_aux_weight: 0 for tfdatv2). A run resumed after the "
                "loss has annealed away (flow_aux_anneal_iters) is allowed."
            )

    def optimize_parameters(
        self, current_iter: int, current_accum_iter: int, apply_gradient: bool
    ) -> None:
        assert self.lq is not None
        assert self.gt is not None
        if self.current_iter != current_iter:
            self.set_current_iter(current_iter)

        n_samples = self.gt.shape[0]

        if self._cudagraph_new_update:
            # A new optimizer update begins: torch.compile's CUDA graphs may now
            # reuse the memory of the last update's outputs. Marked once per
            # update, not per microbatch, because the gradients accumulated over
            # the update's microbatches live in that memory too.
            torch.compiler.cudagraph_mark_step_begin()
        self._cudagraph_new_update = apply_gradient and self._compile_uses_cudagraphs

        inputs = {"lq": self.lq, "gt": self.gt}
        if self._real_hr is not None:
            inputs["real_hr"] = self._real_hr

        # lazy regularization: the gradient penalties run on every
        # d_reg_interval-th update (on each of its microbatches)
        d_reg = (
            self.net_d is not None
            and (self.d_r1_weight > 0 or self.d_r2_weight > 0)
            and current_iter % self.d_reg_interval == 0
        )

        def step(inp: dict[str, Tensor]) -> TrainStepOutputs:
            return self._train_step(inp, apply_gradient, d_reg)

        if self.cuda_graph_step is not None:
            # The arch's own Python-side branches (whether its forward computes
            # an auxiliary loss) are baked into a recording, so they're part of
            # the key. Once they change, the old recordings are never replayed
            # again; drop them so they don't hold their memory.
            aux_state = getattr(self.get_bare_model(self.net_g), "aux_loss_state", None)
            if aux_state != self._graph_aux_state:
                if self._graph_aux_state is not None:
                    self.cuda_graph_step.reset()
                self._graph_aux_state = aux_state
            loss_dict, l_g_finite, self.output = self.cuda_graph_step(
                (apply_gradient, aux_state, d_reg), inputs, step
            )
        else:
            loss_dict, l_g_finite, self.output = step(inputs)

        # Log entropy if hook captured it
        if hasattr(self, "_feature_entropy") and self._feature_entropy is not None:
            loss_dict = {
                **loss_dict,
                "entropy": torch.full((), self._feature_entropy, device=self.device),
            }
        if self._eco_enabled:
            loss_dict = {
                **loss_dict,
                # torch.full fills on the device; torch.tensor would be a blocking copy.
                "eco_alpha": torch.full((), self._eco_alpha, device=self.device),
            }

        # Leave skipped values out of the logged averages: a microbatch's losses
        # when they're non-finite, and an update's gradient norm and loss scale
        # when any microbatch of that update was.
        update_log = {k: v for k, v in loss_dict.items() if k in UPDATE_LOG_KEYS}
        step_log = {k: v for k, v in loss_dict.items() if k not in UPDATE_LOG_KEYS}
        self.accumulate_log(step_log, n_samples, l_g_finite)
        if update_log:
            self.accumulate_log(
                update_log,
                n_samples,
                self.update_finite if l_g_finite is not None else None,
            )

        # The EMA also updates after a step the GradScaler skipped. The weights didn't
        # change, so that update only moves the EMA toward the same weights again.
        # It stays out of the CUDA graph, since its decay changes with the step count.
        if self.net_g_ema is not None and apply_gradient:
            self.net_g_ema.update()

    def _recurrent_global_skip_flags(
        self, all_skipped: bool, device: torch.device
    ) -> tuple[bool, bool]:
        """``(any rank all-skipped, any rank kept a frame)`` for this microbatch.

        One small all-reduce under DDP, so every rank makes the same choice about
        the GAN/D update and the optimizer step; without DDP, this rank's own."""
        if not (self.opt.dist and torch.distributed.is_initialized()):
            return all_skipped, not all_skipped
        flags = torch.tensor(
            [float(all_skipped), float(not all_skipped)], device=device
        )
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
        any_skipped, any_kept = flags.tolist()
        return any_skipped > 0, any_kept > 0

    @staticmethod
    def zero_param_touch(net: nn.Module, device: torch.device) -> Tensor:
        """A zero that depends on every trainable parameter of ``net``, so a
        backward through it gives each one a (zero) gradient."""
        params = [p for p in net.parameters() if p.requires_grad]
        if not params:
            return torch.zeros((), device=device)
        return torch.stack([p.reshape(-1)[0] for p in params]).sum() * 0.0

    def _d_grad_penalty(self, img: Tensor) -> Tensor:
        """The gradient penalty of net_d at ``img`` (R1 for real images, R2 for
        generated ones): see ``input_gradient_penalty``."""
        assert self.net_d is not None
        assert self.scaler_d is not None
        # a float32 leaf of its own (the generator's output can be fp16, or an
        # inference tensor when only the discriminator trains)
        inp = img.detach().to(torch.float32, copy=True).requires_grad_(True)
        # Never fp16: the double backward of a trained discriminator overflows
        # fp16 at any loss scale that keeps the first backward from underflowing,
        # and each skipped step lowers the GradScaler's scale until the penalty
        # reads 0 and then NaN. bf16 has fp32's range and needs no scaling; GPUs
        # without it run the penalty in fp32.
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_amp and self.d_penalty_bf16,
        ):
            pred = self.net_d(inp)
        if not isinstance(pred, Tensor):
            raise TypeError(
                "r1_weight/r2_weight need a discriminator that returns one tensor, "
                f"got {type(pred).__name__}. Set them to 0 for this discriminator."
            )
        return input_gradient_penalty(pred, inp)

    def _train_step(
        self, inputs: dict[str, Tensor], apply_gradient: bool, d_reg: bool = False
    ) -> TrainStepOutputs:
        """Forward, backward and, with ``apply_gradient``, the optimizer step for one
        batch. It does only GPU work so that it can be recorded as a CUDA graph: state
        kept between steps is updated in place and the losses stay on the GPU.

        With ``d_reg``, the discriminator's update also gets the R1/R2 gradient
        penalties.
        """
        # https://github.com/Corpsecreate/neosr/blob/2ee3e7fe5ce485e070744158d4e31b8419103db0/neosr/models/default.py#L328
        assert self.scaler_d is not None
        assert self.scaler_g is not None
        lq_rgb = inputs["lq"]
        gt = inputs["gt"]
        real_hr = inputs.get("real_hr")
        # a look-ahead generator's last frames are input only: losses see the
        # frames it outputs
        rec_look = (
            self._recurrent_lookahead if self.is_recurrent and gt.ndim == 5 else 0
        )
        if rec_look:
            gt = gt[:, : gt.shape[1] - rec_look]
        # replaying a CUDA graph needs the gradient tensors to stay allocated, and
        # GradSync keeps them as views into its flat buffers
        set_to_none = not self._graph_step_active and self.grad_sync is None
        if self.grad_sync is not None:
            self.grad_sync.sync_buffers(self.get_bare_model(self.net_g))
            if self.net_d is not None:
                self.grad_sync.sync_buffers(self.get_bare_model(self.net_d))

        skip_d_update = False
        rec_skip_gan = False

        # With reuse_d_fake_forward, the generator's GAN loss runs D on a detached copy
        # of the output with D's parameters trainable, and D's update reuses that
        # forward for its fake term. The generator then gets its GAN gradient through
        # the copy (see the backward below).
        reuse_fake = (
            self.reuse_d_fake_forward
            and self.net_d is not None
            and self.optimizer_d is not None
            and self.optimizer_g is not None
            and "l_g_gan" in self.losses
        )
        d_fake_in: Tensor | None = None
        d_fake_pred: Tensor | None = None
        d_real_pred: Tensor | None = None
        l_g_gan_term: Tensor | None = None

        # optimize net_d
        if self.net_d is not None:
            for p in self.net_d.parameters():
                p.requires_grad = reuse_fake

        loss_dict: dict[str, Tensor | float] = OrderedDict()
        l_g_finite: Tensor | None = None

        lq = rgb2pixelformat_pt(
            lq_rgb, self.opt.input_pixel_format
        )  # lq: input_pixel_format
        if rec_look:
            lq_rgb = lq_rgb[:, : gt.shape[1]]

        is_temporal_seq = gt.ndim == 5
        if is_temporal_seq:
            b_size, k_frames = gt.shape[0], gt.shape[1]
            clip_size = lq.shape[1] - k_frames + 1
            assert clip_size >= 1, (
                f"Expected lq temporal length ({lq.shape[1]}) >= gt temporal length ({k_frames})"
            )
            mid_frame = k_frames // 2
            gt_spatial = gt[:, mid_frame]
            lq_center_window = lq[:, mid_frame : mid_frame + clip_size]
            lq_center_rgb = lq_rgb[:, mid_frame + clip_size // 2]
        else:
            b_size, k_frames, clip_size, mid_frame = gt.shape[0], 1, 1, 0
            gt_spatial = gt
            lq_center_window = lq
            lq_center_rgb = (
                lq_rgb[:, lq_rgb.shape[1] // 2] if lq_rgb.ndim == 5 else lq_rgb
            )

        # one random window per step for the aux losses and both D terms (aux_crop.py)
        window = aux_window(self.aux_crop_size, gt_spatial)

        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            if self.optimizer_g is not None:
                output_seq: Tensor | None = None
                rec_flat_out: Tensor | None = None
                rec_flat_gt: Tensor | None = None
                rec_all_skipped: bool = False
                # Sequential-unroll branch for causal recurrent VSR
                if self.is_recurrent and lq.ndim == 5:
                    slot_key = self._recurrent_slot_key or (0,)
                    prev_state = self._recurrent_train_states.get(slot_key)
                    if prev_state is not None and prev_state.h.shape[0] != lq.shape[0]:
                        prev_state = None
                    raw_seq, next_state = self.net_g(
                        lq,
                        state=prev_state,
                        reset_mask=self._recurrent_reset_mask,
                        skip_mask=self._recurrent_skip_mask,
                        cut_mask=self._recurrent_cut_mask,
                        use_checkpoint=True,
                        return_state=True,
                        cam_flow=self._recurrent_cam_flow,
                        **(
                            {"layer_flow": self._recurrent_layer_flow}
                            if self._recurrent_layer_flow is not None
                            else {}
                        ),
                        **({"n_out": gt.shape[1]} if rec_look else {}),
                    )
                    self._recurrent_train_states[slot_key] = next_state.detach()
                    if rec_look:  # the losses below see the output frames only
                        n_o = raw_seq.shape[1]
                        for name in (
                            "_recurrent_reset_mask",
                            "_recurrent_skip_mask",
                            "_recurrent_cut_mask",
                            "_recurrent_cam_flow",
                            "_recurrent_layer_flow",
                        ):
                            v = getattr(self, name)
                            if v is not None:
                                setattr(self, name, v[:, :n_o])
                    b_r, t_r = raw_seq.shape[0], raw_seq.shape[1]
                    gt_r = (
                        gt
                        if gt.ndim == 5
                        else gt.unsqueeze(1).expand(-1, t_r, -1, -1, -1)
                    )
                    out_flat_all = pixelformat2rgb_pt(
                        raw_seq.reshape(b_r * t_r, *raw_seq.shape[2:]),
                        gt_r.reshape(b_r * t_r, *gt_r.shape[2:]),
                        self.opt.output_pixel_format,
                    )
                    output_seq = out_flat_all.reshape(b_r, t_r, *out_flat_all.shape[1:])
                    # Pick the last non-skipped frame per slot for GAN / aux-crop / neg-weight losses,
                    # excluding slots that have zero kept frames in this window.
                    gt_flat_all = gt_r.reshape(b_r * t_r, *gt_r.shape[2:])
                    if self._recurrent_skip_mask is not None and bool(
                        self._recurrent_skip_mask.any()
                    ):
                        sm = self._recurrent_skip_mask
                        keep_2d = ~sm
                        slot_has_kept = keep_2d.any(dim=1)
                        if not bool(slot_has_kept.any()):
                            rec_all_skipped = True
                            output = output_seq[:, -1]
                            gt_spatial = gt_r[:, -1]
                            lq_center_rgb = lq_rgb[:, -1]
                        else:
                            t_idx = (
                                torch.arange(t_r, device=sm.device)
                                .unsqueeze(0)
                                .expand(b_r, t_r)
                            )
                            last_idx = (
                                torch.where(keep_2d, t_idx, torch.zeros_like(t_idx))
                                .max(dim=1)
                                .values
                            )
                            valid_slots = torch.nonzero(
                                slot_has_kept, as_tuple=False
                            ).squeeze(1)
                            output = output_seq[valid_slots, last_idx[valid_slots]]
                            gt_spatial = gt_r[valid_slots, last_idx[valid_slots]]
                            lq_center_rgb = lq_rgb[valid_slots, last_idx[valid_slots]]
                            keep_flat = keep_2d.reshape(b_r * t_r)
                            rec_flat_out = out_flat_all[keep_flat]
                            rec_flat_gt = gt_flat_all[keep_flat]
                    else:
                        output = output_seq[:, -1]
                        gt_spatial = gt_r[:, -1]
                        lq_center_rgb = lq_rgb[:, -1]
                        rec_flat_out = out_flat_all
                        rec_flat_gt = gt_flat_all
                    # Skips differ per rank, so under DDP every decision that changes
                    # which collectives run is taken from all ranks' flags: if any
                    # rank's microbatch is all-skipped, every rank leaves out the GAN
                    # term and the D update for it (D's forwards and backwards then
                    # match), and the update steps only if some rank kept a frame.
                    rec_skip_gan, rec_any_kept = self._recurrent_global_skip_flags(
                        rec_all_skipped, output.device
                    )
                    self._recurrent_update_kept |= rec_any_kept
                    if rec_skip_gan:
                        skip_d_update = True
                        reuse_fake = False
                # Without a temporal loss only the center frame is used, so the
                # generator runs on its window alone, not on all k_frames windows.
                elif is_temporal_seq and not self.has_temporal_loss:
                    output = pixelformat2rgb_pt(
                        self.net_g(lq_center_window),
                        gt_spatial,
                        self.opt.output_pixel_format,
                    )
                elif is_temporal_seq:
                    lq_windows = torch.stack(
                        [lq[:, t : t + clip_size] for t in range(k_frames)], dim=1
                    )
                    lq_flat = lq_windows.reshape(
                        b_size * k_frames, clip_size, *lq.shape[2:]
                    )
                    gt_flat = gt.reshape(b_size * k_frames, *gt.shape[2:])
                    output_flat = pixelformat2rgb_pt(
                        self.net_g(lq_flat), gt_flat, self.opt.output_pixel_format
                    )
                    output_seq = output_flat.reshape(
                        b_size, k_frames, *output_flat.shape[1:]
                    )
                    output = output_seq[:, mid_frame]
                else:
                    output = self.net_g(lq)  # output: output_pixel_format
                    output = pixelformat2rgb_pt(
                        output, gt_spatial, self.opt.output_pixel_format
                    )  # output: rgb

                assert isinstance(output, Tensor)
                l_g_total = torch.zeros((), device=output.device)
                # the losses other than the reused GAN term, for the backward below
                l_g_rest = torch.zeros((), device=output.device) if reuse_fake else None

                lq_target = None

                for label, loss in [] if rec_all_skipped else self.losses.items():
                    if rec_skip_gan and label == "l_g_gan":
                        continue
                    is_temporal_loss = bool(getattr(loss, "is_temporal", False))

                    if getattr(loss, "needs_cam_flow", False):
                        cf = self._recurrent_cam_flow
                        if output_seq is None or cf is None or gt.ndim != 5:
                            l_g_loss = torch.zeros((), device=output.device)
                        else:
                            if self._recurrent_reset_mask is not None:
                                # a reset starts a new stream: no flow from the step before
                                cf = cf.clone()
                                cf[..., 0] = cf[..., 0] * (
                                    ~self._recurrent_reset_mask
                                ).to(cf.dtype)
                            if self._recurrent_skip_mask is not None:
                                sm = self._recurrent_skip_mask
                                cf = cf.clone()
                                cf[:, 1:, 0] = cf[:, 1:, 0] * (
                                    ~(sm[:, 1:] | sm[:, :-1])
                                ).to(cf.dtype)
                            lf = self._recurrent_layer_flow
                            if lf is not None:
                                live = torch.ones_like(lf[:, :, 2, 0, 0])
                                if self._recurrent_reset_mask is not None:
                                    live = live * (~self._recurrent_reset_mask).to(
                                        lf.dtype
                                    )
                                if self._recurrent_skip_mask is not None:
                                    sm = self._recurrent_skip_mask
                                    live[:, 1:] = live[:, 1:] * (
                                        ~(sm[:, 1:] | sm[:, :-1])
                                    ).to(lf.dtype)
                                lf = lf.clone()
                                lf[:, :, 2] = lf[:, :, 2] * live[..., None, None]
                                l_g_loss = loss(
                                    output_seq, gt, cf, self.opt.scale, layer_flow=lf
                                )
                            else:
                                l_g_loss = loss(output_seq, gt, cf, self.opt.scale)
                    elif is_temporal_loss:
                        if output_seq is None:
                            raise ValueError(
                                f"Temporal loss '{label}' requires 5D sequence targets "
                                "(B, T, C, H, W). For PairedVideoDataset, set "
                                "datasets.train.temporal_window >= 2."
                            )
                        if (
                            self.is_recurrent
                            and self._recurrent_skip_mask is not None
                            and bool(self._recurrent_skip_mask.any())
                        ):
                            # Drop skipped steps per slot and concatenate the remaining
                            # frames into one sequence so the anchor -> post-hold
                            # transition stays supervised (with velocity, accel, FFT).
                            sm = self._recurrent_skip_mask
                            b_t = sm.shape[0]
                            slot_losses: list[Tensor | dict[str, Tensor]] = []
                            for bi in range(b_t):
                                kept = ~sm[bi]
                                if int(kept.sum().item()) >= 2:
                                    slot_losses.append(
                                        loss(
                                            output_seq[bi : bi + 1, kept],
                                            gt[bi : bi + 1, kept],
                                        )
                                    )
                            if not slot_losses:
                                l_g_loss = torch.zeros((), device=output_seq.device)
                            elif isinstance(slot_losses[0], dict):
                                keys = slot_losses[0].keys()
                                l_g_loss = {
                                    k: sum(r[k] for r in slot_losses) / len(slot_losses)  # type: ignore[index,misc]
                                    for k in keys
                                }
                            else:
                                l_g_loss = sum(slot_losses) / len(slot_losses)  # type: ignore[arg-type]
                        else:
                            l_g_loss = loss(output_seq, gt)
                    else:
                        target = gt_spatial

                        if loss.loss_weight < 0:
                            if lq_target is None:
                                with torch.inference_mode():
                                    lq_target = torch.clamp(
                                        F.interpolate(
                                            lq_center_rgb,
                                            scale_factor=self.opt.scale,
                                            mode="bicubic",
                                            antialias=True,
                                        ),
                                        0,
                                        1,
                                    )
                            target = lq_target

                        if label == "l_g_gan":
                            assert self.net_d is not None
                            if reuse_fake:
                                # full size, so the gradient handed back to output in
                                # the backward below has output's shape
                                d_fake_in = output.detach().requires_grad_(True)
                                d_fake_pred = self.net_d(
                                    apply_window(d_fake_in, window)
                                )
                                fake_g_pred = d_fake_pred
                            else:
                                fake_g_pred = self.net_d(apply_window(output, window))
                            if getattr(loss, "is_relativistic", False):
                                real_in = apply_window(
                                    real_hr if real_hr is not None else gt_spatial,
                                    window,
                                )
                                if reuse_fake:
                                    # Reuse this real forward for D's update too
                                    # (net_d params already have requires_grad=True,
                                    # and ref is detached for G's loss).
                                    real_pred: Tensor = self.net_d(real_in)
                                    d_real_pred = real_pred
                                    real_g_pred = real_pred.detach()
                                else:
                                    with torch.no_grad():
                                        real_g_pred = self.net_d(real_in)
                                l_g_loss = loss(
                                    fake_g_pred,
                                    True,
                                    is_disc=False,
                                    ref=real_g_pred,
                                )
                            else:
                                l_g_loss = loss(fake_g_pred, True, is_disc=False)

                            if self.adaptive_d:
                                l_g_gan_now = l_g_loss.detach()
                                if self.opt.dist and torch.distributed.is_initialized():
                                    # Every rank must make the same skip decision, or
                                    # D's collectives fall out of step: follow the mean
                                    # GAN loss over ranks, not this rank's own.
                                    l_g_gan_now = l_g_gan_now.clone()
                                    torch.distributed.all_reduce(l_g_gan_now)
                                    l_g_gan_now /= torch.distributed.get_world_size()
                                l_g_gan_ema = (
                                    self.adaptive_d_ema_decay * self.l_g_gan_ema
                                    + (1 - self.adaptive_d_ema_decay) * l_g_gan_now
                                )

                                if (
                                    l_g_gan_ema
                                    > self.l_g_gan_ema * self.adaptive_d_threshold
                                ):
                                    skip_d_update = True
                                    self.optimizers_skipped[1] = True
                                    # print(current_iter, "skip_d_update")

                                self.l_g_gan_ema = l_g_gan_ema

                        elif label == "l_g_ldl":
                            if self.is_recurrent:
                                raise ValueError(
                                    "LDL loss (l_g_ldl) is not supported with recurrent models."
                                )
                            assert self.net_g_ema is not None, (
                                "ema_decay must be enabled for LDL loss"
                            )
                            with torch.inference_mode():
                                output_ema = pixelformat2rgb_pt(
                                    self.net_g_ema(lq_center_window),
                                    gt_spatial,
                                    self.opt.output_pixel_format,
                                )
                            l_g_loss = loss(output, output_ema, target)
                        elif label in self._aux_crop_labels:
                            l_g_loss = loss(
                                apply_window(output, window),
                                apply_window(target, window),
                            )
                        elif (
                            rec_flat_out is not None
                            and rec_flat_gt is not None
                            and loss.loss_weight >= 0
                        ):
                            l_g_loss = loss(rec_flat_out, rec_flat_gt)
                        else:
                            l_g_loss = loss(output, target)

                    if isinstance(l_g_loss, dict):
                        for sublabel, loss_val in l_g_loss.items():
                            # comparing a tensor here would sync with the GPU
                            if isinstance(loss_val, Tensor) or loss_val > 0:
                                weighted_loss_val = loss_val * abs(loss.loss_weight)
                                l_g_total += weighted_loss_val
                                if l_g_rest is not None:
                                    l_g_rest += weighted_loss_val
                                loss_dict[f"{label}_{sublabel}"] = weighted_loss_val
                    else:
                        weighted_l_g_loss = l_g_loss * abs(loss.loss_weight)
                        l_g_total += weighted_l_g_loss
                        if l_g_rest is not None:
                            if label == "l_g_gan":
                                l_g_gan_term = weighted_l_g_loss
                            else:
                                l_g_rest += weighted_l_g_loss
                        loss_dict[label] = weighted_l_g_loss

                # Auxiliary losses exposed by the generator itself (e.g. TFDAT
                # optical flow supervision). The arch computes and weights them
                # during its forward pass; anything it returns here is already
                # weighted and annealed.
                get_aux_losses = getattr(
                    self.get_bare_model(self.net_g), "get_aux_losses", None
                )
                if callable(get_aux_losses):
                    aux_arg = None if self._graph_step_active else self.current_iter
                    aux_losses = get_aux_losses(aux_arg)
                    if isinstance(aux_losses, dict):
                        for aux_label, aux_loss in aux_losses.items():
                            l_g_total += aux_loss
                            loss_dict[aux_label] = aux_loss

                # Under DDP every G parameter must get a gradient in every backward:
                # with skipped frames, the recurrent gates (and some backbone
                # weights) reach only the carried state, not the loss, and DDP then
                # never finishes its reduction (or hangs a rank that skipped fewer).
                if self.is_recurrent and self.opt.dist:
                    touch = self.zero_param_touch(self.net_g, output.device)
                    l_g_total = l_g_total + touch
                    if l_g_rest is not None:
                        l_g_rest = l_g_rest + touch

                # A non-finite loss makes the grads non-finite, and the GradScaler then
                # skips the optimizer step on the GPU. check_nonfinite_losses()
                # reads the streak back at the log interval.
                l_g_backward, l_g_finite = guard_nonfinite(l_g_total / self.accum_iters)
                self.window_finite.logical_and_(l_g_finite)
                if apply_gradient:
                    self.update_finite.copy_(self.window_finite)
                    self.nonfinite_streak.add_(1).mul_(~self.update_finite)
                    self.nonfinite_steps.add_(~self.update_finite)
                    self.window_finite.fill_(True)

                # add total generator loss for tensorboard tracking
                loss_dict["l_g_total"] = l_g_total

                # D's parameters are trainable here, so the plain backward would
                # give them gradients from the generator's loss
                assert not reuse_fake or l_g_gan_term is not None, (
                    "reuse_d_fake_forward needs l_g_gan to return a tensor"
                )
                if rec_all_skipped:
                    loss_dict["rec_skipped_batch"] = torch.ones(
                        (), device=output.device
                    )
                if not l_g_backward.requires_grad:
                    # Nothing trainable in this microbatch (all-skipped, single
                    # process): no backward. Under DDP the touch term above keeps
                    # one, so every rank runs the same collectives.
                    pass
                elif l_g_gan_term is not None:
                    assert d_fake_in is not None and l_g_rest is not None
                    # The same gradients as backward() of the guarded total, in two
                    # parts. autograd.grad takes the GAN term only down to the
                    # detached copy, so D's parameters get no gradient from it, and
                    # keeps the D graph for D's fake term. The backward below then
                    # feeds that gradient into output, together with the other
                    # losses, and frees the generator's graph as usual.
                    guard = (
                        torch.where(l_g_finite, 1.0, float("nan")) / self.accum_iters
                    )
                    (grad_fake,) = torch.autograd.grad(
                        self.scaler_g.scale(l_g_gan_term * guard),
                        d_fake_in,
                        retain_graph=True,
                    )
                    # D's fake-term backward would otherwise store an output-sized
                    # gradient on the copy that nothing reads
                    d_fake_in.requires_grad_(False)
                    # hand grad_fake to output directly, with the other losses
                    roots: list[Tensor] = [output]
                    root_grads: list[Tensor | None] = [grad_fake]
                    scaled_rest = self.scaler_g.scale(l_g_rest * guard)
                    if scaled_rest.requires_grad:
                        roots.append(scaled_rest)
                        root_grads.append(None)
                    torch.autograd.backward(roots, root_grads)
                else:
                    self.scaler_g.scale(l_g_backward).backward()

                if apply_gradient:
                    g_grads = [
                        p.grad for p in self.net_g.parameters() if p.grad is not None
                    ]
                    rec_update_empty = (
                        self.is_recurrent
                        and lq.ndim == 5
                        and not self._recurrent_update_kept
                    )
                    self._recurrent_update_kept = False
                    if rec_update_empty:
                        # No rank kept a frame in this update: the gradients are
                        # all zero (DDP's touch term), so stepping would only apply
                        # weight decay and momentum.
                        self.optimizer_g.zero_grad(set_to_none=set_to_none)
                    if g_grads and not rec_update_empty:
                        if self.grad_sync is not None:
                            self.grad_sync.all_reduce_grads(
                                self.get_bare_model(self.net_g)
                            )
                        self.scaler_g.unscale_(self.optimizer_g)
                        # compute the norm once with foreach kernels and reuse it for clipping
                        grad_norm_g = get_total_norm(
                            g_grads,
                            foreach=True,
                        ).detach()

                        loss_dict["grad_norm_g"] = grad_norm_g

                        if self.grad_clip:
                            clip_grads_with_norm_(
                                self.net_g.parameters(),
                                self.grad_clip_max_norm,
                                grad_norm_g,
                                foreach=True,
                            )

                        self.scaler_g.step(self.optimizer_g)
                        update_grad_scaler(self.scaler_g, self.use_loss_scaling)
                        loss_dict["scale_g"] = grad_scaler_scale(self.scaler_g)
                        self.optimizer_g.zero_grad(set_to_none=set_to_none)
                    else:
                        loss_dict["grad_norm_g"] = torch.tensor(
                            0.0, device=output.device
                        )
            else:
                with torch.inference_mode():
                    output = self.net_g(
                        lq_rgb[:, mid_frame : mid_frame + clip_size]
                        if is_temporal_seq
                        else lq_rgb
                    )
                    assert isinstance(output, Tensor)

        cri_gan = self.losses.get("l_g_gan")

        if (
            self.net_d is not None
            and cri_gan is not None
            and self.optimizer_d is not None
            and not skip_d_update
        ):
            # optimize net_d
            for p in self.net_d.parameters():
                p.requires_grad = True

            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                # real
                # When ECO is active, gt is the teacher/HR mixup target for
                # fidelity losses; D must see the pre-ECO real HR to stay
                # anchored to the true distribution. real_hr is None when
                # ECO is off, falling back to gt (normal behavior).
                real_d_pred = (
                    d_real_pred
                    if d_real_pred is not None
                    else self.net_d(
                        apply_window(
                            real_hr if real_hr is not None else gt_spatial, window
                        )
                    )
                )
                # fake: the same values and D weights as the generator's GAN loss saw,
                # since optimizer_d hasn't stepped since then
                fake_d_pred = (
                    d_fake_pred
                    if d_fake_pred is not None
                    else self.net_d(apply_window(output.detach(), window))
                )
                if getattr(cri_gan, "is_relativistic", False):
                    l_d_real = cri_gan(
                        real_d_pred, True, is_disc=True, ref=fake_d_pred.detach()
                    )
                    l_d_fake = cri_gan(
                        fake_d_pred, False, is_disc=True, ref=real_d_pred.detach()
                    )
                else:
                    l_d_real = cri_gan(real_d_pred, True, is_disc=True)
                    l_d_fake = cri_gan(fake_d_pred, False, is_disc=True)
                loss_dict["l_d_real"] = l_d_real
                loss_dict["out_d_real"] = torch.mean(real_d_pred.detach())
                loss_dict["l_d_fake"] = l_d_fake
                loss_dict["out_d_fake"] = torch.mean(fake_d_pred.detach())

            self.scaler_d.scale((l_d_real + l_d_fake) / self.accum_iters).backward()

            if d_reg:
                # One penalty at a time, each with its own backward into the same
                # .grad, so only one double-backward graph is alive at once. The
                # penalty is scaled by the interval to make up for the updates
                # without it.
                reg_scale = self.d_reg_interval / self.accum_iters
                if self.d_r1_weight > 0:
                    l_d_r1 = (0.5 * self.d_r1_weight) * self._d_grad_penalty(
                        apply_window(
                            real_hr if real_hr is not None else gt_spatial, window
                        )
                    )
                    loss_dict["l_d_r1"] = l_d_r1.detach()
                    self.scaler_d.scale(l_d_r1 * reg_scale).backward()
                    del l_d_r1
                if self.d_r2_weight > 0:
                    l_d_r2 = (0.5 * self.d_r2_weight) * self._d_grad_penalty(
                        apply_window(output, window)
                    )
                    loss_dict["l_d_r2"] = l_d_r2.detach()
                    self.scaler_d.scale(l_d_r2 * reg_scale).backward()
                    del l_d_r2

            if apply_gradient:
                if self.grad_sync is not None:
                    self.grad_sync.all_reduce_grads(self.get_bare_model(self.net_d))
                self.scaler_d.unscale_(self.optimizer_d)
                grad_norm_d = get_total_norm(
                    [p.grad for p in self.net_d.parameters() if p.grad is not None],
                    foreach=True,
                ).detach()

                loss_dict["grad_norm_d"] = grad_norm_d

                if self.grad_clip:
                    clip_grads_with_norm_(
                        self.net_d.parameters(),
                        self.grad_clip_max_norm,
                        grad_norm_d,
                        foreach=True,
                    )
                self.scaler_d.step(self.optimizer_d)
                update_grad_scaler(self.scaler_d, self.use_loss_scaling)
                loss_dict["scale_d"] = grad_scaler_scale(self.scaler_d)
                self.optimizer_d.zero_grad(set_to_none=set_to_none)
                # adaptive_d may have skipped the previous D update
                self.optimizers_skipped[-1] = False
        elif (
            self.net_d is not None
            and cri_gan is not None
            and self.optimizer_d is not None
            and rec_skip_gan
            and apply_gradient
        ):
            # Every rank left D out of this (last) microbatch. D's gradients from the
            # update's earlier microbatches still need their step, and under DDP
            # their all-reduce: those backwards ran under no_sync, and the one that
            # would have synced them was this microbatch's.
            d_grads = [p.grad for p in self.net_d.parameters() if p.grad is not None]
            if d_grads:
                if self.grad_sync is not None:
                    self.grad_sync.all_reduce_grads(self.get_bare_model(self.net_d))
                elif self.opt.dist and isinstance(self.net_d, DistributedDataParallel):
                    world = torch.distributed.get_world_size()
                    for g in d_grads:
                        torch.distributed.all_reduce(g)
                        g.div_(world)
                self.scaler_d.unscale_(self.optimizer_d)
                grad_norm_d = get_total_norm(d_grads, foreach=True).detach()
                loss_dict["grad_norm_d"] = grad_norm_d
                if self.grad_clip:
                    clip_grads_with_norm_(
                        self.net_d.parameters(),
                        self.grad_clip_max_norm,
                        grad_norm_d,
                        foreach=True,
                    )
                self.scaler_d.step(self.optimizer_d)
                update_grad_scaler(self.scaler_d, self.use_loss_scaling)
                loss_dict["scale_d"] = grad_scaler_scale(self.scaler_d)
                self.optimizer_d.zero_grad(set_to_none=set_to_none)
                self.optimizers_skipped[-1] = False

        # detached, so the autograd graph of this step is freed now
        loss_dict = {
            k: v.detach() if isinstance(v, Tensor) else v for k, v in loss_dict.items()
        }
        return loss_dict, l_g_finite, output.detach()

    def infer_tiled(self, net: nn.Module, lq: torch.Tensor) -> torch.Tensor:
        assert self.opt.val is not None
        tile_size = self.opt.val.tile_size
        tile_overlap = self.opt.val.tile_overlap
        scale = self.opt.scale

        b, c, h, w = lq.shape
        assert b == 1, "Only batch size 1 is supported for tiled inference"

        if h <= tile_size and w <= tile_size:
            with torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                return net(lq)

        pad_h = (tile_size - (h % tile_size)) % tile_size if h > tile_size else 0
        pad_w = (tile_size - (w % tile_size)) % tile_size if w > tile_size else 0

        lq = torch.nn.functional.pad(lq, (0, pad_w, 0, pad_h), mode="reflect")
        _, _, h_pad, w_pad = lq.shape

        output = torch.zeros((1, c, h_pad * scale, w_pad * scale), device=lq.device)
        weight_map = torch.zeros_like(output)

        hr_tile = tile_size * scale
        wy = torch.linspace(0, 1, hr_tile, device=lq.device)
        wx = torch.linspace(0, 1, hr_tile, device=lq.device)
        wy = 1 - torch.abs(wy - 0.5) * 2
        wx = 1 - torch.abs(wx - 0.5) * 2
        weight = torch.outer(wy, wx).unsqueeze(0).unsqueeze(0)

        stride = tile_size - tile_overlap
        tiles_y = max(1, (h_pad - tile_overlap + stride - 1) // stride)
        tiles_x = max(1, (w_pad - tile_overlap + stride - 1) // stride)

        for y in range(tiles_y):
            for x in range(tiles_x):
                in_y0 = y * stride
                in_x0 = x * stride
                in_y1 = min(in_y0 + tile_size, h_pad)
                in_x1 = min(in_x0 + tile_size, w_pad)

                lq_patch = lq[:, :, in_y0:in_y1, in_x0:in_x1]

                ph, pw = lq_patch.shape[-2:]
                pad_bottom = max(tile_size - ph, 0) if ph < tile_size else 0
                pad_right = max(tile_size - pw, 0) if pw < tile_size else 0

                if pad_bottom > 0 or pad_right > 0:
                    pad_bottom = min(pad_bottom, ph - 1)
                    pad_right = min(pad_right, pw - 1)
                    lq_patch = torch.nn.functional.pad(
                        lq_patch,
                        (0, pad_right, 0, pad_bottom),
                        mode="reflect",
                    )

                out_patch = net(lq_patch)
                out_patch = out_patch[:, :, : ph * scale, : pw * scale]
                w_patch = weight[:, :, : ph * scale, : pw * scale]

                out_y0 = in_y0 * scale
                out_x0 = in_x0 * scale
                out_y1 = out_y0 + ph * scale
                out_x1 = out_x0 + pw * scale

                output[:, :, out_y0:out_y1, out_x0:out_x1] += out_patch * w_patch
                weight_map[:, :, out_y0:out_y1, out_x0:out_x1] += w_patch

        out_final = output / weight_map.clamp(min=1e-6)
        return out_final[:, :, : h * scale, : w * scale]

    def _inference_net(self) -> nn.Module:
        """The network test() runs: the EMA model if there is one, without a
        DDP or DataParallel wrapper."""
        net = self.net_g_ema if self.net_g_ema is not None else self.net_g
        # Validation runs on rank 0 only, so it must not go through the DDP
        # wrapper, whose forward syncs buffers with the other ranks.
        # DataParallel would build new replicas on every forward, so DIS2 would
        # fuse on each replica and never reuse the cache of the bare module;
        # validation images are batch 1 and only reach one GPU anyway.
        if isinstance(net, DataParallel | DistributedDataParallel):
            net = net.module
        return net

    def _inference_cache(self, net: nn.Module) -> AbstractContextManager[Any]:
        """The arch's ``cache_rep_params`` context (DIS2) for a stretch in which the
        weights don't change: one test() call (every tile reuses the fused kernels)
        or a whole validation pass (every image does).
        Compiled models are left alone, since the cache is Python-side state."""
        inner: object = net.ema_model if isinstance(net, EMA) else net
        if isinstance(inner, DataParallel | DistributedDataParallel):
            inner = inner.module
        if isinstance(inner, torch._dynamo.OptimizedModule):  # noqa: SLF001
            return nullcontext()
        cache = getattr(inner, "cache_rep_params", None)
        if callable(cache):
            return cast(AbstractContextManager[Any], cache())
        return nullcontext()

    def test(self) -> None:
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            if self.optimizers_schedule_free and self.optimizers_schedule_free[0]:
                assert self.optimizer_g is not None
                self.optimizer_g.eval()  # pyright: ignore[reportAttributeAccessIssue]

            assert self.lq is not None

            lq = rgb2pixelformat_pt(
                self.lq, self.opt.input_pixel_format
            )  # lq: input_pixel_format

            net = self._inference_net()
            net.eval()

            assert self.opt.val is not None
            with torch.inference_mode(), self._inference_cache(net):
                if self.is_recurrent:
                    if self._recurrent_scene_key != self._recurrent_val_scene:
                        self._recurrent_val_state = None
                        self._recurrent_val_scene = self._recurrent_scene_key
                    if lq.ndim == 4:
                        lq_step = lq.unsqueeze(1)
                    elif lq.shape[1] > 1:
                        mid = lq.shape[1] // 2
                        lq_step = lq[:, mid : mid + 1]
                    else:
                        lq_step = lq
                    y_seq, self._recurrent_val_state = net(
                        lq_step,
                        state=self._recurrent_val_state,
                        return_state=True,
                    )
                    tmp_out = y_seq[:, -1]
                elif self.opt.val.tile_size > 0:
                    tmp_out = self.infer_tiled(net, lq)
                else:
                    tmp_out = net(lq)
                self.output = pixelformat2rgb_pt(
                    tmp_out, self.gt, self.opt.output_pixel_format
                )

            # opt.is_train, not self.is_train: nondist_validation sets
            # self.is_train = False while it runs, which would leave net_g in
            # eval mode for the rest of training.
            if self.net_g_ema is None and self.opt.is_train:
                net.train()

            if self.optimizers_schedule_free and self.optimizers_schedule_free[0]:
                assert self.optimizer_g is not None
                self.optimizer_g.train()  # pyright: ignore[reportAttributeAccessIssue]

    def dist_validation(
        self,
        dataloader: DataLoader,
        current_iter: int,
        tb_logger: SummaryWriter | None,
        save_img: bool,
        multi_val_datasets: bool,
    ) -> None:
        if self.opt.rank == 0:
            self.nondist_validation(
                dataloader, current_iter, tb_logger, save_img, multi_val_datasets
            )

    def nondist_validation(
        self,
        dataloader: DataLoader,
        current_iter: int,
        tb_logger: SummaryWriter | None,
        save_img: bool,
        multi_val_datasets: bool,
    ) -> None:
        self._recurrent_val_state = None
        self._recurrent_val_scene = None
        # The weights don't change during a validation pass, so DIS2 fuses its
        # blocks once for every image instead of once per test() call.
        with self._inference_cache(self._inference_net()):
            self._nondist_validation(
                dataloader, current_iter, tb_logger, save_img, multi_val_datasets
            )

    def _nondist_validation(
        self,
        dataloader: DataLoader,
        current_iter: int,
        tb_logger: SummaryWriter | None,
        save_img: bool,
        multi_val_datasets: bool,
    ) -> None:
        self.is_train = False

        assert isinstance(dataloader.dataset, BaseDataset)
        assert self.opt.val is not None
        assert self.opt.path.visualization is not None

        dataset_name = dataloader.dataset.opt.name

        if self.with_metrics:
            assert self.opt.val.metrics is not None
            if len(self.metric_results) == 0:  # only execute in the first run
                self.metric_results: dict[str, Any] = dict.fromkeys(
                    self.opt.val.metrics.keys(), 0
                )
            # initialize the best metric results for each dataset_name (supporting multiple validation datasets)
            self._initialize_best_metric_results(
                dataset_name,
                val_dataset_identity(dataloader.dataset.opt, len(dataloader.dataset)),
            )
        # zero self.metric_results
        if self.with_metrics:
            self.metric_results = dict.fromkeys(self.metric_results, 0)

        metric_data = {}
        pbar = None
        if self.use_pbar:
            pbar = tqdm(total=len(dataloader), unit="image")

        logger = get_root_logger()
        if save_img and len(dataloader) > 0:
            logger.info(
                "Saving %d validation images to %s.",
                len(dataloader),
                clickable_file_path(
                    self.opt.path.visualization, "visualization folder"
                ),
            )

        gt_key = "img2"
        run_metrics = self.with_metrics

        for val_data in dataloader:
            img_name = osp.splitext(osp.basename(val_data["lq_path"][0]))[0]
            self.feed_data(val_data)
            self.test()

            visuals = self.get_current_visuals()
            sr_img = tensor2img(
                visuals["result"],
                to_bgr=False,
            )
            metric_data["img"] = sr_img
            if "gt" in visuals:
                gt_img = tensor2img(
                    visuals["gt"],
                    to_bgr=False,
                )
                metric_data[gt_key] = gt_img
                self.gt = None
            # else:
            #     run_metrics = False

            # tentative for out of GPU memory
            self.lq = None
            self.output = None
            torch.cuda.empty_cache()

            save_img_dir = None

            if save_img:
                if self.opt.is_train:
                    if multi_val_datasets:
                        save_img_dir = osp.join(
                            self.opt.path.visualization, f"{dataset_name} - {img_name}"
                        )
                    else:
                        assert dataloader.dataset.opt.dataroot_lq is not None, (
                            "dataroot_lq is required for val set"
                        )
                        lq_path = val_data["lq_path"][0]

                        # multiple root paths are supported, find the correct root path for each lq_path
                        normalized_lq_path = osp.normpath(lq_path)

                        matching_root = None
                        for root in dataloader.dataset.opt.dataroot_lq:
                            normalized_root = osp.normpath(root)
                            if normalized_lq_path.startswith(normalized_root + osp.sep):
                                matching_root = root
                                break

                        if matching_root is None:
                            raise ValueError(
                                f"The lq_path {lq_path} does not match any of the provided dataroot_lq paths."
                            )

                        save_img_dir = osp.join(
                            self.opt.path.visualization,
                            osp.relpath(
                                osp.splitext(lq_path)[0],
                                matching_root,
                            ),
                        )
                    save_img_path = osp.join(
                        save_img_dir, f"{img_name}_{current_iter:06d}.png"
                    )
                elif self.opt.val.suffix:
                    save_img_path = osp.join(
                        self.opt.path.visualization,
                        dataset_name,
                        f"{img_name}_{self.opt.val.suffix}.png",
                    )
                else:
                    save_img_path = osp.join(
                        self.opt.path.visualization,
                        dataset_name,
                        f"{img_name}.png",
                    )
                imwrite(cv2.cvtColor(sr_img, cv2.COLOR_RGB2BGR), save_img_path)
                if (
                    self.opt.is_train
                    and not self.first_val_completed
                    and "lq_path" in val_data
                ):
                    assert save_img_dir is not None
                    lr_img_target_path = osp.join(save_img_dir, f"{img_name}_lr.png")
                    if not os.path.exists(lr_img_target_path):
                        shutil.copy(val_data["lq_path"][0], lr_img_target_path)

            if run_metrics:
                # calculate metrics
                assert self.opt.val.metrics is not None
                for name, opt_ in self.opt.val.metrics.items():
                    result = calculate_metric(metric_data, opt_, self.device)
                    # logger.info("%d %s/%s: %f", current_iter, name, img_name, result)
                    self.metric_results[name] += result
            if pbar is not None:
                pbar.update(1)
                pbar.set_description(f"Test {img_name}")
        if pbar is not None:
            pbar.close()

        if run_metrics:
            for metric in self.metric_results:
                self.metric_results[metric] /= len(dataloader)
                # update the best metric result
                self._update_best_metric_result(
                    dataset_name, metric, self.metric_results[metric], current_iter
                )

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

        self.first_val_completed = True
        self.is_train = True

    def _log_validation_metric_values(
        self, current_iter: int, dataset_name: str, tb_logger: SummaryWriter | None
    ) -> None:
        log_str = f"Validation {dataset_name}\n"
        for metric, value in self.metric_results.items():
            log_str += f"\t # {metric:<5}: {value:7.4f}"
            if len(self.best_metric_results) > 0:
                log_str += (
                    f"\tBest: {self.best_metric_results[dataset_name][metric]['val']:7.4f} @ "
                    f"{self.best_metric_results[dataset_name][metric]['iter']:9,} iter"
                )
            log_str += "\n"

        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(
                    f"metrics/{dataset_name}/{metric}", value, current_iter
                )

    def get_current_visuals(self) -> dict[str, Tensor]:
        assert self.output is not None
        assert self.lq is not None

        out_dict = OrderedDict()
        out_dict["lq"] = self.lq.detach().cpu()
        out_dict["result"] = self.output.detach().cpu()

        if self.gt is not None:
            out_dict["gt"] = self.gt.detach().cpu()
        return out_dict

    def save(
        self,
        epoch: int,
        current_iter: int,
    ) -> None:
        assert self.opt.path.models is not None
        assert self.opt.path.resume_models is not None

        if self.net_g_ema is not None:
            assert isinstance(self.net_g_ema.ema_model, nn.Module)
            self.save_network(
                self.net_g_ema.ema_model,
                "net_g_ema",
                self.opt.path.models,
                current_iter,
                "params_ema",
            )

            self.save_network(
                self.net_g, "net_g", self.opt.path.resume_models, current_iter, "params"
            )
        else:
            self.save_network(
                self.net_g, "net_g", self.opt.path.models, current_iter, "params"
            )

        if self.net_d is not None:
            self.save_network(
                self.net_d, "net_d", self.opt.path.resume_models, current_iter, "params"
            )

        self.save_training_state(epoch, current_iter)
