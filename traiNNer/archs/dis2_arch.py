"""
DIS2: Direct Image Supersampling 2

A faster successor to DIS built around structural reparameterization
(RepVGG / ECBSR / ABPN lineage):

- TRAINING form: every 3x3 conv is an Edge-oriented Convolution Block (ECB)
  with parallel branches (plain 3x3, 1x1, 1x1->3x3 expansion, and
  1x1->Sobel-x / Sobel-y / Laplacian edge extractors, plus identity where
  shapes allow). The extra branches only exist during training.

- INFERENCE form: every ECB collapses algebraically into a single plain
  3x3 conv (switch_to_deploy()), giving a pure conv+PReLU stack. Fuse
  trained checkpoints with tools/fuse_dis2.py in the DIS repo:
  https://github.com/Kim2091/DIS

The deploy graph uses only Conv / PReLU / Add / DepthToSpace / Resize, so
ONNX, TensorRT, and DIS's mpv GLSL converter work unchanged. FP16-safe:
no batchnorm, PReLU activations.

Sizing: depth is the better knob. num_convs buys receptive field as well as
capacity, num_features buys only capacity, and GLSL pass count scales with
ceil(C/4) per layer. Measured in mpv at 2x, 32f/16 renders 1.6x faster than
48f/12 *and* has the larger receptive field (37 vs 29) -- width is the
expensive axis. Widen only after depth stops paying.
depth_multiplier is free at inference: it grows the training-time 1x1->3x3
branch, which collapses into the same plain 3x3 conv regardless, so raising
it adds training capacity at zero deploy cost.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from traiNNer.utils.registry import ARCH_REGISTRY


class SeqConv3x3(nn.Module):
    """A 1x1 conv followed by either a 3x3 conv or a fixed edge filter.

    Collapses to a single 3x3 conv via rep_params(). The training-time
    forward pads the intermediate activation with its bias value so that
    training and fused inference are numerically identical.
    """

    def __init__(
        self,
        seq_type: str,
        in_channels: int,
        out_channels: int,
        depth_multiplier: float = 2.0,
    ) -> None:
        super().__init__()
        self.seq_type = seq_type
        self.in_channels = in_channels
        self.out_channels = out_channels

        if seq_type == "conv1x1-conv3x3":
            self.mid_planes = int(out_channels * depth_multiplier)
            conv0 = nn.Conv2d(in_channels, self.mid_planes, 1)
            assert conv0.bias is not None
            self.k0 = conv0.weight
            self.b0 = conv0.bias
            conv1 = nn.Conv2d(self.mid_planes, out_channels, 3)
            assert conv1.bias is not None
            self.k1 = conv1.weight
            self.b1 = conv1.bias
        else:
            conv0 = nn.Conv2d(in_channels, out_channels, 1)
            assert conv0.bias is not None
            self.k0 = conv0.weight
            self.b0 = conv0.bias

            # learnable per-channel scale on a fixed edge kernel
            self.scale = nn.Parameter(torch.randn(out_channels, 1, 1, 1) * 1e-3)
            self.bias = nn.Parameter(torch.randn(out_channels) * 1e-3)

            mask = torch.zeros(out_channels, 1, 3, 3)
            if seq_type == "conv1x1-sobelx":
                mask[:, 0, 0, 0] = 1.0
                mask[:, 0, 1, 0] = 2.0
                mask[:, 0, 2, 0] = 1.0
                mask[:, 0, 0, 2] = -1.0
                mask[:, 0, 1, 2] = -2.0
                mask[:, 0, 2, 2] = -1.0
            elif seq_type == "conv1x1-sobely":
                mask[:, 0, 0, 0] = 1.0
                mask[:, 0, 0, 1] = 2.0
                mask[:, 0, 0, 2] = 1.0
                mask[:, 0, 2, 0] = -1.0
                mask[:, 0, 2, 1] = -2.0
                mask[:, 0, 2, 2] = -1.0
            elif seq_type == "conv1x1-laplacian":
                mask[:, 0, 0, 1] = 1.0
                mask[:, 0, 1, 0] = 1.0
                mask[:, 0, 1, 2] = 1.0
                mask[:, 0, 2, 1] = 1.0
                mask[:, 0, 1, 1] = -4.0
            else:
                raise ValueError(f"Unknown seq_type: {seq_type}")
            self.register_buffer("mask", mask)
            self.mask: torch.Tensor = mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = F.conv2d(x, self.k0, self.b0)
        # zero-pad, then overwrite the border with the bias value: this makes
        # the two-conv sequence exactly equal to the fused zero-padded 3x3
        y0 = F.pad(y0, (1, 1, 1, 1), "constant", 0)
        b0 = self.b0.view(1, -1, 1, 1)
        y0[:, :, 0:1, :] = b0
        y0[:, :, -1:, :] = b0
        y0[:, :, :, 0:1] = b0
        y0[:, :, :, -1:] = b0

        if self.seq_type == "conv1x1-conv3x3":
            return F.conv2d(y0, self.k1, self.b1)
        return F.conv2d(y0, self.scale * self.mask, self.bias, groups=self.out_channels)

    def rep_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        # follow the module's own device *and* dtype: scratch tensors that
        # default to float32 break fusing a half- or double-precision model
        device, dtype = self.k0.device, self.k0.dtype
        if self.seq_type == "conv1x1-conv3x3":
            # fold the 1x1 into the 3x3: contract over mid channels
            rk = F.conv2d(self.k1, self.k0.permute(1, 0, 2, 3))
            rb = torch.ones(
                1, self.mid_planes, 3, 3, device=device, dtype=dtype
            ) * self.b0.view(1, -1, 1, 1)
            rb = F.conv2d(rb, self.k1).view(-1) + self.b1
        else:
            # The depthwise edge filter only maps channel o to itself, so the
            # fold reduces to per-channel products (no dense [out, out, 3, 3]
            # kernel and no per-channel Python loop, which launched one
            # small kernel per channel on every eval forward):
            #   rk[o, i] = tmp[o] * k0[o, i]
            #   rb[o]    = b0[o] * sum(tmp[o]) + bias[o]
            tmp = self.scale * self.mask  # [out, 1, 3, 3] depthwise
            rk = tmp * self.k0  # [out, 1, 3, 3] * [out, in, 1, 1]
            rb = self.b0 * tmp.sum(dim=(1, 2, 3)) + self.bias
        return rk, rb


class ECB(nn.Module):
    """Edge-oriented Convolution Block: multi-branch during training,
    a single plain 3x3 conv after switch_to_deploy()/rep_params()."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth_multiplier: float = 2.0,
        with_idt: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deploy = deploy
        self.with_idt = with_idt and (in_channels == out_channels)
        # Fused (kernel, bias) reused across eval forwards, only inside
        # DIS2.cache_rep_params(); see there for why it isn't automatic.
        self._cache_rep = False
        self._rep_cache: tuple[torch.Tensor, torch.Tensor] | None = None

        if deploy:
            self.rep_conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        else:
            self.conv3x3 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1)
            self.conv1x1_3x3 = SeqConv3x3(
                "conv1x1-conv3x3", in_channels, out_channels, depth_multiplier
            )
            self.conv1x1_sbx = SeqConv3x3("conv1x1-sobelx", in_channels, out_channels)
            self.conv1x1_sby = SeqConv3x3("conv1x1-sobely", in_channels, out_channels)
            self.conv1x1_lpl = SeqConv3x3(
                "conv1x1-laplacian", in_channels, out_channels
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.rep_conv(x)
        if not self.training:
            # Reuse only without autograd: a cached kernel that carries a
            # graph would be backpropagated through twice.
            if self._cache_rep and not torch.is_grad_enabled():
                if self._rep_cache is None:
                    self._rep_cache = self.rep_params()
                k, b = self._rep_cache
            else:
                k, b = self.rep_params()
            return F.conv2d(x, k, b, padding=1)
        assert self.conv1x1.bias is not None
        y = (
            self.conv3x3(x)
            + F.conv2d(
                x,
                F.pad(self.conv1x1.weight, (1, 1, 1, 1)),
                self.conv1x1.bias,
                padding=1,
            )
            + self.conv1x1_3x3(x)
            + self.conv1x1_sbx(x)
            + self.conv1x1_sby(x)
            + self.conv1x1_lpl(x)
        )
        if self.with_idt:
            y = y + x
        return y

    def train(self, mode: bool = True) -> ECB:
        # A training step changes the weights the cached kernel was fused from.
        # Inside a cache_rep_params() block the weights are fixed by contract, so
        # the eval()/train() toggles around each validation image keep the cache.
        if not self._cache_rep:
            self._rep_cache = None
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        # loading new weights, even inside a cache_rep_params() block
        self._rep_cache = None
        super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self) -> dict[str, Any]:
        # A copy or pickle (deepcopy for an EMA, torch.save) is outside the
        # cache_rep_params() block, so it starts without the cache.
        state = super().__getstate__()
        state["_cache_rep"] = False
        state["_rep_cache"] = None
        return state

    def scale_init_(self, s: float) -> None:
        """Scale this block's output at init by `s` (training form only).

        Only the output-side parameter of each branch is touched, so every
        branch is scaled exactly once and the block's output becomes s*y.
        Used to start the network's residual near zero; see DIS2.__init__.
        """
        if self.deploy:
            raise RuntimeError("scale_init_ requires the training form")
        with torch.no_grad():
            for conv in (self.conv3x3, self.conv1x1):
                assert conv.bias is not None
                conv.weight.mul_(s)
                conv.bias.mul_(s)
            self.conv1x1_3x3.k1.mul_(s)
            self.conv1x1_3x3.b1.mul_(s)
            for branch in (self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl):
                branch.scale.mul_(s)
                branch.bias.mul_(s)

    def rep_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.conv3x3.bias is not None and self.conv1x1.bias is not None
        k = self.conv3x3.weight.clone()
        b = self.conv3x3.bias.clone()

        k += F.pad(self.conv1x1.weight, (1, 1, 1, 1))
        b += self.conv1x1.bias

        for branch in (
            self.conv1x1_3x3,
            self.conv1x1_sbx,
            self.conv1x1_sby,
            self.conv1x1_lpl,
        ):
            rk, rb = branch.rep_params()
            k += rk
            b += rb

        if self.with_idt:
            # identity: +1 at the centre tap of each channel's own kernel
            k[:, :, 1, 1] += torch.eye(
                self.out_channels, device=k.device, dtype=k.dtype
            )
        return k, b

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        k, b = self.rep_params()
        rep_conv = nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1)
        rep_conv.weight.data = k
        assert rep_conv.bias is not None
        rep_conv.bias.data = b
        self.rep_conv = rep_conv
        for attr in (
            "conv3x3",
            "conv1x1",
            "conv1x1_3x3",
            "conv1x1_sbx",
            "conv1x1_sby",
            "conv1x1_lpl",
        ):
            delattr(self, attr)
        self.deploy = True


class DIS2(nn.Module):
    """DIS2: reparameterized plain-conv SR network.

    Args:
        in_channels: Input image channels (3 for RGB, 1 for luma)
        out_channels: Output image channels
        num_features: Feature width C
        num_convs: Number of C->C body convs (network depth = num_convs + 2)
        scale: 1, 2, 3 or 4 (single-shot PixelShuffle)
        depth_multiplier: Expansion in the 1x1->3x3 rep branch (training only)
        residual_init_std: Target standard deviation of the learned residual at
            init, or None to leave the weights untouched. Each body ECB sums six
            branches plus an identity, which grows activations ~1.25x per layer,
            so with plain init the residual leaves the tail at roughly the
            magnitude of the image itself and grows from there with depth (std
            ~1.0 at 6 convs, ~6.7 at 10, ~15.8 at 16). Since this is a
            global-residual network the residual should start near zero, or the
            first phase of training is spent shrinking it back down. The
            correction is measured rather than fixed, so it holds for any
            depth/width/depth_multiplier. Costs nothing at inference: it only
            changes starting values.
        deploy: Build directly in fused inference form
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 32,
        num_convs: int = 6,
        scale: int = 2,
        depth_multiplier: float = 2.0,
        residual_init_std: float | None = 0.2,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if scale not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported scale factor: {scale}")

        self.scale = scale
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.head = ECB(in_channels, num_features, depth_multiplier, deploy=deploy)
        self.head_act = nn.PReLU(num_features)

        self.body = nn.ModuleList(
            [
                ECB(num_features, num_features, depth_multiplier, deploy=deploy)
                for _ in range(num_convs)
            ]
        )
        self.body_acts = nn.ModuleList(
            [nn.PReLU(num_features) for _ in range(num_convs)]
        )

        # with_idt=False explicitly: the tail maps features to PixelShuffle
        # slots, so an identity branch is meaningless there. Left to the
        # default it would switch on only when num_features happens to equal
        # out_channels*scale^2 (e.g. 48f at 4x), making the architecture
        # depend on a numeric coincidence and defeating residual_init_std.
        self.tail = ECB(
            num_features,
            out_channels * scale * scale,
            depth_multiplier,
            with_idt=False,
            deploy=deploy,
        )
        self.upsampler = nn.PixelShuffle(scale) if scale > 1 else nn.Identity()

        if not deploy and residual_init_std is not None:
            self._normalise_residual(residual_init_std)

    def _base_skip(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.in_channels == self.out_channels:
            src = x
        elif self.out_channels == 1:
            src = x.mean(dim=1, keepdim=True)
        elif self.in_channels == 1:
            src = x.expand(-1, self.out_channels, -1, -1)
        else:
            return None
        if self.scale == 1:
            return src
        return F.interpolate(
            src, scale_factor=self.scale, mode="bilinear", align_corners=False
        )

    @torch.no_grad()
    def _normalise_residual(self, target: float, size: int = 64) -> None:
        """Rescale the tail so the residual starts at roughly `target` std.

        The tail is linear in its own weights, so one measurement is enough:
        scaling it by target/measured lands on the target exactly. Uses a
        fixed seed so construction stays deterministic.
        """
        gen = torch.Generator().manual_seed(0)
        x = torch.rand(2, self.in_channels, size, size, generator=gen)
        was_training = self.training
        self.eval()
        try:
            base = self._base_skip(x)
            out = self(x)
            residual = out - base if base is not None else out
            std = residual.std().item()
        finally:
            self.train(was_training)
        if std > 0 and math.isfinite(std):
            self.tail.scale_init_(target / std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self._base_skip(x)

        y = self.head_act(self.head(x))
        for conv, act in zip(self.body, self.body_acts, strict=True):
            y = act(conv(y))
        y = self.upsampler(self.tail(y))
        return y + base if base is not None else y

    @contextmanager
    def cache_rep_params(self) -> Iterator[None]:
        """Fuse each ECB once and reuse the kernel for every eval forward
        inside this block, instead of re-fusing on every forward (a tiled
        validation runs one forward per tile).

        The weights must not change inside the block. That can't be checked
        automatically: ema_pytorch writes the EMA weights through ``.data``,
        which bumps no version counter, so an always-on cache would go stale
        there. The cache is used only without autograd and is dropped on exit,
        on ``load_state_dict()``, and on ``train()``/``eval()`` outside a block
        (inside one they keep it, so a validation pass can toggle the mode
        around each image).
        """
        ecbs = [m for m in self.modules() if isinstance(m, ECB) and not m.deploy]
        previous = [m._cache_rep for m in ecbs]  # noqa: SLF001
        for m in ecbs:
            m._cache_rep = True  # noqa: SLF001
        try:
            yield
        finally:
            for m, was_on in zip(ecbs, previous, strict=True):
                m._cache_rep = was_on  # noqa: SLF001
                if not was_on:
                    m._rep_cache = None  # noqa: SLF001

    @torch.no_grad()
    def map_state_dict(self, state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Bring a checkpoint into this model's form before its keys are compared.

        traiNNer's load_network calls this before checking keys, so the
        conversions below also work with ``strict_load_g: true``.

        - Fused model, training checkpoint: each ECB is fused on load. The
          1x1->3x3 width is read from the checkpoint itself, so this works
          whatever depth_multiplier the checkpoint was trained with.
        - Training model, fused checkpoint: there are no branch weights to
          load, so this raises instead of loading only the PReLUs.
        """
        out = dict(state_dict)
        for name, m in self.named_modules():
            if not isinstance(m, ECB):
                continue
            prefix = f"{name}."
            if not m.deploy:
                if f"{prefix}rep_conv.weight" in state_dict:
                    raise RuntimeError(
                        "This DIS2 checkpoint is already fused (deploy form) and "
                        "can't be loaded into the training form, which has no "
                        "place for the fused weights. Set `deploy: true` in "
                        "network_g to run it, or load the unfused training "
                        "checkpoint to keep training."
                    )
                continue
            k0_key = f"{prefix}conv1x1_3x3.k0"
            if f"{prefix}conv3x3.weight" not in state_dict or k0_key not in state_dict:
                continue
            sub = {
                k[len(prefix) :]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            mid = state_dict[k0_key].shape[0]
            # +0.5 so int(out * multiplier) inside SeqConv3x3 lands on `mid`
            tmp = ECB(
                m.in_channels,
                m.out_channels,
                (mid + 0.5) / m.out_channels,
                with_idt=m.with_idt,
            )
            try:
                tmp.load_state_dict(sub, strict=True)
            except RuntimeError:
                # shapes don't fit this model: leave the keys for the caller's
                # strict/non-strict key handling to report or skip
                continue
            k, b = tmp.rep_params()
            for key in sub:
                del out[prefix + key]
            out[f"{prefix}rep_conv.weight"] = k
            out[f"{prefix}rep_conv.bias"] = b
        return out

    def load_state_dict(  # type: ignore[override]
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> nn.modules.module._IncompatibleKeys:
        return super().load_state_dict(
            self.map_state_dict(state_dict), strict=strict, assign=assign
        )

    def switch_to_deploy(self) -> DIS2:
        """Collapse all rep branches into plain 3x3 convs (in place)."""
        for m in self.modules():
            if isinstance(m, ECB):
                m.switch_to_deploy()
        return self


@ARCH_REGISTRY.register()
def dis2_fast(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 32,
    num_convs: int = 10,
    scale: int = 2,
    depth_multiplier: float = 4.0,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS2:
    return DIS2(
        in_channels=in_channels,
        out_channels=out_channels,
        num_features=num_features,
        num_convs=num_convs,
        scale=scale,
        depth_multiplier=depth_multiplier,
        residual_init_std=residual_init_std,
        deploy=deploy,
    )


@ARCH_REGISTRY.register()
def dis2_balanced(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 32,
    num_convs: int = 16,
    scale: int = 2,
    depth_multiplier: float = 4.0,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS2:
    return DIS2(
        in_channels=in_channels,
        out_channels=out_channels,
        num_features=num_features,
        num_convs=num_convs,
        scale=scale,
        depth_multiplier=depth_multiplier,
        residual_init_std=residual_init_std,
        deploy=deploy,
    )
