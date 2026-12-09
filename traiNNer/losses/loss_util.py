import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812


def reduce_loss(loss: Tensor, reduction: str) -> Tensor:
    """Reduce loss as specified.

    Args:
        loss (Tensor): Elementwise loss tensor.
        reduction (str): Options are 'none', 'mean' and 'sum'.

    Returns:
        Tensor: Reduced loss tensor.
    """
    reduction_enum = F._Reduction.get_enum(reduction)  # type: ignore # noqa: SLF001
    # none: 0, elementwise_mean:1, sum: 2
    if reduction_enum == 0:
        return loss
    elif reduction_enum == 1:
        return loss.mean()
    else:
        return loss.sum()


def weight_reduce_loss(
    loss: Tensor, weight: Tensor | None = None, reduction: str = "mean"
) -> Tensor:
    """Apply element-wise weight and reduce loss.

    Args:
        loss (Tensor): Element-wise loss.
        weight (Tensor): Element-wise weights. Default: None.
        reduction (str): Same as built-in losses of PyTorch. Options are
            'none', 'mean' and 'sum'. Default: 'mean'.

    Returns:
        Tensor: Loss values.
    """
    # if weight is specified, apply element-wise weight
    if weight is not None:
        assert weight.dim() == loss.dim()
        assert weight.size(1) == 1 or weight.size(1) == loss.size(1)
        loss = loss * weight

    # if weight is not specified or reduction is sum, just reduce the loss
    if weight is None or reduction == "sum":
        loss = reduce_loss(loss, reduction)
    # if reduction is mean, then compute mean over weight region
    elif reduction == "mean":
        if weight.size(1) > 1:
            weight = weight.sum()
        else:
            weight = weight.sum() * loss.size(1)
        loss = loss.sum() / weight

    return loss


def weighted_loss(loss_func: Callable) -> Callable:
    """Create a weighted version of a given loss function.

    To use this decorator, the loss function must have the signature like
    `loss_func(pred, target, **kwargs)`. The function only needs to compute
    element-wise loss without any reduction. This decorator will add weight
    and reduction arguments to the function. The decorated function will have
    the signature like `loss_func(pred, target, weight=None, reduction='mean',
    **kwargs)`.

    :Example:

    >>> import torch
    >>> @weighted_loss
    >>> def l1_loss(pred, target):
    >>>     return (pred - target).abs()

    >>> pred = torch.Tensor([0, 2, 3])
    >>> target = torch.Tensor([1, 1, 1])
    >>> weight = torch.Tensor([1, 0, 1])

    >>> l1_loss(pred, target)
    tensor(1.3333)
    >>> l1_loss(pred, target, weight)
    tensor(1.5000)
    >>> l1_loss(pred, target, reduction='none')
    tensor([1., 1., 2.])
    >>> l1_loss(pred, target, weight, reduction='sum')
    tensor(3.)
    """

    @functools.wraps(loss_func)
    def wrapper(
        pred: Tensor,
        target: Tensor,
        weight: Tensor | None = None,
        reduction: str = "mean",
        **kwargs,
    ) -> Tensor:
        # get element-wise loss
        loss = loss_func(pred, target, **kwargs)
        loss = weight_reduce_loss(loss, weight, reduction)
        return loss

    return wrapper


def fp16_autocast_active(device_type: str) -> bool:
    """Whether the caller runs under fp16 autocast. The frozen backbones of the
    perceptual losses follow it (half the activation memory, and gradients within
    0.2% of float32 at the distances seen in training), but not bf16: its 8-bit
    mantissa leaves a visible noise floor on feature differences, so they run in
    float32 there, as they do without AMP."""
    return (
        torch.is_autocast_enabled(device_type)
        and torch.get_autocast_dtype(device_type) == torch.float16
    )


@contextmanager
def no_cudnn_tf32() -> Iterator[None]:
    """Float32 convolutions without TF32. PyTorch lets cuDNN use TF32 for float32
    convolutions by default, whose 10-bit mantissa put the input gradients of the
    perceptual losses' frozen backbones 20-25% off a float64 reference; without it
    they are within 0.2%. The other cuDNN flags are kept."""
    prev = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = prev


def _float32_features(
    extractor: Callable[[Tensor], dict[str, Tensor]], pred: Tensor, gt: Tensor
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    with torch.autocast(pred.device.type, enabled=False), no_cudnn_tf32():
        pred_feats = extractor(pred.float())
        with torch.no_grad():
            gt_feats = extractor(gt.float())
    return pred_feats, gt_feats


# Kept out of torch.compile, which doesn't apply the TF32 flag inside a compiled
# graph.
float32_features: Callable[
    [Callable[[Tensor], dict[str, Tensor]], Tensor, Tensor],
    tuple[dict[str, Tensor], dict[str, Tensor]],
] = cast(Callable[..., Any], torch.compiler.disable(_float32_features))
"""A frozen backbone's features of ``pred`` (with gradient) and ``gt`` (without)
in float32 without TF32 (see no_cudnn_tf32), outside torch.compile."""


# Stabilizing constant of the DISTS-style statistics below, relative to the
# target's mean feature energy.
DISTS_STAT_REL_EPS = 0.01


def _binomial_blur(f: Tensor, size: int) -> Tensor:
    """Separable binomial low-pass (``size`` 3 or 5) with reflect padding. Maps
    too small to pad are returned as they are."""
    pad = size // 2
    if f.shape[-2] <= pad or f.shape[-1] <= pad:
        return f
    taps = [1.0, 2.0, 1.0] if size == 3 else [1.0, 4.0, 6.0, 4.0, 1.0]
    k = torch.tensor(taps, dtype=f.dtype, device=f.device)
    k = k / k.sum()
    c = f.shape[1]
    f = F.pad(f, (pad, pad, pad, pad), mode="reflect")
    f = F.conv2d(f, k.view(1, 1, 1, size).expand(c, 1, 1, size), groups=c)
    return F.conv2d(f, k.view(1, 1, size, 1).expand(c, 1, size, 1), groups=c)


def dists_statistics_loss(
    fx: Tensor,
    fy: Tensor,
    structure_blur: int = 0,
    rel_eps: float = DISTS_STAT_REL_EPS,
) -> Tensor:
    """DISTS-style distance between two ``(B, C, H, W)`` feature maps, in float32.

    Per channel, with spatial means ``m``, variances ``v`` and the covariance
    ``cov`` between ``fx`` and ``fy`` at the same positions:

    - mean term ``(2 mx my + c) / (mx^2 + my^2 + c)``. It only uses global
      statistics, so it doesn't depend on where things are (DISTS calls it the
      texture term).
    - covariance term ``(2 cov + c) / (vx + vy + c)``. It compares the two maps
      position by position (DISTS calls it the structure term), so it is what
      ties the prediction to the target's layout.

    The loss is ``1 - (mean term + covariance term) / 2``, averaged over channels.

    ``c`` is ``rel_eps`` times the target's mean squared feature value (per
    sample), not a fixed tiny constant. With a tiny constant, a channel whose
    mean is near zero makes the mean term jump between +1 and -1 on noise (signed
    features), and nearly dead channels count as much as strong ones.

    With ``structure_blur`` 3 or 5, the covariance is taken between low-passed
    copies of the maps (a binomial filter of that size), so it tolerates shifts
    smaller than the filter, and a third term, ``(2 sx sy + c) / (vx + vy + c)``
    on the unblurred standard deviations, keeps the fine-detail energy matched.
    The loss is then ``1 - (sum of the three terms) / 3``.
    """
    if structure_blur not in (0, 3, 5):
        raise ValueError(f"structure_blur must be 0, 3 or 5, got {structure_blur}")
    fx = fx.float()
    fy = fy.float()
    mx = fx.mean(dim=(-2, -1), keepdim=True)
    my = fy.mean(dim=(-2, -1), keepdim=True)
    dx = fx - mx
    dy = fy - my
    vx = dx.square().mean(dim=(-2, -1), keepdim=True)
    vy = dy.square().mean(dim=(-2, -1), keepdim=True)
    c = rel_eps * fy.square().mean(dim=(-3, -2, -1), keepdim=True) + 1e-12

    l_mean = (2.0 * mx * my + c) / (mx.square() + my.square() + c)
    if structure_blur == 0:
        cxy = (dx * dy).mean(dim=(-2, -1), keepdim=True)
        l_cov = (2.0 * cxy + c) / (vx + vy + c)
        return (1.0 - 0.5 * (l_mean + l_cov)).mean()

    bx = _binomial_blur(dx, structure_blur)
    by = _binomial_blur(dy, structure_blur)
    cxy = (bx * by).mean(dim=(-2, -1), keepdim=True)
    vbx = bx.square().mean(dim=(-2, -1), keepdim=True)
    vby = by.square().mean(dim=(-2, -1), keepdim=True)
    l_cov = (2.0 * cxy + c) / (vbx + vby + c)
    # the same floor inside both roots and the denominator, so equal maps give 1
    sx = torch.sqrt(vx + 1e-12)
    sy = torch.sqrt(vy + 1e-12)
    l_std = (2.0 * sx * sy + c) / (sx.square() + sy.square() + c)
    return (1.0 - (l_mean + l_std + l_cov) / 3.0).mean()
