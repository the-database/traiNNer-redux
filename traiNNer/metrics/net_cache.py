"""Reuse metric networks across the images of one validation pass.

TOPIQ, DISTS and LPIPS each build a pretrained network. Building it takes 0.2-0.5 s
and loads the weights again, which used to happen for every validation image.
Inside ``metric_net_cache()`` each network is built once and reused; when the block
ends, the networks are dropped, so no memory is held between validations. Outside the
block, ``get_metric_net`` builds a fresh network as before.

The networks are pretrained and in eval mode, so a reused one gives the same values
as a freshly built one.
"""

from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager

from torch import nn

_cache: dict[Hashable, nn.Module] | None = None


@contextmanager
def metric_net_cache() -> Iterator[None]:
    global _cache
    previous = _cache
    _cache = {} if previous is None else previous
    try:
        yield
    finally:
        _cache = previous


def get_metric_net(key: Hashable, build: Callable[[], nn.Module]) -> nn.Module:
    """``build()`` in eval mode, reused for the same ``key`` inside ``metric_net_cache``."""
    if _cache is None:
        return build().eval()
    net = _cache.get(key)
    if net is None:
        net = build().eval()
        _cache[key] = net
    return net
