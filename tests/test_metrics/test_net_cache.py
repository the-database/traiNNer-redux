import numpy as np
import torch
from torch import nn
from traiNNer.metrics.lpips import calculate_lpips
from traiNNer.metrics.net_cache import get_metric_net, metric_net_cache


def test_nets_are_built_once_per_block_and_fresh_outside() -> None:
    builds: list[nn.Module] = []

    def build() -> nn.Module:
        net = nn.Linear(2, 2)
        builds.append(net)
        return net

    # outside a block: a fresh network every call, as before
    a, b = get_metric_net("k", build), get_metric_net("k", build)
    assert a is not b
    assert not a.training

    with metric_net_cache():
        c = get_metric_net("k", build)
        assert get_metric_net("k", build) is c
        # a different key (another metric, net or device) gets its own network
        assert get_metric_net("other", build) is not c
        with metric_net_cache():  # nested blocks share the outer cache
            assert get_metric_net("k", build) is c
        assert get_metric_net("k", build) is c
    assert len(builds) == 4

    # the block's networks are dropped when it ends
    assert get_metric_net("k", build) is not c


def test_cached_metric_matches_fresh_metric() -> None:
    rng = np.random.default_rng(0)
    images = [
        (
            rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
            rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
        )
        for _ in range(3)
    ]
    device = torch.device("cpu")
    fresh = [calculate_lpips(x, y, device) for x, y in images]
    with metric_net_cache():
        cached = [calculate_lpips(x, y, device) for x, y in images]
    for f, c in zip(fresh, cached, strict=True):
        assert torch.equal(f, c)
