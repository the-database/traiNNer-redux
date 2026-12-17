import pytest
import torch
from traiNNer.ops.batchaug import BatchAugment
from traiNNer.utils.redux_options import TrainOptions
from traiNNer.utils.rng import RNG


def test_moa_runs_with_default_augs_and_probs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """use_moa without moa_augs or moa_probs in the config uses their defaults,
    which must have one probability per augmentation."""
    monkeypatch.setattr(RNG, "_rng", None)
    RNG.reseed([0])
    gt = torch.rand(2, 3, 32, 32)
    lq = torch.rand(2, 3, 16, 16)

    batch_augment = BatchAugment(2, TrainOptions(total_iter=1, use_moa=True))
    out_gt, out_lq = batch_augment(gt, lq)

    assert out_gt.shape == gt.shape
    assert out_lq.shape == lq.shape
