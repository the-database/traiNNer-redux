"""Behavior tests for the VGG-free loss stack, RpGAN and temporal_window: values
checked against closed forms, and indices checked with frames that can be told apart,
not only shapes and finiteness."""

import logging
import math
import random
from typing import Any, cast

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.losses.convnext_perceptual_loss import ConvNeXtPerceptualLoss
from traiNNer.losses.gan_loss import (
    GANLoss,
    MultiScaleGANLoss,
    input_gradient_penalty,
)
from traiNNer.losses.loss_util import dists_statistics_loss
from traiNNer.losses.oklab_wavelet_loss import OklabWaveletLoss
from traiNNer.losses.resnet_perceptual_loss import ResNetPerceptualLoss
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.redux_options import (
    DatasetOptions,
    PathOptions,
    ReduxOptions,
    TrainOptions,
)
from traiNNer.utils.types import DataFeed


def _softplus(x: float) -> float:
    return math.log1p(math.exp(x))


def _real_crops(size: int = 96) -> Tensor:
    """Center crops of the sample validation images, (N, 3, size + 4, size + 4)."""
    crops = []
    for name in ("0007", "0008"):
        img = Image.open(f"datasets/val/dataset1/hr/{name}.png").convert("RGB")
        a = np.asarray(img, dtype=np.float32) / 255
        h, w = a.shape[:2]
        half = size // 2 + 2
        crop = a[h // 2 - half : h // 2 + half, w // 2 - half : w // 2 + half]
        crops.append(torch.from_numpy(crop.copy()).permute(2, 0, 1))
    return torch.stack(crops)


class TestRpGANValues:
    def test_closed_form_values(self) -> None:
        loss_fn = GANLoss(loss_weight=0.1, gan_type="rpgan", drift_weight=0.01)
        real = torch.tensor([[2.0], [0.5]])
        fake = torch.tensor([[1.0], [1.5]])
        # softplus(-(real - fake)), paired by index
        rel = (_softplus(-1.0) + _softplus(1.0)) / 2
        drift_real = 0.01 * (2.0**2 + 0.5**2) / 2
        drift_fake = 0.01 * (1.0**2 + 1.5**2) / 2

        l_g = loss_fn(fake, True, is_disc=False, ref=real)
        # the generator wants fake above real: softplus(-(fake - real)), no drift
        assert l_g.item() == pytest.approx((_softplus(1.0) + _softplus(-1.0)) / 2)
        l_d_real = loss_fn(real, True, is_disc=True, ref=fake)
        assert l_d_real.item() == pytest.approx(rel + drift_real, rel=1e-6)
        l_d_fake = loss_fn(fake, False, is_disc=True, ref=real)
        assert l_d_fake.item() == pytest.approx(rel + drift_fake, rel=1e-6)

        # pairing matters: against a shuffled ref the value changes
        shuffled = loss_fn(real, True, is_disc=True, ref=fake.flip(0))
        expected = (_softplus(-0.5) + _softplus(0.5)) / 2 + drift_real
        assert shuffled.item() == pytest.approx(expected, rel=1e-6)

    def test_multiscale_uses_ref_per_scale(self) -> None:
        ms = MultiScaleGANLoss(loss_weight=0.1, gan_type="rpgan", drift_weight=0.0)
        fake = [torch.tensor([[1.0]]), [torch.tensor([[9.0]]), torch.tensor([[0.0]])]]
        real = [torch.tensor([[3.0]]), [torch.tensor([[9.0]]), torch.tensor([[0.5]])]]
        out = ms(fake, True, is_disc=False, ref=real)
        # per scale softplus(-(fake - real)), last element of a nested list
        assert out.item() == pytest.approx((_softplus(2.0) + _softplus(0.5)) / 2)

    def test_reg_weight_defaults_and_validation(self) -> None:
        rp = GANLoss(loss_weight=0.1, gan_type="rpgan")
        assert rp.r1_weight > 0 and rp.r2_weight > 0 and rp.reg_interval == 16
        vanilla = GANLoss(loss_weight=0.1, gan_type="vanilla")
        assert vanilla.r1_weight == 0 and vanilla.r2_weight == 0
        off = GANLoss(loss_weight=0.1, gan_type="rpgan", r1_weight=0, r2_weight=0)
        assert off.r1_weight == 0 and off.r2_weight == 0
        with pytest.raises(ValueError, match="r1_weight"):
            GANLoss(loss_weight=0.1, gan_type="rpgan", r1_weight=-1.0)
        with pytest.raises(ValueError, match="reg_interval"):
            GANLoss(loss_weight=0.1, gan_type="rpgan", reg_interval=0)


class TestGradientPenalty:
    def test_one_logit_per_sample_is_exact(self) -> None:
        torch.manual_seed(0)
        w = torch.randn(3, 8, 8)
        x = torch.randn(4, 3, 8, 8, requires_grad=True)
        pred = (x * w).sum(dim=(1, 2, 3)).unsqueeze(1)  # D(x) = <w, x>
        penalty = input_gradient_penalty(pred, x)
        assert penalty.item() == pytest.approx(w.square().sum().item(), rel=1e-5)

    @pytest.mark.parametrize("size", [8, 32])
    def test_per_pixel_logits_do_not_scale_with_resolution(self, size: int) -> None:
        torch.manual_seed(0)
        a = torch.tensor([0.5, -1.0, 2.0]).view(1, 3, 1, 1)
        x = torch.randn(2, 3, size, size, requires_grad=True)
        pred = (x * a).sum(dim=1, keepdim=True)  # one logit per pixel
        penalty = input_gradient_penalty(pred, x)
        # every logit's gradient is a, on its own pixel
        assert penalty.item() == pytest.approx(0.25 + 1.0 + 4.0, rel=1e-5)

    def test_batch_mean_scalar(self) -> None:
        torch.manual_seed(0)
        w = torch.randn(3, 8, 8)
        x = torch.randn(4, 3, 8, 8, requires_grad=True)
        pred = (x * w).sum(dim=(1, 2, 3)).mean()  # like multiscalepatchgan
        expected = w.square().sum().item()
        assert input_gradient_penalty(pred, x).item() == pytest.approx(
            expected, rel=1e-5
        )

    def test_penalty_trains_the_discriminator(self) -> None:
        torch.manual_seed(0)
        d = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(4, 1, 1)
        )
        x = torch.randn(2, 3, 8, 8, requires_grad=True)
        penalty = input_gradient_penalty(d(x), x)
        penalty.backward()
        first, last = d[0], d[2]
        assert isinstance(first, nn.Conv2d) and isinstance(last, nn.Conv2d)
        assert first.weight.grad is not None and first.weight.grad.abs().sum() > 0
        # the last bias has no effect on the input gradient, but stays in the
        # graph (DistributedDataParallel needs every parameter to get a gradient)
        assert last.bias is not None and last.bias.grad is not None
        assert last.bias.grad.abs().sum() == 0


def _gan_opt(
    name: str, reuse_fake: bool, gan: dict[str, Any], aux_crop_size: int = 0
) -> ReduxOptions:
    return ReduxOptions(
        name=name,
        scale=1,
        num_gpu=0,
        is_train=True,
        use_amp=False,
        use_channels_last=False,
        path=PathOptions(),
        datasets={
            "train": DatasetOptions(
                name="train",
                type="PairedImageDataset",
                scale=1,
                gt_size=32,
                accum_iter=1,
            )
        },
        network_g={
            "type": "span_s",
            "num_in_ch": 3,
            "num_out_ch": 3,
            "feature_channels": 16,
        },
        network_d={"type": "unetdiscriminatorsn", "num_in_ch": 3, "num_feat": 16},
        train=TrainOptions(
            total_iter=100,
            reuse_d_fake_forward=reuse_fake,
            aux_crop_size=aux_crop_size,
            optim_g={"type": "AdamW", "lr": 1e-4},
            optim_d={"type": "AdamW", "lr": 1e-4},
            losses=[
                {"type": "l1loss", "loss_weight": 1.0},
                {"type": "ganloss", "loss_weight": 0.1, **gan},
            ],
        ),
    )


def _build(opt: ReduxOptions, state: dict[str, Any] | None = None) -> SRModel:
    """An SRModel whose discriminator is in eval mode, so that spectral norm does
    no power iteration and the number of forwards doesn't change its weights."""
    torch.manual_seed(0)
    model = SRModel(opt)
    assert model.net_d is not None
    if state is not None:
        model.net_g.load_state_dict(state["g"])
        model.net_d.load_state_dict(state["d"])
    else:
        # let the power iteration converge first: spectral norm starts from a
        # random vector, which in eval mode would scale the weights arbitrarily
        with torch.no_grad():
            for _ in range(30):
                model.net_d(torch.rand(1, 3, 32, 32))
    model.net_d.eval()
    return model


def _state(model: SRModel) -> dict[str, Any]:
    assert model.net_d is not None
    return {
        "g": {k: v.clone() for k, v in model.net_g.state_dict().items()},
        "d": {k: v.clone() for k, v in model.net_d.state_dict().items()},
    }


def _step_grads(
    model: SRModel, current_iter: int
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Any]]:
    """Run one SRModel step and return the gradients the two optimizers were
    stepped with, and the log."""
    assert model.net_d is not None
    grads: dict[str, dict[str, Tensor]] = {"g": {}, "d": {}}

    def record(which: str, net: nn.Module, scaler: Any) -> None:
        orig = scaler.step

        def step(optimizer: Any) -> Any:
            grads[which] = {
                n: p.grad.detach().clone()
                for n, p in net.named_parameters()
                if p.grad is not None
            }
            return orig(optimizer)

        scaler.step = step

    record("g", model.net_g, model.scaler_g)
    record("d", model.net_d, model.scaler_d)
    torch.manual_seed(1)
    batch: DataFeed = {
        "lq": torch.rand(2, 3, 32, 32),
        "gt": torch.rand(2, 3, 32, 32),
        "lq_path": "dummy_lr.png",
        "gt_path": "dummy_hr.png",
    }
    model.feed_data(batch)
    torch.manual_seed(2)  # the aux window and the penalty's random signs
    model.optimize_parameters(
        current_iter=current_iter, current_accum_iter=1, apply_gradient=True
    )
    return grads["g"], grads["d"], model.get_current_log()


def _hand_d_loss(model: SRModel) -> tuple[Tensor, Tensor, Tensor]:
    """The RpGAN discriminator loss of the batch _step_grads feeds, written out,
    on a model that hasn't stepped: the loss whose gradient the discriminator
    gets, the sum of the two logged terms, and the real images."""
    assert model.net_d is not None
    torch.manual_seed(1)
    lq, gt = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        fake = model.net_g(lq)
    d_real, d_fake = model.net_d(gt), model.net_d(fake)
    rel = F.softplus(-(d_real - d_fake)).mean()
    drift = 0.001 * (d_real.square().mean() + d_fake.square().mean())
    # Each of the two logged terms is the relativistic loss plus its own drift,
    # and each detaches the other image's logits, so together they give the
    # gradient of the relativistic loss once.
    return rel + drift, 2 * rel + drift, gt


class TestRpGANInSRModel:
    @pytest.mark.parametrize("aux_crop_size", [0, 16])
    @pytest.mark.parametrize(
        "gan",
        [
            {"gan_type": "rpgan", "r1_weight": 0, "r2_weight": 0},
            {"gan_type": "vanilla"},
        ],
    )
    def test_reuse_gives_the_same_gradients(
        self, gan: dict[str, Any], aux_crop_size: int
    ) -> None:
        off = _build(_gan_opt("reuse_off", False, gan, aux_crop_size))
        on = _build(_gan_opt("reuse_on", True, gan, aux_crop_size), _state(off))
        g_off, d_off, _ = _step_grads(off, 1)
        g_on, d_on, _ = _step_grads(on, 1)
        assert g_off.keys() == g_on.keys() and d_off.keys() == d_on.keys()
        assert d_off, "the discriminator got no gradients"
        assert any(v.abs().sum() > 0 for v in d_off.values())
        for k in d_off:
            assert torch.allclose(d_off[k], d_on[k], rtol=1e-3, atol=1e-6), k
        for k in g_off:
            assert torch.allclose(g_off[k], g_on[k], rtol=1e-3, atol=1e-6), k

    def test_d_gradient_matches_hand_written_rpgan(self) -> None:
        gan = {"gan_type": "rpgan", "r1_weight": 0, "r2_weight": 0}
        opt = _gan_opt("rpgan_hand", False, gan)
        ref = _build(opt)
        model = _build(opt, _state(ref))
        _, d_grads, log = _step_grads(model, 1)

        hand, logged, _ = _hand_d_loss(ref)
        hand.backward()
        assert float(log["l_d_real"]) + float(log["l_d_fake"]) == pytest.approx(
            logged.item(), rel=1e-5
        )
        assert ref.net_d is not None
        for n, p in ref.net_d.named_parameters():
            if p.grad is not None:
                assert torch.allclose(d_grads[n], p.grad, rtol=1e-3, atol=1e-6), n

    @pytest.mark.parametrize("reuse_fake", [False, True])
    def test_lazy_r1_r2_only_on_the_interval(self, reuse_fake: bool) -> None:
        gan = {"gan_type": "rpgan", "reg_interval": 4, "r1_weight": 2.0}
        opt = _gan_opt(f"rpgan_reg_{reuse_fake}", reuse_fake, gan)
        first = _build(opt)
        state = _state(first)
        _, d_plain, log_plain = _step_grads(first, 3)
        assert "l_d_r1" not in log_plain and "l_d_r2" not in log_plain
        _, d_reg, log_reg = _step_grads(_build(opt, state), 4)
        assert float(log_reg["l_d_r1"]) > 0 and float(log_reg["l_d_r2"]) > 0
        assert all(math.isfinite(float(v)) for v in log_reg.values())
        # the penalties changed the discriminator's gradients
        assert any(not torch.allclose(d_plain[k], d_reg[k], rtol=1e-3) for k in d_plain)

    def test_r1_gradient_matches_hand_written_penalty(self) -> None:
        gan = {
            "gan_type": "rpgan",
            "reg_interval": 4,
            "r1_weight": 2.0,
            "r2_weight": 0,
        }
        opt = _gan_opt("rpgan_r1_hand", False, gan)
        ref = _build(opt)
        _, d_reg, log = _step_grads(_build(opt, _state(ref)), 4)

        hand, _, gt = _hand_d_loss(ref)
        assert ref.net_d is not None
        x = gt.clone().requires_grad_(True)
        pred = ref.net_d(x)
        torch.manual_seed(2)  # the same random signs as the step drew
        signs = torch.randint_like(pred, 2) * 2 - 1
        (grad,) = torch.autograd.grad((pred * signs).sum(), x, create_graph=True)
        r1 = 0.5 * 2.0 * grad.square().sum() / pred.numel()
        assert float(log["l_d_r1"]) == pytest.approx(r1.item(), rel=1e-4)
        assert "l_d_r2" not in log
        # scaled by the interval, since it runs on every 4th update only
        (hand + 4 * r1).backward()
        for n, p in ref.net_d.named_parameters():
            if p.grad is not None:
                assert torch.allclose(d_reg[n], p.grad, rtol=1e-3, atol=1e-6), n


def _temporal_opt(
    name: str, temporal_window: int, temporal_loss: bool, clip_size: int = 3
) -> ReduxOptions:
    losses: list[dict[str, Any]] = [{"type": "l1loss", "loss_weight": 1.0}]
    if temporal_loss:
        losses.append({"type": "spatiotemporalloss", "loss_weight": 0.5})
    return ReduxOptions(
        name=name,
        scale=2,
        num_gpu=0,
        is_train=True,
        use_amp=False,
        use_channels_last=False,
        path=PathOptions(),
        datasets={
            "train": DatasetOptions(
                name="train",
                type="PairedVideoDataset",
                clip_size=clip_size,
                temporal_window=temporal_window,
                scale=2,
                gt_size=16,
                accum_iter=1,
            )
        },
        network_g={
            "type": "temporalspanv2",
            "num_in_ch": 3,
            "num_out_ch": 3,
            "feature_channels": 16,
            "num_frames": clip_size,
        },
        train=TrainOptions(
            total_iter=10,
            optim_g={"type": "AdamW", "lr": 1e-4},
            losses=losses,
        ),
    )


class _CenterFrameNet:
    """Stands in for net_g's forward: returns the center frame of each clip,
    upsampled, and records the clips it was given."""

    def __init__(self, net: nn.Module, scale: int) -> None:
        self.net = net
        self.scale = scale
        self.inputs: list[Tensor] = []

    def __call__(self, x: Tensor) -> Tensor:
        self.inputs.append(x.detach().clone())
        center = x[:, x.shape[1] // 2]
        up = F.interpolate(center, scale_factor=self.scale, mode="nearest")
        # tied to the parameters, so the backward and the optimizer step run
        return up + 0.0 * sum(p.sum() for p in self.net.parameters())


class TestTemporalIndexing:
    @pytest.mark.parametrize("clip_size", [3, 5])
    @pytest.mark.parametrize("temporal_window", [2, 3, 4])
    def test_windows_and_center_frame(
        self, temporal_window: int, clip_size: int
    ) -> None:
        opt = _temporal_opt("temporal_idx", temporal_window, True, clip_size)
        model = SRModel(opt)
        fake_net = _CenterFrameNet(model.net_g, 2)
        model.net_g.forward = fake_net  # type: ignore[method-assign]
        seen: dict[str, Tensor] = {}
        temporal = model.losses["l_g_spatiotemporal"]

        def temporal_forward(pred: Tensor, gt: Tensor) -> Tensor:
            seen["pred"], seen["gt"] = pred.detach().clone(), gt.detach().clone()
            return (pred - gt).abs().mean()

        temporal.forward = temporal_forward  # type: ignore[method-assign]

        n_lq = clip_size + temporal_window - 1
        # LR frame j is the constant 0.01 * (j + 1) (plus the sample index), and HR
        # frame k the constant 0.5 + 0.05 * k, so every frame can be told apart
        lq_vals = torch.arange(1, n_lq + 1) * 0.01
        gt_vals = 0.5 + torch.arange(temporal_window) * 0.05
        sample = torch.tensor([0.0, 0.2]).view(2, 1, 1, 1, 1)
        lq = (lq_vals.view(1, -1, 1, 1, 1) + sample).expand(2, n_lq, 3, 8, 8).clone()
        gt = gt_vals.view(1, -1, 1, 1, 1).expand(2, temporal_window, 3, 16, 16).clone()
        batch: DataFeed = {
            "lq": lq,
            "gt": gt,
            "lq_path": "dummy_lr.png",
            "gt_path": "dummy_hr.png",
        }
        model.feed_data(batch)
        model.optimize_parameters(
            current_iter=1, current_accum_iter=1, apply_gradient=True
        )
        log = model.get_current_log()

        # net_g saw one clip per HR frame: window t of sample b is LR frames t..t+clip
        (clips,) = fake_net.inputs
        assert clips.shape == (2 * temporal_window, clip_size, 3, 8, 8)
        clips = clips.view(2, temporal_window, clip_size, 3, 8, 8)
        for b in range(2):
            for t in range(temporal_window):
                expected = lq_vals[t : t + clip_size] + sample[b].item()
                assert torch.allclose(clips[b, t, :, 0, 0, 0], expected), (b, t)

        # the temporal loss gets every frame, in order, against the same HR frame
        half = clip_size // 2
        for t in range(temporal_window):
            assert torch.allclose(
                seen["pred"][0, t], torch.full((3, 16, 16), 0.01 * (t + half + 1))
            )
            assert torch.allclose(seen["gt"][0, t], gt[0, t])

        # the other losses and the output use the center HR frame and the clip
        # centered on its LR frame
        mid = temporal_window // 2
        out0 = 0.01 * (mid + half + 1)
        assert model.output is not None
        assert torch.allclose(model.output[0], torch.full((3, 16, 16), out0))
        expected_l1 = (
            abs(out0 - gt_vals[mid].item()) + abs(out0 + 0.2 - gt_vals[mid].item())
        ) / 2
        assert float(log["l_g_l1"]) == pytest.approx(expected_l1, rel=1e-5)

    def test_without_temporal_loss_only_the_center_clip_runs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        logging.getLogger("traiNNer").addHandler(caplog.handler)
        try:
            model = SRModel(_temporal_opt("temporal_center_only", 3, False))
        finally:
            logging.getLogger("traiNNer").removeHandler(caplog.handler)
        assert "no temporal loss" in caplog.text
        fake_net = _CenterFrameNet(model.net_g, 2)
        model.net_g.forward = fake_net  # type: ignore[method-assign]
        lq_vals = torch.arange(1, 6) * 0.01
        lq = lq_vals.view(1, 5, 1, 1, 1).expand(2, 5, 3, 8, 8).clone()
        gt = torch.full((2, 3, 3, 16, 16), 0.5)
        batch: DataFeed = {
            "lq": lq,
            "gt": gt,
            "lq_path": "dummy_lr.png",
            "gt_path": "dummy_hr.png",
        }
        model.feed_data(batch)
        model.optimize_parameters(
            current_iter=1, current_accum_iter=1, apply_gradient=True
        )
        # B clips, not B * temporal_window: the center window, LR frames 1..3
        (clips,) = fake_net.inputs
        assert clips.shape == (2, 3, 3, 8, 8)
        assert torch.allclose(clips[0, :, 0, 0, 0], lq_vals[1:4])
        assert model.output is not None
        assert torch.allclose(model.output, torch.full((2, 3, 16, 16), 0.03))

    def _video_opt(self, phase: str, temporal_window: int) -> DatasetOptions:
        return DatasetOptions(
            name="video",
            type="PairedVideoDataset",
            dataroot_gt=["datasets/train/video/hr"],
            dataroot_lq=["datasets/train/video/lr"],
            clip_size=5,
            temporal_window=temporal_window,
            scale=2,
            gt_size=64 if phase == "train" else None,
            use_hflip=True,
            use_rot=True,
            phase=phase,
        )

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_dataset_frames_share_crop_and_augmentation(self, seed: int) -> None:
        windowed = PairedVideoDataset(self._video_opt("train", 3))
        single = PairedVideoDataset(self._video_opt("train", 1))
        random.seed(seed)
        sample = cast(dict[str, Any], windowed[1])
        for k in range(3):
            # the temporal_window 1 sample at that offset, drawn with the same
            # seed, has the same crop position, flips and rotation
            random.seed(seed)
            ref = cast(dict[str, Any], single[1 + k])
            assert torch.equal(sample["gt"][k], ref["gt"]), k
            assert torch.equal(sample["lq"][k : k + 5], ref["lq"]), k
        center = cast(dict[str, Any], single[2])
        assert sample["gt_path"] == center["gt_path"]
        assert sample["lq_path"] == center["lq_path"]

    def test_val_dataset_ignores_temporal_window(self) -> None:
        plain = PairedVideoDataset(self._video_opt("val", 1))
        windowed = PairedVideoDataset(self._video_opt("val", 3))
        assert windowed.temporal_window == 1
        assert len(windowed) == len(plain)
        a = cast(dict[str, Any], windowed[0])
        b = cast(dict[str, Any], plain[0])
        # one clip of clip_size LR frames and one HR frame, as the network and
        # the metrics expect
        assert a["lq"].shape[0] == 5 and a["gt"].ndim == 3
        assert torch.equal(a["lq"], b["lq"]) and torch.equal(a["gt"], b["gt"])
        assert a["gt_path"] == b["gt_path"]


class TestOklabWaveletBehavior:
    @pytest.mark.parametrize("value", [0.0, -0.001, -0.06])
    def test_gradient_at_and_below_zero(self, value: float) -> None:
        loss_fn = OklabWaveletLoss(loss_weight=1.0)
        pred = torch.full((1, 3, 16, 16), value, requires_grad=True)
        gt = torch.full((1, 3, 16, 16), 0.5)
        loss_fn(pred, gt).backward()
        assert pred.grad is not None
        # every pixel is pushed up, toward the target
        assert bool((pred.grad < 0).all())

    def test_undershoot_costs_more_than_black(self) -> None:
        loss_fn = OklabWaveletLoss(loss_weight=1.0)
        gt = torch.full((1, 3, 16, 16), 0.5)
        at_zero = loss_fn(torch.zeros(1, 3, 16, 16), gt)
        below = loss_fn(torch.full((1, 3, 16, 16), -0.06), gt)
        assert below > at_zero

    def test_in_range_values_match_reference_oklab(self) -> None:
        loss_fn = OklabWaveletLoss(loss_weight=1.0)
        # sRGB white is Oklab (1, 0, 0), and mid gray has no chroma
        lab = loss_fn._srgb_to_oklab(torch.ones(1, 3, 2, 2))  # noqa: SLF001
        assert torch.allclose(lab[0, :, 0, 0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-4)
        lab = loss_fn._srgb_to_oklab(torch.full((1, 3, 2, 2), 0.5))  # noqa: SLF001
        assert lab[0, 0, 0, 0].item() == pytest.approx(0.5982, abs=1e-3)
        assert lab[0, 1:, 0, 0].abs().max() < 1e-4

    def test_base_term_does_not_depend_on_levels(self) -> None:
        gt = torch.full((1, 3, 32, 32), 0.5)
        pred = gt + 0.05
        base = [
            OklabWaveletLoss(1.0, levels=lv, base_weight=1.0, verbose_logging=True)(
                pred, gt
            )["base"].item()
            for lv in (1, 2, 3, 4)
        ]
        assert base == pytest.approx([base[0]] * 4, rel=1e-4)
        # a constant offset has no detail, and the base term is the offset itself
        pix = OklabWaveletLoss(1.0, levels=3, pixel_weight=1.0, verbose_logging=True)(
            pred, gt
        )
        assert base[0] == pytest.approx(pix["pixel"].item(), rel=1e-4)
        assert pix["detail"].item() == pytest.approx(0.0, abs=1e-6)

    def test_detail_bands_have_unit_gain(self) -> None:
        # a vertical step edge: each level's bands see the same 0.5-step once
        # the low-pass has unit gain, so the weighted mean doesn't grow with levels
        gt = torch.zeros(1, 3, 64, 64)
        pred = gt.clone()
        pred[..., 32:] = 0.2
        vals = [
            OklabWaveletLoss(
                1.0, levels=lv, detail_weight=1.0, halo_weight=0, verbose_logging=True
            )(pred, gt)["detail"].item()
            for lv in (1, 2, 3)
        ]
        assert vals[1] < 3 * vals[0] and vals[2] < 3 * vals[1]


class TestDistsStatistics:
    def test_identical_maps_give_zero(self) -> None:
        torch.manual_seed(0)
        f = torch.randn(2, 8, 12, 12)
        for blur in (0, 3, 5):
            assert dists_statistics_loss(f, f, blur).item() == pytest.approx(
                0.0, abs=1e-6
            )

    def test_near_zero_mean_sign_flip_is_not_a_full_miss(self) -> None:
        torch.manual_seed(0)
        base = torch.randn(1, 16, 16, 16)
        base = base - base.mean(dim=(-2, -1), keepdim=True)
        # the same signed features, with channel means of +-0.001 (std is 1)
        fx, fy = base + 1e-3, base - 1e-3
        # with a fixed 1e-6 constant the mean term is -1/3 here, and the loss 0.67
        assert dists_statistics_loss(fx, fy).item() < 1e-3

    def test_dead_channels_do_not_dominate(self) -> None:
        torch.manual_seed(0)
        strong = torch.randn(1, 4, 16, 16)
        weak_x = 1e-4 * torch.randn(1, 4, 16, 16)
        weak_y = 1e-4 * torch.randn(1, 4, 16, 16)
        fx = torch.cat([strong, weak_x], dim=1)
        fy = torch.cat([strong, weak_y], dim=1)
        # the 4 strong channels match; the 4 nearly dead ones are unrelated noise
        assert dists_statistics_loss(fx, fy).item() < 1e-3

    def test_structure_blur_tolerates_a_shift(self) -> None:
        torch.manual_seed(0)
        f = F.avg_pool2d(torch.randn(1, 8, 34, 34), 3, stride=1)
        fx, fy = f[..., :, 1:], f[..., :, :-1]
        plain = dists_statistics_loss(fx, fy).item()
        blurred = dists_statistics_loss(fx, fy, 5).item()
        assert blurred < 0.6 * plain
        with pytest.raises(ValueError, match="structure_blur"):
            dists_statistics_loss(fx, fy, 4)


def _loss_and_first_conv(cls: type[nn.Module]) -> tuple[nn.Module, nn.Module]:
    if cls is ResNetPerceptualLoss:
        resnet = ResNetPerceptualLoss(loss_weight=1.0, backbone="resnet34")
        return resnet, resnet.extractor.conv1
    convnext = ConvNeXtPerceptualLoss(loss_weight=1.0)
    # The stem conv runs as a matmul (no forward hook), so watch the first
    # conv of stage0.
    stage0 = convnext.extractor.stages["stage0"]
    return convnext, next(m for m in stage0.modules() if isinstance(m, nn.Conv2d))


class TestResNetPerceptualBehavior:
    def test_every_stride_two_step_is_low_passed(self) -> None:
        from antialiased_cnns.blurpool import BlurPool

        ext = ResNetPerceptualLoss(loss_weight=1.0, backbone="resnet34").extractor
        conv1 = ext.conv1
        assert isinstance(conv1, nn.Conv2d) and conv1.stride == (1, 1)
        assert isinstance(ext.stem_blur, BlurPool) and ext.stem_blur.stride == 2
        for m in ext.modules():
            if isinstance(m, nn.Conv2d) and m is not conv1:
                assert m.stride == (1, 1), m
            if isinstance(m, nn.MaxPool2d):
                assert m.stride == 1
        # the tap sizes are those of the pretrained network
        feats = ext(torch.rand(1, 3, 64, 64))
        assert [f.shape[-1] for f in feats.values()] == [32, 16, 8, 4, 2]
        # read after the ReLU: no signed channel means
        assert feats["conv1"].min() >= 0

    def test_shift_costs_less_than_blur_and_than_the_aliased_stem(self) -> None:
        big = _real_crops(96)
        gt = big[..., 2:98, 2:98]
        shifted = big[..., 2:98, 3:99]
        box = torch.ones(3, 1, 3, 3) / 9
        blurred = F.conv2d(F.pad(gt, (1, 1, 1, 1), mode="replicate"), box, groups=3)
        aa = ResNetPerceptualLoss(loss_weight=1.0, backbone="resnet34")
        with torch.no_grad():
            l_shift, l_blur = aa(shifted, gt).item(), aa(blurred, gt).item()
            l_shift_sb = ResNetPerceptualLoss(
                loss_weight=1.0, backbone="resnet34", structure_blur=3
            )(shifted, gt).item()
        # not shift-invariant, but a 1 px shift is far cheaper than a 3x3 blur
        # (0.21x here; 0.41x with the plain stride-2 conv1 and signed conv1 tap)
        assert 0 < l_shift < 0.3 * l_blur
        assert l_shift_sb < 0.7 * l_shift

    @pytest.mark.parametrize("cls", [ResNetPerceptualLoss, ConvNeXtPerceptualLoss])
    def test_backbone_runs_in_float32_under_bf16(self, cls: type[nn.Module]) -> None:
        loss_fn, first_conv = _loss_and_first_conv(cls)
        seen: list[torch.dtype] = []
        handle = first_conv.register_forward_hook(
            lambda _m, _i, out: seen.append(out.dtype)
        )
        torch.manual_seed(0)
        gt = torch.rand(1, 3, 64, 64)
        pred = (gt + 1e-4).requires_grad_(True)
        plain = loss_fn(pred, gt)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = loss_fn(pred, gt)
        handle.remove()
        # bf16 would leave a noise floor on a prediction this close to the target
        assert seen == [torch.float32] * 4
        assert loss.dtype == torch.float32
        assert loss.item() == pytest.approx(plain.item(), rel=1e-4, abs=1e-7)
        loss.backward()
        assert pred.grad is not None and bool(torch.isfinite(pred.grad).all())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("cls", [ResNetPerceptualLoss, ConvNeXtPerceptualLoss])
    def test_backbone_follows_fp16_autocast_only(self, cls: type[nn.Module]) -> None:
        loss_fn, first_conv = _loss_and_first_conv(cls)
        loss_fn = loss_fn.cuda()
        seen: list[torch.dtype] = []
        handles = [
            first_conv.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
        ]
        stem_seen: list[torch.dtype] = []
        if cls is ConvNeXtPerceptualLoss:
            # The stem runs as a matmul, so check what reaches the stem norm.
            ext = loss_fn.extractor
            assert isinstance(ext, nn.Module)
            stem_norm = ext.stem_norm
            assert isinstance(stem_norm, nn.Module)
            handles.append(
                stem_norm.register_forward_pre_hook(
                    lambda _m, args: stem_seen.append(args[0].dtype)
                )
            )
        gt = torch.rand(1, 3, 64, 64, device="cuda")
        pred = torch.rand(1, 3, 64, 64, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            assert loss_fn(pred, gt).dtype == torch.float32
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert loss_fn(pred, gt).dtype == torch.float32
        for handle in handles:
            handle.remove()
        assert seen == [torch.float16] * 2 + [torch.float32] * 2
        if cls is ConvNeXtPerceptualLoss:
            assert stem_seen == [torch.float16] * 2 + [torch.float32] * 2

    @pytest.mark.parametrize("cls", [ResNetPerceptualLoss, ConvNeXtPerceptualLoss])
    def test_small_patches_warn_once_and_keep_the_scale(
        self, cls: type[nn.Module], caplog: pytest.LogCaptureFixture
    ) -> None:
        kwargs: dict[str, Any] = (
            {"backbone": "resnet34"} if cls is ResNetPerceptualLoss else {}
        )
        loss_fn = cls(loss_weight=1.0, **kwargs)
        torch.manual_seed(0)
        gt = torch.rand(1, 3, 16, 16)
        pred = (gt + 0.05 * torch.randn_like(gt)).requires_grad_(True)
        logger = logging.getLogger("traiNNer")
        logger.addHandler(caplog.handler)
        try:
            first = loss_fn(pred, gt)
            loss_fn(pred, gt)
            warnings = [r for r in caplog.records if "16x16" in r.getMessage()]
            assert len(warnings) == 1
            assert "tap(s)" in warnings[0].getMessage()
            caplog.clear()
            loss_fn(torch.rand(1, 3, 128, 128), torch.rand(1, 3, 128, 128))
            assert not caplog.records
        finally:
            logger.removeHandler(caplog.handler)
        assert isinstance(first, Tensor) and first.item() > 0
        first.backward()
        assert pred.grad is not None and pred.grad.abs().sum() > 0

    def test_missing_taps_are_made_up_for(self) -> None:
        full = {
            "conv1": 1.0,
            "layer1": 1.0,
            "layer2": 1.0,
            "layer3": 1.0,
            "layer4": 2.0,
        }
        loss_fn = ResNetPerceptualLoss(
            loss_weight=1.0, backbone="resnet34", layer_weights=full
        )
        present = ResNetPerceptualLoss(
            loss_weight=1.0,
            backbone="resnet34",
            layer_weights={"conv1": 1.0, "layer1": 1.0, "layer2": 1.0},
        )
        torch.manual_seed(0)
        gt = torch.rand(1, 3, 16, 16)
        pred = gt + 0.05 * torch.randn_like(gt)
        with torch.no_grad():
            # at 16 px layer3 and layer4 can't run: the 3 remaining taps carry the
            # weight of all 5 (6 in total instead of 3)
            assert loss_fn(pred, gt).item() == pytest.approx(
                2.0 * present(pred, gt).item(), rel=1e-5
            )

    @pytest.mark.parametrize("cls", [ResNetPerceptualLoss, ConvNeXtPerceptualLoss])
    def test_input_too_small_for_any_tap_raises(self, cls: type[nn.Module]) -> None:
        kwargs: dict[str, Any] = (
            {"backbone": "resnet34"} if cls is ResNetPerceptualLoss else {}
        )
        loss_fn = cls(loss_weight=1.0, wavelet_weight=0.0, **kwargs)
        with pytest.raises(ValueError, match="too small"):
            loss_fn(torch.rand(1, 3, 2, 2), torch.rand(1, 3, 2, 2))


def _stack_opt(name: str, use_amp: bool, amp_bf16: bool, num_gpu: int) -> ReduxOptions:
    return ReduxOptions(
        name=name,
        scale=2,
        num_gpu=num_gpu,
        is_train=True,
        use_amp=use_amp,
        amp_bf16=amp_bf16,
        use_channels_last=use_amp,
        path=PathOptions(),
        datasets={
            "train": DatasetOptions(
                name="train",
                type="PairedImageDataset",
                scale=2,
                gt_size=64,
                accum_iter=1,
            )
        },
        network_g={
            "type": "span_s",
            "num_in_ch": 3,
            "num_out_ch": 3,
            "feature_channels": 16,
        },
        network_d={"type": "unetdiscriminatorsn", "num_in_ch": 3, "num_feat": 16},
        train=TrainOptions(
            total_iter=100,
            optim_g={"type": "AdamW", "lr": 1e-4},
            optim_d={"type": "AdamW", "lr": 1e-4},
            losses=[
                {"type": "mseloss", "loss_weight": 4.0},
                {"type": "oklabwaveletloss", "loss_weight": 0.85},
                {
                    "type": "resnetperceptualloss",
                    "loss_weight": 0.08,
                    "backbone": "resnet34",
                },
                {"type": "convnextperceptualloss", "loss_weight": 0.02},
                {
                    "type": "ganloss",
                    "gan_type": "rpgan",
                    "loss_weight": 0.075,
                    "reg_interval": 2,
                },
            ],
        ),
    )


def _run_stack_steps(opt: ReduxOptions, steps: int = 4) -> dict[str, Any]:
    torch.manual_seed(0)
    model = SRModel(opt)
    log: dict[str, Any] = {}
    for it in range(1, steps + 1):
        batch: DataFeed = {
            "lq": torch.rand(2, 3, 32, 32),
            "gt": torch.rand(2, 3, 64, 64),
            "lq_path": "dummy_lr.png",
            "gt_path": "dummy_hr.png",
        }
        model.feed_data(batch)
        model.optimize_parameters(
            current_iter=it, current_accum_iter=1, apply_gradient=True
        )
        log = model.get_current_log()
    return log


class TestStackInSRModel:
    def test_cpu_step_with_the_whole_stack(self) -> None:
        log = _run_stack_steps(_stack_opt("stack_cpu", False, False, 0))
        for key in (
            "l_g_resnetperceptual",
            "l_g_convnextperceptual",
            "l_g_oklabwavelet",
            "l_g_gan",
            "l_d_real",
            "l_d_fake",
            "l_d_r1",
            "l_d_r2",
            "grad_norm_g",
            "grad_norm_d",
        ):
            assert key in log, key
            assert math.isfinite(float(log[key])), key
        assert float(log["l_g_resnetperceptual"]) > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("amp_bf16", [False, True])
    def test_cuda_amp_steps_with_the_whole_stack(self, amp_bf16: bool) -> None:
        opt = _stack_opt(f"stack_cuda_{amp_bf16}", True, amp_bf16, 1)
        opt.compile_losses = False  # keep the test short
        log = _run_stack_steps(opt, steps=6)
        for key in (
            "l_g_resnetperceptual",
            "l_g_convnextperceptual",
            "l_g_oklabwavelet",
            "l_g_gan",
            "l_d_real",
            "l_d_r1",
            "l_d_r2",
        ):
            assert key in log, key
            assert math.isfinite(float(log[key])), key
        assert float(log["l_d_r1"]) > 0 and float(log["l_d_r2"]) > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cuda_fp16_losses_match_float32(self) -> None:
        torch.manual_seed(0)
        gt = torch.rand(2, 3, 96, 96, device="cuda")
        pred = (gt + 0.05 * torch.randn_like(gt)).clamp(0, 1)
        for cpu_loss in (
            ResNetPerceptualLoss(loss_weight=1.0, backbone="resnet34"),
            ConvNeXtPerceptualLoss(loss_weight=1.0),
            OklabWaveletLoss(loss_weight=1.0),
        ):
            loss_fn = cpu_loss.cuda()
            p32 = pred.clone().requires_grad_(True)
            l32 = loss_fn(p32, gt)
            assert isinstance(l32, Tensor)
            l32.backward()
            p16 = pred.clone().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.float16):
                l16 = loss_fn(p16, gt)
            assert isinstance(l16, Tensor)
            l16.backward()
            assert l16.dtype == torch.float32
            assert l16.item() == pytest.approx(l32.item(), rel=2e-2)
            assert p32.grad is not None and p16.grad is not None
            cos = F.cosine_similarity(p32.grad.flatten(), p16.grad.flatten(), dim=0)
            assert cos.item() > 0.99, type(loss_fn).__name__


class TestGradientPenaltyPrecision:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_penalty_forward_never_runs_in_fp16(self) -> None:
        # fp16 AMP for everything else; the penalty's discriminator forward must
        # use bf16 (or fp32), whose range its double backward needs
        opt = _stack_opt("penalty_dtype", True, False, 1)
        opt.compile_losses = False
        torch.manual_seed(0)
        model = SRModel(opt)
        assert model.net_d is not None
        in_penalty = False
        penalty_dtypes: list[torch.dtype] = []
        other_dtypes: list[torch.dtype] = []

        def hook(_m: nn.Module, _i: Any, out: Tensor) -> None:
            (penalty_dtypes if in_penalty else other_dtypes).append(out.dtype)

        model.net_d.register_forward_hook(hook)
        penalty = model._d_grad_penalty  # noqa: SLF001

        def wrapped(img: Tensor) -> Tensor:
            nonlocal in_penalty
            in_penalty = True
            try:
                return penalty(img)
            finally:
                in_penalty = False

        model._d_grad_penalty = wrapped  # noqa: SLF001
        for it in (1, 2):  # reg_interval 2: the penalties run on the 2nd
            model.feed_data(
                {
                    "lq": torch.rand(2, 3, 32, 32),
                    "gt": torch.rand(2, 3, 64, 64),
                    "lq_path": "dummy_lr.png",
                    "gt_path": "dummy_hr.png",
                }
            )
            model.optimize_parameters(
                current_iter=it, current_accum_iter=1, apply_gradient=True
            )
        assert penalty_dtypes, "the penalties didn't run"
        assert torch.float16 not in penalty_dtypes
        assert torch.float16 in other_dtypes  # the GAN loss itself still uses fp16
        log = model.get_current_log()
        assert math.isfinite(float(log["l_d_r1"])) and float(log["l_d_r1"]) > 0


class _ChanceModel:
    """The attributes SRModel._check_d_at_chance reads."""

    def __init__(self, r1: float) -> None:
        self.d_r1_weight = r1
        self.d_r2_weight = r1
        self._d_chance_since: int | None = None
        self._d_chance_warned = False
        self.current_iter = 0


class TestDiscriminatorAtChanceWarning:
    @staticmethod
    def _run(
        model: _ChanceModel, values: list[float], caplog: pytest.LogCaptureFixture
    ) -> list[str]:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            for i, v in enumerate(values, start=1):
                model.current_iter = i * 500
                SRModel._check_d_at_chance(  # noqa: SLF001
                    cast(SRModel, model), {"l_d_real": v}
                )
        return [r.message for r in caplog.records if "at chance" in r.message]

    def test_warns_once_after_3000_iterations_at_chance(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "traiNNer.models.sr_model.get_root_logger",
            lambda: logging.getLogger("chance_test"),
        )
        at_chance = [math.log(2) + 2e-4] * 12  # iterations 500..6000
        msgs = self._run(_ChanceModel(1.0), at_chance, caplog)
        assert len(msgs) == 1
        assert "r1_weight 1" in msgs[0]

    def test_quiet_when_d_trains_or_penalties_are_off(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "traiNNer.models.sr_model.get_root_logger",
            lambda: logging.getLogger("chance_test"),
        )
        # at chance only in stretches shorter than 3000 iterations
        mixed = ([math.log(2)] * 5 + [0.6]) * 3
        assert not self._run(_ChanceModel(1.0), mixed, caplog)
        assert not self._run(_ChanceModel(0.0), [math.log(2)] * 12, caplog)


class TestFloat32BackbonePrecision:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("cls", [ResNetPerceptualLoss, ConvNeXtPerceptualLoss])
    @pytest.mark.parametrize("case", ["noisy", "nearly_blank"])
    def test_bf16_path_gradient_matches_cpu_float32(
        self, cls: type[nn.Module], case: str
    ) -> None:
        # Under bf16 autocast the backbone runs in float32, compiled as in
        # training. With cuDNN's default TF32 the ResNet input gradient was ~7%
        # off, so that loss runs without it. ConvNeXt keeps TF32 except in its
        # stem: with a TF32 stem, the nearly blank case was ~28% off.
        assert torch.backends.cudnn.allow_tf32  # PyTorch's default
        torch.manual_seed(0)
        if case == "noisy":
            gt = _real_crops(124)[:2].contiguous()
            pred = (gt + 0.02 * torch.randn_like(gt)).clamp(0, 1)
        else:
            # Nearly white, as flat backgrounds late in a GAN fine-tune: 2% of
            # gt and 1.5% of pred one 8-bit level off. At 128 px cuDNN picks a
            # kernel without the error; 192 px shows it.
            gt = torch.full((1, 3, 192, 192), 254 / 255)
            gt += (torch.rand_like(gt) < 0.02) * torch.sign(torch.randn_like(gt)) / 255
            dots = (torch.rand_like(gt) < 0.015) * torch.sign(torch.randn_like(gt))
            pred = (gt + dots / 255).clamp(0, 1)
        cpu_loss = cls(loss_weight=1.0)
        x = pred.clone().requires_grad_(True)
        cpu_loss(x, gt).backward()
        assert x.grad is not None
        ref = x.grad.double()

        torch._dynamo.reset()  # noqa: SLF001
        loss_fn = torch.compile(cls(loss_weight=1.0).cuda())
        xc = pred.cuda().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(xc, gt.cuda())
        loss.backward()
        assert xc.grad is not None
        err = (xc.grad.double().cpu() - ref).norm() / ref.norm()
        assert err < 0.01, float(err)
        assert torch.backends.cudnn.allow_tf32  # restored by the ResNet loss
