from typing import Any

import pytest
import torch
from traiNNer.data.paired_video_dataset import PairedVideoDataset
from traiNNer.losses import build_loss
from traiNNer.losses.convnext_perceptual_loss import ConvNeXtPerceptualLoss
from traiNNer.losses.fdl_loss import FDLLoss
from traiNNer.losses.oklab_wavelet_loss import OklabWaveletLoss
from traiNNer.losses.spatio_temporal_loss import SpatioTemporalLoss
from traiNNer.models.sr_model import SRModel
from traiNNer.utils.redux_options import (
    DatasetOptions,
    PathOptions,
    ReduxOptions,
    TrainOptions,
)
from traiNNer.utils.types import DataFeed


class TestFDLLoss:
    def test_registry_build_and_zero_on_identical_black(self) -> None:
        loss_fn = build_loss({"type": "fdlloss", "loss_weight": 1.0, "num_proj": 32})
        assert isinstance(loss_fn, FDLLoss)

        black = torch.zeros(1, 3, 64, 64, requires_grad=True)
        val = loss_fn(black, black.detach())
        assert isinstance(val, torch.Tensor)
        assert val.item() <= 1e-6
        val.backward()
        assert black.grad is not None
        assert torch.isfinite(black.grad).all()

    def test_gradients_finite_and_nonzero_on_black_vs_random(self) -> None:
        torch.manual_seed(0)
        loss_fn = FDLLoss(loss_weight=1.0, backbone="convnext_tiny", num_proj=32)
        pred = torch.zeros(1, 3, 64, 64, requires_grad=True)
        gt = torch.rand(1, 3, 64, 64)
        val = loss_fn(pred, gt)
        assert isinstance(val, torch.Tensor)
        assert val.item() > 0
        val.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum().item() > 0

    def test_small_input_does_not_crash(self) -> None:
        torch.manual_seed(0)
        loss_fn = FDLLoss(loss_weight=1.0, backbone="convnext_tiny", num_proj=16)
        pred = torch.rand(1, 3, 16, 16, requires_grad=True)
        gt = torch.rand(1, 3, 16, 16)
        val = loss_fn(pred, gt)
        assert isinstance(val, torch.Tensor)
        assert torch.isfinite(val)
        assert val.item() > 0
        val.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()

    def test_batch_size_invariance(self) -> None:
        torch.manual_seed(0)
        loss_fn = FDLLoss(loss_weight=1.0, backbone="convnext_tiny", num_proj=32)
        pred = torch.rand(1, 3, 32, 32)
        gt = torch.rand(1, 3, 32, 32)
        val1 = loss_fn(pred, gt)
        val2 = loss_fn(torch.cat([pred, pred], dim=0), torch.cat([gt, gt], dim=0))
        assert isinstance(val1, torch.Tensor)
        assert isinstance(val2, torch.Tensor)
        torch.testing.assert_close(val1, val2, atol=1e-5, rtol=1e-5)

    def test_runs_in_fp32_under_bf16_autocast(self) -> None:
        torch.manual_seed(0)
        loss_fn = FDLLoss(loss_weight=1.0, backbone="convnext_tiny", num_proj=16)
        pred = torch.rand(1, 3, 32, 32)
        gt = torch.rand(1, 3, 32, 32)
        expected = loss_fn(pred, gt)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = loss_fn(pred, gt)
        assert isinstance(expected, torch.Tensor)
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_backbone_stays_deterministic_after_train_call(self) -> None:
        torch.manual_seed(0)
        loss_fn = FDLLoss(loss_weight=1.0, backbone="convnext_tiny", num_proj=16)
        loss_fn.train(True)
        assert not loss_fn.extractor.training
        pred = torch.rand(1, 3, 32, 32)
        gt = torch.rand(1, 3, 32, 32)
        v1 = loss_fn(pred, gt)
        v2 = loss_fn(pred, gt)
        assert isinstance(v1, torch.Tensor)
        assert isinstance(v2, torch.Tensor)
        torch.testing.assert_close(v1, v2)

    def test_vgg19_verbose_and_spatial_anchor(self) -> None:
        torch.manual_seed(0)
        loss_fn = FDLLoss(
            loss_weight=1.0,
            backbone="vgg19",
            layer_weights={"relu1_2": 0.5, "relu2_2": 1.0},
            num_proj=16,
            patch_size=3,
            spatial_weight=0.25,
            verbose_logging=True,
        )
        pred = torch.rand(1, 3, 32, 32, requires_grad=True)
        gt = torch.rand(1, 3, 32, 32)
        out = loss_fn(pred, gt)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"relu1_2", "relu2_2"}
        total = out["relu1_2"] + out["relu2_2"]
        total.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()

    def test_prefers_shifted_texture_over_blurred_flat_average(self) -> None:
        """FDL should penalize wiping out texture far more than a 1px shift."""
        torch.manual_seed(0)
        yy, xx = torch.meshgrid(
            torch.arange(64, dtype=torch.float32),
            torch.arange(64, dtype=torch.float32),
            indexing="ij",
        )
        gt = (
            (0.5 + 0.35 * torch.sin(xx * 1.1) * torch.cos(yy * 0.9))
            .view(1, 1, 64, 64)
            .repeat(1, 3, 1, 1)
        )
        shifted = torch.roll(gt, shifts=(1, 1), dims=(-2, -1))
        blurred = torch.full_like(gt, gt.mean().item())

        loss_fn = FDLLoss(
            loss_weight=1.0,
            backbone="convnext_tiny",
            num_proj=64,
            phase_weight=0.5,
        )
        loss_shifted = loss_fn(shifted, gt)
        loss_blurred = loss_fn(blurred, gt)
        assert isinstance(loss_shifted, torch.Tensor)
        assert isinstance(loss_blurred, torch.Tensor)
        assert loss_shifted.item() < loss_blurred.item() * 0.5


class TestConvNeXtPerceptualLoss:
    def test_registry_build_and_zero_on_identical_black(self) -> None:
        loss_fn = build_loss({"type": "convnextperceptualloss", "loss_weight": 1.0})
        assert isinstance(loss_fn, ConvNeXtPerceptualLoss)

        black = torch.zeros(1, 3, 64, 64, requires_grad=True)
        val = loss_fn(black, black.detach())
        assert isinstance(val, torch.Tensor)
        assert val.item() <= 1e-6
        val.backward()
        assert black.grad is not None
        assert torch.isfinite(black.grad).all()

    def test_gradients_small_input_batch_invariance_and_verbose(self) -> None:
        torch.manual_seed(0)
        loss_fn = ConvNeXtPerceptualLoss(loss_weight=1.0, verbose_logging=True)
        pred = torch.rand(1, 3, 16, 16, requires_grad=True)
        gt = torch.rand(1, 3, 16, 16)
        out = loss_fn(pred, gt)
        assert isinstance(out, dict)
        assert "stem" in out and "wavelet_hf" in out
        total = sum(out.values(), pred.new_zeros(()))
        assert total.item() > 0
        total.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum().item() > 0

        # Batch-size invariance and deterministic eval mode after .train(True)
        loss_scalar = ConvNeXtPerceptualLoss(loss_weight=1.0)
        loss_scalar.train(True)
        assert not loss_scalar.extractor.training
        p = torch.rand(1, 3, 32, 32)
        g = torch.rand(1, 3, 32, 32)
        v1 = loss_scalar(p, g)
        v2 = loss_scalar(torch.cat([p, p], dim=0), torch.cat([g, g], dim=0))
        assert isinstance(v1, torch.Tensor)
        assert isinstance(v2, torch.Tensor)
        torch.testing.assert_close(v1, v2, atol=1e-5, rtol=1e-5)


class TestOklabWaveletLoss:
    def test_registry_build_and_zero_on_identical_black(self) -> None:
        loss_fn = build_loss({"type": "oklabwaveletloss", "loss_weight": 1.0})
        assert isinstance(loss_fn, OklabWaveletLoss)

        black = torch.zeros(1, 3, 32, 32, requires_grad=True)
        val = loss_fn(black, black.detach())
        assert isinstance(val, torch.Tensor)
        assert val.item() <= 1e-6
        val.backward()
        assert black.grad is not None
        assert torch.isfinite(black.grad).all()

    def test_gradients_odd_hw_batch_invariance_and_verbose(self) -> None:
        torch.manual_seed(0)
        loss_fn = OklabWaveletLoss(loss_weight=1.0, verbose_logging=True)
        pred = torch.rand(1, 3, 19, 23, requires_grad=True)
        gt = torch.rand(1, 3, 19, 23)
        out = loss_fn(pred, gt)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"pixel", "detail", "base", "halo"}
        total = sum(out.values(), pred.new_zeros(()))
        assert total.item() > 0
        total.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum().item() > 0

        loss_scalar = OklabWaveletLoss(loss_weight=1.0)
        p = torch.rand(1, 3, 32, 32)
        g = torch.rand(1, 3, 32, 32)
        v1 = loss_scalar(p, g)
        v2 = loss_scalar(torch.cat([p, p], dim=0), torch.cat([g, g], dim=0))
        assert isinstance(v1, torch.Tensor)
        assert isinstance(v2, torch.Tensor)
        torch.testing.assert_close(v1, v2, atol=1e-6, rtol=1e-6)

    def test_halo_penalty_fires_only_on_overshoot_not_1px_edge_shift(self) -> None:
        gt = torch.zeros(1, 3, 32, 32)
        gt[:, :, :, 16:] = 0.8
        # 1px shifted step edge stays inside the 3x3 local [min, max] envelope.
        shifted = torch.zeros_like(gt)
        shifted[:, :, :, 17:] = 0.8
        # Ringing halo overshoots above 0.8 next to the edge.
        haloed = gt.clone()
        haloed[:, :, :, 16:18] = 0.95

        halo_only = OklabWaveletLoss(
            loss_weight=1.0,
            pixel_weight=0.0,
            base_weight=0.0,
            detail_weight=0.0,
            halo_weight=1.0,
            halo_margin=0.005,
        )
        l_shift = halo_only(shifted, gt)
        l_halo = halo_only(haloed, gt)
        assert isinstance(l_shift, torch.Tensor)
        assert isinstance(l_halo, torch.Tensor)
        assert l_shift.item() <= 1e-6
        assert l_halo.item() > 1e-3

    def test_rpgan_loss_and_srmodel_step(self) -> None:
        from traiNNer.losses.gan_loss import GANLoss

        loss_fn = GANLoss(loss_weight=0.1, gan_type="rpgan")
        assert loss_fn.is_relativistic is True
        real = torch.tensor([[1.0, 2.0]], requires_grad=True)
        fake = torch.tensor([[0.5, 0.5]], requires_grad=True)
        # D real-vs-fake: softplus(-(real - fake))
        l_d_r = loss_fn(real, True, is_disc=True, ref=fake.detach())
        l_d_f = loss_fn(fake, False, is_disc=True, ref=real.detach())
        l_g = loss_fn(fake, True, is_disc=False, ref=real.detach())
        assert l_d_r.item() < l_g.item()  # real > fake -> smaller D loss, larger G loss
        (l_d_r + l_d_f + l_g).backward()
        assert real.grad is not None and fake.grad is not None
        assert torch.isfinite(real.grad).all() and torch.isfinite(fake.grad).all()


class TestSpatioTemporalLoss:
    def test_registry_build_and_zero_on_identical_black(self) -> None:
        loss_fn = build_loss({"type": "spatiotemporalloss", "loss_weight": 1.0})
        assert isinstance(loss_fn, SpatioTemporalLoss)
        assert loss_fn.is_temporal is True

        black = torch.zeros(1, 3, 3, 16, 16, requires_grad=True)
        val = loss_fn(black, black.detach())
        assert isinstance(val, torch.Tensor)
        assert val.item() <= 1e-6
        val.backward()
        assert black.grad is not None
        assert torch.isfinite(black.grad).all()

    @pytest.mark.parametrize("num_frames", [2, 3, 5])
    def test_frame_counts_odd_hw_and_verbose(self, num_frames: int) -> None:
        torch.manual_seed(0)
        loss_fn = SpatioTemporalLoss(loss_weight=1.0, verbose_logging=True)
        pred = torch.rand(2, num_frames, 3, 17, 19, requires_grad=True)
        gt = torch.rand(2, num_frames, 3, 17, 19)
        out = loss_fn(pred, gt)
        assert isinstance(out, dict)
        expected_keys = (
            {"vel", "hf_energy"}
            if num_frames == 2
            else {"vel", "accel", "fft3d", "hf_energy"}
        )
        assert set(out.keys()) == expected_keys
        total = sum(out.values(), pred.new_zeros(()))
        assert total.item() > 0
        total.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum().item() > 0

    def test_batch_size_invariance_and_autocast(self) -> None:
        torch.manual_seed(0)
        loss_fn = SpatioTemporalLoss(loss_weight=1.0)
        pred = torch.rand(1, 3, 3, 24, 24)
        gt = torch.rand(1, 3, 3, 24, 24)
        v1 = loss_fn(pred, gt)
        v2 = loss_fn(torch.cat([pred, pred], dim=0), torch.cat([gt, gt], dim=0))
        assert isinstance(v1, torch.Tensor)
        assert isinstance(v2, torch.Tensor)
        torch.testing.assert_close(v1, v2, atol=1e-6, rtol=1e-6)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            v_amp = loss_fn(pred, gt)
        assert isinstance(v_amp, torch.Tensor)
        assert v_amp.dtype == torch.float32
        torch.testing.assert_close(v_amp, v1, atol=1e-6, rtol=1e-6)

    def test_input_validation_errors(self) -> None:
        loss_fn = SpatioTemporalLoss(loss_weight=1.0)
        with pytest.raises(ValueError, match="5D tensors"):
            loss_fn(torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16))
        with pytest.raises(ValueError, match="T >= 2"):
            loss_fn(torch.rand(1, 1, 3, 16, 16), torch.rand(1, 1, 3, 16, 16))
        with pytest.raises(ValueError, match="shapes must match"):
            loss_fn(torch.rand(1, 3, 3, 16, 16), torch.rand(1, 3, 3, 16, 20))

    def test_penalizes_alternating_flicker_more_than_linear_drift(self) -> None:
        """2nd-order acceleration + 3D FFT should target flicker over linear motion."""
        base = torch.full((1, 1, 3, 32, 32), 0.5)
        gt = base.repeat(1, 3, 1, 1, 1)
        delta = 0.05
        # Linear drift across frames: (-delta, 0, +delta) has Δ²t == 0
        linear = torch.cat([base - delta, base, base + delta], dim=1)
        # Alternating flicker: (+delta, -delta, +delta) has huge Δ²t
        flicker = torch.cat([base + delta, base - delta, base + delta], dim=1)

        loss_fn = SpatioTemporalLoss(
            loss_weight=1.0,
            velocity_weight=0.0,
            accel_weight=1.0,
            fft_weight=0.25,
            hf_energy_weight=0.0,
        )
        l_linear = loss_fn(linear, gt)
        l_flicker = loss_fn(flicker, gt)
        assert isinstance(l_linear, torch.Tensor)
        assert isinstance(l_flicker, torch.Tensor)
        assert l_flicker.item() > l_linear.item() * 3.0

    def test_hf_energy_allows_refreshed_grain_and_penalizes_denoised_flat(self) -> None:
        """HH energy term should reward refreshed grain over wiped-out flat plastic."""
        torch.manual_seed(0)
        # Pure diagonal checkerboard pattern lives in the HH subband.
        yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
        checker = (((yy + xx) % 2) * 2 - 1).float().view(1, 1, 1, 32, 32)
        gt_grain = 0.5 + 0.08 * checker * torch.tensor([1.0, -1.0, 1.0]).view(
            1, 3, 1, 1, 1
        )
        gt_grain = gt_grain.repeat(1, 1, 3, 1, 1)
        # Independently flipped grain polarity (same RMS energy, refreshed phase)
        refreshed = 0.5 + 0.08 * checker * torch.tensor([-1.0, 1.0, 1.0]).view(
            1, 3, 1, 1, 1
        )
        refreshed = refreshed.repeat(1, 1, 3, 1, 1)
        # Over-smoothed / denoised flat plastic output
        denoised = torch.full_like(gt_grain, 0.5)

        loss_fn = SpatioTemporalLoss(
            loss_weight=1.0,
            velocity_weight=0.0,
            accel_weight=0.0,
            fft_weight=0.0,
            hf_energy_weight=1.0,
        )
        l_refreshed = loss_fn(refreshed, gt_grain)
        l_denoised = loss_fn(denoised, gt_grain)
        assert isinstance(l_refreshed, torch.Tensor)
        assert isinstance(l_denoised, torch.Tensor)
        assert l_refreshed.item() < 1e-5
        assert l_denoised.item() > 0.05


class TestTemporalVideoPipeline:
    def test_paired_video_dataset_temporal_window(self) -> None:
        clip_size = 5
        temporal_window = 3
        gt_size = 64
        scale = 2
        opt = DatasetOptions(
            name="VideoTemporalTest",
            type="PairedVideoDataset",
            dataroot_gt=["datasets/train/video/hr"],
            dataroot_lq=["datasets/train/video/lr"],
            clip_size=clip_size,
            temporal_window=temporal_window,
            scale=scale,
            gt_size=gt_size,
            use_hflip=True,
            use_rot=True,
            phase="train",
        )
        dataset = PairedVideoDataset(opt)
        # 11 sample video frames; total_lr = 5 + 3 - 1 = 7 -> 11 - 7 + 1 = 5 clips
        assert len(dataset) == 5
        sample = dataset[0]
        assert "lq" in sample and "gt" in sample
        assert sample["lq"].shape == (
            clip_size + temporal_window - 1,
            3,
            gt_size // scale,
            gt_size // scale,
        )
        assert sample["gt"].shape == (temporal_window, 3, gt_size, gt_size)

    def test_srmodel_rejects_temporal_loss_without_temporal_window(self) -> None:
        opt = ReduxOptions(
            name="temporal_missing_window",
            scale=2,
            num_gpu=0,
            is_train=True,
            path=PathOptions(),
            datasets={
                "train": DatasetOptions(
                    name="train",
                    type="PairedVideoDataset",
                    clip_size=3,
                    temporal_window=1,
                    scale=2,
                    gt_size=64,
                )
            },
            network_g={
                "type": "temporalspanv2",
                "num_in_ch": 3,
                "num_out_ch": 3,
                "feature_channels": 16,
                "num_frames": 3,
            },
            train=TrainOptions(
                total_iter=10,
                optim_g={"type": "AdamW", "lr": 1e-4},
                losses=[
                    {"type": "l1loss", "loss_weight": 1.0},
                    {"type": "spatiotemporalloss", "loss_weight": 0.5},
                ],
            ),
        )
        with pytest.raises(ValueError, match="temporal_window >= 2"):
            SRModel(opt)

    def test_srmodel_temporal_step_with_fdl_and_spatiotemporal_loss(self) -> None:
        torch.manual_seed(0)
        small_tspan: dict[str, Any] = {
            "type": "temporalspanv2",
            "num_in_ch": 3,
            "num_out_ch": 3,
            "feature_channels": 16,
            "num_frames": 3,
        }
        opt = ReduxOptions(
            name="temporal_step_test",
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
                    clip_size=3,
                    temporal_window=3,
                    scale=2,
                    gt_size=64,
                    accum_iter=1,
                )
            },
            network_g=small_tspan,
            train=TrainOptions(
                total_iter=10,
                ema_decay=0.99,
                optim_g={"type": "AdamW", "lr": 1e-4},
                losses=[
                    {"type": "l1loss", "loss_weight": 1.0},
                    {
                        "type": "fdlloss",
                        "loss_weight": 0.1,
                        "backbone": "convnext_tiny",
                        "num_proj": 16,
                    },
                    {"type": "spatiotemporalloss", "loss_weight": 0.5},
                ],
            ),
        )
        model = SRModel(opt)
        # clip_size=3, temporal_window=3 -> total_lr = 5 frames, gt = 3 frames
        batch: DataFeed = {
            "lq": torch.rand(1, 5, 3, 32, 32),
            "gt": torch.rand(1, 3, 3, 64, 64),
            "lq_path": "dummy_lr.png",
            "gt_path": "dummy_hr.png",
        }
        model.feed_data(batch)
        model.optimize_parameters(
            current_iter=1, current_accum_iter=1, apply_gradient=True
        )
        assert model.output is not None
        assert model.output.shape == (1, 3, 64, 64)
        log = model.get_current_log()
        assert "l_g_l1" in log
        assert "l_g_fdl" in log
        assert "l_g_spatiotemporal" in log
        assert "l_g_total" in log
        assert all(
            bool(torch.isfinite(v).all())
            if isinstance(v, torch.Tensor)
            else torch.isfinite(torch.tensor(v)).item()
            for v in log.values()
        )

    def test_srmodel_temporal_step_with_gan_ldl_and_tfdatv2(self) -> None:
        """Verify temporal_window works with GAN, EMA/LDL, and TFDATv2 aux flow loss."""
        torch.manual_seed(0)
        small_tfdatv2: dict[str, Any] = {
            "type": "tfdatv2",
            "clip_size": 3,
            "embed_dim": 24,
            "num_groups": 1,
            "depth_per_group": 2,
            "num_heads": 2,
            "window_size": 4,
            "mid_dim": 16,
            "flow_base_ch": 8,
        }
        opt = ReduxOptions(
            name="temporal_gan_ldl_test",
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
                    clip_size=3,
                    temporal_window=3,
                    scale=2,
                    gt_size=32,
                    accum_iter=1,
                )
            },
            network_g=small_tfdatv2,
            network_d={"type": "unetdiscriminatorsn", "num_in_ch": 3, "num_feat": 16},
            train=TrainOptions(
                total_iter=10,
                ema_decay=0.99,
                reuse_d_fake_forward=True,
                optim_g={"type": "AdamW", "lr": 1e-4},
                optim_d={"type": "AdamW", "lr": 1e-4},
                losses=[
                    {"type": "charbonnierloss", "loss_weight": 1.0},
                    {"type": "ldlloss", "loss_weight": 0.5},
                    {"type": "spatiotemporalloss", "loss_weight": 0.5},
                    {"type": "ganloss", "gan_type": "vanilla", "loss_weight": 0.1},
                ],
            ),
        )
        model = SRModel(opt)
        batch: DataFeed = {
            "lq": torch.rand(1, 5, 3, 16, 16),
            "gt": torch.rand(1, 3, 3, 32, 32),
            "lq_path": "dummy_lr.png",
            "gt_path": "dummy_hr.png",
        }
        model.feed_data(batch)
        model.optimize_parameters(
            current_iter=1, current_accum_iter=1, apply_gradient=True
        )
        assert model.output is not None
        assert model.output.shape == (1, 3, 32, 32)
        log = model.get_current_log()
        assert "l_g_spatiotemporal" in log
        assert "l_g_ldl" in log
        assert "l_g_gan" in log
        assert "l_d_real" in log
        assert "l_d_fake" in log
        assert all(
            bool(torch.isfinite(v).all())
            if isinstance(v, torch.Tensor)
            else torch.isfinite(torch.tensor(v)).item()
            for v in log.values()
        )


class TestRpGANLoss:
    def test_rpgan_relativistic_and_drift_penalty(self) -> None:
        from traiNNer.losses.gan_loss import GANLoss, MultiScaleGANLoss

        loss_fn = GANLoss(loss_weight=0.1, gan_type="rpgan", drift_weight=0.001)
        assert loss_fn.is_relativistic

        real = torch.tensor([[2.0, 2.0]], requires_grad=True)
        fake = torch.tensor([[1.0, 1.0]], requires_grad=True)

        # Generator loss is shift-invariant (no drift term on is_disc=False)
        lg_base = loss_fn(fake, True, is_disc=False, ref=real.detach())
        lg_shifted = loss_fn(
            fake - 50.0, True, is_disc=False, ref=(real - 50.0).detach()
        )
        assert torch.allclose(lg_base, lg_shifted, atol=1e-5)

        # Discriminator loss adds zero-centering drift penalty when logits drift
        ld_near_zero = loss_fn(real, True, is_disc=True, ref=fake.detach())
        ld_drifted = loss_fn(
            real - 50.0, True, is_disc=True, ref=(fake - 50.0).detach()
        )
        assert ld_drifted > ld_near_zero + 1.0

        # MultiScaleGANLoss supports list inputs + list refs
        ms_loss = MultiScaleGANLoss(
            loss_weight=0.1, gan_type="rpgan", drift_weight=0.001
        )
        out_ms = ms_loss(
            [fake, fake * 0.5], True, is_disc=False, ref=[real.detach(), real.detach()]
        )
        assert torch.isfinite(out_ms)

    @pytest.mark.parametrize("reuse_fake", [True, False])
    def test_srmodel_rpgan_step_and_real_forward_reuse(self, reuse_fake: bool) -> None:
        torch.manual_seed(0)
        opt = ReduxOptions(
            name=f"rpgan_reuse_{reuse_fake}",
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
                total_iter=10,
                reuse_d_fake_forward=reuse_fake,
                optim_g={"type": "AdamW", "lr": 1e-4},
                optim_d={"type": "AdamW", "lr": 1e-4},
                losses=[
                    {"type": "oklabwaveletloss", "loss_weight": 0.75},
                    {"type": "ganloss", "gan_type": "rpgan", "loss_weight": 0.1},
                ],
            ),
        )
        model = SRModel(opt)
        assert model.net_d is not None
        d_calls = 0
        orig_forward = model.net_d.forward

        def counting_forward(x: torch.Tensor) -> torch.Tensor:
            nonlocal d_calls
            d_calls += 1
            return orig_forward(x)

        model.net_d.forward = counting_forward  # type: ignore[method-assign]
        batch: DataFeed = {
            "lq": torch.rand(2, 3, 32, 32),
            "gt": torch.rand(2, 3, 32, 32),
            "lq_path": "dummy_lr.png",
            "gt_path": "dummy_hr.png",
        }
        model.feed_data(batch)
        model.optimize_parameters(
            current_iter=1, current_accum_iter=1, apply_gradient=True
        )
        log = model.get_current_log()
        assert all(
            bool(torch.isfinite(v).all())
            if isinstance(v, torch.Tensor)
            else torch.isfinite(torch.tensor(v)).item()
            for v in log.values()
        )
        # reuse_d_fake_forward reuses BOTH fake and real D forwards (2 calls vs 4)
        assert d_calls == (2 if reuse_fake else 4)


class TestLossValidationEdgeCases:
    def test_convnext_rejects_unknown_tap_and_negative_weights(self) -> None:
        from traiNNer.losses.convnext_perceptual_loss import ConvNeXtPerceptualLoss

        with pytest.raises(ValueError, match="Unknown ConvNeXt tap"):
            ConvNeXtPerceptualLoss(
                loss_weight=0.01, layer_weights={"stage0": 1.0, "typo": 0.5}
            )
        with pytest.raises(ValueError, match="must be >= 0"):
            ConvNeXtPerceptualLoss(loss_weight=0.01, dists_weight=-0.1)

    def test_oklab_validation_and_zero_swt_skip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from traiNNer.losses.oklab_wavelet_loss import OklabWaveletLoss

        with pytest.raises(ValueError, match="must be >= 0"):
            OklabWaveletLoss(loss_weight=1.0, pixel_weight=-0.5)

        loss_fn = OklabWaveletLoss(
            loss_weight=1.0, pixel_weight=1.0, base_weight=0.0, detail_weight=0.0
        )
        with pytest.raises(ValueError, match="3-channel RGB"):
            loss_fn(torch.rand(1, 1, 16, 16), torch.rand(1, 1, 16, 16))

        swt_called = False

        def fail_swt(*args: Any, **kwargs: Any) -> Any:
            nonlocal swt_called
            swt_called = True
            raise AssertionError("_swt_step should be skipped when detail/base are 0")

        monkeypatch.setattr(loss_fn, "_swt_step", fail_swt)
        out = loss_fn(torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16))
        assert isinstance(out, torch.Tensor) and torch.isfinite(out)
        assert not swt_called
