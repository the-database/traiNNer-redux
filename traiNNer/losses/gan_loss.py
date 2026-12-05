import math

import torch
from torch import Tensor, autograd, nn
from torch.nn import functional as F  # noqa: N812

from traiNNer.utils.registry import LOSS_REGISTRY

USE_BOOL_TARGET = {"wgan", "wgan_softplus", "rpgan"}


@LOSS_REGISTRY.register()
class GANLoss(nn.Module):
    """Define GAN loss.

    Args:
        gan_type (str): Support 'vanilla', 'lsgan', 'wgan', 'wgan_softplus',
            'hinge', 'rpgan' (Relativistic Pairing GAN from R3GAN).
        real_label_val (float): The value for real label. Default: 1.0.
        fake_label_val (float): The value for fake label. Default: 0.0.
        loss_weight (float): Loss weight. Default: 1.0.
            Note that loss_weight is only for generators; and it is always 1.0
            for discriminators.
        drift_weight (float): Zero-centering logit drift penalty applied to
            discriminator outputs for ``rpgan`` (prevents shift-invariant
            relativistic logits from drifting into FP16 precision loss).
            Default: 0.001.
    """

    def __init__(
        self,
        loss_weight: float,
        gan_type: str = "vanilla",
        real_label_val: float = 1.0,
        fake_label_val: float = 0.0,
        drift_weight: float = 0.001,
    ) -> None:
        super().__init__()
        if drift_weight < 0:
            raise ValueError(f"drift_weight must be >= 0, got {drift_weight}")
        self.gan_type = gan_type
        self.is_relativistic = gan_type == "rpgan"
        self.loss_weight = loss_weight
        self.real_label_val = real_label_val
        self.fake_label_val = fake_label_val
        self.drift_weight = drift_weight

        if self.gan_type == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        elif self.gan_type == "lsgan":
            self.loss = nn.MSELoss()
        elif self.gan_type == "wgan":
            self.loss = self._wgan_loss
        elif self.gan_type in ("wgan_softplus", "rpgan"):
            self.loss = self._wgan_softplus_loss
        elif self.gan_type == "hinge":
            self.loss = nn.ReLU()
        else:
            raise NotImplementedError(f"GAN type {self.gan_type} is not implemented.")

    def _wgan_loss(self, input: Tensor, target: bool | Tensor) -> Tensor:
        """wgan loss.

        Args:
            input (Tensor): Input tensor.
            target (bool): Target label.

        Returns:
            Tensor: wgan loss.
        """
        assert isinstance(target, bool)
        return -input.mean() if target else input.mean()

    def _wgan_softplus_loss(self, input: Tensor, target: bool | Tensor) -> Tensor:
        """wgan loss with soft plus. softplus is a smooth approximation to the
        ReLU function.

        In StyleGAN2, it is called:
            Logistic loss for discriminator;
            Non-saturating loss for generator.

        Args:
            input (Tensor): Input tensor.
            target (bool): Target label.

        Returns:
            Tensor: wgan loss.
        """
        assert isinstance(target, bool)
        return F.softplus(-input).mean() if target else F.softplus(input).mean()

    def get_target_label(self, input: Tensor, target_is_real: bool) -> Tensor | bool:
        """Get target label.

        Args:
            input (Tensor): Input tensor.
            target_is_real (bool): Whether the target is real or fake.

        Returns:
            (bool | Tensor): Target tensor. Return bool for wgan, otherwise,
                return Tensor.
        """

        if self.gan_type in USE_BOOL_TARGET:
            return target_is_real
        target_val = self.real_label_val if target_is_real else self.fake_label_val
        return input.new_ones(input.size()) * target_val

    def forward(
        self,
        input: Tensor,
        target_is_real: bool,
        is_disc: bool = False,
        ref: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            input (Tensor): The input for the loss module, i.e., the network
                prediction.
            target_is_real (bool): Whether the target is real or fake.
            is_disc (bool): Whether the loss for discriminators or not.
                Default: False.
            ref (Tensor | None): Optional paired reference prediction for
                relativistic GANs (e.g. ``rpgan``: ``D(real)`` when ``input`` is
                ``D(fake)``, or ``D(fake)`` when ``input`` is ``D(real)``).

        Returns:
            Tensor: GAN loss value.
        """
        if self.gan_type == "rpgan":
            input_f = input.float()
            if ref is not None:
                # Relativistic pairing (R3GAN) computed in FP32:
                # target_is_real=True (G fake-vs-real or D real-vs-fake): softplus(-(input - ref))
                # target_is_real=False (D fake-vs-real): softplus(-(ref - input))
                ref_f = ref.float()
                rel = (input_f - ref_f) if target_is_real else (ref_f - input_f)
                loss = F.softplus(-rel).mean()
            else:
                loss = self._wgan_softplus_loss(input_f, target_is_real)
            if is_disc and self.drift_weight > 0:
                loss = loss + self.drift_weight * input_f.square().mean()
        elif self.gan_type == "hinge":
            if is_disc:  # for discriminators in hinge-gan
                input = -input if target_is_real else input
                assert isinstance(self.loss, nn.ReLU)
                loss = self.loss(1 + input).mean()
            else:  # for generators in hinge-gan
                loss = -input.mean()
        else:  # other gan types
            target_label = self.get_target_label(input, target_is_real)
            loss = self.loss(input, target_label)

        # loss_weight is always 1.0 for discriminators
        return loss


@LOSS_REGISTRY.register()
class MultiScaleGANLoss(GANLoss):
    """
    MultiScaleGANLoss accepts a list of predictions
    """

    def __init__(
        self,
        loss_weight: float,
        gan_type: str = "vanilla",
        real_label_val: float = 1.0,
        fake_label_val: float = 0.0,
        drift_weight: float = 0.001,
    ) -> None:
        super().__init__(
            loss_weight, gan_type, real_label_val, fake_label_val, drift_weight
        )

    def forward(
        self,
        input: Tensor | list[Tensor],
        target_is_real: bool,
        is_disc: bool = False,
        ref: Tensor | list[Tensor] | None = None,
    ) -> Tensor:
        """
        The input is a list of tensors, or a list of (a list of tensors)
        """
        if isinstance(input, list):
            assert len(input) > 0
            # A float zero made on the device. torch.tensor(0) was int64, so the
            # first += of a float loss raised, and it was a blocking host-to-device copy.
            loss = torch.zeros((), device=input[0].device)
            for idx, pred_i_wrapper in enumerate(input):
                pred_i = pred_i_wrapper
                if isinstance(pred_i, list):
                    # Only compute GAN loss for the last layer
                    # in case of multiscale feature matching
                    pred_i = pred_i[-1]
                ref_i: Tensor | None = None
                if isinstance(ref, list):
                    ref_w = ref[idx]
                    ref_i = ref_w[-1] if isinstance(ref_w, list) else ref_w
                # Safe operation: 0-dim tensor calling self.mean() does nothing
                loss_tensor = (
                    super().forward(pred_i, target_is_real, is_disc, ref=ref_i).mean()
                )
                loss += loss_tensor
            return loss / len(input)
        else:
            assert ref is None or isinstance(ref, Tensor)
            return super().forward(input, target_is_real, is_disc, ref=ref)


def r1_penalty(real_pred: Tensor, real_img: Tensor) -> Tensor:
    """R1 regularization for discriminator. The core idea is to
    penalize the gradient on real data alone: when the
    generator distribution produces the true data distribution
    and the discriminator is equal to 0 on the data manifold, the
    gradient penalty ensures that the discriminator cannot create
    a non-zero gradient orthogonal to the data manifold without
    suffering a loss in the GAN game.

    Reference: Eq. 9 in Which training methods for GANs do actually converge.
    """
    grad_real = autograd.grad(
        outputs=real_pred.sum(), inputs=real_img, create_graph=True
    )[0]
    grad_penalty = grad_real.pow(2).view(grad_real.shape[0], -1).sum(1).mean()
    return grad_penalty


def g_path_regularize(
    fake_img: Tensor, latents: Tensor, mean_path_length: Tensor, decay: float = 0.01
) -> tuple[Tensor, Tensor, Tensor]:
    noise = torch.randn_like(fake_img) / math.sqrt(
        fake_img.shape[2] * fake_img.shape[3]
    )
    grad = autograd.grad(
        outputs=(fake_img * noise).sum(), inputs=latents, create_graph=True
    )[0]
    path_lengths = torch.sqrt(grad.pow(2).sum(2).mean(1))

    path_mean = mean_path_length + decay * (path_lengths.mean() - mean_path_length)

    path_penalty = (path_lengths - path_mean).pow(2).mean()

    return path_penalty, path_lengths.detach().mean(), path_mean.detach()


def gradient_penalty_loss(
    discriminator: nn.Module,
    real_data: Tensor,
    fake_data: Tensor,
    weight: Tensor | None = None,
) -> Tensor:
    """Calculate gradient penalty for wgan-gp.

    Args:
        discriminator (nn.Module): Network for the discriminator.
        real_data (Tensor): Real input data.
        fake_data (Tensor): Fake input data.
        weight (Tensor): Weight tensor. Default: None.

    Returns:
        Tensor: A tensor for gradient penalty.
    """

    batch_size = real_data.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1).to(real_data)

    # interpolate between real_data and fake_data
    interpolates = alpha * real_data + (1.0 - alpha) * fake_data
    interpolates = interpolates.detach().requires_grad_()

    disc_interpolates = discriminator(interpolates)
    gradients = autograd.grad(
        outputs=disc_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(disc_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    if weight is not None:
        gradients = gradients * weight

    gradients_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    if weight is not None:
        gradients_penalty /= torch.mean(weight)

    return gradients_penalty
