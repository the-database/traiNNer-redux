# Modified from https://github.com/psyrocloud/MS-SSIM_L1_LOSS/blob/main/MS_SSIM_L1_loss.py
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from traiNNer.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class MSSSIML1Loss(nn.Module):
    def __init__(
        self,
        loss_weight: float,
        gaussian_sigmas: list[float] | None = None,
        data_range: float = 1.0,
        k: tuple[float, float] = (0.01, 0.03),
        alpha: float = 0.1,
        cuda_dev: int = 0,
    ) -> None:
        if gaussian_sigmas is None:
            gaussian_sigmas = [0.5, 1.0, 2.0, 4.0, 8.0]
        super().__init__()
        self.DR = data_range
        self.C1 = (k[0] * data_range) ** 2
        self.C2 = (k[1] * data_range) ** 2
        self.pad = int(2 * gaussian_sigmas[-1])
        self.alpha = alpha
        filter_size = int(4 * gaussian_sigmas[-1] + 1)
        g_masks_v = torch.zeros((3 * len(gaussian_sigmas), 1, filter_size, 1))
        g_masks_h = torch.zeros((3 * len(gaussian_sigmas), 1, 1, filter_size))
        for idx, sigma in enumerate(gaussian_sigmas):
            g1d = self._fspecial_gauss_1d(filter_size, sigma)
            # r0,g0,b0,r1,g1,b1,...,rM,gM,bM
            for c in range(3):
                g_masks_v[3 * idx + c, 0, :, 0] = g1d
                g_masks_h[3 * idx + c, 0, 0, :] = g1d
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.register_buffer("g_masks_v", g_masks_v.to(device))
        self.register_buffer("g_masks_h", g_masks_h.to(device))
        self.num_groups_out = 3 * len(gaussian_sigmas)
        self.loss_weight = loss_weight

    def _fspecial_gauss_1d(self, size: int, sigma: float) -> Tensor:
        """Create 1-D gauss kernel
        Args:
            size (int): the size of gauss kernel
            sigma (float): sigma of normal distribution

        Returns:
            torch.Tensor: 1D kernel (size)
        """
        coords = torch.arange(size).to(dtype=torch.float)
        coords -= size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g /= g.sum()
        return g.reshape(-1)

    def _fspecial_gauss_2d(self, size: int, sigma: float) -> Tensor:
        """Create 2-D gauss kernel
        Args:
            size (int): the size of gauss kernel
            sigma (float): sigma of normal distribution

        Returns:
            torch.Tensor: 2D kernel (size x size)
        """
        gaussian_vec = self._fspecial_gauss_1d(size, sigma)
        return torch.outer(gaussian_vec, gaussian_vec)

    def _gaussian_conv(self, inp: Tensor) -> Tensor:
        assert isinstance(self.g_masks_v, Tensor)
        assert isinstance(self.g_masks_h, Tensor)
        out = F.conv2d(inp, self.g_masks_v, groups=3, padding=(self.pad, 0))
        return F.conv2d(
            out, self.g_masks_h, groups=self.num_groups_out, padding=(0, self.pad)
        )

    @torch.amp.custom_fwd(cast_inputs=torch.float32, device_type="cuda")  # pyright: ignore[reportPrivateImportUsage] # https://github.com/pytorch/pytorch/issues/131765
    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        assert isinstance(self.g_masks_v, Tensor)
        assert isinstance(self.g_masks_h, Tensor)
        mux = self._gaussian_conv(x)
        with torch.no_grad():
            muy = self._gaussian_conv(y)
            muy2 = muy * muy
            sigmay2 = self._gaussian_conv(y * y) - muy2

        mux2 = mux * mux
        muxy = mux * muy

        sigmax2 = self._gaussian_conv(x * x) - mux2
        sigmaxy = self._gaussian_conv(x * y) - muxy

        # l(j), cs(j) in MS-SSIM
        l = (2 * muxy + self.C1) / (mux2 + muy2 + self.C1)  # [B, 15, H, W]
        cs = (2 * sigmaxy + self.C2) / (sigmax2 + sigmay2 + self.C2)

        lm = l[:, -1, :, :] * l[:, -2, :, :] * l[:, -3, :, :]
        pics = cs.prod(dim=1)

        loss_ms_ssim = 1 - lm * pics  # [B, H, W]

        loss_l1 = F.l1_loss(x, y, reduction="none")  # [B, 3, H, W]
        # average l1 loss in 3 channels
        gaussian_l1 = F.conv2d(
            F.conv2d(
                loss_l1,
                self.g_masks_v.narrow(dim=0, start=-3, length=3),
                groups=3,
                padding=(self.pad, 0),
            ),
            self.g_masks_h.narrow(dim=0, start=-3, length=3),
            groups=3,
            padding=(0, self.pad),
        ).mean(1)  # [B, H, W]

        loss_mix = self.alpha * loss_ms_ssim + (1 - self.alpha) * gaussian_l1 / self.DR

        return loss_mix.mean()
