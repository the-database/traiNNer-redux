import torch
from torch import Tensor, nn

from traiNNer.utils.diffjpeg import DiffJPEG


class ColorNoise(nn.Module):
    """Adds colour noise to a random part of an LQ batch (RGB in [0, 1]), as unwanted noise to remove.

    Per picked sample: independent R, G and B noise plus 0 to 1.5 times as much noise shared by the
    channels, softened by a Gaussian of up to 1 px and scaled to a luma std of 1 to `sigma_max` 8-bit
    codes. Half of the picked samples are then JPEG compressed at quality 75 to 95, and all of them
    are rounded to 8 bits. The noise has colour (JPEG can remove it when it is weak), which sets it apart from (nearly monochrome)
    film grain that a dataset may want kept.
    """

    def __init__(self, prob: float, sigma_max: float) -> None:
        super().__init__()
        if not 0 <= prob <= 1:
            raise ValueError(f"lq_noise_prob must be from 0 to 1, got {prob}")
        if sigma_max < 1:
            raise ValueError(f"lq_noise_sigma must be at least 1, got {sigma_max}")
        self.prob = prob
        self.sigma_max = sigma_max
        self.luma: Tensor
        self.jpeg = DiffJPEG(differentiable=False)
        self.register_buffer(
            "luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), False
        )

    @torch.no_grad()
    def forward(self, lq: Tensor) -> Tensor:
        n, c, h, w = lq.shape
        if c != 3:
            raise ValueError(f"lq_noise needs RGB inputs, got {c} channels")

        def u(lo: float, hi: float) -> Tensor:
            return torch.empty(n, 1, 1, 1, device=lq.device).uniform_(lo, hi)

        x = lq.float()
        noise = torch.randn_like(x) + u(0, 1.5) * torch.randn_like(x[:, :1])
        # Gaussian softening in the frequency domain, with its own width per sample
        fy = torch.fft.fftfreq(h, device=x.device).view(1, 1, h, 1)
        fx = torch.fft.rfftfreq(w, device=x.device).view(1, 1, 1, -1)
        low = torch.exp(-2 * (torch.pi * u(0, 1)) ** 2 * (fy**2 + fx**2))
        noise = torch.fft.irfft2(torch.fft.rfft2(noise) * low, s=(h, w))
        std = (noise * self.luma).sum(1, keepdim=True).std((2, 3), keepdim=True)
        out = (x + noise / std * u(1, self.sigma_max) / 255).clamp(0, 1)
        jpeg = self.jpeg(out, quality=u(75, 95).view(n)).clamp(0, 1)
        out = torch.where(u(0, 1) < 0.5, jpeg, out)
        out = (out * 255).round() / 255
        out = torch.where(u(0, 1) < self.prob, out, x)
        return out.to(lq.dtype).contiguous(
            memory_format=torch.channels_last
            if lq.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )
