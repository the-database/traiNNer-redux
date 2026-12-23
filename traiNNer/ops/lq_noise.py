import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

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


class RandomHalftone(nn.Module):
    """Replaces a random part of an LQ batch (RGB in [0, 1]) with a halftone made from the GT, as a
    print that was scanned and downscaled until its dots nearly vanish.

    Follows a common offline recipe: draw CMYK dots at a high resolution (8x the LQ) with the default
    screen angles of Photoshop's Color Halftone, downscale in two steps (the first by a random factor)
    with random filters, JPEG compress at quality 50 to 99, and match the local average colour to the
    GT's. Unlike offline files, the dot spacing (0.6 to 1.3 LQ pixels), the rotation of the whole
    screen, the dot positions and the black generation are also random, so no pattern repeats.
    """

    UP = 8

    def __init__(self, prob: float, scale: int) -> None:
        super().__init__()
        if not 0 <= prob <= 1:
            raise ValueError(f"lq_halftone_prob must be from 0 to 1, got {prob}")
        self.prob = prob
        self.scale = scale
        self.jpeg = DiffJPEG(differentiable=False)
        self.luma: Tensor
        self.register_buffer(
            "luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), False
        )
        # paper-relative transmittance of the C, M, Y and K inks (Japan Color solids)
        inks = [[0, 160, 233], [228, 0, 127], [255, 241, 0], [35, 24, 21]]
        self.inks: Tensor
        self.register_buffer("inks", torch.tensor(inks).float() / 255, False)
        self.angles: Tensor
        self.register_buffer("angles", torch.tensor([108.0, 162.0, 90.0, 45.0]), False)
        # spot value below which a given share of the screen cell lies, so dots cover what they should
        t = (torch.arange(256) + 0.5) / 256 * 2 * torch.pi
        spot = (torch.cos(t)[:, None] + torch.cos(t)[None]).flatten().sort().values
        self.cdf: Tensor
        self.register_buffer("cdf", spot[::256].contiguous(), False)

    @torch.no_grad()
    def forward(self, lq: Tensor, gt: Tensor) -> Tensor:
        n, c, h, w = lq.shape
        if c != 3 or gt.shape != (n, 3, h * self.scale, w * self.scale):
            raise ValueError(f"unexpected shapes: lq {lq.shape}, gt {gt.shape}")
        pick = (torch.rand(n) < self.prob).nonzero().flatten().tolist()
        if not pick:
            return lq
        out = lq.clone(memory_format=torch.preserve_format)
        for i in pick:  # one at a time: the dots are drawn at 64x the LQ's pixel count
            out[i] = self._halftone(gt[i : i + 1].float(), h, w)[0].to(lq.dtype)
        return out

    def _halftone(self, gt: Tensor, h: int, w: int) -> Tensor:
        dev = gt.device

        def u(lo: float, hi: float) -> Tensor:
            return torch.empty((), device=dev).uniform_(lo, hi)

        def resize(x: Tensor, size: tuple[int, int]) -> Tensor:
            return F.interpolate(x, size, mode="bicubic", antialias=True)

        size = (h * self.UP, w * self.UP)
        big = resize(gt, size).clamp(0, 1)
        cmy = 1 - big[0]
        k = cmy.amin(0, keepdim=True) * u(0.3, 1)
        ink = torch.cat(((cmy - k) / (1 - k).clamp(min=1e-3), k))
        y = torch.arange(size[0], device=dev).float().view(1, -1, 1)
        x = torch.arange(size[1], device=dev).float().view(1, 1, -1)
        a = torch.deg2rad(self.angles + u(0, 90)).view(4, 1, 1)
        freq = 2 * torch.pi / (u(0.6, 1.3) * self.UP)
        off = torch.rand(2, 4, 1, 1, device=dev) * 2 * torch.pi
        spot = torch.cos((x * a.cos() + y * a.sin()) * freq + off[0])
        spot = spot + torch.cos((y * a.cos() - x * a.sin()) * freq + off[1])
        level = self.cdf[(ink * 255).round().long().clamp(0, 255)]
        dots = (spot < level).float()  # 4, H, W
        dots = torch.where(ink < 1 / 510, 0.0, dots)
        cover = 1 - dots[:, None] * (1 - self.inks.view(4, 3, 1, 1))
        small = cover.prod(0, keepdim=True)
        f = float(torch.empty(()).uniform_(1 / 6, 0.9)) * self.UP
        small = self._resample(small, (round(h * f), round(w * f)))
        small = self._resample(small, (h, w)).clamp(0, 1)
        # JPEG for the luma only: DiffJPEG's chroma is always 4:2:0 and coarsely quantized, which would
        # wipe out the dots' colour. The chroma is subsampled below instead, as the offline sets do.
        chroma = small - (small * self.luma).sum(1, keepdim=True)
        small = (self.jpeg(small, quality=u(50, 99).view(1)) * self.luma).sum(1, True)
        half = F.avg_pool2d(chroma, 2, ceil_mode=True)
        mode = "nearest" if torch.rand(()) < 0.5 else "bilinear"
        small = small + F.interpolate(half, scale_factor=2, mode=mode)[:, :, :h, :w]
        d = small - resize(gt, (h, w))
        res = (small - self._blur(d, 2.0)).clamp(0, 1)
        return (res * 255).round() / 255

    def _resample(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        """Resize with a random filter: bilinear, or bicubic that is plain, smoother or sharper."""
        kind = int(torch.randint(4, ()))
        mode = "bilinear" if kind == 0 else "bicubic"
        y = F.interpolate(x, size, mode=mode, antialias=True)
        if kind == 1:
            y = self._blur(y, 0.4)
        elif kind == 2:
            y = y + 0.4 * (y - self._blur(y, 0.6))
        return y

    @staticmethod
    def _blur(x: Tensor, sigma: float) -> Tensor:
        r = min(max(int(3 * sigma), 1), x.shape[-1] - 1, x.shape[-2] - 1)
        t = torch.arange(-r, r + 1, device=x.device).float()
        g = torch.exp(-(t**2) / (2 * sigma**2))
        g = (g / g.sum()).expand(3, 1, -1)
        x = F.pad(x, (r, r, r, r), mode="reflect")
        return F.conv2d(F.conv2d(x, g[:, :, None], groups=3), g[..., None], groups=3)
