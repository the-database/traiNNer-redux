import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from traiNNer.ops.photoshop_resize import FILTERS, photoshop_resize
from traiNNer.utils.diffjpeg import DiffJPEG


class ChromaSubsample(nn.Module):
    """Halves the chroma resolution of a random part of an LQ batch (RGB in [0, 1]), as 4:2:0 images do.

    Per picked sample the chroma of every 2x2 pixels is averaged, then scaled back up with nearest
    neighbour (half of the time) or bilinear. The 2x2 pixels start at a random row and column parity,
    as they do in an image cropped or resized after its subsampling. Luma stays as it is and the result
    is rounded to 8 bits.
    """

    def __init__(self, prob: float) -> None:
        super().__init__()
        if not 0 <= prob <= 1:
            raise ValueError(f"lq_chroma_prob must be from 0 to 1, got {prob}")
        self.prob = prob
        self.luma: Tensor
        self.register_buffer(
            "luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), False
        )

    @staticmethod
    def _halve(x: Tensor, dim: int, bilinear: Tensor) -> Tensor:
        """Averages pairs along `dim` and scales them back up, with a random pair start per sample."""
        n, size = x.shape[0], x.shape[dim]
        shape = [n, 1, 1, 1]
        shape[dim] = size
        pos = torch.arange(size, device=x.device).expand(n, -1)
        second = (pos + torch.randint(0, 2, (n, 1), device=x.device)) % 2
        start = pos - second

        def pair(first: Tensor) -> Tensor:
            a, b = (
                x.gather(dim, i.clamp(0, size - 1).view(shape).expand_as(x))
                for i in (first, first + 1)
            )
            return (a + b) / 2

        near = start + 4 * second - 2
        near = torch.where((near < -1) | (near >= size), start, near)  # past the edge
        own, near = pair(start), pair(near)
        return torch.where(bilinear, 0.75 * own + 0.25 * near, own)

    @torch.no_grad()
    def forward(self, lq: Tensor) -> Tensor:
        n, c = lq.shape[:2]
        if c != 3:
            raise ValueError(f"lq_chroma_prob needs RGB inputs, got {c} channels")
        x = lq.float()
        y = (x * self.luma).sum(1, keepdim=True)
        bilinear = torch.rand(n, 1, 1, 1, device=lq.device) < 0.5
        # the luma of `x - y` is 0 and stays 0 when averaged, so only chroma changes
        chroma = self._halve(self._halve(x - y, 2, bilinear), 3, bilinear)
        out = ((y + chroma).clamp(0, 1) * 255).round() / 255
        pick = torch.rand(n, 1, 1, 1, device=lq.device) < self.prob
        return (
            torch.where(pick, out, x)
            .to(lq.dtype)
            .contiguous(
                memory_format=torch.channels_last
                if lq.is_contiguous(memory_format=torch.channels_last)
                else torch.contiguous_format
            )
        )


class ColorNoise(nn.Module):
    """Adds colour noise to a random part of an LQ batch (RGB in [0, 1]), as unwanted noise to remove.

    Per picked sample: independent R, G and B noise plus 0 to 1.5 times as much noise shared by the
    channels, softened by a Gaussian of up to 1 px and scaled to a luma std of 1 to `sigma_max` 8-bit
    codes. Half of the picked samples are then JPEG compressed at quality 75 to 95, and all of them
    are rounded to 8 bits. The noise has colour (JPEG can remove it when it is weak), which sets it apart from (nearly monochrome)
    film grain that a dataset may want kept. JPEG and the shared noise can still leave noise that is almost
    grey, which teaches a model to remove fine grey texture too: samples whose noise has a chroma to luma
    ratio under `min_chroma` stay clean instead.
    """

    def __init__(self, prob: float, sigma_max: float, min_chroma: float = 0) -> None:
        super().__init__()
        if not 0 <= prob <= 1:
            raise ValueError(f"lq_noise_prob must be from 0 to 1, got {prob}")
        if sigma_max < 1:
            raise ValueError(f"lq_noise_sigma must be at least 1, got {sigma_max}")
        if min_chroma < 0:
            raise ValueError(f"lq_noise_min_chroma can't be negative, got {min_chroma}")
        self.prob = prob
        self.sigma_max = sigma_max
        self.min_chroma = min_chroma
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
        quality = u(75, 95).view(n)
        jpeg = self.jpeg(out, quality=quality).clamp(0, 1)
        use_jpeg = u(0, 1) < 0.5
        out = torch.where(use_jpeg, jpeg, out)
        out = (out * 255).round() / 255
        pick = u(0, 1) < self.prob
        if self.min_chroma > 0:
            # the noise alone: compared with the same image without it, compressed the same way
            clean = torch.where(use_jpeg, self.jpeg(x, quality=quality).clamp(0, 1), x)
            diff = out - clean
            y = (diff * self.luma).sum(1, keepdim=True)
            chroma = (diff - y)[:, ::2].std((2, 3)).mean(1).view(n, 1, 1, 1)
            pick &= chroma >= self.min_chroma * y.std((2, 3), keepdim=True)
        out = torch.where(pick, out, x)
        return out.to(lq.dtype).contiguous(
            memory_format=torch.channels_last
            if lq.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )


# luma and chroma quantization tables of Photoshop's Save for Web at quality 52, 59, 66, 73, 80, 87, 93, 99
# fmt: off
_PS_JPEG = (
    (8, 5, 5, 8, 11, 13, 15, 17, 5, 6, 6, 7, 10, 12, 12, 14, 5, 6, 6, 8, 12, 13, 17, 23, 8, 7, 8, 13, 12, 18, 23, 33,
     11, 10, 12, 12, 19, 25, 32, 37, 13, 12, 13, 18, 25, 32, 37, 37, 15, 12, 17, 23, 32, 37, 37, 37, 17, 14, 23, 33, 37, 37, 37, 37),
    (8, 9, 15, 29, 32, 37, 37, 37, 9, 14, 19, 26, 37, 37, 37, 37, 15, 19, 21, 37, 37, 37, 37, 37, 29, 26, 37, 37, 37, 37, 37, 37,
     32, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37),
    (7, 5, 5, 7, 9, 11, 13, 16, 5, 5, 5, 6, 8, 10, 12, 12, 5, 5, 5, 7, 10, 12, 14, 20, 7, 6, 7, 11, 12, 15, 20, 29,
     9, 8, 10, 12, 16, 21, 28, 32, 11, 10, 12, 15, 21, 28, 32, 32, 13, 12, 14, 20, 28, 32, 32, 32, 16, 12, 20, 29, 32, 32, 32, 32),
    (7, 7, 13, 25, 27, 32, 32, 32, 7, 12, 16, 22, 32, 32, 32, 32, 13, 16, 18, 32, 32, 32, 32, 32, 25, 22, 32, 32, 32, 32, 32, 32,
     27, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32),
    (5, 3, 3, 5, 7, 8, 10, 12, 3, 4, 4, 5, 6, 8, 10, 12, 3, 4, 4, 5, 8, 11, 12, 15, 5, 5, 5, 8, 11, 12, 15, 22,
     7, 6, 8, 11, 12, 16, 21, 24, 8, 8, 11, 12, 16, 21, 24, 24, 10, 10, 12, 15, 21, 24, 24, 24, 12, 12, 15, 22, 24, 24, 24, 24),
    (5, 6, 10, 19, 20, 24, 24, 24, 6, 9, 12, 17, 24, 24, 24, 24, 10, 12, 14, 24, 24, 24, 24, 24, 19, 17, 24, 24, 24, 24, 24, 24,
     20, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24),
    (4, 2, 2, 4, 5, 6, 7, 9, 2, 3, 3, 3, 4, 6, 7, 9, 2, 3, 3, 4, 6, 8, 10, 12, 4, 3, 4, 6, 7, 11, 12, 15,
     5, 4, 6, 7, 11, 12, 15, 17, 6, 6, 8, 11, 12, 15, 17, 17, 7, 7, 10, 12, 15, 17, 17, 17, 9, 9, 12, 15, 17, 17, 17, 17),
    (4, 4, 7, 13, 19, 20, 17, 17, 4, 6, 9, 14, 17, 17, 17, 17, 7, 9, 13, 17, 17, 17, 17, 17, 13, 14, 17, 17, 17, 17, 17, 17,
     19, 17, 17, 17, 17, 17, 17, 17, 20, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17),
    (2, 2, 2, 2, 3, 4, 5, 6, 2, 2, 2, 2, 3, 4, 5, 6, 2, 2, 2, 2, 4, 5, 7, 9, 2, 2, 2, 4, 5, 7, 9, 12,
     3, 3, 4, 5, 8, 10, 12, 12, 4, 4, 5, 7, 10, 12, 12, 12, 5, 5, 7, 9, 12, 12, 12, 12, 6, 6, 9, 12, 12, 12, 12, 12),
    (3, 3, 5, 9, 13, 15, 15, 15, 3, 4, 6, 11, 14, 12, 12, 12, 5, 6, 9, 14, 12, 12, 12, 12, 9, 11, 14, 12, 12, 12, 12, 12,
     13, 14, 12, 12, 12, 12, 12, 12, 15, 12, 12, 12, 12, 12, 12, 12, 15, 12, 12, 12, 12, 12, 12, 12, 15, 12, 12, 12, 12, 12, 12, 12),
    (2, 1, 1, 2, 2, 3, 3, 4, 1, 1, 1, 1, 2, 2, 3, 4, 1, 1, 1, 2, 2, 3, 5, 6, 2, 1, 2, 3, 3, 5, 6, 9,
     2, 2, 2, 3, 5, 7, 9, 10, 3, 2, 3, 5, 7, 9, 10, 10, 3, 3, 5, 6, 9, 10, 10, 10, 4, 4, 6, 9, 10, 10, 10, 10),
    (2, 2, 3, 6, 9, 10, 10, 10, 2, 3, 4, 7, 10, 10, 10, 10, 3, 4, 6, 10, 10, 10, 10, 10, 6, 7, 10, 10, 10, 10, 10, 10,
     9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10),
    (1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 2, 2, 3, 4, 1, 1, 1, 2, 2, 3, 4, 6,
     1, 1, 2, 2, 3, 4, 5, 6, 2, 2, 2, 3, 4, 5, 6, 6, 2, 2, 3, 4, 5, 6, 6, 6, 2, 2, 4, 6, 6, 6, 6, 6),
    (1, 1, 2, 4, 5, 6, 6, 6, 1, 2, 2, 4, 6, 6, 6, 6, 2, 2, 3, 6, 6, 6, 6, 6, 4, 4, 6, 6, 6, 6, 6, 6,
     5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6),
    (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2, 3,
     1, 1, 1, 1, 2, 2, 3, 3, 1, 1, 1, 1, 2, 3, 3, 3, 1, 1, 1, 2, 3, 3, 3, 3, 1, 1, 2, 3, 3, 3, 3, 3),
    (1, 1, 1, 2, 3, 3, 3, 3, 1, 1, 1, 2, 3, 3, 3, 3, 1, 1, 2, 3, 3, 3, 3, 3, 2, 2, 3, 3, 3, 3, 3, 3,
     3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3),
)
# fmt: on
# sRGB of the 16 overprints of Japan Color 2011 Coated inks; bit 0 is C, then M, Y, K
# fmt: off
_OVERPRINTS = (
    (255, 255, 255), (0, 165, 238), (244, 29, 129), (37, 34, 131),
    (255, 250, 12), (0, 139, 69), (227, 31, 26), (62, 72, 61),
    (40, 35, 26), (0, 25, 48), (67, 0, 23), (0, 0, 43),
    (51, 49, 6), (0, 51, 7), (77, 0, 0), (0, 0, 0),
)
# Photoshop's CMYK (255 is full ink) for R, G, B at 0, 64, 128, 191, 255; B runs fastest
_SEPARATION = (
    (229, 222, 210, 201), (246, 241, 64, 153), (252, 255, 0, 29), (251, 245, 0, 0), (250, 236, 0, 0),
    (221, 143, 253, 116), (231, 161, 180, 108), (239, 197, 36, 41), (241, 209, 0, 0), (238, 206, 0, 0),
    (206, 58, 255, 14), (216, 75, 237, 9), (213, 87, 137, 6), (209, 100, 13, 0), (198, 118, 0, 0),
    (175, 0, 255, 0), (183, 0, 245, 0), (182, 0, 182, 0), (179, 0, 88, 0), (173, 5, 0, 0),
    (143, 0, 238, 0), (142, 0, 224, 0), (130, 0, 174, 0), (113, 0, 115, 0), (103, 0, 37, 0),
    (158, 242, 222, 164), (186, 246, 85, 135), (226, 255, 0, 19), (236, 248, 0, 0), (243, 238, 0, 0),
    (183, 162, 252, 110), (188, 169, 170, 111), (212, 205, 40, 29), (224, 211, 0, 0), (228, 206, 0, 0),
    (188, 72, 255, 16), (198, 86, 233, 10), (195, 98, 133, 6), (192, 108, 8, 0), (188, 120, 0, 0),
    (164, 0, 255, 0), (173, 0, 243, 0), (171, 0, 176, 0), (166, 0, 82, 0), (161, 16, 0, 0),
    (136, 0, 237, 0), (135, 0, 222, 0), (124, 0, 171, 0), (107, 0, 111, 0), (97, 0, 34, 0),
    (109, 252, 246, 69), (115, 251, 142, 66), (149, 253, 0, 7), (179, 245, 0, 0), (206, 234, 0, 0),
    (120, 202, 252, 47), (133, 213, 192, 39), (145, 216, 45, 12), (167, 217, 0, 0), (189, 208, 0, 0),
    (135, 105, 254, 13), (144, 116, 224, 6), (142, 123, 124, 4), (142, 130, 1, 0), (155, 130, 0, 0),
    (133, 0, 255, 1), (138, 2, 232, 0), (135, 8, 162, 0), (130, 18, 71, 0), (122, 44, 0, 0),
    (115, 0, 235, 0), (114, 0, 219, 0), (106, 0, 166, 0), (89, 0, 100, 0), (78, 0, 28, 0),
    (37, 249, 251, 18), (46, 250, 170, 15), (61, 247, 9, 3), (100, 239, 0, 0), (140, 228, 0, 0),
    (47, 218, 252, 11), (62, 224, 196, 2), (63, 222, 48, 0), (90, 217, 0, 0), (127, 207, 0, 0),
    (64, 140, 252, 7), (71, 144, 214, 0), (69, 148, 113, 0), (70, 153, 0, 0), (99, 146, 0, 0),
    (76, 34, 247, 4), (79, 40, 221, 0), (76, 47, 151, 0), (71, 56, 57, 0), (75, 67, 0, 0),
    (72, 0, 234, 0), (72, 0, 218, 0), (67, 0, 165, 0), (57, 0, 90, 0), (46, 0, 17, 0),
    (0, 240, 255, 0), (0, 244, 197, 0), (0, 243, 42, 0), (21, 227, 0, 0), (72, 213, 0, 0),
    (0, 222, 255, 0), (0, 226, 205, 0), (0, 224, 66, 0), (13, 213, 0, 0), (60, 197, 0, 0),
    (0, 162, 249, 0), (0, 164, 211, 0), (0, 166, 113, 0), (1, 166, 0, 0), (35, 152, 0, 0),
    (2, 76, 239, 0), (3, 78, 214, 0), (1, 82, 143, 0), (0, 88, 47, 0), (15, 88, 0, 0),
    (9, 0, 235, 0), (8, 0, 217, 0), (7, 0, 165, 0), (4, 0, 92, 0), (0, 0, 0, 0),
)
# fmt: on


class RandomHalftone(nn.Module):
    """Replaces a random part of an LQ batch (RGB in [0, 1]) with a halftone made from the GT, as a
    print that was scanned and downscaled in Photoshop until its dots nearly vanish.

    Copies an offline Photoshop recipe step by step, all in 8-bit CMYK: enlarge, separate for Japan Color, Color Halftone
    (radius 4, default screen angles), shrink by a random factor and then to the LQ size with random
    Photoshop filters, convert to RGB, JPEG with Save for Web's tables, match the local average
    colour to the GT's and halve the chroma resolution. Unlike offline files, the dot spacing (0.4 to
    1.3 LQ pixels), the rotation of the whole screen and the dot positions are also random, so no pattern repeats.
    """

    PITCH = 4 * 2**0.5  # dot spacing of Color Halftone at radius 4, in print pixels

    def __init__(self, prob: float, scale: int) -> None:
        super().__init__()
        if not 0 <= prob <= 1:
            raise ValueError(f"lq_halftone_prob must be from 0 to 1, got {prob}")
        self.prob = prob
        self.scale = scale
        self.angles: Tensor
        self.register_buffer("angles", torch.tensor([108.0, 162.0, 90.0, 45.0]), False)
        self.overprints: Tensor
        self.register_buffer("overprints", torch.tensor(_OVERPRINTS) / 255, False)
        self.separation: Tensor  # as a 3D image: C M Y K, R, G, B
        sep = torch.tensor(_SEPARATION).float().view(1, 5, 5, 5, 4) / 255
        self.register_buffer(
            "separation", sep.permute(0, 4, 1, 2, 3).contiguous(), False
        )
        self.tables: Tensor
        tables = torch.tensor(_PS_JPEG).float().view(-1, 2, 8, 8)
        self.register_buffer("tables", tables, False)
        k = torch.arange(8).float()
        dct = torch.cos((2 * k[None] + 1) * k[:, None] * torch.pi / 16) / 2
        dct[0] /= 2**0.5
        self.dct: Tensor
        self.register_buffer("dct", dct, False)
        ycc = [[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5]]
        self.ycc: Tensor
        self.register_buffer(
            "ycc", torch.tensor([*ycc, [0.5, -0.418688, -0.081312]]), False
        )
        # dot radius (in dot spacings) that covers a given share of the screen cell
        t = (torch.arange(256) + 0.5) / 256 - 0.5
        dist = (t[:, None] ** 2 + t[None] ** 2).sqrt().flatten().sort().values
        self.radius: Tensor
        self.register_buffer("radius", dist[::257].contiguous(), False)

    @torch.no_grad()
    def forward(self, lq: Tensor, gt: Tensor) -> Tensor:
        n, c, h, w = lq.shape
        if c != 3 or gt.shape != (n, 3, h * self.scale, w * self.scale):
            raise ValueError(f"unexpected shapes: lq {lq.shape}, gt {gt.shape}")
        pick = (torch.rand(n) < self.prob).nonzero().flatten().tolist()
        if not pick:
            return lq
        out = lq.clone(memory_format=torch.preserve_format)
        for i in pick:  # one at a time: the print has up to 200x the LQ's pixel count
            out[i] = self._halftone(gt[i].float(), h, w).to(lq.dtype)
        return out

    def _print(self, gt: Tensor, h: int, w: int, rnd: Tensor) -> Tensor:
        """CMYK dots (1 is full ink) of the enlarged GT."""
        up = self.PITCH / (0.4 + 0.9 * float(rnd[0]))
        size = (round(h * up), round(w * up))
        rgb = photoshop_resize(gt, size, "bicubic_smoother")
        grid = rgb.flip(0).permute(1, 2, 0)[None, None] * 2 - 1
        ink = F.grid_sample(self.separation, grid, align_corners=True)[0, :, 0]
        y = torch.arange(size[0], device=gt.device).float().view(1, -1, 1)
        x = torch.arange(size[1], device=gt.device).float().view(1, 1, -1)
        a = torch.deg2rad(self.angles + 90 * rnd[1]).view(4, 1, 1)
        off = rnd[2:10].view(2, 4, 1, 1)
        u = (x * a.cos() + y * a.sin()) / self.PITCH + off[0]
        v = (y * a.cos() - x * a.sin()) / self.PITCH + off[1]
        dist = ((u - u.round()) ** 2 + (v - v.round()) ** 2).sqrt()
        radius = self.radius[(ink * 255).round().long().clamp(0, 255)]
        dots = ((radius - dist) * self.PITCH + 0.5).clamp(0, 1)
        return torch.where(ink < 1 / 510, 0.0, dots)

    def _halftone(self, gt: Tensor, h: int, w: int) -> Tensor:
        rnd = torch.rand(10, device=gt.device)
        dots = self._print(gt, h, w, rnd)
        # the factor is a new resolution of 17 to 90 ppi for a 72 ppi image, so it can enlarge a bit
        f = float(torch.empty(()).uniform_(100 / 6, 90)) / 72
        first = FILTERS[int(torch.randint(4, ()))]
        second = FILTERS[int(torch.randint(3 if first == "bicubic_sharper" else 4, ()))]
        size = (max(1, round(dots.shape[1] * f)), max(1, round(dots.shape[2] * f)))
        ink = photoshop_resize(photoshop_resize(dots, size, first), (h, w), second)
        part = torch.ones(1, h, w, device=gt.device)
        for i in range(4):
            part = torch.cat((part * (1 - ink[i]), part * ink[i]))
        rgb = torch.einsum("phw,pc->chw", part, self.overprints)
        rgb = self._jpeg(rgb, self.tables[int(torch.randint(len(self.tables), ()))])
        d = rgb - photoshop_resize(gt, (h, w), "bicubic")
        rgb = rgb - self._blur(d[None], 8.0)[0]  # as wide as 1% of a 2500 px image
        luma = (rgb * self.ycc[0].view(3, 1, 1)).sum(0, keepdim=True)
        chroma = F.avg_pool2d((rgb - luma)[None], 2, ceil_mode=True)
        mode = "nearest" if torch.rand(()) < 0.5 else "bilinear"
        chroma = F.interpolate(chroma, scale_factor=2, mode=mode)[0, :, :h, :w]
        return ((luma + chroma).clamp(0, 1) * 255).round() / 255

    def _jpeg(self, rgb: Tensor, tables: Tensor) -> Tensor:
        """JPEG at full chroma resolution, as Photoshop's Save for Web does above quality 50."""
        h, w = rgb.shape[1:]
        ycc = torch.einsum("ic,chw->ihw", self.ycc, rgb) * 255
        ycc[0] -= 128
        ycc = F.pad(ycc[None], (0, -w % 8, 0, -h % 8), mode="replicate")[0]
        b = ycc.unfold(1, 8, 8).unfold(2, 8, 8)
        t = tables[[0, 1, 1]].view(3, 1, 1, 8, 8)
        b = self.dct.T @ ((self.dct @ b @ self.dct.T / t).round() * t) @ self.dct
        ycc = b.transpose(2, 3).reshape(3, *ycc.shape[1:])[:, :h, :w]
        ycc[0] += 128
        rgb = torch.einsum("ci,ihw->chw", torch.linalg.inv(self.ycc), ycc / 255)
        return (rgb.clamp(0, 1) * 255).round() / 255

    @staticmethod
    def _blur(x: Tensor, sigma: float) -> Tensor:
        r = min(max(int(3 * sigma), 1), x.shape[-1] - 1, x.shape[-2] - 1)
        t = torch.arange(-r, r + 1, device=x.device).float()
        g = torch.exp(-(t**2) / (2 * sigma**2))
        g = (g / g.sum()).expand(3, 1, -1)
        x = F.pad(x, (r, r, r, r), mode="reflect")
        return F.conv2d(F.conv2d(x, g[:, :, None], groups=3), g[..., None], groups=3)
