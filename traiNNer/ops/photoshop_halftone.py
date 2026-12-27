"""A printed halftone LR, as Photoshop makes it from a 4x HR, for crops and on the GPU.

Reproduces a Photoshop script: enlarge to 8598 px high, convert to Japan Color 2011 Coated, Color Halftone
(radius 4, angles 15, 45, 0, 75), resize to a random size and then to the LR's size with random filters, and
Save for Web as JPEG with a random quality from 50 to 99. Then the steps of the IllustrationJaNai denoise LRs:
the average colour of the HR in 1% cells, and 4:2:0 chroma scaled up with nearest or bilinear.
"""

import io
import math
import random
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image, ImageCms
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from traiNNer.data.ijn_degrade import random_half_chroma
from traiNNer.ops.photoshop_resize import resize_last

TALL = 8598
WIDEST = 16000
CELL = 4 * 2**0.5
REACH = 6  # px from a dot's centre to its furthest pixel
PAD = REACH + 5  # enlarged px around a strip that its dots depend on
STRIP = 512  # rows of the enlarged image at a time
FILTERS = ("bicubic", "bicubic_sharper", "bicubic_smoother", "bilinear")

# The grid's two frequencies per ink (C, M, Y, K), in cycles per px for x and y. Photoshop's 45 degree grid is
# off by a hair, which decides how its dot centres round, as they fall on ties.
_T, _S = math.pi / 4 - 1.186e-4, 2**0.5 / 8 * (1 + 8.786e-6)
GRIDS = (
    ((0.1707526, 0.0457591), (0.0457591, -0.1707526)),
    ((math.cos(_T) * _S, -math.sin(_T) * _S), (math.sin(_T) * _S, math.cos(_T) * _S)),
    ((0.1767767, 0.0), (0.0, 0.1767767)),
    ((0.0457186, 0.1707627), (0.1707627, -0.0457186)),
)
# where the grids sit at the image's centre, in cells
OFFSETS = ((0.0913, -0.0913), (-0.0911, 0.0911), (0.0913, 0.0913), (0.0913, -0.0913))

# Photoshop's JPEG tables for quality 99 down to 50, luma then chroma, a letter per number (A = 0)
_TABLES = (
    "BBBBBBBBBBBBBBBBBBBBBBBCBBBBBBCDBBBBCCDDBBBBCDDDBBBCDDDDBBCDDDDDBBBCDDDDBBBCDDDDBBCDDDDDCCDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD",
    "BBBBBBBBBBBBBBBBBBBBBBCCBBBBBCCDBBBBCCDEBBBCCDEEBBCCDEEEBBCDEEEEBBBCDEEEBBBCEEEEBBCEEEEECCEEEEEEDEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE",
    "BBBBBBBCBBBBBBBCBBBBBBCDBBBBBCDEBBBBCDEEBBBCDEEEBBCDEEEECCDEEEEEBBBCEEEEBBCDEEEEBCCEEEEECDEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE",
    "BBBBBBBCBBBBBBBCBBBBBCCDBBBBCCDEBBBCCDEFBBCCDEFFBBCDEFFFCCDEFFFFBBBDEFFFBBCDFFFFBCDFFFFFDDFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
    "BBBBBBCCBBBBBBCCBBBBBCCDBBBBCCDFBBBCDDFFBBCCDFFFCCCDFFFFCCDFFFFFBBCDEFFFBBCEFFFFCCDFFFFFDEFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
    "BBBBBBCCBBBBBBCCBBBBBCDDBBBBCDDFBBBCDEFGBBCDEFGGCCDDFGGGCCDFGGGGBBCDFGGGBCCEGGGGCCDGGGGGDEGGGGGGFGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
    "BBBBBCCCBBBBBCCCBBBBCCDEBBBCCDEGBBCCDEFGCCCDEFGGCCDEFGGGCCEGGGGGBBCEFGGGBCCEGGGGCCDGGGGGEEGGGGGGFGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG",
    "BBBBBCCDBBBBBCCDBBBBCCDEBBBCCDEGBBCCDEGHCCCDEGHHCCDEGHHHDDEGHHHHBBCEGHHHBCDFHHHHCDEHHHHHEFHHHHHHGHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH",
    "BBBBCCCDBBBBBCCDBBBBCCDEBBBCCDEGCBCCEFGHCCCDFGHHCCDEGHHHDDEGHHHHBBCEGHHHBCDFHHHHCDEHHHHHEFHHHHHHGHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH",
    "BBBBCCCDBBBBCCCDBBBBCDEFBBBCDEFHCCCDEFHICCDEFHIICCEFHIIIDDFHIIIIBBCFHIIIBCDFIIIICDEIIIIIFFIIIIIIHIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
    "BBBBCCDDBBBBCCDDBBBBCDEFBBBCDEFICCCDEGHICCDEGHIIDDEFHIIIDDFIIIIIBBDFHIIIBCDGIIIIDDFIIIIIFGIIIIIIHIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
    "BBBBCCDEBBBBCCDEBBBBCDEGBBBCDEGICCCDFGIJCCDEGIJJDDEGIJJJEEGIJJJJCCDFIJJJCDEGJJJJDEFJJJJJFGJJJJJJIJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJJ",
    "CBBCCDDEBBBBCCDEBBBCCDFGCBCDDFGJCCCDFHJKDCDFHJKKDDFGJKKKEEGJKKKKCCDGJKKKCDEHKKKKDEGKKKKKGHKKKKKKJKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK",
    "CBBCCDDEBBBCCDDEBBBCDEFHCCCDEFHKCCDEFHJLDDEFHJLLDDFHJLLLEEHKLLLLCCDGJLLLCDEHLLLLDEGLLLLLGHLLLLLLJLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL",
    "CBBCDDDFBBBCCDDFBBBCDEFHCCCDEGHKDCDEGIKMDDEGIKMMDDFHKMMMFFHKMMMMCCEHKMMMCDFIMMMMEFHMMMMMHIMMMMMMKMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM",
    "CBBCDDEFBBBCCDEFBBCCDEGICCCDEGILDCDEGILMDDEGILMMEEGILMMMFFILMMMMCCEHLMMMCDFIMMMMEFHMMMMMHIMMMMMMLMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM",
    "CBBCDDEFBCCCDDEFBCCCDEGICCCDEGIMDDDEHJLMDDEGJLMMEEGILMMMFFIMMMMMCCEILNNNCEFJNMMMEFHNMMMMIJNMMMMMLNMMMMMMNMMMMMMMNMMMMMMMNMMMMMMM",
    "CBBCDEEFBCCCDDEFBCCCDFGJCCCEFHJMDDDFHJMMEDFHJMMMEEGJMMMMFFJMMMMMCCEIMOOOCEFJOMMMEFIOMMMMIJOMMMMMMOMMMMMMOMMMMMMMOMMMMMMMOMMMMMMM",
    "CCCCDEEGCCCCDEEGCCCCEFHJCCCEFHJMDDEFHKMMEEFHKMMMEEHJMMMMGGJMMMMMCDFJNPPPDEGKOMMMFGIOMMMMJKOMMMMMNOMMMMMMPMMMMMMMPMMMMMMMPMMMMMMM",
    "CCCCDEFGCCCCDEFGCCCCEFHJCCCEFHJMDDEFIKMMEEFHKMMMFFHJMMMMGGJMMMMMDDFJNPPPDEGLOMMMFGJOMMMMJLOMMMMMNOMMMMMMPMMMMMMMPMMMMMMMPMMMMMMM",
    "DCCDEEFGCCCCDEFGCCCDEGIKDCDEFIKMEDEFILMMEEGILMMMFFIKMMMMGGKMMMMMDDFKOQQQDFGLOMMMFGJOMMMMKLOMMMMMOOMMMMMMQMMMMMMMQMMMMMMMQMMMMMMM",
    "DCCDEFFHCCCDDEFHCCCDEGILDDDFGILMEDEGJMMOFEGIMMOOFFILMOOOHHLMOOOODDFKPSRRDFHMOOOOFHKOOOOOKMOOOOOOPOOOOOOOSOOOOOOOROOOOOOOROOOOOOO",
    "DCCDEFGHCCCDEFGHCCCDFGILDDDFGJLNEEFGJMMOFFGJMMOOGGILMOOOHHLNOOOODDGLQTRRDFHNOOOOGHKOOOOOLNOOOOOOQOOOOOOOTOOOOOOOROOOOOOOROOOOOOO",
    "DCCDEFGICCCDEFGICCCDFHJMDDDFGJMNEEFGKMNPFFHJMNPPGGJMNPPPIIMNPPPPDDGLRURRDGINPPPPGILPPPPPLNPPPPPPRPPPPPPPUPPPPPPPRPPPPPPPRPPPPPPP",
    "DCCDFFGICCCDEFGICCDDFHJMDDDFHKMOFEFHKMOQFFHKMOQQGGJMOQQQIIMOQQQQDEGMSURREGIOQQQQGIMQQQQQMOQQQQQQSQQQQQQQUQQQQQQQRQQQQQQQRQQQQQQQ",
    "DCCDFGHICDDDEFHICDDDFHKMDDDGHKMOFEFHLMORGFHKMORRHHKMORRRIIMORRRREEHNSURREGIORRRRHIMRRRRRNORRRRRRSRRRRRRRURRRRRRRRRRRRRRRRRRRRRRR",
    "ECCEFGHJCDDDEGHJCDDEGIKMEDEGHLMPFEGHLMPRGGILMPRRHHKMPRRRJJMPRRRREEHNTURREGJORRRRHJNRRRRRNORRRRRRTRRRRRRRURRRRRRRRRRRRRRRRRRRRRRR",
    "EDDEFGHJDDDDFGHJDDDEGILMEDEGILMQFFGIMMQSGGILMQSSHHLMQSSSJJMQSSSSEEHOUUSSEHJOSSSSHJNSSSSSOOSSSSSSUSSSSSSSUSSSSSSSSSSSSSSSSSSSSSSS",
    "EDDEGGHKDDDEFGHKDDDEGILMEEEGIMMRGFGIMMRTGGIMMRTTHHLMRTTTKKMRTTTTEEIOUUTTEHKOTTTTIKOTTTTTOOTTTTTTUTTTTTTTUTTTTTTTTTTTTTTTTTTTTTTT",
    "EDDEGHIKDDDEFGIKDDDEGJMMEEEHJMMRGFGJMNRUHGJMNRUUIIMMRUUUKKMRUUUUEFIPUUUUFHKOUUUUIKOUUUUUPOUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUU",
    "EDDEGHILDDDEFHILDDDEHJMNEEEHJMNSGFHJMOSUHHJMOSUUIIMNSUUULLNSUUUUFFIQUUUUFILOUUUUILOUUUUUQOUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUUU",
    "EDDEGHILDDDEFHILDDEEHJMNEEEHJMNTGFHJMOSVHHJMOSVVIIMNSVVVLLNTVVVVFFJQUVVVFILOVVVVJLOVVVVVQOVVVVVVUVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV",
    "FDDFHIJLDDDEGHJLDDEFHKMOFEFIKMOUHGHKMOUWIHKMOUWWJJMOUWWWLLOUWWWWFFJRUWWWFILPWWWWJLOWWWWWRPWWWWWWUWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW",
    "FDDFHIKMDEEFGIKMDEEFILMPFFFILMPWHGILMQVYIILMQVYYKKMPVYYYMMPWYYYYFGKTUYYYGJMRYYYYKMOYYYYYTRYYYYYYUYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYY",
    "FEEFHJKNEEEFHIKMEEEFILMPFFFJLMPXHHILNRWZJILMRWZZKKMPWZZZNMPXZZZZGGKUWZZZGJNRZZZZKNOZZZZZURZZZZZZWZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ",
    "FEEFIJLOEEEFHJLMEEEFJMMQFFFJMNQXIHJMORXaJJMNRXaaLLMQXaaaOMQXaaaaGGLUXaaaGKOSaaaaLOPaaaaaUSaaaaaaXaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "GEEGIKLOEEEFHJLMEEFGJMNRGFGKMNRZIHJMOSYcKJMNSYccLLNRYcccOMRZccccGGLVXcccGKOTccccLOQcccccVTccccccXccccccccccccccccccccccccccccccc",
    "GEEGJKLPEEEGHJLMEEFGJMNRGGGKMORaJHJMOTZdKJMOTZddLLNRZdddPMRaddddGHMWZdddHLPUddddMPQdddddWUddddddZddddddddddddddddddddddddddddddd",
    "GEEGJKMPEFFGIKMMEFFGKMOSGGGKMOSaJIKMPUaeKKMOUaeeMMOSaeeePMSaeeeeHHMXaeeeHLPUeeeeMPReeeeeXUeeeeeeaeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
    "GEEGJLMQEFFGIKMMEFFGKMOTGGGLMPTcJIKMQUbfLKMPUbffMMOTbfffQMTcffffHHNYafffHMQVffffNQRfffffYVffffffafffffffffffffffffffffffffffffff",
    "HFFHJLNQFFFGIKMMFFFHKMOUHGHLMPUdJIKMQVcgLKMPVcggNMOUcgggQMUdggggHHNZbgggHMQWggggNQSgggggZWggggggbggggggggggggggggggggggggggggggg",
    "HFFHKLNRFFFGILMNFFFHLMPUHGHLMQUdKILMRWdgLLMQWdggNMPUdgggRNUdggggHINZcgggIMRWggggNRSgggggZWggggggcggggggggggggggggggggggggggggggg",
    "HFFHKMNRFFFGJLMNFFGHLMPUHGHMMQUeKJLMRWdhMLMQWdhhNMPUdhhhRNUehhhhHIOadhhhIMRXhhhhORThhhhhaXhhhhhhdhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh",
    "HFFHKMORFFFHJLMOFFGHLMQVHHHMMRVeKJLMRXeiMLMRXeiiOMQVeiiiROVeiiiiHIOadiiiINSXiiiiOSUiiiiiaXiiiiiidiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii",
    "HFFHKMORFFFHJLMOFFGHLMQVHHHMMRVfKJLMRXfjMLMRXfjjOMQVfjjjROVfjjjjIIObejjjINSYjjjjOSUjjjjjbYjjjjjjejjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj",
    "HFFHLMORFGGHJMMOFGGHMMRWHHHMMRWgLJMMSXfjMMMRXfjjOMRWfjjjROWgjjjjIIPcejjjINSYjjjjPSUjjjjjcYjjjjjjejjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj",
    "IFFILNPRFGGHJMMOFGGIMMRXIHINMRXgLJMMSYgkNMMRYgkkPMRXgkkkROXgkkkkIIPcfkkkIOTZkkkkPTUkkkkkcZkkkkkkfkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk",
    "IFFILNPRFGGHKMMOFGGIMNRXIHINMSXhLKMMTZglNMNSZgllPMRXglllROXhllllIJPdglllJOTallllPTVllllldallllllglllllllllllllllllllllllllllllll",
    "IFFILNPRFGGHKMMPFGGIMNRXIHINNSXiLKMNTZhmNMNSZhmmPMRXhmmmRPXimmmmIJQdgmmmJOUammmmQUVmmmmmdammmmmmgmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm",
    "IGGIMOQRGGGIKNMPGGHINOSYIIIONTYjMKNNUainONOTainnQMSYinnnRPYjnnnnJIJLORTYIKJLONRWJJNONPXaLLOOPUahOONPUYhnRNPUYgnnTRXahnnnYWahnnnn",
)
JPEG_TABLES = [
    [
        ["ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".index(c) for c in half]
        for half in (t[:64], t[64:])
    ]
    for t in _TABLES
]


@dataclass
class HalftoneRecipe:
    """The script's random choices."""

    size: float  # the first resize, as a share of the enlarged image
    first: str
    second: str
    jpeg: int  # index in JPEG_TABLES

    @classmethod
    def random(cls) -> "HalftoneRecipe":
        size = (random.random() * (0.9 - 0.166667) + 0.166667) * 100 / 72
        first = random.choice(FILTERS)
        others = [f for f in FILTERS if f != "bicubic_sharper"]
        second = random.choice(others if first == "bicubic_sharper" else FILTERS)
        return cls(size, first, second, random.randrange(len(JPEG_TABLES)))


def _stamps() -> Tensor:
    """(256, 12, 12): log of the paper left by a dot of each ink level, a circle centred on a pixel corner."""
    t = (torch.arange(2048) + 0.5) / 2048 - 0.5
    radius = torch.hypot(t[:, None], t[None]).flatten().sort().values * CELL
    radius = radius[(torch.arange(256) / 255 * (2048 * 2048 - 1)).long()]
    n = 2 * REACH
    t = (torch.arange(n * 32) + 0.5) / 32 - REACH
    d = torch.hypot(t[:, None], t[None])
    ink = [(d <= r).float().view(n, 32, n, 32).mean((1, 3)) for r in radius]
    ink[0].zero_()
    return torch.log((1 - torch.stack(ink)).clamp(min=1e-6))


def match_average(
    lr: np.ndarray, hr: np.ndarray, whole: tuple[int, int], at: tuple[int, int]
) -> np.ndarray:
    """Gives ``lr`` the average colour of ``hr`` in cells of 1% of the HR. Both are crops, at (y, x) ``at`` in LR px
    of an LR of (height, width) ``whole``; right for pixels more than 2.5 cells (63 px) from the crop's edge."""
    down_hr, down_lr, up = [], [], []
    for size, start, n in zip(whole, at, lr.shape[:2], strict=True):
        cells = max(math.ceil(size * 4 * 0.01), 1)
        edge = np.arange(cells + 1) / cells * size
        shares = []
        for f in (4, 1):
            i = np.arange(n * f)[None] + start * f
            # chaiNNer's box counts whole pixels, by their centre
            c = i + 0.5
            w = ((c > edge[:-1, None] * f) & (c <= edge[1:, None] * f)).astype(float)
            shares.append(w / np.maximum(w.sum(1, keepdims=True), 1e-9))
        down_hr.append(shares[0])
        down_lr.append(shares[1])
        # OpenCV's cubic
        p = (np.arange(n) + start + 0.5) * cells / size - 0.5
        i0 = np.floor(p).astype(int)
        t = p - i0
        a = -0.75
        w = np.stack(
            (
                ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a,
                ((a + 2) * t - (a + 3)) * t * t + 1,
                ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1,
            ),
            1,
        )
        w = np.concatenate((w, 1 - w.sum(1, keepdims=True)), 1)
        m = np.zeros((n, cells))
        for k in range(4):
            np.add.at(m, (np.arange(n), np.clip(i0 - 1 + k, 0, cells - 1)), w[:, k])
        up.append(m)

    def mean(x: np.ndarray, shares: list[np.ndarray]) -> np.ndarray:
        return np.einsum("ay,bx,yxc->abc", *shares, x / 255.0, optimize=True)

    diff = mean(hr, down_hr) - mean(lr, down_lr)
    diff = np.einsum("ya,xb,abc->yxc", up[0], up[1], diff, optimize=True)
    return np.round((lr / 255.0 + diff).clip(0, 1) * 255).astype(np.uint8)


class PhotoshopHalftone:
    """``profile`` is Japan Color 2011 Coated's .icc file, which comes with Photoshop."""

    MARGIN = 80  # LR px a crop needs around it, for its colour cells and the resizes

    def __init__(self, profile: str, device: torch.device) -> None:
        ink = ImageCms.getOpenProfile(profile)
        rgb = ImageCms.createProfile("sRGB")
        kw = {"renderingIntent": ImageCms.Intent.RELATIVE_COLORIMETRIC, "flags": 0x2000}
        to_ink = ImageCms.buildTransform(rgb, ink, "RGB", "CMYK", **kw)
        self.to_rgb = ImageCms.buildTransform(ink, rgb, "CMYK", "RGB", **kw)
        c = np.arange(256, dtype=np.uint8)
        table = np.empty((256, 256, 256, 4), np.uint8)
        gb = np.stack(np.meshgrid(c, c, indexing="ij"), -1)
        for r in range(256):
            x = np.concatenate((np.full((256, 256, 1), r, np.uint8), gb), -1)
            table[r] = np.asarray(ImageCms.applyTransform(Image.fromarray(x), to_ink))
        self.table = torch.from_numpy(table).view(-1, 4).to(device)
        self.stamps = _stamps().to(device)
        self.device = device

    def _dots(
        self, ink: Tensor, c: int, y0: int, x0: int, whole: tuple[int, int]
    ) -> Tensor:
        """Halftone of one ink (0 to 255) on a crop at (y0, x0) of the enlarged image."""
        h, w = ink.shape
        dev = self.device
        f = torch.tensor(GRIDS[c], dtype=torch.float64)
        centre = torch.tensor((whole[1] / 2, whole[0] / 2), dtype=torch.float64)
        phase = torch.tensor(OFFSETS[c], dtype=torch.float64) - f @ centre
        corners = (
            torch.tensor(
                [[x0 + i, y0 + j] for i in (-8, w + 8) for j in (-8, h + 8)],
                dtype=torch.float64,
            )
            @ f.T
            + phase
        )
        lo, hi = corners.amin(0).floor(), corners.amax(0).ceil()
        u, v = (
            torch.arange(int(a), int(b) + 1, device=dev, dtype=torch.float64)
            for a, b in zip(lo, hi, strict=True)
        )
        inv = torch.linalg.inv(f)
        u, v = u - phase[0], v - phase[1]
        x = (u[:, None] * inv[0, 0] + v[None] * inv[0, 1] + 1e-7).round().long() - x0
        y = (u[:, None] * inv[1, 0] + v[None] * inv[1, 1] + 1e-7).round().long() - y0
        near = (
            (x > -REACH - 1)
            & (x < w + REACH + 1)
            & (y > -REACH - 1)
            & (y < h + REACH + 1)
        )
        x, y = x[near], y[near]
        mean = F.avg_pool2d(F.pad(ink[None, None], (4,) * 4, mode="replicate"), 8, 1)[
            0, 0
        ]
        level = torch.ceil(mean[y.clamp(0, h), x.clamp(0, w)] - 1e-3).long()
        on = level > 0
        x, y, level = x[on], y[on], level[on]
        # a border as wide as a dot, so no pixel needs a check
        row = w + 4 * REACH
        out = torch.zeros((h + 4 * REACH) * row, device=dev)
        o = torch.arange(-REACH, REACH, device=dev)
        o = (o[:, None] * row + o[None]).flatten()
        first = (y + 2 * REACH) * row + x + 2 * REACH
        for i in range(0, len(first), 60000):
            at = (first[i : i + 60000, None] + o).flatten()
            out.index_add_(0, at, self.stamps[level[i : i + 60000]].flatten())
        out = out.view(h + 4 * REACH, row)[
            2 * REACH : -2 * REACH, 2 * REACH : -2 * REACH
        ]
        return torch.ceil((1 - out.exp()) * 255 - 1e-2)

    @torch.no_grad()
    def ink(
        self,
        hr: Tensor,
        whole: tuple[int, int],
        at: tuple[int, int],
        recipe: HalftoneRecipe,
    ) -> Tensor:
        """The LR in CMYK (4, h, w), 0 to 1, of an RGB uint8 HR crop (3, 4h, 4w) at (y, x) ``at`` in LR px, of
        an LR of (height, width) ``whole``. Its outer 12 px are only right at the image's own edges."""
        lh, lw = whole
        ch, cw = hr.shape[1] // 4, hr.shape[2] // 4
        big_h, big_w = TALL, round(lw * TALL / lh)
        if big_w > WIDEST:
            big_h, big_w = round(lh * WIDEST / lw), WIDEST
        small_h, small_w = round(big_h * recipe.size), round(big_w * recipe.size)

        def span(
            a: float, b: float, n_in: int, n_out: int, pad: int
        ) -> tuple[int, int]:
            return max(0, int(a / n_in * n_out) - pad), min(
                n_out, int(b / n_in * n_out) + pad
            )

        y0, x0 = at
        ey = span(y0, y0 + ch, lh, big_h, 0)
        ex = span(x0, x0 + cw, lw, big_w, 0)
        # what the second resize can be fed with, a little less than the enlarged crop covers
        gap = 6
        sy = span(y0 + gap * (y0 > 0), y0 + ch - gap * (y0 + ch < lh), lh, small_h, 0)
        sx = span(x0 + gap * (x0 > 0), x0 + cw - gap * (x0 + cw < lw), lw, small_w, 0)
        x = hr.to(self.device).float() / 255
        x = resize_last(x, big_w, "bicubic_smoother", lw * 4, x0 * 4, *ex).transpose(
            1, 2
        )
        strips = []
        for top in range(ey[0], ey[1], STRIP):
            a, b = max(ey[0], top - PAD), min(ey[1], top + STRIP + PAD)
            up = resize_last(x, big_h, "bicubic_smoother", lh * 4, y0 * 4, a, b)
            up = (up.transpose(1, 2) * 255).round().int()
            inks = self.table[(up[0] << 16) + (up[1] << 8) + up[2]]
            keep = slice(top - a, min(ey[1], top + STRIP) - a)
            # Photoshop keeps ink inverted, which its rounding shows
            paper = [
                1
                - self._dots(inks[..., c].float(), c, a, ex[0], (big_h, big_w))[keep]
                / 255
                for c in range(4)
            ]
            strip = resize_last(
                torch.stack(paper), small_w, recipe.first, big_w, ex[0], *sx
            )
            strips.append((strip * 255).round().byte())
        del x
        dots = torch.cat(strips, 1)
        del strips
        out = []
        ins_y, ins_x = self._inside(y0, ch, lh), self._inside(x0, cw, lw)
        for ink in dots:  # one at a time, for memory
            z = ink.float().transpose(0, 1) / 255
            z = resize_last(z, small_h, recipe.first, big_h, ey[0], *sy)
            z = z.transpose(0, 1)
            z = resize_last(z, lw, recipe.second, small_w, sx[0], *ins_x)
            z = z.transpose(0, 1)
            z = resize_last(z, lh, recipe.second, small_h, sy[0], *ins_y)
            out.append(1 - z.transpose(0, 1))
        edge = [
            v
            for a, n, m in ((x0, cw, lw), (y0, ch, lh))
            for v in (12 * (a > 0), 12 * (a + n < m))
        ]
        return F.pad(torch.stack(out)[None], edge, mode="replicate")[0]

    @staticmethod
    def _inside(a: int, n: int, whole: int) -> tuple[int, int]:
        return a + 12 * (a > 0), a + n - 12 * (a + n < whole)

    def __call__(
        self,
        hr: Tensor,
        whole: tuple[int, int],
        at: tuple[int, int],
        recipe: HalftoneRecipe | None = None,
    ) -> np.ndarray:
        """The LR (RGB, uint8) of an HR crop. ``at`` must be a multiple of 16, for the JPEG's blocks."""
        if at[0] % 16 or at[1] % 16:
            raise ValueError(f"the crop must start at a multiple of 16, got {at}")
        recipe = recipe or HalftoneRecipe.random()
        cmyk = (self.ink(hr, whole, at, recipe) * 255).round().byte()
        cmyk = np.ascontiguousarray(cmyk.permute(1, 2, 0).cpu().numpy())
        rgb = ImageCms.applyTransform(Image.fromarray(cmyk, "CMYK"), self.to_rgb)
        assert rgb is not None
        buf = io.BytesIO()
        half = (
            recipe.jpeg == len(JPEG_TABLES) - 1
        )  # Save for Web halves chroma at quality 50
        rgb.save(
            buf, "JPEG", qtables=JPEG_TABLES[recipe.jpeg], subsampling=2 if half else 0
        )
        lr = np.asarray(Image.open(buf).convert("RGB"))
        lr = match_average(lr, hr.permute(1, 2, 0).cpu().numpy(), whole, at)
        return random_half_chroma(cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))[..., ::-1].copy()
