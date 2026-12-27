"""A printed halftone LR, as Photoshop makes it from a 4x HR, for crops and on the GPU.

Reproduces a Photoshop script: enlarge to 8598 px high, convert to Japan Color 2011 Coated, Color Halftone
(radius 4), resize to a random size and then to the LR's size with random filters, and
Save for Web as JPEG with a random quality from 50 to 99. Then the steps of the IllustrationJaNai denoise LRs:
the average colour of the HR in 1% cells, and 4:2:0 chroma scaled up with nearest or bilinear.
"""

import io
import math
import random
from dataclasses import dataclass
from typing import Any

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
SPACING = 5.65686  # CELL as Photoshop has it
REACH = 6  # px from a dot's centre to its furthest pixel
PAD = REACH + 5  # enlarged px around a strip that its dots depend on
FINE = (0.7, 1.0)  # LR px between dots that most often leave a fine regular pattern
LUMA = (0.299, 0.587, 0.114)
PART = 3_000_000  # px of the enlarged image at a time, for memory: a small image is enlarged whole
FILTERS = ("bicubic", "bicubic_sharper", "bicubic_smoother", "bilinear")


def _grid(x: float, y: float, turn: float = 0, scale: float = 0) -> tuple:
    """A dot grid's two frequencies in cycles per px, (x, y) each, from the direction of the first."""
    a = math.atan2(y, x) + turn
    c, s = (f(a) / CELL * (1 + scale) for f in (math.cos, math.sin))
    return ((c, s), (-s, c))


# (first direction, turn, scale), then the signs of the grid's offset at the image's centre, per ink (C, M, Y, K).
# Measured on Photoshop's own output. Its 45 degree grids are off by a hair, which decides how their dot centres
# round, as they fall on ties. The offset itself is half the image's diagonal, in dots.
ANGLES = {
    # the "color halftone" action of 2025: 15, 45, 0, 75
    "halftone": (
        (_grid(0.1707526, 0.0457591, 3.157e-7, 4.355e-6), (1, 1)),
        (_grid(0.125, -0.125, 1.192e-4, 6.749e-6), (-1, 1)),
        (_grid(1, 0, 0, -1.02e-6), (1, 1)),
        (_grid(0.0457186, 0.1707627, 4.194e-7, 4.605e-6), (1, 1)),
    ),
    # and of 2024: 108, 162, 90, 45
    "halftone 108": (
        (_grid(0.054677, -0.168109, -9.12e-7, 6.226e-6), (-1, -1)),
        (_grid(0.054551, 0.168147, -4.611e-7, -9.122e-6), (-1, 1)),
        (_grid(0.000043, -0.176777, 8.742e-7, 1.416e-5), (-1, -1)),
        (_grid(0.125, -0.125, 1.192e-4, 6.749e-6), (-1, 1)),
    ),
}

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
    angles: str = "halftone"  # in ANGLES
    # LR px between dots, set by how far the image is enlarged; None is the script's fixed height, whose dots
    # vanish from small images
    spacing: float | None = None
    colour: float = 1  # how much of the pattern's colour stays; 0 leaves it grey

    @classmethod
    def random(
        cls,
        angles: str = "halftone",
        fine_prob: float = 0,
        grey_prob: float = 0,
    ) -> "HalftoneRecipe":
        size = (random.random() * (0.9 - 0.166667) + 0.166667) * 100 / 72
        first = random.choice(FILTERS)
        others = [f for f in FILTERS if f != "bicubic_sharper"]
        second = random.choice(others if first == "bicubic_sharper" else FILTERS)
        jpeg = random.randrange(len(JPEG_TABLES))
        spacing = random.uniform(*FINE) if random.random() < fine_prob else None
        colour = random.random() if random.random() < grey_prob else 1
        return cls(size, first, second, jpeg, angles, spacing, colour)

    def enlarged(self, lh: int, lw: int) -> tuple[int, int]:
        """Height and width of the enlarged image for an LR's."""
        if self.spacing is not None:
            return round(lh * CELL / self.spacing), round(lw * CELL / self.spacing)
        big_w = round(lw * TALL / lh)
        if big_w > WIDEST:
            return round(lh * WIDEST / lw), WIDEST
        return TALL, big_w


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
    lr: Tensor, hr: Tensor, whole: tuple[int, int], at: tuple[int, int]
) -> Tensor:
    """Gives ``lr`` the average colour of ``hr`` in cells of 1% of the HR. Both are crops, at (y, x) ``at`` in LR px
    of an LR of (height, width) ``whole``; right for pixels more than 2.5 cells (63 px) from the crop's edge.
    (h, w, 3), uint8, on the same device."""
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

    def apply(x: Tensor, rows: np.ndarray, cols: np.ndarray) -> Tensor:
        rows, cols = (torch.from_numpy(m).to(x) for m in (rows, cols))
        return torch.stack([rows @ c @ cols.T for c in x.unbind(-1)], -1)

    hr, lr = hr.double() / 255, lr.double() / 255
    diff = apply(hr, *down_hr) - apply(lr, *down_lr)
    lr = lr + apply(diff, *up)
    return (lr.clamp(0, 1) * 255).round().byte()


def fade_colour(lr: Tensor, hr: Tensor, keep: float) -> Tensor:
    """``lr`` with only a share of its pattern's colour. What the pattern is, the 4x ``hr`` tells: its brightness, the
    image's own colours and colour shifts over wide areas stay. (h, w, 3), uint8, on the same device."""
    x = lr.permute(2, 0, 1)[None].float()
    noise = x - F.avg_pool2d(hr.permute(2, 0, 1)[None].float(), 4)
    noise = noise - F.avg_pool2d(noise, 13, 1, 6, count_include_pad=False)
    luma = (noise * noise.new_tensor(LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)
    x = x - (1 - keep) * (noise - luma)
    return x[0].permute(1, 2, 0).round().clamp(0, 255).byte()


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
        self, ink: Tensor, grids: tuple, y0: int, x0: int, whole: tuple[int, int]
    ) -> Tensor:
        """Halftone of some inks (n, h, w), 0 to 255, with a grid each, on a crop at (y0, x0) of the enlarged image."""
        n, h, w = ink.shape
        dev = self.device
        centre = torch.tensor((whole[1] / 2, whole[0] / 2), dtype=torch.float64)
        # Photoshop lays the dots out from half the diagonal away
        away = math.hypot(*whole) / 2 / SPACING % 1
        corners = torch.tensor(
            [[x0 + i, y0 + j] for i in (-8, w + 8) for j in (-8, h + 8)],
            dtype=torch.float64,
        )
        # a border as wide as a dot, so no pixel needs a check
        row = w + 4 * REACH
        size = (h + 4 * REACH) * row
        mean = F.avg_pool2d(F.pad(ink[:, None], (4,) * 4, mode="replicate"), 8, 1)
        mean = torch.ceil(mean[:, 0] - 1e-3).long()
        first, level = [], []
        for i, (freq, sign) in enumerate(grids):
            f = torch.tensor(freq, dtype=torch.float64)
            phase = torch.tensor(sign, dtype=torch.float64) * away - f @ centre
            ends = corners @ f.T + phase
            u, v = (
                torch.arange(int(a), int(b) + 1, device=dev, dtype=torch.float64) - p
                for a, b, p in zip(
                    ends.amin(0).floor().tolist(),
                    ends.amax(0).ceil().tolist(),
                    phase.tolist(),
                    strict=True,
                )
            )
            (xu, xv), (yu, yv) = torch.linalg.inv(f).tolist()
            x = (u[:, None] * xu + v[None] * xv + 1e-7).round().long() - x0
            y = (u[:, None] * yu + v[None] * yv + 1e-7).round().long() - y0
            lv = mean[i][y.clamp(0, h), x.clamp(0, w)]
            near = (x > -REACH - 1) & (x < w + REACH + 1)
            near &= (y > -REACH - 1) & (y < h + REACH + 1) & (lv > 0)
            at = i * size + (y + 2 * REACH) * row + x + 2 * REACH
            both = torch.stack((at, lv))[:, near]
            first.append(both[0])
            level.append(both[1])
        first, level = torch.cat(first), torch.cat(level)
        out = torch.zeros(n * size, device=dev)
        o = torch.arange(-REACH, REACH, device=dev)
        o = (o[:, None] * row + o[None]).flatten()
        for at, lv in zip(first.split(30000), level.split(30000), strict=True):
            out.index_add_(0, (at[:, None] + o).flatten(), self.stamps[lv].flatten())
        out = out.view(n, h + 4 * REACH, row)
        out = out[:, 2 * REACH : -2 * REACH, 2 * REACH : -2 * REACH]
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
        an LR of (height, width) ``whole``. Its outer 12 px, or up to 17 for tall LRs,
        are only right at the image's own edges."""
        lh, lw = whole
        ch, cw = hr.shape[1] // 4, hr.shape[2] // 4
        big_h, big_w = recipe.enlarged(lh, lw)
        small_h, small_w = round(big_h * recipe.size), round(big_w * recipe.size)

        def span(
            a: float, b: float, n_in: int, n_out: int, pad: int
        ) -> tuple[int, int]:
            return max(0, int(a / n_in * n_out) - pad), min(
                n_out, int(b / n_in * n_out) + pad
            )

        grids = ANGLES[recipe.angles]
        y0, x0 = at
        ey = span(y0, y0 + ch, lh, big_h, 0)
        ex = span(x0, x0 + cw, lw, big_w, 0)
        # what the second resize can be fed with, a little less than the enlarged crop covers
        ratio = small_h / lh
        gap = max(6, math.ceil(4.5 / ratio))
        sy = span(y0 + gap * (y0 > 0), y0 + ch - gap * (y0 + ch < lh), lh, small_h, 0)
        sx = span(x0 + gap * (x0 > 0), x0 + cw - gap * (x0 + cw < lw), lw, small_w, 0)
        x = hr.to(self.device).float() / 255
        x = resize_last(x, big_w, "bicubic_smoother", lw * 4, x0 * 4, *ex).transpose(
            1, 2
        )
        strips = []
        rows = max(PART // (ex[1] - ex[0]), 64)
        for top in range(ey[0], ey[1], rows):
            a, b = max(ey[0], top - PAD), min(ey[1], top + rows + PAD)
            up = resize_last(x, big_h, "bicubic_smoother", lh * 4, y0 * 4, a, b)
            up = (up.transpose(1, 2) * 255).round().int()
            inks = self.table[(up[0] << 16) + (up[1] << 8) + up[2]]
            keep = slice(top - a, min(ey[1], top + rows) - a)
            dots = self._dots(
                inks.permute(2, 0, 1).float(), grids, a, ex[0], (big_h, big_w)
            )
            # Photoshop keeps ink inverted, which its rounding shows
            strip = resize_last(
                1 - dots[:, keep] / 255, small_w, recipe.first, big_w, ex[0], *sx
            )
            strips.append((strip * 255).round().byte())
        del x
        dots = torch.cat(strips, 1)
        del strips

        def in_parts(x: Tensor, *args: Any) -> Tensor:
            parts = x.split(max(PART // x.shape[1], 1))
            return torch.cat(
                [
                    (resize_last(p.float() / 255, *args) * 255).round().byte()
                    for p in parts
                ]
            )

        out = []
        # what is right after both resizes; more for tall LRs, which the second one enlarges
        rim = max(12, gap + math.ceil(4 / min(ratio, 1)))
        ins_y, ins_x = self._inside(y0, ch, lh, rim), self._inside(x0, cw, lw, rim)
        for ink in dots:  # one at a time, for memory
            z = in_parts(ink.T, small_h, recipe.first, big_h, ey[0], *sy)
            z = in_parts(z.T, lw, recipe.second, small_w, sx[0], *ins_x)
            z = z.T.float() / 255
            z = resize_last(z, lh, recipe.second, small_h, sy[0], *ins_y)
            out.append(1 - z.transpose(0, 1))
        edge = [
            v
            for a, n, m in ((x0, cw, lw), (y0, ch, lh))
            for v in (rim * (a > 0), rim * (a + n < m))
        ]
        return F.pad(torch.stack(out)[None], edge, mode="replicate")[0]

    @staticmethod
    def _inside(a: int, n: int, whole: int, rim: int) -> tuple[int, int]:
        return a + rim * (a > 0), a + n - rim * (a + n < whole)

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
        lr = torch.tensor(lr, device=self.device)
        clean = hr.to(self.device).permute(1, 2, 0)
        lr = match_average(lr, clean, whole, at)
        if recipe.colour < 1:
            lr = fade_colour(lr, clean, recipe.colour)
        lr = lr.cpu().numpy()
        return random_half_chroma(cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))[..., ::-1].copy()
