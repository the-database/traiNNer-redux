"""The degradations IllustrationJaNai's denoise LRs were made with, for making new LRs while training.

A port of the generator's own steps (scale, halo, compression), limited to the ones its settings use, with
the same order of random draws: the same seeds give the same pixels. Images are HWC uint8 BGR.

Resizing goes through ImageMagick, so this needs ImageMagick 7 and the Python package ``wand``. The text
images' LRs come from another generator, which resizes with the package ``chainner_ext``.
"""

import io
import random
from collections.abc import Callable

import cv2
import numpy as np
import pyvips
import torch
from PIL import Image as PILImage
from torch.nn import functional as F  # noqa: N812

from traiNNer.data.transforms import single_crop_vips
from traiNNer.ops.thin_lines import ThinLines
from traiNNer.utils.img_util import img2rgb

SCALE = 0.25
DOWN_UP_RANGE = (0.25, 0.5)
DOWN = (
    *("point",) * 3,
    *("box",) * 3,
    *("mitchell", "catrom", "ps bicubic", "lanczos", "ps bicubic smoother"),
)
UP = (
    *("mitchell",) * 3,
    *("ps bilinear",) * 3,
    *("catrom", "ps bicubic", "ps bicubic smoother", "lanczos"),
)
SIMPLE = (
    *("mitchell", "mitchell", "catrom", "catrom"),
    *("box", "box", "lanczos", "lanczos"),
    *("down_up",) * 4,
)
PS_MIXED = (
    *("mitchell", "mitchell", "catrom", "catrom", "ps bicubic", "ps bicubic"),
    *("ps bicubic smoother",) * 2,
    *("ps bicubic sharper masked",) * 2,
    *("box", "box", "lanczos", "lanczos"),
    *("down_up",) * 4,
    *("ps twice",) * 7,
)
PS_TWICE = (
    *("ps bicubic sharper masked",) * 2,
    *("ps bicubic smoother",) * 2,
    *("ps bicubic",) * 2,
    *("ps bilinear",) * 2,
)
CODECS = (*("jpeg",) * 6, "webp", "webp", "png8")
CHROMA = ("chroma420", "passthrough")
TEXT = "text"
TEXT_DOWN_UP_RANGE = (0.25, 0.85)
TEXT_DOWN = (
    *("Linear", "CubicCatrom", "CubicMitchell"),
    *("CubicBSpline", "Lanczos", "Gauss"),
)
TEXT_UP = ("Linear", "CubicCatrom", "CubicMitchell", "Lanczos")
TEXT_QUALITY = (60, 90)
# reads an LR of the whole image, and the crop's y and x in it
Whole = tuple[Callable[[], np.ndarray], int, int]
# recipe -> (scale filters, compressions)
RECIPES = {
    "dejpeg": (SIMPLE, CODECS),
    "dejpeg gg": (SIMPLE, CHROMA),
    "dejpeg128": (PS_MIXED, CODECS),
    "dejpeg128 gg": (PS_MIXED, CHROMA),
}


def magick_resize(
    img: np.ndarray,
    size: tuple[int, int],
    kind: str,
    b: float | None = None,
    c: float | None = None,
    blur: float | None = None,
    gaussian: float = 0,
) -> np.ndarray:
    """Resize to (width, height) with an ImageMagick filter, then an optional gaussian blur."""
    from wand.image import Image

    with Image.from_array(np.ascontiguousarray(img), channel_map="BGR") as im:
        im.alpha_channel = "off"
        im.depth = 8
        im.colorspace = "srgb"
        for name, value in (("b", b), ("c", c), ("blur", blur)):
            if value is not None:
                im.artifacts[f"filter:{name}"] = str(value)
        im.resize(int(size[0]), int(size[1]), filter=kind)
        if gaussian:
            im.gaussian_blur(0, gaussian)
            # only PNG rounds like the generator's files: arrays, PPM and BMP come out up to a level brighter
            out = cv2.imdecode(np.frombuffer(im.make_blob("png"), np.uint8), 1)
            assert out is not None
            return out
        return np.array(im)[..., ::-1].copy()


def _half_pixel(img: np.ndarray, axis: int) -> np.ndarray:
    """Shift by half a pixel. Spelled out, as OpenCV 4 and 5 round ``warpAffine`` differently."""
    before = np.roll(img, 1, axis)
    if axis == 0:
        before[0] = img[1]
    else:
        before[:, 0] = img[:, 1]
    return ((img.astype(np.uint16) + before + 1) >> 1).astype(np.uint8)


def _ps_resize(img: np.ndarray, size: tuple[int, int], kind: str) -> np.ndarray:
    """The generator's imitation of Photoshop's filters."""
    w, h = size
    fx, fy = w / img.shape[1], h / img.shape[0]
    f = min(fx, fy)
    if kind == "bilinear":
        if f >= 0.5:
            return magick_resize(img, size, "triangle")
        x, y, limit = w, h, 0.5
    else:
        x, y, limit = w * 4, h * 4, 0.25
    if f < limit:
        x, y = (x if fx < limit else img.shape[1]), (y if fy < limit else img.shape[0])
        if fx < limit:
            img = _half_pixel(img, 1)
        if fy < limit:
            img = _half_pixel(img, 0)
        img = magick_resize(img, (x, y), "box", blur=0.707)
    if kind == "bilinear":
        return magick_resize(img, size, "triangle")
    sharp = 2.2 if f < 0.25 else 1.0 if f > 1 else max(0.0, 2.6 - 1.6 * f)
    c, blur = {
        "bicubic": (0.75, 1.0),
        "bicubic smoother": (0.625 if f > 1 else max(0.0, 1.125 - 0.5 * f), 1.15),
        "bicubic sharper": (sharp, 1.05),
        "bicubic sharper blur1": (sharp, 1.0),
    }[kind]
    return magick_resize(img, size, "cubic", 0.0, c, blur)


def _take_lows(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """``img`` with the low frequencies of ``ref`` (one wavelet level)."""
    k = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 16
    x, r = (
        torch.from_numpy(a.transpose(2, 0, 1).astype(np.float32) / 255)[None]
        for a in (img, ref)
    )
    low, ref_low = (
        F.conv2d(
            F.pad(a, (1, 1, 1, 1), mode="replicate"),
            k[None, None].repeat(3, 1, 1, 1),
            groups=3,
        )
        for a in (x, r)
    )
    out = ((x - low) + ref_low)[0].numpy().transpose(1, 2, 0)
    return np.ascontiguousarray(np.clip(255 * out, 0, 255).round().astype(np.uint8))


def resize(img: np.ndarray, size: tuple[int, int], kind: str) -> np.ndarray:
    if kind == "ps bicubic sharper masked":
        base = magick_resize(img, size, random.choice(["box", "mitchell"]))
        return _take_lows(_ps_resize(img, size, "bicubic sharper"), base)
    if kind.startswith("ps "):
        return _ps_resize(img, size, kind[3:])
    return magick_resize(img, size, kind)


def _scale(img: np.ndarray, kinds: tuple[str, ...]) -> np.ndarray:
    h, w = img.shape[:2]
    size = (round(w * SCALE), round(h * SCALE))
    kind = random.choice(kinds)
    if kind == "down_up":
        down, up = random.choice(DOWN), random.choice(UP)
        while down == "point" and up == "lanczos":
            up = random.choice(UP)
        f = np.random.uniform(*DOWN_UP_RANGE)  # noqa: NPY002
        return resize(resize(img, (round(w * f), round(h * f)), down), size, up)
    if kind == "ps twice":
        f = np.random.uniform(*DOWN_UP_RANGE)  # noqa: NPY002
        img = resize(img, (round(w * f), round(h * f)), random.choice(PS_TWICE))
        return resize(img, size, random.choice(PS_TWICE))
    return resize(img, size, kind)


def _halo(img: np.ndarray) -> np.ndarray:
    if random.choice(["halo", "passthrough"]) == "passthrough":
        return img
    h, w = img.shape[:2]
    big = _ps_resize(img, (w * 4, h * 4), "bicubic smoother")
    return _take_lows(_ps_resize(big, (w, h), "bicubic sharper blur1"), img)


def half_chroma(img: np.ndarray, interpolation: int) -> np.ndarray:
    """4:2:0 by 2x2 means, truncated, then upsampled again."""
    rows, cols = img.shape[:2]
    if rows % 2 or cols % 2:
        img = cv2.copyMakeBorder(img, 0, rows % 2, 0, cols % 2, cv2.BORDER_REFLECT)
    h, w = img.shape[:2]
    out = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    for c in (1, 2):
        small = out[..., c].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
        out[..., c] = cv2.resize(
            small.astype(np.uint8), (w, h), interpolation=interpolation
        )
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)[:rows, :cols]


def random_half_chroma(img: np.ndarray) -> np.ndarray:
    return half_chroma(
        img, random.choice([cv2.INTER_NEAREST_EXACT, cv2.INTER_LINEAR_EXACT])
    )


def _png8(img: np.ndarray, dither: bool, whole: Whole | None) -> np.ndarray:
    h, w = img.shape[:2]
    y = x = 0
    if whole is not None:  # the palette was picked from the whole LR
        read, y, x = whole
        full = read()
        full[y : y + h, x : x + w] = img
        img = full
    pal = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).quantize(
        colors=256,
        method=PILImage.Quantize.FASTOCTREE,
        dither=PILImage.Dither.FLOYDSTEINBERG if dither else PILImage.Dither.NONE,
    )
    buf = io.BytesIO()
    pal.save(buf, format="PNG")
    data = np.frombuffer(buf.getvalue(), np.uint8)
    out = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert out is not None
    return out[y : y + h, x : x + w]


def _compress(
    img: np.ndarray,
    codecs: tuple[str, ...],
    whole: Whole | None = None,
) -> np.ndarray:
    codec = random.choice(codecs)
    if codec == "passthrough":
        return img
    if codec == "chroma420":
        return random_half_chroma(img)
    if codec == "png8":
        return _png8(img, random.random() < 0.5, whole)
    if codec == "jpeg":
        chroma = random.choice(
            [cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
            + [cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444] * 2
        )
        args = [cv2.IMWRITE_JPEG_QUALITY, random.randint(65, 99)]
        args += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, chroma]
    else:
        args = [cv2.IMWRITE_WEBP_QUALITY, random.randint(65, 99)]
    ok, data = cv2.imencode(f".{codec}", img, args)
    assert ok
    out = cv2.imdecode(data, cv2.IMREAD_COLOR)
    assert out is not None
    return out


def _degrade_text(hr: np.ndarray) -> np.ndarray:
    """JPEG, down and up to 1/4 with random filters, JPEG."""
    from chainner_ext import ResizeFilter
    from chainner_ext import resize as chainner_resize

    def jpeg(img: np.ndarray) -> np.ndarray:
        args = [cv2.IMWRITE_JPEG_QUALITY, random.randint(*TEXT_QUALITY)]
        ok, data = cv2.imencode(".jpg", img, args)
        assert ok
        out = cv2.imdecode(data, cv2.IMREAD_COLOR)
        assert out is not None
        return out

    img = jpeg(hr).astype(np.float32) / 255
    h, w = img.shape[:2]
    down, up = random.choice(TEXT_DOWN), random.choice(TEXT_UP)
    f = np.random.uniform(*TEXT_DOWN_UP_RANGE)  # noqa: NPY002
    for size, kind in (
        ((int(w * f), int(h * f)), down),
        ((int(w * SCALE), int(h * SCALE)), up),
    ):
        img = chainner_resize(
            img, size, getattr(ResizeFilter, kind), gamma_correction=False
        )
    return jpeg((img * 255).astype(np.uint8))


def degrade(hr: np.ndarray, recipe: str, whole: Whole | None = None) -> np.ndarray:
    """A new LR, 1/4 of the size of ``hr``. If ``hr`` is a crop, ``whole`` is an LR of the
    whole image and the crop's (y, x) in it."""
    if recipe == TEXT:
        return _degrade_text(hr)
    kinds, codecs = RECIPES[recipe]
    return _compress(_halo(_scale(hr, kinds)), codecs, whole)


def target2x(hr: np.ndarray) -> np.ndarray:
    """The 2x training target, made from the same 4x HR as the LR."""
    h, w = hr.shape[:2]
    return magick_resize(hr, (w // 2, h // 2), "catrom", gaussian=0.5)


# made on the GPU by PhotoshopHalftone, from what LinedPairs.halftone gives
HALFTONES = ("halftone", "halftone 108")
HALFTONE_MARGIN = 80  # LR px


class LinedPairs:
    """Training pairs with thin lines drawn on the 4x HR, before its 2x target and its LR are made.

    ``sources`` is a text file with one ``lq_path<TAB>hr4x_path<TAB>recipe`` per line, for the LRs whose
    recipe is known; pairs of other LRs stay as they are. ``remake`` is the chance for a listed pair without
    lines to be made anew too, with new random settings.
    """

    MARGIN = 32  # LR px around the crop, more than any of the filters reach
    GRID = 16  # LR px: crops keep the JPEG and chroma grid of the whole image

    def __init__(
        self, sources: str, prob: float, remake: float = 0, flat_prob: float = 0.5
    ) -> None:
        self.prob = prob
        self.remake = remake
        self.lines = ThinLines(1, 4, flat_prob)
        self.sources: dict[str, tuple[str, str]] = {}
        with open(sources, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.startswith("#") or not line.strip():
                    continue
                lq, hr, recipe = line.rstrip("\n").split("\t")
                if recipe not in (*RECIPES, *HALFTONES, TEXT):
                    raise ValueError(f"{sources}, line {n}: unknown recipe {recipe}")
                self.sources[lq] = (hr, recipe)

    def pick(self, lq_path: str) -> tuple[str, str, bool] | None:
        """The 4x HR, the recipe and whether to draw lines, if this sample is to be made anew."""
        source = self.sources.get(lq_path)
        if source is None:
            return None
        draw = random.random() < self.prob
        return (*source, draw) if draw or random.random() < self.remake else None

    def _draw(self, img: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float() / 255
        x = self.lines.draw(x)[0].permute(1, 2, 0)
        return (x * 255).round().byte().numpy()

    @property
    def has_halftone(self) -> bool:
        return any(recipe in HALFTONES for _, recipe in self.sources.values())

    @staticmethod
    def halftone_side(side: int) -> int:
        """The longest side in LR px of ``halftone``'s HR for crops of ``side``."""
        return side + 2 * HALFTONE_MARGIN + LinedPairs.GRID - 1

    def halftone(
        self,
        hr: pyvips.Image,
        lq: pyvips.Image,
        size: tuple[int, int],
        draw: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
        """A 2x target, the HR around it to make its halftone LR from (both RGB), and where they are, in LR
        px: height and width of the whole LR, the HR's y and x, and the crop's y and x in it."""
        whole = (lq.width, lq.height)
        if (hr.width, hr.height) != (whole[0] * 4, whole[1] * 4):
            raise ValueError(f"The HR must be 4x its LR, got {hr.width}x{hr.height}")
        at = [random.randint(0, w - s) for w, s in zip(whole, size, strict=True)]
        lo = [max(0, (a - HALFTONE_MARGIN) // self.GRID * self.GRID) for a in at]
        hi = [
            min(w, a + s + HALFTONE_MARGIN)
            for a, s, w in zip(at, size, whole, strict=True)
        ]
        big = single_crop_vips(
            hr, ((hi[0] - lo[0]) * 4, (hi[1] - lo[1]) * 4), lo[0] * 4, lo[1] * 4
        ).copy()
        # lines and target only around the crop, as in ``make``
        x0, y0 = (max(0, a - b - self.MARGIN) for a, b in zip(at, lo, strict=True))
        near = np.s_[
            y0 * 4 : (at[1] - lo[1] + size[1] + self.MARGIN) * 4,
            x0 * 4 : (at[0] - lo[0] + size[0] + self.MARGIN) * 4,
        ]
        if draw:
            big[near] = self._draw(big[near])
        gt = target2x(big[near][..., ::-1].copy())
        x, y = at[0] - lo[0], at[1] - lo[1]
        gx, gy = (x - x0) * 2, (y - y0) * 2
        gt = gt[gy : gy + size[1] * 2, gx : gx + size[0] * 2, ::-1].copy()
        return gt, big, (whole[1], whole[0], lo[1], lo[0], y, x)

    def make(
        self,
        hr: pyvips.Image,
        lq: pyvips.Image,
        recipe: str,
        size: tuple[int, int],
        xy: tuple[int, int] | None = None,
        draw: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """A 2x target and LR crop (RGB, LR crop of (width, height) ``size``)."""
        whole = (lq.width, lq.height)
        if (hr.width, hr.height) != (whole[0] * 4, whole[1] * 4):
            raise ValueError(f"The HR must be 4x its LR, got {hr.width}x{hr.height}")
        at = xy or tuple(
            random.randint(0, w - s) for w, s in zip(whole, size, strict=True)
        )
        lo = [max(0, (a - self.MARGIN) // self.GRID * self.GRID) for a in at]
        hi = [
            min(w, -(-(a + s + self.MARGIN) // self.GRID) * self.GRID)
            for a, s, w in zip(at, size, whole, strict=True)
        ]
        big = single_crop_vips(
            hr, ((hi[0] - lo[0]) * 4, (hi[1] - lo[1]) * 4), lo[0] * 4, lo[1] * 4
        )
        if draw:
            big = self._draw(big)
        big = big[..., ::-1].copy()

        def read() -> np.ndarray:  # only some recipes need the whole LR
            return img2rgb(lq.numpy())[..., ::-1].copy()

        small = degrade(big, recipe, (read, lo[1], lo[0]))
        gt = target2x(big)
        x, y = at[0] - lo[0], at[1] - lo[1]
        small = small[y : y + size[1], x : x + size[0], ::-1]
        gt = gt[y * 2 : (y + size[1]) * 2, x * 2 : (x + size[0]) * 2, ::-1]
        return gt.copy(), small.copy()
