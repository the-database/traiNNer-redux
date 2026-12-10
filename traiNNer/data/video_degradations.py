"""DVD-style video degradations for recurrent VSR training.

The chain mirrors how a DVD was mastered and played back:

1. HR -> SD on the coded pixel grid (720x480 anamorphic is a non-uniform
   scale), with a random resampling filter and optional pre-blur.
2. Edge-enhancement halos (unsharp mask on luma, sometimes twice).
3. Optional NTSC composite round trip (notch or 2-line comb decoder), which
   produces dot crawl and rainbowing whose subcarrier phase flips every frame.
4. Chroma bandwidth loss and chroma delay.
5. Luma noise, fresh every frame.
6. 4:2:0 (MPEG-2 left-sited chroma), BT.601 limited range, 8-bit.
7. A real MPEG-2 encode (fixed quantizer per GOP, 2 B-frames), sometimes
   followed by an H.264 re-encode (web rips), then decode.
8. Chroma upsampling back to RGB.

Every parameter is drawn once per stream from its seed and held for the whole
stream; only noise is drawn per frame. Each GOP is encoded by its own encoder
instance, so a GOP's output depends only on that GOP's frames: any worker can
rebuild any training window bit-identically from the seed, the scene and the
frame indices, without having seen earlier windows.
"""

from __future__ import annotations

import fractions
import hashlib
import math
import random
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import av
import cv2
import numpy as np

# NTSC: 3.579545 MHz subcarrier sampled at 13.5 MHz (Rec.601, 720 px/line).
_FSC_PER_PX = 3.579545 / 13.5

_INTERP = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


@dataclass(frozen=True)
class DVDParams:
    clean: bool
    down_filter: str
    pre_blur: float  # HR-pixel gaussian sigma, 0 = off
    halo_radius: float  # LR-pixel sigma of the unsharp blur, 0 = off
    halo_amount: float
    halo_passes: int
    composite: str  # "", "notch" or "comb"
    composite_luma_sigma: float
    composite_phase: float
    chroma_blur: float  # horizontal sigma in LR pixels, 0 = off
    chroma_shift: float  # horizontal shift in LR pixels
    noise_sigma: float  # luma code values (0-255 scale), 0 = off
    gop: int
    q_lo: int
    q_hi: int
    x264_crf: float  # 0 = no re-encode


def sample_dvd_params(seed: int, clean_prob: float = 0.1) -> DVDParams:
    rng = random.Random(seed)
    clean = rng.random() < clean_prob
    down_filter = rng.choice(list(_INTERP))
    if clean:
        return DVDParams(
            clean=True,
            down_filter=down_filter,
            pre_blur=0.0,
            halo_radius=0.0,
            halo_amount=0.0,
            halo_passes=0,
            composite="",
            composite_luma_sigma=0.0,
            composite_phase=0.0,
            chroma_blur=0.0,
            chroma_shift=0.0,
            noise_sigma=0.0,
            gop=rng.choice((12, 15)),
            q_lo=3,
            q_hi=4,
            x264_crf=0.0,
        )
    # Fitted against the Seiken no Blacksmith DVD/BD pair: the DVD is softer
    # than any plain downscale (about 1.5-2 HR px of extra gaussian blur),
    # with a wide, weak halo (radius 3-4 LR px, amount ~0.3) and 1-2 code
    # values of noise in flat areas.
    halo = rng.random() < 0.6
    composite = rng.random() < 0.25
    # Non-linear MPEG-2 quantiser: q 1-8 is the scale itself, 12 -> 16,
    # 16 -> 24. A high-bitrate disc (Seiken no Blacksmith, ~6.7 Mbps) sits at
    # 4 on I/P and 5-6 on B frames; 4-episode budget discs go much coarser.
    q_lo = rng.randint(3, 9)
    return DVDParams(
        clean=False,
        down_filter=down_filter,
        pre_blur=rng.uniform(0.5, 2.5) if rng.random() < 0.6 else 0.0,
        halo_radius=rng.uniform(1.0, 4.0) if halo else 0.0,
        halo_amount=rng.uniform(0.2, 1.0) if halo else 0.0,
        halo_passes=2 if halo and rng.random() < 0.2 else 1,
        composite=rng.choice(("notch", "comb")) if composite else "",
        composite_luma_sigma=rng.uniform(0.8, 1.4),
        composite_phase=rng.random(),
        chroma_blur=rng.uniform(0.5, 2.0) if rng.random() < 0.4 else 0.0,
        chroma_shift=rng.uniform(-1.5, 1.5) if rng.random() < 0.3 else 0.0,
        noise_sigma=rng.uniform(0.5, 2.5) if rng.random() < 0.6 else 0.0,
        gop=rng.choice((9, 12, 12, 15, 15, 18)),
        q_lo=q_lo,
        q_hi=min(16, q_lo + rng.randint(0, 4)),
        x264_crf=rng.uniform(18.0, 28.0) if rng.random() < 0.15 else 0.0,
    )


# --- colour -----------------------------------------------------------------

_KR, _KB = 0.299, 0.114
_KG = 1.0 - _KR - _KB


def rgb_to_ycbcr601(rgb: np.ndarray) -> np.ndarray:
    """RGB in [0, 1] -> limited-range BT.601 Y'CbCr code values (float32)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = _KR * r + _KG * g + _KB * b
    cb = (b - y) / (2 * (1 - _KB))
    cr = (r - y) / (2 * (1 - _KR))
    return np.stack((16 + 219 * y, 128 + 224 * cb, 128 + 224 * cr), -1).astype(
        np.float32
    )


def ycbcr601_to_rgb(ycc: np.ndarray) -> np.ndarray:
    """Limited-range BT.601 Y'CbCr code values -> RGB in [0, 1] (unclipped)."""
    y = (ycc[..., 0] - 16) / 219
    cb = (ycc[..., 1] - 128) / 224
    cr = (ycc[..., 2] - 128) / 224
    r = y + 2 * (1 - _KR) * cr
    b = y + 2 * (1 - _KB) * cb
    g = (y - _KR * r - _KB * b) / _KG
    return np.stack((r, g, b), -1).astype(np.float32)


def _blur_h(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    k = max(3, math.ceil(sigma * 3) * 2 + 1)
    return cv2.GaussianBlur(img, (k, 1), sigmaX=sigma, sigmaY=0)


def _shift_h(img: np.ndarray, dx: float) -> np.ndarray:
    if dx == 0:
        return img
    m = np.array([[1, 0, dx], [0, 1, 0]], dtype=np.float32)
    return cv2.warpAffine(
        img,
        m,
        (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def subsample_420_left(c: np.ndarray) -> np.ndarray:
    """4:2:0 with MPEG-2 siting: horizontally co-sited with even luma columns
    ([1, 2, 1] / 4), vertically between line pairs."""
    h, w = c.shape
    p = np.pad(c, ((0, h % 2), (1, 1 + w % 2)), mode="edge")
    hz = 0.25 * p[:, 0:-2:2] + 0.5 * p[:, 1:-1:2] + 0.25 * p[:, 2::2]
    return 0.5 * (hz[0::2] + hz[1::2])


def upsample_420_left(c: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear chroma upsampling for left-sited 4:2:0."""
    ch, cw = c.shape
    # vertical: centre-sited, linear
    ys = (np.arange(h, dtype=np.float32) + 0.5) / 2 - 0.5
    ys = np.clip(ys, 0, ch - 1)
    y0 = np.floor(ys).astype(np.int64)
    y1 = np.minimum(y0 + 1, ch - 1)
    fy = (ys - y0)[:, None]
    v = c[y0] * (1 - fy) + c[y1] * fy
    # horizontal: co-sited with even luma columns
    xs = np.clip(np.arange(w, dtype=np.float32) / 2, 0, cw - 1)
    x0 = np.floor(xs).astype(np.int64)
    x1 = np.minimum(x0 + 1, cw - 1)
    fx = (xs - x0)[None, :]
    return (v[:, x0] * (1 - fx) + v[:, x1] * fx).astype(np.float32)


# --- analog -------------------------------------------------------------------


def composite_roundtrip(
    ycc: np.ndarray, decoder: str, luma_sigma: float, phase0: float, frame: int
) -> np.ndarray:
    """Modulate Cb/Cr onto an NTSC subcarrier, add to luma, decode back.

    Phase advances by fsc/fs per pixel, half a cycle per line and half a cycle
    per frame (227.5 cycles/line, 525 lines), so cross-colour and dot crawl
    alternate frame to frame as on real hardware."""
    h, w = ycc.shape[:2]
    y = ycc[..., 0] - 16
    u = ycc[..., 1] - 128
    v = ycc[..., 2] - 128
    xs = np.arange(w, dtype=np.float32)[None, :] * _FSC_PER_PX
    ys = np.arange(h, dtype=np.float32)[:, None] * 0.5
    ph = 2 * np.pi * (xs + ys + 0.5 * (frame & 1) + phase0)
    s, c = np.sin(ph), np.cos(ph)
    comp = y + u * s + v * c
    if decoder == "comb":
        prev = np.concatenate((comp[:1], comp[:-1]), 0)
        y2 = 0.5 * (comp + prev)
        chroma = 0.5 * (comp - prev)
        y2 = _blur_h(y2, 0.5)
    else:
        y2 = _blur_h(comp, luma_sigma)
        chroma = comp - y2
    u2 = _blur_h(2 * chroma * s, 2.0)
    v2 = _blur_h(2 * chroma * c, 2.0)
    return np.stack((y2 + 16, u2 + 128, v2 + 128), -1).astype(np.float32)


# --- codec --------------------------------------------------------------------


def _yuv420_to_frame(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> av.VideoFrame:
    arr = np.concatenate((y.reshape(-1), u.reshape(-1), v.reshape(-1)))
    h, w = y.shape
    return av.VideoFrame.from_ndarray(arr.reshape(h * 3 // 2, w), format="yuv420p")


def _frame_to_yuv420(f: av.VideoFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = f.to_ndarray(format="yuv420p")
    h, w = f.height, f.width
    flat = a.reshape(-1)
    y = flat[: h * w].reshape(h, w)
    cs = (h // 2) * (w // 2)
    u = flat[h * w : h * w + cs].reshape(h // 2, w // 2)
    v = flat[h * w + cs : h * w + 2 * cs].reshape(h // 2, w // 2)
    return y, u, v


def _codec_roundtrip(
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    codec: str,
    options: dict[str, str],
    setup: Callable[[av.VideoCodecContext], None] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    h, w = planes[0][0].shape
    enc = cast(av.VideoCodecContext, av.CodecContext.create(codec, "w"))
    enc.width, enc.height = w, h
    enc.pix_fmt = "yuv420p"
    enc.time_base = fractions.Fraction(1001, 24000)
    enc.framerate = fractions.Fraction(24000, 1001)
    if setup is not None:
        setup(enc)
    enc.options = {"threads": "1", **options}
    enc.open()
    packets = []
    for i, (y, u, v) in enumerate(planes):
        f = _yuv420_to_frame(y, u, v)
        f.pts = i
        packets += enc.encode(f)
    packets += enc.encode(None)
    dec = cast(
        av.VideoCodecContext,
        av.CodecContext.create("h264" if codec == "libx264" else codec, "r"),
    )
    dec.options = {"threads": "1"}
    out = []
    for p in [*packets, None]:
        out += [_frame_to_yuv420(f) for f in dec.decode(p)]
    if len(out) != len(planes):
        raise RuntimeError(f"{codec} returned {len(out)} of {len(planes)} frames")
    return out


def encode_gop(
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    q: int,
    gop: int,
    x264_crf: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """MPEG-2 at a fixed non-linear quantiser (qmin = qmax), then optionally
    H.264. ``q`` up to 8 is the quantiser scale itself."""

    def mpeg2_setup(enc: av.VideoCodecContext) -> None:
        enc.gop_size = gop
        enc.max_b_frames = 2

    out = _codec_roundtrip(
        planes,
        "mpeg2video",
        {
            "qmin": str(q),
            "qmax": str(q),
            "b": "50M",
            "non_linear_quant": "1",
            "b_strategy": "0",
            "sc_threshold": "1000000000",
        },
        mpeg2_setup,
    )
    if x264_crf > 0:
        out = _codec_roundtrip(
            out,
            "libx264",
            {
                "crf": f"{x264_crf:.1f}",
                "preset": "fast",
                "x264-params": f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=3",
            },
        )
    return out


# --- per-frame analog/mastering stage --------------------------------------------


def _frame_rng(seed: int, scene_key: str, idx: int) -> np.random.Generator:
    h = hashlib.blake2b(f"{seed}|{scene_key}|{idx}".encode(), digest_size=8)
    return np.random.default_rng(int.from_bytes(h.digest(), "little"))


def master_frame(
    hr: np.ndarray,
    lr_size: tuple[int, int],
    p: DVDParams,
    seed: int,
    scene_key: str,
    idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HR RGB float32 [0,1] (H, W, 3) -> 8-bit 4:2:0 planes at lr_size (w, h)."""
    w, h = lr_size
    img = hr
    if p.pre_blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), p.pre_blur)
    img = cv2.resize(img, (w, h), interpolation=_INTERP[p.down_filter])
    ycc = rgb_to_ycbcr601(np.clip(img, 0, 1))
    if p.halo_radius > 0:
        for _ in range(p.halo_passes):
            y = ycc[..., 0]
            ycc[..., 0] = y + p.halo_amount * (
                y - cv2.GaussianBlur(y, (0, 0), p.halo_radius)
            )
    if p.composite:
        ycc = composite_roundtrip(
            ycc, p.composite, p.composite_luma_sigma, p.composite_phase, idx
        )
    if p.chroma_blur > 0 or p.chroma_shift != 0:
        cc = ycc[..., 1:].copy()
        cc = _shift_h(_blur_h(cc, p.chroma_blur), p.chroma_shift)
        ycc[..., 1:] = cc
    if p.noise_sigma > 0:
        rng = _frame_rng(seed, scene_key, idx)
        ycc[..., 0] += rng.normal(0, p.noise_sigma, (h, w)).astype(np.float32)
    y8 = np.clip(np.rint(ycc[..., 0]), 0, 255).astype(np.uint8)
    u8 = np.clip(np.rint(subsample_420_left(ycc[..., 1])), 0, 255).astype(np.uint8)
    v8 = np.clip(np.rint(subsample_420_left(ycc[..., 2])), 0, 255).astype(np.uint8)
    return y8, u8, v8


def planes_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = y.shape
    ycc = np.stack(
        (
            y.astype(np.float32),
            upsample_420_left(u.astype(np.float32), h, w),
            upsample_420_left(v.astype(np.float32), h, w),
        ),
        -1,
    )
    return np.clip(ycbcr601_to_rgb(ycc), 0, 1)


# --- windows ----------------------------------------------------------------------


class DVDDegrader:
    """Builds degraded LR frames for windows of a stream.

    ``load_hr(scene_key, idx)`` returns the HR region (RGB float32 [0, 1]) that
    maps to the LR crop for the stream; ``scene_len(scene_key)`` its frame
    count. GOPs are anchored at ``idx // gop`` within each scene, so a window
    only needs the GOPs it touches; recently built GOPs are cached."""

    def __init__(self, cache_gops: int = 32) -> None:
        self._cache: OrderedDict[tuple, list[np.ndarray]] = OrderedDict()
        self._cache_gops = cache_gops

    def _gop(
        self,
        key: tuple,
        load_hr: Callable[[str, int], np.ndarray],
        scene_key: str,
        start: int,
        end: int,
        lr_size: tuple[int, int],
        p: DVDParams,
        seed: int,
        gop_idx: int,
    ) -> list[np.ndarray]:
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        planes = [
            master_frame(load_hr(scene_key, i), lr_size, p, seed, scene_key, i)
            for i in range(start, end)
        ]
        q = random.Random(f"{seed}|{scene_key}|q{gop_idx}").randint(p.q_lo, p.q_hi)
        out = [planes_to_rgb(*pl) for pl in encode_gop(planes, q, p.gop, p.x264_crf)]
        self._cache[key] = out
        if len(self._cache) > self._cache_gops:
            self._cache.popitem(last=False)
        return out

    def window(
        self,
        steps: Sequence[tuple[str, int]],
        seed: int,
        lr_size: tuple[int, int],
        load_hr: Callable[[str, int], np.ndarray],
        scene_len: Callable[[str], int],
        params: DVDParams | None = None,
    ) -> list[np.ndarray]:
        p = params if params is not None else sample_dvd_params(seed)
        out = []
        for scene_key, idx in steps:
            g = idx // p.gop
            start = g * p.gop
            end = min(start + p.gop, scene_len(scene_key))
            key = (seed, scene_key, g, lr_size, p)
            frames = self._gop(key, load_hr, scene_key, start, end, lr_size, p, seed, g)
            out.append(frames[idx - start])
        return out
