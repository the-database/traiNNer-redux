"""DVD-style video degradations for recurrent VSR training.

The chain mirrors how a DVD was mastered and played back:

1. HR -> SD on the coded pixel grid (720x480 anamorphic is a non-uniform
   scale) with an antialiased resampling kernel, plus mastering softness.
2. Edge-enhancement halos (unsharp mask on luma).
3. Optional NTSC composite round trip (notch or 3-line comb decoder), which
   produces dot crawl and cross-colour whose subcarrier phase flips every
   frame.
4. Chroma bandwidth loss and chroma delay.
5. Luma noise, fresh every frame.
6. 4:2:0 (MPEG-2 left-sited chroma), BT.601 limited range, 8-bit.
7. A real MPEG-2 encode (fixed non-linear quantisers per picture type,
   2 B-frames, 10-bit DC), sometimes followed by an H.264 re-encode (web
   rips), then decode.
8. Chroma upsampling back to RGB with libaji's Spline36 (what the player
   feeds the model: coded-size 720x480 NV12, BT.601, left siting).

Every parameter is drawn once per stream from its seed and held for the whole
stream; only noise is drawn per frame. Each GOP is encoded by its own encoder
instance, so a GOP's output depends only on that GOP's frames: any worker can
rebuild any training window bit-identically from the seed, the scene and the
frame indices, without having seen earlier windows. (Bit-identical for a given
FFmpeg/PyAV build; another build may encode differently.)
"""

from __future__ import annotations

import fractions
import functools
import hashlib
import math
import random
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import cast

import av
import cv2
import numpy as np
from scipy import sparse

# NTSC: 3.579545 MHz subcarrier sampled at 13.5 MHz (Rec.601, 720 px/line).
_FSC_PER_PX = 3.579545 / 13.5

# Analog U/V relative to digital Cb/Cr, in luma code units:
# U = 0.492 (B - Y), V = 0.877 (R - Y); Cb = 224 (B - Y) / 1.772 / 219 luma units.
_U_GAIN = 0.492 * 1.772 * 219 / 224
_V_GAIN = 0.877 * 1.402 * 219 / 224

DOWN_FILTERS = ("box", "triangle", "cubic", "lanczos")


@dataclass(frozen=True)
class DVDParams:
    clean: bool
    down_filter: str  # one of DOWN_FILTERS (all antialiased)
    pre_blur: float  # mastering softness, gaussian sigma in LR px, 0 = off
    soft_x: float  # extra horizontal softness, sigma in LR px, 0 = off
    halo_radius: float  # LR-pixel sigma of the unsharp blur, 0 = off
    halo_amount: float
    composite: str  # "", "notch" or "comb"
    composite_chroma_sigma: float  # decoder chroma low-pass, LR px (>= 2.5)
    composite_phase: float
    chroma_blur: float  # horizontal sigma in LR pixels, 0 = off
    chroma_shift: float  # horizontal shift in LR pixels
    noise_sigma: float  # luma code values (0-255 scale), 0 = off
    gop: int
    q_p: int  # MPEG-2 non-linear quantiser codes (1-28) per picture type
    q_i: int
    q_b: int
    x264_crf: float  # 0 = no re-encode
    # noise repeats across a held run (digital-era DVDs hold frames exactly,
    # differing only by codec residue) instead of fresh per frame
    hold_noise: bool = False
    # line wobble (camera streams only): thin high-contrast strokes shift by
    # the rounding error of their own art-space vertex each frame, as when a
    # drawing's strokes are snapped to a coarse grid before rasterizing;
    # gain 0 = off
    wobble_gain: float = 0.0
    wobble_cell: float = 12.0  # LR px of art per independent stroke vertex
    wobble_grid: int = 2  # snap grid, steps per LR px
    wobble_lo: float = 20.0  # stroke-contrast ramp, luma code values
    wobble_hi: float = 60.0
    wobble_seed: float = 0.0
    wobble_lines_only: bool = True  # False: every detail moves, shading too
    # steep horizontal lowpass on the LR grid (cycles / LR px, 0 = off): flat
    # passband, sharp cutoff, as an analog video bandwidth limit
    lowpass_x: float = 0.0


def sample_dvd_params(
    seed: int,
    clean_prob: float = 0.1,
    composite_prob: float = 0.25,
    line_wobble_prob: float = 0.0,
    line_wobble_lines_only: bool = True,
) -> DVDParams:
    p = _sample_dvd_params(seed, clean_prob, composite_prob)
    if p.clean or line_wobble_prob <= 0:
        return p
    # own stream, so turning wobble on leaves every other draw as it was
    rng = random.Random(f"{seed}|line-wobble")
    if rng.random() >= line_wobble_prob:
        return p
    lo = rng.uniform(15.0, 35.0)
    return replace(
        p,
        wobble_gain=rng.uniform(1.0, 2.2),
        wobble_cell=rng.uniform(8.0, 16.0),
        wobble_grid=rng.choice((1, 2, 2)),
        wobble_lo=lo,
        wobble_hi=lo + rng.uniform(30.0, 50.0),
        wobble_seed=rng.uniform(0.0, 1000.0),
        wobble_lines_only=line_wobble_lines_only,
    )


def _sample_dvd_params(
    seed: int, clean_prob: float, composite_prob: float
) -> DVDParams:
    rng = random.Random(seed)
    clean = rng.random() < clean_prob
    down_filter = rng.choice(DOWN_FILTERS)
    if clean:
        return DVDParams(
            clean=True,
            down_filter=down_filter,
            pre_blur=0.0,
            soft_x=0.0,
            halo_radius=0.0,
            halo_amount=0.0,
            composite="",
            composite_chroma_sigma=0.0,
            composite_phase=0.0,
            chroma_blur=0.0,
            chroma_shift=0.0,
            noise_sigma=0.0,
            gop=rng.choice((12, 15)),
            q_p=3,
            q_i=3,
            q_b=4,
            x264_crf=0.0,
        )
    # Fitted against real DVD/BD pairs (extra over a plain antialiased
    # downscale, in LR px): Seiken no Blacksmith (high-bitrate): blur ~0.7,
    # halo r3-4 a0.3, noise 1-2. Four older discs: blur 0.8-1.1 (often
    # horizontal-heavy), halos from none to r2 a1.0, chroma blur sigma 2-3
    # on top of 4:2:0, flat-area noise 0.9-2.2 code values.
    halo = rng.random() < 0.6
    composite = rng.random() < composite_prob
    # Non-linear MPEG-2 quantiser codes: 1-8 are the scale itself, 10 -> 12,
    # 12 -> 16, 16 -> 24. The Blacksmith disc (~6.7 Mbps) sits at 4 on I/P
    # and 5-6 on B; budget discs with 4+ episodes go much coarser.
    # CelAnime (128 DVD/BD pairs, mostly film-era cel titles) shows far milder
    # blocking than fixed-q MPEG-2 at these codes: real encoders quantise
    # flat areas finer. Weighting the codes low matches its blocking (median
    # at q 3, tail to 10-12) and keeps the coarser discs covered.
    q_p = rng.choice((2, 3, 3, 3, 4, 4, 5, 6, 7, 8, 10, 12))
    return DVDParams(
        clean=False,
        down_filter=down_filter,
        pre_blur=rng.uniform(0.3, 1.0) if rng.random() < 0.8 else 0.0,
        # Horizontal softness on top: mostly a steep bandwidth limit (real
        # pairs keep the horizontal mid band, then cut harder than vertically
        # near 0.3 cycles/px), sometimes a gaussian (the older,
        # horizontal-heavy discs).
        soft_x=rng.uniform(0.3, 1.0) if rng.random() < 0.15 else 0.0,
        lowpass_x=rng.uniform(0.26, 0.40) if rng.random() < 0.5 else 0.0,
        halo_radius=rng.uniform(1.0, 4.0) if halo else 0.0,
        halo_amount=rng.uniform(0.15, 1.0) if halo else 0.0,
        composite=rng.choice(("notch", "comb")) if composite else "",
        composite_chroma_sigma=rng.uniform(2.5, 3.5),
        composite_phase=rng.random(),
        # weighted low (CelAnime's DVDs sit near sigma 1; older discs 2-3)
        chroma_blur=0.5 + 2.5 * rng.random() ** 2 if rng.random() < 0.75 else 0.0,
        chroma_shift=rng.uniform(-1.5, 1.5) if rng.random() < 0.3 else 0.0,
        noise_sigma=rng.uniform(0.5, 2.5) if rng.random() < 0.6 else 0.0,
        gop=rng.choice((12, 12, 15, 15, 18)),
        q_p=q_p,
        q_i=max(1, q_p - rng.choice((0, 0, 1))),
        q_b=min(28, q_p + rng.randint(1, 3)),
        x264_crf=rng.uniform(18.0, 28.0) if rng.random() < 0.15 else 0.0,
        hold_noise=rng.random() < 0.5,
    )


# --- resampling -----------------------------------------------------------------


def _kernel(name: str, x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    if name == "box":
        return (ax <= 0.5).astype(np.float64)
    if name == "triangle":
        return np.maximum(0.0, 1 - ax)
    if name == "cubic":  # Catmull-Rom (a = -0.5)
        a = -0.5
        return np.where(
            ax <= 1,
            (a + 2) * ax**3 - (a + 3) * ax**2 + 1,
            np.where(ax < 2, a * ax**3 - 5 * a * ax**2 + 8 * a * ax - 4 * a, 0.0),
        )
    if name == "lanczos":
        return np.where(ax < 3, np.sinc(x) * np.sinc(x / 3), 0.0)
    raise ValueError(f"unknown filter {name}")


_SUPPORT = {"box": 0.5, "triangle": 1.0, "cubic": 2.0, "lanczos": 3.0}


@functools.lru_cache(maxsize=64)
def _resample_matrix(n_in: int, n_out: int, name: str) -> sparse.csr_matrix:
    """(n_out, n_in) weights of an antialiased resample (kernel widened by the
    scale factor when downscaling, as swscale/vips/PIL do), edge-replicated."""
    scale = n_in / n_out
    stretch = max(scale, 1.0)
    support = _SUPPORT[name] * stretch
    rows, cols, vals = [], [], []
    for i in range(n_out):
        c = (i + 0.5) * scale - 0.5
        j = np.arange(math.floor(c - support), math.ceil(c + support) + 1)
        if name == "box":  # exact pixel-area coverage, like INTER_AREA
            half = 0.5 * stretch
            wts = np.clip(
                np.minimum(j + 0.5, c + half) - np.maximum(j - 0.5, c - half), 0, None
            )
        else:
            wts = _kernel(name, (j - c) / stretch)
        wts = wts / wts.sum()
        rows += [i] * len(j)
        cols += np.clip(j, 0, n_in - 1).tolist()
        vals += wts.tolist()
    m = sparse.coo_matrix((vals, (rows, cols)), shape=(n_out, n_in))
    return sparse.csr_matrix(m, dtype=np.float32)


def resample(img: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    """Antialiased separable resample of (H, W, C) float32 to size (w, h)."""
    w, h = size
    hh, ww, ch = img.shape
    if name == "box" and w <= ww and h <= hh:  # identical to the box matrix
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    ry = _resample_matrix(hh, h, name)
    rx = _resample_matrix(ww, w, name)
    t = ry @ img.reshape(hh, ww * ch)  # (h, W*C)
    t = t.reshape(h, ww, ch).transpose(1, 0, 2).reshape(ww, h * ch)
    t = rx @ t  # (w, h*C)
    return np.ascontiguousarray(
        t.reshape(w, h, ch).transpose(1, 0, 2), dtype=np.float32
    )


# --- colour -----------------------------------------------------------------

_KR, _KB = 0.299, 0.114
_KG = 1.0 - _KR - _KB
_RGB2YCC = np.array(
    [
        [219 * _KR, 219 * _KG, 219 * _KB, 16],
        [-112 * _KR / (1 - _KB), -112 * _KG / (1 - _KB), 112, 128],
        [112, -112 * _KG / (1 - _KR), -112 * _KB / (1 - _KR), 128],
    ],
    dtype=np.float32,
)


def rgb_to_ycbcr601(rgb: np.ndarray) -> np.ndarray:
    """RGB in [0, 1] -> limited-range BT.601 Y'CbCr code values (float32)."""
    return cv2.transform(np.ascontiguousarray(rgb, dtype=np.float32), _RGB2YCC)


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
    return cv2.GaussianBlur(
        img, (k, 1), sigmaX=sigma, sigmaY=0, borderType=cv2.BORDER_REFLECT
    )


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
    ([1, 2, 1] / 4), vertically between line pairs. Needs even sizes."""
    h, w = c.shape
    assert h % 2 == 0 and w % 2 == 0, f"4:2:0 needs even sizes, got {w}x{h}"
    p = np.pad(c, ((0, 0), (1, 1)), mode="edge")
    hz = 0.25 * p[:, 0:-2:2] + 0.5 * p[:, 1:-1:2] + 0.25 * p[:, 2::2]
    return 0.5 * (hz[0::2] + hz[1::2])


def _spline36(x: np.ndarray) -> np.ndarray:
    x = np.abs(x)
    a = ((13 / 11 * x - 453 / 209) * x - 3 / 209) * x + 1
    t = x - 1
    b = ((-6 / 11 * t + 270 / 209) * t - 156 / 209) * t
    t = x - 2
    c = ((1 / 11 * t - 45 / 209) * t + 26 / 209) * t
    return np.where(x < 1, a, np.where(x < 2, b, np.where(x < 3, c, 0.0)))


@functools.lru_cache(maxsize=64)
def _aji_matrix(n_src: int, n_dst: int, shift: float) -> sparse.csr_matrix:
    """libaji's ``resample.h`` ``compute()`` Spline36 weights (zimg tap
    placement) with its kernels' mirrored edge reads (``mirr`` in
    ``kernels.cu``), as an (n_dst, n_src) matrix."""
    scale = n_dst / n_src
    step = min(scale, 1.0)
    taps = math.ceil(3.0 / step) * 2
    rows, cols, vals = [], [], []
    for i in range(n_dst):
        pos = (i + 0.5) / scale + shift
        begin = math.floor(pos - taps / 2 + 0.5) + 0.5
        centres = begin + np.arange(taps)
        wts = _spline36((centres - pos) * step)
        wts = wts / wts.sum()
        rows += [i] * taps
        src = (centres - 0.5).astype(np.int64)
        src = np.where(src < 0, -src - 1, src)
        src = np.where(src >= n_src, 2 * n_src - 1 - src, src)
        cols += np.clip(src, 0, n_src - 1).tolist()
        vals += wts.tolist()
    m = sparse.coo_matrix((vals, (rows, cols)), shape=(n_dst, n_src))
    return sparse.csr_matrix(m, dtype=np.float32)


def upsample_420_left(c: np.ndarray, h: int, w: int) -> np.ndarray:
    """Spline36 chroma upsampling for MPEG-2 left-sited 4:2:0, exactly as
    libaji's pre-processing does it for the model input (zimg shifts: +0.25
    horizontally for left siting, 0 vertically)."""
    ch, cw = c.shape
    my = _aji_matrix(ch, h, 0.0)
    mx = _aji_matrix(cw, w, 0.25)
    return np.ascontiguousarray((mx @ (my @ c).T).T, dtype=np.float32)


# --- analog -------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _carrier(h: int, w: int, phase0: float, odd: bool) -> tuple[np.ndarray, ...]:
    xs = np.arange(w, dtype=np.float64)[None, :] * _FSC_PER_PX
    ys = np.arange(h, dtype=np.float64)[:, None] * 0.5
    ph = 2 * np.pi * (xs + ys + 0.5 * odd + phase0)
    return np.sin(ph).astype(np.float32), np.cos(ph).astype(np.float32)


def composite_roundtrip(
    ycc: np.ndarray,
    decoder: str,
    chroma_sigma: float,
    phase0: float,
    frame: int,
) -> np.ndarray:
    """Modulate U/V onto an NTSC subcarrier, add to luma, decode back.

    Phase advances by fsc/fs per pixel, half a cycle per line and half a cycle
    per frame (227.5 cycles/line, 525 lines), so cross-colour and dot crawl
    alternate frame to frame. Chroma is band-limited before modulation
    (~1.3 MHz). Decoders separate chroma first and take luma as the composite
    minus the re-modulated chroma, so flat colour decodes clean:

    - notch: chroma = demodulated, low-passed composite. Luma detail near fsc
      becomes cross-colour and is notched out of luma; chroma transitions leave
      dot crawl in luma.
    - comb: a symmetric 3-line comb (no vertical shift), then demodulation. Clean on vertically uniform content, hanging dots and
      cross-colour on vertical changes.
    """
    pad = 16  # the decoders' horizontal filters must not see the crop edge
    ycc = np.pad(ycc, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    h, w = ycc.shape[:2]
    s, c = _carrier(h, w, round(phase0, 4), bool(frame & 1))
    y = ycc[..., 0] - 16
    u = _blur_h((ycc[..., 1] - 128) * _U_GAIN, 2.0)
    v = _blur_h((ycc[..., 2] - 128) * _V_GAIN, 2.0)
    comp = y + u * s + v * c
    if decoder == "comb":
        # chroma inverts line to line, so the line difference keeps chroma and
        # cancels vertically uniform luma; vertical luma detail leaks through
        p = np.pad(comp, ((1, 1), (0, 0)), mode="reflect")
        chroma_sig = 0.25 * (2 * p[1:-1] - p[:-2] - p[2:])
    else:
        chroma_sig = comp
    u2 = _blur_h(2 * chroma_sig * s, chroma_sigma)
    v2 = _blur_h(2 * chroma_sig * c, chroma_sigma)
    y2 = comp - (u2 * s + v2 * c)
    out = np.stack((y2 + 16, u2 / _U_GAIN + 128, v2 / _V_GAIN + 128), -1)
    return np.ascontiguousarray(out[:, pad:-pad], dtype=np.float32)


# --- codec --------------------------------------------------------------------

Planes = tuple[np.ndarray, np.ndarray, np.ndarray]


def _yuv420_to_frame(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> av.VideoFrame:
    arr = np.concatenate((y.reshape(-1), u.reshape(-1), v.reshape(-1)))
    h, w = y.shape
    return av.VideoFrame.from_ndarray(arr.reshape(h * 3 // 2, w), format="yuv420p")


def _frame_to_yuv420(f: av.VideoFrame) -> Planes:
    a = f.to_ndarray(format="yuv420p")
    h, w = f.height, f.width
    flat = a.reshape(-1)
    y = flat[: h * w].reshape(h, w)
    cs = (h // 2) * (w // 2)
    u = flat[h * w : h * w + cs].reshape(h // 2, w // 2)
    v = flat[h * w + cs : h * w + 2 * cs].reshape(h // 2, w // 2)
    return y.copy(), u.copy(), v.copy()


def _codec_roundtrip(
    planes: list[Planes],
    codec: str,
    options: dict[str, str],
    setup: Callable[[av.VideoCodecContext], None] | None = None,
) -> list[Planes]:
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
    planes: list[Planes],
    q: tuple[int, int, int],
    gop: int,
    x264_crf: float,
) -> list[Planes]:
    """MPEG-2 with fixed non-linear quantiser codes ``q = (I, P, B)``, then
    optionally H.264.

    Rate control is pinned to P's lambda (lmin = lmax) and I/B are scaled from
    it with i_qfactor / b_qfactor, which mpegvideo applies per picture type;
    ``ffmpeg -debug qp`` confirms the exact codes."""
    q_i, q_p, q_b = q
    if not all(1 <= x <= 28 for x in q):
        raise ValueError(f"non-linear MPEG-2 quantiser codes must be 1-28, got {q}")

    def mpeg2_setup(enc: av.VideoCodecContext) -> None:
        enc.gop_size = gop
        enc.max_b_frames = 2

    out = _codec_roundtrip(
        planes,
        "mpeg2video",
        {
            "lmin": str(q_p * 118),
            "lmax": str(q_p * 118),
            "qmin": str(min(q)),
            "qmax": str(max(q)),
            "i_qfactor": f"{q_i / q_p:.6f}",
            "i_qoffset": "0",
            "b_qfactor": f"{q_b / q_p:.6f}",
            "b_qoffset": "0",
            "b": "50M",
            "non_linear_quant": "1",
            "dc": "10",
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
                # causal settings: a 3k+1-frame prefix of a GOP encodes
                # identically to the full GOP (no lookahead, no mbtree)
                "x264-params": (
                    f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=2"
                    ":b-adapt=0:rc-lookahead=0:mbtree=0:sync-lookahead=0"
                ),
            },
        )
    return out


# --- per-frame analog/mastering stage --------------------------------------------


def _frame_rng(seed: int, scene_key: str, idx: int) -> np.random.Generator:
    h = hashlib.blake2b(f"{seed}|{scene_key}|{idx}".encode(), digest_size=8)
    return np.random.default_rng(int.from_bytes(h.digest(), "little"))


# (zoom, bx, by): LR pixel p of the window shows art point zoom * p + b, in
# LR px of the source; a pure function of (seed, scene_key, idx)
ArtMap = tuple[float, float, float]


def _cell_hash(gx: np.ndarray, gy: np.ndarray, salt: float) -> np.ndarray:
    return (np.sin(gx * 12.9898 + gy * 78.233 + salt) * 43758.5453) % 1.0


def line_wobble(img: np.ndarray, art: ArtMap, p: DVDParams) -> np.ndarray:
    """Shift thin high-contrast strokes of an LR frame (RGB float32 [0, 1])
    by the snap error of their art-space vertex. Each ``wobble_cell`` of the
    art has one vertex at a fixed random spot; the frame rounds the vertex's
    position to a 1 / ``wobble_grid`` LR px grid and the region around it
    moves by the rounding error (smoothed between vertices, scaled by
    ``wobble_gain``). The error changes as the camera moves the vertex across
    the grid, so lines wobble on pans and zooms and stay put when the picture
    is still. With ``wobble_lines_only`` only thin strokes (black-hat or
    top-hat contrast between ``wobble_lo`` and ``wobble_hi`` code values)
    move and soft shading does not; without it the whole picture moves."""
    h, w = img.shape[:2]
    z, bx, by = art
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cell, g = p.wobble_cell, p.wobble_grid
    gx, gy = np.floor((z * xx + bx) / cell), np.floor((z * yy + by) / cell)
    vx = (gx + _cell_hash(gx, gy, p.wobble_seed)) * cell
    vy = (gy + _cell_hash(gx, gy, p.wobble_seed + 7.0)) * cell
    px, py = (vx - bx) / z * g, (vy - by) / z * g  # vertex in grid steps
    sig = cell / (4.0 * z)
    sx = cv2.GaussianBlur(((np.rint(px) - px) / g).astype(np.float32), (0, 0), sig)
    sy = cv2.GaussianBlur(((np.rint(py) - py) / g).astype(np.float32), (0, 0), sig)
    sx, sy = sx * p.wobble_gain, sy * p.wobble_gain
    moved = cv2.remap(
        img,
        xx - sx,
        yy - sy,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    if not p.wobble_lines_only:
        return moved
    luma = img.mean(axis=2) * 255.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    t = np.maximum(
        cv2.morphologyEx(luma, cv2.MORPH_CLOSE, k) - luma,
        luma - cv2.morphologyEx(luma, cv2.MORPH_OPEN, k),
    )
    m = np.clip((t - p.wobble_lo) / (p.wobble_hi - p.wobble_lo), 0.0, 1.0)
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.float32)), (0, 0), 1.0)
    return img + (moved - img) * m[..., None]


@functools.lru_cache(maxsize=64)
def _lowpass_kernel(fc: float, taps: int = 8) -> np.ndarray:
    """Kaiser-windowed sinc lowpass, cutoff ``fc`` cycles/px, unit DC gain."""
    n = np.arange(-taps, taps + 1, dtype=np.float64)
    k = 2 * fc * np.sinc(2 * fc * n) * np.kaiser(2 * taps + 1, 6.0)
    return (k / k.sum()).astype(np.float32)


def master_frame(
    hr: np.ndarray,
    lr_size: tuple[int, int],
    p: DVDParams,
    seed: int,
    scene_key: str,
    idx: int,
    noise_idx: int | None = None,
    art: ArtMap | None = None,
) -> Planes:
    """HR RGB float32 [0,1] (H, W, 3) -> 8-bit 4:2:0 planes at lr_size (w, h).
    ``art`` maps the frame to art space, for line wobble (None: no wobble)."""
    w, h = lr_size
    img = resample(hr, (w, h), p.down_filter)
    if p.wobble_gain > 0 and art is not None:
        img = line_wobble(img, art, p)
    # Mastering softness on the LR grid (independent of the HR crop size),
    # plus optional extra horizontal softness.
    sy = p.pre_blur
    sx = math.hypot(p.pre_blur, p.soft_x)
    if sx > 0 or sy > 0:
        img = cv2.GaussianBlur(
            img,
            (0, 0),
            sigmaX=max(sx, 1e-3),
            sigmaY=max(sy, 1e-3),
            borderType=cv2.BORDER_REFLECT,
        )
    if p.lowpass_x > 0:
        k = _lowpass_kernel(p.lowpass_x)
        one = np.ones(1, np.float32)
        img = cv2.sepFilter2D(img, -1, k, one, borderType=cv2.BORDER_REFLECT)
    ycc = rgb_to_ycbcr601(np.clip(img, 0, 1))
    if p.halo_radius > 0:
        y = ycc[..., 0]
        ycc[..., 0] = y + p.halo_amount * (
            y
            - cv2.GaussianBlur(y, (0, 0), p.halo_radius, borderType=cv2.BORDER_REFLECT)
        )
    if p.composite:
        ycc = composite_roundtrip(
            ycc, p.composite, p.composite_chroma_sigma, p.composite_phase, idx
        )
    if p.chroma_blur > 0 or p.chroma_shift != 0:
        cc = ycc[..., 1:].copy()
        cc = _shift_h(_blur_h(cc, p.chroma_blur), p.chroma_shift)
        ycc[..., 1:] = cc
    if p.noise_sigma > 0:
        rng = _frame_rng(seed, scene_key, idx if noise_idx is None else noise_idx)
        ycc[..., 0] += rng.standard_normal((h, w), dtype=np.float32) * p.noise_sigma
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
    # unclamped, like libaji's pre kernel: the model sees halo and chroma
    # overshoots outside [0, 1] (only final quantization clamps)
    return ycbcr601_to_rgb(ycc)


# --- windows ----------------------------------------------------------------------


class DVDDegrader:
    """Builds degraded LR frames for windows of a stream.

    ``load_hr(scene_key, idx)`` returns the HR region (RGB float32 [0, 1]) that
    maps to the LR crop for the stream; it must be a pure function of
    (seed, scene_key, idx): the cache keys on those.

    GOPs are anchored at each step's segment start (the raw index where the
    stream last reset, cut or jumped; the first frame of a segment is always
    an I-frame) and shifted by a per-stream phase so later I-frames do not
    line up with training windows. A GOP never runs past ``run_end(scene_key,
    idx)``, the exclusive end of the contiguous run of frames containing idx,
    which must be a property of the scene so every window agrees on it.

    Only the prefix a window needs is built: MPEG-2 with 2 B-frames (and the
    causal x264 settings) encodes the first 3k+1 frames of a GOP exactly as
    the full GOP does. Built GOPs are cached as decoded 4:2:0 planes; every
    call returns fresh arrays."""

    def __init__(self, cache_gops: int = 16) -> None:
        self._cache: OrderedDict[tuple, list[Planes]] = OrderedDict()
        self._cache_gops = cache_gops

    def _gop(
        self,
        load_hr: Callable[[str, int], np.ndarray],
        scene_key: str,
        seg: int,
        g: int,
        start: int,
        full_end: int,
        need_end: int,
        lr_size: tuple[int, int],
        p: DVDParams,
        seed: int,
        noise_key: Callable[[str, int], int] | None,
        art_map: Callable[[str, int], ArtMap | None] | None = None,
    ) -> list[Planes]:
        key = (seed, scene_key, seg, g, lr_size, p)
        hit = self._cache.get(key)
        if hit is not None and start + len(hit) >= need_end:
            self._cache.move_to_end(key)
            return hit
        k = -(-(need_end - 1 - start) // 3)  # ceil
        end = min(full_end, start + 3 * k + 1)
        use_key = p.hold_noise and noise_key is not None
        planes = [
            master_frame(
                load_hr(scene_key, i),
                lr_size,
                p,
                seed,
                scene_key,
                i,
                noise_key(scene_key, i) if use_key and noise_key else None,
                art_map(scene_key, i) if art_map is not None else None,
            )
            for i in range(start, end)
        ]
        # quality drifts a little between GOPs, as VBR does
        d = random.Random(f"{seed}|{scene_key}|{seg}|q{g}").choice((-1, 0, 0, 0, 1))
        q = tuple(min(28, max(1, x + d)) for x in (p.q_i, p.q_p, p.q_b))
        out = encode_gop(planes, cast(tuple[int, int, int], q), p.gop, p.x264_crf)
        self._cache[key] = out
        self._cache.move_to_end(key)
        if len(self._cache) > self._cache_gops:
            self._cache.popitem(last=False)
        return out

    def window(
        self,
        steps: Sequence[tuple[str, int]],
        seed: int,
        lr_size: tuple[int, int],
        load_hr: Callable[[str, int], np.ndarray],
        run_end: Callable[[str, int], int],
        seg_starts: Sequence[int] | None = None,
        params: DVDParams | None = None,
        noise_key: Callable[[str, int], int] | None = None,
        art_map: Callable[[str, int], ArtMap | None] | None = None,
    ) -> list[np.ndarray]:
        """Degraded LR frames (RGB float32, nominally [0, 1] but unclamped, as
        the player feeds them) for ``steps``.

        ``seg_starts[t]`` is the raw index where step t's segment began; None
        anchors every scene at frame 0. ``noise_key(scene_key, idx)`` names the
        noise draw for streams with ``hold_noise`` (e.g. the hold anchor).
        ``art_map(scene_key, idx)`` places a frame in art space for line
        wobble; like ``load_hr`` it must be a pure function of its key."""
        w, h = (int(x) for x in lr_size)
        if w % 2 or h % 2:
            raise ValueError(f"LR size must be even for 4:2:0, got {w}x{h}")
        p = params if params is not None else sample_dvd_params(seed)
        segs = list(seg_starts) if seg_starts is not None else [0] * len(steps)
        if len(segs) != len(steps):
            raise ValueError("seg_starts must have one entry per step")
        phase = random.Random(f"{seed}|gop-phase").randrange(p.gop)
        # where each step lives, and how far into its GOP the window reaches
        locs = []
        need: dict[tuple, int] = {}
        for (scene_key, idx), seg in zip(steps, segs, strict=True):
            n_end = run_end(scene_key, idx)
            if not 0 <= seg <= idx < n_end:
                raise IndexError(
                    f"frame {idx} of {scene_key!r} outside its segment [{seg}, {n_end})"
                )
            g = (idx - seg + phase) // p.gop
            start = seg + max(0, g * p.gop - phase)
            full_end = min(seg + (g + 1) * p.gop - phase, n_end)
            gk = (scene_key, seg, g, start, full_end)
            need[gk] = max(need.get(gk, 0), idx + 1)
            locs.append((gk, idx))
        out = []
        for gk, idx in locs:
            scene_key, seg, g, start, full_end = gk
            frames = self._gop(
                load_hr,
                scene_key,
                seg,
                g,
                start,
                full_end,
                need[gk],
                (w, h),
                p,
                seed,
                noise_key,
                art_map,
            )
            out.append(planes_to_rgb(*frames[idx - start]))
        return out
