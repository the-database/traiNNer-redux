"""Direct, zero-decompression reader for Store (level 0) ZIP dataset archives.

Supports reading images directly from uncompressed (``ZIP_STORED``) ZIP archives
without extracting them to disk and without per-read CRC32 or decompression CPU
overhead. On POSIX systems this uses ``os.pread`` against a per-process cached
file descriptor; on Windows it uses a per-process cached binary file handle.

The central-directory index is serialized once into a compact, sorted binary
file in a per-user cache directory and ``mmap``ed across processes, so
DataLoader workers and later runs start up immediately with minimal per-worker
memory overhead. Index files are kept between runs; files unused for
``_INDEX_MAX_AGE_S`` and leftover temporary files are cleaned up automatically.
Set ``TRAINNER_ZIP_INDEX_DIR`` to use a different cache directory.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import logging
import mmap
import os
import posixpath
import re
import struct
import threading
import time
import zipfile
from collections.abc import Callable, Iterable
from os import path as osp
from typing import IO

_LOGGER = logging.getLogger("traiNNer")

_LFH_SIGNATURE = b"PK\x03\x04"
_LFH_SIZE = 30
_LFH_FLAG_DATA_DESCRIPTOR = 0x08
_LFH_FLAG_UTF8 = 0x800
_UNICODE_PATH_EXTRA_ID = 0x7075
_INDEX_MAGIC = b"TRZIDX01"
_INDEX_HEADER_FMT = "<8sQ"
_INDEX_HEADER_SIZE = struct.calcsize(_INDEX_HEADER_FMT)
_INDEX_ENTRY_FMT = "<QQQ"
_INDEX_ENTRY_SIZE = struct.calcsize(_INDEX_ENTRY_FMT)
_PREAD = getattr(os, "pread", None)
_ZIP_SEP_RE = re.compile(r"\.[zZ][iI][pP][/\\]")
_MAX_CACHED_OFFSETS = 8192

_INDEX_DIR_ENV = "TRAINNER_ZIP_INDEX_DIR"
_INDEX_FILE_PREFIX = "trainner_zip_idx_"
# Index files not opened for this long are deleted by the cleanup pass.
_INDEX_MAX_AGE_S = 30 * 24 * 3600
# Temporary files older than this are leftovers from a killed or failed build.
_TMP_MAX_AGE_S = 3600
# Opening an index refreshes its mtime at most this often, so that the cleanup
# pass only removes indexes that nobody has used recently.
_INDEX_TOUCH_INTERVAL_S = 24 * 3600
# The whole central directory is hashed into the cache key in chunks this big.
_KEY_CHUNK_BYTES = 1024 * 1024
_EOCD_SIGNATURE = b"PK\x05\x06"
_EOCD_SIZE = 22
_EOCD_MAX_COMMENT = 0xFFFF
_ZIP64_EOCD_SIGNATURE = b"PK\x06\x06"
_ZIP64_EOCD_SIZE = 56
_ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
_ZIP64_LOCATOR_SIZE = 20

# Image formats that may appear in dataset zips. Compressed entries with these
# extensions raise an error; other compressed entries are skipped with a warning.
_MEDIA_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".jpe",
    ".jfif",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".tga",
    ".avif",
    ".jxl",
    ".exr",
    ".gif",
    ".hdr",
    ".pfm",
    ".pbm",
    ".pgm",
    ".ppm",
    ".pnm",
    ".heic",
    ".heif",
    ".jp2",
    ".j2k",
    ".qoi",
    ".svg",
    ".v",  # libvips native format, from scripts/convert_to_vips.py
    ".vips",  # the same format under its other name
    ".apng",
    ".mpo",
    ".hif",
)
# libvips' native format, read from a file only
_VIPS_EXTS = (".v", ".vips")

# Tokens that name the HR/LR role of a wrapper folder rather than its content,
# e.g. ``hr/`` or ``train_LR/``. Folder names are split into tokens on ``-``,
# ``_``, ``.`` and spaces; ``high_res`` and ``ground truth`` are joined back.
_ROLE_TOKENS = frozenset(
    {
        "hr",
        "lr",
        "gt",
        "lq",
        "hq",
        "highres",
        "lowres",
        "input",
        "inputs",
        "target",
        "targets",
        "groundtruth",
    }
)
# Role tokens that are also ordinary words; before content they are likely part
# of the name (``target_practice``), so they only count as a role after it.
_WORD_ROLE_TOKENS = frozenset({"input", "inputs", "target", "targets", "groundtruth"})
# Degradation names that may follow an LR role, as in ``LR_bicubic/`` or
# DIV2K's ``LR_unknown/``, ``LR_mild/``, ``LR_difficult/`` and ``LR_wild/``.
# They are only ignored right after a role or scale token, so ``nearest_town/``
# keeps ``nearest`` as content, and they never mark a role on their own.
_ROLE_QUALIFIER_TOKENS = frozenset(
    {
        "bicubic",
        "bilinear",
        "lanczos",
        "nearest",
        "downsampled",
        "downscaled",
        "unknown",
        "mild",
        "difficult",
        "wild",
    }
)
# x1 to x16 or 1x to 16x, so codec names like x264 are content
_SCALE_TOKEN_RE = re.compile(r"x(?:[1-9]|1[0-6])|(?:[1-9]|1[0-6])x")
_ROLE_SEP_RE = re.compile(r"[-_. ]+")


def _strip_trailing_sep(path: str) -> str:
    stripped = path.rstrip("/\\")
    return stripped or path


def is_zip_archive(path: str) -> bool:
    """Return True if ``path`` points to an existing ``.zip`` file on disk.

    Trailing path separators (``hr.zip/``) are ignored.
    """
    path = _strip_trailing_sep(path)
    return path.lower().endswith(".zip") and osp.isfile(path)


def make_zip_path(zip_path: str, member: str) -> str:
    """Build a virtual path ``<zip_path>/<member>`` for a member inside a ZIP.

    Using ``/`` ensures ``os.path.basename`` always returns the member filename
    cleanly on both POSIX and Windows.
    """
    return f"{_strip_trailing_sep(zip_path)}/{member.lstrip('/')}"


def split_zip_path(virtual_path: str) -> tuple[str, str] | None:
    """Split ``<zip_path>/<member>`` into ``(zip_path, member)``, or ``None``.

    Avoids calling ``.lower()`` on the whole path so Unicode case-folding that
    changes string length cannot shift slice indices, and skips matches where
    the ``.zip`` prefix is an actual directory on disk. Archives that already
    have an open handle are recognized without touching the filesystem.
    """
    for match in _ZIP_SEP_RE.finditer(virtual_path):
        zip_path = virtual_path[: match.start() + 4]
        member = virtual_path[match.end() :].replace("\\", "/")
        if not member:
            continue
        if zip_path in _RAW_PATH_HANDLES:
            return zip_path, member
        if osp.isdir(zip_path):
            continue
        return zip_path, member
    return None


def is_image_name(name: str) -> bool:
    """Return True if ``name`` has an image file extension."""
    return name.lower().endswith(_MEDIA_EXTS)


def wrapper_prefixes(names: Iterable[str]) -> list[str]:
    """Return the wrapper folders shared by every member, outermost first.

    For members that all live under ``ds/hr/`` this returns
    ``['ds/', 'ds/hr/']``. Non-image files at the archive root (``readme.txt``,
    ``Thumbs.db``) do not prevent a wrapper from being detected.
    """
    content = [n for n in names if "/" in n or is_image_name(n)]
    if not content:
        return []
    # compare whole folder names, so hr/ and hr2/ share no wrapper
    folders = [n.split("/")[:-1] for n in content]
    common: list[str] = []
    for parts in zip(*folders, strict=False):
        if any(p != parts[0] for p in parts):
            break
        common.append(parts[0])
    return ["/".join(common[: i + 1]) + "/" for i in range(len(common))]


def _folder_tokens(name: str) -> list[str]:
    """Split a folder name into lowercase tokens, joining split role names."""
    tokens = [t for t in _ROLE_SEP_RE.split(name.lower()) if t]
    joined: list[str] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] + tokens[i + 1] in _ROLE_TOKENS:
            joined.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            joined.append(tokens[i])
            i += 1
    return joined


def _is_scale_token(token: str) -> bool:
    return _SCALE_TOKEN_RE.fullmatch(token) is not None


def _is_role_or_scale_token(token: str) -> bool:
    return token in _ROLE_TOKENS or _is_scale_token(token)


def _is_role_like_token(token: str) -> bool:
    return _is_role_or_scale_token(token) or token in _ROLE_QUALIFIER_TOKENS


def _content_mask(tokens: list[str]) -> list[bool]:
    """Mark the tokens that name content rather than a role.

    Role and scale tokens are not content, and neither are resampling tokens
    that follow one and are followed only by role, scale or resampling tokens
    (``LR_bicubic``, ``LR_x4_bicubic``, ``LR_bicubic_x4``). ``nearest_town``
    keeps ``nearest`` and ``hr_wild_animals`` keeps ``wild`` as content.
    """
    mask: list[bool] = []
    after_role = False
    for i, t in enumerate(tokens):
        if _is_role_or_scale_token(t):
            after_role = True
            mask.append(False)
        elif (
            after_role
            and t in _ROLE_QUALIFIER_TOKENS
            and all(_is_role_like_token(u) for u in tokens[i + 1 :])
        ):
            mask.append(False)
        else:
            after_role = False
            mask.append(True)
    return mask


def _content_tokens(tokens: list[str]) -> list[str]:
    """Return the tokens that name content rather than a role."""
    return [
        t
        for t, is_content in zip(tokens, _content_mask(tokens), strict=True)
        if is_content
    ]


def _word_role_leads_content(tokens: list[str]) -> bool:
    """Return True if a role that is also an ordinary word comes before content.

    ``target_practice`` and ``input_method`` qualify, as ``target`` and
    ``input`` there are likely part of the name. Abbreviated roles such as
    ``hr_frames`` and ``lr_frames``, and suffixed roles such as ``frames_lr``
    and ``set_target``, do not.
    """
    mask = _content_mask(tokens)
    return any(
        t in _WORD_ROLE_TOKENS and any(mask[i + 1 :]) for i, t in enumerate(tokens)
    )


def _scale_factors(tokens: list[str]) -> set[int]:
    return {int(t.strip("x")) for t in tokens if _is_scale_token(t)}


def is_role_folder(name: str) -> bool:
    """Return True if folder ``name`` contains an HR/LR role or scale token.

    ``hr``, ``LR``, ``x4``, ``low_res``, ``train_HR`` and ``set_hr`` qualify;
    ``movie_x264`` and ``scene1`` do not.
    """
    return any(_is_role_or_scale_token(t) for t in _folder_tokens(name))


def _role_folders_match(a: str, b: str) -> bool:
    """Return True if folders ``a`` and ``b`` name the same content.

    They match when their tokens are equal, or when they differ only in role,
    scale and resampling tokens and at least one has a real role token. If both
    have a scale token, the scales must be equal. ``train_HR``/``train_LR``,
    ``HR``/``LR_bicubic``, ``hr``/``x4`` and ``frames``/``frames_lr`` match;
    ``movieA_x264``/``movieB_x264``, ``take-3x``/``take-2x``, ``frames``/``frames_x4``
    ``take_x1_hr``/``take_x2_lr`` and ``practice``/``target_practice`` do not.
    A folder without role or scale tokens does not match one where a word-like
    role comes before the content (``practice`` vs ``target_practice``), but
    abbreviated roles may come first (``frames`` vs ``lr_frames``).
    """
    ta, tb = _folder_tokens(a), _folder_tokens(b)
    if ta == tb:
        return True
    ca, cb = _content_tokens(ta), _content_tokens(tb)
    if ca != cb:
        return False
    if not any(t in _ROLE_TOKENS for t in ta + tb):
        return False
    # practice/ does not match target_practice/, but frames/ matches lr_frames/
    if (len(ca) == len(ta) and _word_role_leads_content(tb)) or (
        len(cb) == len(tb) and _word_role_leads_content(ta)
    ):
        return False
    sa, sb = _scale_factors(ta), _scale_factors(tb)
    return not (sa and sb and sa != sb)


def _is_extra_role_folder(longer: list[str], i: int) -> bool:
    """Return True if folder ``longer[i]`` may be stripped from one side only.

    It must contain a role token (``hr``, ``set_hr``) or consist of role, scale
    and resampling tokens only (``x4``); ``take-3x`` does not qualify. If it
    also names content (``set_hr``), that content must match a folder next to
    it, unless it is the only folder, and no word-like role (``target``,
    ``input``) may come before the content: ``ds/ds_hr/``, ``set_hr/`` and
    ``hr_set/`` qualify, ``ep01_lr/ep02_lr/`` and ``target_practice/`` do not.
    """
    tokens = _folder_tokens(longer[i])
    content = _content_tokens(tokens)
    if not any(t in _ROLE_TOKENS for t in tokens) and (
        content or not is_role_folder(longer[i])
    ):
        return False
    if not content:
        return True
    # set_hr/ and hr_set/ may be stripped, target_practice/ names content
    if _word_role_leads_content(tokens):
        return False
    if len(longer) == 1:
        return True
    neighbours = longer[max(i - 1, 0) : i] + longer[i + 1 : i + 2]
    return any(_content_tokens(_folder_tokens(n)) == content for n in neighbours)


def _same_depth_wrappers_match(a: list[str], b: list[str]) -> bool:
    diffs = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    return len(diffs) <= 1 and all(_role_folders_match(x, y) for x, y in diffs)


def role_wrappers_match(prefix_a: str, prefix_b: str) -> bool:
    """Return True if wrapper folders ``prefix_a`` and ``prefix_b`` may be stripped.

    The two wrapper paths must be the same folder for folder, except that:

    - one folder at the same depth may differ in its HR/LR role tokens
      (``hr/`` vs ``lr/``, ``train_HR/`` vs ``train_LR/``, ``HR/`` vs
      ``LR_bicubic/``, ``frames/`` vs ``frames_lr/``; see
      :func:`_role_folders_match`), and
    - one side may have one extra folder that contains a role token or is a
      scale folder (``ds/hr/`` vs ``ds/``, ``set_hr/`` vs no wrapper, ``HR/`` vs
      ``LR/x4/``; see :func:`_is_extra_role_folder`).

    If both paths contain scale tokens, their scales must be equal.

    Anything else, such as ``ds1/hr/`` vs ``ds2/lr/``, ``scene1/`` vs ``scene2/``
    or ``movieA_x264/`` vs ``movieB_x264/``, may name different content and is
    never stripped.
    """
    a = [p for p in prefix_a.split("/") if p]
    b = [p for p in prefix_b.split("/") if p]
    # scale tokens are compared across folders too, so HR_x2/ vs LR/x4/ fails
    scales_a = set().union(*(_scale_factors(_folder_tokens(p)) for p in a))
    scales_b = set().union(*(_scale_factors(_folder_tokens(p)) for p in b))
    if scales_a and scales_b and scales_a != scales_b:
        return False
    if len(a) == len(b):
        return _same_depth_wrappers_match(a, b)
    if abs(len(a) - len(b)) != 1:
        return False
    longer, shorter = (a, b) if len(a) > len(b) else (b, a)
    return any(
        _is_extra_role_folder(longer, i)
        and _same_depth_wrappers_match(longer[:i] + longer[i + 1 :], shorter)
        for i in range(len(longer))
    )


def _vips_in_zip_error(zip_path: str, member: str) -> ValueError:
    return ValueError(
        f"Zip archive '{zip_path}' contains '{member}', a file in libvips' .v "
        "format. That format can only be read from a folder, not from inside a "
        "zip. Keep a .v dataset in folders, where each crop reads only its own "
        "pixels, or zip the original images instead."
    )


def _compressed_error(zip_path: str, member: str, compress_type: int) -> ValueError:
    return ValueError(
        f"Zip archive '{zip_path}' contains compressed entry '{member}' "
        f"(compress_type={compress_type}). Only uncompressed "
        f"(Store / level 0, e.g. 'zip -0' or '7z a -tzip -mx=0') zip "
        f"archives are supported for direct dataset reading."
    )


def _encode_index_bytes(zip_path: str) -> bytes:
    records: list[tuple[bytes, int, int, int]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if name.startswith("__MACOSX/") or posixpath.basename(name).startswith("."):
                continue
            compress_type = info.compress_type & 0xFF
            records.append(
                (
                    name.encode("utf-8"),
                    info.header_offset,
                    info.file_size,
                    compress_type,
                )
            )

    records.sort(key=lambda r: r[0])
    count = len(records)
    names_size = sum(len(r[0]) for r in records)
    total_size = _INDEX_HEADER_SIZE + count * _INDEX_ENTRY_SIZE + names_size
    buf = bytearray(total_size)
    struct.pack_into(_INDEX_HEADER_FMT, buf, 0, _INDEX_MAGIC, count)

    table_pos = _INDEX_HEADER_SIZE
    names_start = _INDEX_HEADER_SIZE + count * _INDEX_ENTRY_SIZE
    name_pos = names_start
    for name_bytes, header_offset, file_size, compress_type in records:
        end_offset = name_pos - names_start + len(name_bytes)
        size_and_type = (file_size << 8) | compress_type
        struct.pack_into(
            _INDEX_ENTRY_FMT, buf, table_pos, end_offset, header_offset, size_and_type
        )
        buf[name_pos : name_pos + len(name_bytes)] = name_bytes
        table_pos += _INDEX_ENTRY_SIZE
        name_pos += len(name_bytes)

    return bytes(buf)


def _index_count(buf: mmap.mmap | bytes) -> int | None:
    """Return the entry count of a well-formed index buffer, or None if corrupt."""
    size = len(buf)
    if size < _INDEX_HEADER_SIZE:
        return None
    magic, count = struct.unpack_from(_INDEX_HEADER_FMT, buf, 0)
    if magic != _INDEX_MAGIC:
        return None
    names_offset = _INDEX_HEADER_SIZE + count * _INDEX_ENTRY_SIZE
    if names_offset > size:
        return None
    names_size = (
        struct.unpack_from("<Q", buf, names_offset - _INDEX_ENTRY_SIZE)[0]
        if count
        else 0
    )
    if names_offset + names_size != size:
        return None
    return count


class _ZipIndex:
    """Immutable view over a sorted index buffer (``mmap`` or in-memory bytes)."""

    __slots__ = ("buf", "count", "mm", "names_offset")

    def __init__(self, buf: mmap.mmap | bytes, count: int) -> None:
        self.buf = buf
        self.mm = buf if isinstance(buf, mmap.mmap) else None
        self.count = count
        self.names_offset = _INDEX_HEADER_SIZE + count * _INDEX_ENTRY_SIZE

    def entry_at(self, idx: int) -> tuple[bytes, int, int, int]:
        pos = _INDEX_HEADER_SIZE + idx * _INDEX_ENTRY_SIZE
        name_end, header_offset, size_and_type = struct.unpack_from(
            _INDEX_ENTRY_FMT, self.buf, pos
        )
        if idx == 0:
            name_start = 0
        else:
            prev_pos = pos - _INDEX_ENTRY_SIZE
            name_start = struct.unpack_from("<Q", self.buf, prev_pos)[0]
        name_bytes = self.buf[
            self.names_offset + name_start : self.names_offset + name_end
        ]
        file_size = size_and_type >> 8
        compress_type = size_and_type & 0xFF
        return name_bytes, header_offset, file_size, compress_type

    def find(self, target: bytes) -> tuple[int, int, int] | None:
        lo = 0
        hi = self.count
        while lo < hi:
            mid = (lo + hi) // 2
            name_bytes, header_offset, file_size, compress_type = self.entry_at(mid)
            if name_bytes == target:
                return header_offset, file_size, compress_type
            if name_bytes < target:
                lo = mid + 1
            else:
                hi = mid
        return None


def _unicode_path_extra(extra: bytes) -> str | None:
    pos = 0
    while pos + 4 <= len(extra):
        field_id, field_len = struct.unpack_from("<HH", extra, pos)
        data = extra[pos + 4 : pos + 4 + field_len]
        if field_id == _UNICODE_PATH_EXTRA_ID and len(data) > 5 and data[0] == 1:
            try:
                return data[5:].decode("utf-8")
            except UnicodeDecodeError:
                return None
        pos += 4 + field_len
    return None


def _check_local_header(
    read_at: Callable[[int, int], bytes],
    header_offset: int,
    name_bytes: bytes,
    file_size: int,
    compress_type: int,
) -> int | None:
    """Return the member's data offset if its local file header agrees with the
    index entry (name, method and size), or None if it does not.

    The common case costs a single read of the header plus the expected name.
    """
    try:
        head = read_at(header_offset, _LFH_SIZE + len(name_bytes))
    except OSError:
        return None
    if len(head) < _LFH_SIZE or head[:4] != _LFH_SIGNATURE:
        return None
    flags, method = struct.unpack_from("<HH", head, 6)
    comp_size = struct.unpack_from("<I", head, 18)[0]
    name_len, extra_len = struct.unpack_from("<HH", head, 26)
    if (method & 0xFF) != compress_type:
        return None
    if (
        compress_type == zipfile.ZIP_STORED
        and not flags & _LFH_FLAG_DATA_DESCRIPTOR
        and comp_size not in (0xFFFFFFFF, file_size)
    ):
        return None
    if name_len != len(name_bytes) or head[_LFH_SIZE:] != name_bytes:
        # Legacy cp437 names, backslash separators and Unicode Path extra
        # fields make the raw header name differ from the normalized index name.
        try:
            raw = read_at(header_offset + _LFH_SIZE, name_len + extra_len)
        except OSError:
            return None
        expected = name_bytes.decode("utf-8")
        encoding = "utf-8" if flags & _LFH_FLAG_UTF8 else "cp437"
        decoded = raw[:name_len].decode(encoding, errors="replace").replace("\\", "/")
        if decoded != expected:
            unicode_name = _unicode_path_extra(raw[name_len:])
            if unicode_name is None or unicode_name.replace("\\", "/") != expected:
                return None
    return header_offset + _LFH_SIZE + name_len + extra_len


def _spot_check_index(index: _ZipIndex, read_at: Callable[[int, int], bytes]) -> bool:
    """Check a few entries of a cached index against the archive's local headers."""
    if index.count == 0:
        return True
    for idx in sorted({0, index.count // 2, index.count - 1}):
        name_bytes, header_offset, file_size, compress_type = index.entry_at(idx)
        if (
            _check_local_header(
                read_at, header_offset, name_bytes, file_size, compress_type
            )
            is None
        ):
            return False
    return True


def zip_index_cache_dir() -> str:
    """Return the per-user directory that holds shared ZIP index files.

    ``%LOCALAPPDATA%\\traiNNer-redux\\zip_index`` on Windows and
    ``$XDG_CACHE_HOME/traiNNer-redux/zip_index`` (default ``~/.cache``)
    elsewhere. ``TRAINNER_ZIP_INDEX_DIR`` overrides it.
    """
    override = os.environ.get(_INDEX_DIR_ENV)
    if override:
        return override
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or osp.join(
            osp.expanduser("~"), "AppData", "Local"
        )
    else:
        base = os.environ.get("XDG_CACHE_HOME", "")
        if not osp.isabs(base):
            base = osp.join(osp.expanduser("~"), ".cache")
    return osp.join(base, "traiNNer-redux", "zip_index")


_DIR_LOCK = threading.Lock()
_PREPARED_DIRS: set[str] = set()
_WARNED_DIRS: set[str] = set()


def _warn_no_cache(cache_dir: str, exc: BaseException) -> None:
    with _DIR_LOCK:
        if cache_dir in _WARNED_DIRS:
            return
        _WARNED_DIRS.add(cache_dir)
    _LOGGER.warning(
        "Cannot write ZIP index cache directory '%s' (%s). Each process will "
        "build its own in-memory ZIP index, which costs startup time and memory "
        "for every DataLoader worker. Set %s to a writable directory to fix this.",
        cache_dir,
        exc,
        _INDEX_DIR_ENV,
    )


def cleanup_zip_index_cache(cache_dir: str | None = None) -> None:
    """Delete index files unused for ``_INDEX_MAX_AGE_S`` and stale temp files.

    Files that are still in use (Windows refuses to delete mapped files) are
    skipped silently.
    """
    if cache_dir is None:
        cache_dir = zip_index_cache_dir()
    now = time.time()
    try:
        entries = list(os.scandir(cache_dir))
    except OSError:
        return
    for entry in entries:
        name = entry.name
        if not name.startswith(_INDEX_FILE_PREFIX):
            continue
        if name.endswith(".tmp"):
            max_age = _TMP_MAX_AGE_S
        elif name.endswith(".bin"):
            max_age = _INDEX_MAX_AGE_S
        else:
            continue
        try:
            if now - entry.stat().st_mtime > max_age:
                os.unlink(entry.path)
        except OSError:
            pass


def _prepare_cache_dir() -> str | None:
    """Create the cache directory and run the cleanup pass once per process."""
    cache_dir = zip_index_cache_dir()
    if cache_dir in _PREPARED_DIRS:
        return cache_dir
    try:
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
    except OSError as exc:
        _warn_no_cache(cache_dir, exc)
        return None
    cleanup_zip_index_cache(cache_dir)
    with _DIR_LOCK:
        _PREPARED_DIRS.add(cache_dir)
    return cache_dir


def _central_directory_start(zf: IO[bytes], file_size: int) -> int | None:
    """Return the file offset where the central directory starts, or None.

    The offset is found from the end of central directory record (and its
    ZIP64 counterpart) the same way ``zipfile`` locates it, so data prepended
    to the archive does not matter.
    """
    tail_len = min(file_size, _EOCD_SIZE + _EOCD_MAX_COMMENT)
    zf.seek(file_size - tail_len)
    tail = zf.read(tail_len)
    pos = tail.rfind(_EOCD_SIGNATURE)
    if pos < 0 or pos + _EOCD_SIZE > len(tail):
        return None
    eocd_pos = file_size - tail_len + pos
    cd_size = struct.unpack_from("<I", tail, pos + 12)[0]
    record_pos = eocd_pos
    locator_pos = eocd_pos - _ZIP64_LOCATOR_SIZE
    zip64_pos = locator_pos - _ZIP64_EOCD_SIZE
    if zip64_pos >= 0:
        zf.seek(zip64_pos)
        head = zf.read(_ZIP64_EOCD_SIZE + _ZIP64_LOCATOR_SIZE)
        if (
            len(head) == _ZIP64_EOCD_SIZE + _ZIP64_LOCATOR_SIZE
            and head[:4] == _ZIP64_EOCD_SIGNATURE
            and head[_ZIP64_EOCD_SIZE : _ZIP64_EOCD_SIZE + 4]
            == _ZIP64_LOCATOR_SIGNATURE
        ):
            cd_size = struct.unpack_from("<Q", head, 40)[0]
            record_pos = zip64_pos
    start = record_pos - cd_size
    return start if start >= 0 else None


def _index_file_names(zip_path: str, zf: IO[bytes]) -> tuple[str, str]:
    """Return ``(file_name, per_archive_prefix)`` for the index of ``zip_path``.

    The key covers the archive's real path, size, mtime and a hash of its whole
    central directory (through the end of the file), so any rename, resize or
    move of a member yields a new key, even when the archive was rewritten in
    place with the same size and timestamp. Hashing takes about 10 ms for a
    200k-member archive. The prefix depends on the path only, so older indexes
    of the same archive can be found and removed.
    """
    real_path = osp.realpath(zip_path)
    st = os.fstat(zf.fileno())
    key = hashlib.sha256(f"{st.st_size}|{st.st_mtime_ns}|".encode())
    cd_start = _central_directory_start(zf, st.st_size)
    if cd_start is None:
        # not a readable zip; building the index will report the error
        cd_start = max(0, st.st_size - _EOCD_SIZE - _EOCD_MAX_COMMENT)
    zf.seek(cd_start)
    while chunk := zf.read(_KEY_CHUNK_BYTES):
        key.update(chunk)
    path_digest = hashlib.sha256(os.fsencode(real_path)).hexdigest()[:16]
    prefix = f"{_INDEX_FILE_PREFIX}{path_digest}_"
    return f"{prefix}{key.hexdigest()[:24]}.bin", prefix


def zip_index_path(zip_path: str) -> str:
    """Return the path of the shared index file used for ``zip_path``."""
    zip_path = _strip_trailing_sep(zip_path)
    with open(zip_path, "rb") as zf:
        name, _ = _index_file_names(zip_path, zf)
    return osp.join(zip_index_cache_dir(), name)


def _map_index_file(idx_path: str) -> mmap.mmap | None:
    """Map a valid index file; None if it is missing, unreadable or corrupt."""
    try:
        with open(idx_path, "rb") as f:
            mtime = os.fstat(f.fileno()).st_mtime
            # mmap raises ValueError for empty files
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return None
    try:
        valid = _index_count(mm) is not None
    except struct.error:
        valid = False
    if not valid:
        mm.close()
        return None
    if time.time() - mtime > _INDEX_TOUCH_INTERVAL_S:
        try:
            os.utime(idx_path)
        except OSError:
            pass
    return mm


def _same_bytes(mm: mmap.mmap, data: bytes) -> bool:
    if len(mm) != len(data):
        return False
    with memoryview(mm) as view, memoryview(data) as expected:
        return view == expected


def _publish_index(cache_dir: str, idx_path: str, data: bytes) -> mmap.mmap | None:
    """Write ``data`` to ``idx_path`` and map it, or return None.

    If another process already published the index (on Windows ``os.replace``
    then fails because that process has the file mapped), the existing file is
    used when its contents match ``data``. The temporary file is always removed.
    """
    tmp_path = f"{idx_path}.{os.getpid()}.{threading.get_ident()}.tmp"
    replaced = False
    try:
        with open(tmp_path, "wb") as fout:
            fout.write(data)
        try:
            os.replace(tmp_path, idx_path)
            replaced = True
        except OSError:
            pass
    except OSError as exc:
        _warn_no_cache(cache_dir, exc)
    finally:
        if not replaced:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    mm = None
    for attempt in range(3):
        # opening can briefly fail on Windows while another process replaces it
        mm = _map_index_file(idx_path)
        if mm is not None or not osp.exists(idx_path):
            break
        time.sleep(0.01 * (attempt + 1))
    if mm is not None and not _same_bytes(mm, data):
        mm.close()
        return None
    return mm


def _remove_other_versions(cache_dir: str, prefix: str, keep_name: str) -> None:
    """Delete indexes of earlier versions of the same archive, if not in use."""
    try:
        names = os.listdir(cache_dir)
    except OSError:
        return
    for name in names:
        if name.startswith(prefix) and name.endswith(".bin") and name != keep_name:
            try:
                os.unlink(osp.join(cache_dir, name))
            except OSError:
                pass


def _load_index(zip_path: str, force_rebuild: bool = False) -> tuple[_ZipIndex, bool]:
    """Return ``(index, built_here)`` for ``zip_path``.

    Uses the shared index file when it is valid and agrees with the archive;
    otherwise builds the index and publishes it for other processes.
    ``built_here`` is True when the index was built from the archive by this
    call (or is byte-identical to such a build).
    """
    with io.FileIO(zip_path, "rb") as zf:

        def read_at(offset: int, size: int) -> bytes:
            zf.seek(offset)
            return zf.read(size)

        cache_dir = _prepare_cache_dir()
        idx_name, prefix = _index_file_names(zip_path, zf)
        idx_path = osp.join(cache_dir, idx_name) if cache_dir is not None else None

        if idx_path is not None and not force_rebuild:
            mm = _map_index_file(idx_path)
            if mm is not None:
                index = _ZipIndex(mm, _index_count(mm) or 0)
                if _spot_check_index(index, read_at):
                    return index, False
                mm.close()
                _LOGGER.info(
                    "Cached ZIP index for '%s' does not match the archive; rebuilding.",
                    zip_path,
                )

    data = _encode_index_bytes(zip_path)
    count = _index_count(data) or 0
    if cache_dir is not None and idx_path is not None:
        mm = _publish_index(cache_dir, idx_path, data)
        if mm is not None:
            _remove_other_versions(cache_dir, prefix, idx_name)
            return _ZipIndex(mm, count), True
    return _ZipIndex(data, count), True


class _ZipArchiveHandle:
    """Per-process cached handle and mmap'd sorted index for a Store ZIP."""

    __slots__ = (
        "_fd",
        "_file",
        "_index",
        "_index_lock",
        "_lock",
        "_offsets",
        "_retired",
        "_trusted",
        "_warned_skipped",
        "zip_path",
    )

    def __init__(self, zip_path: str) -> None:
        self.zip_path = zip_path
        self._fd: int | None = None
        self._file: IO[bytes] | None = None
        self._offsets: dict[str, int] = {}
        self._lock = threading.Lock()
        self._index_lock = threading.Lock()
        self._retired: list[mmap.mmap] = []
        self._warned_skipped = False
        # True when the index was built from this archive by this process; then
        # local-header name/size mismatches are not treated as a stale index.
        self._index, self._trusted = _load_index(zip_path)

    @property
    def uses_shared_index(self) -> bool:
        """Return True if the index is the shared ``mmap``ed cache file."""
        return self._index.mm is not None

    @property
    def built_from_archive(self) -> bool:
        """Return True if this process built (or verified) the index from the archive."""
        return self._trusted

    def _rebuild_index(self, stale: _ZipIndex) -> bool:
        """Replace a stale cached index; return False if it was already fresh."""
        with self._index_lock:
            if self._index is not stale:
                return True
            if self._trusted:
                return False
            _LOGGER.warning(
                "ZIP index for '%s' does not match the archive: the cached index "
                "file is corrupt, or the archive's local file headers disagree "
                "with its central directory. Rebuilding the index from the "
                "central directory.",
                self.zip_path,
            )
            stale_copy: bytes | None = None
            if stale.mm is not None:
                # Keep a copy, so the handle still has a readable index if the
                # rebuild fails; later reads then try the rebuild again.
                stale_copy = stale.mm[:]
                # Release our mapping first: Windows cannot replace a file that
                # this process still has mapped, and the stale file would stay
                # on disk. Threads still reading the stale index get ValueError
                # and retry once this rebuild is done (see _is_retired).
                try:
                    stale.mm.close()
                except BufferError:
                    self._retired.append(stale.mm)
            try:
                try:
                    index, _ = _load_index(self.zip_path, force_rebuild=True)
                except OSError as exc:
                    data = _encode_index_bytes(self.zip_path)
                    index = _ZipIndex(data, _index_count(data) or 0)
                    _LOGGER.warning(
                        "Could not rebuild the shared ZIP index for '%s' (%s); "
                        "using an in-memory index instead.",
                        self.zip_path,
                        exc,
                    )
            except BaseException:
                # also on KeyboardInterrupt, so _index never stays on the
                # closed mapping
                if stale_copy is not None:
                    self._index = _ZipIndex(stale_copy, stale.count)
                raise
            self._offsets = {}
            self._index = index
            self._trusted = True
            return True

    def _is_retired(self, index: _ZipIndex) -> bool:
        """Return True if ``index`` was replaced, waiting for a rebuild in progress."""
        with self._index_lock:
            return self._index is not index

    def list_members(self, suffix: str | tuple[str, ...] | None = None) -> list[str]:
        while True:
            index = self._index
            try:
                return self._list_members(index, suffix)
            except ValueError:
                # the index was closed by a concurrent rebuild
                if index.mm is None or not self._is_retired(index):
                    raise

    def _list_members(
        self, index: _ZipIndex, suffix: str | tuple[str, ...] | None
    ) -> list[str]:
        if isinstance(suffix, str):
            suffix = (suffix,)
        lower_suffix = tuple(s.lower() for s in suffix) if suffix is not None else None

        members: list[str] = []
        skipped: list[str] = []
        stored_count = 0
        for idx in range(index.count):
            name_bytes, _header_offset, _file_size, compress_type = index.entry_at(idx)
            name = name_bytes.decode("utf-8")
            lower_name = name.lower()
            if lower_name.endswith(_VIPS_EXTS) and (
                lower_suffix is None or lower_name.endswith(lower_suffix)
            ):
                raise _vips_in_zip_error(self.zip_path, name)

            if lower_suffix is not None:
                if not lower_name.endswith(lower_suffix):
                    continue
                if compress_type != zipfile.ZIP_STORED:
                    raise _compressed_error(self.zip_path, name, compress_type)
                stored_count += 1
                members.append(name)
            else:
                if compress_type != zipfile.ZIP_STORED:
                    if lower_name.endswith(_MEDIA_EXTS):
                        raise _compressed_error(self.zip_path, name, compress_type)
                    skipped.append(name)
                    continue
                stored_count += 1
                members.append(name)

        # With a suffix, a compressed match has already raised, so no matches
        # just means an empty listing. Without one, every entry was compressed.
        if lower_suffix is None and index.count > 0 and stored_count == 0:
            first_bytes, _, _, first_ctype = index.entry_at(0)
            raise _compressed_error(
                self.zip_path, first_bytes.decode("utf-8"), first_ctype
            )
        if skipped and not self._warned_skipped:
            self._warned_skipped = True
            _LOGGER.warning(
                "Skipping %d compressed non-image file(s) in '%s': %s",
                len(skipped),
                self.zip_path,
                ", ".join(skipped[:5]) + (", ..." if len(skipped) > 5 else ""),
            )
        return members

    def _ensure_open(self) -> None:
        if self._fd is not None or self._file is not None:
            return
        with self._lock:
            if self._fd is not None or self._file is not None:
                return
            if _PREAD is not None:
                self._fd = os.open(self.zip_path, os.O_RDONLY)
            else:
                self._file = io.FileIO(self.zip_path, "rb")

    @property
    def is_open(self) -> bool:
        """Return True if an OS payload file handle is currently open."""
        return self._fd is not None or self._file is not None

    def _pread(self, offset: int, size: int) -> bytes:
        self._ensure_open()
        if _PREAD is not None:
            assert self._fd is not None
            return _PREAD(self._fd, size, offset)
        assert self._file is not None
        with self._lock:
            self._file.seek(offset)
            return self._file.read(size)

    def _pread_exact(self, offset: int, size: int) -> bytes:
        buf = self._pread(offset, size)
        if len(buf) != size:
            raise OSError(
                f"Short read from '{self.zip_path}' at offset {offset}: "
                f"expected {size} bytes, got {len(buf)}."
            )
        return buf

    def _resolve_data_offset(
        self,
        member: str,
        header_offset: int,
        file_size: int,
        compress_type: int,
        trusted: bool,
    ) -> int | None:
        """Return the data offset of ``member``, or None if the index is stale."""
        offsets = self._offsets
        data_offset = offsets.get(member)
        if data_offset is not None:
            return data_offset
        data_offset = _check_local_header(
            self._pread, header_offset, member.encode("utf-8"), file_size, compress_type
        )
        if data_offset is None:
            if not trusted:
                return None
            # The index was built from this archive, so a name or size mismatch
            # is the archive's own quirk; trust the central directory.
            lfh = self._pread_exact(header_offset, _LFH_SIZE)
            if lfh[:4] != _LFH_SIGNATURE:
                raise OSError(
                    f"Invalid ZIP local file header in '{self.zip_path}' for '{member}'."
                )
            name_len, extra_len = struct.unpack("<HH", lfh[26:30])
            data_offset = header_offset + _LFH_SIZE + name_len + extra_len
        if len(offsets) >= _MAX_CACHED_OFFSETS:
            offsets.clear()
        offsets[member] = data_offset
        return data_offset

    def read_member(self, member: str, limit: int | None = None) -> bytes:
        """Read ``member``, or only its first ``limit`` bytes."""
        target = member.encode("utf-8")
        while True:
            index = self._index
            trusted = self._trusted
            try:
                entry = index.find(target)
            except ValueError:
                # the index was closed by a concurrent rebuild
                if index.mm is not None and self._is_retired(index):
                    continue
                raise
            if entry is None:
                # The cache key covers the whole central directory, so the index
                # lists exactly the archive's members; no rebuild is needed.
                raise KeyError(f"Member '{member}' not found in '{self.zip_path}'.")
            header_offset, file_size, compress_type = entry
            if compress_type != zipfile.ZIP_STORED:
                raise _compressed_error(self.zip_path, member, compress_type)
            data_offset = self._resolve_data_offset(
                member, header_offset, file_size, compress_type, trusted
            )
            if data_offset is None:
                if self._rebuild_index(index):
                    continue
                raise OSError(
                    f"ZIP index for '{self.zip_path}' does not match the archive "
                    f"at member '{member}'."
                )
            if limit is not None:
                file_size = min(file_size, limit)
            if file_size == 0:
                return b""
            return self._pread_exact(data_offset, file_size)

    def close(self) -> None:
        self.close_payload()
        for mm in [self._index.mm, *self._retired]:
            if mm is not None:
                try:
                    mm.close()
                except (OSError, BufferError):
                    pass
        self._retired.clear()

    def close_payload(self) -> None:
        """Close the payload file handle. The next read opens it again."""
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None


_CACHE_LOCK = threading.Lock()
_HANDLE_CACHE: dict[tuple[int, str], _ZipArchiveHandle] = {}
# Per-archive locks, so that indexes of different archives (HR and LR) can be
# built in parallel while each archive is still only indexed once per process.
_BUILD_LOCKS: dict[tuple[int, str], threading.Lock] = {}
# Fast path keyed by the path string exactly as datasets pass it.
_RAW_PATH_HANDLES: dict[str, tuple[int, _ZipArchiveHandle]] = {}


def close_zip_handles() -> None:
    """Close and forget every cached handle of this process.

    Shared index files are kept for later runs.
    """
    with _CACHE_LOCK:
        for handle in _HANDLE_CACHE.values():
            handle.close()
        _HANDLE_CACHE.clear()
        _BUILD_LOCKS.clear()
        _RAW_PATH_HANDLES.clear()


atexit.register(close_zip_handles)


def close_zip_payloads() -> None:
    """Close the payload file handles of this process's cached archives, keeping
    their indexes. Reads open them again."""
    pid = os.getpid()
    with _CACHE_LOCK:
        for (owner, _), handle in _HANDLE_CACHE.items():
            if owner == pid:
                handle.close_payload()


def has_cached_or_existing_zip(zip_path: str) -> bool:
    """Fast check for whether ``zip_path`` is an open cached zip or a file on disk."""
    if zip_path in _RAW_PATH_HANDLES:
        return True
    key = (os.getpid(), osp.normpath(osp.abspath(zip_path)))
    if key in _HANDLE_CACHE:
        return True
    return osp.isfile(zip_path)


def get_zip_handle(zip_path: str) -> _ZipArchiveHandle:
    """Return a per-process cached ``_ZipArchiveHandle`` for ``zip_path``."""
    pid = os.getpid()
    raw = _RAW_PATH_HANDLES.get(zip_path)
    if raw is not None and raw[0] == pid:
        return raw[1]
    norm_path = _strip_trailing_sep(zip_path)
    key = (pid, osp.normpath(osp.abspath(norm_path)))
    handle = _HANDLE_CACHE.get(key)
    if handle is None:
        with _CACHE_LOCK:
            build_lock = _BUILD_LOCKS.setdefault(key, threading.Lock())
        with build_lock:
            handle = _HANDLE_CACHE.get(key)
            if handle is None:
                handle = _ZipArchiveHandle(norm_path)
                with _CACHE_LOCK:
                    _HANDLE_CACHE[key] = handle
    _RAW_PATH_HANDLES[zip_path] = (pid, handle)
    return handle


def list_zip_members(
    zip_path: str, suffix: str | tuple[str, ...] | None = None
) -> list[str]:
    """Return sorted relative member paths inside a Store ZIP archive."""
    return get_zip_handle(zip_path).list_members(suffix=suffix)


def read_zip_member(zip_path: str, member: str, limit: int | None = None) -> bytes:
    """Read raw bytes of ``member`` from the Store ZIP at ``zip_path``, or only
    its first ``limit`` bytes."""
    return get_zip_handle(zip_path).read_member(member, limit)


def read_zip_bytes(virtual_path: str) -> bytes:
    """Read raw bytes for a virtual path ``<zip_path>/<member>``."""
    split = split_zip_path(virtual_path)
    if split is None:
        raise ValueError(f"Not a valid zip virtual path: {virtual_path}")
    return read_zip_member(*split)
