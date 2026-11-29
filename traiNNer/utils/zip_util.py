"""Direct, zero-decompression reader for Store (level 0) ZIP dataset archives.

Supports reading images directly from uncompressed (``ZIP_STORED``) ZIP archives
without extracting them to disk and without per-read CRC32 or decompression CPU
overhead. On POSIX systems this uses ``os.pread`` against a per-process cached
file descriptor; on Windows it uses a per-process cached binary file handle.

The central-directory index is serialized once into a compact, sorted binary
file in the system temp directory and ``mmap``ed across processes so DataLoader
workers start up immediately with minimal per-worker memory overhead.
"""

from __future__ import annotations

import atexit
import hashlib
import mmap
import os
import posixpath
import re
import struct
import tempfile
import threading
import zipfile
from os import path as osp
from typing import IO

_LFH_SIGNATURE = b"PK\x03\x04"
_LFH_SIZE = 30
_INDEX_MAGIC = b"TRZIDX01"
_INDEX_HEADER_FMT = "<8sQ"
_INDEX_HEADER_SIZE = struct.calcsize(_INDEX_HEADER_FMT)
_INDEX_ENTRY_FMT = "<QQQ"
_INDEX_ENTRY_SIZE = struct.calcsize(_INDEX_ENTRY_FMT)
_PREAD = getattr(os, "pread", None)
_ZIP_SEP_RE = re.compile(r"\.[zZ][iI][pP][/\\]")
_MAX_CACHED_OFFSETS = 8192

# Extensions expected to be readable image/video payloads inside dataset zips.
_MEDIA_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".tga",
    ".avif",
    ".jxl",
)


def is_zip_archive(path: str) -> bool:
    """Return True if ``path`` points to an existing ``.zip`` file on disk."""
    return path.lower().endswith(".zip") and osp.isfile(path)


def make_zip_path(zip_path: str, member: str) -> str:
    """Build a virtual path ``<zip_path>/<member>`` for a member inside a ZIP.

    Using ``/`` ensures ``os.path.basename`` always returns the member filename
    cleanly on both POSIX and Windows.
    """
    return f"{zip_path}/{member.lstrip('/')}"


def split_zip_path(virtual_path: str) -> tuple[str, str] | None:
    """Split ``<zip_path>/<member>`` into ``(zip_path, member)``, or ``None``.

    Avoids calling ``.lower()`` on the whole path so Unicode case-folding that
    changes string length cannot shift slice indices, and skips matches where
    the ``.zip`` prefix is an actual directory on disk.
    """
    for match in _ZIP_SEP_RE.finditer(virtual_path):
        zip_path = virtual_path[: match.start() + 4]
        member = virtual_path[match.end() :].replace("\\", "/")
        if not member:
            continue
        if osp.isdir(zip_path):
            continue
        return zip_path, member
    return None


def common_root_prefix(names: list[str]) -> str | None:
    """Return ``'<root>/'`` if every relative path shares a single top-level folder."""
    if not names:
        return None
    first = names[0]
    slash = first.find("/")
    if slash <= 0:
        return None
    prefix = first[: slash + 1]
    if all(name.startswith(prefix) for name in names[1:]):
        return prefix
    return None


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


_CREATED_INDEX_LOCK = threading.Lock()
_CREATED_INDEX_FILES: set[str] = set()


def _index_cache_path(zip_path: str) -> str:
    real_path = osp.realpath(zip_path)
    st = os.stat(real_path)
    key = f"{real_path}|{st.st_size}|{st.st_mtime_ns}".encode()
    digest = hashlib.sha256(key).hexdigest()[:24]
    return osp.join(tempfile.gettempdir(), f"trainner_zip_idx_{digest}.bin")


class _ZipArchiveHandle:
    """Per-process cached handle and mmap'd sorted index for a Store ZIP."""

    __slots__ = (
        "_buf",
        "_count",
        "_fd",
        "_file",
        "_idx_file",
        "_idx_mmap",
        "_lock",
        "_names_offset",
        "_offsets",
        "zip_path",
    )

    def __init__(self, zip_path: str) -> None:
        self.zip_path = zip_path
        self._fd: int | None = None
        self._file: IO[bytes] | None = None
        self._idx_file: IO[bytes] | None = None
        self._idx_mmap: mmap.mmap | None = None
        self._buf: mmap.mmap | bytes
        self._offsets: dict[str, int] = {}
        self._lock = threading.Lock()

        loaded = self._open_or_build_mmap_index(zip_path)
        if loaded is None:
            self._buf = _encode_index_bytes(zip_path)
        else:
            self._idx_file, self._idx_mmap = loaded
            self._buf = self._idx_mmap

        magic, count = struct.unpack_from(_INDEX_HEADER_FMT, self._buf, 0)
        if magic != _INDEX_MAGIC:
            raise OSError(f"Corrupt ZIP index buffer for '{zip_path}'.")
        self._count: int = count
        self._names_offset = _INDEX_HEADER_SIZE + count * _INDEX_ENTRY_SIZE

    def _open_or_build_mmap_index(
        self, zip_path: str
    ) -> tuple[IO[bytes], mmap.mmap] | None:
        try:
            idx_path = _index_cache_path(zip_path)
            if not osp.isfile(idx_path):
                data = _encode_index_bytes(zip_path)
                tmp_path = f"{idx_path}.{os.getpid()}.{threading.get_ident()}.tmp"
                with open(tmp_path, "wb") as fout:
                    fout.write(data)
                os.replace(tmp_path, idx_path)
                with _CREATED_INDEX_LOCK:
                    _CREATED_INDEX_FILES.add(idx_path)

            f = open(idx_path, "rb")
            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except Exception:
                f.close()
                raise
            if len(mm) < _INDEX_HEADER_SIZE or mm[:8] != _INDEX_MAGIC:
                mm.close()
                f.close()
                return None
            return f, mm
        except OSError:
            return None

    def _entry_at(self, idx: int) -> tuple[bytes, int, int, int]:
        pos = _INDEX_HEADER_SIZE + idx * _INDEX_ENTRY_SIZE
        name_end, header_offset, size_and_type = struct.unpack_from(
            _INDEX_ENTRY_FMT, self._buf, pos
        )
        if idx == 0:
            name_start = 0
        else:
            prev_pos = pos - _INDEX_ENTRY_SIZE
            name_start = struct.unpack_from("<Q", self._buf, prev_pos)[0]
        name_bytes = self._buf[
            self._names_offset + name_start : self._names_offset + name_end
        ]
        file_size = size_and_type >> 8
        compress_type = size_and_type & 0xFF
        return name_bytes, header_offset, file_size, compress_type

    def list_members(self, suffix: str | tuple[str, ...] | None = None) -> list[str]:
        if isinstance(suffix, str):
            suffix = (suffix,)
        lower_suffix = tuple(s.lower() for s in suffix) if suffix is not None else None

        members: list[str] = []
        stored_count = 0
        for idx in range(self._count):
            name_bytes, _header_offset, _file_size, compress_type = self._entry_at(idx)
            name = name_bytes.decode("utf-8")
            lower_name = name.lower()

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
                    continue
                stored_count += 1
                members.append(name)

        if self._count > 0 and stored_count == 0:
            first_bytes, _, _, first_ctype = self._entry_at(0)
            raise _compressed_error(
                self.zip_path, first_bytes.decode("utf-8"), first_ctype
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
                self._file = open(self.zip_path, "rb")

    @property
    def is_open(self) -> bool:
        """Return True if an OS payload file handle is currently open."""
        return self._fd is not None or self._file is not None

    def _pread_exact(self, offset: int, size: int) -> bytes:
        self._ensure_open()
        if _PREAD is not None:
            assert self._fd is not None
            buf: bytes = _PREAD(self._fd, size, offset)
            if len(buf) != size:
                raise OSError(
                    f"Short read from '{self.zip_path}' at offset {offset}: "
                    f"expected {size} bytes, got {len(buf)}."
                )
            return buf
        assert self._file is not None
        with self._lock:
            self._file.seek(offset)
            buf = self._file.read(size)
        if len(buf) != size:
            raise OSError(
                f"Short read from '{self.zip_path}' at offset {offset}: "
                f"expected {size} bytes, got {len(buf)}."
            )
        return buf

    def _resolve_data_offset(self, member: str, header_offset: int) -> int:
        data_offset = self._offsets.get(member)
        if data_offset is not None:
            return data_offset
        lfh = self._pread_exact(header_offset, _LFH_SIZE)
        if lfh[:4] != _LFH_SIGNATURE:
            raise OSError(
                f"Invalid ZIP local file header in '{self.zip_path}' for '{member}'."
            )
        name_len, extra_len = struct.unpack("<HH", lfh[26:30])
        data_offset = header_offset + _LFH_SIZE + name_len + extra_len
        if len(self._offsets) >= _MAX_CACHED_OFFSETS:
            self._offsets.clear()
        self._offsets[member] = data_offset
        return data_offset

    def _find_member(self, member: str) -> tuple[int, int, int] | None:
        target = member.encode("utf-8")
        lo = 0
        hi = self._count
        while lo < hi:
            mid = (lo + hi) // 2
            name_bytes, header_offset, file_size, compress_type = self._entry_at(mid)
            if name_bytes == target:
                return header_offset, file_size, compress_type
            if name_bytes < target:
                lo = mid + 1
            else:
                hi = mid
        return None

    def read_member(self, member: str) -> bytes:
        entry = self._find_member(member)
        if entry is None:
            raise KeyError(f"Member '{member}' not found in '{self.zip_path}'.")
        header_offset, file_size, compress_type = entry
        if compress_type != zipfile.ZIP_STORED:
            raise _compressed_error(self.zip_path, member, compress_type)
        if file_size == 0:
            return b""
        data_offset = self._resolve_data_offset(member, header_offset)
        return self._pread_exact(data_offset, file_size)

    def close(self) -> None:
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
        if self._idx_mmap is not None:
            try:
                self._idx_mmap.close()
            except OSError:
                pass
            self._idx_mmap = None
        if self._idx_file is not None:
            try:
                self._idx_file.close()
            except OSError:
                pass
            self._idx_file = None


_CACHE_LOCK = threading.Lock()
_HANDLE_CACHE: dict[tuple[int, str], _ZipArchiveHandle] = {}


def _close_all_handles() -> None:
    with _CACHE_LOCK:
        for handle in _HANDLE_CACHE.values():
            handle.close()
        _HANDLE_CACHE.clear()
    with _CREATED_INDEX_LOCK:
        for idx_path in list(_CREATED_INDEX_FILES):
            try:
                os.unlink(idx_path)
            except OSError:
                pass
        _CREATED_INDEX_FILES.clear()


atexit.register(_close_all_handles)


def has_cached_or_existing_zip(zip_path: str) -> bool:
    """Fast check for whether ``zip_path`` is an open cached zip or a file on disk."""
    key = (os.getpid(), osp.normpath(osp.abspath(zip_path)))
    if key in _HANDLE_CACHE:
        return True
    return osp.isfile(zip_path)


def get_zip_handle(zip_path: str) -> _ZipArchiveHandle:
    """Return a per-process cached ``_ZipArchiveHandle`` for ``zip_path``."""
    key = (os.getpid(), osp.normpath(osp.abspath(zip_path)))
    handle = _HANDLE_CACHE.get(key)
    if handle is not None:
        return handle
    with _CACHE_LOCK:
        handle = _HANDLE_CACHE.get(key)
        if handle is None:
            handle = _ZipArchiveHandle(zip_path)
            _HANDLE_CACHE[key] = handle
        return handle


def list_zip_members(
    zip_path: str, suffix: str | tuple[str, ...] | None = None
) -> list[str]:
    """Return sorted relative member paths inside a Store ZIP archive."""
    return get_zip_handle(zip_path).list_members(suffix=suffix)


def read_zip_bytes(virtual_path: str) -> bytes:
    """Read raw bytes for a virtual path ``<zip_path>/<member>``."""
    split = split_zip_path(virtual_path)
    if split is None:
        raise ValueError(f"Not a valid zip virtual path: {virtual_path}")
    zip_path, member = split
    return get_zip_handle(zip_path).read_member(member)
