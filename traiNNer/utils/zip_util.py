"""Direct, zero-decompression reader for Store (level 0) ZIP dataset archives.

Supports reading images directly from uncompressed (``ZIP_STORED``) ZIP archives
without extracting them to disk and without per-read CRC32 or decompression CPU
overhead. On POSIX systems this uses ``os.pread`` against a per-process cached
file descriptor; on Windows it uses a per-process cached binary file handle.
"""

from __future__ import annotations

import atexit
import os
import struct
import threading
import zipfile
from os import path as osp

_LFH_SIGNATURE = b"PK\x03\x04"
_LFH_SIZE = 30
_PREAD = getattr(os, "pread", None)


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

    Fast-paths normal disk paths with a single substring check.
    """
    lower = virtual_path.lower()
    idx = lower.find(".zip/")
    if idx == -1:
        idx = lower.find(".zip\\")
        if idx == -1:
            return None
    zip_path = virtual_path[: idx + 4]
    member = virtual_path[idx + 5 :].replace("\\", "/")
    if not member:
        return None
    return zip_path, member


class _ZipArchiveHandle:
    """Per-process cached handle and central-directory index for a Store ZIP."""

    __slots__ = ("_entries", "_fd", "_file", "_lock", "_offsets", "zip_path")

    def __init__(self, zip_path: str) -> None:
        self.zip_path = zip_path
        # member -> (header_offset, file_size)
        self._entries: dict[str, tuple[int, int]] = {}
        # member -> resolved payload data_offset (computed lazily on first read)
        self._offsets: dict[str, int] = {}
        self._lock = threading.Lock()

        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename.replace("\\", "/")
                if name.startswith("__MACOSX/") or osp.basename(name).startswith("."):
                    continue
                if info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError(
                        f"Zip archive '{zip_path}' contains compressed entry '{name}' "
                        f"(compress_type={info.compress_type}). Only uncompressed "
                        f"(Store / level 0, e.g. 'zip -0' or '7z a -tzip -mx=0') zip "
                        f"archives are supported for direct dataset reading."
                    )
                self._entries[name] = (info.header_offset, info.file_size)

        if _PREAD is not None:
            self._fd: int | None = os.open(zip_path, os.O_RDONLY)
            self._file = None
        else:
            self._fd = None
            self._file = open(zip_path, "rb")  # noqa: SIM115

    def list_members(self, suffix: str | tuple[str, ...] | None = None) -> list[str]:
        if suffix is None:
            return sorted(self._entries.keys())
        if isinstance(suffix, str):
            suffix = (suffix,)
        lower_suffix = tuple(s.lower() for s in suffix)
        return sorted(
            name for name in self._entries if name.lower().endswith(lower_suffix)
        )

    def _pread_exact(self, offset: int, size: int) -> bytes:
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
        self._offsets[member] = data_offset
        return data_offset

    def read_member(self, member: str) -> bytes:
        entry = self._entries.get(member)
        if entry is None:
            raise KeyError(f"Member '{member}' not found in '{self.zip_path}'.")
        header_offset, file_size = entry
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


_CACHE_LOCK = threading.Lock()
_HANDLE_CACHE: dict[tuple[int, str], _ZipArchiveHandle] = {}


def _close_all_handles() -> None:
    with _CACHE_LOCK:
        for handle in _HANDLE_CACHE.values():
            handle.close()
        _HANDLE_CACHE.clear()


atexit.register(_close_all_handles)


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
