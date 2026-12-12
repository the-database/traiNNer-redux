# Modified from https://github.com/open-mmlab/mmcv/blob/master/mmcv/fileio/file_client.py
import os
from abc import ABCMeta, abstractmethod
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any, Never


class BaseStorageBackend(metaclass=ABCMeta):
    """Abstract class of storage backends.

    All backends need to implement two apis: ``get()`` and ``get_text()``.
    ``get()`` reads the file as a byte stream and ``get_text()`` reads the file
    as texts.
    """

    @abstractmethod
    def get(self, filepath: str) -> bytes:
        pass

    @abstractmethod
    def get_text(self, filepath: str) -> str:
        pass


class HardDiskBackend(BaseStorageBackend):
    """Raw hard disks storage backend."""

    def get(self, filepath: str) -> bytes:
        filepath = str(filepath)
        with open(filepath, "rb") as f:
            value_buf = f.read()
        return value_buf

    def get_text(self, filepath: str) -> str:
        filepath = str(filepath)
        with open(filepath) as f:
            value_buf = f.read()
        return value_buf


# lmdb refuses to open one environment twice in a process, and datasets in the
# same process (train and val, or a folder listed twice) can share an LMDB.
# Keyed by process id too: an environment must not be used across a fork.
_LMDB_ENVS: dict[tuple[int, str], Any] = {}


def _open_lmdb(path: str, **kwargs: Any) -> Any:
    import lmdb  # type: ignore

    key = (os.getpid(), os.path.normcase(os.path.realpath(path)))
    env = _LMDB_ENVS.get(key)
    if env is None:
        env = _LMDB_ENVS[key] = lmdb.open(path, **kwargs)
    return env


class LmdbBackend(BaseStorageBackend):
    """Lmdb storage backend.

    Args:
        db_paths (str | list[str]): Lmdb database paths.
        client_keys (str | list[str]): Lmdb client keys. Default: 'default'.
        readonly (bool, optional): Lmdb environment parameter. If True,
            disallow any write operations. Default: True.
        lock (bool, optional): Lmdb environment parameter. If False, when
            concurrent access occurs, do not lock the database. Default: False.
        readahead (bool, optional): Lmdb environment parameter. If False,
            disable the OS filesystem readahead mechanism, which may improve
            random read performance when a database is larger than RAM.
            Default: False.

    Attributes:
        db_paths (list): Lmdb database path.
        _client (list): A list of several lmdb envs.
    """

    def __init__(
        self,
        db_paths: str | Sequence[str],
        client_keys: str | list[str] = "default",
        readonly: bool = True,
        lock: bool = False,
        readahead: bool = False,
        **kwargs,
    ) -> None:
        try:
            import lmdb  # type: ignore  # noqa: F401
        except ImportError as err:
            raise ImportError(
                "io_backend type lmdb needs the lmdb package: pip install -e .[lmdb]"
            ) from err

        if isinstance(client_keys, str):
            client_keys = [client_keys]

        if isinstance(db_paths, list):
            self.db_paths = [str(v) for v in db_paths]
        elif isinstance(db_paths, str):
            self.db_paths = [str(db_paths)]
        assert len(client_keys) == len(self.db_paths), (
            "client_keys and db_paths should have the same length, "
            f"but received {len(client_keys)} and {len(self.db_paths)}."
        )

        self._client = {}
        for client, path in zip(client_keys, self.db_paths, strict=True):
            if client not in self._client:
                self._client[client] = _open_lmdb(
                    path, readonly=readonly, lock=lock, readahead=readahead, **kwargs
                )

    def _resolve(self, filepath: str) -> tuple[str, str]:
        """Split ``<lmdb folder>/<key>`` into client key and LMDB key."""
        # longest first, so a folder inside another LMDB folder wins
        for client in sorted(self._client, key=len, reverse=True):
            prefix = f"{client}/"
            if filepath.startswith(prefix):
                return client, filepath[len(prefix) :]
        if "default" in self._client:
            return "default", filepath
        raise KeyError(
            f"{filepath} is not inside any of the LMDB folders {self.db_paths}."
        )

    def get(self, filepath: str, client_key: str | None = None) -> bytes:
        """Get values according to the filepath from one lmdb named client_key.

        Args:
            filepath (str | obj:`Path`): The lmdb key, or ``<lmdb folder>/<key>``
                when client_key is None.
            client_key (str | None): Used for distinguishing different lmdb envs.
                None finds the env from the folder at the start of filepath.
        """
        filepath = str(filepath)
        if client_key is None:
            client_key, filepath = self._resolve(filepath)
        assert client_key in self._client, (
            f"client_key {client_key} is not in lmdb clients."
        )
        client = self._client[client_key]
        with client.begin(write=False) as txn:
            value_buf = txn.get(filepath.encode("utf-8"))
        if value_buf is None:
            raise KeyError(f"Key {filepath} is not in LMDB {client_key}.")
        return value_buf

    def get_text(self, filepath: str) -> Never:
        raise NotImplementedError


class FileClient:
    """A general file client to access files in different backend.

    The client loads a file or text in a specified backend from its path
    and return it as a binary file. it can also register other backend
    accessor with a given name and backend class.

    Attributes:
        backend (str): The storage backend type. Options are "disk", and "lmdb".
        client (:obj:`BaseStorageBackend`): The backend object.
    """

    _backends = MappingProxyType(
        {
            "disk": HardDiskBackend,
            "lmdb": LmdbBackend,
        }
    )

    def __init__(self, backend: str = "disk", **kwargs) -> None:
        if backend not in self._backends:
            raise ValueError(
                f"Backend {backend} is not supported. Currently supported ones"
                f" are {list(self._backends.keys())}"
            )
        self.backend = backend
        self.client = self._backends[backend](**kwargs)

    def get(self, filepath: str, client_key: str | None = None) -> bytes:
        # client_key is used only for lmdb, where different fileclients have
        # different lmdb environments. None finds the environment from the
        # LMDB folder at the start of filepath.
        if self.backend == "lmdb":
            return self.client.get(filepath, client_key)  # type: ignore
        else:
            return self.client.get(filepath)

    def get_text(self, filepath: str) -> str:
        return self.client.get_text(filepath)
