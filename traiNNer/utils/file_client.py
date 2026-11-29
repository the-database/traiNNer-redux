# Modified from https://github.com/open-mmlab/mmcv/blob/master/mmcv/fileio/file_client.py
from abc import ABCMeta, abstractmethod
from collections.abc import Sequence
from types import MappingProxyType
from typing import Never

from traiNNer.utils.zip_util import read_zip_bytes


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
            import lmdb  # type: ignore
        except ImportError as err:
            raise ImportError("Please install lmdb to enable LmdbBackend.") from err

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
        for client, path in zip(client_keys, self.db_paths, strict=False):
            self._client[client] = lmdb.open(
                path, readonly=readonly, lock=lock, readahead=readahead, **kwargs
            )

    def get(self, filepath: str, client_key: str | None = None) -> bytes:
        """Get values according to the filepath from one lmdb named client_key.

        Args:
            filepath (str | obj:`Path`): Here, filepath is the lmdb key.
            client_key (str): Used for distinguishing different lmdb envs.
        """
        filepath = str(filepath)
        assert client_key in self._client, (
            f"client_key {client_key} is not in lmdb clients."
        )
        client = self._client[client_key]
        with client.begin(write=False) as txn:
            value_buf = txn.get(filepath.encode("ascii"))
        return value_buf

    def get_text(self, filepath: str) -> Never:
        raise NotImplementedError


class ZipStoreBackend(BaseStorageBackend):
    """Uncompressed (Store / level 0) ZIP archive storage backend.

    Reads entries directly by byte offset without extracting or decompressing.
    """

    def __init__(self, **kwargs) -> None:
        pass

    def get(self, filepath: str) -> bytes:
        return read_zip_bytes(str(filepath))

    def get_text(self, filepath: str) -> str:
        return read_zip_bytes(str(filepath)).decode("utf-8")


class FileClient:
    """A general file client to access files in different backend.

    The client loads a file or text in a specified backend from its path
    and return it as a binary file. it can also register other backend
    accessor with a given name and backend class.

    Attributes:
        backend (str): The storage backend type. Options are "disk", "lmdb", and "zip".
        client (:obj:`BaseStorageBackend`): The backend object.
    """

    _backends = MappingProxyType(
        {
            "disk": HardDiskBackend,
            "lmdb": LmdbBackend,
            "zip": ZipStoreBackend,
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

    def get(self, filepath: str, client_key: str = "default") -> bytes:
        # client_key is used only for lmdb, where different fileclients have
        # different lmdb environments.
        if self.backend == "lmdb":
            return self.client.get(filepath, client_key)  # type: ignore
        else:
            return self.client.get(filepath)

    def get_text(self, filepath: str) -> str:
        return self.client.get_text(filepath)
