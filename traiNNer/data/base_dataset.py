import shutil
from abc import abstractmethod
from os import path as osp
from typing import Any

from torch.utils import data

from traiNNer.utils.file_client import FileClient
from traiNNer.utils.img_util import vipsimread
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.registry import DATASET_REGISTRY
from traiNNer.utils.types import DataFeed


@DATASET_REGISTRY.register()
class BaseDataset(data.Dataset):
    def __init__(self, opt: DatasetOptions) -> None:
        super().__init__()
        self.opt = opt
        self.file_client: FileClient | None = None
        self.io_backend_opt: dict[str, Any] = dict(opt.io_backend)

    def get_file_client(self) -> FileClient:
        """The io_backend's file client, opened on first use in each worker."""
        if self.file_client is None:
            settings = dict(self.io_backend_opt)
            self.file_client = FileClient(settings.pop("type"), **settings)
        return self.file_client

    def strip_extension(self, path: str) -> str:
        """``path`` without its file extension. LMDB paths are ``<folder>/<key>``
        and keys have none, so a dot in a key (``a.v1``) stays."""
        if self.io_backend_opt["type"] == "lmdb":
            return path
        return osp.splitext(path)[0]

    def save_source_image(self, path: str, target: str) -> None:
        """Copy one of the dataset's images to target, a .png path.

        An LMDB key or zip member isn't a file to copy, so it is decoded and
        saved as PNG instead.
        """
        if osp.isfile(path):
            shutil.copy(path, target)
        else:
            vipsimread(path, self.get_file_client()).pngsave(target)

    def __getstate__(self) -> dict[str, Any]:
        # An open LMDB environment can't be pickled; spawned workers open their own.
        return {**vars(self), "file_client": None}

    @abstractmethod
    def __getitem__(self, index: int) -> DataFeed:
        pass

    @abstractmethod
    def __len__(self) -> int:
        pass

    @property
    @abstractmethod
    def label(self) -> str:
        pass
