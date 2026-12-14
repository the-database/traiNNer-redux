import shutil
from os import path as osp
from typing import Any

import lmdb  # type: ignore
from tqdm import tqdm

MAX_KEY_BYTES = 511


def make_lmdb_from_files(
    data_path: str,
    lmdb_path: str,
    img_path_list: list[str],
    keys: list[str],
    batch: int = 5000,
) -> None:
    """Make an LMDB that stores each image file's bytes unchanged.

    Nothing is decoded or re-encoded, so any format libvips reads from memory
    works, and training decodes the same pixels it would read from the folder.
    Keys are UTF-8. ``meta_info.txt`` (UTF-8) lists each image as
    ``<key><original extension> (h,w,c) raw``, the sizes training checks.
    """
    assert len(img_path_list) == len(keys), (
        "img_path_list and keys should have the same length, "
        f"but got {len(img_path_list)} and {len(keys)}"
    )
    if not lmdb_path.lower().endswith(".lmdb"):
        raise ValueError("lmdb_path must end with '.lmdb'.")
    if osp.exists(lmdb_path):
        raise FileExistsError(f"{lmdb_path} already exists.")

    # LMDB's key size limit
    too_long = [key for key in keys if len(key.encode("utf-8")) > MAX_KEY_BYTES]
    if too_long:
        raise ValueError(
            f"{len(too_long)} keys are longer than LMDB's {MAX_KEY_BYTES} bytes, "
            f"shorten their paths: {too_long[0]}"
        )

    paths = [osp.join(data_path, path) for path in img_path_list]
    # Each value fills whole pages; on Windows the file is the full map size
    # from the start, so keep the estimate tight.
    page = 4096
    map_size = sum((osp.getsize(p) // page + 2) * page for p in paths) + 64 * 2**20

    print(f"Create lmdb for {data_path}, save to {lmdb_path}...")
    print(f"Total images: {len(paths)}")
    env = None
    try:
        env = lmdb.open(lmdb_path, map_size=map_size)
        _write_files(env, lmdb_path, paths, img_path_list, keys, batch)
    except BaseException:
        # a partial LMDB would block the next run with "already exists"
        if env is not None:
            env.close()
        shutil.rmtree(lmdb_path, ignore_errors=True)
        raise
    env.close()
    print("Finish writing lmdb.")


def _write_files(
    env: Any,
    lmdb_path: str,
    paths: list[str],
    img_path_list: list[str],
    keys: list[str],
    batch: int,
) -> None:
    import pyvips

    txn = env.begin(write=True)
    try:
        with open(osp.join(lmdb_path, "meta_info.txt"), "w", encoding="utf-8") as meta:
            for idx, (path, rel, key) in enumerate(
                tqdm(zip(paths, img_path_list, keys, strict=True), total=len(paths))
            ):
                with open(path, "rb") as f:
                    data = f.read()
                # training decodes from memory, so check now that libvips can
                try:
                    header = pyvips.Image.new_from_buffer(data, "")
                except pyvips.Error as err:
                    raise ValueError(
                        f"libvips can't read {path} from memory, convert it to PNG "
                        f"first: {err}"
                    ) from err
                txn.put(key.encode("utf-8"), data)
                ext = osp.splitext(rel)[1]
                meta.write(
                    f"{key}{ext} ({header.height},{header.width},{header.bands}) raw\n"
                )
                if (idx + 1) % batch == 0:
                    txn.commit()
                    txn = env.begin(write=True)
    except BaseException:
        txn.abort()
        raise
    txn.commit()
