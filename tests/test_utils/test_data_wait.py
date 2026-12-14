import importlib.util
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import pytest
import pyvips
from traiNNer.utils import config_lint
from traiNNer.utils import logger as logger_module
from traiNNer.utils.data_wait import (
    HEALTHY_PAUSED_WINDOWS,
    STARVED_WINDOWS,
    DataWaitMeter,
    LoaderSetup,
    StarvationWarning,
    describe_loader,
    disk_crop,
    hr_size_hint,
    starvation_message,
)
from traiNNer.utils.img_util import vipsimfrompath

ROOT = Path(__file__).resolve().parents[2]
CONVERT_SCRIPT = ROOT / "scripts/data_preparation/convert_to_vips.py"


def _load_convert_script() -> Any:
    spec = importlib.util.spec_from_file_location("convert_to_vips", CONVERT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_convert(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CONVERT_SCRIPT), *args, "--workers", "1"],
        capture_output=True,
        text=True,
        check=False,
    )


def _png(path: Path, width: int, height: int) -> Path:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    img: Any = pyvips.Image.new_from_array(arr)
    img.copy(interpretation="srgb").pngsave(str(path))
    return path


def test_meter_accumulates_until_taken() -> None:
    meter = DataWaitMeter()
    for _ in range(2):
        with meter:
            time.sleep(0.01)
    waited = meter.take()
    assert waited >= 0.02
    assert meter.take() == 0.0


def test_warning_needs_consecutive_starved_windows_and_fires_once() -> None:
    warning = StarvationWarning()
    # a healthy window resets the streak
    pattern = [0.5] * (STARVED_WINDOWS - 1) + [0.05] + [0.5] * (STARVED_WINDOWS - 1)
    assert not any(warning.update(s) for s in pattern)
    assert warning.update(0.5)
    assert not any(warning.update(0.9) for _ in range(10))


def test_paused_window_counts_when_starved_but_never_resets_the_streak() -> None:
    warning = StarvationWarning()
    # validation every other window: the refilled queue makes those read healthy
    assert not warning.update(0.5)
    assert not warning.update(0.05, paused=True)
    assert not warning.update(0.5)
    assert warning.update(0.4, paused=True)
    # an unpaused healthy window still resets
    warning = StarvationWarning()
    warning.update(0.5)
    warning.update(0.05)
    assert warning.streak == 0


def test_healthy_paused_windows_in_a_row_reset_the_streak() -> None:
    # val_freq == print_freq: every window is paused. Starved windows far apart,
    # with healthy ones between them, must not add up to a warning.
    warning = StarvationWarning()
    for _ in range(STARVED_WINDOWS + 2):
        assert not warning.update(0.3, paused=True)
        for _ in range(HEALTHY_PAUSED_WINDOWS):
            assert not warning.update(0.0, paused=True)
    # starved windows in a row still warn when every window is paused
    assert not any(warning.update(0.3, paused=True) for _ in range(STARVED_WINDOWS - 1))
    assert warning.update(0.3, paused=True)


def test_hr_size_hint_only_for_images_much_larger_than_the_crop(
    tmp_path: Path,
) -> None:
    big = [_png(tmp_path / f"big{i}.png", 1024, 768) for i in range(3)]
    small = [_png(tmp_path / f"small{i}.png", 256, 256) for i in range(3)]
    # paired datasets store dicts, OTF datasets plain paths
    paired = SimpleNamespace(paths=[{"gt_path": str(p)} for p in big])
    hint = describe_loader(paired, 128, 4, None).size_hint
    assert hint is not None
    assert "1024x768" in hint
    assert "128x128" in hint
    # the hint names a script that exists
    assert "scripts/data_preparation/tile_dataset.py" in hint
    assert (ROOT / "scripts/data_preparation/tile_dataset.py").is_file()
    assert hr_size_hint([str(p) for p in small], 128) is None
    # rectangular crops are (width, height)
    assert hr_size_hint([str(p) for p in big], (128, 96)) is not None
    # no paths, or paths that aren't files (lmdb keys): no hint, no error
    assert describe_loader(SimpleNamespace(paths=["x/y"]), 128, 4, 0).size_hint is None
    assert describe_loader(object(), 128, 4, 0).size_hint is None


def test_describe_loader_reads_video_datasets(tmp_path: Path) -> None:
    big = [str(_png(tmp_path / f"s_{i}.png", 1024, 768)) for i in range(3)]
    small = [str(_png(tmp_path / f"lr_{i}.png", 256, 192)) for i in range(3)]
    # PairedVideoDataset: (lr_paths, hr_path) per clip; the HR frame is sized
    paired = SimpleNamespace(clips=[(small, hr) for hr in big])
    hint = describe_loader(paired, 128, 4, None).size_hint
    assert hint is not None
    assert "1024x768" in hint
    # SingleVideoDataset: scene -> frame paths
    single = SimpleNamespace(frames={"s": big})
    assert describe_loader(single, 128, 4, None).size_hint is not None
    # converted frames are recognised as .v
    v_clips = []
    for i, hr in enumerate(big):
        img: Any = vipsimfrompath(hr)
        img.vipssave(str(tmp_path / f"s_{i}.v"))
        v_clips.append((small, str(tmp_path / f"s_{i}.v")))
    setup = describe_loader(SimpleNamespace(clips=v_clips), 128, 4, None)
    assert setup.vips
    assert setup.size_hint is None


def test_disk_crop_matches_what_each_dataset_reads() -> None:
    from traiNNer.data.paired_image_dataset import PairedImageDataset
    from traiNNer.data.realesrgan_dataset import RealESRGANDataset
    from traiNNer.data.realesrgan_paired_dataset import RealESRGANPairedDataset

    # instances without __init__: only the type matters
    paired = object.__new__(PairedImageDataset)
    assert disk_crop(paired, 128) == 128
    assert disk_crop(paired, (128, 96)) == (128, 96)
    assert disk_crop(paired, None) == 0
    assert disk_crop(object.__new__(RealESRGANDataset), 256) == 288
    assert disk_crop(object.__new__(RealESRGANPairedDataset), 256) == 288


def test_describe_loader_looks_inside_realesrgan_paired(tmp_path: Path) -> None:
    # RealESRGANPairedDataset keeps its paths in its inner PairedImageDataset
    big = [{"gt_path": str(_png(tmp_path / f"b{i}.png", 1024, 1024))} for i in range(3)]
    wrapper = SimpleNamespace(
        paired_dataset=SimpleNamespace(paths=big), otf_dataset=SimpleNamespace()
    )
    hint = describe_loader(wrapper, 128, 4, 256).size_hint
    assert hint is not None
    assert "1024x1024" in hint
    # once converted, it's recognised as .v and not told to convert again
    v_paths = []
    for i, entry in enumerate(big):
        img: Any = vipsimfrompath(entry["gt_path"])
        img.vipssave(str(tmp_path / f"b{i}.v"))
        v_paths.append({"gt_path": str(tmp_path / f"b{i}.v")})
    wrapper.paired_dataset.paths = v_paths
    assert describe_loader(wrapper, 128, 4, 256).vips


def test_describe_loader_sizes_only_the_decoded_images(tmp_path: Path) -> None:
    # .v files would pull the median toward their own size, so they're left out
    pngs = [_png(tmp_path / f"p{i}.png", 256, 256) for i in range(2)]
    paths = [{"gt_path": str(p)} for p in pngs]
    for i in range(3):
        img: Any = vipsimfrompath(str(_png(tmp_path / f"b{i}.png", 2048, 2048)))
        img.vipssave(str(tmp_path / f"b{i}.v"))
        paths.append({"gt_path": str(tmp_path / f"b{i}.v")})
    setup = describe_loader(SimpleNamespace(paths=paths), 128, 4, 0)
    assert not setup.vips
    assert setup.size_hint is None


def test_hr_size_hint_never_raises(tmp_path: Path) -> None:
    big = [str(_png(tmp_path / f"big{i}.png", 1024, 768)) for i in range(3)]
    # a crop of 0 (or a missing gt_size) gives no hint instead of ZeroDivisionError
    assert hr_size_hint(big, 0) is None
    assert hr_size_hint(big, (0, 64)) is None
    # an unreadable file drops only itself, not the whole hint
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a png")
    hint = hr_size_hint([*big, str(corrupt)], 128)
    assert hint is not None
    assert "1024x768" in hint
    assert hr_size_hint([str(corrupt)], 128) is None


def test_describe_loader_recognises_a_v_dataset(tmp_path: Path) -> None:
    paths = []
    for i in range(3):
        img: Any = vipsimfrompath(str(_png(tmp_path / f"{i}.png", 1024, 768)))
        img.vipssave(str(tmp_path / f"{i}.v"))
        paths.append({"gt_path": str(tmp_path / f"{i}.v")})
    setup = describe_loader(SimpleNamespace(paths=paths), 128, 4, 0)
    # a .v crop reads only its own pixels, so image size doesn't matter
    assert setup.vips
    assert setup.size_hint is None
    msg = starvation_message(0.5, setup)
    assert "convert_to_vips.py" not in msg
    assert "decoded_cache_mib" not in msg
    assert "num_worker_per_gpu (now 4)" in msg
    # without a worker count there is still something to try
    msg = starvation_message(0.5, LoaderSetup(workers=None, vips=True))
    assert msg.splitlines()[-1] == (
        "  - Raise datasets.train.num_worker_per_gpu if the CPU has free cores."
    )


def test_starvation_message_names_the_remedies() -> None:
    setup = LoaderSetup(
        workers=8, size_hint="The training images are big.", decoded_cache_mib=0
    )
    msg = starvation_message(0.42, setup)
    assert "42%" in msg
    assert "The training images are big." in msg
    assert "num_worker_per_gpu (now 8)" in msg
    assert "convert_to_vips.py" in msg
    assert "decoded_cache_mib keeps decoded images" in msg


def test_starvation_message_follows_the_cache_setting() -> None:
    # set already: say so instead of suggesting it
    msg = starvation_message(0.5, LoaderSetup(workers=8, decoded_cache_mib=1024))
    assert "decoded_cache_mib is 1024 MiB per worker" in msg
    assert "keeps decoded images" not in msg
    # a dataset without the cache (OTF, video): don't mention it
    msg = starvation_message(0.5, LoaderSetup(workers=8, decoded_cache_mib=None))
    assert "decoded_cache_mib" not in msg


def test_unreachable_milestones() -> None:
    sched = {"type": "MultiStepLR", "milestones": [100, 200, 300]}
    assert config_lint.unreachable_milestones(sched, 250) == [300]
    # a milestone exactly at the end is a deliberate constant-LR setup
    assert config_lint.unreachable_milestones(sched, 300) == []
    assert config_lint.unreachable_milestones({"type": "CosineAnnealing"}, 10) == []
    assert config_lint.unreachable_milestones(None, 10) == []


def test_worker_lint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config_lint, "usable_cpus", lambda: 8)
    opt: Any = SimpleNamespace(
        train=SimpleNamespace(scheduler=None),
        datasets={"train": SimpleNamespace(num_worker_per_gpu=6)},
        num_gpu=2,
        dist=False,
        world_size=1,
    )
    # DataParallel on 2 GPUs: 12 workers on 8 cores
    warnings = config_lint.lint_training_config(opt, 1000)
    assert len(warnings) == 1
    assert "12 worker processes" in warnings[0]
    opt.num_gpu = 1
    assert config_lint.lint_training_config(opt, 1000) == []
    # DDP: torchrun's LOCAL_WORLD_SIZE counts only this node's ranks
    opt.dist, opt.world_size = True, 4
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert "12 worker processes" in config_lint.lint_training_config(opt, 1000)[0]
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert config_lint.lint_training_config(opt, 1000) == []


def test_usable_cpus_respects_affinity_and_cgroup_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(config_lint.os, "process_cpu_count", lambda: 16, raising=False)
    cpu_max = tmp_path / "cpu.max"
    monkeypatch.setattr(config_lint, "CGROUP_CPU_MAX", cpu_max)
    assert config_lint.usable_cpus() == 16  # no cgroup file
    cpu_max.write_text("max 100000\n")
    assert config_lint.usable_cpus() == 16
    cpu_max.write_text("250000 100000\n")  # docker run --cpus 2.5
    assert config_lint.usable_cpus() == 3
    cpu_max.write_text("250000 0\n")  # malformed: ignored
    assert config_lint.usable_cpus() == 16


def test_message_logger_reports_data_wait_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [0.0]
    monkeypatch.setattr(logger_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        logger_module.torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(logger_module.torch.cuda, "max_memory_allocated", lambda: 0)
    opt: Any = SimpleNamespace(
        name="t",
        logger=SimpleNamespace(print_freq=10, use_tb_logger=False),
        train=SimpleNamespace(total_iter=1000),
        datasets={"train": SimpleNamespace(num_worker_per_gpu=4)},
    )
    msg_logger = logger_module.MessageLogger(
        opt, 0, None, loader_setup=LoaderSetup(workers=4, size_hint="HINT")
    )
    msg_logger.logger = logging.getLogger("data_wait_test")
    caplog.set_level(logging.INFO, logger="data_wait_test")

    def log(it: int, waited: float) -> None:
        clock[0] += 10.0
        msg_logger(
            {
                "epoch": 0,
                "iter": it,
                "lrs": [1e-4],
                "samples_per_update": 8,
                "data_wait_s": waited,
            }
        )

    log(10, 9.0)  # warmup window: starved, but never counted
    for i in range(STARVED_WINDOWS):
        log(20 + 10 * i, 5.0)
    log(100, 5.0)
    assert "data wait: 50%" in caplog.text
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "HINT" in warnings[0].getMessage()


def test_message_logger_leaves_saves_and_validation_out_of_the_window(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [0.0]
    monkeypatch.setattr(logger_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        logger_module.torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(logger_module.torch.cuda, "max_memory_allocated", lambda: 0)
    opt: Any = SimpleNamespace(
        name="t",
        logger=SimpleNamespace(print_freq=10, use_tb_logger=False),
        train=SimpleNamespace(total_iter=1000),
        datasets={"train": SimpleNamespace(num_worker_per_gpu=4)},
    )
    msg_logger = logger_module.MessageLogger(opt, 0, None)
    msg_logger.logger = logging.getLogger("data_wait_pause_test")
    caplog.set_level(logging.INFO, logger="data_wait_pause_test")

    def log(it: int, waited: float, paused: float, save: float = 0.0) -> None:
        clock[0] += 10.0 + paused + save
        msg_logger(
            {
                "epoch": 0,
                "iter": it,
                "lrs": [1e-4],
                "samples_per_update": 8,
                "data_wait_s": waited,
                "paused_s": {"save": save, "validation": paused},
            }
        )

    log(10, 9.0, 0.0)  # warmup
    # validation after every window (val_freq == print_freq): 30 s of each 40 s
    # window is validation, and the 3 s wait is 30% of the 10 s of training
    for i in range(STARVED_WINDOWS):
        log(20 + 10 * i, 3.0, 30.0)
    assert "data wait: 30%" in caplog.text
    # and the rate counts the 10 iterations over those 10 s, not the 40 s window
    logged = [r.getMessage() for r in caplog.records if "it/s" in r.getMessage()]
    assert all("1.000 it/s" in m for m in logged[1:]), logged[1:]
    # each pause of a second or more is named; the usual quick save isn't
    assert all("[paused: validation 30.0 s]" in m for m in logged[1:]), logged[1:]
    assert "paused" not in logged[0]
    it = 10 + 10 * STARVED_WINDOWS
    log(it + 10, 0.0, 0.0, save=0.4)
    log(it + 20, 0.0, 0.0, save=8.4)
    log(it + 30, 0.0, 30.0, save=2.0)
    logged = [r.getMessage() for r in caplog.records if "it/s" in r.getMessage()]
    assert "paused" not in logged[-3]
    assert "[paused: save 8.4 s]" in logged[-2]
    assert "[paused: save 2.0 s, validation 30.0 s]" in logged[-1]
    assert all("1.000 it/s" in m for m in logged[-3:]), logged[-3:]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_convert_to_vips_keeps_pixels_and_layout(tmp_path: Path) -> None:
    src = tmp_path / "hr"
    (src / "sub").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("a.png", "sub/b.png"):
        arr = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
        img: Any = pyvips.Image.new_from_array(arr)
        img.copy(interpretation="srgb").pngsave(str(src / name))
    out = tmp_path / "hr_v"
    result = _run_convert(str(src), str(out))
    assert result.returncode == 0, result.stderr
    assert "2 converted, 0 failed" in result.stdout
    for name in ("a", "sub/b"):
        expected = vipsimfrompath(str(src / f"{name}.png")).numpy()
        actual = vipsimfrompath(str(out / f"{name}.v")).numpy()
        np.testing.assert_array_equal(actual, expected)
    # nothing but the converted images in the output, and no temp folder left
    assert sorted(
        p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
    ) == ["a.v", "sub/b.v"]
    assert not any(p.name.endswith(".converting") for p in tmp_path.iterdir())


def _write_png(path: Path) -> None:
    arr = np.zeros((8, 8, 3), dtype=np.uint8)
    img: Any = pyvips.Image.new_from_array(arr)
    img.copy(interpretation="srgb").pngsave(str(path))


def test_convert_to_vips_stops_on_duplicate_destinations(tmp_path: Path) -> None:
    src = tmp_path / "hr"
    (src / "sub").mkdir(parents=True)
    for name in ("a.png", "a.jpg", "b.png", "sub/c.png", "sub/c.webp"):
        img: Any = pyvips.Image.new_from_array(np.zeros((8, 8, 3), dtype=np.uint8))
        img.copy(interpretation="srgb").write_to_file(str(src / name))
    out = tmp_path / "hr_v"
    result = _run_convert(str(src), str(out))
    assert result.returncode != 0
    assert "a.jpg, a.png" in result.stderr
    assert "c.png, " in result.stderr
    assert "b.png" not in result.stderr
    # nothing is converted until the names are fixed
    assert not out.exists()


def test_convert_to_vips_skips_unreadable_files(tmp_path: Path) -> None:
    src = tmp_path / "hr"
    src.mkdir()
    _write_png(src / "good.png")
    (src / "corrupt.png").write_bytes(b"not a png")
    # macOS metadata file: training's scandir skips it, so the script does too
    (src / "._good.png").write_bytes(b"\x00\x05\x16\x07")
    out = tmp_path / "hr_v"
    result = _run_convert(str(src), str(out))
    assert result.returncode == 1
    assert "1 converted, 1 failed" in result.stdout
    assert "corrupt.png" in result.stdout
    assert "._good" not in result.stdout
    assert sorted(p.name for p in out.iterdir()) == ["good.v"]
    assert not any(p.name.endswith(".converting") for p in tmp_path.iterdir())


def test_convert_to_vips_rerun_points_to_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "hr"
    src.mkdir()
    _write_png(src / "a.png")
    out = tmp_path / "hr_v"
    assert _run_convert(str(src), str(out)).returncode == 0
    rerun = _run_convert(str(src), str(out))
    assert "Nothing to convert" in rerun.stdout
    assert "--overwrite" in rerun.stdout
    assert "1 converted" in _run_convert(str(src), str(out), "--overwrite").stdout


def test_convert_to_vips_clamps_workers_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _load_convert_script()
    monkeypatch.setattr(script.sys, "platform", "win32")
    assert script.clamp_workers(128) == 61
    assert script.clamp_workers(8) == 8
    assert script.clamp_workers(0) == 1
    monkeypatch.setattr(script.sys, "platform", "linux")
    assert script.clamp_workers(128) == 128


def test_convert_to_vips_errors_on_a_missing_input_folder(tmp_path: Path) -> None:
    result = _run_convert(str(tmp_path / "missing"), str(tmp_path / "out"))
    assert result.returncode != 0
    assert "Input folder not found" in result.stderr
    assert not (tmp_path / "out").exists()


def test_convert_to_vips_folds_case_on_windows_and_macos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _load_convert_script()
    for platform in ("win32", "darwin"):
        monkeypatch.setattr(script.sys, "platform", platform)
        assert script.destination_key(Path("x.v")) == script.destination_key(
            Path("X.v")
        )
    # on Windows itself normcase lowercases whatever sys.platform says, so give
    # the Linux leg Linux's normcase too
    monkeypatch.setattr(script.sys, "platform", "linux")
    monkeypatch.setattr(script.os.path, "normcase", os.fspath)
    assert script.destination_key(Path("x.v")) != script.destination_key(Path("X.v"))


def test_convert_to_vips_stops_once_when_the_pool_breaks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    script = _load_convert_script()
    src = tmp_path / "hr"
    src.mkdir()
    for name in ("a", "b", "c"):
        _write_png(src / f"{name}.png")

    class BrokenPool:
        """The first file is unreadable, then a worker dies and the rest fail with
        BrokenProcessPool."""

        submitted = 0

        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def submit(self, *_: object) -> Future[None]:
            future: Future[None] = Future()
            if BrokenPool.submitted == 0:
                future.set_exception(ValueError("a.png: not a known file format"))
            else:
                future.set_exception(BrokenProcessPool("terminated abruptly"))
            BrokenPool.submitted += 1
            return future

    monkeypatch.setattr(script, "ProcessPoolExecutor", BrokenPool)
    monkeypatch.setattr(
        script.sys, "argv", ["convert_to_vips.py", str(src), str(tmp_path / "out")]
    )
    with pytest.raises(SystemExit) as exc:
        script.main()
    assert "fewer --workers" in str(exc.value.code)
    out = capsys.readouterr().out
    # the file that failed before the pool broke is listed; the others aren't
    assert "could not be read" in out
    assert "a.png: not a known file format" in out
    assert "b.png" not in out
    assert "c.png" not in out
    assert not any(p.name.endswith(".converting") for p in tmp_path.iterdir())


def test_convert_to_vips_workers_do_not_import_torch(tmp_path: Path) -> None:
    # On Windows each worker is spawned and re-imports the script; torch there
    # costs ~1.8 GiB of commit memory per worker. Spawn one here the same way.
    # traiNNer.dataset_files is fine: it imports only the standard library.
    src = tmp_path / "a.png"
    _write_png(src)
    (tmp_path / "tmp").mkdir()
    driver = tmp_path / "driver.py"
    driver.write_text(
        f"""
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, {str(CONVERT_SCRIPT.parent)!r})
import convert_to_vips


def probe(src, dst, tmp_dir):
    convert_to_vips.convert(src, dst, tmp_dir)
    return [m for m in ("torch", "traiNNer.utils") if m in sys.modules]


if __name__ == "__main__":
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        args = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
        print("loaded:", pool.submit(probe, *args).result())
"""
    )
    result = subprocess.run(
        [
            sys.executable,
            str(driver),
            str(src),
            str(tmp_path / "a.v"),
            str(tmp_path / "tmp"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "loaded: []" in result.stdout
    assert (tmp_path / "a.v").is_file()


def test_convert_to_vips_parent_does_not_import_torch(tmp_path: Path) -> None:
    # importing torch made --help take ~9 s and the parent commit ~1.8 GiB
    src = tmp_path / "hr"
    src.mkdir()
    _write_png(src / "a.png")
    driver = tmp_path / "driver.py"
    driver.write_text(
        f"""
import runpy
import sys

script = {str(CONVERT_SCRIPT)!r}
for argv in (["--help"], [{str(src)!r}, {str(tmp_path / "out")!r}, "--workers", "1"]):
    sys.argv = [script, *argv]
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        assert not exc.code, exc.code
print("loaded:", [m for m in ("torch", "traiNNer.utils") if m in sys.modules])
"""
    )
    result = subprocess.run(
        [sys.executable, str(driver)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert "loaded: []" in result.stdout
    assert (tmp_path / "out" / "a.v").is_file()


def test_convert_script_counts_cpus_like_config_lint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # the script keeps its own copy so it doesn't import torch
    script = _load_convert_script()
    cpu_max = tmp_path / "cpu.max"
    monkeypatch.setattr(script, "CGROUP_CPU_MAX", cpu_max)
    monkeypatch.setattr(config_lint, "CGROUP_CPU_MAX", cpu_max)
    for contents in (None, "max 100000\n", "250000 100000\n", "250000 0\n"):
        if contents is not None:
            cpu_max.write_text(contents)
        assert script.usable_cpus() == config_lint.usable_cpus()
    if hasattr(os, "process_cpu_count"):
        monkeypatch.delattr(os, "process_cpu_count")
        assert script.usable_cpus() == config_lint.usable_cpus()


def _icc_tagged_png(path: Path) -> Path:
    arr = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    img: Any = pyvips.Image.new_from_array(arr).copy(interpretation="srgb")
    img.icc_transform("p3").pngsave(str(path))  # embeds the P3 profile
    return path


@pytest.mark.parametrize(
    ("vips_format", "bands"),
    [("uchar", 3), ("uchar", 4), ("ushort", 3), ("short", 1), ("float", 3), ("int", 1)],
)
def test_convert_script_loads_images_like_training(
    tmp_path: Path, vips_format: str, bands: int
) -> None:
    # the script keeps its own copy of vipsimfrompath so its workers don't import
    # torch; it must give the same pixels as training's
    script = _load_convert_script()
    arr = np.random.default_rng(0).integers(0, 200, (8, 8, bands)).astype(np.float32)
    img: Any = pyvips.Image.new_from_array(arr).cast(vips_format)
    img = img.copy(interpretation="srgb" if bands >= 3 else "b-w")
    paths = [
        tmp_path / f"{vips_format}_{bands}.tif",
        _icc_tagged_png(tmp_path / "p3.png"),
    ]
    img.tiffsave(str(paths[0]))
    for path in paths:
        expected: Any = vipsimfrompath(str(path))
        actual: Any = script.vipsimfrompath(str(path))
        assert (actual.format, actual.bands, actual.interpretation) == (
            expected.format,
            expected.bands,
            expected.interpretation,
        )
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
