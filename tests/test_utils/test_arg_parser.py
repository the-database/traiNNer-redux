import importlib.util
import os
from pathlib import Path

import pytest
from traiNNer.utils.options import build_arg_parser, ignored_train_only_flags

TRAIN_ONLY_FLAGS = ("--auto_resume", "--resume", "--watch", "--start-iter")


@pytest.mark.parametrize("flag", TRAIN_ONLY_FLAGS)
def test_test_parser_hides_train_only_flags(flag: str) -> None:
    assert flag not in build_arg_parser(is_train=False).format_help()


@pytest.mark.parametrize("flag", TRAIN_ONLY_FLAGS)
def test_train_parser_keeps_train_only_flags(flag: str) -> None:
    assert flag in build_arg_parser(is_train=True).format_help()


def test_test_parser_keeps_train_flag_defaults() -> None:
    # parse_options reads these for every caller, so the test parser must
    # still provide the same values the train parser gives by default.
    test_args = vars(build_arg_parser(is_train=False).parse_args(["-opt", "x.yml"]))
    train_args = vars(build_arg_parser(is_train=True).parse_args(["-opt", "x.yml"]))
    for key in ("auto_resume", "resume", "watch", "start_iter"):
        assert test_args[key] == train_args[key]


def test_train_parser_parses_train_only_flags() -> None:
    args = build_arg_parser(is_train=True).parse_args(
        ["-opt", "x.yml", "--auto_resume", "--watch", "--start-iter", "5000"]
    )
    assert args.auto_resume
    assert args.watch
    assert args.start_iter == 5000


def test_test_parser_accepts_and_reports_train_only_flags() -> None:
    # Commands copied from a training command keep working; parse_options warns
    # that these flags are ignored.
    args = build_arg_parser(is_train=False).parse_args(
        ["-opt", "x.yml", "--auto_resume", "--resume", "3", "--watch"]
    )
    assert ignored_train_only_flags(args) == ["--auto_resume", "--resume", "--watch"]


def test_no_warning_without_train_only_flags() -> None:
    args = build_arg_parser(is_train=False).parse_args(["-opt", "x.yml"])
    assert ignored_train_only_flags(args) == []


def test_generate_charts_paths_do_not_depend_on_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("pandas")
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "generate_charts", repo / "scripts" / "benchmarking" / "generate_charts.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert os.path.samefile(
        module.RESOURCES_DIR, repo / "docs" / "source" / "resources"
    )
