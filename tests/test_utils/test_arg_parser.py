import pytest
from traiNNer.utils.options import build_arg_parser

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
