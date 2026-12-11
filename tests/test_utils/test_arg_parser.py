import pytest
from traiNNer.utils.options import build_arg_parser

TRAIN_ONLY_FLAGS = ("--auto_resume", "--resume", "--watch", "--start-iter")


@pytest.mark.parametrize("flag", TRAIN_ONLY_FLAGS)
def test_train_parser_keeps_train_only_flags(flag: str) -> None:
    assert flag in build_arg_parser(is_train=True).format_help()


def test_train_parser_parses_train_only_flags() -> None:
    args = build_arg_parser(is_train=True).parse_args(
        ["-opt", "x.yml", "--auto_resume", "--watch", "--start-iter", "5000"]
    )
    assert args.auto_resume
    assert args.watch
    assert args.start_iter == 5000


def test_test_parser_rejects_train_only_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # test.py and convert_to_onnx.py: argparse's normal error, not a flag that
    # is accepted and ignored.
    with pytest.raises(SystemExit) as exc_info:
        build_arg_parser(is_train=False).parse_args(["-opt", "x.yml", "--auto_resume"])
    assert exc_info.value.code == 2
    assert "unrecognized arguments: --auto_resume" in capsys.readouterr().err
