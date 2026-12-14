import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from packaging.requirements import Requirement
from traiNNer import training
from traiNNer.check.check_dependencies import get_requirements_from_pyproject
from traiNNer.utils.options import ConfigKind, build_arg_parser

REPO = Path(__file__).resolve().parents[2]


def test_auto_resume_finds_latest_state_from_another_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    states = tmp_path / "repo" / "experiments" / "run" / "training_states"
    states.mkdir(parents=True)
    for it in (100, 200):
        torch.save({"iter": it}, states / f"{it}.state")
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    checked: list[int] = []
    monkeypatch.setattr(
        training, "check_resume", lambda _opt, resume_iter: checked.append(resume_iter)
    )
    opt: Any = SimpleNamespace(
        auto_resume=True,
        name="run",
        path=SimpleNamespace(training_states=str(states), resume_state=None),
    )

    resume_state = training.load_resume_state(opt)

    assert resume_state is not None
    assert resume_state["iter"] == 200
    assert Path(opt.path.resume_state) == states / "200.state"
    assert checked == [200]


def test_pyproject_requirements_load_from_another_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    reqs = get_requirements_from_pyproject()

    with (REPO / "pyproject.toml").open("rb") as f:
        expected = tomllib.load(f)["project"]["dependencies"]
    assert reqs == [Requirement(dep) for dep in expected]
    assert reqs


@pytest.mark.parametrize("new_kind", ["train", None])
def test_resume_flag_is_rejected(new_kind: ConfigKind | None) -> None:
    with pytest.raises(SystemExit):
        build_arg_parser(new_kind).parse_args(["-opt", "x.yml", "--resume", "3"])


def test_auto_resume_flag_still_parses() -> None:
    args = build_arg_parser("train").parse_args(["-opt", "x.yml", "--auto_resume"])
    assert args.auto_resume


def test_template_is_rejected_from_another_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from traiNNer.utils.options import assert_not_using_template

    template = REPO / "options/_templates/train/SPAN/SPAN_S_fidelity.yml"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["train.py", "-opt", str(template)])
    with pytest.raises(RuntimeError, match=r"custom_SPAN_S_fidelity\.yml"):
        assert_not_using_template(str(template))


def test_copy_opt_file_keeps_non_ascii_text(tmp_path: Path) -> None:
    from traiNNer.utils.options import copy_opt_file

    config = tmp_path / "config.yml"
    config.write_text("# データセット あ\nname: テスト\n", encoding="utf-8")
    out = tmp_path / "exp"
    out.mkdir()

    copy_opt_file(str(config), str(out))

    copied = (out / "config.yml").read_text(encoding="utf-8")
    assert copied.endswith("# データセット あ\nname: テスト\n")


def test_make_exp_dirs_skips_ignore_resume_networks(tmp_path: Path) -> None:
    from traiNNer.utils.misc import make_exp_dirs
    from traiNNer.utils.redux_options import PathOptions

    root = tmp_path / "exp"
    opt: Any = SimpleNamespace(
        is_train=True,
        path=PathOptions(
            experiments_root=str(root),
            models=str(root / "models"),
            ignore_resume_networks=["network_d"],
        ),
    )

    make_exp_dirs(opt)

    assert (root / "models").is_dir()
