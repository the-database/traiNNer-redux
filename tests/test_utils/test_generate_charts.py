import importlib.util
import os
from pathlib import Path

import pytest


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
