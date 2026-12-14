import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "data_preparation"


@pytest.mark.parametrize(
    "script",
    ["tile_dataset", "convert_to_vips", "symlinks_to_manifest", "make_lr"],
)
def test_prep_script_uses_the_repo_over_an_installed_copy(
    script: str, tmp_path: Path
) -> None:
    # an older install of traiNNer, without the modules the scripts now import
    (tmp_path / "traiNNer").mkdir()
    (tmp_path / "traiNNer" / "__init__.py").write_text("")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}

    result = subprocess.run(
        [sys.executable, str(SCRIPTS / f"{script}.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
