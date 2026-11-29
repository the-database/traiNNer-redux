"""Regenerate every generated file: templates, schema and reference docs.

Run from the repo root: python scripts/options/generate_all.py
CI runs this and fails if anything changes, so commit what it produces.
"""

import subprocess
import sys
from pathlib import Path

GENERATORS = [
    "generate_default_options.py",
    "generate_schema.py",
    "generate_docs_from_archs.py",
    "generate_docs_from_losses.py",
    "generate_docs_from_msgspec.py",
]

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    for script in GENERATORS:
        print(f"Running {script}")
        subprocess.run(
            [sys.executable, str(root / "scripts" / "options" / script)],
            cwd=root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
