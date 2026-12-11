#!/bin/bash
# Stop at the first failing command, so success is only reported on success.
set -euo pipefail

# Prefer the newest supported Python, fall back to older supported versions
PYTHON=""
for candidate in python3.14 python3.13 python3.12; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "Python 3.12, 3.13, or 3.14 is required (3.14 recommended). Please install one and try again."
    exit 1
fi

echo "Using $PYTHON ($("$PYTHON" --version))"

"$PYTHON" -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate

echo "Installing PyTorch for NVIDIA GPUs (CUDA 13.2)."
echo "For AMD GPUs (ROCm) or CPU only, see the note printed at the end."
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install .

echo
echo "traiNNer-redux dependencies installed successfully!"
echo
echo "This installed PyTorch built for NVIDIA GPUs (CUDA 13.2). For an AMD GPU (ROCm)"
echo "or a CPU-only install, replace it with the build for your hardware:"
echo "  source venv/bin/activate"
echo "  pip uninstall -y torch torchvision"
echo "  then run the pip install command from https://pytorch.org/get-started/locally/"
