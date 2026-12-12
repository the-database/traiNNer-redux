"""The fix check_dependencies suggests depends on the PyTorch build: the install
scripts install the CUDA build, so they'd replace a ROCm or CPU build."""

import importlib.metadata
import sys

import pytest
from traiNNer.check import check_dependencies as cd


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize("build", ["CUDA", None])
def test_cuda_build_is_pointed_at_the_install_script(
    monkeypatch: pytest.MonkeyPatch, platform: str, build: str | None
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(cd, "torch_build", lambda: build)
    installer = "./install.bat" if platform == "win32" else "./install.sh"
    for package in ("numpy", "torch", "triton"):
        assert cd.fix_hint(package).endswith(f": {installer}")


@pytest.mark.parametrize("build", ["ROCm", "CPU"])
def test_rocm_and_cpu_builds_are_not_pointed_at_the_install_script(
    monkeypatch: pytest.MonkeyPatch, build: str
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(cd, "torch_build", lambda: build)

    hint = cd.fix_hint("numpy")
    assert "pip install -e ." in hint
    assert f"not ./install.sh, which would replace your {build} build" in hint

    for package in ("torch", "torchvision"):
        hint = cd.fix_hint(package)
        assert f"the {build} build of PyTorch" in hint
        assert cd.PYTORCH_SELECTOR in hint
        assert "Don't run ./install.sh" in hint

    triton = cd.fix_hint("triton")
    if build == "ROCm":
        assert cd.PYTORCH_SELECTOR in triton
    else:
        assert triton.endswith(": pip install triton")


def test_missing_dependency_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(cd, "torch_build", lambda: "ROCm")
    real_version = importlib.metadata.version

    def version(name: str) -> str:
        if name == "einops":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    with pytest.raises(
        RuntimeError, match=r"einops is not installed\..*pip install -e \."
    ):
        cd.check_dependencies()


def test_torch_build_of_this_environment() -> None:
    import torch

    expected = (
        "ROCm"
        if torch.version.hip is not None
        else "CUDA"
        if torch.version.cuda is not None
        else "CPU"
    )
    assert cd.torch_build() == expected
