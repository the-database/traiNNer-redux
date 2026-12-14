import importlib.metadata
import importlib.util
import sys
import tomllib
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement

# traiNNer/check/check_dependencies.py -> repo root, independent of the cwd
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def get_requirements_from_pyproject() -> list[Requirement]:
    with PYPROJECT.open("rb") as f:
        pyproject = tomllib.load(f)

    try:
        dependencies = pyproject["project"]["dependencies"]
    except KeyError as err:
        raise RuntimeError("No dependencies found in pyproject.toml") from err

    try:
        return [Requirement(dep) for dep in dependencies]
    except InvalidRequirement as err:
        raise RuntimeError(f"Invalid dependency in pyproject.toml: {err}") from None


PYTORCH_SELECTOR = "https://pytorch.org/get-started/locally/"


def torch_build() -> str | None:
    """ "CUDA", "ROCm" or "CPU" for the installed PyTorch, None if it can't be
    imported. Only called once something is missing, so the check stays cheap."""
    try:
        import torch
    except (ImportError, OSError):  # missing, or broken by what is reported
        return None
    if torch.version.hip is not None:
        return "ROCm"
    if torch.version.cuda is not None:
        return "CUDA"
    return "CPU"


def fix_hint(package: str) -> str:
    """How to install or update ``package``. The install scripts install the CUDA
    build of PyTorch, so with a ROCm or CPU build they'd replace it."""
    installer = "./install.bat" if sys.platform == "win32" else "./install.sh"
    build = torch_build()
    if build in (None, "CUDA"):
        return f"Please run this command to install or update dependencies: {installer}"
    if package in ("torch", "torchvision") or (package == "triton" and build == "ROCm"):
        return (
            f"Please install the {build} build of PyTorch with the pip command that "
            f"{PYTORCH_SELECTOR} shows for your platform (ROCm builds of PyTorch "
            f"bring triton). Don't run {installer}: it installs the CUDA build."
        )
    if package == "triton":
        return "Please run this command to install it: pip install triton"
    return (
        "Please run this command with the virtual environment active to install or "
        f"update dependencies: pip install -e . (not {installer}, which would "
        f"replace your {build} build of PyTorch with the CUDA build)"
    )


def check_dependencies() -> None:
    for req in get_requirements_from_pyproject():
        # skip dependencies for other platforms, e.g. "triton-windows ...; sys_platform == 'win32'"
        if req.marker is not None and not req.marker.evaluate():
            continue

        try:
            installed_version = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError(
                f"{req.name} is not installed. {fix_hint(req.name)}"
            ) from None

        if req.specifier and not req.specifier.contains(
            installed_version, prereleases=True
        ):
            raise RuntimeError(
                f"{req.name} version {installed_version} does not satisfy "
                f"{req.specifier}. {fix_hint(req.name)}"
            )

    # Linux torch brings triton (ROCm torch its ROCm build); Windows gets triton-windows above
    if importlib.util.find_spec("triton") is None:
        raise RuntimeError(f"triton is not installed. {fix_hint('triton')}")
