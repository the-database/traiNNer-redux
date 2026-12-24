"""Build FlashRelay's portable 5-SM CUDA training extension (RTX 20/30/40/50: SM75-SM120 + PTX).

Usage:
    python traiNNer/csrc/flashrelay/build.py            # Build flashrelay_train_ext.{so,pyd}
    python traiNNer/csrc/flashrelay/build.py --audit    # Also verify 0 register spills across all SMs
    python traiNNer/csrc/flashrelay/build.py --native   # Build only for the local GPU (faster compile)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

DEFAULT_ARCH_LIST = "7.5;8.0;8.6;8.9;12.0+PTX"


def _find_cuobjdump() -> str:
    exe = "cuobjdump.exe" if sys.platform == "win32" else "cuobjdump"
    found = shutil.which(exe)
    if found:
        return found
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            cand = Path(base) / "bin" / exe
            if cand.is_file():
                return str(cand)
    for cand in (Path("/usr/local/cuda/bin") / exe, Path("/usr/bin") / exe):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError("cuobjdump not found; cannot run zero-spill audit.")


def _parse_arch_expectations(arch_list: str | None) -> tuple[list[str], bool]:
    if not arch_list:
        return [], False
    arches: list[str] = []
    expect_ptx = False
    for raw in re.split(r"[;,\s]+", arch_list.strip()):
        tok = raw.strip()
        if not tok:
            continue
        if tok.endswith("+PTX"):
            expect_ptx = True
            tok = tok[:-4]
        tok = tok.replace(".", "")
        if tok.isdigit():
            arches.append(tok)
    return arches, expect_ptx


def audit_spills(lib_path: Path, arch_list: str | None = None) -> None:
    cuobjdump = _find_cuobjdump()
    expected_arches, expect_ptx = _parse_arch_expectations(arch_list)

    out = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(lib_path)], text=True)
    cur_arch = "?"
    entries = 0
    spills: list[tuple[str, str]] = []
    max_reg: dict[str, int] = {}
    for line in out.splitlines():
        m = re.search(r"arch\s*=\s*(sm_\d+)", line)
        if m:
            cur_arch = m.group(1)
        m2 = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", line)
        if m2:
            entries += 1
            reg, stk, _sh, loc = map(int, m2.groups())
            max_reg[cur_arch] = max(max_reg.get(cur_arch, 0), reg)
            if loc > 0 or stk > 0:
                spills.append((cur_arch, line.strip()))
    if entries == 0:
        raise RuntimeError(f"Audit failed: no CUDA kernel resource entries found in {lib_path.name}!")

    if expected_arches:
        elf_list = subprocess.check_output([cuobjdump, "--list-elf", str(lib_path)], text=True)
        missing = [sm for sm in expected_arches if f"sm_{sm}" not in elf_list]
        if missing:
            raise RuntimeError(f"Audit failed: missing requested SM cubins {missing} in {lib_path.name}!")

    ptx_local = 0
    if expect_ptx:
        ptx_list = subprocess.check_output([cuobjdump, "--list-ptx", str(lib_path)], text=True)
        if ".ptx" not in ptx_list:
            raise RuntimeError(f"Audit failed: missing embedded PTX fallback in {lib_path.name}!")
        ptx_dump = subprocess.check_output([cuobjdump, "--dump-ptx", str(lib_path)], text=True)
        ptx_local = len(re.findall(r"^\s*\.local\b", ptx_dump, flags=re.MULTILINE))

    sass = subprocess.check_output([cuobjdump, "-sass", str(lib_path)], text=True)
    ldlstl = re.findall(r"\b(?:LDL|STL)(?:\.[A-Z0-9]+)*\b", sass)

    print("Compiled architectures (max registers):", max_reg)
    print(f"[AUDIT] entries={entries} | spills={len(spills)} | ldl_stl={len(ldlstl)} | ptx_local={ptx_local}")
    for arch, entry in spills[:20]:
        print(f"  SPILL [{arch}]: {entry}")
    if spills:
        raise RuntimeError(f"Detected {len(spills)} register spills in {lib_path.name}")
    if ldlstl:
        raise RuntimeError(f"Detected {len(ldlstl)} LDL/STL instructions in {lib_path.name}")
    if ptx_local:
        raise RuntimeError(f"Detected {ptx_local} .local allocations in embedded PTX of {lib_path.name}")
    print("[AUDIT] PASS — 100% 0 STACK, 0 LOCAL, 0 LDL/STL, 0 PTX .local across all architectures.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FlashRelay CUDA training kernels.")
    parser.add_argument("--arch", default=None, help=f"TORCH_CUDA_ARCH_LIST override (default: {DEFAULT_ARCH_LIST})")
    parser.add_argument("--native", action="store_true", help="Compile only for the active CUDA device.")
    parser.add_argument("--audit", action="store_true", help="Run cuobjdump zero-spill audit after building.")
    args = parser.parse_args()

    import torch
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    build_dir = here / "_build"
    build_dir.mkdir(exist_ok=True)

    if args.arch:
        os.environ["TORCH_CUDA_ARCH_LIST"] = args.arch
    elif not args.native:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", DEFAULT_ARCH_LIST)

    is_win = sys.platform == "win32"
    extra_cflags = ["/O2", "/Zc:preprocessor"] if is_win else ["-O3"]
    extra_cuda_cflags = ["-O3", "--use_fast_math", "-lineinfo", "--threads", "0"]
    if args.audit:
        extra_cuda_cflags.append("--ptxas-options=-v")
    if is_win:
        extra_cuda_cflags.extend(["-Xcompiler", "/O2,/Zc:preprocessor"])

    sources = [
        str(here / "binding.cpp"),
        str(here / "norm_ffn_kernels.cu"),
        str(here / "norm_ffn_w64_kernels.cu"),
        str(here / "attn_pack_kernels.cu"),
        str(here / "linear_kernels.cu"),
        str(here / "window_attn_kernels.cu"),
    ]
    # Include pip-bundled nvidia/*/include dirs (e.g. cusparse.h on minimal CUDA containers).
    # On Windows, link cublasLt.lib explicitly; on Linux, PyTorch's libtorch_cuda.so already loads
    # libcublasLt.so.* so leaving it unresolved avoids cu12/cu13 SONAME lock-in.
    extra_include_paths: list[str] = []
    extra_ldflags: list[str] = ["cublasLt.lib"] if is_win else []
    try:
        nvidia_root = Path(torch.__file__).resolve().parent.parent / "nvidia"
        if nvidia_root.is_dir():
            cu_maj = (torch.version.cuda or "").split(".")[0]
            unified = nvidia_root / f"cu{cu_maj}" / "include" if cu_maj else None
            if unified is not None and unified.is_dir():
                extra_include_paths.append(str(unified))
            else:
                for inc in sorted(nvidia_root.glob("*/include")):
                    if inc.is_dir():
                        extra_include_paths.append(str(inc))
    except Exception:
        pass
    print(f"Building flashrelay_train_ext (TORCH_CUDA_ARCH_LIST={os.environ.get('TORCH_CUDA_ARCH_LIST', 'native')})...")
    ext = load(
        name="flashrelay_train_ext",
        sources=sources,
        build_directory=str(build_dir),
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_ldflags=extra_ldflags or None,
        extra_include_paths=extra_include_paths or None,
        verbose=True,
    )
    built_path = Path(ext.__file__)
    dst_path = here / f"flashrelay_train_ext{built_path.suffix}"
    shutil.copy2(built_path, dst_path)
    print(f"Installed: {dst_path} ({dst_path.stat().st_size / (1024 * 1024):.2f} MB)")

    if args.audit:
        audit_spills(dst_path, None if args.native else os.environ.get("TORCH_CUDA_ARCH_LIST"))


if __name__ == "__main__":
    main()
