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


def audit_spills(lib_path: Path) -> None:
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        print("cuobjdump not found; skipping spill audit.")
        return
    out = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(lib_path)], text=True)
    cur_arch = "?"
    spills: list[tuple[str, str]] = []
    max_reg: dict[str, int] = {}
    for line in out.splitlines():
        m = re.search(r"arch\s*=\s*(sm_\d+)", line)
        if m:
            cur_arch = m.group(1)
        m2 = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", line)
        if m2:
            reg, stk, _sh, loc = map(int, m2.groups())
            max_reg[cur_arch] = max(max_reg.get(cur_arch, 0), reg)
            if loc > 0 or stk > 0:
                spills.append((cur_arch, line.strip()))
    print("Compiled architectures (max registers):", max_reg)
    print(f"Local memory / stack spills: {len(spills)}")
    for arch, entry in spills[:20]:
        print(f"  SPILL [{arch}]: {entry}")
    if spills:
        raise RuntimeError(f"Detected {len(spills)} register spills in {lib_path.name}")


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
    extra_cflags = ["/O2"] if is_win else ["-O3"]
    extra_cuda_cflags = ["-O3", "--use_fast_math", "-lineinfo", "--threads", "0"]
    if is_win:
        # CUDA 13.5+ CCCL headers reject MSVC's traditional preprocessor.
        extra_cuda_cflags.extend(["-Xcompiler", "/O2", "-Xcompiler", "/Zc:preprocessor"])

    sources = [
        str(here / "binding.cpp"),
        str(here / "norm_ffn_kernels.cu"),
        str(here / "attn_pack_kernels.cu"),
    ]
    print(f"Building flashrelay_train_ext (TORCH_CUDA_ARCH_LIST={os.environ.get('TORCH_CUDA_ARCH_LIST', 'native')})...")
    ext = load(
        name="flashrelay_train_ext",
        sources=sources,
        build_directory=str(build_dir),
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        verbose=True,
    )
    built_path = Path(ext.__file__)
    dst_path = here / f"flashrelay_train_ext{built_path.suffix}"
    shutil.copy2(built_path, dst_path)
    print(f"Installed: {dst_path} ({dst_path.stat().st_size / (1024 * 1024):.2f} MB)")

    if args.audit:
        audit_spills(dst_path)


if __name__ == "__main__":
    main()
