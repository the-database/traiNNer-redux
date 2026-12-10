"""DDP regression test for recurrent training with held-frame skips.

Two CPU ranks (gloo) train a small RecurrentWrapper whose skip masks differ per
rank, including a microbatch that is all-skipped on one rank only. Without the
zero parameter touch, DDP either raises "Expected to have finished reduction in
the prior iteration" or hangs the rank that skipped less.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import traceback
from pathlib import Path

import pytest
import torch

TIMEOUT_S = 180


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _skip_masks(rank: int) -> list[torch.Tensor]:
    """Per-step (B=1, T=4) skip masks; rank 0's third step is all-skipped."""
    if rank == 0:
        rows = [
            [False, True, True, False],
            [False, True, True, True],
            [True, True, True, True],
            [False, False, True, True],
        ]
    else:
        rows = [
            [False, False, False, False],
            [False, True, False, True],
            [False, True, True, True],
            [False, False, False, False],
        ]
    return [torch.tensor([r], dtype=torch.bool) for r in rows]


def _worker(rank: int, port: int, out_dir: str, use_touch: bool) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.distributed.init_process_group("gloo", rank=rank, world_size=2)
        from torch.nn.parallel import DistributedDataParallel
        from traiNNer.archs.recurrent_wrapper_arch import recurrent_wrapper
        from traiNNer.models.sr_model import SRModel

        torch.manual_seed(0)
        net = recurrent_wrapper(scale=2, hidden_channels=8, gate_kernel_size=1).train()
        ddp = DistributedDataParallel(net, find_unused_parameters=False)
        opt = torch.optim.SGD(ddp.parameters(), lr=1e-2)

        gen = torch.Generator().manual_seed(100 + rank)
        state = None
        for skip in _skip_masks(rank):
            x = torch.rand(1, 4, 3, 32, 32, generator=gen)
            y, state = ddp(x, state=state, skip_mask=skip, return_state=True)
            state = state.detach()
            keep = ~skip[0]
            loss = y[:, keep].float().mean() if bool(keep.any()) else torch.zeros(())
            if use_touch:
                loss = loss + SRModel.zero_param_touch(ddp, loss.device)
            if loss.requires_grad:
                loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        flat = torch.cat([p.detach().reshape(-1) for p in net.parameters()])
        torch.save(flat, Path(out_dir) / f"rank{rank}.pt")
        torch.distributed.destroy_process_group()
    except BaseException:  # reported through the file, read by the test
        (Path(out_dir) / f"rank{rank}.err").write_text(traceback.format_exc())
        raise


def _run(tmp_path: Path, use_touch: bool) -> tuple[list[int | None], Path]:
    port = _free_port()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_worker, args=(r, port, str(tmp_path), use_touch))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(TIMEOUT_S)
    codes: list[int | None] = []
    for p in procs:
        if p.is_alive():
            p.kill()
            p.join()
            codes.append(None)
        else:
            codes.append(p.exitcode)
    return codes, tmp_path


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="needs torch.distributed with gloo",
)
def test_recurrent_ddp_asymmetric_skips(tmp_path: Path) -> None:
    codes, out = _run(tmp_path, use_touch=True)
    errors = {p.name: p.read_text() for p in out.glob("*.err")}
    assert codes == [0, 0], f"exit codes {codes} (None = hung), errors: {errors}"
    w0 = torch.load(out / "rank0.pt")
    w1 = torch.load(out / "rank1.pt")
    assert torch.equal(w0, w1), "ranks diverged"
