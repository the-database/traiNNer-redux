"""Record the whole training step as a CUDA graph and replay it.

Launching the kernels of a training step one by one from Python costs more than
running them for many archs: eager DAT spends about 780 ms per step on about 230 ms
of GPU work. A CUDA graph records the forward, backward and optimizer step once and
then launches them all with one call. Unlike torch.compile it takes seconds and
leaves no cache on disk.

A step can be recorded when it has fixed input shapes and does no CPU work that
depends on the GPU (no ``.item()``, no CPU-to-GPU copies). Anything else is caught
when recording, and training carries on without graphs.
"""

from __future__ import annotations

import gc
import statistics
import warnings
from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any, TypeVar

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler, _refresh_per_optimizer_state
from torch.optim import Optimizer

from traiNNer.utils.logger import get_root_logger

T = TypeVar("T")

# group settings the recorded optimizer step bakes in, besides lr
_FIXED_HPARAMS = ("betas", "momentum", "weight_decay", "eps")
_HPARAMS_CHANGED = (
    "an optimizer setting other than lr changed (e.g. a scheduler that cycles "
    "momentum), and the recorded step can't follow it"
)


def supports_cuda_graph(optimizer: Optimizer) -> str | None:
    """Why ``optimizer`` can't be recorded, or None when it can.

    The step must skip a non-finite update on the GPU, which GradScaler only does
    for optimizers with a fused step, and the optimizer must be capturable.
    """
    name = optimizer.__class__.__name__
    if not getattr(optimizer, "_step_supports_amp_scaling", False):
        return f"{name} has no fused step"
    if not all(g.get("capturable") for g in optimizer.param_groups):
        return f"{name} is not capturable"
    return None


def move_tensor_attributes(net: nn.Module, device: torch.device) -> None:
    """Move plain tensor attributes (not parameters or buffers) of ``net`` to
    ``device``.

    Several archs keep a constant such as the RGB mean as a plain CPU tensor and copy
    it to the GPU on every forward. The copy can't be recorded in a CUDA graph. These
    attributes aren't in the state dict, so moving them changes no saved weights.
    """
    for module in net.modules():
        for name, value in list(vars(module).items()):
            if isinstance(value, Tensor) and value.device != device:
                setattr(module, name, value.to(device))


def _clear_capture_error() -> None:
    """A failed recording leaves its CUDA error pending, and the next kernel launch
    reports it once. Launch a throwaway kernel to take it."""
    for _ in range(3):
        try:
            torch.zeros((), device="cuda").add_(1)
            torch.cuda.synchronize()
            return
        except Exception:  # noqa: BLE001, S112
            continue


# a timed step: seconds, or the CUDA events around it (read at the decision)
_Sample = float | tuple[torch.cuda.Event, torch.cuda.Event]


def _timing_event() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _seconds(sample: _Sample) -> float:
    if isinstance(sample, tuple):
        return sample[0].elapsed_time(sample[1]) / 1e3
    return float(sample)


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


class AutoTrial:
    """For ``use_cuda_graph: auto``: time eager steps, then graph replays, and keep the
    graph only if replay is clearly faster.

    Each timed step is timed on the GPU, with CUDA events recorded before and after
    it. Eager steps keep launching ahead of the GPU as they do in training, and
    nothing between steps (data loading, EMA, logging, checkpoint saves, validation)
    is counted. Steps are timed in windows of ``steps`` timings of each step key
    (accumulating or applying the gradient), and a window's time is the per-update
    sum of each key's median, weighted by how often the key is called, so one slow
    step can't decide. The GPU is synchronized only between windows, to read them.

    The GPU takes a while to reach its full clock after the idle startup, so each
    mode is timed until two windows in a row agree within ``tolerance`` (or after
    ``max_windows``), and the last window counts. Under torchrun the windows are
    averaged over the GPUs, so every rank sees the same numbers and decides the same.

    ``period`` is the number of calls per update (``accum_iter``): every key shows up
    within that many calls, so the eager timing doesn't end before all keys were seen.
    """

    def __init__(
        self,
        steps: int = 10,
        min_speedup: float = 1.05,
        period: int = 1,
        tolerance: float = 0.03,
        max_windows: int = 6,
        shape_patience: int = 100,
    ) -> None:
        self.steps = steps
        self.min_speedup = min_speedup
        self.period = period
        self.tolerance = tolerance
        self.max_windows = max_windows
        # calls in a row with other input shapes before the trial moves to those
        self.shape_patience = shape_patience
        # per update, from the last window of each mode, averaged over the GPUs that
        # measured them; and the number of GPUs whose recording failed
        self.eager_s: float | None = None
        self.replay_s: float | None = None
        self.failed_ranks = 0
        # the input shapes being trialled: the first ones seen
        self.shapes: Hashable | None = None
        self.other_shape_calls = 0
        # calls per key while the eager steps are timed
        self.calls: dict[Hashable, int] = defaultdict(int)
        # the current window's timings per key, and how many windows this mode had
        self.window: dict[Hashable, list[_Sample]] = defaultdict(list)
        self.windows = 0
        self.eager_windows = 0
        # whether the last two windows agreed, rather than hitting max_windows
        self.settled = False
        self.eager_settled = False
        self.eager_done = False
        # this GPU's recording failed, and it votes for eager (under torchrun)
        self.failed = False

    def restart(self) -> None:
        """Start over, e.g. after the step changed (CudaGraphStep.reset)."""
        self.eager_s = self.replay_s = None
        self.failed_ranks = 0
        self.shapes = None
        self.other_shape_calls = 0
        self.calls = defaultdict(int)
        self.window = defaultdict(list)
        self.windows = self.eager_windows = 0
        self.settled = self.eager_settled = False
        self.eager_done = False
        self.failed = False

    def count_call(self, key: Hashable) -> None:
        """Count a call made while eager steps are being timed."""
        self.calls[key] += 1

    def wants(self, key: Hashable) -> bool:
        """Whether a call of ``key`` is timed (after its warmup)."""
        return key in self.calls and len(self.window[key]) < self.steps

    def add(self, key: Hashable, sample: _Sample) -> None:
        self.window[key].append(sample)

    def window_complete(self) -> bool:
        """Every key seen has ``steps`` timings, after at least a full update."""
        return sum(self.calls.values()) >= self.period and all(
            len(self.window[k]) >= self.steps for k in self.calls
        )

    def per_update(self, times: dict[Hashable, list[_Sample]]) -> float:
        total = sum(self.calls.values())
        return (
            sum(
                statistics.median(_seconds(t) for t in times[k]) * n
                for k, n in self.calls.items()
            )
            / total
            * self.period
        )

    def end_window(self, all_ranks_sum: Callable[[list[float]], list[float]]) -> bool:
        """Close the current window; whether this mode's timing is done.
        ``all_ranks_sum`` sums over the GPUs, so every rank gets the same answer."""
        local = (
            [0.0, 0.0, 1.0] if self.failed else [self.per_update(self.window), 1.0, 0.0]
        )
        total, measured, failed = all_ranks_sum(local)
        self.failed_ranks = round(failed)
        seconds = total / measured if measured else 0.0
        previous = self.replay_s if self.eager_done else self.eager_s
        if self.eager_done:
            self.replay_s = seconds
        else:
            self.eager_s = seconds
        self.windows += 1
        self.window = defaultdict(list)
        self.settled = (
            previous is not None
            and abs(seconds - previous) <= self.tolerance * previous
        )
        return self.failed_ranks > 0 or self.settled or self.windows >= self.max_windows

    def start_replays(self) -> None:
        self.eager_done = True
        self.eager_windows = self.windows
        self.eager_settled = self.settled
        self.windows = 0
        self.settled = False

    def keep(self) -> bool:
        """Whether to keep the graph, once both modes are timed."""
        if self.failed_ranks or self.eager_s is None or self.replay_s is None:
            return False
        return self.eager_s >= self.replay_s * self.min_speedup


def _warn_on_any_rank(message: str) -> None:
    """Only rank 0 logs, so other ranks print their warnings."""
    if _distributed() and dist.get_rank() != 0:
        print(f"[rank {dist.get_rank()}] WARNING: {message}", flush=True)
    else:
        get_root_logger().warning(message)


def _sum_over_ranks(values: list[float]) -> list[float]:
    if not _distributed():
        return values
    t = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(t)
    return t.tolist()


@dataclass
class _Graph:
    graph: torch.cuda.CUDAGraph
    inputs: dict[str, Tensor]
    outputs: Any
    hparams: list[tuple[Any, ...]]


class CudaGraphStep:
    """Runs a training step function eagerly for a few warmup calls, then records it
    as a CUDA graph and replays the graph on every later call with the same key.

    The step function takes a dict of input tensors and returns its outputs. When
    replaying, the inputs are copied into the recorded input tensors and the outputs
    are the same tensors on every call, overwritten by each replay. Use them before
    the next call.

    Requirements on the step function:

    - It must leave gradients allocated (``zero_grad(set_to_none=False)``), so the
      recorded backward accumulates into the same gradient tensors on every replay.
    - State it keeps between steps must be updated in place, since attribute
      assignments only happen while recording.
    - Python-side decisions inside it must depend only on the key.

    The optimizers' learning rates stay Python floats, so schedulers and checkpoints
    work as usual: each replay copies the current lr into the tensor the recorded
    step reads.
    """

    def __init__(
        self,
        optimizers: list[Optimizer],
        scalers: list[GradScaler],
        warmup_steps: int = 3,
        max_graphs: int = 4,
        auto_trial: AutoTrial | None = None,
        on_graph: Callable[[], bool] | None = None,
        on_eager: Callable[[], None] | None = None,
        min_keys: int = 1,
    ) -> None:
        self.optimizers = optimizers
        self.scalers = scalers
        self.warmup_steps = warmup_steps
        self.max_graphs = max_graphs
        # How many kinds of step (keys) to warm up before recording any. Graphs share
        # one memory pool, but eager steps can't use it, so a kind that still has to
        # warm up after the first recording needs its memory on top of the pool's.
        self.min_keys = min_keys
        # use_cuda_graph: auto: compare eager with replay on the first input shapes
        self.auto_trial = auto_trial
        # With auto_trial, graph-only setup (Triton LayerNorm) that the eager timing
        # must not see. It's applied once the eager steps are timed, and returns
        # whether it changed the step, which then warms up again before recording.
        self._on_graph = on_graph
        self._graph_setup = False
        # undoes the graph-only setup when training continues without the graph
        self._on_eager = on_eager
        self.enabled = True
        self._graphs: dict[Hashable, _Graph] = {}
        self._inputs: dict[Hashable, dict[str, Tensor]] = {}
        self._calls: dict[Hashable, int] = defaultdict(int)
        self._pool: Any = None
        # keys this GPU runs eagerly after its recording failed in the auto trial,
        # with the optimizer settings they'd have been recorded with (_fail_trial)
        self._stand_ins: dict[Hashable, list[tuple[Any, ...]]] = {}
        # The graphs' memory is released at the start of the call after they're
        # dropped: until then the caller still holds the last replay's outputs.
        self._empty_cache_pending = False
        self._side_stream = torch.cuda.Stream()
        self._lr_tensors = [
            [
                torch.tensor(float(g["lr"]), dtype=torch.float32, device="cuda")
                for g in o.param_groups
            ]
            for o in optimizers
        ]
        self._warned_shapes = False

    def __call__(
        self,
        key: Hashable,
        inputs: dict[str, Tensor],
        fn: Callable[[dict[str, Tensor]], T],
    ) -> T:
        if self._empty_cache_pending:
            self._empty_cache_pending = False
            gc.collect()
            torch.cuda.empty_cache()
        if not self.enabled:
            return fn(inputs)

        shapes = tuple((k, tuple(v.shape), v.dtype) for k, v in sorted(inputs.items()))
        full_key = (key, shapes)
        trial = self.auto_trial
        if trial is not None:
            if trial.shapes is not None and shapes != trial.shapes:
                trial.other_shape_calls += 1
                if trial.other_shape_calls < trial.shape_patience:
                    # other shapes wait for the decision
                    return fn(inputs)
                get_root_logger().warning(
                    "CUDA graph (auto): the input shapes the trial started with "
                    "haven't come back for %d steps, so it starts over with the "
                    "current ones.",
                    trial.other_shape_calls,
                )
                self.reset()
            trial.other_shape_calls = 0
            if trial.shapes is None:
                trial.shapes = shapes
            if trial.window_complete():
                # A window ends before this call runs anything: every rank is at
                # the same call here, outside any graph. Its timing events are read
                # once the GPU has caught up.
                torch.cuda.synchronize()
                if trial.end_window(_sum_over_ranks):
                    if not trial.eager_done:
                        trial.start_replays()
                        if self._apply_graph_setup():
                            # the step changed, so each key warms up again
                            for k in trial.calls:
                                self._calls[k] = 0
                    else:
                        self.auto_trial = None
                        if not self._decide(trial):
                            return fn(inputs)
                        trial = None
            if trial is not None and trial.failed:
                return self._stand_in(trial, full_key, fn, inputs)

        recorded = self._graphs.get(full_key)
        if recorded is not None:
            if self._hparams() != recorded.hparams:
                recorded = None
                self._disable(_HPARAMS_CHANGED)
                return fn(inputs)
            timed = trial is not None and trial.wants(full_key)
            start = _timing_event() if timed else None
            for k, v in inputs.items():
                recorded.inputs[k].copy_(v)
            self._load_lrs()
            recorded.graph.replay()
            if start is not None:
                assert trial is not None
                trial.add(full_key, (start, _timing_event()))
            return recorded.outputs

        self._calls[full_key] += 1
        if len(self._graphs) >= self.max_graphs:
            if not self._warned_shapes:
                self._warned_shapes = True
                get_root_logger().warning(
                    "CUDA graph: input shapes keep changing; steps with new shapes "
                    "run without a graph."
                )
            return fn(inputs)

        # Warmup and recording read the same input tensors, so the step sees the same
        # memory layout throughout: torch.compile would otherwise recompile for the
        # new layout while recording, which it can't do.
        static_inputs = self._inputs.get(full_key)
        if static_inputs is None:
            static_inputs = {k: torch.empty_like(v) for k, v in inputs.items()}
            self._inputs[full_key] = static_inputs
        for k, v in inputs.items():
            static_inputs[k].copy_(v)

        if trial is not None and not trial.eager_done:
            # the eager steps of the trial: each key is timed after its warmup
            trial.count_call(full_key)
            if self._calls[full_key] <= self.warmup_steps or not trial.wants(full_key):
                return self._run_eager(static_inputs, fn)
            start = _timing_event()
            out = self._run_eager(static_inputs, fn)
            trial.add(full_key, (start, _timing_event()))
            return out

        if self._calls[full_key] <= self.warmup_steps or (
            not self._graphs
            and sum(n >= self.warmup_steps for n in self._calls.values())
            < self.min_keys
        ):
            return self._run_eager(static_inputs, fn)

        try:
            return self._record(full_key, static_inputs, fn)
        except Exception as e:  # noqa: BLE001
            reason = f"recording failed: {str(e).strip().splitlines()[0]}"
            if trial is not None and _distributed():
                self._fail_trial(trial, full_key, reason)
            else:
                self._disable(reason)
            return fn(inputs)

    def _fail_trial(self, trial: AutoTrial, key: Hashable, reason: str) -> None:
        """Under torchrun, this GPU's recording failed during the ``auto`` trial.
        The other GPUs will all_reduce their times at the decision, so this one
        can't just drop out: it runs eagerly from here, but stands in for the graphs
        it would have replayed, to reach the decision at the same call and vote for
        eager there."""
        _warn_on_any_rank(
            f"CUDA graph (auto): {reason}. This GPU runs without the graph until "
            "the trial ends, and then every GPU does."
        )
        trial.failed = True
        self._stand_ins = {k: g.hparams for k, g in self._graphs.items()}
        self._stand_ins[key] = self._hparams()
        self._drop_graphs()

    def _stand_in(
        self,
        trial: AutoTrial,
        key: Hashable,
        fn: Callable[[dict[str, Tensor]], T],
        inputs: dict[str, Tensor],
    ) -> T:
        """Run the step eagerly, keeping the call counts that a GPU whose recording
        worked keeps: see _fail_trial."""
        hparams = self._stand_ins.get(key)
        if hparams is None:
            # it would warm up, then record
            self._calls[key] += 1
            if (
                self._calls[key] > self.warmup_steps
                and len(self._stand_ins) < self.max_graphs
            ):
                self._stand_ins[key] = self._hparams()
        elif hparams != self._hparams():
            # every GPU drops its graphs at this call
            self._disable(_HPARAMS_CHANGED)
        elif trial.wants(key):
            trial.add(key, 0.0)
        return fn(inputs)

    def _run_eager(
        self, static_inputs: dict[str, Tensor], fn: Callable[[dict[str, Tensor]], T]
    ) -> T:
        # Warmup runs on a side stream, as the CUDA graph docs require.
        current = torch.cuda.current_stream()
        self._side_stream.wait_stream(current)
        with torch.cuda.stream(self._side_stream):
            out = fn(static_inputs)
        current.wait_stream(self._side_stream)
        return out

    def _record(
        self,
        key: Hashable,
        static_inputs: dict[str, Tensor],
        fn: Callable[[dict[str, Tensor]], T],
    ) -> T:
        torch.cuda.synchronize()
        # Release what the warmup steps cached first, so it doesn't sit next to the
        # graph's own memory pool and raise peak VRAM.
        torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        saved_lrs = self._swap_lrs_in()
        try:
            # thread_local: the DataLoader pin-memory thread allocates pinned memory
            # meanwhile, which the default global mode forbids during a recording
            with (
                warnings.catch_warnings(),
                torch.cuda.graph(
                    graph, pool=self._pool, capture_error_mode="thread_local"
                ),
            ):
                # Autograd nodes from the warmup steps ran on the side stream, so
                # recording syncs once with it. That's harmless here.
                warnings.filterwarnings(
                    "ignore", message="The AccumulateGrad node's stream does not match"
                )
                outputs = fn(static_inputs)
        finally:
            self._swap_lrs_out(saved_lrs)
        self._pool = graph.pool()
        self._graphs[key] = _Graph(graph, static_inputs, outputs, self._hparams())
        get_root_logger().info(
            "CUDA graph: recorded the training step (%d graph%s).",
            len(self._graphs),
            "" if len(self._graphs) == 1 else "s",
        )
        # recording runs nothing, so replay it for this step
        self._load_lrs()
        graph.replay()
        return outputs

    def reset(self) -> None:
        """Drop the recorded graphs, for when the step changed for good and they
        won't be replayed again. Later calls warm up and record anew, and an
        undecided ``auto`` trial starts over."""
        trial = self.auto_trial
        if trial is not None and trial.shapes is not None:
            trial.restart()
            if self._graph_setup:
                # the eager steps are timed without it
                self._undo_graph_setup()
        self._calls.clear()
        self._stand_ins.clear()
        if not self._graphs and not self._inputs:
            return
        torch.cuda.synchronize()
        self._graphs.clear()
        self._inputs.clear()
        self._pool = None
        gc.collect()
        torch.cuda.empty_cache()

    def close(self) -> None:
        """Release the recorded graphs. NCCL can't shut down while a graph holds
        collectives recorded from it: destroy_process_group() waits forever."""
        self.enabled = False
        self._graphs.clear()
        self._inputs.clear()
        self._pool = None
        gc.collect()
        torch.cuda.synchronize()

    def _decide(self, trial: AutoTrial) -> bool:
        keep = trial.keep()
        logger = get_root_logger()
        if trial.failed_ranks:
            logger.warning(
                "CUDA graph (auto): recording failed on %d of %d GPUs, so training "
                "continues without the graph on all of them.",
                trial.failed_ranks,
                dist.get_world_size() if _distributed() else 1,
            )
        elif trial.eager_s is not None and trial.replay_s is not None:
            unsettled = [
                mode
                for mode, settled in (
                    ("replay", trial.settled),
                    ("eager", trial.eager_settled),
                )
                if not settled
            ]
            logger.info(
                "CUDA graph (auto): %.1f ms per update with replay vs %.1f ms eager "
                "(medians of %d timings of each step, from the last of %d replay "
                "and %d eager windows%s); %s",
                trial.replay_s * 1e3,
                trial.eager_s * 1e3,
                trial.steps,
                trial.windows,
                trial.eager_windows,
                f"; {' and '.join(unsettled)} didn't settle within "
                f"{trial.max_windows} windows"
                if unsettled
                else "",
                "keeping the graph."
                if keep
                else f"replay isn't at least {(trial.min_speedup - 1) * 100:.0f}% "
                "faster, so training continues without the graph.",
            )
        if not keep:
            self._release()
        return keep

    def _disable(self, reason: str) -> None:
        _warn_on_any_rank(
            f"CUDA graph disabled, training continues without it: {reason}"
        )
        self._release()

    def _release(self) -> None:
        self.enabled = False
        self.auto_trial = None
        self._stand_ins.clear()
        self._drop_graphs()

    def _drop_graphs(self) -> None:
        self._graphs.clear()
        self._inputs.clear()
        self._pool = None
        # a failed recording leaves the scalers and optimizers mid-step
        for scaler in self.scalers:
            scaler._per_optimizer_states = defaultdict(_refresh_per_optimizer_state)  # noqa: SLF001
        for optimizer in self.optimizers:
            for attr in ("grad_scale", "found_inf"):
                if hasattr(optimizer, attr):
                    delattr(optimizer, attr)
        _clear_capture_error()
        self._empty_cache_pending = True
        self._undo_graph_setup()

    def _apply_graph_setup(self) -> bool:
        """Apply the graph-only setup; whether it changed the step."""
        self._graph_setup = True
        return self._on_graph is not None and self._on_graph()

    def _undo_graph_setup(self) -> None:
        self._graph_setup = False
        if self._on_eager is not None:
            self._on_eager()

    def _hparams(self) -> list[tuple[Any, ...]]:
        return [
            tuple(g.get(h) for h in _FIXED_HPARAMS)
            for o in self.optimizers
            for g in o.param_groups
        ]

    def _swap_lrs_in(self) -> list[list[Any]]:
        saved = []
        for o, tensors in zip(self.optimizers, self._lr_tensors, strict=True):
            saved.append([g["lr"] for g in o.param_groups])
            for g, t in zip(o.param_groups, tensors, strict=True):
                t.fill_(float(g["lr"]))
                g["lr"] = t
        return saved

    def _swap_lrs_out(self, saved: list[list[Any]]) -> None:
        for o, lrs in zip(self.optimizers, saved, strict=True):
            for g, lr in zip(o.param_groups, lrs, strict=True):
                g["lr"] = lr

    def _load_lrs(self) -> None:
        for o, tensors in zip(self.optimizers, self._lr_tensors, strict=True):
            for g, t in zip(o.param_groups, tensors, strict=True):
                t.fill_(float(g["lr"]))
