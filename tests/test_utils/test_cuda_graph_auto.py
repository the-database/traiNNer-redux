"""use_cuda_graph: auto, without a GPU: the timing decision, and CudaGraphStep's
call sequence with CUDA stubbed out and a fake clock. tests/test_utils/
test_cuda_graph.py checks on a GPU that training still matches eager either way."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor
from traiNNer.utils import cuda_graph
from traiNNer.utils.cuda_graph import AutoTrial, CudaGraphStep, _Graph


def test_trial_keeps_the_graph_only_when_clearly_faster() -> None:
    def decide(eager: float, replay: float) -> bool | None:
        trial = AutoTrial(steps=4, min_speedup=1.05)
        for n in range(1, trial.steps + 2):
            trial.eager_call(n, (n - 1) * eager)
        assert trial.eager_s == pytest.approx(eager)
        keep = None
        for r in range(trial.steps + 1):
            keep = trial.replay_call(r * replay)
        assert trial.replay_s == pytest.approx(replay)
        return keep

    assert decide(eager=10.0, replay=5.0) is True
    assert decide(eager=10.0, replay=9.9) is False  # under 5% isn't worth the VRAM
    assert decide(eager=10.0, replay=12.0) is False


def test_trial_only_times_at_window_boundaries() -> None:
    trial = AutoTrial(steps=3)
    assert [n for n in range(1, 6) if trial.is_eager_boundary(n)] == [1, 4]
    trial.eager_s = 1.0  # the replay window decides against the eager time
    boundaries = []
    for r in range(1, 5):
        boundaries.append(trial.next_replay_is_boundary())
        trial.replay_call(float(r))
    assert boundaries == [True, False, False, True]


class _FakeStep(CudaGraphStep):
    """CudaGraphStep whose recording makes a fake graph that replays ``fn``."""

    def __init__(self, clock: list[float], replay_cost: float, **kw: Any) -> None:
        super().__init__([], [], **kw)
        self.clock = clock
        self.replay_cost = replay_cost
        self.replays = 0

    def _record(self, key: Any, static_inputs: dict[str, Tensor], fn: Any) -> Any:
        step = self

        class Graph:
            def replay(self) -> None:
                step.replays += 1
                step.clock[0] += step.replay_cost

        graph: Any = Graph()  # stands in for torch.cuda.CUDAGraph
        self._graphs[key] = _Graph(graph, static_inputs, "replayed", [])
        self.clock[0] += step.replay_cost  # recording replays once
        step.replays += 1
        return "replayed"


@pytest.fixture
def no_cuda(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    clock = [0.0]
    stream = SimpleNamespace(wait_stream=lambda _s: None)
    monkeypatch.setattr(cuda_graph.torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(cuda_graph.torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(cuda_graph.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(cuda_graph.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda_graph.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(cuda_graph, "_clear_capture_error", lambda: None)
    monkeypatch.setattr(cuda_graph.time, "perf_counter", lambda: clock[0])
    return clock


@pytest.mark.parametrize(("replay_cost", "keep"), [(4.0, True), (9.8, False)])
def test_step_runs_trial_then_keeps_the_faster_mode(
    no_cuda: list[float], replay_cost: float, keep: bool
) -> None:
    clock = no_cuda
    eager_undone = []
    trial = AutoTrial(steps=3)
    step = _FakeStep(
        clock,
        replay_cost,
        warmup_steps=2,
        auto_trial=trial,
        on_eager=lambda: eager_undone.append(True),
    )
    eager_calls = 0

    def fn(_inputs: dict[str, Tensor]) -> str:
        nonlocal eager_calls
        eager_calls += 1
        clock[0] += 10.0  # an eager step
        return "eager"

    inputs = {"x": torch.zeros(2)}
    results = [step(True, inputs, fn) for _ in range(14)]

    # 2 warmup + 3 timed eager steps, then the recording step and 3 timed replays
    assert results[:5] == ["eager"] * 5
    assert results[5:9] == ["replayed"] * 4
    assert trial.eager_s == pytest.approx(10.0)
    assert trial.replay_s == pytest.approx(replay_cost)
    assert step.auto_trial is None
    assert step.enabled is keep
    if keep:
        assert results[9:] == ["replayed"] * 5
        assert eager_calls == 5
        assert not eager_undone
    else:
        # the deciding step already runs eagerly, and graph-only setup is undone
        assert results[9:] == ["eager"] * 5
        assert eager_calls == 10
        assert eager_undone == [True]
        assert not step._graphs  # noqa: SLF001


def test_other_input_shapes_skip_the_trial(no_cuda: list[float]) -> None:
    clock = no_cuda
    trial = AutoTrial(steps=3)
    step = _FakeStep(clock, 1.0, warmup_steps=1, auto_trial=trial)

    def fn(_inputs: dict[str, Tensor]) -> str:
        clock[0] += 10.0
        return "eager"

    first, other = {"x": torch.zeros(2)}, {"x": torch.zeros(3)}
    step(True, first, fn)  # the first shape becomes the trial's
    # another shape only warms up for warmup_steps, then records
    assert step(True, other, fn) == "eager"
    assert step(True, other, fn) == "replayed"
    assert trial.eager_s is None  # the trial shape is still in its eager window
