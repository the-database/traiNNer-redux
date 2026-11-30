"""use_cuda_graph: auto, without a GPU: the timing decision, and CudaGraphStep's
call sequence with CUDA stubbed out and a fake clock. tests/test_utils/
test_cuda_graph.py checks on a GPU that training still matches eager either way."""

import weakref
from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor
from traiNNer.utils import cuda_graph
from traiNNer.utils.cuda_graph import AutoTrial, CudaGraphStep, _Graph


def _no_ranks(values: list[float]) -> list[float]:
    return values


def test_trial_compares_per_update_medians() -> None:
    trial = AutoTrial(steps=3, min_speedup=1.05, period=4)
    # accum_iter 4: three accumulating calls and one applying call per update
    for _ in range(4):
        for key in ("acc", "acc", "acc", "apply"):
            trial.count_call(key)
    for t in (10.0, 10.0, 500.0):  # one slow step (a checkpoint save, say)
        trial.add_eager("acc", t)
    for t in (12.0, 12.0, 12.0):
        trial.add_eager("apply", t)
    assert trial.eager_complete()
    trial.eager_done = True
    for key, t in (("acc", 5.0), ("apply", 7.0)):
        assert trial.wants_replay(key)
        for _ in range(3):
            trial.add_replay(key, t)
        assert not trial.wants_replay(key)
    assert trial.ready()
    assert trial.decide(_no_ranks) is True
    assert trial.eager_s == pytest.approx(3 * 10.0 + 12.0)
    assert trial.replay_s == pytest.approx(3 * 5.0 + 7.0)


@pytest.mark.parametrize(
    ("eager", "replay", "keep"),
    [(10.0, 5.0, True), (10.0, 9.9, False), (10, 12, False)],
)
def test_trial_keeps_the_graph_only_when_clearly_faster(
    eager: float, replay: float, keep: bool
) -> None:
    trial = AutoTrial(steps=2)
    trial.count_call("k")
    trial.add_eager("k", eager)
    trial.add_eager("k", eager)
    trial.eager_done = True
    trial.add_replay("k", replay)
    trial.add_replay("k", replay)
    assert trial.decide(_no_ranks) is keep  # under 5% isn't worth the VRAM


def test_eager_timing_waits_for_every_key_of_an_update() -> None:
    """With a long accumulation the applying key shows up late; the eager timing
    mustn't end before it has been seen and timed."""
    trial = AutoTrial(steps=2, period=20)
    for _ in range(5):
        trial.count_call("acc")
        trial.add_eager("acc", 1.0)
    assert not trial.eager_complete()


class _FakeStep(CudaGraphStep):
    """CudaGraphStep whose recording makes a fake graph. Replaying it advances the
    clock by ``replay_cost[key]`` and returns "replayed"."""

    def __init__(
        self,
        clock: list[float],
        replay_cost: dict[Any, float],
        record_cost: float = 100.0,
        **kw: Any,
    ) -> None:
        super().__init__([], [], **kw)
        self.clock = clock
        self.replay_cost = replay_cost
        self.record_cost = record_cost
        self.recorded_with: list[Any] = []
        self.fail_recording = False

    def _record(self, key: Any, static_inputs: dict[str, Tensor], fn: Any) -> Any:
        if self.fail_recording:
            raise RuntimeError("operation not permitted when stream is capturing")
        step = self
        cost = self.replay_cost[key[0]]

        class Graph:
            def replay(self) -> None:
                step.clock[0] += cost

        graph: Any = Graph()  # stands in for torch.cuda.CUDAGraph
        self._graphs[key] = _Graph(graph, static_inputs, "replayed", [])
        self.recorded_with.append(key[0])
        # recording is slow and isn't timed; it then replays once
        self.clock[0] += self.record_cost + cost
        return "replayed"


class _Cuda:
    def __init__(self) -> None:
        self.empty_cache_calls = 0


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch) -> tuple[list[float], _Cuda]:
    clock = [0.0]
    cuda = _Cuda()

    def empty_cache() -> None:
        cuda.empty_cache_calls += 1

    stream = SimpleNamespace(wait_stream=lambda _s: None)
    monkeypatch.setattr(cuda_graph.torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(cuda_graph.torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(cuda_graph.torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(cuda_graph.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda_graph.torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(cuda_graph, "_clear_capture_error", lambda: None)
    monkeypatch.setattr(cuda_graph.time, "perf_counter", lambda: clock[0])
    return clock, cuda


INPUTS = {"x": torch.zeros(2)}


def eager_fn(clock: list[float], cost: float, log: list[str] | None = None) -> Any:
    def fn(_inputs: dict[str, Tensor]) -> str:
        clock[0] += cost
        if log is not None:
            log.append("eager")
        return "eager"

    return fn


@pytest.mark.parametrize(("replay_cost", "keep"), [(4.0, True), (9.8, False)])
def test_step_runs_trial_then_keeps_the_faster_mode(
    fake_cuda: tuple[list[float], _Cuda], replay_cost: float, keep: bool
) -> None:
    clock, _cuda = fake_cuda
    undone = []
    trial = AutoTrial(steps=3)
    step = _FakeStep(
        clock,
        {True: replay_cost},
        warmup_steps=2,
        auto_trial=trial,
        on_eager=lambda: undone.append(True),
    )
    eager_calls: list[str] = []
    fn = eager_fn(clock, 10.0, eager_calls)
    results = [step(True, INPUTS, fn) for _ in range(14)]

    # 2 warmup + 3 timed eager steps, then the recording step and 3 timed replays
    assert results[:5] == ["eager"] * 5
    assert results[5:9] == ["replayed"] * 4
    assert trial.eager_s == pytest.approx(10.0)
    assert trial.replay_s == pytest.approx(replay_cost)
    assert step.auto_trial is None
    assert step.enabled is keep
    if keep:
        assert results[9:] == ["replayed"] * 5
        assert len(eager_calls) == 5
        assert not undone
    else:
        # the deciding step already runs eagerly, and graph-only setup is undone
        assert results[9:] == ["eager"] * 5
        assert len(eager_calls) == 10
        assert undone == [True]
        assert not step._graphs  # noqa: SLF001


@pytest.mark.parametrize("accum", [2, 4])
def test_accumulation_times_whole_updates(
    fake_cuda: tuple[list[float], _Cuda], accum: int
) -> None:
    """Each key is timed after its own warmup, so the other key's warmup and its
    (slow) recording don't land in the eager timing, and the times are per update."""
    clock, _ = fake_cuda
    trial = AutoTrial(steps=3, period=accum)
    # eager and replay cost the same: auto must keep eager
    step = _FakeStep(clock, {False: 10.0, True: 12.0}, warmup_steps=2, auto_trial=trial)
    for i in range(30 * accum):
        apply = i % accum == accum - 1
        step(apply, INPUTS, eager_fn(clock, 12.0 if apply else 10.0))
    assert step.auto_trial is None
    assert not step.enabled
    per_update = (accum - 1) * 10.0 + 12.0
    assert trial.eager_s == pytest.approx(per_update)
    assert trial.replay_s == pytest.approx(per_update)
    assert sorted(step.recorded_with) == [False, True]


def test_slow_steps_do_not_decide(fake_cuda: tuple[list[float], _Cuda]) -> None:
    """A validation or a save between steps isn't timed, and a stall inside one
    timed step only moves the median a little."""
    clock, _ = fake_cuda
    trial = AutoTrial(steps=5)
    step = _FakeStep(clock, {True: 9.0}, warmup_steps=2, auto_trial=trial)
    for i in range(20):
        cost = 10.0 + (1000.0 if i == 4 else 0.0)  # a stall in a timed eager step
        step(True, INPUTS, eager_fn(clock, cost))
        clock[0] += 500.0  # validation, logging, a save
    assert trial.eager_s == pytest.approx(10.0)
    assert trial.replay_s == pytest.approx(9.0)
    assert step.enabled  # replay is 11% faster


def test_graph_memory_is_released_after_the_decision(
    fake_cuda: tuple[list[float], _Cuda],
) -> None:
    clock, cuda = fake_cuda
    trial = AutoTrial(steps=2)
    step = _FakeStep(clock, {True: 10.0}, warmup_steps=1, auto_trial=trial)
    fn = eager_fn(clock, 10.0)
    while not trial.ready():
        step(True, INPUTS, fn)
    graph = weakref.ref(step._graphs[next(iter(step._graphs))].graph)  # noqa: SLF001
    seen: list[Any] = []

    def deciding(inputs: dict[str, Tensor]) -> str:
        # the graph is gone while the deciding step runs eagerly...
        seen.append((graph(), cuda.empty_cache_calls))
        return fn(inputs)

    before = cuda.empty_cache_calls
    assert step(True, INPUTS, deciding) == "eager"
    # ...but its memory is returned at the start of the next call, once the
    # caller no longer holds the last replay's outputs
    assert seen == [(None, before)]
    assert cuda.empty_cache_calls == before
    step(True, INPUTS, fn)
    assert cuda.empty_cache_calls == before + 1
    step(True, INPUTS, fn)
    assert cuda.empty_cache_calls == before + 1


def test_every_rank_decides_from_the_mean(
    fake_cuda: tuple[list[float], _Cuda], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under torchrun the times are averaged over the ranks before deciding. Here
    this rank alone would keep eager, but the other rank's replay is much faster."""
    clock, _ = fake_cuda
    reduced: list[list[float]] = []

    def all_reduce(t: Tensor) -> None:
        reduced.append(t.tolist())
        t.add_(torch.as_tensor([10.0, 2.0], dtype=t.dtype))  # the other rank's times

    monkeypatch.setattr(cuda_graph.dist, "is_available", lambda: True)
    monkeypatch.setattr(cuda_graph.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda_graph.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(cuda_graph.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(
        cuda_graph.torch,
        "tensor",
        lambda v, dtype, device: torch.as_tensor(v, dtype=dtype),
    )
    trial = AutoTrial(steps=2)
    step = _FakeStep(clock, {True: 10.0}, warmup_steps=1, auto_trial=trial)
    for _ in range(10):
        step(True, INPUTS, eager_fn(clock, 10.0))
    assert reduced == [[10.0, 10.0]]
    assert trial.eager_s == pytest.approx(10.0)
    assert trial.replay_s == pytest.approx(6.0)
    assert step.enabled


@pytest.mark.parametrize("replay_cost", [3.0, 12.0])
def test_graph_only_setup_comes_after_the_eager_timing(
    fake_cuda: tuple[list[float], _Cuda], replay_cost: float
) -> None:
    """Triton LayerNorm is swapped in only after the eager steps are timed, then
    the step warms up again before recording, and it's undone if eager is kept."""
    clock, _ = fake_cuda
    setup = [False]
    timed_with: list[bool] = []
    trial = AutoTrial(steps=2)

    def on_graph() -> bool:
        setup[0] = True
        return True

    def on_eager() -> None:
        setup[0] = False

    step = _FakeStep(
        clock,
        {True: replay_cost},
        warmup_steps=2,
        auto_trial=trial,
        on_graph=on_graph,
        on_eager=on_eager,
    )

    def fn(_inputs: dict[str, Tensor]) -> str:
        timed_with.append(setup[0])
        clock[0] += 10.0 if not setup[0] else 50.0  # Triton is slow eagerly
        return "eager"

    results = [step(True, INPUTS, fn) for _ in range(12)]
    # 2 warmup + 2 timed without the setup, 2 warmup with it, then recording
    assert timed_with[:6] == [False] * 4 + [True] * 2
    assert results[6] == "replayed"
    assert trial.eager_s == pytest.approx(10.0)
    keep = replay_cost < 10.0
    assert step.enabled is keep
    assert setup[0] is keep


@pytest.mark.parametrize("how", ["recording fails", "hparams change"])
def test_graph_only_setup_is_undone_when_the_graph_is_dropped(
    fake_cuda: tuple[list[float], _Cuda], how: str
) -> None:
    clock, _ = fake_cuda
    undone = []
    step = _FakeStep(
        clock, {True: 1.0}, warmup_steps=1, on_eager=lambda: undone.append(True)
    )
    step.fail_recording = how == "recording fails"
    fn = eager_fn(clock, 10.0)
    step(True, INPUTS, fn)
    step(True, INPUTS, fn)
    if how == "hparams change":
        assert step.enabled
        step._graphs[next(iter(step._graphs))].hparams = [(0.5,)]  # noqa: SLF001
        assert step(True, INPUTS, fn) == "eager"
    assert not step.enabled
    assert undone == [True]


@pytest.mark.parametrize("new_key", [False, True])
def test_reset_during_the_trial_starts_it_over(
    fake_cuda: tuple[list[float], _Cuda], new_key: bool
) -> None:
    """TFDATv2's flow-loss anneal can end, and reset the step, mid-trial. The trial
    starts over, and still measures the graph that's kept."""
    clock, _ = fake_cuda
    trial = AutoTrial(steps=3)
    step = _FakeStep(
        clock, {"a": 10.0 / 3, "b": 10.0 / 3}, warmup_steps=2, auto_trial=trial
    )
    fn = eager_fn(clock, 10.0)
    for _ in range(8):  # into the replays
        step("a", INPUTS, fn)
    assert trial.eager_done
    step.reset()
    assert not trial.eager_done
    key = "b" if new_key else "a"
    for _ in range(14):
        step(key, INPUTS, fn)
    assert step.auto_trial is None
    assert step.enabled
    assert trial.eager_s == pytest.approx(10.0)
    assert trial.replay_s == pytest.approx(10.0 / 3)


def test_other_input_shapes_wait_for_the_decision(
    fake_cuda: tuple[list[float], _Cuda],
) -> None:
    clock, _ = fake_cuda
    trial = AutoTrial(steps=3)
    step = _FakeStep(clock, {True: 1.0}, warmup_steps=1, auto_trial=trial)
    fn: Callable[[dict[str, Tensor]], str] = eager_fn(clock, 10.0)
    first, other = {"x": torch.zeros(2)}, {"x": torch.zeros(3)}
    step(True, first, fn)  # the first shape becomes the trial's
    # another shape runs eagerly, untimed and unrecorded, until the trial decides
    for _ in range(5):
        assert step(True, other, fn) == "eager"
    assert len(step._graphs) == 0  # noqa: SLF001
    while step.auto_trial is not None:
        step(True, first, fn)
    assert step.enabled
    assert step(True, other, fn) == "eager"  # warms up
    assert step(True, other, fn) == "replayed"
