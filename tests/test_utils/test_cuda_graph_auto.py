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


def _trial(max_windows: int = 1, **kw: Any) -> AutoTrial:
    """An AutoTrial with one window per mode unless asked for more. ``max_windows``
    is set after construction, so tests of behaviour that predates the windows
    also run on code without them."""
    trial = AutoTrial(**kw)
    trial.max_windows = max_windows
    return trial


def _window(trial: AutoTrial, times: dict[str, list[float]]) -> bool:
    for key, ts in times.items():
        for t in ts:
            assert trial.wants(key)
            trial.add(key, t)
        assert not trial.wants(key)
    assert trial.window_complete()
    return trial.end_window(_no_ranks)


def test_trial_compares_per_update_medians() -> None:
    trial = _trial(steps=3, min_speedup=1.05, period=4)
    # accum_iter 4: three accumulating calls and one applying call per update
    for _ in range(4):
        for key in ("acc", "acc", "acc", "apply"):
            trial.count_call(key)
    # one slow step (a stall) doesn't count
    assert _window(trial, {"acc": [10.0, 10.0, 500.0], "apply": [12.0] * 3})
    trial.start_replays()
    assert _window(trial, {"acc": [5.0] * 3, "apply": [7.0] * 3})
    assert trial.keep() is True
    assert trial.eager_s == pytest.approx(3 * 10.0 + 12.0)
    assert trial.replay_s == pytest.approx(3 * 5.0 + 7.0)


@pytest.mark.parametrize(
    ("eager", "replay", "keep"),
    [(10.0, 5.0, True), (10.0, 9.9, False), (10, 12, False)],
)
def test_trial_keeps_the_graph_only_when_clearly_faster(
    eager: float, replay: float, keep: bool
) -> None:
    trial = _trial(steps=2)
    trial.count_call("k")
    assert _window(trial, {"k": [eager, eager]})
    trial.start_replays()
    assert _window(trial, {"k": [replay, replay]})
    assert trial.keep() is keep  # under 5% isn't worth the VRAM


def test_each_mode_is_timed_until_two_windows_agree() -> None:
    """The GPU speeds up over the first steps after the idle startup; the
    eager steps, timed first, must not be measured before it has."""
    trial = _trial(max_windows=4, steps=2, tolerance=0.03)
    trial.count_call("k")
    assert not _window(trial, {"k": [19.0, 19.0]})
    assert not _window(trial, {"k": [16.0, 16.0]})
    assert _window(trial, {"k": [15.7, 15.7]})  # within 3% of the window before
    assert trial.eager_s == pytest.approx(15.7)
    trial.start_replays()
    assert not _window(trial, {"k": [20.0, 20.0]})
    assert not _window(trial, {"k": [17.0, 17.0]})
    assert not _window(trial, {"k": [16.0, 16.0]})
    assert _window(trial, {"k": [14.0, 14.0]})  # max_windows
    assert trial.replay_s == pytest.approx(14.0)
    assert trial.keep() is True


def test_eager_timing_waits_for_every_key_of_an_update() -> None:
    """With a long accumulation the applying key shows up late; the eager timing
    mustn't end before it has been seen and timed."""
    trial = AutoTrial(steps=2, period=20)
    for _ in range(5):
        trial.count_call("acc")
    trial.add("acc", 1.0)
    trial.add("acc", 1.0)
    assert not trial.wants("acc")
    assert not trial.window_complete()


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
        self.fail_keys: set[Any] = set()

    def _record(self, key: Any, static_inputs: dict[str, Tensor], fn: Any) -> Any:
        if self.fail_recording or key[0] in self.fail_keys:
            raise RuntimeError("operation not permitted when stream is capturing")
        step = self
        cost = self.replay_cost[key[0]]

        class Graph:
            def replay(self) -> None:
                step.clock[0] += cost

        graph: Any = Graph()  # stands in for torch.cuda.CUDAGraph
        self._graphs[key] = _Graph(graph, static_inputs, "replayed", self._hparams())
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

    class Event:
        """A CUDA event that reads the fake clock."""

        def __init__(self, enable_timing: bool = False) -> None:
            self.t = 0.0

        def record(self) -> None:
            self.t = clock[0]

        def elapsed_time(self, end: "Event") -> float:
            return (end.t - self.t) * 1e3

    monkeypatch.setattr(cuda_graph.torch.cuda, "Event", Event)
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
    trial = _trial(steps=3)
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
    trial = _trial(steps=3, period=accum)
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
    trial = _trial(steps=5)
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
    trial = _trial(steps=2)
    step = _FakeStep(clock, {True: 10.0}, warmup_steps=1, auto_trial=trial)
    fn = eager_fn(clock, 10.0)
    while not (trial.eager_done and trial.window_complete()):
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


@pytest.mark.parametrize(
    ("eager_costs", "note"),
    [
        ((20.0, 10.0, 10.0), ""),
        ((20.0, 14.0, 10.0), "; eager didn't settle within 3 windows"),
    ],
)
def test_the_decision_says_when_a_timing_did_not_settle(
    fake_cuda: tuple[list[float], _Cuda],
    monkeypatch: pytest.MonkeyPatch,
    eager_costs: tuple[float, ...],
    note: str,
) -> None:
    clock, _ = fake_cuda
    logged: list[str] = []
    logger = SimpleNamespace(
        info=lambda msg, *args: logged.append(msg % args),
        warning=lambda msg, *args: logged.append(msg % args),
    )
    monkeypatch.setattr(cuda_graph, "get_root_logger", lambda: logger)
    trial = _trial(max_windows=3, steps=2)
    step = _FakeStep(clock, {True: 5.0}, warmup_steps=1, auto_trial=trial)
    calls = 0
    while step.auto_trial is not None:
        # windows of two timed eager steps after the one warmup step
        cost = eager_costs[min(max(calls - 1, 0) // 2, len(eager_costs) - 1)]
        step(True, INPUTS, eager_fn(clock, cost))
        calls += 1
    # the eager timing ends after the third window either way, settled or not
    assert (
        f"from the last of 2 replay and 3 eager windows{note}); keeping the graph."
        in logged[-1]
    )


def _fake_dist(
    monkeypatch: pytest.MonkeyPatch, other_rank: list[list[float]]
) -> list[list[float]]:
    """Two ranks: this one, and another that all_reduces ``other_rank[i]`` in its
    i-th all_reduce. Returns the values this rank all_reduces, one list per call."""
    reduced: list[list[float]] = []

    def all_reduce(t: Tensor) -> None:
        reduced.append(t.tolist())
        t.add_(torch.as_tensor(other_rank[len(reduced) - 1], dtype=t.dtype))

    monkeypatch.setattr(cuda_graph.dist, "is_available", lambda: True)
    monkeypatch.setattr(cuda_graph.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda_graph.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(cuda_graph.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(cuda_graph.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(
        cuda_graph.torch,
        "tensor",
        lambda v, dtype, device: torch.as_tensor(v, dtype=dtype),
    )
    return reduced


def test_every_rank_decides_from_the_mean(
    fake_cuda: tuple[list[float], _Cuda], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under torchrun the times are averaged over the ranks before deciding. Here
    this rank alone would keep eager, but the other rank's replay is much faster."""
    clock, _ = fake_cuda
    # the other rank's times
    reduced = _fake_dist(monkeypatch, [[10.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
    trial = _trial(steps=2)
    step = _FakeStep(clock, {True: 10.0}, warmup_steps=1, auto_trial=trial)
    for _ in range(10):
        step(True, INPUTS, eager_fn(clock, 10.0))
    # one all_reduce per window: eager, then replay
    assert reduced == [[10.0, 1.0, 0.0], [10.0, 1.0, 0.0]]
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
    trial = _trial(steps=2)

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
    trial = _trial(steps=3)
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
    trial = _trial(steps=3)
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


_REPLAY = {False: 2.0, True: 3.0, "late": 1.0}  # far faster than eager


def _rank(
    monkeypatch: pytest.MonkeyPatch,
    clock: list[float],
    other_rank: list[list[float]],
    *,
    accum: int = 1,
    fail_key: Any = None,
    calls: int | None = None,
    key_of: Callable[[int], Any] | None = None,
    before_call: Callable[[int, _FakeStep], None] | None = None,
    max_windows: int = 1,
    eager_cost: Callable[[int], float] = lambda _i: 10.0,
    **step_kw: Any,
) -> tuple[list[tuple[int, str]], list[list[float]], CudaGraphStep]:
    """One of two ranks under torchrun (see _fake_dist), whose eager step costs
    ``eager_cost(call)``. Returns what happened at which call (each all_reduce, the
    graph being dropped for good, this rank's recording failing), the values it
    all_reduced, and the step."""
    reduced = _fake_dist(monkeypatch, other_rank)
    trial = _trial(max_windows=max_windows, steps=3, period=accum)
    step = _FakeStep(clock, _REPLAY, warmup_steps=2, auto_trial=trial, **step_kw)
    if fail_key is not None:
        step.fail_keys = {fail_key}
    events: list[tuple[int, str]] = []
    for i in range(calls or 40 * accum):
        if before_call is not None:
            before_call(i, step)
        key = key_of(i) if key_of is not None else i % accum == accum - 1
        # getattr: the failing-rank tests also run on code from before trial.failed
        n, enabled = len(reduced), step.enabled
        failed = getattr(trial, "failed", False)
        step(key, INPUTS, eager_fn(clock, eager_cost(i)))
        if len(reduced) > n:
            events.append((i, "all_reduce"))
        if enabled and not step.enabled:
            events.append((i, "disabled"))
        if not failed and getattr(trial, "failed", False):
            events.append((i, "failed"))
    return events, reduced, step


def _same_calls(
    failed: list[tuple[int, str]], ok: list[tuple[int, str]]
) -> list[tuple[int, str]]:
    """Both ranks all_reduce, and drop the graph, at the same calls."""
    assert [e for e in failed if e[1] != "failed"] == ok
    return ok


@pytest.mark.parametrize(
    ("accum", "fails"),
    [(1, "apply"), (2, "apply"), (2, "accumulate"), (3, "accumulate")],
)
def test_a_rank_whose_recording_fails_still_takes_part_in_the_decision(
    fake_cuda: tuple[list[float], _Cuda],
    monkeypatch: pytest.MonkeyPatch,
    accum: int,
    fails: str,
) -> None:
    """Under torchrun, recording can fail on one GPU only (out of memory on a
    smaller one, say). Both ranks must all_reduce at the decision on the same call,
    or the others wait there forever, and then both continue eagerly."""
    clock, _ = fake_cuda
    # with accumulation, the accumulating key is recorded first, so when the
    # applying one fails, a recorded graph is dropped too
    # the windows: eager, then replay
    failed, failed_votes, failed_step = _rank(
        monkeypatch,
        clock,
        [[10.0 * accum, 1.0, 0.0], [3.0, 1.0, 0.0]],
        accum=accum,
        fail_key=fails == "apply",
    )
    # the failing rank votes at the decision too, for eager
    assert failed_votes == [[10.0 * accum, 1.0, 0.0], [0.0, 0.0, 1.0]]
    ok, ok_votes, ok_step = _rank(monkeypatch, clock, failed_votes, accum=accum)
    assert len([e for e in _same_calls(failed, ok) if e[1] == "all_reduce"]) == 2
    assert ok_votes[1][1:] == [1.0, 0.0]
    for step in (failed_step, ok_step):
        assert step.auto_trial is None
        assert not step.enabled
        assert not step._graphs  # noqa: SLF001


@pytest.mark.parametrize(("accum", "change_at"), [(1, 7), (2, 14)])
def test_a_failed_rank_follows_an_hparams_change(
    fake_cuda: tuple[list[float], _Cuda],
    monkeypatch: pytest.MonkeyPatch,
    accum: int,
    change_at: int,
) -> None:
    """An optimizer setting that the graphs bake in changes after this rank's
    recording failed, while the replays are timed. The other rank drops its graphs
    at that call; this one, standing in for them, must stop at the same call too,
    and neither all_reduces at the decision."""
    clock, _ = fake_cuda
    stood_in: list[bool] = []

    def run(fail_key: Any, other_rank: list[list[float]]) -> Any:
        hparams = [[(0.9,)]]

        def before_call(i: int, step: _FakeStep) -> None:
            if i == 0:
                monkeypatch.setattr(step, "_hparams", lambda: hparams[0])
            if i == change_at:
                hparams[0] = [(0.5,)]
                if fail_key is not None:
                    stood_in.append(bool(step._stand_ins))  # noqa: SLF001

        return _rank(
            monkeypatch,
            clock,
            other_rank,
            accum=accum,
            fail_key=fail_key,
            before_call=before_call,
        )

    failed, failed_votes, _ = run(True, [[10.0 * accum, 1.0, 0.0]])
    assert stood_in == [True]
    ok, _, ok_step = run(None, failed_votes)
    assert _same_calls(failed, ok) == [
        (5 * accum, "all_reduce"),  # the eager window
        (change_at, "disabled"),
    ]
    assert ok_step.auto_trial is None


@pytest.mark.parametrize("accum", [1, 2])
def test_a_rank_fails_after_the_triton_rewarmup(
    fake_cuda: tuple[list[float], _Cuda],
    monkeypatch: pytest.MonkeyPatch,
    accum: int,
) -> None:
    """Recording fails after the graph-only setup made every key warm up again. The
    failing rank counts those warmup calls too, and undoes the setup."""
    clock, _ = fake_cuda
    setups: list[list[bool]] = []

    def run(fail_key: Any, other_rank: list[list[float]], rewarm: bool) -> Any:
        setup = [False]
        setups.append(setup)

        def on_graph() -> bool:
            setup[0] = True
            return rewarm

        def on_eager() -> None:
            setup[0] = False

        return _rank(
            monkeypatch,
            clock,
            other_rank,
            accum=accum,
            fail_key=fail_key,
            on_graph=on_graph,
            on_eager=on_eager,
        )

    votes = [[10.0 * accum, 1.0, 0.0], [3.0, 1.0, 0.0]]
    without, _, _ = run(True, votes, rewarm=False)
    failed, failed_votes, _ = run(True, votes, rewarm=True)
    # the failing key is recorded a full warmup later
    assert {e: i for i, e in failed}["failed"] == (
        {e: i for i, e in without}["failed"] + 2 * accum
    )
    assert failed_votes[1] == [0.0, 0.0, 1.0]
    ok, _, ok_step = run(None, failed_votes, rewarm=True)
    _same_calls(failed, ok)
    assert not ok_step.enabled
    assert setups[1:] == [[False], [False]]


@pytest.mark.parametrize("accum", [1, 2])
def test_a_failed_rank_follows_a_reset(
    fake_cuda: tuple[list[float], _Cuda],
    monkeypatch: pytest.MonkeyPatch,
    accum: int,
) -> None:
    """The step is reset (TFDATv2's anneal ends) after this rank's recording
    failed, before the decision. The trial starts over on both ranks; this time
    recording works, and both keep the graph."""
    clock, _ = fake_cuda
    reset_at = 7 * accum
    was_failed: list[bool] = []

    def run(fail_key: Any, other_rank: list[list[float]]) -> Any:
        def before_call(i: int, step: _FakeStep) -> None:
            if i == reset_at:
                if fail_key is not None:
                    assert step.auto_trial is not None
                    was_failed.append(step.auto_trial.failed)
                    step.fail_keys = set()
                step.reset()

        return _rank(
            monkeypatch,
            clock,
            other_rank,
            accum=accum,
            fail_key=fail_key,
            before_call=before_call,
        )

    eager = [10.0 * accum, 1.0, 0.0]
    failed, failed_votes, failed_step = run(True, [eager, eager, [3.0, 1.0, 0.0]])
    assert was_failed == [True]
    # the eager window, the eager window again after the reset, then the replays
    assert failed_votes[0] == failed_votes[1] == eager
    assert failed_votes[2][1:] == [1.0, 0.0]
    ok, _, ok_step = run(None, failed_votes)
    assert len(_same_calls(failed, ok)) == 3
    for step in (failed_step, ok_step):
        assert step.auto_trial is None
        assert step.enabled


def test_a_rank_fails_in_a_later_window(
    fake_cuda: tuple[list[float], _Cuda], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over several windows: the GPU speeds up, so the eager timing takes four
    windows to settle, and the first replay window can't settle either. Then a key that first shows up in the
    second replay window can't be recorded on this rank. It stands in for the rest
    of that window, which still ends at the same call on both ranks."""
    clock, _ = fake_cuda

    def key_of(i: int) -> Any:
        return "late" if 18 <= i <= 20 else True

    def run(fail_key: Any, other_rank: list[list[float]]) -> Any:
        return _rank(
            monkeypatch,
            clock,
            other_rank,
            fail_key=fail_key,
            key_of=key_of,
            max_windows=6,
            eager_cost=lambda i: 20.0 if i < 5 else 14.0 if i < 8 else 10.0,
        )

    # the windows of the other rank, which runs alike: eager, then replay
    other = [[t, 1.0, 0.0] for t in (20.0, 14.0, 10.0, 10.0, 3.0, 3.0)]
    failed, failed_votes, _ = run("late", other)
    assert ("failed", 20) in [(e, i) for i, e in failed]
    assert failed_votes[:5] == other[:5]
    assert failed_votes[5] == [0.0, 0.0, 1.0]
    ok, _, ok_step = run(None, failed_votes)
    assert _same_calls(failed, ok) == [
        *[(i, "all_reduce") for i in (5, 8, 11, 14, 18, 24)],
        (24, "disabled"),
    ]
    assert not ok_step.enabled


def test_trial_moves_on_when_its_first_shapes_never_come_back(
    fake_cuda: tuple[list[float], _Cuda],
) -> None:
    clock, _ = fake_cuda
    trial = _trial(steps=3, shape_patience=5)
    step = _FakeStep(clock, {True: 1.0}, warmup_steps=1, auto_trial=trial)
    fn: Callable[[dict[str, Tensor]], str] = eager_fn(clock, 10.0)
    first, other = {"x": torch.zeros(2)}, {"x": torch.zeros(3)}
    step(True, first, fn)
    first_shapes = trial.shapes
    for _ in range(4):
        assert step(True, other, fn) == "eager"
    assert trial.shapes == first_shapes
    step(True, other, fn)  # the 5th: the trial starts over with these shapes
    assert trial.shapes != first_shapes
    while step.auto_trial is not None:
        step(True, other, fn)
    assert step.enabled
    assert step(True, other, fn) == "replayed"


@pytest.mark.parametrize("accum", [2, 4])
def test_every_key_is_timed_the_same_number_of_times(
    fake_cuda: tuple[list[float], _Cuda], accum: int
) -> None:
    """The accumulating key comes first and more often; it stops being timed once
    it has its samples, so the logged count is right for every key."""
    clock, _ = fake_cuda
    trial = _trial(steps=3, period=accum)
    step = _FakeStep(clock, {False: 1.0, True: 1.0}, warmup_steps=2, auto_trial=trial)
    timed: list[tuple[bool, Any]] = []
    add = trial.add

    def counting_add(key: Any, sample: Any) -> None:
        timed.append((trial.eager_done, key[0]))
        add(key, sample)

    trial.add = counting_add  # pyright: ignore[reportAttributeAccessIssue]
    for i in range(30 * accum):
        step(i % accum == accum - 1, INPUTS, eager_fn(clock, 10.0))
    assert step.auto_trial is None
    assert sorted(timed) == sorted(
        [(done, key) for done in (False, True) for key in (False, True)] * 3
    )


def test_a_failed_rank_keeps_the_dropped_graphs_hparams(
    fake_cuda: tuple[list[float], _Cuda], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At accum 2, an optimizer setting changes after the accumulating key was
    recorded and before the applying key's recording fails. The other rank's
    accumulating graph holds the old setting, so it drops its graphs at the next
    accumulating call. This rank's stand-in for that key must hold the old setting
    too, not the one in effect when the recording failed."""
    clock, _ = fake_cuda

    def run(fail_key: Any, other_rank: list[list[float]]) -> Any:
        hparams = [[(0.9,)]]

        def before_call(i: int, step: _FakeStep) -> None:
            if i == 0:
                monkeypatch.setattr(step, "_hparams", lambda: hparams[0])
            if i == 11:  # the applying key is recorded (or fails) at call 11
                hparams[0] = [(0.5,)]

        return _rank(
            monkeypatch,
            clock,
            other_rank,
            accum=2,
            fail_key=fail_key,
            before_call=before_call,
        )

    # spare votes, so a rank that wrongly keeps timing replays doesn't run out
    failed, failed_votes, _ = run(True, [[20.0, 1.0, 0.0], [3.0, 1.0, 0.0]] * 2)
    assert (11, "failed") in failed
    # the stand-in sees the old setting on the accumulating key at call 12
    assert (12, "disabled") in failed
    ok, _, ok_step = run(None, failed_votes)
    assert _same_calls(failed, ok) == [(10, "all_reduce"), (12, "disabled")]
    assert ok_step.auto_trial is None


def test_an_accumulating_key_fails_after_the_triton_rewarmup(
    fake_cuda: tuple[list[float], _Cuda], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At accum 3, recording the first accumulating key fails after the graph-only
    setup made every key warm up again, while the applying key is still warming
    up. The stand-in has to count that key's warmup calls the way a healthy rank
    does, or the two ranks all_reduce at different calls."""
    clock, _ = fake_cuda

    def run(fail_key: Any, other_rank: list[list[float]]) -> Any:
        return _rank(
            monkeypatch,
            clock,
            other_rank,
            accum=3,
            fail_key=fail_key,
            on_graph=lambda: True,
            on_eager=lambda: None,
        )

    failed, failed_votes, _ = run(False, [[30.0, 1.0, 0.0], [3.0, 1.0, 0.0]])
    assert failed_votes[1] == [0.0, 0.0, 1.0]
    ok, _, ok_step = run(None, failed_votes)
    _same_calls(failed, ok)
    assert not ok_step.enabled
