"""An interrupted, resumed or concurrent run records what an uninterrupted serial run does.

The example-based tests pin chosen pause points. Fixes to the pause, attempt and
restore bookkeeping repeatedly broke a point nobody had pinned: a paused actor
dropped, a sibling's schedule entry consumed, a resumed batch out of order. This
draws the point, the concurrency limit, the timing and the way the run resumes,
and compares the ledger and the final state with the reference run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from genesis.persistence import PersistenceCoordinator
from genesis.runtime import (
    ContextEngine,
    ExecutorRegistry,
    ProcessResult,
    RunController,
    Scheduler,
    StateStore,
)

CREDIT = "PROVIDER_HTTP: provider returned HTTP 402: Insufficient Balance"
_VOLATILE = {"latency_ms", "recorded_at", "created_at", "timestamp", "event_hash"}


class _Call:
    """A model-call stand-in whose answer depends only on the invocation.

    ``pause_at`` makes the call with that global index raise a provider refusal
    once, which pauses the run.
    """

    concurrent_safe = True

    def __init__(self, pause_at: int | None = None) -> None:
        self.pause_at = pause_at
        self.calls = 0

    def execute(self, invocation: Any) -> ProcessResult:
        index = self.calls
        self.calls += 1
        if index == self.pause_at:
            self.pause_at = None
            raise ValueError(CREDIT)
        actor = invocation.actor_ids[0]
        seen = len(invocation.context.data.get("drafts", ()))
        text = f"{invocation.process_id}:{actor}:{invocation.phase}:{invocation.seed % 997}:{seen}"
        effects = (
            [{"field": "drafts", "op": "append", "value": text}]
            if invocation.process_id == "write"
            else []
        )
        return ProcessResult(outputs={"text": text}, state_effects=effects)


def _controller(
    db: PersistenceCoordinator,
    executor: _Call,
    *,
    actors: list[str],
    limit: int,
    timing: str,
    status_provider: Any = None,
) -> RunController:
    write: dict[str, Any] = {
        "id": "write",
        "actors": actors,
        "executor": {"mode": "generative"},
        "context_policy": "reader",
        "state_effects": [{"field": "drafts", "op": "append"}],
        "trigger": {"phase": 1, "repeat": True},
        "information_timing": {"mode": timing, "order": "listed"},
    }
    review: dict[str, Any] = {
        "id": "review",
        "actors": actors,
        "executor": {"mode": "generative"},
        "context_policy": "reader",
        "trigger": {"phase": 1, "repeat": True},
        "dependencies": {"after": ["write"]},
        "information_timing": {"mode": timing, "order": "listed"},
    }
    return RunController(
        Scheduler([write, review]),
        ExecutorRegistry({"write": executor, "review": executor}),
        ContextEngine({"reader": {"allow": ["drafts"]}}),
        persistence=db,
        state_store=StateStore({"drafts": list}, {"drafts": []}),
        status_provider=status_provider,
        max_concurrency={"write": limit, "review": limit},
    )


def _record(controller: RunController, db: PersistenceCoordinator) -> dict[str, Any]:
    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in _VOLATILE}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    assert controller.state_store is not None
    return {"events": clean(db.list_events("r")), "state": controller.state_store.snapshot()}


def _reference(root: Path, actors: list[str], timing: str, phases: int) -> dict[str, Any]:
    db = PersistenceCoordinator(root / "ref.db", root / "ref-objects")
    try:
        controller = _controller(db, _Call(), actors=actors, limit=1, timing=timing)
        controller.run("r", phase_limit=phases + 1, seed=7)
        assert controller.status == "completed"
        return _record(controller, db)
    finally:
        db.close()


_ACTORS = st.integers(min_value=2, max_value=4).map(lambda n: [f"a{i}" for i in range(1, n + 1)])
_TIMING = st.sampled_from(["sequential", "simultaneous"])
_SETTINGS = settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@_SETTINGS
@given(
    actors=_ACTORS,
    timing=_TIMING,
    phases=st.integers(min_value=1, max_value=3),
    limit=st.integers(min_value=1, max_value=3),
    pause_fraction=st.floats(min_value=0.0, max_value=0.999),
    fresh_controller=st.booleans(),
)
def test_a_paused_run_resumes_to_the_uninterrupted_serial_run(
    actors: list[str],
    timing: str,
    phases: int,
    limit: int,
    pause_fraction: float,
    fresh_controller: bool,
) -> None:
    """Paused anywhere, at any concurrency, resumed in-process or by a new controller."""
    total_calls = 2 * len(actors) * phases
    pause_at = int(pause_fraction * total_calls)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = _reference(root, actors, timing, phases)
        executor = _Call(pause_at=pause_at)
        db = PersistenceCoordinator(root / "run.db", root / "run-objects")
        try:
            first = _controller(db, executor, actors=actors, limit=limit, timing=timing)
            first.run("r", phase_limit=phases + 1, seed=7)
            assert first.status == "paused", (pause_at, total_calls)
            if fresh_controller:
                db.close()
                db = PersistenceCoordinator(root / "run.db", root / "run-objects")
                resumed = _controller(db, executor, actors=actors, limit=limit, timing=timing)
            else:
                first.resume()
                resumed = first
            resumed.run("r", phase_limit=phases + 1, seed=7)
            assert resumed.status == "completed"
            assert _record(resumed, db) == expected
        finally:
            db.close()


def test_an_in_process_resume_records_the_same_dispatch_order() -> None:
    actors = ["a1", "a2"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = _reference(root, actors, "sequential", 1)
        db = PersistenceCoordinator(root / "run.db", root / "run-objects")
        try:
            controller = _controller(
                db, _Call(pause_at=0), actors=actors, limit=1, timing="sequential"
            )
            controller.run("r", phase_limit=2, seed=7)
            controller.resume()
            controller.run("r", phase_limit=2, seed=7)
            assert _record(controller, db) == expected
        finally:
            db.close()


@_SETTINGS
@given(
    actors=_ACTORS,
    timing=_TIMING,
    phases=st.integers(min_value=1, max_value=3),
    limit=st.integers(min_value=1, max_value=3),
    lost_after_polls=st.integers(min_value=1, max_value=40),
)
def test_a_run_whose_lease_is_lost_resumes_to_the_uninterrupted_serial_run(
    actors: list[str],
    timing: str,
    phases: int,
    limit: int,
    lost_after_polls: int,
) -> None:
    """Another process takes the run over at any poll; a new controller finishes it."""
    polls = [0]

    def lease() -> str:
        polls[0] += 1
        return "lease_lost" if polls[0] >= lost_after_polls else "running"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = _reference(root, actors, timing, phases)
        db = PersistenceCoordinator(root / "run.db", root / "run-objects")
        try:
            first = _controller(
                db, _Call(), actors=actors, limit=limit, timing=timing, status_provider=lease
            )
            first.run("r", phase_limit=phases + 1, seed=7)
            db.close()
            db = PersistenceCoordinator(root / "run.db", root / "run-objects")
            if first.status == "completed":
                # Lost only after the last poll: nothing was left to take over.
                record = _record(first, db)
                assert record["events"] == expected["events"]
                return
            assert first.lease_lost
            resumed = _controller(db, _Call(), actors=actors, limit=limit, timing=timing)
            resumed.run("r", phase_limit=phases + 1, seed=7)
            assert resumed.status == "completed"
            assert _record(resumed, db) == expected
        finally:
            db.close()


@_SETTINGS
@given(actors=_ACTORS, timing=_TIMING, phases=st.integers(min_value=1, max_value=3))
def test_the_concurrency_limit_never_changes_the_recorded_run(
    actors: list[str], timing: str, phases: int
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        expected = _reference(root, actors, timing, phases)
        for limit in (2, len(actors)):
            db = PersistenceCoordinator(root / f"c{limit}.db", root / f"c{limit}-objects")
            try:
                controller = _controller(db, _Call(), actors=actors, limit=limit, timing=timing)
                controller.run("r", phase_limit=phases + 1, seed=7)
                assert _record(controller, db) == expected, limit
            finally:
                db.close()
