"""Per-event state readers read the store's one shared snapshot (Issue #56).

``RunController`` copied the run's whole state about 3.8 times per committed
event, because every per-event reader called ``StateStore.snapshot()``, a
``copy.deepcopy`` of the state (finding 3 of the 2026-11-25 performance
review). These tests pin, through ``GenesisService.execute_run``,
``RunController``, ``StateStore`` and the spied readers the Issue names:

* one copy per event (criterion 1): the scaled clickbait_mini run makes at most
  one whole-state copy per ``StateStore.apply`` call, plus three;
* one snapshot object per event (criterion 2): the readers of one event receive
  the object ``shared_snapshot()`` returned, not copies of it;
* state kept inside a run (criteria 3 to 5): a failed commit restores plain
  lists and dicts, a phase-start ring entry and a batch view keep showing the
  state they were taken at;
* the ``RunController`` code says which snapshot its readers read (criterion 7).

The recorded-bytes pins of criterion 6 live in ``tests/test_history_frozen_once.py``
and the suites the Issue names.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

RUN_ID = "r"

# ---- criterion 1: counting whole-state copies --------------------------------


class _CopyCounter:
    """Counts whole-state copies made while ``execute_run`` runs.

    A whole-state copy is one outermost call to ``copy.deepcopy``,
    ``genesis.runtime._freeze_state`` or ``genesis.runtime._plain`` whose
    argument is a mapping whose keys are exactly a live store's state fields.
    The fields are read from the store's declared schema, which the scaled
    run's state fills from the start, so no copy is made to learn them. A call
    made inside any wrapped call is not counted again, so the recursion of each
    function and the ``deepcopy`` inside ``snapshot()`` count once with the call
    that made them.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import genesis.runtime as runtime
        from genesis.runtime import StateStore
        from genesis.service import GenesisService

        self.copies = 0
        self.applies = 0
        self.counting = False
        self.stores: list[Any] = []
        self._local = threading.local()

        real_init = StateStore.__init__
        real_apply = StateStore.apply
        counter = self

        def init(store: Any, *args: Any, **kwargs: Any) -> None:
            real_init(store, *args, **kwargs)
            counter.stores.append(store)

        def apply(store: Any, *args: Any, **kwargs: Any) -> int:
            if counter.counting:
                counter.applies += 1
            return real_apply(store, *args, **kwargs)

        monkeypatch.setattr(StateStore, "__init__", init)
        monkeypatch.setattr(StateStore, "apply", apply)
        monkeypatch.setattr(copy, "deepcopy", self._wrap(copy.deepcopy))
        monkeypatch.setattr(runtime, "_freeze_state", self._wrap(runtime._freeze_state))
        monkeypatch.setattr(runtime, "_plain", self._wrap(runtime._plain))

        real_execute = GenesisService.execute_run

        def execute_run(service: Any, *args: Any, **kwargs: Any) -> Any:
            counter.counting = True
            try:
                return real_execute(service, *args, **kwargs)
            finally:
                counter.counting = False

        monkeypatch.setattr(GenesisService, "execute_run", execute_run)

    def _is_whole_state(self, value: Any) -> bool:
        if not isinstance(value, Mapping):
            return False
        try:
            keys = set(value.keys())
        except Exception:
            return False
        return any(keys == set(store.schema) for store in self.stores)

    def _wrap(self, real: Callable[..., Any]) -> Callable[..., Any]:
        counter = self

        def wrapped(value: Any, *args: Any, **kwargs: Any) -> Any:
            depth = getattr(counter._local, "depth", 0)
            if depth == 0 and counter.counting and counter._is_whole_state(value):
                counter.copies += 1
            counter._local.depth = depth + 1
            try:
                return real(value, *args, **kwargs)
            finally:
                counter._local.depth = depth

        return wrapped


def test_the_scaled_clickbait_run_copies_the_whole_state_at_most_once_per_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 1: whole-state copies are at most S + 3, S the ``apply`` calls."""
    from tests.test_history_frozen_once import clickbait_record

    counter = _CopyCounter(monkeypatch)
    record = clickbait_record(tmp_path)
    assert record["events"], "the scaled run must record events"
    assert counter.applies > 0, "the scaled run must apply state"
    assert counter.applies <= len(record["events"])
    bound = counter.applies + 3
    assert counter.copies <= bound, (
        f"{counter.copies} whole-state copies for {counter.applies} applies and "
        f"{len(record['events'])} event rows; at most {bound} expected"
    )


# ---- a short deterministic run with a list and a dict in the state -----------


SCHEMA: dict[str, Any] = {"n": int, "log": list, "posts": dict}


def _initial() -> dict[str, Any]:
    return {"n": 0, "log": [], "posts": {"seed": ["x"], "meta": {"k": [1]}}}


class _Executor:
    concurrent_safe = True

    def __init__(self, result: Callable[[Any], Any]) -> None:
        self.result = result

    def execute(self, invocation: Any) -> Any:
        return self.result(invocation)


def _effects(invocation: Any) -> Any:
    from genesis.runtime import ProcessResult

    actor = invocation.actor_ids[0] if invocation.actor_ids else invocation.process_id
    return ProcessResult(
        state_effects=[
            {"field": "n", "op": "increment", "value": 1},
            {"field": "log", "op": "append", "value": {"by": actor, "phase": invocation.phase}},
            {"field": "posts", "op": "append", "key": actor, "value": [invocation.phase]},
        ],
        events=({"type": "said", "speaker": actor},),
    )


_DECLARED = [
    {"field": "n", "op": "increment"},
    {"field": "log", "op": "append"},
    {"field": "posts", "op": "append"},
]

# ``emit`` is a declared simultaneous batch, so its actors read a batch view
# opened on the current state; ``read`` runs after it alone, with no view.
_PROCESSES: list[dict[str, Any]] = [
    {
        "id": "emit",
        "repeat": True,
        "actors": ["a", "b", "c"],
        "state_effects": _DECLARED,
        "information_timing": {"mode": "simultaneous"},
        "context_policy": "state",
    },
    {
        "id": "read",
        "repeat": True,
        "after": ["emit"],
        "state_effects": _DECLARED,
        "context_policy": "state",
    },
]


def _db(path: Path) -> Any:
    from genesis.persistence import PersistenceCoordinator

    path.mkdir(parents=True, exist_ok=True)
    return PersistenceCoordinator(path / "db.sqlite", path / "objects")


def _controller(db: Any) -> Any:
    from genesis.runtime import (
        ContextEngine,
        ExecutorRegistry,
        RunController,
        Scheduler,
        StateStore,
    )

    return RunController(
        Scheduler([dict(process) for process in _PROCESSES]),
        ExecutorRegistry({"emit": _Executor(_effects), "read": _Executor(_effects)}),
        ContextEngine({"state": {"allow": ["state"]}}),
        persistence=db,
        state_store=StateStore(SCHEMA, _initial()),
    )


def _thawed(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thawed(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thawed(item) for item in value]
    return value


class _Spies:
    """Records what the readers the Issue names receive, and the store's snapshots.

    Each spy calls ``shared_snapshot()`` itself to learn the snapshot current at
    that moment. That returns the cached object once a reader has asked for it,
    so it does not change what the run reads.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import genesis.runtime as runtime
        from genesis.runtime import ContextEngine, RunController, StateStore

        self.controller: Any = None
        self.failures: list[str] = []
        self.before_apply: list[Any] = []
        self.deltas = 0
        self.ready_checks = 0
        self.ring_entries: list[tuple[int, Any, Any]] = []
        self.expansions = 0
        self.builds: list[tuple[str, Any, int, Any, Any, bool]] = []
        spies = self

        real_apply = StateStore.apply

        def apply(store: Any, *args: Any, **kwargs: Any) -> int:
            spies.before_apply.append(store.shared_snapshot())
            return real_apply(store, *args, **kwargs)

        real_delta = RunController._state_delta

        def state_delta(before: Any, after: Any) -> Any:
            store = spies.store
            if store is not None:
                spies.deltas += 1
                if after is not store.shared_snapshot():
                    spies.failures.append(
                        "the after-state of a delta is not the current shared snapshot"
                    )
                if not spies.before_apply or before is not spies.before_apply[-1]:
                    spies.failures.append(
                        "state_before is not the shared snapshot current before the apply"
                    )
            return real_delta(before, after)

        real_ready = RunController._ready_from

        def ready_from(controller: Any, scheduler_state: Any, *args: Any, **kwargs: Any) -> Any:
            store = controller.state_store
            if store is not None:
                spies.ready_checks += 1
                shared = store.shared_snapshot()
                for key in shared:
                    if scheduler_state[key] is not shared[key]:
                        spies.failures.append(
                            f"scheduler_state[{key!r}] is not the shared snapshot's field"
                        )
            return real_ready(controller, scheduler_state, *args, **kwargs)

        real_ring = RunController._record_phase_start_state

        def record_ring(controller: Any, phase: int, snapshot_now: Any) -> None:
            store = controller.state_store
            if store is not None:
                if snapshot_now is not store.shared_snapshot():
                    spies.failures.append(
                        f"the phase-start ring entry of phase {phase} is not the shared snapshot"
                    )
                spies.ring_entries.append((phase, snapshot_now, _thawed(snapshot_now)))
            real_ring(controller, phase, snapshot_now)

        real_expand = runtime.expand_actor_instances

        def expand(process: Any, state: Any) -> Any:
            store = spies.store
            if (
                store is not None
                and isinstance(state, Mapping)
                and set(state) == set(store.shared_snapshot())
            ):
                spies.expansions += 1
                if state is not store.shared_snapshot():
                    spies.failures.append(
                        f"the actor queue of {process.get('id')} expanded from a copy"
                    )
            return real_expand(process, state)

        real_build = ContextEngine.build

        def build(engine: Any, policy_id: str, invocation: Any, state: Any) -> Any:
            store = spies.store
            if store is not None:
                current = store.shared_snapshot()
                spies.builds.append(
                    (
                        invocation.process_id,
                        invocation.phase,
                        invocation.state_version,
                        state,
                        _thawed(state),
                        state is current,
                    )
                )
            return real_build(engine, policy_id, invocation, state)

        monkeypatch.setattr(StateStore, "apply", apply)
        monkeypatch.setattr(RunController, "_state_delta", staticmethod(state_delta))
        monkeypatch.setattr(RunController, "_ready_from", ready_from)
        monkeypatch.setattr(RunController, "_record_phase_start_state", record_ring)
        monkeypatch.setattr(runtime, "expand_actor_instances", expand)
        monkeypatch.setattr(ContextEngine, "build", build)

    @property
    def store(self) -> Any:
        return self.controller.state_store if self.controller is not None else None


def _spied_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rounds: int = 3) -> _Spies:
    spies = _Spies(monkeypatch)
    db = _db(tmp_path / "run")
    try:
        controller = _controller(db)
        spies.controller = controller
        controller.run(RUN_ID, phase_limit=rounds)
        assert controller.status == "completed" or len(db.list_events(RUN_ID)) == 4 * rounds
        assert len(db.list_events(RUN_ID)) == 4 * rounds
    finally:
        db.close()
    return spies


def test_the_readers_of_one_event_read_the_one_shared_snapshot_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2: deltas, state_before, scheduler_state, ring, queue and context."""
    spies = _spied_run(tmp_path, monkeypatch)
    assert spies.before_apply, "the run must apply state"
    assert spies.deltas, "committed events must compute their delta"
    assert spies.ready_checks, "the ready loop must run"
    assert spies.ring_entries, "phases must record their start state"
    assert spies.expansions, "actor queues must expand from the state"
    unbatched = [build for build in spies.builds if build[0] == "read"]
    assert unbatched, "a turn with no batch view must build its context"
    for process_id, phase, _version, _state, _thaw, is_current in unbatched:
        if not is_current:
            spies.failures.append(f"{process_id} in phase {phase} built its context from a copy")
    assert not spies.failures, sorted(set(spies.failures))


def test_a_batch_view_on_the_current_state_is_the_shared_snapshot_it_opened_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2: every sibling of a batch reads the snapshot current at its opening."""
    spies = _spied_run(tmp_path, monkeypatch)
    by_phase: dict[Any, list[tuple[Any, ...]]] = {}
    for build in spies.builds:
        if build[0] == "emit":
            by_phase.setdefault(build[1], []).append(build)
    assert by_phase and all(len(builds) == 3 for builds in by_phase.values())
    for phase, builds in by_phase.items():
        first = builds[0]
        assert first[5], f"the batch view of phase {phase} was opened on a copy"
        assert all(build[3] is first[3] for build in builds), (
            f"siblings of phase {phase} read different state objects"
        )


def test_a_batch_view_still_shows_its_state_and_version_after_sibling_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 5: what a batch view shows does not move as its siblings commit."""
    spies = _spied_run(tmp_path, monkeypatch)
    by_phase: dict[Any, list[tuple[Any, ...]]] = {}
    for build in spies.builds:
        if build[0] == "emit":
            by_phase.setdefault(build[1], []).append(build)
    assert by_phase
    for phase, builds in by_phase.items():
        _pid, _phase, version, _state, thawed, _current = builds[0]
        for build in builds:
            assert build[2] == version, f"a sibling of phase {phase} saw another version"
            assert build[4] == thawed, f"a sibling of phase {phase} saw another state"
            # Still the state the view opened on, after the whole run committed.
            assert _thawed(build[3]) == thawed


def test_a_phase_start_ring_entry_keeps_the_state_of_its_phase_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 4: a ring entry still equals the phase-start state after later commits."""
    spies = _spied_run(tmp_path, monkeypatch)
    assert len(spies.ring_entries) >= 3
    for phase, entry, at_capture in spies.ring_entries:
        assert _thawed(entry) == at_capture, f"the ring entry of phase {phase} changed"
    # Each round commits four turns, each adding one to ``n``.
    starts = {phase: at_capture["n"] for phase, _entry, at_capture in spies.ring_entries}
    for phase, n in starts.items():
        assert n == 4 * (phase - min(starts))


# ---- criterion 3: a failed commit restores plain state -----------------------


def _assert_plain(value: Any, where: str = "state") -> None:
    if isinstance(value, Mapping):
        assert type(value) is dict, f"{where} is a {type(value).__name__}, not a dict"
        for key, item in value.items():
            _assert_plain(item, f"{where}[{key!r}]")
    elif isinstance(value, list | tuple):
        assert type(value) is list, f"{where} is a {type(value).__name__}, not a list"
        for index, item in enumerate(value):
            _assert_plain(item, f"{where}[{index}]")


def test_a_commit_that_fails_after_apply_restores_plain_lists_and_dicts(
    tmp_path: Path,
) -> None:
    """Criterion 3: state, version and Python types as before the failed commit."""
    db = _db(tmp_path / "run")
    try:
        controller = _controller(db)
        store = controller.state_store
        real_commit = db.commit_process_result
        calls: list[dict[str, Any]] = []

        def commit(event: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append({"kind": event.get("kind"), "version": store.version})
            # The fifth event is a completed turn that applied state on top of
            # four earlier commits, so ``log`` and ``posts`` are not empty.
            if len(calls) == 5:
                assert event.get("kind") == "process_completed" and event.get("state_delta")
                raise RuntimeError("injected durable-commit failure")
            return real_commit(event, state, *args, **kwargs)

        db.commit_process_result = commit
        with pytest.raises(RuntimeError, match="injected durable-commit failure"):
            controller.run(RUN_ID, phase_limit=3)
        assert len(calls) >= 5 and calls[4]["version"] == 5, "the failure followed an apply"

        assert store.version == 4
        recorded_version, recorded_state = db.latest_json_state(RUN_ID)
        assert recorded_version == 4
        state = store.snapshot()
        assert state == recorded_state
        assert state["log"] and len(state["posts"]) > 2
        _assert_plain(state, "the store's state")
        shared = store.shared_snapshot()
        assert _thawed(shared) == recorded_state
        assert json.dumps(_thawed(shared), sort_keys=True) == json.dumps(
            recorded_state, sort_keys=True
        )
        # A later apply behaves as it would have if the commit had never been tried.
        store.apply(
            [{"field": "posts", "op": "append", "key": "a", "value": "y"}],
            set(SCHEMA),
            expected_version=4,
        )
        store.apply(
            [{"field": "log", "op": "append", "value": {"by": "after"}}],
            set(SCHEMA),
            expected_version=5,
        )
        after = store.snapshot()
        assert after["posts"]["a"] == [*recorded_state["posts"]["a"], "y"]
        assert after["log"] == [*recorded_state["log"], {"by": "after"}]
        _assert_plain(after, "the store's state after later applies")
        assert _thawed(store.shared_snapshot()) == after
    finally:
        db.close()


# ---- criterion 7: the controller says which snapshot it reads -----------------


def test_the_run_controller_says_its_per_event_readers_read_the_shared_snapshot() -> None:
    """Criterion 7: a docstring or comment in ``RunController`` states the rule."""
    import io
    import tokenize

    from genesis.runtime import RunController

    source = inspect.getsource(RunController)
    text: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            text.append(token.string)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            doc = ast.get_docstring(node)
            if doc:
                text.append(doc)
    prose = " ".join(" ".join(text).split())
    assert "shared_snapshot()" in prose, "no comment or docstring names shared_snapshot()"
    assert "mutable" in prose and "snapshot()" in prose.replace("shared_snapshot()", ""), (
        "no comment or docstring says snapshot() is kept for a caller owning a mutable copy"
    )
