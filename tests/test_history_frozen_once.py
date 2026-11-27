"""Each history event is deep-frozen once and reused (performance, slice 2).

``ProcessInvocation.__post_init__`` deep-froze its whole ``event_history`` every
time an invocation was built, and ``RunController._prepare_call`` builds two per
call, so the freezing grew with the number of calls times the history length
(2026-11-25 performance review, finding 2). These tests pin, through
``RunController``, ``ProcessInvocation``, ``genesis.runtime._freeze`` (wrapped
to count) and ``GenesisService``:

* frozen once (criteria 1 to 3): two invocations holding the same history event
  hold the same object; the deep-freezes applied to history entries number at
  most one per entry, live and after a resume; a resumed run sees the same
  history values as an uninterrupted one;
* still immutable (criteria 4 and 5): every entry an invocation holds refuses
  item assignment all the way down, whoever built the invocation, and a
  caller's later change to what it passed does not reach it;
* same bytes (criteria 6 and 7): event hashes, commit hashes, context hashes and
  final state equal the values recorded at b2e934d, before either performance
  change, in ``tests/fixtures/history_frozen_once/recorded.json``.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

RECORDED = Path(__file__).parent / "fixtures" / "history_frozen_once" / "recorded.json"
CLICKBAIT = Path(__file__).parent / "golden_studies" / "clickbait_mini"
CLICKBAIT_CONDITION = "governance-disclosed-peer-visibility-high"
CLICKBAIT_ROUNDS = 12
RUN_ID = "r"


# ---- a scripted offline run ------------------------------------------------


class _Executor:
    concurrent_safe = True

    def __init__(self, result: Callable[[Any], Any], seen: list[Any]) -> None:
        self.result = result
        self.seen = seen

    def execute(self, invocation: Any) -> Any:
        self.seen.append(invocation)
        return self.result(invocation)


def _emit(invocation: Any) -> Any:
    from genesis.runtime import ProcessResult

    actor = invocation.actor_ids[0]
    return ProcessResult(
        state_effects=[{"field": "n", "op": "increment", "value": 1}],
        events=(
            {
                "type": "said",
                "speaker": actor,
                "tags": [invocation.phase, [actor, "nested"]],
                "meta": {"seen": [len(invocation.event_history)], "inner": {"k": [1, 2]}},
            },
        ),
    )


def _read(invocation: Any) -> Any:
    from genesis.runtime import ProcessResult

    return ProcessResult()


# ``emit`` is a declared simultaneous batch of three actors, so its actors read a
# batch view; ``read`` runs after it alone, so it reads the live history. Both
# context policies admit the history, so it reaches every context hash.
_PROCESSES: list[dict[str, Any]] = [
    {
        "id": "emit",
        "repeat": True,
        "actors": ["a", "b", "c"],
        "state_effects": [{"field": "n", "op": "increment"}],
        "information_timing": {"mode": "simultaneous"},
        "context_policy": "seen",
    },
    {"id": "read", "repeat": True, "after": ["emit"], "context_policy": "seen"},
]


def _controller(
    db: Any, seen: list[Any], status: Callable[[], str] | None = None, *, policy: str = "seen"
) -> Any:
    from genesis.runtime import (
        ContextEngine,
        ExecutorRegistry,
        RunController,
        Scheduler,
        StateStore,
    )

    return RunController(
        Scheduler([{**process, "context_policy": policy} for process in _PROCESSES]),
        ExecutorRegistry({"emit": _Executor(_emit, seen), "read": _Executor(_read, seen)}),
        ContextEngine({"seen": {"allow": ["events", "state"]}, "state": {"allow": ["state"]}}),
        persistence=db,
        state_store=StateStore({"n": int}, {"n": 0}),
        status_provider=status,
    )


def _db(path: Path) -> Any:
    from genesis.persistence import PersistenceCoordinator

    path.mkdir(parents=True, exist_ok=True)
    return PersistenceCoordinator(path / "db.sqlite", path / "objects")


def _straight(path: Path, rounds: int, policy: str = "seen") -> tuple[Any, list[Any]]:
    db = _db(path)
    seen: list[Any] = []
    _controller(db, seen, policy=policy).run(RUN_ID, phase_limit=rounds)
    return db, seen


# The straight run commits, per round, three ``emit`` events and one ``read``.
# Pausing after five commits stops round 1's batch after its first actor, whose
# increment is committed, so the resumed controller rebuilds that batch's view
# as of the version the first actor recorded (CON-008).
_PAUSE_AFTER = 5


def _interrupted(
    path: Path,
    rounds: int,
    before_resume: Callable[[], None] | None = None,
    policy: str = "seen",
) -> tuple[Any, list[Any], list[Any]]:
    """Run until paused, then resume in a new controller: (db, first, resumed)."""
    db = _db(path)
    first: list[Any] = []

    def status() -> str:
        return "paused" if len(db.list_events(RUN_ID)) >= _PAUSE_AFTER else "running"

    _controller(db, first, status, policy=policy).run(RUN_ID, phase_limit=rounds)
    assert len(db.list_events(RUN_ID)) == _PAUSE_AFTER, "the run must stop part-way"
    if before_resume is not None:
        before_resume()
    resumed: list[Any] = []
    _controller(db, resumed, policy=policy).run(RUN_ID, phase_limit=rounds)
    return db, first, resumed


def _history_events(db: Any) -> int:
    return sum(len(event.get("events") or ()) for event in db.list_events(RUN_ID))


class _FreezeCounter:
    """Wraps ``genesis.runtime._freeze``, counting deep-freezes of history entries.

    The counting runs use the ``state`` context policy, which does not admit the
    history: a policy that admits it puts a plain copy of the history into the
    context, and freezing the context is out of this slice's scope.

    A history entry is recognised by the ``producer_event`` and
    ``producer_process`` keys the runtime adds when it appends it. Only a plain
    ``dict`` is counted: that is what ``_freeze`` deep-copies, while anything
    else it returns as it is.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import genesis.runtime as runtime

        self.per_entry: Counter[Any] = Counter()
        real = runtime._freeze

        def counting(value: Any) -> Any:
            if (
                isinstance(value, dict)
                and "producer_event" in value
                and "producer_process" in value
            ):
                self.per_entry[(value["producer_event"], _plain(value).__repr__())] += 1
            return real(value)

        monkeypatch.setattr(runtime, "_freeze", counting)

    @property
    def total(self) -> int:
        return sum(self.per_entry.values())


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def _history_of(invocations: list[Any]) -> dict[str, list[Any]]:
    """Each invocation's history as plain values, by invocation id (last attempt wins)."""
    return {
        invocation.invocation_id: _plain(invocation.event_history) for invocation in invocations
    }


# ---- frozen once -------------------------------------------------------------


def test_two_invocations_holding_the_same_history_event_hold_the_same_object(
    tmp_path: Path,
) -> None:
    """Criterion 1: a history event is frozen once and that object is handed on."""
    db, seen = _straight(tmp_path / "run", rounds=3)
    try:
        assert _history_events(db) == 9
        holders: dict[tuple[Any, int], list[Any]] = {}
        for invocation in seen:
            for position, entry in enumerate(invocation.event_history):
                holders.setdefault((entry["producer_event"], position), []).append(entry)
        assert len(holders) == 9
        shared = [entries for entries in holders.values() if len(entries) > 1]
        assert shared, "events must reach more than one later invocation"
        for entries in shared:
            assert all(entry is entries[0] for entry in entries), (
                "an invocation holds its own copy of a history event"
            )
    finally:
        db.close()


def test_history_entries_are_deep_frozen_at_most_once_each_as_the_run_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2: at R and 2R rounds, at most one deep-freeze per history event."""
    for rounds in (3, 6):
        counter = _FreezeCounter(monkeypatch)
        db, _seen = _straight(tmp_path / f"run-{rounds}", rounds=rounds, policy="state")
        try:
            entries = _history_events(db)
            assert entries == 3 * rounds
            assert counter.total <= entries, (
                f"{counter.total} deep-freezes of history entries for {entries} events "
                f"at {rounds} rounds"
            )
            assert max(counter.per_entry.values(), default=0) <= 1
        finally:
            db.close()
            monkeypatch.undo()


def test_a_resumed_controller_freezes_each_rebuilt_history_entry_at_most_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3(a): the rebuild of a resumed run freezes each entry once."""
    counters: list[_FreezeCounter] = []
    db, _first, resumed = _interrupted(
        tmp_path / "run",
        rounds=3,
        before_resume=lambda: counters.append(_FreezeCounter(monkeypatch)),
        policy="state",
    )
    try:
        assert resumed, "the resumed controller must run something"
        counter = counters[0]
        rebuilt = {
            event["event_id"]
            for event in db.list_events(RUN_ID)[:_PAUSE_AFTER]
            if event.get("events")
        }
        rebuilt_counts = {
            key: count for key, count in counter.per_entry.items() if key[0] in rebuilt
        }
        assert max(rebuilt_counts.values(), default=0) <= 1, (
            f"rebuilt history entries were deep-frozen up to "
            f"{max(rebuilt_counts.values())} times in the resumed controller"
        )
        assert counter.total <= _history_events(db)
    finally:
        db.close()


def test_a_resumed_run_sees_the_same_history_values_as_an_uninterrupted_one(
    tmp_path: Path,
) -> None:
    """Criterion 3(b): resuming changes no value an invocation's history shows."""
    straight_db, straight = _straight(tmp_path / "straight", rounds=3)
    db, first, resumed = _interrupted(tmp_path / "interrupted", rounds=3)
    try:
        expected = _history_of(straight)
        got = _history_of(first + resumed)
        assert set(got) == set(expected)
        assert got == expected
        # The resumed controller's own invocations, the rebuilt batch view's
        # among them, see what the straight run's saw.
        for invocation in resumed:
            assert _plain(invocation.event_history) == expected[invocation.invocation_id]
    finally:
        straight_db.close()
        db.close()


# ---- still immutable ---------------------------------------------------------


def _assert_deeply_frozen(value: Any) -> None:
    if isinstance(value, Mapping):
        assert not isinstance(value, dict), "a history mapping is a mutable dict"
        with pytest.raises(TypeError):
            value["producer_event"] = "changed"  # type: ignore[index]
        for item in value.values():
            _assert_deeply_frozen(item)
    else:
        assert not isinstance(value, list | set | dict), f"a mutable {type(value).__name__}"
        if isinstance(value, tuple):
            for item in value:
                _assert_deeply_frozen(item)


def test_every_history_entry_a_run_hands_out_is_deeply_immutable(tmp_path: Path) -> None:
    """Criterion 4: live path, resume rebuild and batch views, all the way down."""
    straight_db, straight = _straight(tmp_path / "straight", rounds=3)
    db, first, resumed = _interrupted(tmp_path / "interrupted", rounds=3)
    try:
        checked = 0
        for invocation in straight + first + resumed:
            assert isinstance(invocation.event_history, tuple)
            for entry in invocation.event_history:
                _assert_deeply_frozen(entry)
                assert isinstance(entry["tags"], tuple)
                assert isinstance(entry["tags"][1], tuple)
                assert isinstance(entry["meta"]["inner"]["k"], tuple)
                assert isinstance(entry["actor_ids"], tuple)
                checked += 1
        assert checked
        # The resumed controller handed out rebuilt entries, through the batch
        # view rebuilt as of the recorded version and through the live history.
        assert any(
            invocation.process_id == "emit" and invocation.event_history for invocation in resumed
        )
        assert any(invocation.process_id == "read" for invocation in resumed)
    finally:
        straight_db.close()
        db.close()


def _invocation(history: Any) -> Any:
    from genesis.runtime import ProcessInvocation

    return ProcessInvocation("inv", "run", "proc", event_history=history)


def test_an_invocation_built_from_plain_dicts_holds_deeply_frozen_copies() -> None:
    """Criterion 5: plain dicts passed by a caller are copied and deep-frozen."""
    entry = {
        "type": "said",
        "tags": [1, [2, 3]],
        "meta": {"k": [4]},
        "producer_event": "e1",
        "producer_process": "p",
    }
    expected = json.loads(json.dumps(entry))
    invocation = _invocation([entry])
    (held,) = invocation.event_history
    _assert_deeply_frozen(held)
    assert _plain(held) == expected
    entry["type"] = "changed"
    entry["tags"].append(9)
    entry["tags"][1].append(9)
    entry["meta"]["k"].append(9)
    entry["meta"]["new"] = 1
    assert _plain(invocation.event_history[0]) == expected


@pytest.mark.parametrize("looks_like_runtime", [False, True], ids=["caller", "runtime-keys"])
def test_an_invocation_built_from_a_callers_mapping_proxy_holds_its_own_frozen_copy(
    looks_like_runtime: bool,
) -> None:
    """Criterion 5: a caller's proxy over a dict it keeps, holding a list, is copied."""
    inner: dict[str, Any] = {"type": "said", "tags": [1, 2], "meta": {"k": [3]}}
    if looks_like_runtime:
        inner.update({"producer_event": "e1", "producer_process": "p", "actor_ids": ["a"]})
    expected = json.loads(json.dumps(inner))
    proxy = MappingProxyType(inner)
    invocation = _invocation((proxy,))
    (held,) = invocation.event_history
    _assert_deeply_frozen(held)
    assert _plain(held) == expected
    inner["type"] = "changed"
    inner["tags"].append(9)
    inner["meta"]["k"].append(9)
    inner["added"] = True
    assert _plain(invocation.event_history[0]) == expected


# ---- same bytes --------------------------------------------------------------


def _recorded() -> dict[str, Any]:
    return json.loads(RECORDED.read_text(encoding="utf-8"))


def _event_rows(db: Any, run_id: str) -> list[list[str]]:
    return [
        list(row)
        for row in db.connection.execute(
            "SELECT event_id, event_hash, commit_hash FROM events WHERE run_id = ? ORDER BY rowid",
            (run_id,),
        ).fetchall()
    ]


def clickbait_record(tmp_path: Path) -> dict[str, Any]:
    """The scaled clickbait_mini run's event rows and final state."""
    from genesis.service import GenesisService
    from tests.test_clickbait_end_to_end import _overrides

    workspace = tmp_path / "workspace"
    source = workspace / "studies" / "clickbait-mini"
    source.parent.mkdir(parents=True)
    shutil.copytree(CLICKBAIT, source)
    protocol = source / "protocol.yaml"
    text = protocol.read_text(encoding="utf-8")
    scaled = text.replace("end: 6,", f"end: {CLICKBAIT_ROUNDS},").replace(
        "at: 6}", f"at: {CLICKBAIT_ROUNDS}}}"
    )
    assert scaled != text and f"end: {CLICKBAIT_ROUNDS}" in scaled
    protocol.write_text(scaled, encoding="utf-8")
    service = GenesisService(workspace)
    try:
        build = service.compile_study("studies/clickbait-mini", "builds/clickbait-mini")
        run_id = "scaled-run"
        service.create_run(
            {
                "id": run_id,
                "study_id": "clickbait-mini",
                "build": build["path"],
                "condition_id": CLICKBAIT_CONDITION,
                "condition": {
                    "id": CLICKBAIT_CONDITION,
                    "factors": {"governance": "disclosed", "peer-visibility": "high"},
                },
                "replication": 1,
            }
        )
        result = service.execute_run(run_id, executor_overrides=_overrides())
        assert result["status"] == "completed"
        phases = {event.get("phase") for event in service.trace_run(run_id)}
        assert CLICKBAIT_ROUNDS in phases, "the run must reach its scaled last round"
        _version, state = service.persistence.latest_json_state(run_id)
        return {"events": _event_rows(service.persistence, run_id), "final_state": state}
    finally:
        service.close()


def batch_resume_record(tmp_path: Path) -> dict[str, Any]:
    """The interrupted-and-resumed batch run's hashes and final state."""
    return _batch_resume(tmp_path)[0]


def _batch_resume(tmp_path: Path) -> tuple[dict[str, Any], list[Any]]:
    db, _first, resumed = _interrupted(tmp_path / "batch", rounds=3)
    try:
        events = db.list_events(RUN_ID)
        _version, state = db.latest_json_state(RUN_ID)
        return {
            "context_hashes": [[event["event_id"], event["context_hash"]] for event in events],
            "view_state_versions": [
                [event["event_id"], event.get("view_state_version"), event.get("state_version")]
                for event in events
            ],
            "events": _event_rows(db, RUN_ID),
            "final_state": state,
        }, resumed
    finally:
        db.close()


def test_scaled_clickbait_mini_records_the_bytes_recorded_before_the_change(
    tmp_path: Path,
) -> None:
    """Criterion 6 (milestone completion criterion 3): 12 rounds, values from b2e934d."""
    recorded = _recorded()["clickbait_mini_12_rounds"]
    got = clickbait_record(tmp_path)
    assert len(got["events"]) == len(recorded["events"])
    assert got["events"] == recorded["events"]
    assert got["final_state"] == recorded["final_state"]


def test_a_simultaneous_and_resumed_batch_records_the_bytes_recorded_before_the_change(
    tmp_path: Path,
) -> None:
    """Criterion 7: context hashes, event hashes and final state as at b2e934d."""
    recorded = _recorded()["simultaneous_resumed_batch"]
    got, resumed = _batch_resume(tmp_path)
    # The resumed controller re-entered round 1's batch, whose first actor had
    # committed at version 5, and its remaining actors read the view rebuilt as
    # of version 4, the one the first actor recorded.
    assert [
        (invocation.process_id, invocation.phase, invocation.state_version)
        for invocation in resumed[:2]
    ] == [("emit", 1, 4), ("emit", 1, 4)]
    assert got["view_state_versions"] == recorded["view_state_versions"]
    assert got["context_hashes"] == recorded["context_hashes"]
    assert got["events"] == recorded["events"]
    assert got["final_state"] == recorded["final_state"]
