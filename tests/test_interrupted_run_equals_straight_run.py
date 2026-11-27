"""A run must not depend on where it was interrupted, or on how many calls ran at once.

Found by the 2026-11-20 review, each reproduced before these tests were written:

* a concurrent batch whose last actor landed exactly on the event cap reported
  the run as finished naturally, while the serial path reported the cap;
* a resumed controller re-derived whether an occurrence had finished from the
  state as it is *now*, so a process drawing its actors from a state that later
  grew ran a second time, and one that drew nobody ran when it never would have;
* a schedule request for a process that had already run in the phase it names
  was carried to the next phase by a straight run and lost by a resumed one;
* a delayed dependency cycle bootstrapped only in round 0, so a protocol whose
  time model starts at 1 executed nothing and reported ``completed``;
* a resumed run recorded a different feedback parent than a straight run when
  the producer rewrote a value without changing it;
* distinct factor levels collapsed into one condition id.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from genesis.persistence import PersistenceCoordinator
from genesis.runtime import (
    ContextEngine,
    ExecutorRegistry,
    ProcessResult,
    RunController,
    Scheduler,
    StateStore,
    expand_protocol_conditions,
)

NONE = {"context_policy": "none"}


class _Executor:
    concurrent_safe = True

    def __init__(self, result: Callable[[Any], Any] | None = None) -> None:
        self.result = result

    def execute(self, invocation: Any) -> Any:
        return self.result(invocation) if self.result else ProcessResult()


def _controller(
    processes: list[dict[str, Any]],
    executors: dict[str, Any],
    schema: dict[str, type],
    initial: dict[str, Any],
    *,
    db: Any = None,
    status: Callable[[], str] | None = None,
    max_concurrency: dict[str, int] | None = None,
) -> RunController:
    return RunController(
        Scheduler(processes),
        ExecutorRegistry(executors),
        ContextEngine({"none": {"allow": []}}),
        persistence=db,
        state_store=StateStore(schema, dict(initial)),
        status_provider=status,
        max_concurrency=max_concurrency or {},
    )


def _sequence(db: Any, extra: tuple[str, ...] = ()) -> list[tuple[Any, ...]]:
    return [
        (
            event["process_id"],
            tuple(event.get("actors") or ()),
            event.get("phase"),
            *[event.get(key) for key in extra],
        )
        for event in db.list_events("r")
        if event.get("kind") != "process_failed"
    ]


def _assert_every_pause_point_matches(
    tmp: Path,
    processes: list[dict[str, Any]],
    executors: Callable[[], dict[str, Any]],
    schema: dict[str, type],
    initial: dict[str, Any],
    phases: int,
    extra: tuple[str, ...] = (),
) -> None:
    db = PersistenceCoordinator(tmp / "straight.db", tmp / "straight-objects")
    try:
        _controller(processes, executors(), schema, initial, db=db).run("r", phase_limit=phases)
        straight = _sequence(db, extra)
    finally:
        db.close()
    assert straight, "the straight run must do something for the comparison to mean anything"
    for pause_at in range(1, len(straight)):
        db = PersistenceCoordinator(tmp / f"p{pause_at}.db", tmp / f"p{pause_at}-objects")
        try:

            def status(db: Any = db, pause_at: int = pause_at) -> str:
                return "paused" if len(db.list_events("r")) >= pause_at else "running"

            _controller(processes, executors(), schema, initial, db=db, status=status).run(
                "r", phase_limit=phases
            )
            _controller(processes, executors(), schema, initial, db=db).run("r", phase_limit=phases)
            assert _sequence(db, extra) == straight, f"paused after {pause_at} event(s)"
        finally:
            db.close()


@pytest.mark.parametrize("limit", [1, 2])
def test_a_batch_that_ends_on_the_event_cap_says_the_cap_stopped_it(limit: int) -> None:
    """`zz-after` and every later phase never ran, so the run was cut, not finished."""
    controller = _controller(
        [
            {
                "id": "write",
                "actors": ["w1", "w2", "w3"],
                "executor": {"mode": "generative"},
                "information_timing": {"mode": "simultaneous"},
                **NONE,
            },
            {"id": "zz-after", "after": ["write"], **NONE},
        ],
        {"write": _Executor(), "zz-after": _Executor()},
        {"x": int},
        {"x": 0},
        max_concurrency={"write": limit},
    )
    executed = controller.run("r", phase_limit=3, max_events=3)
    assert executed == ["write", "write", "write"]
    assert controller.budget_exhausted is True


def test_a_process_whose_actor_source_later_grows_is_not_rerun_on_resume(tmp_path: Path) -> None:
    def executors() -> dict[str, Any]:
        return {
            "enrol": _Executor(),
            "grow": _Executor(lambda _i: ProcessResult(state_effects={"roster": ["a", "b"]})),
            "tail": _Executor(),
        }

    _assert_every_pause_point_matches(
        tmp_path,
        [
            {"id": "enrol", "actors": {"source": "roster", "fan_out": False}, **NONE},
            {"id": "grow", "trigger": {"phase": 1}, "state_effects": ["roster"], **NONE},
            {"id": "tail", "trigger": {"phase": 2}, **NONE},
        ],
        executors,
        {"roster": list},
        {"roster": ["a"]},
        phases=3,
    )


def test_an_occurrence_that_drew_no_actors_stays_finished_on_resume(tmp_path: Path) -> None:
    def executors() -> dict[str, Any]:
        return {
            "aa-enrol": _Executor(),
            "grow": _Executor(lambda _i: ProcessResult(state_effects={"roster": ["a"]})),
            "tail": _Executor(),
        }

    _assert_every_pause_point_matches(
        tmp_path,
        [
            {"id": "aa-enrol", "actors": {"source": "roster"}, **NONE},
            {"id": "grow", "state_effects": ["roster"], **NONE},
            {"id": "tail", "trigger": {"phase": 1}, **NONE},
        ],
        executors,
        {"roster": list},
        {"roster": []},
        phases=2,
    )


@pytest.mark.parametrize(
    ("actors", "requests"),
    [(None, 1), (["w1", "w2"], 2)],
    ids=["single", "fanned-out"],
)
def test_a_schedule_request_for_a_process_that_already_ran_survives_a_resume(
    tmp_path: Path, actors: list[str] | None, requests: int
) -> None:
    effects = [{"type": "schedule", "process_id": "write", "phase": 0}] * requests

    def executors() -> dict[str, Any]:
        return {
            "write": _Executor(),
            "zsched": _Executor(lambda _i: ProcessResult(scheduling_effects=list(effects))),
            "zz-tail": _Executor(),
        }

    write: dict[str, Any] = {"id": "write", **NONE}
    if actors:
        write["actors"] = actors
    _assert_every_pause_point_matches(
        tmp_path,
        [write, {"id": "zsched", **NONE}, {"id": "zz-tail", "after": ["zsched"], **NONE}],
        executors,
        {"x": int},
        {"x": 0},
        phases=3,
    )


def test_a_rewritten_but_unchanged_value_has_the_same_feedback_parent_after_resume(
    tmp_path: Path,
) -> None:
    def executors() -> dict[str, Any]:
        return {"w": _Executor(lambda _i: ProcessResult(outputs={"x": 1})), "c": _Executor()}

    _assert_every_pause_point_matches(
        tmp_path,
        [
            {"id": "w", "repeat": True, "state_effects": ["x"], **NONE},
            {
                "id": "c",
                "repeat": True,
                "after": ["w"],
                "theory_feedback": [{"context_slot": "prev", "source": "x", "lag_rounds": 1}],
                **NONE,
            },
        ],
        executors,
        {"x": int},
        {"x": 0},
        phases=4,
        extra=("parent_events",),
    )


@pytest.mark.parametrize("start", [0, 1])
def test_a_delayed_cycle_starts_in_the_protocol_s_first_round(start: int) -> None:
    controller = _controller(
        [
            {
                "id": "a",
                "repeat": True,
                "dependencies": {"after": ["b"], "delay": {"rounds": 1}},
                **NONE,
            },
            {"id": "b", "repeat": True, "dependencies": {"after": ["a"]}, **NONE},
        ],
        {"a": _Executor(), "b": _Executor()},
        {"x": int},
        {"x": 0},
    )
    executed = controller.run("r", phase_start=start, phase_end=3)
    assert executed == ["a", "b"] * (3 - start + 1)


def test_signed_factor_levels_get_distinct_condition_ids() -> None:
    conditions = expand_protocol_conditions({"factors": [{"id": "shift", "levels": [-1, 0, 1]}]})
    ids = [condition["id"] for condition in conditions]
    assert len(set(ids)) == 3, ids


@pytest.mark.parametrize("levels", [[0.5, "0-5"], [True, "true"]])
def test_levels_that_cannot_be_told_apart_in_an_id_are_refused(levels: list[Any]) -> None:
    with pytest.raises(ValueError, match="CONDITION_ID_COLLISION"):
        expand_protocol_conditions({"factors": [{"id": "p", "levels": levels}]})
