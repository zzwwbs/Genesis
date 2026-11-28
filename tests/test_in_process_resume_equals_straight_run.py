"""A same-process resume with a schedule request pending equals the straight run.

``tests/test_interrupted_run_equals_straight_run.py`` resumes through a fresh
controller, and ``tests/test_run_interruption.py`` resumes through the service
but with a study that emits no schedule request. This module covers the two
together: the service pauses a run while a request is committed but the turn it
requested is not, and the same ``GenesisService`` instance resumes it, through
``execute_run`` after a status pause and through ``resume_run`` after a provider
pause. Every pause point of the straight run is compared, not a hand-picked one.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from genesis.runtime import DeterministicExecutor, RuleExecutor
from genesis.service import GenesisService

STUDY_ID = "in-process-resume"
PROVIDER_DOWN = "PROVIDER_HTTP: provider returned HTTP 503 after 3 retries: down"


def _specification(requests: int, actors: list[str] | None) -> dict[str, Any]:
    """The study: ``write`` has already run where the request it receives names it.

    ``zsched`` emits one request per actor turn of ``write`` from its build
    executor, and ``zz-after`` is ordered after ``zsched``, so the straight run
    keeps going and the requested turn is taken in the next phase. ``zsched``
    also writes a nonconstant state value, so final-state equality checks a
    restored change rather than an unchanged initial value.
    """
    write: dict[str, Any] = {
        "id": "write",
        "executor": {"mode": "deterministic"},
        "context_policy": "none",
        "trigger": {"phase": 0},
    }
    if actors is not None:
        write["actors"] = list(actors)
    effects = [{"type": "schedule", "process_id": "write", "phase": 0}] * requests
    return {
        "id": STUDY_ID,
        "title": "an in-process resume with a schedule request",
        "models": [],
        "processes": [
            write,
            {
                "id": "zsched",
                "executor": {
                    "mode": "rule",
                    "parameters": {
                        "rules": [],
                        "default": {
                            "state_effects": {"x": 1},
                            "scheduling_effects": effects,
                        },
                    },
                },
                "context_policy": "none",
                "trigger": {"phase": 0},
                "state_effects": [{"field": "x"}],
            },
            {
                "id": "zz-after",
                "executor": {"mode": "deterministic"},
                "context_policy": "none",
                "dependencies": {"after": ["zsched"]},
            },
        ],
        "theory": {"theory_family": "exploratory"},
        "domain": {"states": [{"id": "x", "initial": 0, "value_type": "integer"}]},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
    }


def _compiled(
    tmp_path: Path, requests: int, actors: list[str] | None
) -> tuple[GenesisService, str, dict[str, Any]]:
    specification = _specification(requests, actors)
    service = GenesisService(tmp_path)
    draft = service.create_specification(specification)
    service.approve_specification(STUDY_ID, draft["version"], "researcher")
    build = service.compile_study(None, "builds/study", specification_id=STUDY_ID)["path"]
    return service, build, specification


def _build_executors(specification: Mapping[str, Any]) -> dict[str, Any]:
    """The executors the build would give each process, with no override."""
    executors: dict[str, Any] = {}
    for process in specification["processes"]:
        binding = process["executor"]
        if binding["mode"] == "rule":
            executors[process["id"]] = RuleExecutor(binding["parameters"])
        else:
            executors[process["id"]] = DeterministicExecutor(lambda _invocation: {})
    return executors


def _create_run(service: GenesisService, build: str, run_id: str) -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": build})


def _sequence(service: GenesisService, run_id: str) -> list[tuple[Any, ...]]:
    return [
        (event["process_id"], tuple(event.get("actors") or ()), event.get("phase"))
        for event in service.trace_run(run_id, evidence=False)
        if event.get("kind") != "process_failed"
    ]


def _state(service: GenesisService, run_id: str) -> dict[str, Any]:
    latest = service.persistence.latest_json_state(run_id)
    assert latest is not None
    return latest[1]


class _PauseControl:
    """Count executor turns and pause or raise on a chosen one.

    A status pause is taken on the turn that commits the k-th event: the
    controller polls the stored status before the next turn, so exactly k
    events are committed. A provider pause raises on the turn after k committed
    events, and that turn commits nothing.
    """

    def __init__(
        self,
        service: GenesisService,
        run_id: str,
        *,
        pause_after: int | None = None,
        raise_after: int | None = None,
    ) -> None:
        self.service = service
        self.run_id = run_id
        self.pause_after = pause_after
        self.raise_after = raise_after
        self.calls = 0
        self.raised_at: tuple[str, Any] | None = None

    def tick(self, invocation: Any) -> None:
        self.calls += 1
        if self.pause_after is not None and self.calls == self.pause_after:
            run = self.service.get_run(self.run_id)
            self.service.transition_run(self.run_id, "paused", run["version"])
        if self.raise_after is not None and self.calls == self.raise_after:
            self.raised_at = (invocation.process_id, invocation.phase)
            raise ValueError(PROVIDER_DOWN)


class _ControlledExecutor:
    def __init__(self, base: Any, control: _PauseControl) -> None:
        self.base = base
        self.control = control

    def execute(self, invocation: Any) -> Any:
        self.control.tick(invocation)
        return self.base.execute(invocation)


def _overrides(
    specification: Mapping[str, Any], control: _PauseControl
) -> dict[str, _ControlledExecutor]:
    return {
        process_id: _ControlledExecutor(executor, control)
        for process_id, executor in _build_executors(specification).items()
    }


def _pending_request_pause_points(sequence: list[tuple[Any, ...]]) -> set[int]:
    """Pause points at which the request is committed and its turn is not.

    A pause point ``k`` is a number of committed events, so with the schedule
    event at index ``s`` and the requested ``write`` turn at index ``w`` the
    request is open exactly for ``s + 1 <= k <= w``.
    """
    scheduled = next(index for index, event in enumerate(sequence) if event[0] == "zsched")
    requested = next(
        index for index in range(scheduled + 1, len(sequence)) if sequence[index][0] == "write"
    )
    return set(range(scheduled + 1, requested + 1))


def _assert_straight_run_has_a_requested_turn(
    sequence: list[tuple[Any, ...]], actors: list[str] | None
) -> None:
    write_phases = [event[2] for event in sequence if event[0] == "write"]
    declared_phase_turns = len(actors) if actors is not None else 1
    assert write_phases.count(0) == declared_phase_turns, write_phases
    assert [phase for phase in write_phases if phase > 0], (
        "the request must add a write turn the study would not take without it"
    )


@pytest.mark.parametrize(
    ("actors", "requests"),
    [(None, 1), (["w1", "w2"], 2)],
    ids=["single", "fanned-out"],
)
def test_a_status_pause_resumed_with_execute_run_equals_the_straight_run(
    tmp_path: Path, actors: list[str] | None, requests: int
) -> None:
    service, build, specification = _compiled(tmp_path, requests, actors)
    try:
        _create_run(service, build, "straight")
        assert service.execute_run("straight")["status"] == "completed"
        straight = _sequence(service, "straight")
        straight_state = _state(service, "straight")
        _assert_straight_run_has_a_requested_turn(straight, actors)
        pending = _pending_request_pause_points(straight)
        assert pending & set(range(1, len(straight))), "no pause point falls inside the request"

        for pause_after in range(1, len(straight)):
            run_id = f"status-{pause_after}"
            _create_run(service, build, run_id)
            control = _PauseControl(service, run_id, pause_after=pause_after)
            paused = service.execute_run(
                run_id, executor_overrides=_overrides(specification, control)
            )
            assert paused["status"] == "paused", f"status pause after {pause_after} event(s)"
            assert len(_sequence(service, run_id)) == pause_after

            resumed = service.execute_run(run_id)
            assert resumed["status"] == "completed", (
                f"status pause after {pause_after} event(s) did not complete"
            )
            assert _sequence(service, run_id) == straight, (
                f"status pause after {pause_after} event(s)"
            )
            assert _state(service, run_id) == straight_state, (
                f"status pause after {pause_after} event(s)"
            )
    finally:
        service.close()


@pytest.mark.parametrize(
    ("actors", "requests"),
    [(None, 1), (["w1", "w2"], 2)],
    ids=["single", "fanned-out"],
)
def test_a_provider_pause_resumed_with_resume_run_equals_the_straight_run(
    tmp_path: Path, actors: list[str] | None, requests: int
) -> None:
    service, build, specification = _compiled(tmp_path, requests, actors)
    try:
        _create_run(service, build, "straight")
        assert service.execute_run("straight")["status"] == "completed"
        straight = _sequence(service, "straight")
        straight_state = _state(service, "straight")
        _assert_straight_run_has_a_requested_turn(straight, actors)
        pending = _pending_request_pause_points(straight)
        assert pending & set(range(1, len(straight))), "no pause point falls inside the request"

        for committed in range(1, len(straight)):
            run_id = f"provider-{committed}"
            _create_run(service, build, run_id)
            control = _PauseControl(service, run_id, raise_after=committed + 1)
            paused = service.execute_run(
                run_id, executor_overrides=_overrides(specification, control)
            )
            assert paused["status"] == "paused", f"provider pause after {committed} event(s)"
            assert len(_sequence(service, run_id)) == committed
            paused_by = service.get_run(run_id)["executions"][-1]["paused_by"]
            assert (paused_by["process_id"], paused_by["phase"]) == control.raised_at

            resumed = service.resume_run(run_id)
            assert resumed["status"] == "completed", (
                f"provider pause after {committed} event(s) did not complete"
            )
            assert _sequence(service, run_id) == straight, (
                f"provider pause after {committed} event(s)"
            )
            assert _state(service, run_id) == straight_state, (
                f"provider pause after {committed} event(s)"
            )
    finally:
        service.close()
