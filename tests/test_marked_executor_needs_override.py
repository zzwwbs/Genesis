"""A marked process the caller does not supply is refused before the run starts.

Issue #293 (``guided-limits-early`` slice 4, ``marked-executor-needs-override``).
Compile accepts a ``deterministic`` process that declares work when its executor
is marked ``supplied_at_run_time: true``: the author's statement that the run
supplies the callable through ``executor_overrides``. Nothing checked that
statement at run time, so a run without the override completed and the marked
process silently wrote nothing. Every execution that is not under a replay plan
is now refused with ``RUN_EXECUTOR_NOT_SUPPLIED`` before it changes, naming each
unsupplied marked process. A replay is not refused, and a new replay child of a
build with a marked process records the processes in
``replay_unsupplied_processes``.

The entry points are ``GenesisService.execute_run``, ``resume_run``,
``execute_protocol``, ``replay_preview``, ``replay_run``, ``transition_run``,
``get_run``, ``trace_run``, ``persistence.latest_state``,
``POST /runs/{id}/execute``, ``POST /runs/{id}/resume`` and ``genesis.cli.main``
(``run`` and ``resume`` on an existing run). No provider is called.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.replay import ReplayMode
from genesis.service import GenesisService

CODE = "RUN_EXECUTOR_NOT_SUPPLIED"
STUDY = "marked-study"
RUN = "marked-run-7"
MARKED = {"mode": "deterministic", "supplied_at_run_time": True}
# Distinctive ids, so a message naming one cannot contain another by accident.
ALPHA = "alpha-rule"
BETA = "beta-rule"
UNKNOWN = "no-such-process"


# -- helpers --------------------------------------------------------------------


def _write_package(
    root: Path, processes: list[dict[str, Any]], *, branchable: bool = False
) -> Path:
    """A minimal package (after ``_write_package`` in test_inert_executor_refused).

    Two integer states, so two marked processes each have a field to set, over
    three rounds (phases 0, 1 and 2). With ``branchable`` the protocol declares
    a branchable factor ``policy``.
    """
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": STUDY}
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "start": 0, "end": 3}}
    if branchable:
        protocol["factors"] = [
            {"id": "policy", "levels": ["strict", "lenient"], "branchable": True}
        ]
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY},
        "theory": {"theory_family": "exploratory", "process_mappings": []},
        "domain": {
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 2},
                {"id": "tally", "value_type": "integer", "initial": 5},
            ],
            "visibility": [{"id": "ctx", "allow": ["counter", "tally"]}],
        },
        "protocol": protocol,
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": processes},
    }
    if branchable:
        # A marked process names the factor, so the two conditions differ.
        for process in processes:
            process["executor"].setdefault("parameters", {})["reads_condition"] = [
                "condition.factors.policy"
            ]
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    return source


def _process(pid: str, *, field: str | None = "counter", marked: bool = True) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": pid,
        "executor": dict(MARKED) if marked else {"mode": "deterministic"},
        "context_policy": "ctx",
        "trigger": {"phase": 0, "repeat": True},
    }
    if field is not None:
        process["state_effects"] = [{"field": field, "op": "set"}]
    return process


def _setter(field: str, value: int) -> Callable[[Any], dict[str, Any]]:
    return lambda _invocation: {field: value}


def _workspace(
    tmp_path: Path,
    processes: list[dict[str, Any]],
    *,
    run_id: str = RUN,
    branchable: bool = False,
) -> tuple[Path, GenesisService]:
    """A workspace with the package compiled and ``run_id`` created on it."""
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True, exist_ok=True)
    source = _write_package(workspace, processes, branchable=branchable)
    service = GenesisService(workspace)
    build = service.compile_study(source, "builds/marked")["path"]
    run: dict[str, Any] = {"id": run_id, "study_id": STUDY, "build": build}
    if branchable:
        run["condition_id"] = "strict"
        run["condition"] = {"id": "strict", "factors": {"policy": "strict"}}
    service.create_run(run)
    return workspace, service


def _one_marked(tmp_path: Path, **kwargs: Any) -> tuple[Path, GenesisService]:
    return _workspace(tmp_path, [_process(ALPHA)], **kwargs)


def _two_marked(tmp_path: Path, **kwargs: Any) -> tuple[Path, GenesisService]:
    return _workspace(
        tmp_path, [_process(ALPHA, field="counter"), _process(BETA, field="tally")], **kwargs
    )


def _record(service: GenesisService, run_id: str) -> tuple[Any, ...]:
    """What a refusal must leave as it was: the record and the run's ledger."""
    run = service.get_run(run_id)
    latest = service.persistence.latest_state(run_id)
    return (
        run["status"],
        run["version"],
        json.dumps(run.get("executions") or [], sort_keys=True, default=str),
        [dict(event) for event in service.trace_run(run_id, evidence=False)],
        service.persistence.event_marker(run_id),
        None if latest is None else hashlib.sha256(latest[1]).hexdigest(),
    )


def _state(service: GenesisService, run_id: str) -> dict[str, Any]:
    latest = service.persistence.latest_json_state(run_id)
    assert latest is not None
    return dict(latest[1])


def _refusal(call: Callable[[], Any]) -> str:
    with pytest.raises(ValueError) as raised:
        call()
    message = str(raised.value)
    assert message.startswith(f"{CODE}:"), message
    return message


@contextlib.contextmanager
def _stopping_deterministic(phase: int) -> Iterator[list[int]]:
    """The build's deterministic executor raises ``KeyboardInterrupt`` at ``phase``.

    As ``_stopping`` in test_interrupted_replay_child_resume: the run stops as a
    killed process leaves it, ``running``. The patch is undone on exit.
    """
    from genesis.runtime import DeterministicExecutor

    original = DeterministicExecutor.execute
    stops: list[int] = []

    def execute(self: Any, invocation: Any) -> Any:
        if int(invocation.phase) == phase:
            stops.append(int(invocation.phase))
            raise KeyboardInterrupt
        return original(self, invocation)

    DeterministicExecutor.execute = execute  # type: ignore[method-assign]
    try:
        yield stops
    finally:
        DeterministicExecutor.execute = original  # type: ignore[method-assign]


def _stopping_override(field: str, value: int, phase: int) -> Callable[[Any], dict[str, Any]]:
    """A supplied executor that stops the run, as a killed process would, at ``phase``."""

    def execute(invocation: Any) -> dict[str, Any]:
        if int(invocation.phase) == phase:
            raise KeyboardInterrupt
        return {field: value}

    return execute


def _children_of(service: GenesisService, run_id: str) -> list[str]:
    return [
        str(run["id"]) for run in service.list_runs() if str(run.get("replay_of") or "") == run_id
    ]


def _shape(service: GenesisService, run_id: str) -> list[tuple[Any, ...]]:
    """A run's committed events without their run-specific identities."""
    return [
        (event.get("kind"), event.get("process_id"), int(event.get("phase", 0)))
        for event in service.trace_run(run_id, evidence=False)
    ]


# -- criterion 1: the refusal, before the run changes -----------------------------


def test_an_unsupplied_marked_process_is_refused_before_the_run_changes(tmp_path: Path) -> None:
    """1: on the base the run completes and the marked process writes nothing."""
    _workspace_path, service = _one_marked(tmp_path)
    try:
        before = _record(service, RUN)
        message = _refusal(lambda: service.execute_run(RUN))
        assert RUN in message
        assert ALPHA in message
        assert "executor_overrides" in message
        assert _record(service, RUN) == before
        assert service.get_run(RUN)["status"] == "created"
    finally:
        service.close()


# -- criterion 2: only the unsupplied ids, sorted; unknown keys ignored ------------


def test_the_refusal_names_only_the_unsupplied_process(tmp_path: Path) -> None:
    _workspace_path, service = _two_marked(tmp_path)
    try:
        before = _record(service, RUN)
        message = _refusal(
            lambda: service.execute_run(RUN, executor_overrides={ALPHA: _setter("counter", 40)})
        )
        assert BETA in message
        assert ALPHA not in message
        assert _record(service, RUN) == before
    finally:
        service.close()


def test_the_refusal_names_every_unsupplied_process_in_sorted_order(tmp_path: Path) -> None:
    # Declared beta first, so the order in the message is the sort, not the build's.
    _workspace_path, service = _workspace(
        tmp_path, [_process(BETA, field="tally"), _process(ALPHA, field="counter")]
    )
    try:
        before = _record(service, RUN)
        message = _refusal(lambda: service.execute_run(RUN))
        assert ALPHA in message and BETA in message
        assert message.index(ALPHA) < message.index(BETA)
        assert _record(service, RUN) == before
    finally:
        service.close()


def test_an_override_for_an_unknown_id_supplies_nothing(tmp_path: Path) -> None:
    _workspace_path, service = _two_marked(tmp_path)
    try:
        before = _record(service, RUN)
        message = _refusal(
            lambda: service.execute_run(
                RUN,
                executor_overrides={
                    ALPHA: _setter("counter", 40),
                    UNKNOWN: _setter("counter", 1),
                },
            )
        )
        assert BETA in message
        assert ALPHA not in message
        assert UNKNOWN not in message
        assert _record(service, RUN) == before
    finally:
        service.close()


def test_with_both_supplied_and_an_unknown_key_the_run_completes(tmp_path: Path) -> None:
    """2 (pin): an unknown key causes no refusal of its own; both executors run."""
    _workspace_path, service = _two_marked(tmp_path)
    try:
        run = service.execute_run(
            RUN,
            executor_overrides={
                ALPHA: _setter("counter", 40),
                BETA: _setter("tally", 70),
                UNKNOWN: _setter("counter", 1),
            },
        )
        assert run["status"] == "completed"
        state = _state(service, RUN)
        assert state["counter"] == 40
        assert state["tally"] == 70
    finally:
        service.close()


# -- criterion 3: an unmarked build, and a supplied marked process, run as before --


@pytest.mark.parametrize("with_overrides", [False, True], ids=["no-overrides", "overrides"])
def test_a_build_with_no_marked_process_runs_as_before(
    tmp_path: Path, with_overrides: bool
) -> None:
    """3 (pin)."""
    _workspace_path, service = _workspace(tmp_path, [_process("watch", field=None, marked=False)])
    try:
        overrides = {"watch": _setter("counter", 9)} if with_overrides else None
        run = service.execute_run(RUN, executor_overrides=overrides)
        assert run["status"] == "completed"
    finally:
        service.close()


def test_a_supplied_marked_process_runs_the_supplied_executor(tmp_path: Path) -> None:
    """3 (pin), as test_inert_executor_refused criterion 7."""
    _workspace_path, service = _one_marked(tmp_path)
    try:
        run = service.execute_run(RUN, executor_overrides={ALPHA: _setter("counter", 40)})
        assert run["status"] == "completed"
        assert _state(service, RUN)["counter"] == 40
    finally:
        service.close()


# -- criterion 4: resume_run of a paused and of an interrupted run ------------------


def _interrupted(service: GenesisService) -> None:
    """``RUN`` executed with its supplied executor, stopped at phase 1: ``running``."""
    with pytest.raises(KeyboardInterrupt):
        service.execute_run(RUN, executor_overrides={ALPHA: _stopping_override("counter", 40, 1)})
    assert service.get_run(RUN)["status"] == "running"


@pytest.mark.parametrize("stopped", ["paused", "running"])
def test_resume_run_refuses_a_stopped_run_and_leaves_it_resumable(
    tmp_path: Path, stopped: str
) -> None:
    """4: on the base the resume completes the run with the inert executor."""
    workspace, service = _one_marked(tmp_path)
    try:
        _interrupted(service)
    finally:
        service.close()

    service = GenesisService(workspace)
    try:
        if stopped == "paused":
            service.transition_run(RUN, "paused", service.get_run(RUN)["version"])
        assert service.get_run(RUN)["status"] == stopped
        before = _record(service, RUN)
        message = _refusal(lambda: service.resume_run(RUN))
        assert ALPHA in message
        assert RUN in message
        assert _record(service, RUN) == before
        # Still resumable: supplied, the run continues and completes.
        run = service.execute_run(RUN, executor_overrides={ALPHA: _setter("counter", 40)})
        assert run["status"] == "completed"
        assert _state(service, RUN)["counter"] == 40
    finally:
        service.close()


# -- criterion 5: execute_protocol, every dispatch kind ---------------------------


_DISPATCH: dict[str, dict[str, Any]] = {
    "sequential": {},
    "threads": {"parallel": True, "max_workers": 2, "worker_kind": "thread"},
    "processes": {"parallel": True, "max_workers": 2, "worker_kind": "process"},
}


@pytest.mark.parametrize("dispatch", list(_DISPATCH))
def test_execute_protocol_dispatches_no_cell_to_its_first_event(
    tmp_path: Path, dispatch: str
) -> None:
    """5: on the base every cell completes."""
    _workspace_path, service = _one_marked(tmp_path)
    try:
        result = service.execute_protocol(RUN, replications=2, **_DISPATCH[dispatch])
        cells = list(result["runs"])
        assert len(cells) == 2
        assert sorted(result["failed_runs"]) == sorted(cells)
        for cell in cells:
            reason = str(result["failures"][cell])
            assert CODE in reason
            assert ALPHA in reason
            assert service.trace_run(cell, evidence=False) == []
            assert service.persistence.event_marker(cell)[0] == 0
            record = service.get_run(cell)
            assert record["status"] == "failed"
            assert CODE in json.dumps(record.get("executions") or [], default=str)
    finally:
        service.close()


# -- criterion 6: the routes and the CLI ------------------------------------------


def _paused_without_executing(service: GenesisService) -> None:
    service.transition_run(RUN, "paused", service.get_run(RUN)["version"])
    assert service.get_run(RUN)["status"] == "paused"


@pytest.mark.parametrize("route", ["execute", "resume"])
def test_the_routes_answer_with_the_refusal(tmp_path: Path, route: str) -> None:
    """6: on the base the route runs the marked process inert and answers 200."""
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    _workspace_path, service = _one_marked(tmp_path)
    try:
        if route == "resume":
            _paused_without_executing(service)
        before = _record(service, RUN)
        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        response = client.post(f"/runs/{RUN}/{route}")
        assert response.status_code >= 400, response.text
        assert CODE in response.text
        assert ALPHA in response.text
        assert _record(service, RUN) == before
    finally:
        service.close()


@pytest.mark.parametrize("command", ["run", "resume"])
def test_the_cli_exits_non_zero_and_prints_the_refusal(
    tmp_path: Path, command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """6: ``genesis run`` and ``genesis resume`` on an existing run."""
    from genesis.cli import main

    workspace, service = _one_marked(tmp_path)
    try:
        if command == "resume":
            _paused_without_executing(service)
        before = _record(service, RUN)
    finally:
        service.close()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exited:
        main([command, str(workspace), "--run-id", RUN])
    assert exited.value.code not in (0, None)
    captured = capsys.readouterr()
    printed = captured.out + captured.err
    assert CODE in printed
    assert ALPHA in printed

    service = GenesisService(workspace)
    try:
        assert _record(service, RUN) == before
    finally:
        service.close()


# -- criterion 7: a completed run is returned as it is ----------------------------


def test_a_completed_marked_run_is_returned_unchanged(tmp_path: Path) -> None:
    """7 (pin)."""
    _workspace_path, service = _one_marked(tmp_path)
    try:
        service.execute_run(RUN, executor_overrides={ALPHA: _setter("counter", 40)})
        before = _record(service, RUN)
        stored = service.get_run(RUN)
        assert stored["status"] == "completed"
        returned = service.execute_run(RUN)
        assert returned == stored
        assert _record(service, RUN) == before
    finally:
        service.close()


# -- criterion 8: a full replay of a marked build runs as it does today ------------


def _completed_source(service: GenesisService) -> None:
    run = service.execute_run(
        RUN,
        executor_overrides={ALPHA: _setter("counter", 40), BETA: _setter("tally", 70)},
    )
    assert run["status"] == "completed"


def test_a_full_replay_of_a_marked_build_is_not_refused(tmp_path: Path) -> None:
    """8 (pin): the child completes with the events and state it has on the base.

    The marked processes run the build's executor in the child, which writes
    nothing: the child's events follow the source's, and its state keeps the
    initial values where the source's supplied executors set them.
    """
    _workspace_path, service = _two_marked(tmp_path)
    try:
        _completed_source(service)
        assert _state(service, RUN)["counter"] == 40
        result = service.replay_run(RUN, mode=ReplayMode.FULL)
        child = str(result["run_id"])
        assert service.get_run(child)["status"] == "completed"
        assert _shape(service, child) == _shape(service, RUN)
        state = _state(service, child)
        assert state["counter"] == 2
        assert state["tally"] == 5
    finally:
        service.close()


# -- criterion 9: an interrupted partial or branch child continues -----------------

_BRANCH = {
    "overrides": {"policy": "lenient"},
    "justification": "branch the suffix under the lenient policy",
}


@pytest.mark.parametrize("mode", [ReplayMode.PARTIAL, ReplayMode.BRANCH], ids=["partial", "branch"])
def test_an_interrupted_replay_child_resumes_without_the_refusal(
    tmp_path: Path, mode: ReplayMode
) -> None:
    """9 (pin): the child is under a replay plan, so ``resume_run`` is not refused."""
    branch = mode == ReplayMode.BRANCH
    workspace, service = _two_marked(tmp_path, branchable=branch)
    kwargs: dict[str, Any] = dict(_BRANCH) if branch else {}
    try:
        _completed_source(service)
        before = set(_children_of(service, RUN))
        preview = service.replay_preview(RUN, mode=mode, boundary="phase:1", **kwargs)
        with _stopping_deterministic(phase=2) as stops:
            with pytest.raises(KeyboardInterrupt):
                service.replay_run(
                    RUN,
                    mode=mode,
                    boundary="phase:1",
                    preview_token=preview["preview_token"],
                    **kwargs,
                )
        assert stops
        (child,) = sorted(set(_children_of(service, RUN)) - before)
        assert service.get_run(child)["status"] == "running"
    finally:
        service.close()

    service = GenesisService(workspace)
    try:
        run = service.resume_run(child)
        assert run["status"] == "completed"
        assert service.get_run(child)["replay_mode"] == mode.value
    finally:
        service.close()


# -- criterion 10: the replay child records the unsupplied processes ----------------


def test_a_replay_child_records_the_unsupplied_processes(tmp_path: Path) -> None:
    """10: on the creating path and on the duplicate-request path."""
    # Declared beta first, so the recorded list is the sort, not the build's order.
    _workspace_path, service = _workspace(
        tmp_path, [_process(BETA, field="tally"), _process(ALPHA, field="counter")]
    )
    try:
        _completed_source(service)
        first = service.replay_run(RUN, mode=ReplayMode.FULL)
        child = str(first["run_id"])
        assert service.get_run(child)["replay_unsupplied_processes"] == [ALPHA, BETA]
        assert first["lineage"]["replay_unsupplied_processes"] == [ALPHA, BETA]

        again = service.replay_run(RUN, mode=ReplayMode.FULL)
        assert str(again["run_id"]) == child
        assert again["lineage"]["replay_unsupplied_processes"] == [ALPHA, BETA]
        assert service.get_run(child)["replay_unsupplied_processes"] == [ALPHA, BETA]
    finally:
        service.close()


def test_a_partial_replay_child_records_the_unsupplied_processes(tmp_path: Path) -> None:
    """10: a partial child is a new replay child as well."""
    _workspace_path, service = _two_marked(tmp_path)
    try:
        _completed_source(service)
        preview = service.replay_preview(RUN, mode=ReplayMode.PARTIAL, boundary="phase:1")
        result = service.replay_run(
            RUN,
            mode=ReplayMode.PARTIAL,
            boundary="phase:1",
            preview_token=preview["preview_token"],
        )
        child = str(result["run_id"])
        assert service.get_run(child)["replay_unsupplied_processes"] == [ALPHA, BETA]
        assert result["lineage"]["replay_unsupplied_processes"] == [ALPHA, BETA]
    finally:
        service.close()


def test_a_replay_of_an_unmarked_build_carries_neither_key(tmp_path: Path) -> None:
    """10 (pin)."""
    _workspace_path, service = _workspace(tmp_path, [_process("watch", field=None, marked=False)])
    try:
        assert service.execute_run(RUN)["status"] == "completed"
        first = service.replay_run(RUN, mode=ReplayMode.FULL)
        child = str(first["run_id"])
        assert "replay_unsupplied_processes" not in service.get_run(child)
        assert "replay_unsupplied_processes" not in first["lineage"]
        again = service.replay_run(RUN, mode=ReplayMode.FULL)
        assert str(again["run_id"]) == child
        assert "replay_unsupplied_processes" not in again["lineage"]
    finally:
        service.close()
