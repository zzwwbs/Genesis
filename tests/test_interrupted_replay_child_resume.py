"""An interrupted replay child is continued as a replay, or refused by name.

Issue #203 (``replay-boundaries`` slice 4, ``interrupted-replay-child-resume``):
``replay_run`` builds a replay child's recorded executors and attempt grants in
memory and stores neither. ``resume_run(child)`` (and ``execute_run``, the
``/resume`` and ``/execute`` routes and ``genesis resume``) called
``execute_run(child)`` with no overrides and no grants, so a child stopped
part-way called the provider for steps its source recorded, or failed at the
bare ``max_attempts`` before the attempt its source reached. A resumed child is
now given what ``replay_run`` gave it, rebuilt from its stored lineage and its
source's committed rows; when that cannot be done it is refused with
``REPLAY_RESUME_REFUSED`` before it changes.

A child is stopped as the Issue's reproduction stops it: the ``execute`` of
``_RecordedExecutor`` (full replay) or ``_SelectiveExecutor`` (partial and
branch replay) raises ``KeyboardInterrupt`` at a chosen invocation. The patch
is undone before the resume, and the resume runs in a new ``GenesisService`` on
the same workspace. The provider is the scripted one of
``tests/test_exhausted_actor_pauses.py``; ``_Script.prompts`` counts its calls.
Nothing leaves the machine.

The entry points are ``GenesisService.replay_preview``, ``replay_run``,
``resume_run``, ``execute_run``, ``transition_run``, ``get_run``,
``trace_run``, ``list_runs``, ``persistence.latest_state``,
``POST /runs/{id}/resume``, ``POST /runs/{id}/execute`` and
``genesis.cli.main``.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import service as service_module
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.test_exhausted_actor_pauses import (
    BAD,
    GOOD,
    RUN,
    _execute,
    _opener,
    _resume,
    _Script,
    _service,
)
from tests.test_partial_lineage_attempt_grants import _remove_run
from tests.test_partial_replay_attempt_grants import (
    PAUSED_ONCE,
    _assert_ids_unique,
    _attempts,
    _children_of,
    _final_state_digest,
    _marked_rows,
    _replay,
    _rounds_paused_in_round_1,
    _rounds_service,
    _snapshot,
)

ROOT = Path(__file__).resolve().parents[1]
CODE = "REPLAY_RESUME_REFUSED"
BRANCH = {
    "overrides": {"policy": "lenient"},
    "justification": "branch the suffix under the lenient policy",
}


# -- helpers --------------------------------------------------------------------


@contextlib.contextmanager
def _stopping(
    executor_class: type,
    *,
    phase: int,
    attempt: int | None = None,
    actor: str | None = None,
) -> Iterator[list[tuple[int, int]]]:
    """``executor_class.execute`` raises ``KeyboardInterrupt`` at one invocation.

    Yields the coordinates at which it raised; the patch is undone on exit.
    """
    original = executor_class.execute
    stops: list[tuple[int, int]] = []

    def execute(self: Any, invocation: Any) -> Any:
        if (
            int(invocation.phase) == phase
            and (attempt is None or int(invocation.attempt) == attempt)
            and (actor is None or actor in tuple(invocation.actor_ids or ()))
        ):
            stops.append((int(invocation.phase), int(invocation.attempt)))
            raise KeyboardInterrupt
        return original(self, invocation)

    executor_class.execute = execute  # type: ignore[method-assign]
    try:
        yield stops
    finally:
        executor_class.execute = original  # type: ignore[method-assign]


def _start_stopped_child(
    service: GenesisService,
    mode: ReplayMode,
    *,
    phase: int,
    attempt: int | None = None,
    actor: str | None = None,
    boundary: str | None = None,
    **kwargs: Any,
) -> str:
    """Start a replay of ``RUN`` and stop it at an invocation; the child id."""
    executor_class = (
        service_module._RecordedExecutor
        if mode == ReplayMode.FULL
        else service_module._SelectiveExecutor
    )
    before = set(_children_of(service, RUN))
    with _stopping(executor_class, phase=phase, attempt=attempt, actor=actor) as stops:
        with pytest.raises(KeyboardInterrupt):
            if mode == ReplayMode.FULL:
                service.replay_run(RUN, mode=ReplayMode.FULL)
            else:
                assert boundary is not None
                _replay(service, RUN, mode, boundary, **kwargs)
    assert len(stops) == 1, stops
    (child,) = sorted(set(_children_of(service, RUN)) - before)
    assert service.get_run(child)["status"] == "running"
    return child


def _record(service: GenesisService, run_id: str) -> tuple[Any, ...]:
    """What a refused resume must leave as it was."""
    run = service.get_run(run_id)
    return (
        run["status"],
        run["version"],
        json.dumps(run.get("executions") or [], sort_keys=True, default=str),
        [dict(event) for event in service.trace_run(run_id, evidence=False)],
    )


def _assert_as_recorded(
    service: GenesisService,
    script: _Script,
    child: str,
    source_digest: str,
) -> None:
    """The five properties the Issue calls **as recorded**."""
    assert service.get_run(child)["status"] == "completed"
    assert script.prompts == [], "a recorded invocation must not call the provider on resume"
    assert _final_state_digest(service, child) == source_digest
    assert _attempts(service, child, phase=0) == PAUSED_ONCE
    assert _attempts(service, child, phase=1) == [(1, "process_completed")]
    assert _marked_rows(service, child) == []
    _assert_ids_unique(service, child)


def _source(tmp_path: Path, script: _Script, **kwargs: Any) -> tuple[Path, GenesisService]:
    """``RUN`` over two rounds: round 1 pauses and is resumed, round 2 completes."""
    workspace = tmp_path / "ws"
    service = _rounds_service(workspace, **kwargs)
    _rounds_paused_in_round_1(service, script)
    script.reply = GOOD
    return workspace, service


def _resumed_in_a_new_service(
    workspace: Path,
    script: _Script,
    child: str,
    source_digest: str,
    source_before: tuple[Any, ...],
    resume: Callable[[GenesisService], Any] | None = None,
) -> None:
    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        if resume is None:
            service.resume_run(child)
        else:
            resume(service)
        _assert_as_recorded(service, script, child, source_digest)
        assert _snapshot(service, RUN) == source_before
    finally:
        service.close()


# -- criteria 1 and 2: a full replay child continues as a replay -----------------


def test_a_full_replay_child_stopped_at_phase_1_resumes_as_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1: on the base the resume calls the provider for the recorded phase-1 step."""
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        digest = _final_state_digest(service, RUN)
        before = _snapshot(service, RUN)
        child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
        assert _attempts(service, child, phase=0) == PAUSED_ONCE
    finally:
        service.close()

    _resumed_in_a_new_service(workspace, script, child, digest, before)


def test_a_full_replay_child_stopped_at_phase_0_attempt_3_resumes_under_its_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2: on the base the child fails with "no attempt left" at attempt 3."""
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        digest = _final_state_digest(service, RUN)
        before = _snapshot(service, RUN)
        child = _start_stopped_child(service, ReplayMode.FULL, phase=0, attempt=3)
        assert _attempts(service, child, phase=0) == [(1, "process_failed"), (2, "process_failed")]
    finally:
        service.close()

    _resumed_in_a_new_service(workspace, script, child, digest, before)


# -- criterion 3: every route that continues a run -------------------------------


def _by_execute_run(child: str) -> Callable[[GenesisService], Any]:
    return lambda service: service.execute_run(child)


def _by_route(route: str, child: str) -> Callable[[GenesisService], Any]:
    def call(service: GenesisService) -> Any:
        from fastapi.testclient import TestClient

        from genesis.app import create_app

        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        response = client.post(f"/runs/{child}/{route}")
        assert response.status_code == 200, response.text
        return response.json()

    return call


@pytest.mark.parametrize("entry", ["execute_run", "api_resume", "api_execute", "cli_resume"])
def test_a_full_replay_child_continued_by_each_route_is_as_recorded(
    entry: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3: ``execute_run``, ``POST /runs/{id}/resume`` (and ``/execute``), ``genesis resume``."""
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        digest = _final_state_digest(service, RUN)
        before = _snapshot(service, RUN)
        child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
    finally:
        service.close()

    if entry == "cli_resume":
        from genesis.cli import main

        script.prompts.clear()
        main(["resume", str(workspace), "--run-id", child])
        service = GenesisService(workspace)
        try:
            _assert_as_recorded(service, script, child, digest)
            assert _snapshot(service, RUN) == before
        finally:
            service.close()
        return

    resume = {
        "execute_run": _by_execute_run(child),
        "api_resume": _by_route("resume", child),
        "api_execute": _by_route("execute", child),
    }[entry]
    _resumed_in_a_new_service(workspace, script, child, digest, before, resume)


# -- criterion 4: a child paused from run control --------------------------------


def test_a_stopped_full_child_paused_from_run_control_resumes_as_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        digest = _final_state_digest(service, RUN)
        before = _snapshot(service, RUN)
        child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
    finally:
        service.close()

    service = GenesisService(workspace)
    try:
        version = service.get_run(child)["version"]
        service.transition_run(child, "paused", version)
        assert service.get_run(child)["status"] == "paused"
    finally:
        service.close()

    _resumed_in_a_new_service(workspace, script, child, digest, before)


# -- criterion 5: a resume that is itself stopped ----------------------------------


def test_a_resume_stopped_again_then_resumed_once_more_is_as_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        digest = _final_state_digest(service, RUN)
        before = _snapshot(service, RUN)
        child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
    finally:
        service.close()

    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        with _stopping(service_module._RecordedExecutor, phase=1) as stops:
            with pytest.raises(KeyboardInterrupt):
                service.resume_run(child)
        assert stops == [(1, 1)]
        assert service.get_run(child)["status"] == "running"
        assert script.prompts == []
    finally:
        service.close()

    _resumed_in_a_new_service(workspace, script, child, digest, before)


# -- criterion 6: a partial child with all of RUN frozen ----------------------------


def test_a_partial_child_with_the_whole_run_frozen_stopped_at_phase_1_resumes_as_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        digest = _final_state_digest(service, RUN)
        before = _snapshot(service, RUN)
        child = _start_stopped_child(service, ReplayMode.PARTIAL, phase=1, boundary="phase:2")
        assert _attempts(service, child, phase=0) == PAUSED_ONCE
    finally:
        service.close()

    _resumed_in_a_new_service(workspace, script, child, digest, before)


# -- criteria 7 and 8: the prefix from recordings, the suffix live ------------------


def _assert_prefix_recorded_suffix_live(
    workspace: Path, script: _Script, child: str, before: tuple[Any, ...]
) -> dict[str, Any]:
    script.reply = GOOD
    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        service.resume_run(child)
        record = service.get_run(child)
        assert record["status"] == "completed"
        assert _attempts(service, child, phase=0) == PAUSED_ONCE
        assert _attempts(service, child, phase=1) == [(1, "process_completed")]
        # One successful live invocation, in phase 1; none for phase 0.
        assert len(script.prompts) == 1, script.prompts
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
        assert _snapshot(service, RUN) == before
        return dict(record)
    finally:
        service.close()


def test_a_partial_child_stopped_in_its_prefix_resumes_it_from_recordings_and_runs_the_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """7."""
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        before = _snapshot(service, RUN)
        child = _start_stopped_child(
            service, ReplayMode.PARTIAL, phase=0, attempt=3, boundary="phase:1"
        )
    finally:
        service.close()

    _assert_prefix_recorded_suffix_live(workspace, script, child, before)


def test_a_branch_child_stopped_in_its_prefix_resumes_and_keeps_its_derived_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8."""
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script, branchable=True)
    try:
        before = _snapshot(service, RUN)
        child = _start_stopped_child(
            service, ReplayMode.BRANCH, phase=0, attempt=3, boundary="phase:1", **BRANCH
        )
        stored = service.get_run(child)
        condition = (stored["condition_id"], dict(stored["condition"]))
        assert condition[1]["factors"] == {"policy": "lenient"}
    finally:
        service.close()

    record = _assert_prefix_recorded_suffix_live(workspace, script, child, before)
    assert (record["condition_id"], dict(record["condition"])) == condition
    assert record["replay_mode"] == ReplayMode.BRANCH.value


# -- criterion 9 (pin): a live suffix paused on output_invalid ---------------------


def test_a_partial_child_whose_live_suffix_paused_on_invalid_output_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        before = _snapshot(service, RUN)
        script.reply = BAD
        before_children = set(_children_of(service, RUN))
        with contextlib.suppress(Exception):
            _replay(service, RUN, ReplayMode.PARTIAL, "phase:1")
        (child,) = sorted(set(_children_of(service, RUN)) - before_children)
        assert service.get_run(child)["status"] == "paused"
        first_phase_0 = _attempts(service, child, phase=0)
        assert first_phase_0 == PAUSED_ONCE
        assert _attempts(service, child, phase=1) == [(1, "process_failed"), (2, "process_failed")]
    finally:
        service.close()

    script.reply = GOOD
    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        assert _resume(service, child) == "completed"
        assert _attempts(service, child, phase=0) == first_phase_0
        assert _attempts(service, child, phase=1) == PAUSED_ONCE
        marked = _marked_rows(service, child)
        assert [(int(e["phase"]), int(e["attempt"])) for e in marked] == [(1, 2)]
        # Phase 1's attempt 3 only: phase 0 makes no call.
        assert len(script.prompts) == 1, script.prompts
        _assert_ids_unique(service, child)
        assert _snapshot(service, RUN) == before
    finally:
        service.close()


# -- criterion 10: the source advanced after the child was made ---------------------


def test_a_child_of_a_source_that_was_resumed_after_it_continues_from_the_new_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#82 criterion 6(b)'s source, dispatched serially, left paused, then resumed."""
    script = _opener(monkeypatch)
    script.reply = lambda prompt: BAD if "actor-bad" in prompt else GOOD
    workspace = tmp_path / "ws"
    service = _service(workspace, actors=["actor-ok", "actor-bad"])
    try:
        assert _execute(service) == "paused"
        assert _attempts(service, RUN, actor="actor-ok") == [(1, "process_completed")]
        assert _attempts(service, RUN, actor="actor-bad") == [
            (1, "process_failed"),
            (2, "process_failed"),
        ]
        child = _start_stopped_child(
            service, ReplayMode.FULL, phase=0, attempt=3, actor="actor-bad"
        )
        assert _attempts(service, child, actor="actor-bad") == [
            (1, "process_failed"),
            (2, "process_failed"),
        ]
        script.reply = GOOD
        assert _resume(service, RUN) == "completed"
        assert _attempts(service, RUN, actor="actor-bad") == PAUSED_ONCE
        digest = _final_state_digest(service, RUN)
    finally:
        service.close()

    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        with contextlib.suppress(Exception):
            service.resume_run(child)
        assert service.get_run(child)["status"] == "completed"
        assert script.prompts == []
        assert _final_state_digest(service, child) == digest
        assert _attempts(service, child, actor="actor-bad") == PAUSED_ONCE
        assert _attempts(service, child, actor="actor-ok") == [(1, "process_completed")]
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
    finally:
        service.close()


# -- criterion 11 (pin): a repeated replay_run of a running child -------------------


def test_a_repeated_full_replay_of_a_stopped_child_returns_it_and_executes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        child = _start_stopped_child(service, ReplayMode.FULL, phase=0, attempt=3)
    finally:
        service.close()

    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        before = _record(service, child)
        again = service.replay_run(RUN, mode=ReplayMode.FULL)
        assert again["run_id"] == child
        assert service.get_run(child)["status"] == "running"
        assert _record(service, child) == before
        assert script.prompts == []
    finally:
        service.close()


# -- criterion 12: the source is not in the workspace -------------------------------


def _assert_refused(
    service: GenesisService,
    script: _Script,
    child: str,
    call: Callable[[], Any],
    *,
    source: str = RUN,
) -> str:
    before = _record(service, child)
    script.prompts.clear()
    with pytest.raises(ValueError) as raised:
        call()
    message = str(raised.value)
    assert message.startswith(CODE), message
    assert script.prompts == []
    assert _record(service, child) == before
    return message


def _assert_names_child_and_source(message: str, child: str) -> None:
    assert f"'{child}'" in message, message
    assert f"'{RUN}'" in message, message
    assert "restore or import" in message, message
    assert "resume" in message, message


@pytest.mark.parametrize("shape", ["full_phase_1", "partial_phase_0", "full_paused"])
def test_a_child_whose_source_is_gone_is_refused_by_name_and_left_as_it_was(
    shape: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        if shape == "partial_phase_0":
            child = _start_stopped_child(
                service, ReplayMode.PARTIAL, phase=0, attempt=3, boundary="phase:1"
            )
        else:
            child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
        if shape == "full_paused":
            service.transition_run(child, "paused", service.get_run(child)["version"])
        expected = "paused" if shape == "full_paused" else "running"
        _remove_run(service, RUN)
    finally:
        service.close()

    service = GenesisService(workspace)
    try:
        for call in (lambda: service.resume_run(child), lambda: service.execute_run(child)):
            message = _assert_refused(service, script, child, call)
            _assert_names_child_and_source(message, child)
            assert service.get_run(child)["status"] == expected
    finally:
        service.close()


def test_the_cli_prints_the_refusal_line_for_a_child_whose_source_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from genesis.cli import main

    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
        _remove_run(service, RUN)
        before = _record(service, child)
    finally:
        service.close()
    script.prompts.clear()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exited:
        main(["resume", str(workspace), "--run-id", child])

    assert exited.value.code == 1
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith(CODE), err
    assert "Traceback" not in err
    assert script.prompts == []
    service = GenesisService(workspace)
    try:
        assert _record(service, child) == before
    finally:
        service.close()


# -- criterion 13: the stored record does not resolve -------------------------------


def _wrapped(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, child: str, change: str
) -> Callable[..., dict[str, Any]]:
    """Make ``service.get_run`` return ``child``'s record with one field changed."""
    real_get_run = service.get_run

    def get_run(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        record = dict(real_get_run(run_id, *args, **kwargs))
        if run_id == child:
            if change == "boundary":
                record["replay_boundary"] = "event:no-such-event-in-the-source"
            elif change == "mode_absent":
                record.pop("replay_mode", None)
            elif change == "mode_unknown":
                record["replay_mode"] = "sideways"
            elif change == "mode_artifact":
                record["replay_mode"] = ReplayMode.ARTIFACT.value
        return record

    monkeypatch.setattr(service, "get_run", get_run)
    return real_get_run


@pytest.mark.parametrize("change", ["boundary", "mode_absent", "mode_unknown", "mode_artifact"])
def test_a_child_whose_stored_record_does_not_resolve_is_refused_before_it_changes(
    change: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """13 (a)-(d); ``replay_of`` still names ``RUN``, which is present."""
    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        if change == "boundary":
            child = _start_stopped_child(service, ReplayMode.PARTIAL, phase=1, boundary="phase:2")
        else:
            child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
        source_before = _snapshot(service, RUN)
    finally:
        service.close()

    service = GenesisService(workspace)
    try:
        real_get_run = _wrapped(service, monkeypatch, child, change)
        assert service.get_run(child)["replay_of"] == RUN
        for name in ("resume_run", "execute_run"):
            before = _record(service, child)
            real_before = (
                real_get_run(child)["status"],
                real_get_run(child)["version"],
                json.dumps(real_get_run(child).get("executions") or [], default=str),
            )
            script.prompts.clear()
            with pytest.raises(ValueError) as raised:
                getattr(service, name)(child)
            message = str(raised.value)
            assert message.startswith(CODE), message
            assert script.prompts == []
            assert _record(service, child) == before
            assert (
                real_get_run(child)["status"],
                real_get_run(child)["version"],
                json.dumps(real_get_run(child).get("executions") or [], default=str),
            ) == real_before
            assert real_get_run(child)["status"] == "running"
        assert _snapshot(service, RUN) == source_before
    finally:
        service.close()


# -- criterion 14: nothing else changes (pins) ---------------------------------------


def _uninterrupted(service: GenesisService, mode: ReplayMode) -> str:
    if mode == ReplayMode.FULL:
        return str(service.replay_run(RUN, mode=ReplayMode.FULL)["run_id"])
    kwargs = BRANCH if mode == ReplayMode.BRANCH else {}
    return str(_replay(service, RUN, mode, "phase:1", **kwargs)["run_id"])


# The child ids the base derives for these requests (RPL-T06).
UNINTERRUPTED_IDS = {
    ReplayMode.FULL: f"{RUN}-replay-567fc7f5808c",
    ReplayMode.PARTIAL: f"{RUN}-replay-db19405a6f95",
    ReplayMode.BRANCH: f"{RUN}-replay-af68b63f829c",
}


@pytest.mark.parametrize("mode", [ReplayMode.FULL, ReplayMode.PARTIAL, ReplayMode.BRANCH])
def test_an_uninterrupted_replay_gives_the_same_child_ledger_and_digest(
    mode: ReplayMode, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    _workspace, service = _source(tmp_path, script, branchable=mode == ReplayMode.BRANCH)
    try:
        digest = _final_state_digest(service, RUN)
        before = _snapshot(service, RUN)
        script.prompts.clear()
        child = _uninterrupted(service, mode)
        expected_id = UNINTERRUPTED_IDS[mode]
        assert child == expected_id
        assert service.get_run(child)["status"] == "completed"
        assert _attempts(service, child, phase=0) == PAUSED_ONCE
        assert _attempts(service, child, phase=1) == [(1, "process_completed")]
        if mode == ReplayMode.FULL:
            assert script.prompts == []
            assert _final_state_digest(service, child) == digest
        elif mode == ReplayMode.PARTIAL:
            assert len(script.prompts) == 1, script.prompts
            assert _final_state_digest(service, child) == digest
        else:
            assert len(script.prompts) == 1, script.prompts
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
        assert _snapshot(service, RUN) == before
    finally:
        service.close()


def test_the_duplicate_request_runs_a_created_child_with_the_replay_executors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    _workspace, service = _source(tmp_path, script)
    try:
        digest = _final_state_digest(service, RUN)
        real_execute_run = service.execute_run
        monkeypatch.setattr(service, "execute_run", lambda *_a, **_k: {})
        child = str(service.replay_run(RUN, mode=ReplayMode.FULL)["run_id"])
        assert service.get_run(child)["status"] == "created"
        monkeypatch.setattr(service, "execute_run", real_execute_run)
        script.prompts.clear()

        again = service.replay_run(RUN, mode=ReplayMode.FULL)

        assert again["run_id"] == child
        _assert_as_recorded(service, script, child, digest)
    finally:
        service.close()


def test_a_run_with_no_replay_of_resumes_with_its_live_executors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace = tmp_path / "ws"
    service = _rounds_service(workspace)
    try:
        script.reply = BAD
        assert _execute(service) == "paused"
    finally:
        service.close()

    script.reply = GOOD
    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        assert _resume(service) == "completed"
        assert len(script.prompts) == 2, script.prompts
        assert _attempts(service, RUN, phase=0) == PAUSED_ONCE
        assert _attempts(service, RUN, phase=1) == [(1, "process_completed")]
    finally:
        service.close()


def test_caller_supplied_executor_overrides_are_used_as_given_for_a_replay_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also for a child whose stored mode would be refused without them (13)."""
    from genesis.runtime import ProcessResult

    script = _opener(monkeypatch)
    workspace, service = _source(tmp_path, script)
    try:
        recorded = [
            artifact["payload"]
            for artifact in service.artifacts_for_run(RUN)
            if isinstance(artifact.get("payload"), dict)
            and artifact["payload"].get("process_id") == "respond"
            and int(artifact["payload"].get("phase", 0)) == 1
        ]
        assert len(recorded) == 1
        outputs = dict(recorded[0]["outputs"])
        child = _start_stopped_child(service, ReplayMode.FULL, phase=1)
    finally:
        service.close()

    class _Given:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def execute(self, invocation: Any) -> Any:
            self.calls.append((int(invocation.phase), int(invocation.attempt)))
            return ProcessResult(outputs=dict(outputs))

    given = _Given()
    script.prompts.clear()
    service = GenesisService(workspace)
    try:
        _wrapped(service, monkeypatch, child, "mode_unknown")
        service.execute_run(child, executor_overrides={"respond": given})
        assert given.calls == [(1, 1)]
        assert script.prompts == []
        assert service.get_run(child)["status"] == "completed"
    finally:
        service.close()


def test_a_failed_replay_child_is_refused_by_resume_with_run_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.reply = lambda prompt: BAD if "actor-bad" in prompt else GOOD
    workspace = tmp_path / "ws"
    service = _service(workspace, actors=["actor-ok", "actor-bad"])
    try:
        assert _execute(service) == "paused"
        before = set(_children_of(service, RUN))
        with pytest.raises(ValueError):
            service.replay_run(RUN, mode=ReplayMode.FULL)
        (child,) = sorted(set(_children_of(service, RUN)) - before)
        assert service.get_run(child)["status"] == "failed"
    finally:
        service.close()

    service = GenesisService(workspace)
    try:
        with pytest.raises(ValueError, match="RUN_TRANSITION"):
            service.resume_run(child)
        assert service.get_run(child)["status"] == "failed"
    finally:
        service.close()


def test_a_resume_of_a_child_this_process_is_executing_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    _workspace, service = _source(tmp_path, script)
    try:
        refusals: list[str] = []
        original = service_module._RecordedExecutor.execute

        def execute(self: Any, invocation: Any) -> Any:
            if not refusals:
                (child,) = _children_of(service, RUN)
                try:
                    service.resume_run(child)
                except ValueError as exc:
                    refusals.append(str(exc))
            return original(self, invocation)

        monkeypatch.setattr(service_module._RecordedExecutor, "execute", execute)
        child = str(service.replay_run(RUN, mode=ReplayMode.FULL)["run_id"])
        assert len(refusals) == 1
        assert refusals[0].startswith("RUN_ALREADY_EXECUTING"), refusals
        assert service.get_run(child)["status"] == "completed"
    finally:
        service.close()


# -- criterion 15: the pages name the refusal -----------------------------------------


def test_the_architecture_replay_section_names_the_resume_refusal() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    section = page.read_text(encoding="utf-8").split("### 5.5", 1)[1].split("\n### ", 1)[0]
    assert CODE in section


def test_the_readme_resume_text_names_the_resume_refusal() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if CODE in line]
    assert lines, "README.md does not name " + CODE
    assert any("resum" in line.lower() and "replay" in line.lower() for line in lines), lines
