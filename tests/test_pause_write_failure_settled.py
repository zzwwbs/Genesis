"""A run that pauses itself ends ``paused`` with its reason, or ``failed`` naming it.

Issue #197 (milestone ``replay-boundaries``, slice ``pause-write-failure-settled``):
when a run paused itself on a provider condition and the write recording the
pause failed, ``_PauseTransitionFailed`` left the run ``running`` with no process
executing it, and run control, ``resume`` and the CLI each read a different
state. The pause's reason and its ``paused`` status are now written in one
transaction; a pause write that fails is followed by one ``fail_run`` whose
``failed_by`` names the pause, and a rejected pause write writes nothing more.

Storage failures are injected at the persistence's connection, as
``tests/test_failure_recorded.py`` injects them: the pause write is the
``UPDATE runs`` whose record has ``"status":"paused"``, so no test names the new
persistence method. Another writer acts right after the paused branch of
``GenesisService._dispatch_run`` reads the run. Runs are built with scripted
executors (``executor_overrides``) or a faked ``providers._OPENER.open``, as in
``tests/test_exhausted_actor_pauses.py``. Nothing leaves the machine.

The tests of criteria 2 to 4 live in ``tests/test_failure_recorded.py``, where
they replace the test that pinned the defect.
"""

from __future__ import annotations

import copy
import io
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.test_failure_recorded import (
    CREDIT,
    RUN,
    _assert_iso,
    _execute,
    _executions,
    _failed_by,
    _failed_transitions,
    _no_failed_by,
    _no_paused_by,
    _raising,
    _refuse_pause_writes,
    _run_failed,
    _sets_paused,
    _tables,
)

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "RUN_PAUSE_NOT_RECORDED:"
# The keys and values a provider credit pause records today (``at`` aside).
CREDIT_PAUSED_BY = {
    "kind": "provider_credit",
    "status": 402,
    "error": "PROVIDER_HTTP: provider returned HTTP 402",
    "process_id": "tick",
    "phase": 2,
}


# -- helpers ----------------------------------------------------------------------


def _credit(service: GenesisService, **kwargs: Any) -> BaseException | None:
    """Execute the deterministic study; its ``tick`` runs out of credit at phase 2."""
    return _execute(
        service,
        executor_overrides={"tick": _raising(2, lambda: ValueError(CREDIT), **kwargs)},
    )


def _rows(service: GenesisService) -> list[tuple[Any, ...]]:
    """Every run row as stored, read on the persistence's own connection."""
    connection = service.persistence.connection
    raw = getattr(connection, "_connection", connection)
    return [
        tuple(row)
        for row in raw.execute(
            "SELECT run_id, status, version, payload_json FROM runs ORDER BY run_id"
        ).fetchall()
    ]


def _count_fail_runs(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The versions every ``persistence.fail_run`` was called with."""
    seen: list[int] = []
    original = service.persistence.fail_run

    def fail_run(run_id: str, expected_version: int, *args: Any, **kwargs: Any) -> Any:
        seen.append(int(expected_version))
        return original(run_id, expected_version, *args, **kwargs)

    monkeypatch.setattr(service.persistence, "fail_run", fail_run)
    return seen


def _model_study(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[GenesisService, Any, str]:
    """The one-process model study of ``test_exhausted_actor_pauses``, scripted."""
    from tests.test_exhausted_actor_pauses import RUN as MODEL_RUN
    from tests.test_exhausted_actor_pauses import _opener
    from tests.test_exhausted_actor_pauses import _service as _model_service

    script = _opener(monkeypatch)
    service = _model_service(workspace)
    return service, script, MODEL_RUN


def _run_control(run: dict[str, Any]) -> dict[str, Any]:
    """What run control shows for ``run``: the portal's ``showRunControl`` output.

    The page's own handler runs in the Node ``vm`` harness of
    ``tests/test_portal_run_reasons.py``, with ``request`` answering the run's
    ``GET /runs/{id}`` body.
    """
    from tests.test_portal_run_reasons import PRELUDE, UI

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    script = (
        PRELUDE
        + f"const RECORD = {json.dumps(run)};\n"
        + r"""
request = async (url) => {
  if (url === '/experiments') return [];
  if (url === '/runs') return [{id: RECORD.id, status: RECORD.status}];
  if (url === '/runs/' + encodeURIComponent(RECORD.id)) return RECORD;
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  field('control-run').value = RECORD.id;
  await showRunControl();
  console.log('SHOWN ' + JSON.stringify(shown()));
})().catch(error => { console.error(error); process.exit(1); });
"""
    )
    result = subprocess.run(
        [node, "-", str(UI)], input=script, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr or result.stdout
    line = next(item for item in result.stdout.splitlines() if item.startswith("SHOWN "))
    return dict(json.loads(line[len("SHOWN ") :]))


def _client(service: GenesisService) -> Any:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    return TestClient(create_app(service=service), base_url="http://127.0.0.1")


def _cli(argv: list[str]) -> tuple[int, str, str]:
    """``genesis.cli.main``: its exit code, stdout and stderr."""
    from genesis.cli import main

    out, err = io.StringIO(), io.StringIO()
    code = 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


def _assert_one_refusal_line(code: int, err: str) -> None:
    assert code == 1, (code, err)
    assert "Traceback" not in err, err
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith(PREFIX), err


def _refuse_pause_writes_in_every_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each ``GenesisService`` the CLI opens refuses the pause write."""
    original = GenesisService.__init__

    def init(self: GenesisService, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        _refuse_pause_writes(self, monkeypatch)

    monkeypatch.setattr(GenesisService, "__init__", init)


# -- criterion 1: the pause is one write -------------------------------------------


def test_a_provider_pause_records_the_same_paused_by_as_today(tmp_path: Path) -> None:
    service = _tables(tmp_path)
    try:
        assert _credit(service) is None
        assert service.get_run(RUN)["status"] == "paused"
        paused_by = dict(_executions(service)[-1]["paused_by"])
        _assert_iso(paused_by.pop("at"))
        assert paused_by == CREDIT_PAUSED_BY
        _no_failed_by(service)
    finally:
        service.close()


def test_an_output_invalid_pause_records_the_same_paused_by_as_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _script, run_id = _model_study(tmp_path, monkeypatch)
    try:
        service.execute_run(run_id)
        assert service.get_run(run_id)["status"] == "paused"
        paused_by = dict(_executions(service, run_id)[-1]["paused_by"])
        _assert_iso(paused_by.pop("at"))
        assert paused_by == {
            "kind": "output_invalid",
            "status": None,
            "process_id": "respond",
            "actors": [],
            "phase": 0,
            "invocation_id": f"{run_id}-respond-0",
            "attempt": 2,
            "event_id": f"{run_id}-respond-0-attempt-2",
            "error": (
                "OUTPUT_VALIDATION_FAILED: 1 validation error on attempt 2 of 2; "
                f"the details are in event {run_id}-respond-0-attempt-2"
            ),
        }
    finally:
        service.close()


class _CommitFault:
    """The persistence connection, failing the ``COMMIT`` of the pause write.

    The ``UPDATE runs`` that sets ``paused`` runs; the ``COMMIT`` after it raises.
    ``before`` is every run row as the update found it, and ``after`` every run
    row once that transaction has been unwound, both read on the real connection.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self.update: Any = None
        self.before: list[tuple[Any, ...]] | None = None
        self.after: list[tuple[Any, ...]] | None = None
        self._armed = False
        self._failed = False

    def _rows(self) -> list[tuple[Any, ...]]:
        return [
            tuple(row)
            for row in self._connection.execute(
                "SELECT run_id, status, version, payload_json FROM runs ORDER BY run_id"
            ).fetchall()
        ]

    def _settle(self) -> None:
        if self._failed and self.after is None and not self._connection.in_transaction:
            self.after = self._rows()

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        self._settle()
        statement = sql.strip().upper()
        if self.update is None and statement.startswith("UPDATE RUNS") and _sets_paused(parameters):
            self.before = self._rows()
            self.update = parameters
            self._armed = True
        elif self._armed and statement.startswith("COMMIT"):
            self._armed = False
            self._failed = True
            raise sqlite3.OperationalError("disk I/O error (injected at COMMIT)")
        result = self._connection.execute(sql, parameters)
        self._settle()
        return result

    def commit(self) -> None:
        if self._armed:
            self._armed = False
            self._failed = True
            raise sqlite3.OperationalError("disk I/O error (injected at COMMIT)")
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()
        self._settle()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def test_the_pause_and_its_reason_are_written_in_one_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _tables(tmp_path)
    proxy = _CommitFault(service.persistence.connection)
    monkeypatch.setattr(service.persistence, "connection", proxy)
    try:
        _credit(service)
        assert proxy.update is not None, "no write set the run paused"
        assert proxy.after is not None, "the failed COMMIT was never unwound"
        assert proxy.before is not None
        # The write that sets ``paused`` carries the reason.
        assert any(isinstance(value, str) and '"paused_by"' in value for value in proxy.update), (
            proxy.update
        )
        # Unwound, it left nothing: the row is as it was before the write ...
        assert proxy.after == proxy.before
        (row,) = [row for row in proxy.after if row[0] == RUN]
        _run_id, status, _version, payload = row
        # ... still running, with no pause reason recorded anywhere.
        assert status == "running"
        record = json.loads(payload)
        assert record["status"] == "running"
        for segment in record.get("executions") or []:
            assert "paused_by" not in segment, segment
    finally:
        service.close()


# -- criterion 5: the exemption is gone -------------------------------------------


def test_the_pause_transition_exemption_no_longer_exists() -> None:
    import genesis.service

    assert not hasattr(genesis.service, "_PauseTransitionFailed")
    named = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "src" / "genesis").rglob("*.py"))
        if "_PauseTransitionFailed" in path.read_text(encoding="utf-8")
    ]
    assert named == [], named


# -- criterion 6: the process dies at the pause write -----------------------------


class _DiesAtThePauseWrite:
    """The process stops at the pause write: nothing of it is written.

    The open transaction is unwound as a dying process's would be, and
    ``KeyboardInterrupt`` -- which the failure path does not catch -- is raised.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self.armed = True
        self.died = False

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        if (
            self.armed
            and sql.lstrip().upper().startswith("UPDATE RUNS")
            and _sets_paused(parameters)
        ):
            self.armed = False
            self.died = True
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise KeyboardInterrupt
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def test_a_process_dying_at_the_pause_write_leaves_an_interrupted_run_that_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_exhausted_actor_pauses import GOOD

    service, script, run_id = _model_study(tmp_path, monkeypatch)
    script.http_status = 402
    proxy = _DiesAtThePauseWrite(service.persistence.connection)
    monkeypatch.setattr(service.persistence, "connection", proxy)
    try:
        with pytest.raises(KeyboardInterrupt):
            service.execute_run(run_id)
        assert proxy.died
        run = service.get_run(run_id)
        assert run["status"] == "running"
        _no_paused_by(service, run_id)
        _no_failed_by(service, run_id)
        committed = [event["event_id"] for event in service.trace_run(run_id, evidence=False)]

        script.http_status = None
        script.reply = GOOD
        result = service.resume_run(run_id)
        assert result["status"] == "completed"
        assert _executions(service, run_id)[-1].get("resumed_from_status") == "running"
        events = [event["event_id"] for event in service.trace_run(run_id, evidence=False)]
        assert events[: len(committed)] == committed
        assert len(events) > len(committed)
    finally:
        service.close()


# -- criterion 7: the pause write raises a storage error --------------------------


def test_a_failed_pause_write_logs_the_recorded_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """7(a): ``fail_run`` succeeds; the ``run_failed`` event carries the reason."""
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _tables(tmp_path)
    _refuse_pause_writes(service, monkeypatch)
    fail_runs = _count_fail_runs(service, monkeypatch)
    plain = _failed_transitions(service, monkeypatch)
    try:
        error = _credit(service)
        assert error is not None and str(error).startswith(PREFIX), repr(error)
        assert service.get_run(RUN)["status"] == "failed"
        reason = _failed_by(service)
        assert reason["kind"] == "run_error"
        assert reason["error"].startswith(PREFIX) and "provider_credit" in reason["error"]
        assert len(fail_runs) == 1, fail_runs
        assert plain == [], plain
    finally:
        service.close()
    logged = _run_failed(tmp_path)
    assert logged["failed_by_recorded"] is True
    assert logged["kind"] == reason["kind"]
    assert logged["error"] == reason["error"]


@pytest.mark.parametrize("storage", ["accepts_plain_writes", "refuses_every_write"])
def test_a_pause_whose_reason_cannot_be_written_is_left_as_an_interrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: str
) -> None:
    """7(b) and 7(c): the storage limit; no reason-less ``failed`` is written."""
    service = _tables(tmp_path)
    proxy = _refuse_pause_writes(
        service,
        monkeypatch,
        failed_by=storage == "accepts_plain_writes",
        everything=storage == "refuses_every_write",
    )
    fail_runs = _count_fail_runs(service, monkeypatch)
    plain = _failed_transitions(service, monkeypatch)
    try:
        error = _credit(service)
        assert proxy.refused_pauses == 1, proxy.refused_pauses
        assert error is not None and str(error).startswith(PREFIX), repr(error)
        assert "provider_credit" in str(error), str(error)
        # One fail_run was tried and refused; no plain transition followed it.
        assert len(fail_runs) == 1, fail_runs
        assert proxy.refused_other >= 1, "the fail_run never reached the storage"
        assert plain == [], plain
        run = service.get_run(RUN)
        assert run["status"] == "running"
        _no_paused_by(service)
        _no_failed_by(service)
        # Nothing else was written after the refused pause write.
        assert _rows(service) == proxy.snapshot
    finally:
        service.close()


# -- criterion 8: another writer changed the run first ----------------------------


def _another_writer_after_the_paused_branchs_read(
    service: GenesisService, armed: list[bool], write: Callable[[dict[str, Any]], None]
) -> None:
    """Let ``write`` change the run right after ``_dispatch_run`` reads it, once armed.

    ``armed`` is set when the executor runs out of credit; the next read the
    dispatch makes itself -- through the service or its persistence -- is the
    paused branch's.
    """
    for owner in (service, service.persistence):
        original = owner.get_run

        def get_run(run_id: str, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            record = _original(run_id, *args, **kwargs)
            caller = sys._getframe(1).f_code.co_name
            if armed[0] and run_id == RUN and caller == "_dispatch_run":
                armed[0] = False
                write(copy.deepcopy(record))
            return record

        owner.get_run = get_run  # type: ignore[method-assign]


@pytest.mark.parametrize("other_writer", ["cancelled", "paused", "version_bumped"])
def test_a_rejected_pause_write_leaves_the_run_as_the_other_writer_set_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_writer: str
) -> None:
    service = _tables(tmp_path)
    armed = [False]
    left: dict[str, Any] = {}

    def write(read: dict[str, Any]) -> None:
        assert read["status"] == "running"
        if other_writer == "version_bumped":
            service.persistence.record_run_execution(
                RUN, {"started_at": "2026-12-04T00:00:00+00:00", "other_writer": True}
            )
        else:
            service.persistence.transition_run(RUN, other_writer, int(read["version"]))
        left["rows"] = _rows(service)
        left["status"] = "running" if other_writer == "version_bumped" else other_writer

    fail_runs = _count_fail_runs(service, monkeypatch)
    plain = _failed_transitions(service, monkeypatch)
    _another_writer_after_the_paused_branchs_read(service, armed, write)
    try:
        error = _credit(service, armed=armed)
        assert left, "the other writer never ran"
        assert error is not None and str(error).startswith(PREFIX), repr(error)
        assert "another writer" in str(error).lower(), str(error)
        assert fail_runs == [], fail_runs
        assert plain == [], plain
        # The record is byte for byte what the other writer left.
        assert _rows(service) == left["rows"]
        assert service.get_run(RUN)["status"] == left["status"]
        _no_failed_by(service)
    finally:
        service.close()


# -- criterion 9: the other operational fields stay best-effort -------------------


def test_a_failing_write_of_the_other_fields_leaves_the_pause_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, script, run_id = _model_study(tmp_path, monkeypatch)
    script.http_status = 402
    refused: list[str] = []

    def refusing(name: str) -> Any:
        original = getattr(service.persistence, name)

        def write(*args: Any, **kwargs: Any) -> Any:
            # Armed once the provider has been called: the segment the
            # execution starts with is recorded before that.
            if script.prompts:
                refused.append(name)
                raise sqlite3.OperationalError("disk I/O error (injected)")
            return original(*args, **kwargs)

        return write

    for name in ("update_latest_run_execution", "record_run_execution"):
        monkeypatch.setattr(service.persistence, name, refusing(name))
    try:
        result = service.execute_run(run_id)
        assert result["status"] == "paused"
        assert service.get_run(run_id)["status"] == "paused"
        paused_by = _executions(service, run_id)[-1].get("paused_by")
        assert isinstance(paused_by, dict), _executions(service, run_id)
        assert paused_by["kind"] == "provider_credit" and paused_by["status"] == 402
        _no_failed_by(service, run_id)
    finally:
        service.close()


# -- criterion 10: every reader shows the same failed ending ----------------------


def _pause_not_recorded(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[GenesisService, str, dict[str, Any]]:
    """The model study, its credit pause's write refused: the outcome of criterion 2."""
    service, script, run_id = _model_study(workspace, monkeypatch)
    script.http_status = 402
    proxy = _refuse_pause_writes(service, monkeypatch)
    with pytest.raises(Exception, match=f"^{PREFIX}"):
        service.execute_run(run_id)
    assert proxy.refused_pauses >= 1
    monkeypatch.setattr(service.persistence, "connection", proxy._connection)
    assert service.get_run(run_id)["status"] == "failed"
    reason = _failed_by(service, run_id)
    assert reason["kind"] == "run_error" and reason["error"].startswith(PREFIX)
    assert "provider_credit" in reason["error"]
    return service, run_id, reason


def test_every_reader_shows_a_pause_that_could_not_be_recorded_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``get_run``, run control, ``resume_run`` and ``genesis status``."""
    service, run_id, reason = _pause_not_recorded(tmp_path / "ws", monkeypatch)
    try:
        run = service.get_run(run_id)
        assert run["status"] == "failed"
        assert run["executions"][-1]["failed_by"] == reason

        shown = _run_control(json.loads(json.dumps(run)))
        assert shown["status"] == "failed"
        assert shown["failed_because"] == {"kind": "run_error", "error": reason["error"]}
        assert "paused_because" not in shown

        with pytest.raises(ValueError, match="^RUN_TRANSITION"):
            service.resume_run(run_id)
        assert service.get_run(run_id)["status"] == "failed"
    finally:
        service.close()

    code, out, err = _cli(["status", str(tmp_path / "ws"), "--run-id", run_id])
    assert code == 0, err
    assert json.loads(out)["status"] == "failed"


def test_the_api_shows_a_pause_that_could_not_be_recorded_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /runs/{id}`` and ``POST /runs/{id}/resume``; run control reads the GET."""
    service, run_id, reason = _pause_not_recorded(tmp_path / "ws", monkeypatch)
    try:
        client = _client(service)
        got = client.get(f"/runs/{run_id}")
        assert got.status_code == 200, got.text
        body = got.json()
        assert body["status"] == "failed"
        assert body["executions"][-1]["failed_by"] == reason
        shown = _run_control(body)
        assert shown["failed_because"] == {"kind": "run_error", "error": reason["error"]}
        assert "paused_because" not in shown

        resumed = client.post(f"/runs/{run_id}/resume")
        assert 400 <= resumed.status_code < 500, resumed.text
        assert "RUN_TRANSITION" in resumed.text
        assert service.get_run(run_id)["status"] == "failed"
    finally:
        service.close()


@pytest.mark.parametrize("command", ["run", "resume"])
def test_the_cli_reports_a_pause_that_could_not_be_recorded_in_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    workspace = tmp_path / "ws"
    service, script, run_id = _model_study(workspace, monkeypatch)
    script.http_status = 402
    try:
        if command == "resume":
            # Paused first, with nothing injected; the resume pauses again.
            service.execute_run(run_id)
            assert service.get_run(run_id)["status"] == "paused"
    finally:
        service.close()

    with monkeypatch.context() as patched:
        _refuse_pause_writes_in_every_service(patched)
        code, _out, err = _cli([command, str(workspace), "--run-id", run_id])
    _assert_one_refusal_line(code, err)

    code, out, err = _cli(["status", str(workspace), "--run-id", run_id])
    assert code == 0, err
    status = json.loads(out)
    assert status["status"] == "failed"
    assert status["executions"][-1]["failed_by"]["error"].startswith(PREFIX)


# -- criterion 11: every reader shows the same paused ending (pins) ---------------


def test_every_reader_shows_a_recorded_pause_and_resume_retries_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_exhausted_actor_pauses import GOOD

    workspace = tmp_path / "ws"
    service, script, run_id = _model_study(workspace, monkeypatch)
    script.http_status = 402
    try:
        assert service.execute_run(run_id)["status"] == "paused"
        paused_by = _executions(service, run_id)[-1]["paused_by"]
        shown = _run_control(json.loads(json.dumps(service.get_run(run_id))))
        assert shown["status"] == "paused"
        assert shown["paused_because"] == (f"provider_credit (HTTP 402): {paused_by['error']}")
        assert "failed_because" not in shown
    finally:
        service.close()

    code, out, err = _cli(["status", str(workspace), "--run-id", run_id])
    assert code == 0, err
    assert json.loads(out)["status"] == "paused"

    service = GenesisService(workspace)
    try:
        script.http_status = None
        script.reply = GOOD
        calls = len(script.prompts)
        assert service.resume_run(run_id)["status"] == "completed"
        assert len(script.prompts) > calls, "the pending invocation was not retried"
        assert _executions(service, run_id)[-1].get("resumed_from_status") == "paused"
    finally:
        service.close()


# -- criterion 12: a pause recorded by the old two-step path (pin) -----------------


def test_a_pause_recorded_by_the_old_two_step_path_reads_resumes_and_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record a pause left before #197: ``paused_by``, then ``paused``.

    The run is stopped at the pause write, so only the controller's events are
    committed; the two writes the old path made are then made by hand, through
    the persistence methods it used.
    """
    import hashlib

    from genesis.replay import ReplayMode
    from tests.test_exhausted_actor_pauses import GOOD

    reference, _script, run_id = _model_study(tmp_path / "reference", monkeypatch)
    try:
        reference.execute_run(run_id)
        recorded = dict(_executions(reference, run_id)[-1]["paused_by"])
        assert recorded["kind"] == "output_invalid"
    finally:
        reference.close()

    service, script, _run_id = _model_study(tmp_path / "ws", monkeypatch)
    proxy = _DiesAtThePauseWrite(service.persistence.connection)
    monkeypatch.setattr(service.persistence, "connection", proxy)
    try:
        with pytest.raises(KeyboardInterrupt):
            service.execute_run(run_id)
        monkeypatch.setattr(service.persistence, "connection", proxy._connection)
        if not _executions(service, run_id)[-1].get("paused_by"):
            service.persistence.update_latest_run_execution(run_id, {"paused_by": recorded})
        current = service.get_run(run_id)
        service.persistence.transition_run(run_id, "paused", int(current["version"]))

        before = copy.deepcopy(service.get_run(run_id))
        assert before["status"] == "paused"
        assert before["executions"][-1]["paused_by"]["kind"] == "output_invalid"
        assert service.get_run(run_id) == before
        shown = _run_control(json.loads(json.dumps(service.get_run(run_id))))
        assert shown["paused_because"].startswith("output_invalid: ")

        script.reply = GOOD
        assert service.resume_run(run_id)["status"] == "completed"
        source = service.persistence.latest_state(run_id)
        assert source is not None
        replay = service.replay_run(run_id, mode=ReplayMode.FULL)
        child = replay["run_id"]
        assert service.get_run(child)["status"] == "completed"
        replayed = service.persistence.latest_state(child)
        assert replayed is not None
        assert hashlib.sha256(replayed[1]).hexdigest() == hashlib.sha256(source[1]).hexdigest()
    finally:
        service.close()


# -- criterion 13: the documentation ----------------------------------------------


def test_the_readme_says_how_a_pause_that_cannot_be_recorded_ends() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "RUN_PAUSE_NOT_RECORDED" in text


def test_the_architecture_no_longer_lists_the_pause_exemption() -> None:
    doc = ROOT / "docs" / "GENESIS_Architecture.md"
    if not doc.is_file():
        pytest.skip("docs/ is tracked on dev only")
    text = doc.read_text(encoding="utf-8")
    assert "_PauseTransitionFailed" not in text
    assert "RUN_PAUSE_NOT_RECORDED" in text
    assert re.search(r"interrupted", text, re.IGNORECASE)
