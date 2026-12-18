"""A run GENESIS moves to ``failed`` records why, on the segment that failed.

Issue #84 (pilot finding 6, first bullet; planned slice ``failure-recorded``):
a paused run recorded ``executions[-1].paused_by``, but a failed run recorded
nothing about its cause, so ``GET /runs/{id}`` could not say why it failed. A
started run moved to ``failed`` now carries ``failed_by`` on the execution
segment of the attempt that failed -- ``kind`` ``process_failed`` or
``run_error`` -- written in the same transaction as the status change, with an
``error`` in GENESIS's own words.

Runs are built as in ``tests/test_operational_log.py`` (a deterministic
process driven by a Python function through ``executor_overrides``) and
``tests/test_exhausted_actor_pauses.py`` (a faked ``providers._OPENER.open``).
Nothing leaves the machine.

Criterion 8 injects its failures without naming the new persistence method:

- *another writer* acts on the first ``GenesisService.get_run`` after the
  executor's final failure -- the handler's read of the version -- right after
  that read returns, so the handler holds a stale version;
- a *write failure* is a ``sqlite3.OperationalError`` raised by the
  persistence's connection for an ``UPDATE runs`` whose payload carries a
  ``failed_by``: the combined write fails, and the plain transition, whose
  payload carries none, goes through.
"""

from __future__ import annotations

import copy
import io
import json
import sqlite3
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.runtime import ProcessResult
from genesis.service import GenesisService
from tests.test_dataset_export import STUDY

MARKER = "boom-marker-5e1d"
RUN = "run"
ACTOR = "actor-a"
REASON_KEYS = ("process_id", "actors", "phase", "invocation_id", "attempt", "event_id")
CREDIT = "PROVIDER_HTTP: provider returned HTTP 402: no credit left"


# -- a deterministic study with no model profiles ------------------------------


def _tables(workspace: Path, *, max_attempts: int = 2, end: int = 3) -> GenesisService:
    """The operational-log study: one ``tick`` per round, for one actor."""
    study = copy.deepcopy(STUDY)
    study["processes"][0]["retry_policy"] = {"max_attempts": max_attempts}
    study["processes"][0]["actors"] = [ACTOR]
    study["protocol"]["time_model"]["end"] = end
    service = GenesisService(workspace)
    draft = service.create_specification(study)
    service.approve_specification("tables", draft["version"], "researcher")
    build = service.compile_study(None, "builds/t", specification_id="tables")["path"]
    service.create_run({"id": RUN, "study_id": "tables", "build": build})
    return service


def _raising(
    phase: int, error: Callable[[], Exception], armed: list[bool] | None = None
) -> Callable[[Any], dict[str, Any]]:
    """A ``tick`` that raises at ``phase`` on every attempt and succeeds elsewhere."""

    def tick(invocation: Any) -> dict[str, Any]:
        if invocation.phase == phase:
            if armed is not None:
                armed[0] = True
            raise error()
        return {}

    return tick


def _execute(service: GenesisService, run_id: str = RUN, **kwargs: Any) -> BaseException | None:
    try:
        service.execute_run(run_id, **kwargs)
    except Exception as exc:  # noqa: BLE001 - a failed run raises; the record is checked
        return exc
    return None


def _executions(service: GenesisService, run_id: str = RUN) -> list[dict[str, Any]]:
    return [dict(item) for item in service.get_run(run_id).get("executions") or []]


def _failed_by(service: GenesisService, run_id: str = RUN) -> dict[str, Any]:
    executions = _executions(service, run_id)
    assert executions, "the failed run records no execution segment"
    reason = executions[-1].get("failed_by")
    assert isinstance(reason, dict), executions[-1]
    return reason


def _no_failed_by(service: GenesisService, run_id: str = RUN) -> None:
    for segment in _executions(service, run_id):
        assert "failed_by" not in segment, segment


def _events(service: GenesisService, run_id: str = RUN) -> list[dict[str, Any]]:
    return list(service.trace_run(run_id, evidence=False))


def _log(workspace: Path) -> list[dict[str, Any]]:
    path = workspace / ".genesis" / "logs" / "genesis.log"
    return [json.loads(line) for line in path.read_text().splitlines()]


def _run_failed(workspace: Path) -> dict[str, Any]:
    failed = [record for record in _log(workspace) if record.get("event") == "run_failed"]
    assert len(failed) == 1, failed
    return failed[0]


def _assert_iso(value: Any) -> None:
    from datetime import datetime

    assert isinstance(value, str) and value, value
    datetime.fromisoformat(value)


def _assert_attributed(reason: dict[str, Any], event: dict[str, Any], attempt: int) -> None:
    """``failed_by`` names the process, actors, phase, invocation, attempt and event."""
    assert reason["kind"] == "process_failed", reason
    assert event["kind"] == "process_failed" and int(event["attempt"]) == attempt
    assert reason["process_id"] == event["process_id"]
    assert reason["phase"] == event["phase"]
    assert isinstance(reason["actors"], list)
    assert reason["actors"] == list(event["actors"])
    assert reason["invocation_id"] == event["invocation_id"]
    assert reason["attempt"] == attempt
    assert reason["event_id"] == event["event_id"]
    _assert_iso(reason.get("at"))


# -- criterion 1: a raising process ---------------------------------------------


def test_a_process_raising_on_every_attempt_records_why_the_run_failed(
    tmp_path: Path,
) -> None:
    long_message = f"{MARKER} " + "x" * 400
    service = _tables(tmp_path)
    try:
        error = _execute(
            service, executor_overrides={"tick": _raising(2, lambda: RuntimeError(long_message))}
        )
        assert isinstance(error, RuntimeError) and str(error) == long_message
        assert service.get_run(RUN)["status"] == "failed"
        last = _events(service)[-1]
        reason = _failed_by(service)
        _assert_attributed(reason, last, attempt=2)
        assert reason["process_id"] == "tick" and reason["phase"] == 2
        assert reason["actors"] == [ACTOR]
        assert MARKER in reason["error"]
        assert len(reason["error"]) <= 300
    finally:
        service.close()


# -- criterion 2: a process returning a failed result ----------------------------


def test_a_process_returning_a_failed_result_records_its_own_error(tmp_path: Path) -> None:
    own_error = f"STUDY_FAULT: the tally did not balance ({MARKER})"

    def tick(invocation: Any) -> Any:
        if invocation.phase == 2:
            return ProcessResult(status="failed", metadata={"error": own_error})
        return {}

    service = _tables(tmp_path)
    try:
        _execute(service, executor_overrides={"tick": tick})
        assert service.get_run(RUN)["status"] == "failed"
        last = _events(service)[-1]
        reason = _failed_by(service)
        _assert_attributed(reason, last, attempt=2)
        assert reason["error"] == own_error
        assert "process tick failed" not in reason["error"]
    finally:
        service.close()


# -- a one-process study with an output schema, optionally behind a model -------

KEY_ENV = "GENESIS_FAILURE_RECORDED_TEST_API_KEY"
SCHEMA_STUDY = "failure-recorded-study"


class _Response:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self, amt: int | None = None) -> bytes:
        return self._body if amt is None else self._body[:amt]

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _http_error_opener(monkeypatch: pytest.MonkeyPatch, status: int, body: bytes) -> None:
    monkeypatch.setenv(KEY_ENV, "test-key")

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        raise urllib.error.HTTPError(
            request.full_url,
            status,
            "Bad Request",
            {},  # type: ignore[arg-type]
            io.BytesIO(body),
        )

    monkeypatch.setattr(providers._OPENER, "open", fake_open)


def _schema_service(workspace: Path, *, mode: str) -> GenesisService:
    """One process, one actor, an object output schema, ``max_attempts: 2``."""
    service = GenesisService(workspace)
    service.create_model_profile(
        {
            "id": "fr-model",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "fr-model-v1",
            "api_key_env": KEY_ENV,
            "parameters": {"temperature": 0},
            "max_retries": 0,
        }
    )
    executor: dict[str, Any] = {"mode": mode}
    if mode == "generative":
        executor["model_profile"] = "fr-model"
    if mode == "deterministic":
        executor["supplied_at_run_time"] = True
    draft = service.create_specification(
        {
            "id": SCHEMA_STUDY,
            "title": "Failure recorded study",
            "models": [
                {
                    "id": "fr-model",
                    "provider": "openai-compatible",
                    "model": "fr-model-v1",
                    "parameters": {"temperature": 0},
                }
            ],
            "processes": [
                {
                    "id": "respond",
                    "openness_rationale": "Use the model to produce a bounded response.",
                    "closure_rationale": "the response form is part of the phenomenon studied",
                    "executor": executor,
                    "context_policy": "private",
                    "prompt_ref": "respond",
                    "actors": [ACTOR],
                    "outputs": [{"artifact_type": "response", "schema_ref": "answer"}],
                    "retry_policy": {"max_attempts": 2},
                }
            ],
            "artifacts": [{"id": "answer", "artifact_type": "text"}],
            "prompts": {"respond": "Answer for {actor_ids} using this context: {context}"},
        }
    )
    schema_dir = workspace / ".genesis" / "specifications" / SCHEMA_STUDY / "schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    (schema_dir / "answer.yaml").write_text(
        "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
    )
    revised = service.update_specification(
        SCHEMA_STUDY, {"description": "with schema"}, draft["version"]
    )
    service.approve_specification(SCHEMA_STUDY, revised["version"], "researcher")
    compiled = service.compile_study(None, "builds/fr", specification_id=SCHEMA_STUDY)
    service.create_run({"id": RUN, "study_id": SCHEMA_STUDY, "build": compiled["path"]})
    return service


# -- criterion 3: a non-model process breaking its output schema -----------------


def test_a_schema_breaking_output_is_recorded_without_quoting_the_output(
    tmp_path: Path,
) -> None:
    def respond(_invocation: Any) -> dict[str, Any]:
        # ``text`` must be a string: a list holding the marker breaks the schema,
        # and the validator's message quotes the offending value.
        return {"response": {"text": [MARKER, f"{MARKER}-second"]}}

    service = _schema_service(tmp_path / "ws", mode="deterministic")
    try:
        _execute(service, executor_overrides={"respond": respond})
        assert service.get_run(RUN)["status"] == "failed"
        last = _events(service)[-1]
        assert last["metadata"]["code"] == "OUTPUT_VALIDATION_FAILED"
        reason = _failed_by(service)
        _assert_attributed(reason, last, attempt=2)
        error = reason["error"]
        assert error.startswith("OUTPUT_VALIDATION_FAILED:"), error
        count = len(last["metadata"]["validation_errors"])
        assert count >= 1
        assert f"{count} validation error" in error, error
        assert "attempt 2 of 2" in error, error
        assert last["event_id"] in error, error
        assert MARKER not in error, error
        assert len(error) <= 300, error
    finally:
        service.close()


# -- criterion 4: a model process ending on PROVIDER_HTTP 400 --------------------


def test_a_provider_http_400_is_recorded_without_the_provider_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = json.dumps({"error": {"message": f"bad parameter, echoing {MARKER}"}}).encode()
    _http_error_opener(monkeypatch, 400, body)
    service = _schema_service(tmp_path / "ws", mode="generative")
    try:
        _execute(service)
        assert service.get_run(RUN)["status"] == "failed"
        last = _events(service)[-1]
        reason = _failed_by(service)
        _assert_attributed(reason, last, attempt=2)
        assert reason["error"].startswith("PROVIDER_HTTP"), reason["error"]
        assert MARKER not in reason["error"], reason["error"]
        assert len(reason["error"]) <= 300
    finally:
        service.close()


# -- criterion 5: a study with no model profiles gets one segment ----------------


def test_a_failed_run_without_model_profiles_has_exactly_one_segment(tmp_path: Path) -> None:
    service = _tables(tmp_path)
    try:
        assert service.get_run(RUN).get("executions") in (None, [])
        _execute(service, executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER))})
        assert service.get_run(RUN)["status"] == "failed"
        executions = _executions(service)
        assert len(executions) == 1, executions
        _assert_iso(executions[0].get("started_at"))
        assert executions[0]["failed_by"]["kind"] == "process_failed"
    finally:
        service.close()


# -- criterion 6: the segment rule ----------------------------------------------


def _inject_setup_failure(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, where: str, message: str
) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(message)

    if where == "build_executors":
        monkeypatch.setattr(service, "_build_executors", boom)
    else:
        monkeypatch.setattr(service.persistence, "attach_run_manifest", boom)


def _assert_run_error(reason: dict[str, Any], message: str) -> None:
    assert reason["kind"] == "run_error", reason
    for key in REASON_KEYS:
        assert key in reason and reason[key] is None, (key, reason)
    assert reason["error"] == message[:300]
    _assert_iso(reason.get("at"))


@pytest.mark.parametrize("where", ["build_executors", "manifest_attach"])
def test_a_first_execution_failing_in_setup_records_a_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    message = f"setup boom {MARKER} " + "y" * 400
    service = _tables(tmp_path)
    _inject_setup_failure(service, monkeypatch, where, message)
    try:
        error = _execute(service, executor_overrides={"tick": lambda _invocation: {}})
        assert isinstance(error, RuntimeError) and str(error) == message
        assert service.get_run(RUN)["status"] == "failed"
        executions = _executions(service)
        assert len(executions) == 1, executions
        _assert_run_error(executions[-1]["failed_by"], message)
    finally:
        service.close()


def _paused(service: GenesisService) -> list[dict[str, Any]]:
    """Pause the run on a provider credit error at phase 2; its segments."""
    service.execute_run(RUN, executor_overrides={"tick": _raising(2, lambda: ValueError(CREDIT))})
    run = service.get_run(RUN)
    assert run["status"] == "paused"
    executions = _executions(service)
    assert executions and executions[-1].get("paused_by"), executions
    return copy.deepcopy(executions)


def test_a_resume_failing_before_its_segment_appends_one_holding_failed_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _tables(tmp_path)
    try:
        before = _paused(service)
        _inject_setup_failure(service, monkeypatch, "build_executors", "resume setup boom")
        error = _execute(service, executor_overrides={"tick": lambda _invocation: {}})
        assert isinstance(error, RuntimeError) and str(error) == "resume setup boom"
        assert service.get_run(RUN)["status"] == "failed"
        after = _executions(service)
        assert len(after) == len(before) + 1, after
        assert after[: len(before)] == before
        _assert_run_error(after[-1]["failed_by"], "resume setup boom")
    finally:
        service.close()


def test_a_resume_failing_in_a_process_records_on_the_segment_it_appended(
    tmp_path: Path,
) -> None:
    service = _tables(tmp_path)
    try:
        before = _paused(service)
        _execute(service, executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER))})
        assert service.get_run(RUN)["status"] == "failed"
        after = _executions(service)
        assert len(after) == len(before) + 1, after
        assert after[: len(before)] == before
        assert after[-1].get("resumed_from_status") == "paused"
        reason = after[-1]["failed_by"]
        _assert_attributed(reason, _events(service)[-1], attempt=2)
        assert MARKER in reason["error"]
    finally:
        service.close()


# -- criterion 7: GET /runs/{id} and the run_failed log event --------------------


def _api_failed_by(service: GenesisService) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
    got = client.get(f"/runs/{RUN}")
    assert got.status_code == 200, got.text
    return dict(got.json()["executions"][-1]["failed_by"])


def _assert_logged(workspace: Path, reason: dict[str, Any]) -> None:
    logged = _run_failed(workspace)
    for key in ("kind", "process_id", "phase", "error"):
        assert key in logged and logged[key] == reason[key], (key, logged)
    assert logged["failed_by_recorded"] is True


def test_the_api_and_the_log_report_a_process_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _tables(tmp_path)
    try:
        _execute(service, executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER))})
        reason = _failed_by(service)
        assert _api_failed_by(service) == reason
    finally:
        service.close()
    _assert_logged(tmp_path, reason)


def test_the_api_and_the_log_report_a_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _tables(tmp_path)
    _inject_setup_failure(service, monkeypatch, "build_executors", "setup boom")
    try:
        _execute(service, executor_overrides={"tick": lambda _invocation: {}})
        reason = _failed_by(service)
        assert reason["kind"] == "run_error"
        assert _api_failed_by(service) == reason
    finally:
        service.close()
    _assert_logged(tmp_path, reason)


# -- criterion 8: recording outcomes --------------------------------------------


def _another_writer_after_the_handlers_read(
    service: GenesisService, armed: list[bool], write: Callable[[dict[str, Any]], None]
) -> None:
    """Let ``write`` change the run right after the first read once ``armed``."""
    original = service.get_run

    def get_run(run_id: str, *args: Any, **kwargs: Any) -> Any:
        record = original(run_id, *args, **kwargs)
        if armed[0] and run_id == RUN:
            armed[0] = False
            write(copy.deepcopy(record))
        return record

    service.get_run = get_run  # type: ignore[method-assign]


def _failed_transitions(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The versions every public ``transition_run(..., "failed", ...)`` was given."""
    seen: list[int] = []
    original = service.persistence.transition_run

    def transition_run(run_id: str, target: str, expected_version: int) -> dict[str, Any]:
        if target == "failed":
            seen.append(int(expected_version))
        return original(run_id, target, expected_version)

    monkeypatch.setattr(service.persistence, "transition_run", transition_run)
    return seen


class _FailingFailedByWrites:
    """The persistence connection, refusing any ``UPDATE runs`` carrying ``failed_by``."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self.refused = 0

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        if sql.lstrip().upper().startswith("UPDATE RUNS") and any(
            isinstance(value, str) and '"failed_by"' in value for value in parameters
        ):
            self.refused += 1
            raise sqlite3.OperationalError("disk I/O error (injected)")
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def _refuse_failed_by_writes(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> _FailingFailedByWrites:
    proxy = _FailingFailedByWrites(service.persistence.connection)
    monkeypatch.setattr(service.persistence, "connection", proxy)
    return proxy


@pytest.mark.parametrize("other_writer", ["version_bumped", "status_changed"])
def test_a_rejected_transition_is_not_overridden_or_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_writer: str
) -> None:
    service = _tables(tmp_path)
    armed = [False]
    left: dict[str, Any] = {}

    def write(read: dict[str, Any]) -> None:
        assert read["status"] == "running"
        left["read_version"] = int(read["version"])
        if other_writer == "version_bumped":
            service.persistence.record_run_execution(
                RUN, {"started_at": "2026-11-28T00:00:00+00:00", "other_writer": True}
            )
        else:
            service.persistence.transition_run(RUN, "paused", int(read["version"]))
        left["record"] = copy.deepcopy(service.persistence.get_run(RUN))

    _another_writer_after_the_handlers_read(service, armed, write)
    versions = _failed_transitions(service, monkeypatch)
    try:
        error = _execute(
            service,
            executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER), armed)},
        )
        assert left, "the other writer never ran"
        assert type(error) is RuntimeError and str(error) == MARKER, repr(error)
        run = service.get_run(RUN)
        other = left["record"]
        assert run["status"] == other["status"]
        assert run["status"] == ("running" if other_writer == "version_bumped" else "paused")
        assert run["version"] == other["version"]
        assert (run.get("executions") or []) == (other.get("executions") or [])
        _no_failed_by(service)
        # No second transition with a re-read version.
        assert all(version == left["read_version"] for version in versions), versions
    finally:
        service.close()


def test_a_write_failure_still_fails_the_run_without_failed_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _tables(tmp_path, max_attempts=1)
    armed = [False]
    read: dict[str, int] = {}

    def note(record: dict[str, Any]) -> None:
        read["version"] = int(record["version"])

    _another_writer_after_the_handlers_read(service, armed, note)
    proxy = _refuse_failed_by_writes(service, monkeypatch)
    try:
        error = _execute(
            service,
            executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER), armed)},
        )
        assert type(error) is RuntimeError and str(error) == MARKER, repr(error)
        assert proxy.refused >= 1, "the combined write never carried failed_by"
        run = service.get_run(RUN)
        assert run["status"] == "failed"
        # The plain transition at the version the handler read.
        assert run["version"] == read["version"] + 1
        _no_failed_by(service)
    finally:
        service.close()
    logged = _run_failed(tmp_path)
    assert logged["failed_by_recorded"] is False
    assert logged["kind"] == "process_failed"


def test_a_fallback_also_rejected_raises_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _tables(tmp_path, max_attempts=1)
    original = service.persistence.transition_run
    left: dict[str, Any] = {}

    def transition_run(run_id: str, target: str, expected_version: int) -> dict[str, Any]:
        if target == "failed" and not left:
            # Another writer pauses the run just before the fallback lands.
            current = service.persistence.get_run(run_id)
            original(run_id, "paused", int(current["version"]))
            left["record"] = copy.deepcopy(service.persistence.get_run(run_id))
        return original(run_id, target, expected_version)

    monkeypatch.setattr(service.persistence, "transition_run", transition_run)
    proxy = _refuse_failed_by_writes(service, monkeypatch)
    try:
        error = _execute(
            service, executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER))}
        )
        assert type(error) is RuntimeError and str(error) == MARKER, repr(error)
        assert proxy.refused >= 1, "the combined write never carried failed_by"
        assert left, "the fallback transition was never attempted"
        run = service.get_run(RUN)
        assert run["status"] == "paused"
        assert run["version"] == left["record"]["version"]
        _no_failed_by(service)
    finally:
        service.close()


# -- criterion 9: a refusal in preflight is unchanged (pins) ---------------------


def test_a_single_run_refused_for_unpinned_code_stays_created(tmp_path: Path) -> None:
    from tests.test_engine_gaps import _code_package

    directory = tmp_path / "code"
    directory.mkdir()
    module = f"fr_study_code_{abs(hash(tmp_path)) % 10**8}"
    path = directory / f"{module}.py"
    path.write_text("def tick(invocation):\n    return {'counter': 1}\n")
    import sys

    sys.path.insert(0, str(directory))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    service = GenesisService(workspace)
    try:
        build = service.compile_study(_code_package(workspace, module), "builds/code")["path"]
        service.create_run({"id": "r", "study_id": "code-study", "build": build})
        before = service.get_run("r")
        path.unlink()
        with pytest.raises(ValueError, match="RUN_CODE_UNPINNED"):
            service.execute_run("r")
        after = service.get_run("r")
        assert after == before
        assert after["status"] == "created"
        assert not after.get("executions")
    finally:
        service.close()
        sys.path.remove(str(directory))
        sys.modules.pop(module, None)


def test_a_resume_refused_for_a_changed_build_leaves_the_run_as_it_was(tmp_path: Path) -> None:
    service = _tables(tmp_path)
    try:
        _paused(service)
        before = service.get_run(RUN)
        manifest_path = service.resolve_path(before["build"]) / "build_manifest.json"
        build_manifest = json.loads(manifest_path.read_text())
        build_manifest["build_hash"] = "0" * 64
        manifest_path.write_text(json.dumps(build_manifest))
        with pytest.raises(ValueError, match="RUN_BUILD_CHANGED"):
            service.execute_run(RUN, executor_overrides={"tick": lambda _invocation: {}})
        assert service.get_run(RUN) == before
        _no_failed_by(service)
    finally:
        service.close()


# -- criterion 10: runs that did not fail carry no failed_by (pins) --------------


def test_paused_cancelled_completed_and_capped_runs_carry_no_failed_by(tmp_path: Path) -> None:
    paused = _tables(tmp_path / "paused")
    try:
        _paused(paused)
        _no_failed_by(paused)
    finally:
        paused.close()

    completed = _tables(tmp_path / "completed")
    try:
        assert (
            completed.execute_run(RUN, executor_overrides={"tick": lambda _i: {}})["status"]
            == "completed"
        )
        _no_failed_by(completed)
    finally:
        completed.close()

    capped = _tables(tmp_path / "capped", end=6)
    try:
        build = capped.get_run(RUN)["build"]
        capped.create_run({"id": "capped", "study_id": "tables", "build": build, "max_events": 2})
        assert (
            capped.execute_run("capped", executor_overrides={"tick": lambda _i: {}})["status"]
            == "completed"
        )
        assert _executions(capped, "capped")[-1].get("stopped_by") == "max_events"
        _no_failed_by(capped, "capped")
    finally:
        capped.close()

    cancelled = _tables(tmp_path / "cancelled")
    try:

        def tick(invocation: Any) -> dict[str, Any]:
            if invocation.phase == 2:
                run = cancelled.get_run(RUN)
                cancelled.persistence.transition_run(RUN, "cancelled", run["version"])
            return {}

        _execute(cancelled, executor_overrides={"tick": tick})
        assert cancelled.get_run(RUN)["status"] == "cancelled"
        _no_failed_by(cancelled)
    finally:
        cancelled.close()


def test_an_output_invalid_pause_carries_no_failed_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KEY_ENV, "test-key")

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        content = json.dumps("a string, not an object")
        return _Response(
            json.dumps(
                {
                    "id": "chatcmpl-fr",
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 5},
                }
            ).encode()
        )

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    service = _schema_service(tmp_path / "ws", mode="generative")
    try:
        _execute(service)
        assert service.get_run(RUN)["status"] == "paused"
        assert _executions(service)[-1]["paused_by"]["kind"] == "output_invalid"
        _no_failed_by(service)
    finally:
        service.close()


def test_a_lost_lease_leaves_the_run_running_without_failed_by(tmp_path: Path) -> None:
    import time

    service = _tables(tmp_path, end=6)
    service.LEASE_TTL_SECONDS = 0.4  # renewed every 0.1 s
    try:

        def tick(invocation: Any) -> dict[str, Any]:
            if invocation.phase == 3:
                service.persistence.connection.execute(
                    "UPDATE run_leases SET expires_at = '2000-01-01T00:00:00+00:00'"
                )
                service.persistence.acquire_run_lease(RUN, "elsewhere:99:zz", 60)
                time.sleep(0.4)
            return {}

        with pytest.raises(ValueError, match="RUN_LEASE_LOST"):
            service.execute_run(RUN, executor_overrides={"tick": tick})
        assert service.get_run(RUN)["status"] == "running"
        _no_failed_by(service)
    finally:
        service.close()


# -- issue #197, criteria 2 to 4: a pause whose write failed is settled ----------
#
# These replace ``test_a_pause_whose_transition_failed_leaves_the_run_running_
# without_failed_by``, which pinned the defect: a pause whose status write failed
# left the run ``running`` with no process executing it.


def _sets_paused(parameters: Any) -> bool:
    """Whether an ``UPDATE runs`` writes the record with ``status: paused``."""
    return any(
        value == "paused" or (isinstance(value, str) and '"status":"paused"' in value)
        for value in parameters
    )


def _carries_failed_by(parameters: Any) -> bool:
    return any(isinstance(value, str) and '"failed_by"' in value for value in parameters)


class _FailingPauseWrites:
    """The persistence connection, refusing the write that sets a run ``paused``.

    Before issue #197 that write is ``transition_run(..., "paused", ...)``; after
    it, the one write carrying the pause's status and reason. Either way the
    record it writes has ``"status":"paused"``, so the injection names no
    persistence method. ``failed_by`` also refuses writes carrying ``failed_by``
    (the storage would still accept a plain status write); ``everything`` also
    refuses every later ``UPDATE runs`` once a pause write was refused.
    ``snapshot`` is every run row, read on the real connection, when the first
    pause write was refused: nothing of that write had reached it.
    """

    def __init__(
        self, connection: sqlite3.Connection, *, failed_by: bool = False, everything: bool = False
    ) -> None:
        self._connection = connection
        self._failed_by = failed_by
        self._everything = everything
        self.refused_pauses = 0
        self.refused_other = 0
        self.snapshot: list[tuple[Any, ...]] | None = None

    def rows(self) -> list[tuple[Any, ...]]:
        """Every run row, as stored: run id, status column, version and payload."""
        return [
            tuple(row)
            for row in self._connection.execute(
                "SELECT run_id, status, version, payload_json FROM runs ORDER BY run_id"
            ).fetchall()
        ]

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        if sql.lstrip().upper().startswith("UPDATE RUNS"):
            if _sets_paused(parameters):
                self.refused_pauses += 1
                if self.snapshot is None:
                    self.snapshot = self.rows()
                raise sqlite3.OperationalError("disk I/O error (injected at the pause write)")
            if (self._everything and self.refused_pauses) or (
                self._failed_by and _carries_failed_by(parameters)
            ):
                self.refused_other += 1
                raise sqlite3.OperationalError("disk I/O error (injected)")
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def _refuse_pause_writes(
    service: GenesisService,
    monkeypatch: pytest.MonkeyPatch,
    *,
    failed_by: bool = False,
    everything: bool = False,
) -> _FailingPauseWrites:
    proxy = _FailingPauseWrites(
        service.persistence.connection, failed_by=failed_by, everything=everything
    )
    monkeypatch.setattr(service.persistence, "connection", proxy)
    return proxy


def _no_paused_by(service: GenesisService, run_id: str = RUN) -> None:
    for segment in _executions(service, run_id):
        assert "paused_by" not in segment, segment


def _assert_pause_not_recorded(
    service: GenesisService, error: BaseException | None, pause_kind: str
) -> dict[str, Any]:
    """The run ended ``failed`` with a ``run_error`` naming the pause it replaced."""
    assert error is not None and str(error).startswith("RUN_PAUSE_NOT_RECORDED:"), repr(error)
    run = service.get_run(RUN)
    assert run["status"] == "failed", run["status"]
    reason = _failed_by(service)
    assert reason["kind"] == "run_error", reason
    assert reason["error"].startswith("RUN_PAUSE_NOT_RECORDED:"), reason
    assert pause_kind in reason["error"], reason
    _assert_iso(reason.get("at"))
    _no_paused_by(service)
    return reason


def test_a_provider_pause_whose_write_failed_fails_the_run_naming_the_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2, the regression test: before #197 the run stayed ``running``."""
    service = _tables(tmp_path)
    proxy = _refuse_pause_writes(service, monkeypatch)
    try:
        error = _execute(
            service, executor_overrides={"tick": _raising(2, lambda: ValueError(CREDIT))}
        )
        assert proxy.refused_pauses >= 1, "the pause was never written"
        _assert_pause_not_recorded(service, error, "provider_credit")
    finally:
        service.close()


def test_an_output_invalid_pause_whose_write_failed_names_its_process_and_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3: the reason names the process and phase the pause would have."""
    import re

    from tests.test_exhausted_actor_pauses import _opener
    from tests.test_exhausted_actor_pauses import _service as _model_service

    _opener(monkeypatch)  # every reply breaks the output schema
    reference = _model_service(tmp_path / "reference")
    try:
        reference.execute_run(reference.list_runs()[0]["id"])
        paused_by = reference.get_run(reference.list_runs()[0]["id"])["executions"][-1]["paused_by"]
        assert paused_by["kind"] == "output_invalid"
    finally:
        reference.close()

    service = _model_service(tmp_path / "ws")
    run_id = str(service.list_runs()[0]["id"])
    proxy = _refuse_pause_writes(service, monkeypatch)
    try:
        error: BaseException | None = None
        try:
            service.execute_run(run_id)
        except Exception as exc:  # noqa: BLE001 - the record is checked
            error = exc
        assert proxy.refused_pauses >= 1, "the pause was never written"
        assert error is not None and str(error).startswith("RUN_PAUSE_NOT_RECORDED:"), repr(error)
        assert service.get_run(run_id)["status"] == "failed"
        reason = _failed_by(service, run_id)
        assert reason["kind"] == "run_error", reason
        text = reason["error"]
        assert text.startswith("RUN_PAUSE_NOT_RECORDED:"), text
        assert "output_invalid" in text, text
        assert str(paused_by["process_id"]) in text, text
        assert re.search(rf"phase\W{{0,3}}{paused_by['phase']}\b", text), text
        _no_paused_by(service, run_id)
    finally:
        service.close()


def test_a_study_without_model_profiles_pauses_on_one_appended_segment(tmp_path: Path) -> None:
    """Criterion 4, first half (a pin): the pause appends the one segment."""
    service = _tables(tmp_path)
    try:
        assert service.get_run(RUN).get("executions") in (None, [])
        executions = _paused(service)
        assert len(executions) == 1, executions
        assert executions[0]["paused_by"]["kind"] == "provider_credit"
        _assert_iso(executions[0].get("started_at"))
        _no_failed_by(service)
    finally:
        service.close()


def test_a_study_without_model_profiles_whose_pause_write_failed_has_one_failed_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 4, second half: one segment, holding the ``failed_by``."""
    service = _tables(tmp_path)
    _refuse_pause_writes(service, monkeypatch)
    try:
        assert service.get_run(RUN).get("executions") in (None, [])
        error = _execute(
            service, executor_overrides={"tick": _raising(2, lambda: ValueError(CREDIT))}
        )
        _assert_pause_not_recorded(service, error, "provider_credit")
        executions = _executions(service)
        assert len(executions) == 1, executions
        assert executions[0]["failed_by"]["kind"] == "run_error"
    finally:
        service.close()


# -- criteria 11 and 12: the ledger and the export are unchanged (pins) ----------


def test_the_ledger_of_a_failed_run_is_unchanged(tmp_path: Path) -> None:
    service = _tables(tmp_path)
    try:
        _execute(service, executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER))})
        events = _events(service)
        assert [
            (e["event_id"], e["kind"], e["phase"], e["attempt"], e.get("error")) for e in events
        ] == [
            (f"{RUN}-tick-{ACTOR}-1-attempt-1", "process_completed", 1, 1, None),
            (f"{RUN}-tick-{ACTOR}-2-attempt-1", "process_failed", 2, 1, MARKER),
            (f"{RUN}-tick-{ACTOR}-2-attempt-2", "process_failed", 2, 2, MARKER),
        ]
        for event in events:
            assert "failed_by" not in event
            assert "failed_by" not in json.dumps(event.get("metadata") or {})
    finally:
        service.close()


def test_an_exported_failed_run_imports(tmp_path: Path) -> None:
    import shutil

    service = _tables(tmp_path / "ws")
    try:
        _execute(service, executor_overrides={"tick": _raising(2, lambda: RuntimeError(MARKER))})
        assert service.get_run(RUN)["status"] == "failed"
        service.export_run(RUN, "exports/failed")
        count = len(_events(service))
    finally:
        service.close()
    elsewhere = GenesisService(tmp_path / "elsewhere")
    try:
        shutil.copytree(tmp_path / "ws" / "exports" / "failed", tmp_path / "elsewhere" / "bundle")
        imported = elsewhere.import_run("bundle", run_id="imported")
        assert elsewhere.get_run("imported")["status"] == "failed", imported
        assert len(_events(elsewhere, "imported")) == count
    finally:
        elsewhere.close()
