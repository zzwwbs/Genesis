"""Regression tests for the record of why a started run failed (Issue #84).

The Test Author's ``tests/test_failure_recorded.py`` pins the guarantee end to
end. These add the recording paths its suite does not reach:

- an attempt whose own row cannot be committed has no ``process_failed`` event
  to name, so the run records the persistence error as a ``run_error`` and
  points at no event;
- a ``run_error`` carries GENESIS's own words when it begins ``PROVIDER_``, the
  same rule ``process_failed`` follows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.runtime import ProcessResult
from genesis.service import GenesisService
from tests.test_failure_recorded import (
    MARKER,
    RUN,
    _events,
    _execute,
    _run_failed,
    _tables,
)

REASON_KEYS = ("process_id", "actors", "phase", "invocation_id", "attempt", "event_id")


def _refuse_commits(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(service.persistence, "commit_process_result", broken)


@pytest.mark.parametrize("outcome", ["failed_result", "succeeded_result"])
def test_an_attempt_row_that_cannot_be_persisted_is_a_run_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _tables(tmp_path, max_attempts=1)

    def tick(_invocation: Any) -> Any:
        if outcome == "failed_result":
            return ProcessResult(status="failed", metadata={"error": "the study says bad"})
        return {}

    _refuse_commits(service, monkeypatch)
    try:
        error = _execute(service, executor_overrides={"tick": tick})
        assert isinstance(error, OSError) and str(error) == "disk unavailable"
        run = service.get_run(RUN)
        assert run["status"] == "failed"
        executions = [dict(item) for item in run.get("executions") or []]
        assert len(executions) == 1, executions
        reason = executions[0]["failed_by"]
        assert reason["kind"] == "run_error", reason
        for key in REASON_KEYS:
            assert key in reason and reason[key] is None, (key, reason)
        assert reason["error"] == "disk unavailable"
        # Nothing was committed, so there is no event the record could name.
        assert _events(service) == []
    finally:
        service.close()
    logged = _run_failed(tmp_path)
    assert logged["kind"] == "run_error"
    assert logged["process_id"] is None and logged["phase"] is None
    assert logged["error"] == "disk unavailable"
    assert logged["failed_by_recorded"] is True


def test_a_run_error_drops_a_provider_body(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        reason = service._failed_by(  # noqa: SLF001 - the helper is what is pinned
            None, RuntimeError(f"PROVIDER_HTTP: provider returned HTTP 400: {MARKER}")
        )
        assert reason["kind"] == "run_error"
        assert reason["error"] == "PROVIDER_HTTP: provider returned HTTP 400"
        assert MARKER not in json.dumps(reason)
    finally:
        service.close()
