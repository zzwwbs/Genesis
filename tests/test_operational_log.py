"""An opt-in operational log leaves a trail of what runs did, and nothing they saw.

Only the HTTP layer logged anything, so a run that paused, failed or was refused
from the CLI or a script left no trail beyond its database row. With
``GENESIS_LOG=1`` the service appends one JSON line per run event to
``.genesis/logs/genesis.log``. Errors are reduced to GENESIS's own words: a
provider's body routinely echoes the prompt, so it never reaches the log.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.test_dataset_export import STUDY
from tests.test_run_interruption import _raising_at

SECRET = "the-authorized-context-of-actor-7"


def _service(tmp_path: Path) -> GenesisService:
    service = GenesisService(tmp_path)
    draft = service.create_specification(STUDY)
    service.approve_specification("tables", draft["version"], "researcher")
    build = service.compile_study(None, "builds/t", specification_id="tables")["path"]
    service.create_run({"id": "run", "study_id": "tables", "build": build})
    return service


def _log(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / ".genesis" / "logs" / "genesis.log"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_nothing_is_logged_unless_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENESIS_LOG", raising=False)
    service = _service(tmp_path)
    try:
        service.execute_run("run", executor_overrides={"tick": lambda _invocation: {}})
    finally:
        service.close()
    assert not (tmp_path / ".genesis" / "logs").exists()


def test_a_pause_and_its_resume_are_logged_without_the_provider_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    credit = f"PROVIDER_HTTP: provider returned HTTP 402: echoing {SECRET}"
    service = _service(tmp_path)
    try:
        service.execute_run("run", executor_overrides={"tick": _raising_at(2, credit)})
        service.resume_run("run")
    finally:
        service.close()
    records = _log(tmp_path)
    assert SECRET not in json.dumps(records)
    runs = [r for r in records if r.get("run_id") == "run"]
    assert [r["event"] for r in runs] == ["run_started", "run_paused", "run_started", "run_ended"]
    paused = runs[1]
    assert paused["kind"] == "provider_credit" and paused["process_id"] == "tick"
    assert paused["error"] == "PROVIDER_HTTP: provider returned HTTP 402"
    assert runs[2]["resumed_from"] == "paused"
    assert runs[3]["status"] == "completed"
    assert all(isinstance(r["at"], str) for r in records)


def test_a_failure_is_logged_by_its_code_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _service(tmp_path)
    try:
        with pytest.raises(ValueError):
            service.execute_run(
                "run", executor_overrides={"tick": _raising_at(2, f"STUDY_FAULT: saw {SECRET}")}
            )
    finally:
        service.close()
    records = _log(tmp_path)
    assert SECRET not in json.dumps(records)
    [failed] = [r for r in records if r.get("event") == "run_failed"]
    assert failed["run_id"] == "run" and failed["error"] == "STUDY_FAULT"


def test_a_refused_start_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _service(tmp_path)
    try:
        with pytest.raises(ValueError):
            service.execute_run("run", executor_overrides={"tick": _raising_at(1, "STUDY_FAULT")})
        # A failed run cannot be executed again; the refusal leaves a trail too.
        with pytest.raises(ValueError, match="^RUN_TRANSITION"):
            service.execute_run("run")
    finally:
        service.close()
    [refused] = [r for r in _log(tmp_path) if r.get("event") == "run_refused"]
    assert refused["run_id"] == "run" and refused["error"] == "RUN_TRANSITION"
