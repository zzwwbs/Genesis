"""Every CLI command reaches the service it names and prints what it returned.

A third of ``cli.py`` -- status, trace, outcomes, pause, cancel, export, import,
doctor, gc, backup, integrity-check, partial and branch replay, and the
argument errors -- ran in no test, so a broken branch would have shipped.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis import __version__
from genesis.cli import main
from genesis.service import GenesisService
from tests.test_dataset_export import STUDY
from tests.test_replay_execution import _source_run


def _printed(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    main(list(argv))
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    service = GenesisService(tmp_path)
    try:
        draft = service.create_specification(STUDY)
        service.approve_specification("tables", draft["version"], "researcher")
        build = service.compile_study(None, "builds/tables", specification_id="tables")["path"]
        for run_id in ("done", "open"):
            service.create_run({"id": run_id, "study_id": "tables", "build": build})
        service.execute_run("done", executor_overrides={"tick": lambda _invocation: {}})
    finally:
        service.close()
    return tmp_path


def test_reading_commands_print_the_run(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = str(workspace)
    assert _printed(capsys, "status", ws, "--run-id", "done")["status"] == "completed"
    trace = _printed(capsys, "trace", ws, "--run-id", "done")
    assert trace["run_id"] == "done" and [e["phase"] for e in trace["events"]] == [1, 2, 3]
    outcomes = _printed(capsys, "outcomes", ws, "--run-id", "done")
    assert outcomes["outcomes"][0]["outcome_id"] == "n"


def test_pause_and_cancel_change_the_status(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = str(workspace)
    assert _printed(capsys, "pause", ws, "--run-id", "open")["status"] == "paused"
    assert _printed(capsys, "cancel", ws, "--run-id", "open")["status"] == "cancelled"


def test_export_writes_a_run_bundle_and_an_experiment(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = str(workspace)
    exported = _printed(capsys, "export", ws, "--run-id", "done", "-o", "exports/done")
    assert exported["status"] == "exported"
    assert (workspace / "exports" / "done" / "methods.json").is_file()
    with pytest.raises(SystemExit) as exited:
        main(["export", ws, "--experiment", "nothing", "-o", "exports/x"])
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("EXPORT_EXPERIMENT_EMPTY") and "Traceback" not in err


@pytest.mark.parametrize("command", ["export", "import", "backup", "compile"])
def test_commands_that_write_require_an_output(command: str, workspace: Path) -> None:
    with pytest.raises(SystemExit, match="requires --output"):
        main([command, str(workspace)])


def test_maintenance_commands_report(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = str(workspace)
    assert isinstance(_printed(capsys, "doctor", ws), dict)
    assert isinstance(_printed(capsys, "gc", ws), dict)
    backup = _printed(capsys, "backup", ws, "-o", "backups/done")
    assert backup
    assert _printed(capsys, "integrity-check", str(workspace / "builds" / "tables")) == {
        "valid": True
    }


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    main(["version"])
    assert capsys.readouterr().out.strip() == __version__
    main([])
    assert "usage: genesis" in capsys.readouterr().out


def test_serve_warns_on_a_non_local_interface(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: served.update(kwargs))
    main(["serve", "--host", "0.0.0.0", "--port", "8123", "--workspace", str(tmp_path)])
    assert served == {"host": "0.0.0.0", "port": 8123}
    assert "non-local interface" in capsys.readouterr().err


def test_partial_replay_confirms_its_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _source_run(tmp_path, monkeypatch).close()
    ws = str(tmp_path / "workspace")
    replay = _printed(
        capsys, "replay", ws, "--run-id", "source-1", "--mode", "partial", "--boundary", "phase:1"
    )
    assert replay["source_run_id"] == "source-1" and replay["mode"] == "partial"


def test_a_replay_override_must_name_a_factor(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="FACTOR=VALUE"):
        main(["replay", str(tmp_path), "--mode", "branch", "--override", "policy"])


def test_drop_unread_removes_what_the_compiler_refuses(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = str(workspace)
    protocol = workspace / ".genesis/specifications/tables/protocol.yaml"
    protocol.write_text(protocol.read_text() + "phases:\n- {id: pre, start: 1, end: 2}\n")
    printed = _printed(capsys, "drop-unread", ws, "--specification", "tables")
    assert (printed["version"], printed["status"]) == (2, "draft")
    assert [item["path"] for item in printed["removed"]] == ["/protocol/phases"]
    assert "phases" not in protocol.read_text()
    assert _printed(capsys, "drop-unread", ws, "--specification", "tables")["removed"] == []
    with pytest.raises(SystemExit):
        main(["drop-unread", ws])
