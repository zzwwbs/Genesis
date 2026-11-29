"""A GENESIS refusal in a CLI command is one ``CODE: message`` line and exit 1.

Finding 9 of the 2026-11-28 Gemini pilot: a held lease, a resume of a cancelled
run and a process failure each printed a Python traceback, because
``genesis.cli.main`` let every exception the service raised reach the
interpreter. A refusal is read by the API's own rule (``_service_error``): a
``NotFoundError`` or a message with an UPPER_SNAKE code prefix. A run that ended
``failed`` on a process is reported as ``RUN_FAILED``. Every other exception --
a bug in GENESIS -- still escapes ``main`` with its traceback.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from genesis.cli import main
from genesis.service import GenesisService
from tests.test_cli_commands import workspace  # noqa: F401 - the shared fixture

ROOT = Path(__file__).resolve().parents[1]


def _exits_1(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """Run ``main``; it must exit 1 without a traceback. Return its stderr."""
    with pytest.raises(SystemExit) as exited:
        main(list(argv))
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return err


def _run(path: Path, run_id: str) -> dict[str, Any]:
    service = GenesisService(path)
    try:
        return dict(service.get_run(run_id))
    finally:
        service.close()


# -- criterion 1: held lease -------------------------------------------------------


def test_a_run_whose_lease_another_process_holds_is_refused_in_one_line(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    from genesis.persistence import PersistenceCoordinator

    internal = workspace / ".genesis"
    holder = PersistenceCoordinator(internal / "genesis.db", internal / "objects")
    try:
        holder.acquire_run_lease("open", "elsewhere:99:zz", 60)
        err = _exits_1(capsys, "run", str(workspace), "--run-id", "open")
    finally:
        holder.close()
    assert err.startswith("RUN_ALREADY_EXECUTING: ")
    assert "elsewhere:99:zz" in err
    assert len(err.strip().splitlines()) == 1
    assert _run(workspace, "open")["status"] == "created"


# -- criterion 2: resume of a cancelled run ----------------------------------------


def test_resuming_a_cancelled_run_is_refused_in_one_line(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    ws = str(workspace)
    main(["cancel", ws, "--run-id", "open"])
    capsys.readouterr()
    err = _exits_1(capsys, "resume", ws, "--run-id", "open")
    assert err.startswith("RUN_TRANSITION: ")
    assert "cancelled" in err
    assert len(err.strip().splitlines()) == 1


# -- criterion 3: process failure --------------------------------------------------


def test_a_run_whose_process_fails_is_reported_as_run_failed(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def tick(_invocation: Any) -> dict[str, Any]:
        raise RuntimeError("tick broke on purpose")

    real = GenesisService.execute_run

    def execute_run(self: GenesisService, run_id: str, *args: Any, **kwargs: Any) -> Any:
        kwargs["executor_overrides"] = {"tick": tick}
        return real(self, run_id, *args, **kwargs)

    monkeypatch.setattr(GenesisService, "execute_run", execute_run)
    err = _exits_1(capsys, "run", str(workspace), "--run-id", "open")
    monkeypatch.undo()

    run = _run(workspace, "open")
    assert run["status"] == "failed"
    failed_by = run["executions"][-1]["failed_by"]
    assert failed_by["kind"] == "process_failed"
    assert err.startswith("RUN_FAILED: ")
    assert "open" in err
    assert "tick" in err
    assert failed_by["error"] in err
    assert "RuntimeError" not in err


# -- criterion 4: missing record ---------------------------------------------------


def test_a_missing_run_is_not_found_in_one_line(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _exits_1(capsys, "status", str(workspace), "--run-id", "nothing")
    assert err.strip() == "NOT_FOUND: nothing"


def test_a_not_found_error_that_carries_a_code_is_printed_with_that_code(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from genesis.errors import NotFoundError

    def get_run(self: GenesisService, run_id: str) -> Any:
        raise NotFoundError("PROFILE_NOT_FOUND: no profile 'p'")

    monkeypatch.setattr(GenesisService, "get_run", get_run)
    err = _exits_1(capsys, "status", str(workspace), "--run-id", "done")
    assert err.startswith("PROFILE_NOT_FOUND: ")
    assert "NOT_FOUND: PROFILE_NOT_FOUND" not in err
    assert not err.startswith("NOT_FOUND")


# -- criterion 5: unexpected exceptions keep their traceback -----------------------


@pytest.mark.parametrize(
    "error",
    [RuntimeError("boom"), KeyError("x"), ValueError("no code here")],
    ids=["runtime-error", "bare-key-error", "uncoded-value-error"],
)
def test_an_unexpected_exception_escapes_main_unchanged(
    error: Exception,
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def get_run(self: GenesisService, run_id: str) -> Any:
        raise error

    monkeypatch.setattr(GenesisService, "get_run", get_run)
    with pytest.raises(type(error)) as raised:
        main(["status", str(workspace), "--run-id", "done"])
    assert raised.value is error
    assert capsys.readouterr().err == ""


# -- criterion 6: the real entry point ---------------------------------------------


def test_the_installed_entry_point_refuses_without_a_traceback(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    ws = str(workspace)
    main(["cancel", ws, "--run-id", "open"])
    capsys.readouterr()
    done = subprocess.run(
        [sys.executable, "-m", "genesis", "resume", ws, "--run-id", "open"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 1, done.stderr
    assert done.stderr.startswith("RUN_TRANSITION: "), done.stderr
    assert "Traceback" not in done.stderr


# -- criterion 7: existing exits unchanged (pins) ----------------------------------


def test_an_argument_check_still_exits_with_its_message(
    workspace: Path,  # noqa: F811
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["compile", str(workspace)])
    assert exited.value.code == "compile requires --output"


def test_a_successful_command_prints_on_stdout_only(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["status", str(workspace), "--run-id", "done"])
    captured = capsys.readouterr()
    run = json.loads(captured.out)
    assert run["id"] == "done" and run["status"] == "completed"
    assert captured.err == ""


# -- criterion 9: the pages --------------------------------------------------------


def test_the_readme_says_how_a_refused_command_is_reported() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start = readme.index("**Interruptions.**")
    end = readme.index("\n## ", start)
    interruptions = readme[start:end]
    assert "CODE: message" in interruptions
    assert "RUN_FAILED" in interruptions
    assert "traceback" in interruptions.lower()


def test_the_pilot_page_says_finding_9_first_bullet_is_settled() -> None:
    page = ROOT / "docs" / "findings" / "2026-11-28-gemini-pilot.md"
    if not page.is_file():
        pytest.skip("docs/ is not in this checkout")
    text = page.read_text(encoding="utf-8")
    start = text.index("### 9.")
    end = text.index("\n### ", start + 1)
    assert "cli-refusals-without-traceback" in text[start:end]
