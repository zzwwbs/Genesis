"""``genesis conformance-check <workspace> --run-id <id>`` (Issue #345).

Slice ``conformance-command-and-pins``, part 3 of ``declared-functions-conform``,
milestone ``one-package-one-record``. The command prints the report of
``GenesisService.check_conformance`` (#343) as one JSON line on stdout and exits
0 only when that report's ``status`` is ``conforms``; any other report is
printed and then exits 1. A refusal goes through ``main``'s refusal path: one
``CODE: message`` line on stderr, nothing on stdout, exit 1. ``--run-id`` is
required before the service is opened, and the parser offers no ``--output``.

At d2fc574 ``build_parser`` has no ``conformance-check`` subparser, so every
command case here fails there. The packages and the declared functions are those
of ``tests/test_declared_functions_conform.py`` and
``tests/conformance_executors.py``. Every case runs through ``genesis.cli.main``
and reads stdout and stderr with ``capsys``; no provider is called.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.cli import build_parser, main
from genesis.service import GenesisService
from tests import conformance_executors as log
from tests.test_declared_functions_conform import SOURCE, _build, _repeatable_package, _source
from tests.test_undeclared_effects_refused import STUDY_ID

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "conformance-check"
COMPARED_FIELDS = ["status", "outputs", "state_effects", "events", "scheduling_effects"]


# -- fixtures -----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_log() -> Iterator[None]:
    log.reset()
    yield
    log.reset()


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name == "rules":
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Refuse a real connection, and fail the case if one was tried."""
    tried: list[str] = []

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        tried.append("open")
        raise AssertionError("the conformance command opened a provider network connection")

    monkeypatch.setattr(providers._OPENER, "open", refuse)
    yield
    assert tried == [], "a provider network connection was attempted"


# -- helpers ------------------------------------------------------------------------


def _workspace(tmp_path: Path, package: str) -> Path:
    """A workspace holding a completed source run of ``package``; the service is closed."""
    service = _source(tmp_path, package)
    workspace = Path(service.workspace)
    service.close()
    return workspace


def _run_ids(workspace: Path) -> list[str]:
    service = GenesisService(workspace)
    try:
        return sorted(str(run["id"]) for run in service.list_runs())
    finally:
        service.close()


def _source_status(workspace: Path, run_id: str = SOURCE) -> str:
    service = GenesisService(workspace)
    try:
        return str(service.get_run(run_id)["status"])
    finally:
        service.close()


def _invoke(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[Any, str, str]:
    """Run ``main`` and return (exit code or None, stdout, stderr)."""
    capsys.readouterr()
    code: Any = None
    try:
        main(list(argv))
    except SystemExit as exited:
        code = exited.code
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _report(out: str) -> dict[str, Any]:
    """Exactly one JSON object on stdout."""
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1, f"stdout is not one JSON line: {out!r}"
    report = json.loads(lines[0])
    assert isinstance(report, dict), report
    return report


def _record_returns(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Wrap the real ``check_conformance`` and keep each value it returns."""
    returned: list[Any] = []
    real = GenesisService.check_conformance

    def wrapped(self: GenesisService, run_id: str) -> Any:
        value = real(self, run_id)
        returned.append(value)
        return value

    monkeypatch.setattr(GenesisService, "check_conformance", wrapped)
    return returned


def _refuse_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    called: list[str] = []

    def refuse(self: GenesisService, run_id: str) -> Any:
        called.append(run_id)
        raise AssertionError("check_conformance was called without a named --run-id")

    monkeypatch.setattr(GenesisService, "check_conformance", refuse)
    return called


def _subcommands() -> dict[str, argparse.ArgumentParser]:
    parser = build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    raise AssertionError("build_parser has no subcommands")


def _words(text: str) -> str:
    return " ".join(text.lower().split())


# -- criterion 1: conforms exits 0 --------------------------------------------------------


def test_a_conforming_run_prints_its_report_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = _workspace(tmp_path, "repeatable")
    before = _run_ids(workspace)

    code, out, err = _invoke(capsys, COMMAND, str(workspace), "--run-id", SOURCE)

    assert code is None, f"conformance-check exited {code!r}; stderr: {err!r}"
    report = _report(out)
    assert report["status"] == "conforms", report
    assert report["reason"] is None, report
    assert report["run_id"] == SOURCE
    assert err == ""
    after = _run_ids(workspace)
    new = sorted(set(after) - set(before))
    assert set(before) <= set(after)
    assert new == [report["child_run_id"]], new
    assert re.fullmatch(rf"{re.escape(SOURCE)}-conformance-[0-9a-f]+", new[0]), new[0]
    assert _source_status(workspace) == "completed"


# -- criterion 2: does_not_conform exits 1 with the report on stdout ------------------------


def test_a_disagreeing_function_prints_its_report_and_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace = _workspace(tmp_path, "counter")

    code, out, err = _invoke(capsys, COMMAND, str(workspace), "--run-id", SOURCE)

    assert code == 1, f"conformance-check exited {code!r}; stderr: {err!r}"
    report = _report(out)
    assert report["status"] == "does_not_conform", report
    assert report["reason"] == "function_disagreed", report
    assert report["run_id"] == SOURCE
    tally = {entry["process_id"]: entry for entry in report["functions"]}["tally"]
    assert tally["calls"] > 0, tally
    assert tally["disagreed"] == tally["calls"], tally
    assert err == ""
    assert _source_status(workspace) == "completed"


# -- criterion 3: incomplete exits 1 with the report on stdout -------------------------------


def test_an_incomplete_report_is_printed_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check's own child is refused before it runs, so the report is ``incomplete``.

    This is the case ``test_a_child_that_does_not_settle_is_reported_incomplete``
    of #343 builds, here reached through the command. The community_formation
    pin in ``tests/test_replay_comparison_survey.py`` is the golden case.
    """
    workspace = _workspace(tmp_path, "repeatable")
    real = GenesisService.execute_run

    def refuse_the_child(self: GenesisService, run_id: str, *args: Any, **kwargs: Any) -> Any:
        if "-conformance-" in str(run_id):
            raise ValueError(f"PREFLIGHT_REFUSED: run '{run_id}' was refused before it ran")
        return real(self, run_id, *args, **kwargs)

    monkeypatch.setattr(GenesisService, "execute_run", refuse_the_child)

    code, out, err = _invoke(capsys, COMMAND, str(workspace), "--run-id", SOURCE)

    assert code == 1, f"conformance-check exited {code!r}; stderr: {err!r}"
    report = _report(out)
    assert report["status"] == "incomplete", report
    assert report["reason"] == "replay_not_comparable", report
    assert report["run_id"] == SOURCE
    assert err == ""


# -- criterion 4: what is printed is what the service returned --------------------------------


@pytest.mark.parametrize("package", ["repeatable", "counter"])
def test_the_printed_report_is_the_returned_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    package: str,
) -> None:
    workspace = _workspace(tmp_path, package)
    returned = _record_returns(monkeypatch)

    code, out, err = _invoke(capsys, COMMAND, str(workspace), "--run-id", SOURCE)

    assert len(returned) == 1, f"check_conformance was called {len(returned)} times"
    value = returned[0]
    assert _report(out) == json.loads(json.dumps(value))
    assert value["compared_fields"] == COMPARED_FIELDS
    expected = "conforms" if package == "repeatable" else "does_not_conform"
    assert value["status"] == expected, value["status"]
    assert code == (None if expected == "conforms" else 1), code
    assert err == ""


# -- criterion 5: refusals ---------------------------------------------------------------


def _not_completed_workspace(tmp_path: Path) -> tuple[Path, str]:
    service = GenesisService(tmp_path / "ws")
    processes, entries = _repeatable_package()
    build = _build(service, processes, entries)
    service.create_run({"id": "not-run", "study_id": STUDY_ID, "build": build})
    workspace = Path(service.workspace)
    service.close()
    return workspace, "not-run"


def _unknown_run_workspace(tmp_path: Path) -> tuple[Path, str]:
    return _workspace(tmp_path, "repeatable"), "no-such-run"


REFUSALS = {
    "not-completed": (_not_completed_workspace, "CONFORMANCE_SOURCE_NOT_COMPLETED"),
    "unknown-run": (_unknown_run_workspace, "NOT_FOUND"),
}


@pytest.mark.parametrize("case", list(REFUSALS), ids=list(REFUSALS))
def test_a_refusal_is_one_coded_line_on_stderr_and_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    make, code_name = REFUSALS[case]
    workspace, run_id = make(tmp_path)
    before = _run_ids(workspace)

    code, out, err = _invoke(capsys, COMMAND, str(workspace), "--run-id", run_id)

    assert code == 1, f"conformance-check exited {code!r}; stderr: {err!r}"
    assert out == "", out
    lines = err.splitlines()
    assert len(lines) == 1, err
    assert lines[0].startswith(f"{code_name}: "), lines[0]
    assert _run_ids(workspace) == before


# -- criterion 6: --run-id is required ----------------------------------------------------


def test_without_run_id_the_command_refuses_before_any_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path, "repeatable")
    before = _run_ids(workspace)
    called = _refuse_calls(monkeypatch)

    with pytest.raises(SystemExit) as exited:
        main([COMMAND, str(workspace)])

    assert isinstance(exited.value.code, str), exited.value.code
    assert "--run-id" in exited.value.code
    assert called == []
    assert _run_ids(workspace) == before


def test_without_run_id_the_process_exits_1_with_the_message_on_stderr(tmp_path: Path) -> None:
    """The interpreter prints a string ``SystemExit`` on stderr and exits 1."""
    workspace = tmp_path / "empty"
    GenesisService(workspace).close()

    done = subprocess.run(
        [sys.executable, "-m", "genesis", COMMAND, str(workspace)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
        check=False,
    )

    assert done.returncode == 1, (done.returncode, done.stderr)
    assert "--run-id" in done.stderr, done.stderr
    assert done.stdout == "", done.stdout
    assert _run_ids(workspace) == []


# -- criterion 7: the parser ---------------------------------------------------------------


def test_conformance_check_is_a_subcommand_taking_a_run_id() -> None:
    assert COMMAND in _subcommands(), sorted(_subcommands())
    args = build_parser().parse_args([COMMAND, ".", "--run-id", "r"])
    assert args.command == COMMAND
    assert args.run_id == "r"


def test_the_help_names_run_id_and_says_it_replays_and_calls_functions_again(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main([COMMAND, "--help"])
    assert exited.value.code == 0
    text = capsys.readouterr().out
    words = _words(text)
    assert "--run-id" in text, text
    assert "--output" not in text, text
    assert "replay" in words, text
    assert "declared function" in words, text
    assert "again" in words, text


def test_the_parser_offers_no_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert COMMAND in _subcommands(), sorted(_subcommands())
    with pytest.raises(SystemExit) as exited:
        build_parser().parse_args([COMMAND, ".", "--output", "x"])
    assert exited.value.code == 2
    assert "--output" in capsys.readouterr().err


# -- criterion 12: the pages --------------------------------------------------------------


def _section(text: str, heading: str) -> str:
    """The body under ``heading`` up to the next heading of the same or a higher level."""
    lines = text.splitlines()
    level = len(heading) - len(heading.lstrip("#"))
    start = next((i for i, line in enumerate(lines) if line.strip() == heading), None)
    assert start is not None, f"no heading {heading!r}"
    body: list[str] = []
    for line in lines[start + 1 :]:
        match = re.match(r"(#+) ", line)
        if match and len(match.group(1)) <= level:
            break
        body.append(line)
    return "\n".join(body)


def test_the_readme_endpoints_name_the_command_and_its_exit_rule() -> None:
    section = _section((ROOT / "README.md").read_text(encoding="utf-8"), "## 8. Useful endpoints")
    rows = [line for line in section.splitlines() if "genesis conformance-check" in line]
    assert len(rows) == 1, rows
    row = rows[0]
    assert "genesis conformance-check <workspace> --run-id <id>" in row, row
    words = _words(row)
    assert re.search(r"no (api|http) (route|endpoint)", words), row
    assert "conforms" in row and "exit" in words and "0" in row, row


def _architecture() -> str:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.is_file():
        pytest.skip("docs/ is not in this checkout")
    return page.read_text(encoding="utf-8")


def test_the_architecture_replay_section_describes_the_conformance_check() -> None:
    section = _section(_architecture(), "### 5.5 Replay")
    paragraphs = [part for part in re.split(r"\n\s*\n|\n(?=- )", section) if "conformance" in part]
    assert paragraphs, "§5.5 Replay says nothing about the conformance check"
    text = "\n".join(paragraphs)
    words = _words(text)
    assert "-conformance-" in text, "the child's id form is not named"
    assert "settle" in words, "second calls after the child settles are not described"
    for field in COMPARED_FIELDS:
        assert field in text, f"compared field {field} is not named"
    assert "metadata" in text
    for status in ("conforms", "does_not_conform", "incomplete"):
        assert status in text, f"status {status} is not named"
    for reason in (
        "function_disagreed",
        "replay_mismatched",
        "replay_not_comparable",
        "function_not_called",
    ):
        assert reason in text, f"reason {reason} is not named"
    assert "not_checked" in text
    assert "functions" in text and "only" in words and "replay" in words


def test_the_architecture_cli_section_names_the_command() -> None:
    section = _section(_architecture(), "### CLI")
    assert "conformance-check" in section, section
