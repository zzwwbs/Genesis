"""backup, export and integrity-check take the arguments their help names.

Finding 9 of the 2026-11-28 Gemini pilot: ``genesis backup`` said it backed up
the local database but looked up a run named ``run-1`` first, ``genesis export``
without ``--run-id`` or ``--experiment`` exported ``run-1``, and
``genesis integrity-check`` showed its positional as a bare ``path`` while
taking a compiled build directory.

Plan decision d44 settles backup's scope: ``genesis backup`` copies the whole
local database and the object files it references, so it takes no run at all.
Export still names what it exports, and refuses when it was given neither a run
nor an experiment rather than exporting a run the researcher did not name.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from genesis import cli
from genesis.cli import main
from genesis.service import GenesisService
from tests.test_cli_commands import workspace  # noqa: F401 - the shared fixture

ROOT = Path(__file__).resolve().parents[1]


def _printed(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    main(list(argv))
    return json.loads(capsys.readouterr().out)


def _help(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--help"])
    assert exited.value.code == 0
    return capsys.readouterr().out


@pytest.fixture
def empty_workspace(tmp_path: Path) -> Path:
    """An initialised workspace with a database and no runs."""
    service = GenesisService(tmp_path)
    try:
        assert service.list_runs() == []
    finally:
        service.close()
    return tmp_path


# -- backup takes no run -------------------------------------------------------


def test_backup_copies_the_database_in_a_workspace_with_no_runs(
    empty_workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = _printed(capsys, "backup", str(empty_workspace), "-o", "backups/genesis.db")
    assert result["status"] == "backed-up"
    assert Path(result["path"]).is_file()
    assert Path(result["objects_path"]).is_dir()


def test_backup_refuses_a_run_id(empty_workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    destination = empty_workspace / "backups" / "x.db"
    with pytest.raises(SystemExit) as exited:
        main(["backup", str(empty_workspace), "--run-id", "done", "-o", "backups/x.db"])
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "--run-id" in err and "unrecognized" in err
    assert not destination.exists()


def test_the_service_backup_takes_no_run_id(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        assert not hasattr(service, "backup_run")
        parameters = list(inspect.signature(GenesisService.backup_database).parameters)
        assert parameters == ["self", "destination"]
        result = service.backup_database("backups/genesis.db")
    finally:
        service.close()
    assert set(result) == {"path", "objects_path", "status"}
    assert result["status"] == "backed-up"
    assert Path(result["path"]).is_file()
    assert Path(result["objects_path"]).is_dir()


def test_backup_still_requires_an_output(empty_workspace: Path) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["backup", str(empty_workspace)])
    assert exited.value.code == "backup requires --output"


# -- export names what it exports ----------------------------------------------


def test_export_without_a_run_or_experiment_is_refused(
    workspace: Path,  # noqa: F811 - the shared fixture
    capsys: pytest.CaptureFixture[str],
) -> None:
    destination = workspace / "exports" / "x"
    with pytest.raises(SystemExit) as exited:
        main(["export", str(workspace), "-o", "exports/x"])
    assert exited.value.code == "export requires --run-id or --experiment"
    assert not destination.exists()


# -- the help says what each command takes -------------------------------------


def test_the_command_list_names_backup_and_integrity_check_as_they_are(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--help"])
    assert exited.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    backup = next(line for line in lines if line.strip().startswith("backup"))
    assert "whole local database" in backup
    assert "object files" in backup
    integrity = next(line for line in lines if line.strip().startswith("integrity-check"))
    assert "compiled build directory" in integrity


def test_backup_help_takes_no_run(capsys: pytest.CaptureFixture[str]) -> None:
    text = _help(capsys, "backup")
    assert "--run-id" not in text
    assert "run" not in text


def test_backup_help_says_it_copies_the_whole_local_database(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _help(capsys, "backup")
    assert "whole local database" in text
    assert "object files" in text


def test_export_help_names_the_run_and_the_experiment(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _help(capsys, "export")
    assert "one run's bundle" in text
    assert "--run-id" in text
    assert "experiment's tables" in text
    assert "--experiment" in text


def test_integrity_check_help_names_a_compiled_build_directory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _help(capsys, "integrity-check")
    assert "BUILD_DIR" in text
    assert "compiled build directory" in text


# -- the other exits and defaults are kept -------------------------------------


def test_integrity_check_still_refuses_a_workspace(
    workspace: Path,  # noqa: F811 - the shared fixture
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["integrity-check", str(workspace)])
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("BUILD_INTEGRITY: ")
    assert "Traceback" not in err


def test_integrity_check_still_reads_a_build(
    workspace: Path,  # noqa: F811 - the shared fixture
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _printed(capsys, "integrity-check", str(workspace / "builds" / "tables")) == {
        "valid": True
    }


def test_status_still_defaults_to_run_1(
    workspace: Path,  # noqa: F811 - the shared fixture
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["status", str(workspace)])
    assert exited.value.code == 1
    assert capsys.readouterr().err.strip() == "NOT_FOUND: run-1"


def test_the_parser_still_offers_run_id_to_the_other_commands() -> None:
    parser = cli.build_parser()
    for command in ("status", "run", "export", "import"):
        assert parser.parse_args([command, "."]).run_id is None


# -- the pages -----------------------------------------------------------------


def test_the_readme_says_what_backup_export_and_integrity_check_take() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start = readme.index("- **Exports.**")
    end = readme.index("\n- **Revised analyses.**", start)
    exports = readme[start:end]
    assert "genesis export --run-id <id> --output <dir>" in exports
    assert "genesis export --experiment <id> --output <dir>" in exports
    assert "refused when neither" in exports
    assert "genesis backup <workspace> --output <file>" in exports
    assert "whole local database" in exports
    assert "genesis integrity-check <build-dir>" in exports
    assert "compiled build directory" in exports


def test_the_pilot_page_says_finding_9_backup_and_integrity_check_are_settled() -> None:
    page = ROOT / "docs" / "findings" / "2026-11-28-gemini-pilot.md"
    if not page.is_file():
        pytest.skip("docs/ is not in this checkout")
    text = page.read_text(encoding="utf-8")
    start = text.index("### 9.")
    end = text.index("\n### ", start + 1)
    finding = text[start:end]
    assert "cli-commands-say-what-they-take" in finding
