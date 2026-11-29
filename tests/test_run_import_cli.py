"""``genesis import-run`` imports a run bundle copied inside the workspace.

Finding 9 of the 2026-11-28 Gemini pilot: no CLI command imported a run
bundle; ``genesis import`` takes a study package. ``import-run`` goes through
``GenesisService.import_run`` and prints its result. A bundle that resolves
outside the workspace is refused by ``import_run`` with a
``WORKSPACE_CONTAINMENT`` line that says to copy the bundle inside, and the
refused import leaves no run behind.

Event ids are globally unique, so a round trip exports from one workspace and
imports into a second, fresh one ("workspace B").
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from genesis.cli import main
from genesis.service import GenesisService
from tests.test_cli_commands import workspace  # noqa: F401 - the shared fixture


def _printed(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    main(list(argv))
    return json.loads(capsys.readouterr().out)


def _exits_1(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """Run ``main``; it must exit 1 without a traceback. Return its stderr."""
    with pytest.raises(SystemExit) as exited:
        main(list(argv))
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return err


def _help(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--help"])
    assert exited.value.code == 0
    return capsys.readouterr().out


def _exported(ws: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """Export the fixture's ``done`` run to ``<ws>/exports/done``."""
    exported = _printed(capsys, "export", str(ws), "--run-id", "done", "-o", "exports/done")
    assert exported["status"] == "exported"
    bundle = ws / "exports" / "done"
    assert bundle.is_dir()
    return bundle


def _fresh(path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    """A second, fresh workspace made by ``genesis init``."""
    main(["init", str(path)])
    capsys.readouterr()
    return path


def _event_ids(capsys: pytest.CaptureFixture[str], ws: Path, run_id: str) -> list[str]:
    trace = _printed(capsys, "trace", str(ws), "--run-id", run_id)
    return [str(event["event_id"]) for event in trace["events"]]


def _assert_no_run(capsys: pytest.CaptureFixture[str], ws: Path, run_id: str) -> None:
    err = _exits_1(capsys, "status", str(ws), "--run-id", run_id)
    assert err.strip() == f"NOT_FOUND: {run_id}"


def _assert_copy_refusal(err: str) -> None:
    lines = err.strip().splitlines()
    assert len(lines) == 1, err
    assert lines[0].startswith("WORKSPACE_CONTAINMENT: "), err
    assert "copy" in lines[0].lower(), err


def _command_help_line(text: str, command: str) -> str:
    """The ``genesis --help`` entry for ``command``, with its wrapped help."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        words = line.split()
        if words and words[0] == command:
            entry = line
            # argparse wraps a long help onto deeper-indented lines.
            indent = len(line) - len(line.lstrip())
            for following in lines[index + 1 :]:
                deeper = len(following) - len(following.lstrip()) > indent
                if not following.strip() or not deeper:
                    break
                if following.split()[0] in {"import", "import-run"}:
                    break
                entry += " " + following.strip()
            return " ".join(entry.split()).lower()
    raise AssertionError(f"{command!r} is not listed in:\n{text}")


# -- criteria 1 and 2: the command imports a run bundle ----------------------


def test_a_bundle_copied_into_a_second_workspace_imports_and_is_read_back(
    workspace: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = _exported(workspace, capsys)
    source_ids = _event_ids(capsys, workspace, "done")
    assert source_ids

    b = _fresh(tmp_path / "b", capsys)
    shutil.copytree(bundle, b / "imports" / "done")

    result = _printed(capsys, "import-run", str(b), "--bundle", "imports/done")
    assert result["run_id"] == "done"
    assert result["status"] == "imported"
    assert result["events"] == len(source_ids)

    status = _printed(capsys, "status", str(b), "--run-id", "done")
    assert status["id"] == "done"
    assert _event_ids(capsys, b, "done") == source_ids


def test_run_id_names_the_imported_run(
    workspace: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = _exported(workspace, capsys)
    b = _fresh(tmp_path / "b", capsys)
    shutil.copytree(bundle, b / "imports" / "done")

    result = _printed(
        capsys, "import-run", str(b), "--bundle", "imports/done", "--run-id", "copied"
    )
    assert result["run_id"] == "copied"
    assert result["status"] == "imported"

    assert _printed(capsys, "status", str(b), "--run-id", "copied")["id"] == "copied"


# -- criterion 3: the bundle is required --------------------------------------


def test_import_run_requires_a_bundle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    b = _fresh(tmp_path / "b", capsys)
    with pytest.raises(SystemExit) as exited:
        main(["import-run", str(b)])
    assert exited.value.code == "import-run requires --bundle"


# -- criteria 4 to 6: a bundle outside the workspace is refused ---------------


def test_a_bundle_outside_the_workspace_is_refused_with_a_copy_inside_line(
    workspace: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = _exported(workspace, capsys)
    b = _fresh(tmp_path / "b", capsys)
    given = str(bundle.resolve())

    err = _exits_1(capsys, "import-run", str(b), "--bundle", given)
    _assert_copy_refusal(err)
    assert given in err

    _assert_no_run(capsys, b, "done")


def test_a_symlink_inside_the_workspace_to_an_outside_bundle_is_refused(
    workspace: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = _exported(workspace, capsys)
    b = _fresh(tmp_path / "b", capsys)
    (b / "imports").mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(bundle.resolve(), b / "imports" / "linked", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create a symbolic link")

    err = _exits_1(capsys, "import-run", str(b), "--bundle", "imports/linked")
    _assert_copy_refusal(err)

    _assert_no_run(capsys, b, "done")


def test_the_service_refuses_an_outside_bundle_with_the_same_message(
    workspace: Path,  # noqa: F811
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = _exported(workspace, capsys)
    b = _fresh(tmp_path / "b", capsys)

    service = GenesisService(b)
    try:
        with pytest.raises(ValueError) as refused:
            service.import_run(str(bundle.resolve()))
        message = str(refused.value)
        assert message.startswith("WORKSPACE_CONTAINMENT: "), message
        assert "copy" in message.lower(), message
        assert service.list_runs() == []
    finally:
        service.close()


# -- criteria 7 to 9: what stays as it was ------------------------------------


def test_export_outside_the_workspace_keeps_the_escape_message(
    workspace: Path,  # noqa: F811
    tmp_path_factory: pytest.TempPathFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    outside = tmp_path_factory.mktemp("outside") / "done"
    err = _exits_1(capsys, "export", str(workspace), "--run-id", "done", "-o", str(outside))
    assert err.startswith("WORKSPACE_CONTAINMENT: path escapes workspace: "), err


def test_help_lists_import_run_for_bundles_and_import_for_packages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _help(capsys)
    assert "run bundle" in _command_help_line(text, "import-run")
    assert "study package" in _command_help_line(text, "import")


def test_import_run_help_names_its_options_and_the_containment_rule(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _help(capsys, "import-run")
    assert "--bundle" in text
    assert "--run-id" in text
    flat = " ".join(text.split()).lower()
    assert "inside" in flat and "workspace" in flat, text


def test_importing_into_the_source_workspace_still_collides(
    workspace: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    _exported(workspace, capsys)
    ws = str(workspace)
    err = _exits_1(capsys, "import-run", ws, "--bundle", "exports/done", "--run-id", "again")
    assert err.startswith("ALREADY_EXISTS: "), err
    _assert_no_run(capsys, workspace, "again")
