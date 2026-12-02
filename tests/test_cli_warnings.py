"""`genesis validate` and `genesis compile` print the warnings validation found.

The compile warnings went into the build's ``validation_report.json``, and
``GenesisService.compile_study`` returned them with the workspace's
``MODEL_PROFILE_UNRESOLVED``, but two CLI paths printed none of them:
``genesis validate`` printed only ``valid``, ``study_id`` and ``build_hash``,
and ``genesis compile`` without a workspace only its build keys. A researcher
who validated from the command line never saw that a run would refuse the
study's model.

Every path now prints a ``warnings`` list. ``validate`` finds a workspace by
one test of one directory, as ``compile`` does: the common directory of the
source and ``-o``, or without ``-o`` of the source and the current directory
-- never its scratch build directory.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.cli import main
from genesis.compiler import StudyCompiler
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "specification"
# A package whose generative processes call two models, so a workspace with no
# local profile for them reports MODEL_PROFILE_UNRESOLVED.
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
UNSUPPORTED = "MODEL_PROVIDER_UNSUPPORTED"
UNRESOLVED = "MODEL_PROFILE_UNRESOLVED"


# --- helpers ------------------------------------------------------------------------


def _google_package(root: Path) -> Path:
    """The specification fixture with one model on ``provider: google``."""
    package = root / "spec"
    shutil.copytree(FIXTURE, package)
    path = package / "models.yaml"
    document = yaml.safe_load(path.read_text())
    document["models"] = [
        {
            "id": "study-model",
            "provider": "google",
            "model": "gemini-frozen",
            "capabilities": ["structured-output"],
            "parameters": {"temperature": 0},
        }
    ]
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return package


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """Run the CLI, and return the one JSON document it printed."""
    capsys.readouterr()
    main(argv)
    out = capsys.readouterr().out
    return json.loads(out)


def _report_warnings(build: Path) -> list[dict[str, Any]]:
    return list(json.loads((build / "validation_report.json").read_text())["warnings"])


def _codes(warnings: list[dict[str, Any]]) -> list[str]:
    return [warning["code"] for warning in warnings]


def _workspace(root: Path, capsys: pytest.CaptureFixture[str]) -> tuple[Path, Path]:
    """A workspace made by `genesis init`, with no local profile, holding the mini package."""
    workspace = root / "workspace"
    _run(["init", str(workspace)], capsys)
    assert (workspace / ".genesis").is_dir()
    package = workspace / "studies" / "mini"
    package.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(MINI, package)
    return workspace, package


def _scratch_outside(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Move the temporary-file location outside every workspace in the test."""
    scratch = root / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def _recorded(workspace: Path, study_id: str) -> tuple[list[Any], list[Any]]:
    """The builds and package versions the workspace has recorded."""
    service = GenesisService(workspace)
    try:
        return (
            list(service.persistence.list_study_builds()),
            list(service.persistence.list_package_versions(study_id)),
        )
    finally:
        service.close()


def _study_id(package: Path) -> str:
    return str(yaml.safe_load((package / "study.yaml").read_text())["study_id"])


# --- criterion 1: validate prints the build's warnings ------------------------------


def test_validate_prints_the_unsupported_provider_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _google_package(tmp_path)
    monkeypatch.chdir(tmp_path)
    printed = _run(["validate", str(package)], capsys)
    # The keys printed today keep their names and values.
    assert printed["valid"] is True
    assert printed["study_id"] == "platform-governance"
    assert isinstance(printed["build_hash"], str) and printed["build_hash"]
    warnings = printed["warnings"]
    unsupported = [warning for warning in warnings if warning["code"] == UNSUPPORTED]
    assert len(unsupported) == 1, warnings
    entry = unsupported[0]
    assert entry["severity"] == "warning"
    assert entry["path"] and entry["message"]
    # They are the entries of the build's own validation report.
    build = StudyCompiler(package).compile(tmp_path / "reference")
    assert warnings == _report_warnings(build.path)
    assert printed["build_hash"] == build.build_hash


def test_validate_of_a_package_with_no_warnings_prints_an_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "spec"
    shutil.copytree(FIXTURE, package)
    monkeypatch.chdir(tmp_path)
    printed = _run(["validate", str(package)], capsys)
    assert printed["valid"] is True
    assert printed["warnings"] == []


def test_validate_with_output_prints_the_warnings_and_keeps_no_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _google_package(tmp_path)
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "check"
    printed = _run(["validate", str(package), "-o", str(target)], capsys)
    assert UNSUPPORTED in _codes(printed["warnings"])
    assert not target.exists()


# --- criterion 2: compile without a workspace prints them too -----------------------


def test_compile_without_a_workspace_prints_the_reports_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _google_package(tmp_path)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "b"
    printed = _run(["compile", str(package), "-o", str(out)], capsys)
    # The present keys stay, with their values.
    assert printed["study_id"] == "platform-governance"
    assert printed["path"] == str(out.resolve())
    assert isinstance(printed["build_hash"], str) and printed["build_hash"]
    assert isinstance(printed["manifest"], dict)
    assert printed["warnings"] == _report_warnings(out)
    assert UNSUPPORTED in _codes(printed["warnings"])
    assert not (tmp_path / ".genesis").exists()


# --- criterion 3: the workspace's profile warning, by the workspace rule -------------


def test_compile_in_a_workspace_prints_the_unresolved_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, package = _workspace(tmp_path, capsys)
    monkeypatch.chdir(workspace)
    printed = _run(["compile", str(package), "-o", str(workspace / "builds" / "mini")], capsys)
    assert UNRESOLVED in _codes(printed["warnings"])


def test_validate_from_inside_the_workspace_prints_the_unresolved_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, package = _workspace(tmp_path, capsys)
    _scratch_outside(tmp_path, monkeypatch)
    monkeypatch.chdir(workspace)
    printed = _run(["validate", "studies/mini"], capsys)
    assert printed["valid"] is True
    unresolved = [warning for warning in printed["warnings"] if warning["code"] == UNRESOLVED]
    assert unresolved, printed["warnings"]
    for warning in unresolved:
        assert warning["severity"] == "warning"
        assert warning["path"] and warning["message"]
    builds, versions = _recorded(workspace, _study_id(package))
    assert builds == [] and versions == []


def test_validate_with_output_inside_the_workspace_prints_the_unresolved_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, package = _workspace(tmp_path, capsys)
    _scratch_outside(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    target = workspace / "builds" / "check"
    printed = _run(["validate", str(package), "-o", str(target)], capsys)
    assert UNRESOLVED in _codes(printed["warnings"])
    assert not target.exists()
    builds, versions = _recorded(workspace, _study_id(package))
    assert builds == [] and versions == []
    assert not (elsewhere / ".genesis").exists()


def test_validate_from_outside_the_workspace_prints_only_the_builds_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, package = _workspace(tmp_path, capsys)
    _scratch_outside(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    printed = _run(["validate", str(package)], capsys)
    reference = StudyCompiler(package).compile(tmp_path / "reference")
    expected = _report_warnings(reference.path)
    assert expected, "the mini package compiles with warnings of its own"
    assert printed["warnings"] == expected
    assert UNRESOLVED not in _codes(printed["warnings"])
    assert not (elsewhere / ".genesis").exists()
    assert not (tmp_path / ".genesis").exists()
    builds, versions = _recorded(workspace, _study_id(package))
    assert builds == [] and versions == []


# --- criterion 4: printing warnings changes no build --------------------------------


def test_compile_without_a_workspace_builds_what_the_compiler_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _google_package(tmp_path)
    monkeypatch.chdir(tmp_path)
    printed = _run(["compile", str(package), "-o", str(tmp_path / "cli")], capsys)
    direct = StudyCompiler(package).compile(tmp_path / "direct")
    assert printed["build_hash"] == direct.build_hash


def test_a_workspace_compile_keeps_the_profile_warning_out_of_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace, package = _workspace(tmp_path, capsys)
    monkeypatch.chdir(workspace)
    out = workspace / "builds" / "mini"
    printed = _run(["compile", str(package), "-o", str(out)], capsys)
    assert UNRESOLVED in _codes(printed["warnings"])
    assert UNRESOLVED not in _codes(_report_warnings(out))
