"""Issue #264: every DOMAIN_UPDATE_UNPERFORMED message names its index and op.

#257 wrote the index and the requested op only into the different-op message of
``_validate_domain_updates``. The no-effect and missing-process branches still
printed ``update on state '<state>' ...``, so ``genesis compile``, which prints
only the message, did not say which update was refused or which op it asked for.

Each case compiles a copy of ``tests/golden_studies/clickbait_mini`` in
``tmp_path`` with one update appended to ``domain.updates`` (index 3), through
``StudyCompiler(...).compile(...)``. No checked-in fixture is changed.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from genesis.compiler import StudyCompiler, ValidationIssue

REPO = Path(__file__).resolve().parents[1]
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
TYPE_CODE = "DOMAIN_UPDATE_TYPE_INVALID"
UNPERFORMED = "DOMAIN_UPDATE_UNPERFORMED"

# clickbait_mini declares three updates, so an appended one has index 3.
APPENDED = 3


def _compile_issues(package: Path, output: Path) -> list[Any]:
    """The compile's errors, or an empty list when it builds."""
    try:
        StudyCompiler(package).compile(output)
    except ValidationIssue as refused:
        return list(refused.issues)
    return []


def _dotted(pointer: str) -> str:
    return pointer.lstrip("/").replace("/", ".")


def _coded(issues: list[Any], code: str) -> list[Any]:
    return [issue for issue in issues if issue.code == code]


def _show(issues: list[Any]) -> list[tuple[str, str, str]]:
    return [(issue.code, issue.json_pointer, issue.message) for issue in issues]


def _one_unperformed_at_appended(tmp_path: Path, declared_by: str) -> Any:
    """Append ``{creator-memory, put, <declared_by>}`` and return its one refusal."""
    package = tmp_path / "pkg"
    shutil.copytree(MINI, package)
    path = package / "domain.yaml"
    document = yaml.safe_load(path.read_text())
    document["updates"].append({"state": "creator-memory", "op": "put", "declared_by": declared_by})
    path.write_text(yaml.safe_dump(document, sort_keys=False))

    issues = _compile_issues(package, tmp_path / "build")
    refused = _coded(issues, UNPERFORMED)
    assert len(refused) == 1, _show(issues)
    [issue] = refused
    assert _dotted(issue.json_pointer) == f"domain.updates.{APPENDED}", issue.json_pointer
    assert issue.severity == "error", issue.severity
    assert issue.source_file == "domain.yaml", issue.source_file
    # put fits an object state: only the unperformed refusal applies.
    assert _coded(issues, TYPE_CODE) == [], _show(issues)
    return issue


def test_the_no_effect_message_names_index_state_op_and_process(tmp_path: Path) -> None:
    """Criterion 1: form-strategy declares no state effect on creator-memory."""
    issue = _one_unperformed_at_appended(tmp_path, "form-strategy")
    message = issue.message
    assert f"update {APPENDED} " in message, message
    assert f"update {APPENDED} on state 'creator-memory'" in message, message
    assert "'creator-memory'" in message, message
    assert "'put'" in message, message
    assert "'form-strategy'" in message, message
    assert "no state effect" in message, message
    assert "never change" in message, message


def test_the_missing_process_message_names_index_state_op_and_process(tmp_path: Path) -> None:
    """Criterion 2: declared_by names no process in openness.processes."""
    issue = _one_unperformed_at_appended(tmp_path, "missing-performer")
    message = issue.message
    assert f"update {APPENDED} " in message, message
    assert f"update {APPENDED} on state 'creator-memory'" in message, message
    assert "'creator-memory'" in message, message
    assert "'put'" in message, message
    assert "'missing-performer'" in message, message
    assert "openness.processes" in message, message
