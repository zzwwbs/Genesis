"""Tests that read a private document skip by name where it is absent (Issue #435).

``devtools/publish_main.sh`` strips the private paths (``docs/`` among them)
from the published tree, and CI on ``main`` then failed with
``FileNotFoundError`` in 22 tests that read one of three private documents.
These tests copy the checkout to a temporary directory and run those 22 node
ids there with pytest, in a subprocess using the interpreter running this test:

- without the private paths (criteria 1 and 5): every node is skipped, none
  fails or errors, and each skip reason names the repository-relative path of
  the document the test reads;
- with the three documents present but holding none of the expected text
  (criterion 4): no node is skipped and none passes, so the guard is decided by
  the file's existence only and nothing swallows the failed comparison.

The real checkout is never written to: the copies live under ``tmp_path``, the
subprocess runs with the copy as its working directory and its ``pythonpath``
(``pyproject.toml`` puts ``.`` and ``src`` first), and the cache provider is off.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_PATHS_LIST = ROOT / "devtools" / "private-paths.txt"

ARCHITECTURE = "docs/GENESIS_Architecture.md"
DESIGN_NOTE = "docs/plans/2026-12-10-one-package-one-record-design.md"
CONCURRENCY_SPEC = "docs/plans/2026-09-11-concurrent-model-calls-specification.md"
DOCUMENTS = (ARCHITECTURE, DESIGN_NOTE, CONCURRENCY_SPEC)

# The 22 node ids that failed in CI on main (run 50333167327), each with the
# private document it reads.
NODES: dict[str, str] = {
    "tests/test_declaration_reads_writes_checked.py::"
    "test_the_architecture_page_states_the_package_level_checks": ARCHITECTURE,
    "tests/test_agent_edits_through_session.py::"
    "test_architecture_page_describes_agent_mode_sessions": ARCHITECTURE,
    "tests/test_agent_session_portal_review.py::"
    "test_architecture_describes_the_agent_session_in_the_portal": ARCHITECTURE,
    "tests/test_agent_session_portal_review.py::"
    "test_architecture_web_ui_names_the_code_tab_and_agent_header": ARCHITECTURE,
    "tests/test_agent_session_routes_and_portal.py::"
    "test_architecture_names_the_routes_and_view_keys_for_agent_sessions": ARCHITECTURE,
    "tests/test_agent_session_routes_and_portal.py::"
    "test_architecture_lists_the_new_routes_under_the_origin_check": ARCHITECTURE,
    "tests/test_elicitation_declaration_evidence_required.py::"
    "test_the_architecture_page_states_the_evidence_rule": ARCHITECTURE,
    "tests/test_import_carries_package_code.py::"
    "test_the_architecture_import_bullet_names_code": ARCHITECTURE,
    "tests/test_elicitation_evidence_checked_before_approval.py::"
    "test_the_architecture_page_states_the_guided_compiles_record": ARCHITECTURE,
    "tests/test_agent_declared_code_session_completed.py::"
    "test_architecture_section_describes_agent_proposed_code": ARCHITECTURE,
    "tests/test_run_estimated_cost_summary.py::"
    "test_the_concurrency_specification_says_the_summary_reads_discarded_calls": CONCURRENCY_SPEC,
    "tests/test_session_mode_change_portal.py::"
    "test_architecture_says_how_the_portal_offers_the_change_of_mode": ARCHITECTURE,
    "tests/test_session_mode_change_portal.py::"
    "test_architecture_web_ui_names_the_change_of_mode": ARCHITECTURE,
    "tests/test_session_continues_across_modes.py::"
    "test_architecture_section_describes_the_change_of_mode": ARCHITECTURE,
    "tests/test_undeclared_package_code_compile_gate.py::"
    "test_the_architecture_page_states_the_gate": ARCHITECTURE,
    "tests/test_used_extension_hashes_enforced.py::"
    "test_design_note_t7_second_gap_is_closed": DESIGN_NOTE,
    "tests/test_used_extension_hashes_enforced.py::"
    "test_design_note_known_gap_three_is_closed": DESIGN_NOTE,
    "tests/test_used_extension_hashes_enforced.py::"
    "test_design_note_todays_behaviour_is_unchanged": DESIGN_NOTE,
    "tests/test_used_extension_hashes_enforced.py::"
    "test_architecture_extension_row_states_the_refusal": ARCHITECTURE,
    "tests/test_used_extensions_pinned.py::test_design_note_t7_first_gap_is_closed": DESIGN_NOTE,
    "tests/test_used_extensions_pinned.py::"
    "test_architecture_run_row_names_used_extensions": ARCHITECTURE,
    "tests/test_used_extensions_pinned.py::test_design_note_closes_gap_two_only": DESIGN_NOTE,
}

# Not private, but never part of a checkout's sources: left out of the copy.
_NOT_COPIED = {".git", ".venv", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _private_paths() -> list[str]:
    """The paths ``devtools/private-paths.txt`` lists, or none where it is absent.

    On a published tree the list itself is absent (``devtools`` is private), and
    the private paths are already gone, so the copy is taken as it stands.
    """
    if not PRIVATE_PATHS_LIST.is_file():
        return []
    paths = []
    for line in PRIVATE_PATHS_LIST.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            paths.append(entry.strip("/"))
    return paths


def _copy_checkout(destination: Path) -> Path:
    """Copy the checkout to ``destination`` without its private paths."""
    private = set(_private_paths())

    def ignore(directory: str, names: list[str]) -> set[str]:
        relative = Path(directory).relative_to(ROOT)
        left_out = set()
        for name in names:
            path = (relative / name).as_posix()
            if name in _NOT_COPIED or name == "__pycache__" or path in private:
                left_out.add(name)
        return left_out

    shutil.copytree(ROOT, destination, ignore=ignore, symlinks=True)
    return destination


def _run_nodes(
    copy: Path, report: Path
) -> tuple[subprocess.CompletedProcess[str], dict[str, dict[str, str]]]:
    """Run the 22 node ids in ``copy``; return the process and each node's result."""
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTEST_ADDOPTS"}}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            f"--junitxml={report}",
            *NODES,
        ],
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert report.is_file(), process.stdout + process.stderr
    results: dict[str, dict[str, str]] = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        module = case.get("classname", "")
        node = module.replace(".", "/") + ".py::" + case.get("name", "")
        outcome = {"status": "passed", "message": "", "detail": ""}
        for child in case:
            if child.tag in {"skipped", "failure", "error"}:
                outcome = {
                    "status": child.tag,
                    "message": child.get("message") or "",
                    "detail": child.text or "",
                }
                break
        results[node] = outcome
    return process, results


def _git_state() -> tuple[str, ...] | None:
    """HEAD, the index and the working tree's status, where ROOT is a git checkout."""
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        return None

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout

    return (
        git("rev-parse", "HEAD"),
        git("rev-parse", "--abbrev-ref", "HEAD"),
        git("diff", "--cached", "--name-status"),
        git("status", "--porcelain=v1"),
    )


def test_the_22_tests_skip_naming_the_missing_document(tmp_path: Path) -> None:
    before = _git_state()
    copy = _copy_checkout(tmp_path / "published")
    for document in DOCUMENTS:
        assert not (copy / document).exists(), f"{document} was copied"

    process, results = _run_nodes(copy, tmp_path / "published.xml")
    output = process.stdout + process.stderr

    assert sorted(results) == sorted(NODES), output
    not_skipped = {
        node: result["status"] for node, result in results.items() if result["status"] != "skipped"
    }
    assert not_skipped == {}, output
    unnamed = {
        node: result["message"].strip()
        for node, result in results.items()
        if NODES[node] not in result["message"]
    }
    assert unnamed == {}, "skip reasons that do not name the document read:\n" + output
    assert process.returncode == 0, output
    assert _git_state() == before


def test_a_present_document_without_the_expected_text_still_fails(tmp_path: Path) -> None:
    before = _git_state()
    copy = _copy_checkout(tmp_path / "changed")
    for document in DOCUMENTS:
        target = copy / document
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# Placeholder\n\nThis page no longer says anything.\n", encoding="utf-8")

    process, results = _run_nodes(copy, tmp_path / "changed.xml")
    output = process.stdout + process.stderr

    assert sorted(results) == sorted(NODES), output
    skipped = sorted(node for node, result in results.items() if result["status"] == "skipped")
    passed = sorted(node for node, result in results.items() if result["status"] == "passed")
    assert skipped == [], output
    assert passed == [], output
    not_found = sorted(
        node
        for node, result in results.items()
        if "FileNotFoundError" in result["message"] + result["detail"]
    )
    assert not_found == [], output
    assert process.returncode == 1, output
    assert _git_state() == before
