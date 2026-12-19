"""Tests whose private path is absent skip with a reason naming that path (Issue #440).

#435 routed the tests that failed on ``main`` through ``read_private``, whose
skip reason names the file read. The tests that already had a hand-written
guard kept reasons such as "docs/ is local-only" or "the finding is not in this
checkout", which name no path below the top-level entry. These tests copy the
checkout to a temporary directory and run the guarded tests there with pytest,
in a subprocess using the interpreter running this test:

- without the private paths (criteria 1 and 5): every selected node, and the
  one module skipped at collection, is reported skipped, none fails or errors,
  and each skip reason contains the repository-relative path the test needs;
- with every ``docs/`` path the tests read present as an empty placeholder
  (criterion 6): no node is skipped and none passes, so the guard is decided by
  existence alone and a changed document still fails the test.

The real checkout is never written to (criterion 7): the copies live under
``tmp_path``, the subprocess runs with the copy as its working directory, with
``-p no:cacheprovider`` and ``PYTHONDONTWRITEBYTECODE=1``.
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
PILOT = "docs/findings/2026-11-28-gemini-pilot.md"
RECHECK = "docs/findings/2026-12-02-guided-recheck.md"
DESIGN_NOTE = "docs/plans/2026-12-10-one-package-one-record-design.md"
FULL_CHAIN_PACKAGE = "demos/full-chain-package"
BUILD_FULL_CHAIN = "demos/build_full_chain.py"
PAID_GUARD = "demos/paid_guard.py"
DEMO_EXECUTORS = "demos/demo_executors.py"
CLICKBAIT_STUDY = "studies/clickbait_2x2.py"
CLICKBAIT_BUILD = "genesis-workspace/builds/clickbait-2x2-v6"
WORKSPACE_DB = "genesis-workspace/.genesis/genesis.db"

# The documents the ``docs/`` rows read; criterion 6 writes each as an empty file.
DOCUMENTS = (ARCHITECTURE, PILOT, RECHECK, DESIGN_NOTE)

_METHODS_SUMMARY = (
    "tests/test_methods_summary_odd_documented.py::"
    "test_a_package_keeps_the_build_hash_it_had_before_the_methods_summary"
)

# Per-test guards, by node id, each with the path its skip reason must contain.
# A parametrized test all of whose cases are private is selected by its
# function-level node id; the mixed one is selected by its private cases only.
DOCS_NODES: dict[str, str] = {
    "tests/test_undeclared_effects_refused.py::"
    "test_the_architecture_page_describes_the_effect_check_and_its_label": ARCHITECTURE,
    "tests/test_declaration_digest_and_opaque_label.py::"
    "test_the_architecture_page_describes_the_digest_and_the_labels": ARCHITECTURE,
    "tests/test_portal_workspace_durability.py::"
    "test_the_architecture_states_the_counts_the_app_serves": ARCHITECTURE,
    "tests/test_review_low_findings.py::"
    "test_the_architecture_module_table_matches_the_source_tree": ARCHITECTURE,
    "tests/test_methods_summary_odd_documented.py::"
    "test_section_3_documents_the_methods_summary_module": ARCHITECTURE,
    "tests/test_methods_summary_odd_documented.py::"
    "test_section_5_6_documents_the_methods_summary_and_its_keys": ARCHITECTURE,
    "tests/test_exhausted_actor_pauses.py::"
    "test_the_architecture_reliability_section_names_output_invalid": ARCHITECTURE,
    "tests/test_interrupted_replay_child_resume.py::"
    "test_the_architecture_replay_section_names_the_resume_refusal": ARCHITECTURE,
    "tests/test_partial_lineage_attempt_grants.py::"
    "test_the_architecture_full_replay_line_names_partial_and_branch_links": ARCHITECTURE,
    "tests/test_pause_write_failure_settled.py::"
    "test_the_architecture_no_longer_lists_the_pause_exemption": ARCHITECTURE,
    "tests/test_paused_run_replays.py::"
    "test_the_architecture_full_replay_line_names_the_recorded_executor_and_the_grant": (
        ARCHITECTURE
    ),
    "tests/test_portal_protocol_resume_settings.py::"
    "test_the_architecture_ui_line_names_parallel_workers_and_resume_override": ARCHITECTURE,
    "tests/test_portal_run_reasons.py::"
    "test_the_architecture_ui_line_names_failed_run_reasons_and_pause_details": ARCHITECTURE,
    "tests/test_portal_run_settings.py::"
    "test_the_architecture_ui_line_names_profile_load_and_the_operational_fields": ARCHITECTURE,
    "tests/test_reasoning_tokens_priced.py::"
    "test_the_architecture_provider_line_states_the_output_pricing_rule": ARCHITECTURE,
    "tests/test_replay_of_replay_attempt_grants.py::"
    "test_the_architecture_full_replay_line_says_the_allowance_follows_the_lineage": ARCHITECTURE,
    "tests/test_replay_result_compared.py::"
    "test_the_architecture_full_bullet_states_the_replay_result": ARCHITECTURE,
    "tests/test_run_control_roles.py::"
    "test_the_architecture_run_summary_names_created_run_roles": ARCHITECTURE,
    "tests/test_stage_rail_session_version.py::"
    "test_the_architecture_route_line_names_the_optional_version": ARCHITECTURE,
    "tests/test_conformance_command.py::"
    "test_the_architecture_cli_section_names_the_command": ARCHITECTURE,
    "tests/test_conformance_command.py::"
    "test_the_architecture_replay_section_describes_the_conformance_check": ARCHITECTURE,
    "tests/test_run_estimated_cost_portal.py::"
    "test_the_architecture_runs_item_names_the_summary_and_its_fields": ARCHITECTURE,
    "tests/test_run_estimated_cost_portal.py::"
    "test_the_architecture_ui_run_part_names_the_cost_and_its_warning": ARCHITECTURE,
    "tests/test_bundle_carries_study_code.py::"
    "test_the_architecture_export_bullet_states_the_code_record": ARCHITECTURE,
    "tests/test_bundle_carries_study_code.py::"
    "test_the_architecture_import_bullet_states_the_code_check": ARCHITECTURE,
    "tests/test_bundle_outside_code_restored.py::"
    "test_the_import_bullet_no_longer_states_a_replay_does_not_yet_load_the_copy": ARCHITECTURE,
    "tests/test_bundle_outside_code_restored.py::"
    "test_the_import_bullet_states_the_integrity_manifest_lists_the_record_not_the_copies": (
        ARCHITECTURE
    ),
    "tests/test_bundle_outside_code_restored.py::"
    "test_the_import_bullet_states_where_outside_copies_are_restored": ARCHITECTURE,
    "tests/test_restored_outside_code_loaded.py::"
    "test_the_import_bullet_no_longer_says_a_replay_reads_sys_path": ARCHITECTURE,
    "tests/test_restored_outside_code_loaded.py::"
    "test_the_import_bullet_states_a_listed_process_reads_its_copy_never_sys_path": ARCHITECTURE,
    "tests/test_restored_outside_code_loaded.py::"
    "test_the_import_bullet_states_an_absent_or_changed_copy_is_refused": ARCHITECTURE,
    "tests/test_restored_outside_code_loaded.py::"
    "test_the_import_bullet_states_the_generated_module_name": ARCHITECTURE,
    "tests/test_restored_outside_code_reexported.py::"
    "test_the_export_bullet_no_longer_states_the_bare_token_rule": ARCHITECTURE,
    "tests/test_restored_outside_code_reexported.py::"
    "test_the_export_bullet_states_a_listed_process_is_read_from_its_copy": ARCHITECTURE,
    "tests/test_restored_outside_code_reexported.py::"
    "test_the_export_bullet_names_an_absent_or_changed_copy": ARCHITECTURE,
    "tests/test_restored_outside_code_reexported.py::"
    "test_the_export_bullet_states_only_missing_entries_withhold_reexecute": ARCHITECTURE,
    "tests/test_restored_outside_code_reexported.py::"
    "test_t11_no_longer_says_the_bundle_does_not_do_this": DESIGN_NOTE,
    "tests/test_restored_outside_code_reexported.py::test_t11_states_what_the_code_does_now": (
        DESIGN_NOTE
    ),
    "tests/test_restored_outside_code_reexported.py::"
    "test_the_layout_unknown_is_replaced_by_the_settled_layout": DESIGN_NOTE,
    "tests/test_restored_outside_code_reexported.py::"
    "test_known_gap_5_is_closed_naming_its_slices": DESIGN_NOTE,
    "tests/test_restored_outside_code_reexported.py::"
    "test_known_gap_1_and_the_t11_known_gap_stay_open": DESIGN_NOTE,
    "tests/test_cli_commands_say_what_they_take.py::"
    "test_the_pilot_page_says_finding_9_backup_and_integrity_check_are_settled": PILOT,
    "tests/test_cli_refusals.py::test_the_pilot_page_says_finding_9_first_bullet_is_settled": (
        PILOT
    ),
    "tests/test_exhausted_actor_pauses.py::"
    "test_the_pilot_page_records_how_finding_3_was_settled": PILOT,
    "tests/test_paused_run_replays.py::"
    "test_the_pilot_page_says_finding_3_replay_is_settled_by_82": PILOT,
    "tests/test_portal_run_settings.py::test_the_pilot_page_marks_finding_10_settled_by_88": PILOT,
    "tests/test_replay_of_replay_attempt_grants.py::"
    "test_the_pilot_page_says_finding_3_replay_of_a_replay_is_settled_by_97": PILOT,
    "tests/test_time_indexed_current_phase_bound.py::test_finding_n_note_names_187_and_189": (
        RECHECK
    ),
    "tests/test_design_note_amendments.py::"
    "test_t5_names_the_closure_digest_module_pattern": DESIGN_NOTE,
    "tests/test_design_note_amendments.py::"
    "test_t6_reports_an_unsupplied_full_replay_as_not_comparable": DESIGN_NOTE,
    "tests/test_design_note_amendments.py::"
    "test_t6_settled_paragraph_credits_d113_for_the_comparison_rule": DESIGN_NOTE,
    "tests/test_design_note_amendments.py::"
    "test_t6_surveys_demo_and_golden_replays_before_failure": DESIGN_NOTE,
    "tests/test_design_note_amendments.py::"
    "test_t9_names_the_seven_odd_elements_under_their_blocks": DESIGN_NOTE,
    "tests/test_design_note_amendments.py::"
    "test_the_header_records_the_approval_and_the_two_decisions": DESIGN_NOTE,
    "tests/test_design_note_amendments.py::"
    "test_the_known_gaps_section_has_six_entries_and_no_other_count": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::test_header_names_d124_d128_and_d143": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::"
    "test_known_gap_4_is_open_for_the_remaining_supplied_process_limitation": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::"
    "test_known_gap_4_no_longer_defers_to_this_milestone": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::"
    "test_no_sentence_limits_the_size_exclusion_to_declared_artifact_rows": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::"
    "test_note_readme_objectives_section_records_present_tense_under_d143": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::"
    "test_t6_count_word_agrees_with_the_safeguards_stated": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::"
    "test_t6_states_d124_for_a_source_without_committed_state": DESIGN_NOTE,
    "tests/test_note_and_readme_reconciled.py::"
    "test_t6_states_d128_engine_exclusions_and_study_field_exception": DESIGN_NOTE,
    "tests/test_readme_package_code_guidance.py::"
    "test_t12_records_the_rewrite_and_the_objectives_no_longer_defer_it": DESIGN_NOTE,
}

OTHER_NODES: dict[str, str] = {
    "tests/test_concurrent_model_calls.py::"
    "test_demo_clickbait_package_needs_no_further_timing_declaration": FULL_CHAIN_PACKAGE,
    "tests/test_demo_builders_reproduce.py::"
    "test_full_chain_builder_reproduces_the_committed_package": BUILD_FULL_CHAIN,
    "tests/test_demo_builders_reproduce.py::"
    "test_large_chain_builder_reproduces_the_committed_package": BUILD_FULL_CHAIN,
    "tests/test_demo_packages_compile.py::test_discovery_finds_the_three_demo_packages": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_demo_packages_compile.py::test_every_package_schema_uses_the_2020_12_dialect": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_demo_packages_compile.py::"
    "test_large_chain_brief_processes_declare_their_outputs": BUILD_FULL_CHAIN,
    "tests/test_demo_packages_compile.py::test_no_package_protocol_has_replications": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_demo_packages_compile.py::test_no_package_theory_delay_has_rounds": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_demo_packages_compile.py::test_package_compiles_without_error": BUILD_FULL_CHAIN,
    "tests/test_replay_comparison_survey.py::test_full_chain_package_replay_is_surveyed": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_replay_comparison_survey.py::test_large_chain_package_replay_is_surveyed": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_replay_comparison_survey.py::test_mode_b_package_replay_is_surveyed": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_state_effect_value_type.py::test_a_demo_package_keeps_its_build_hash": (
        BUILD_FULL_CHAIN
    ),
    "tests/test_demo_runners_dispatch.py::"
    "test_a_completed_run_under_the_template_id_is_not_read": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::test_an_incomplete_dispatch_writes_nothing": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::"
    "test_each_runner_dispatches_through_the_protocol_with_a_count_of_one": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::"
    "test_evidence_reads_name_only_the_returned_children": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::test_no_runner_opens_the_store_directly": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::"
    "test_recorded_studies_and_builds_are_left_untouched": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::test_summaries_name_the_child_run": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::test_template_ids_do_not_begin_with_pilot": PAID_GUARD,
    "tests/test_demo_runners_dispatch.py::test_the_runner_paths_point_into_tmp_path": PAID_GUARD,
    "tests/test_demo_runners_read_all_children.py::"
    "test_a_raised_count_reads_and_reports_every_child": PAID_GUARD,
    "tests/test_demo_runners_rerun.py::test_a_changed_package_compiles_a_new_build": PAID_GUARD,
    "tests/test_demo_runners_rerun.py::"
    "test_a_changed_package_dispatches_a_new_child_against_the_new_build": PAID_GUARD,
    "tests/test_demo_runners_rerun.py::test_a_changed_package_dispatches_new_realizations": (
        PAID_GUARD
    ),
    "tests/test_demo_runners_rerun.py::"
    "test_a_compile_that_refuses_a_second_record_is_not_called_again": PAID_GUARD,
    "tests/test_demo_runners_rerun.py::"
    "test_a_second_guarded_run_reuses_the_build_and_dispatches": PAID_GUARD,
    "tests/test_paid_demo_guard.py::test_the_guard_refuses_without_the_opt_in": PAID_GUARD,
    "tests/test_paid_demo_guard.py::test_the_guard_runs_before_anything_else": PAID_GUARD,
    f"{_METHODS_SUMMARY}[demos/full-chain-package]": "demos/full-chain-package",
    f"{_METHODS_SUMMARY}[demos/large-chain-package]": "demos/large-chain-package",
    f"{_METHODS_SUMMARY}[demos/mode-b-package]": "demos/mode-b-package",
    "tests/test_review_fixes_september.py::"
    "test_empirically_seeded_follow_graph_survives_the_first_round": DEMO_EXECUTORS,
    "tests/test_review_2026_09_25.py::"
    "test_a_bad_per_profile_limit_is_refused_before_any_cell_is_created": CLICKBAIT_BUILD,
    "tests/test_review_2026_09_25_fresh.py::"
    "test_a_patch_form_event_is_reconstructed_for_readers": WORKSPACE_DB,
}

NODES: dict[str, str] = {**DOCS_NODES, **OTHER_NODES}

# Modules that skip at collection, by file path, with the path the one
# collection skip's reason must contain.
COLLECTION_SKIPPED: dict[str, str] = {
    "tests/test_clickbait_study_code.py": CLICKBAIT_STUDY,
}

# The skipped records the selection yields where the private paths are absent:
# one per node, one per case of a function-level selection (the demo runner
# modules' three runners, the three demo packages, and the one ``NOTSET`` case
# of ``test_package_compiles_without_error`` whose parameters come from the
# absent ``demos/``), and one per collection-skipped module.
EXPECTED_SKIPPED_RECORDS = 138

# A ``docs/`` test whose only assertions are absences: an empty placeholder
# holds none of the text it refuses, so it passes there. Criterion 6 still runs
# it and requires that it is not skipped; it is the one node expected to pass.
ABSENCE_ONLY = (
    "tests/test_note_and_readme_reconciled.py::"
    "test_no_sentence_limits_the_size_exclusion_to_declared_artifact_rows",
)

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


def _selector(node: str, selected: list[str]) -> str | None:
    """The selection a reported node or module belongs to, or ``None``."""
    if node in selected:
        return node
    function = node.split("[", 1)[0]
    if function != node and function in selected:
        return function
    return None


def _run(
    copy: Path, report: Path, selected: list[str]
) -> tuple[subprocess.CompletedProcess[str], list[tuple[str, dict[str, str]]]]:
    """Run ``selected`` in ``copy``; return the process and every JUnit record.

    Each record is ``(node, outcome)``. A test's node is its node id; a module
    skipped at collection is reported under its file path, with the
    ``<skipped>`` text, which holds the reason, as its ``detail``.
    """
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
            *selected,
        ],
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert report.is_file(), process.stdout + process.stderr
    records: list[tuple[str, dict[str, str]]] = []
    for case in ET.parse(report).getroot().iter("testcase"):
        module = case.get("classname", "")
        name = case.get("name", "")
        if module:
            node = module.replace(".", "/") + ".py::" + name
        else:
            node = name.replace(".", "/") + ".py"
        outcome = {"status": "passed", "message": "", "detail": ""}
        for child in case:
            if child.tag in {"skipped", "failure", "error"}:
                outcome = {
                    "status": child.tag,
                    "message": child.get("message") or "",
                    "detail": child.text or "",
                }
                break
        records.append((node, outcome))
    return process, records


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


def test_each_guarded_test_skips_naming_the_path_it_needs(tmp_path: Path) -> None:
    before = _git_state()
    copy = _copy_checkout(tmp_path / "published")
    for path in {*NODES.values(), *COLLECTION_SKIPPED.values()}:
        assert not (copy / path).exists(), f"{path} was copied"

    selected = [*NODES, *COLLECTION_SKIPPED]
    process, records = _run(copy, tmp_path / "published.xml", selected)
    output = process.stdout + process.stderr

    stray = sorted(node for node, _ in records if _selector(node, selected) is None)
    assert stray == [], output
    reported = {_selector(node, selected) for node, _ in records}
    assert reported == set(selected), sorted(set(selected) - reported)

    not_skipped = sorted(
        (node, outcome["status"]) for node, outcome in records if outcome["status"] != "skipped"
    )
    assert not_skipped == [], output
    assert len(records) == EXPECTED_SKIPPED_RECORDS, output

    unnamed = []
    for node, outcome in records:
        key = _selector(node, selected)
        assert key is not None
        if key in COLLECTION_SKIPPED:
            # One record for the whole module: "collection skipped", reason in its text.
            assert outcome["message"] == "collection skipped", (node, outcome)
            reason, expected = outcome["detail"], COLLECTION_SKIPPED[key]
        else:
            reason, expected = outcome["message"], NODES[key]
        if expected not in reason:
            unnamed.append(f"{node}: expected {expected!r} in {reason.strip()!r}")
    assert unnamed == [], "skip reasons that do not name the path:\n" + "\n".join(unnamed)

    collected = [node for node, _ in records if node in COLLECTION_SKIPPED]
    assert sorted(collected) == sorted(COLLECTION_SKIPPED), output
    assert process.returncode == 0, output
    assert _git_state() == before


def test_a_present_empty_document_runs_the_docs_tests_and_fails_them(tmp_path: Path) -> None:
    before = _git_state()
    copy = _copy_checkout(tmp_path / "changed")
    for document in DOCUMENTS:
        target = copy / document
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")

    selected = list(DOCS_NODES)
    process, records = _run(copy, tmp_path / "changed.xml", selected)
    output = process.stdout + process.stderr

    assert sorted(node for node, _ in records) == sorted(selected), output
    skipped = sorted(node for node, outcome in records if outcome["status"] == "skipped")
    passed = sorted(node for node, outcome in records if outcome["status"] == "passed")
    assert skipped == [], output
    assert passed == sorted(ABSENCE_ONLY), output
    not_found = sorted(
        node
        for node, outcome in records
        if "FileNotFoundError" in outcome["message"] + outcome["detail"]
    )
    assert not_found == [], output
    assert process.returncode == 1, output
    assert _git_state() == before
