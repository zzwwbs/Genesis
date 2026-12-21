"""An actor source whose first segment cannot be a state id is refused at openness.

Issue #183 (planned slice ``actor-source-state-id``, finding L of the 2026-12-02
guided recheck). State ids are ``StableId``s, lowercase kebab-case
(``^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$``). On the base (``dev`` bcbbcf0) an openness
draft with ``actors.source: official_accounts`` gets only ``ACTOR_SOURCE_UNKNOWN``
with ``dependency_section: domain``: the openness preview defers it to a warning,
openness is approved, and the domain -- which can only declare
``official-accounts`` -- cannot clear it without reopening openness.

The slice adds ``ACTOR_SOURCE_NOT_STATE_ID``, on the first segment of
``actors.source`` and of ``actors.per.source``, carrying no later dependency
section, so it blocks the openness preview and approval. Its message names the
conforming id (lowercased, each run outside ``[a-z0-9]`` replaced by one ``-``,
leading and trailing ``-`` removed), or states the pattern when that has no
conforming form. A source refused by it does not also get ``ACTOR_SOURCE_UNKNOWN``.

Fixtures:

- ``tests/fixtures/actor_source_state_id_golden_builds.json``: the build hash and
  the validation report's error and warning (code, path) pairs of every package
  under ``tests/golden_studies/``, recorded on the base (criterion 5).
- The guided session of criteria 6 and 7 is ``heatwave-2.0.yaml`` with the
  openness draft's ``user-act`` actor source changed to ``official_accounts``,
  derived inline; the conversation file is not changed.

Entry points: ``StudyCompiler(...).compile`` and ``ValidationIssue.issues``
(criteria 1 to 5); ``GenesisService`` with its elicitation methods
(``preview_elicitation_stage``, ``approve_elicitation_stage``,
``submit_elicitation_message``, ``draft_elicitation``, ``get_elicitation``),
driven by the scripted session of
``tests/test_three_layer_study_2_0_drafts_the_factor_first.py`` (criteria 6, 7).
No provider is called.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
WORKFLOWS = REPO / "workflows"
GOLDEN_STUDIES = TESTS / "golden_studies"
GOLDEN_BUILDS = TESTS / "fixtures" / "actor_source_state_id_golden_builds.json"
HEATWAVE_2_0 = TESTS / "golden_conversations" / "heatwave-2.0.yaml"

CODE = "ACTOR_SOURCE_NOT_STATE_ID"
UNKNOWN = "ACTOR_SOURCE_UNKNOWN"
PATTERN = "^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$"
SOURCE_PATH = "openness.processes.act.actors.source"
PER_PATH = "openness.processes.act.actors.per.source"
GUIDED_PROCESS = "user-act"
GUIDED_POINTER = f"/openness/processes/{GUIDED_PROCESS}/actors/source"


# --- compile-level helpers ----------------------------------------------------------


def _write_package(root: Path, actors: dict[str, Any], states: list[str]) -> Path:
    """A small package whose one process draws its actors from ``actors``."""
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "actor-source-state-id"}
    files: dict[str, dict[str, Any]] = {
        "study": {"title": "actor source state id"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": [{"id": state, "value_type": "object", "initial": {}} for state in states],
            "visibility": [{"id": "ctx", "allow": list(states)}],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {
            "processes": [
                {
                    "id": "act",
                    "actors": {"id_field": "id", "fan_out": True, **actors},
                    "executor": {"mode": "deterministic"},
                    "context_policy": "ctx",
                    "trigger": {"phase": 0, "repeat": True},
                }
            ]
        },
    }
    for name, value in files.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    return source


def _compile_issues(tmp_path: Path, actors: dict[str, Any], states: list[str]) -> list[Any]:
    """The compile's error records, or ``[]`` when the package compiles."""
    from genesis.compiler import StudyCompiler, ValidationIssue

    package = _write_package(tmp_path, actors, states)
    try:
        StudyCompiler(package).compile(tmp_path / "build")
    except ValidationIssue as raised:
        return list(raised.issues)
    return []


def _at(issues: list[Any], path: str) -> list[Any]:
    return [issue for issue in issues if issue.json_pointer == path]


def _codes(issues: list[Any]) -> list[str]:
    return [issue.code for issue in issues]


def _assert_refused(issues: list[Any], path: str, named: tuple[str, ...]) -> Any:
    here = _at(issues, path)
    assert CODE in _codes(here), [(issue.code, issue.message) for issue in issues]
    assert UNKNOWN not in _codes(here), [(issue.code, issue.message) for issue in here]
    [issue] = [issue for issue in here if issue.code == CODE]
    assert issue.severity == "error"
    for text in named:
        assert text in issue.message, issue.message
    return issue


# --- Criterion 1: the finding-L source at compile -------------------------------------


def test_the_finding_l_source_is_refused_naming_the_conforming_id(tmp_path: Path) -> None:
    """Criterion 1: on the base the only issue at the path is ``ACTOR_SOURCE_UNKNOWN``."""
    issues = _compile_issues(tmp_path, {"source": "official_accounts"}, ["official-accounts"])
    _assert_refused(issues, SOURCE_PATH, ("official_accounts", "official-accounts"))


def test_an_upper_case_first_segment_is_refused_naming_the_lowercased_id(
    tmp_path: Path,
) -> None:
    """Criterion 1, with the Rationale's rule: the segment is lowercased first."""
    issues = _compile_issues(tmp_path, {"source": "Official_Accounts"}, ["official-accounts"])
    _assert_refused(issues, SOURCE_PATH, ("Official_Accounts", "official-accounts"))


# --- Criterion 2: nested sources and per sources --------------------------------------


def test_a_nested_source_is_refused_on_its_first_segment(tmp_path: Path) -> None:
    """Criterion 2: ``official_accounts.records`` names ``official-accounts``."""
    issues = _compile_issues(
        tmp_path, {"source": "official_accounts.records"}, ["official-accounts"]
    )
    issue = _assert_refused(issues, SOURCE_PATH, ("official_accounts", "official-accounts"))
    # The suggestion is the state id, not the whole dotted path rewritten.
    assert "official-accounts-records" not in issue.message, issue.message


def test_a_per_source_is_refused_on_its_first_segment(tmp_path: Path) -> None:
    """Criterion 2: ``post_reads.${actor}.items`` names ``post-reads`` at the per path."""
    actors = {
        "source": "population.users",
        "per": {"source": "post_reads.${actor}.items", "id_field": "id"},
    }
    issues = _compile_issues(tmp_path, actors, ["population", "post-reads"])
    _assert_refused(issues, PER_PATH, ("post_reads", "post-reads"))
    # The outer source is conforming and declared, so nothing is said about it.
    assert CODE not in _codes(_at(issues, SOURCE_PATH))


# --- Criterion 3: no conforming form ---------------------------------------------------


@pytest.mark.parametrize("segment", ["9accounts", "__"])
def test_a_segment_with_no_conforming_form_is_refused_stating_the_pattern(
    tmp_path: Path, segment: str
) -> None:
    """Criterion 3: the message states the pattern rather than suggesting an id."""
    issues = _compile_issues(tmp_path, {"source": segment}, ["accounts"])
    _assert_refused(issues, SOURCE_PATH, (segment, PATTERN))


# --- Criterion 4: conforming first segments are as before ------------------------------


def test_a_conforming_first_segment_with_an_underscored_key_is_accepted(
    tmp_path: Path,
) -> None:
    """Criterion 4: only the first segment names a state; later keys may hold ``_``."""
    issues = _compile_issues(tmp_path, {"source": "population.creator_list"}, ["population"])
    assert issues == [], [(issue.code, issue.message) for issue in issues]


def test_a_conforming_undeclared_first_segment_still_gets_actor_source_unknown(
    tmp_path: Path,
) -> None:
    """Criterion 4: ``creators`` is a state id the domain did not declare."""
    issues = _compile_issues(tmp_path, {"source": "creators"}, ["population"])
    here = _at(issues, SOURCE_PATH)
    assert _codes(here) == [UNKNOWN], [(issue.code, issue.message) for issue in here]
    assert "population" in here[0].message


def test_a_per_source_rooted_at_the_actor_binding_is_not_checked_by_the_new_code(
    tmp_path: Path,
) -> None:
    """Criterion 4 and the Rationale: a ``per.source`` root holding ``${`` is left alone."""
    actors = {"source": "population.users", "per": {"source": "${actor}.items", "id_field": "id"}}
    issues = _compile_issues(tmp_path, actors, ["population"])
    assert CODE not in _codes(issues), [(issue.code, issue.message) for issue in issues]


# --- Criterion 5: the golden packages compile exactly as on the base -------------------


def _report_pairs(items: list[Any]) -> list[list[str]]:
    return sorted(
        [str(item.get("code")), str(item.get("json_pointer") or item.get("path"))]
        for item in items
        if isinstance(item, dict)
    )


@pytest.mark.parametrize(
    "study", sorted(path.name for path in GOLDEN_STUDIES.iterdir() if path.is_dir())
)
def test_a_golden_study_compiles_as_on_the_base(tmp_path: Path, study: str) -> None:
    """Criterion 5: same build hash, errors and warnings as recorded on the base."""
    from genesis.compiler import StudyCompiler

    recorded = json.loads(GOLDEN_BUILDS.read_text())["studies"]
    assert study in recorded, f"{study} has no recorded base build"
    build_dir = tmp_path / "build"
    build = StudyCompiler(GOLDEN_STUDIES / study).compile(build_dir)
    report = json.loads((build_dir / "validation_report.json").read_text())
    assert build.build_hash == recorded[study]["build_hash"]
    assert _report_pairs(report.get("errors") or []) == recorded[study]["errors"]
    # Issue #465 adds OUTPUT_ENGINE_FIELD_UNDECLARED to clickbait_mini's warnings;
    # every other warning is as recorded on the base.
    warnings = [
        pair
        for pair in _report_pairs(report.get("warnings") or [])
        if pair[0] != "OUTPUT_ENGINE_FIELD_UNDECLARED"
    ]
    assert warnings == recorded[study]["warnings"]


# --- Criteria 6 and 7: the guided path -------------------------------------------------


def _load_test_module(name: str) -> ModuleType:
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_asid_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _set_guided_source(fixture: dict[str, Any], source: str) -> None:
    """Point the openness draft's ``user-act`` actors at ``source``."""
    [operation] = [
        operation
        for operation in fixture["stages"]["openness"]["draft"]
        if operation["path"] == "/openness/processes"
    ]
    [process] = [item for item in operation["value"] if item["id"] == GUIDED_PROCESS]
    process["actors"]["source"] = source


def _session_at_openness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A 2.0 heatwave session drafted and previewed at openness, with the finding-L source."""
    factor_first = _load_test_module("test_three_layer_study_2_0_drafts_the_factor_first")
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    fixture = yaml.safe_load(HEATWAVE_2_0.read_text())
    _set_guided_source(fixture, "official_accounts")
    session = factor_first.Session(tmp_path / "workspace", fixture)
    session.open()
    started = session.start()
    assert started["workflow_version"] == "2.0", started["workflow_version"]
    session.approve_until("openness")
    assert session.answer_and_draft() == "openness"
    return session


def _validation(preview: dict[str, Any]) -> dict[str, Any]:
    return dict(preview["pending_preview"]["validation"])


def test_the_openness_preview_blocks_on_the_finding_l_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 6: on the base the issue is a deferred ``ACTOR_SOURCE_UNKNOWN`` warning."""
    session = _session_at_openness(tmp_path, monkeypatch)
    try:
        validation = _validation(session.service.preview_elicitation_stage(session.session_id))
        errors = [item for item in validation["errors"] if item.get("code") == CODE]
        assert errors, validation["errors"]
        [error] = errors
        assert error.get("path") == GUIDED_POINTER, error
        assert "official-accounts" in error["message"], error
        assert "deferred" not in error["message"], error
        warned = [item for item in validation["warnings"] if item.get("code") == CODE]
        assert warned == [], warned
        unknown = [
            item
            for item in validation["errors"] + validation["warnings"]
            if item.get("code") == UNKNOWN and item.get("path") == GUIDED_POINTER
        ]
        assert unknown == [], unknown
    finally:
        session.close()


def test_the_openness_approval_is_refused_until_the_source_is_redrafted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 7: on the base the openness stage with ``official_accounts`` approves."""
    session = _session_at_openness(tmp_path, monkeypatch)
    try:
        session.service.preview_elicitation_stage(session.session_id)
        version_before = session.view()["base_specification_version"]
        specification_before = session.specification_bytes()

        with pytest.raises(ValueError) as refused:
            session.service.approve_elicitation_stage(session.session_id, approved_by="researcher")
        assert CODE in str(refused.value), str(refused.value)

        view = session.view()
        assert view["current_stage"] == "openness"
        assert view["stages"]["openness"]["status"] != "approved", view["stages"]["openness"]
        assert view["base_specification_version"] == version_before
        assert session.specification_bytes() == specification_before

        # One feedback message and a redraft naming the conforming id.
        _set_guided_source(session.fixture, "official-accounts")
        session.service.submit_elicitation_message(
            session.session_id, "Name the actor source official-accounts, the state id."
        )
        session.service.draft_elicitation(session.session_id)
        validation = _validation(session.service.preview_elicitation_stage(session.session_id))
        codes = [item.get("code") for item in validation["errors"] + validation["warnings"]]
        assert CODE not in codes, validation
        approved = session.service.approve_elicitation_stage(
            session.session_id, approved_by="researcher"
        )
        assert approved["stages"]["openness"]["status"] == "approved"
        assert approved["base_specification_version"] > version_before
    finally:
        session.close()
