"""A state the domain marks as time-indexed is not handed whole to actors ungated.

Issue #185 (planned slice ``time-indexed-state-gated``, finding N of the
2026-12-02 guided recheck). On the base (``dev`` 7fda505) the finding-N domain --
an ``object`` state ``heatwave-timeline`` keyed ``day-1`` ... ``day-4``, allowed by
the policy ``agency-context`` with no ``available_when`` rule -- compiles with
only the ``CONTEXT_UNBOUNDED`` warning, and a domain that writes ``indexed_by``
fails to load because ``StateSpec`` forbids extra keys.

The slice adds ``StateSpec.indexed_by`` (``phase`` | ``day``) and
``VisibilitySpec.whole_view`` (``{<allowed path>: <reason>}``), each left out of
the serialized form when unset; refuses an ``allow`` that can hand a marked state
to an actor with ``CONTEXT_TIME_INDEXED_UNGATED`` unless the rule the runtime
applies to it is a phase gate or the policy records the path in ``whole_view``;
and refuses a ``whole_view`` key the policy does not allow, or an empty reason,
with ``CONTEXT_WHOLE_VIEW_INERT``.

Fixtures:

- ``tests/fixtures/time_indexed_state_gated_base_builds.json``: recorded on the
  base, the build hash and the validation report's error and warning
  (code, path) pairs of every package under ``tests/golden_studies/``, and of the
  unmarked finding-N packages built by ``_write_package`` below (criterion 7).
- The guided session of criteria 8 and 9 is ``heatwave-2.0.yaml`` with the
  finding-N ``heatwave-timeline`` added to the domain draft, marked
  ``indexed_by: day`` and allowed ungated to the official accounts'
  ``official-context``, derived inline; the conversation file is not changed.

Entry points: ``StudyCompiler(...).compile`` and ``ValidationIssue.issues``
(criteria 1 to 5 and 7); ``StateSpec`` and ``VisibilitySpec`` from
``genesis.specification.models`` (criteria 6 and 7); ``ContextEngine.build``
with a ``ProcessInvocation`` (criterion 3, the runtime agreement);
``GenesisService`` with its elicitation methods, driven by the scripted session of
``tests/test_three_layer_study_2_0_drafts_the_factor_first.py`` (criteria 8, 9);
``WorkflowRegistry`` serving the 2.0 domain stage, its template texts and the
workflow's ``instructions.md`` (criterion 11). No provider is called.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
GOLDEN_STUDIES = TESTS / "golden_studies"
BASE_BUILDS = TESTS / "fixtures" / "time_indexed_state_gated_base_builds.json"
HEATWAVE_2_0 = TESTS / "golden_conversations" / "heatwave-2.0.yaml"

CODE = "CONTEXT_TIME_INDEXED_UNGATED"
INERT = "CONTEXT_WHOLE_VIEW_INERT"
UNBOUNDED = "CONTEXT_UNBOUNDED"

TIMELINE = "heatwave-timeline"
SECOND = "storm-timeline"
POLICY = "agency-context"
REASON = "each account is meant to read the whole forecast, as the researcher said"
TIMELINE_VALUE = {
    "day-1": "temperatures rise to 31C",
    "day-2": "temperatures reach 35C",
    "day-3": "peak at 39C, heat alert in force",
    "day-4": "easing to 30C",
}

PHASE_PREDICATE = {"path": "protocol.phase", "op": "gte", "value": 1}
FACTOR_PREDICATE = {"path": "condition.factors.tone", "op": "eq", "value": "calm"}


# --- compile-level helpers ----------------------------------------------------------


def _write_package(
    root: Path,
    *,
    indexed_by: str | None = "day",
    allow: list[str] | None = None,
    policy: dict[str, Any] | None = None,
    availability: list[dict[str, Any]] | None = None,
    second_marked: bool = False,
) -> Path:
    """The finding-N package: one timeline state, one policy, one process reading it.

    ``tone`` is declared as a factor only when some rule reads it, so a package
    whose rules read no factor is not refused with ``FACTOR_UNREAD``.
    """
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "time-indexed-state"}
    timeline: dict[str, Any] = {
        "id": TIMELINE,
        "value_type": "object",
        "initial": dict(TIMELINE_VALUE),
    }
    if indexed_by is not None:
        timeline["indexed_by"] = indexed_by
    states = [timeline]
    if second_marked:
        states.append(
            {
                "id": SECOND,
                "value_type": "object",
                "initial": {"day-1": "calm", "day-2": "storm"},
                "indexed_by": "phase",
            }
        )
    visibility = {"id": POLICY, "allow": list(allow or [TIMELINE]), **(policy or {})}
    domain: dict[str, Any] = {"states": states, "visibility": [visibility]}
    if availability is not None:
        domain["availability"] = availability
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "start": 0, "end": 4}}
    if "condition.factors.tone" in json.dumps(domain):
        protocol["factors"] = [{"id": "tone", "levels": ["calm", "urgent"]}]
    files: dict[str, dict[str, Any]] = {
        "study": {"title": "time-indexed state"},
        "theory": {"theory_family": "exploratory"},
        "domain": domain,
        "protocol": protocol,
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {
            "processes": [
                {
                    "id": "official-post",
                    "executor": {"mode": "deterministic"},
                    "context_policy": POLICY,
                    "trigger": {"phase": 0, "repeat": True},
                }
            ]
        },
    }
    for name, value in files.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    return source


def _compile(tmp_path: Path, **package: Any) -> tuple[list[Any], dict[str, Any] | None]:
    """The compile's error records and its validation report (``None`` when refused)."""
    from genesis.compiler import StudyCompiler, ValidationIssue

    source = _write_package(tmp_path, **package)
    build_dir = tmp_path / "build"
    try:
        StudyCompiler(source).compile(build_dir)
    except ValidationIssue as raised:
        return list(raised.issues), None
    return [], json.loads((build_dir / "validation_report.json").read_text())


def _describe(issues: list[Any]) -> list[tuple[str, str, str]]:
    return [(issue.code, issue.json_pointer, issue.message) for issue in issues]


def _allow_path(path: str, policy: str = POLICY) -> str:
    return f"domain.visibility.{policy}.allow/{path}"


def _refused(issues: list[Any], path: str, named: tuple[str, ...] = ()) -> list[Any]:
    """The ``CODE`` issues at ``path``; at least one, each an error naming ``named``."""
    here = [issue for issue in issues if issue.code == CODE and issue.json_pointer == path]
    assert here, _describe(issues)
    for issue in here:
        assert issue.severity == "error", issue
        for text in named:
            assert text in issue.message, issue.message
    return here


def _assert_finding_n_refused(issues: list[Any], path: str) -> None:
    [issue] = _refused(
        issues, _allow_path(path), (TIMELINE, POLICY, "protocol.phase", "whole_view")
    )
    del issue


def _assert_accepted(issues: list[Any], report: dict[str, Any] | None) -> dict[str, Any]:
    """The package compiles, with no ``CODE`` issue anywhere."""
    assert CODE not in [issue.code for issue in issues], _describe(issues)
    assert issues == [], _describe(issues)
    assert report is not None
    codes = [item.get("code") for item in (report.get("warnings") or [])]
    assert CODE not in codes, report.get("warnings")
    return report


def _warning_paths(report: dict[str, Any], code: str) -> list[str]:
    return [
        str(item.get("json_pointer") or item.get("path"))
        for item in report.get("warnings") or []
        if item.get("code") == code
    ]


# --- Criterion 1: the finding-N pin --------------------------------------------------


@pytest.mark.parametrize("indexed_by", ["day", "phase"])
def test_the_finding_n_timeline_allowed_ungated_is_refused(tmp_path: Path, indexed_by: str) -> None:
    """Criterion 1: on the base the marked domain fails to load (extra key)."""
    issues, _ = _compile(tmp_path, indexed_by=indexed_by)
    _assert_finding_n_refused(issues, TIMELINE)


@pytest.mark.parametrize("spelling", [f"state.{TIMELINE}", f"{TIMELINE}.day-3"])
def test_the_namespaced_and_sub_path_spellings_are_refused(tmp_path: Path, spelling: str) -> None:
    """Criterion 1: ``state.heatwave-timeline`` and a sub-path hand the marked state over."""
    issues, _ = _compile(tmp_path, allow=[spelling])
    _assert_finding_n_refused(issues, spelling)


def test_the_bare_root_state_is_refused_naming_the_marked_state(tmp_path: Path) -> None:
    """Criterion 1, the root: ``state`` hands over every state, the marked one included."""
    issues, _ = _compile(tmp_path, allow=["state"])
    _refused(issues, _allow_path("state"), (TIMELINE,))


def test_the_bare_root_state_gets_one_issue_per_marked_state(tmp_path: Path) -> None:
    """Criterion 1, the root: two marked states, one issue naming each."""
    issues, _ = _compile(tmp_path, allow=["state"], second_marked=True)
    here = _refused(issues, _allow_path("state"))
    assert len(here) == 2, _describe(here)
    named = sorted(
        state for issue in here for state in (TIMELINE, SECOND) if state in issue.message
    )
    assert named == sorted([TIMELINE, SECOND]), _describe(here)


@pytest.mark.parametrize("allowed", [TIMELINE, "state"])
def test_an_allow_listed_in_redact_is_not_refused(tmp_path: Path, allowed: str) -> None:
    """Criterion 1: a redacted allow is never handed over, so it is not checked."""
    issues, report = _compile(tmp_path, allow=[allowed], policy={"redact": [allowed]})
    _assert_accepted(issues, report)


# --- Criterion 2: the gates that count -----------------------------------------------


GATED: dict[str, dict[str, Any]] = {
    "path-keyed-phase": {"policy": {"available_when": {TIMELINE: dict(PHASE_PREDICATE)}}},
    "any-with-factor": {
        "policy": {
            "available_when": {TIMELINE: {"any": [dict(FACTOR_PREDICATE), dict(PHASE_PREDICATE)]}}
        }
    },
    "all-with-factor": {
        "policy": {
            "available_when": {TIMELINE: {"all": [dict(FACTOR_PREDICATE), dict(PHASE_PREDICATE)]}}
        }
    },
    "under-predicate": {
        "policy": {"available_when": {TIMELINE: {"predicate": dict(PHASE_PREDICATE)}}}
    },
    "after-round-3": {"policy": {"available_when": {TIMELINE: {"after_round": 3}}}},
    "before-round-3": {"policy": {"available_when": {TIMELINE: {"before_round": 3}}}},
    "policy-wide-phase": {"policy": {"available_when": dict(PHASE_PREDICATE)}},
    "domain-availability": {
        "availability": [{"path": TIMELINE, "available_when": dict(PHASE_PREDICATE)}]
    },
    "root-path-keyed": {
        "allow": ["state"],
        "policy": {"available_when": {"state": dict(PHASE_PREDICATE)}},
    },
    "root-policy-wide": {"allow": ["state"], "policy": {"available_when": dict(PHASE_PREDICATE)}},
}


@pytest.mark.parametrize("case", sorted(GATED))
def test_a_phase_gate_the_runtime_applies_accepts_the_allow(tmp_path: Path, case: str) -> None:
    """Criterion 2: on the base the marked domain fails to load."""
    issues, report = _compile(tmp_path, **copy.deepcopy(GATED[case]))
    _assert_accepted(issues, report)


# --- Criterion 3: what does not count as a phase gate ---------------------------------


NOT_GATED: dict[str, dict[str, Any]] = {
    "factor-only": {"policy": {"available_when": {TIMELINE: dict(FACTOR_PREDICATE)}}},
    "event-only": {"policy": {"available_when": {TIMELINE: {"event": "heat-alert"}}}},
    "after-round-null": {"policy": {"available_when": {TIMELINE: {"after_round": None}}}},
    "after-round-string": {"policy": {"available_when": {TIMELINE: {"after_round": "3"}}}},
    "before-round-null": {"policy": {"available_when": {TIMELINE: {"before_round": None}}}},
    "before-round-string": {"policy": {"available_when": {TIMELINE: {"before_round": "3"}}}},
    "path-rule-over-policy-wide-phase": {
        "policy": {"available_when": {TIMELINE: dict(FACTOR_PREDICATE), **PHASE_PREDICATE}}
    },
    "explicit-predicate-over-inline-phase": {
        "policy": {
            "available_when": {TIMELINE: {"predicate": dict(FACTOR_PREDICATE), **PHASE_PREDICATE}}
        }
    },
    "policy-rule-over-domain-availability": {
        "policy": {"available_when": {TIMELINE: dict(FACTOR_PREDICATE)}},
        "availability": [{"path": TIMELINE, "available_when": dict(PHASE_PREDICATE)}],
    },
}


@pytest.mark.parametrize("case", sorted(NOT_GATED))
def test_a_rule_that_is_not_an_applied_phase_gate_is_refused(tmp_path: Path, case: str) -> None:
    """Criterion 3: the check examines the rule the runtime applies, as it applies it."""
    issues, _ = _compile(tmp_path, **copy.deepcopy(NOT_GATED[case]))
    _assert_finding_n_refused(issues, TIMELINE)


def test_the_runtime_agrees_with_what_compile_accepts_and_refuses(tmp_path: Path) -> None:
    """Criterion 3: ``after_round: "3"`` hands day 3 over at phase 1; ``after_round: 3`` does not.

    The runtime half passes on the base; the compile half fails there, because the
    marked domain does not load.
    """
    from genesis.runtime import ContextEngine, ProcessInvocation

    state = {TIMELINE: dict(TIMELINE_VALUE)}
    invocation = ProcessInvocation("inv-1", "run-1", "official-post", phase=1)

    def handed(bound: Any) -> dict[str, Any]:
        engine = ContextEngine(
            {POLICY: {"allow": [TIMELINE], "available_when": {TIMELINE: {"after_round": bound}}}}
        )
        return dict(engine.build(POLICY, invocation, state).data)

    assert handed("3").get(TIMELINE) == TIMELINE_VALUE
    assert TIMELINE not in handed(3)

    refused, _ = _compile(
        tmp_path / "string", policy={"available_when": {TIMELINE: {"after_round": "3"}}}
    )
    _assert_finding_n_refused(refused, TIMELINE)
    accepted, report = _compile(
        tmp_path / "number", policy={"available_when": {TIMELINE: {"after_round": 3}}}
    )
    _assert_accepted(accepted, report)


# --- Criterion 4: a recorded whole-view decision --------------------------------------


def test_a_recorded_whole_view_accepts_the_ungated_allow_without_unbounded(
    tmp_path: Path,
) -> None:
    """Criterion 4: the decision answers both the refusal and the unbounded warning."""
    issues, report = _compile(tmp_path, policy={"whole_view": {TIMELINE: REASON}})
    accepted = _assert_accepted(issues, report)
    assert _allow_path(TIMELINE) not in _warning_paths(accepted, UNBOUNDED), accepted["warnings"]


def test_a_recorded_whole_view_of_the_root_accepts_the_root_allow(tmp_path: Path) -> None:
    """Criterion 4: ``whole_view: {state: ...}`` accepts an ungated root allow."""
    issues, report = _compile(tmp_path, allow=["state"], policy={"whole_view": {"state": REASON}})
    _assert_accepted(issues, report)


def test_a_whole_view_of_the_state_alone_does_not_accept_the_root(tmp_path: Path) -> None:
    """Criterion 4: the decision covers the path it names, not the root beside it."""
    issues, _ = _compile(
        tmp_path, allow=["state", TIMELINE], policy={"whole_view": {TIMELINE: REASON}}
    )
    _refused(issues, _allow_path("state"), (TIMELINE,))
    assert not [
        issue
        for issue in issues
        if issue.code == CODE and issue.json_pointer == _allow_path(TIMELINE)
    ], _describe(issues)


# --- Criterion 5: an inert decision is refused -----------------------------------------


@pytest.mark.parametrize(
    ("key", "reason"),
    [("posts", REASON), (TIMELINE, ""), (TIMELINE, "   ")],
    ids=["key-not-allowed", "empty-reason", "whitespace-reason"],
)
def test_an_inert_whole_view_is_refused(tmp_path: Path, key: str, reason: str) -> None:
    """Criterion 5: a key the policy does not allow, or an empty reason."""
    issues, _ = _compile(
        tmp_path,
        policy={
            "whole_view": {key: reason},
            # The allow is gated, so the only thing said here is about the decision.
            "available_when": {TIMELINE: dict(PHASE_PREDICATE)},
        },
    )
    here = [
        issue
        for issue in issues
        if issue.code == INERT
        and issue.json_pointer == f"domain.visibility.{POLICY}.whole_view.{key}"
    ]
    assert here, _describe(issues)
    assert all(issue.severity == "error" for issue in here), _describe(here)


# --- Criterion 6: the marking's values --------------------------------------------------


def test_indexed_by_takes_phase_or_day_and_refuses_anything_else() -> None:
    """Criterion 6: on the base every ``indexed_by`` is refused as an extra key."""
    from pydantic import ValidationError

    from genesis.specification.models import StateSpec

    for value in ("phase", "day"):
        state = StateSpec.model_validate(
            {"id": TIMELINE, "value_type": "object", "indexed_by": value}
        )
        assert state.model_dump(mode="json")["indexed_by"] == value
    for value in ("week", "round", "", "Day"):
        with pytest.raises(ValidationError):
            StateSpec.model_validate({"id": TIMELINE, "value_type": "object", "indexed_by": value})


def test_a_compiled_package_with_an_unknown_marking_does_not_load(tmp_path: Path) -> None:
    """Criterion 6, through compile: ``indexed_by: week`` is a load-time refusal."""
    from genesis.compiler import StudyCompiler

    source = _write_package(tmp_path, indexed_by="week")
    with pytest.raises(Exception) as refused:
        StudyCompiler(source).compile(tmp_path / "build")
    assert "indexed_by" in str(refused.value), str(refused.value)


# --- Criterion 7: unmarked packages are unchanged ----------------------------------------


def test_the_new_fields_are_left_out_of_the_serialized_form_when_unset() -> None:
    """Criterion 7 (scope): no unmarked package's canonical form moves."""
    from genesis.specification.models import StateSpec, VisibilitySpec

    state = StateSpec.model_validate({"id": TIMELINE, "value_type": "object"})
    assert "indexed_by" not in state.model_dump(mode="json")
    policy = VisibilitySpec.model_validate({"id": POLICY, "allow": [TIMELINE]})
    assert "whole_view" not in policy.model_dump(mode="json")
    recorded = VisibilitySpec.model_validate(
        {"id": POLICY, "allow": [TIMELINE], "whole_view": {TIMELINE: REASON}}
    )
    assert recorded.model_dump(mode="json")["whole_view"] == {TIMELINE: REASON}


def _report_pairs(items: list[Any]) -> list[list[str]]:
    return sorted(
        [str(item.get("code")), str(item.get("json_pointer") or item.get("path"))]
        for item in items
        if isinstance(item, dict)
    )


UNMARKED: dict[str, dict[str, Any]] = {
    "finding-n-unmarked": {"indexed_by": None},
    "finding-n-unmarked-root": {"indexed_by": None, "allow": ["state"]},
}


@pytest.mark.parametrize("name", sorted(UNMARKED))
def test_the_unmarked_finding_n_package_compiles_as_on_the_base(tmp_path: Path, name: str) -> None:
    """Criterion 7: same build hash and warnings, only ``CONTEXT_UNBOUNDED`` for the path."""
    from genesis.compiler import StudyCompiler

    recorded = json.loads(BASE_BUILDS.read_text())["packages"][name]
    source = _write_package(tmp_path, **UNMARKED[name])
    build_dir = tmp_path / "build"
    build = StudyCompiler(source).compile(build_dir)
    report = json.loads((build_dir / "validation_report.json").read_text())
    assert build.build_hash == recorded["build_hash"]
    assert _report_pairs(report.get("errors") or []) == recorded["errors"]
    assert _report_pairs(report.get("warnings") or []) == recorded["warnings"]


@pytest.mark.parametrize(
    "study", sorted(path.name for path in GOLDEN_STUDIES.iterdir() if path.is_dir())
)
def test_a_golden_study_compiles_as_on_the_base(tmp_path: Path, study: str) -> None:
    """Criterion 7: same build hash, errors and warnings as recorded on the base."""
    from genesis.compiler import StudyCompiler

    recorded = json.loads(BASE_BUILDS.read_text())["studies"]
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


# --- Criteria 8 and 9: the guided path ----------------------------------------------------


GUIDED_POLICY = "official-context"


def _load_test_module(name: str) -> ModuleType:
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_tisg_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _domain_operation(fixture: dict[str, Any], path: str) -> dict[str, Any]:
    [operation] = [
        operation for operation in fixture["stages"]["domain"]["draft"] if operation["path"] == path
    ]
    return dict(operation)


def _official_policy(fixture: dict[str, Any]) -> dict[str, Any]:
    visibility = _domain_operation(fixture, "/domain/visibility")
    [policy] = [item for item in visibility["value"] if item["id"] == GUIDED_POLICY]
    return dict(policy)


def _add_finding_n(fixture: dict[str, Any]) -> None:
    """The finding-N timeline, marked by day and allowed ungated to the official accounts."""
    states = _domain_operation(fixture, "/domain/states")
    states["value"].append(
        {
            "id": TIMELINE,
            "value_type": "object",
            "initial": dict(TIMELINE_VALUE),
            "indexed_by": "day",
        }
    )
    _official_policy(fixture)["allow"].append(TIMELINE)


def _gate_finding_n(fixture: dict[str, Any]) -> None:
    """The redraft: each day's conditions reach the accounts from that day on."""
    policy = _official_policy(fixture)
    policy.setdefault("available_when", {})[TIMELINE] = dict(PHASE_PREDICATE)


def _session_at_domain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A 2.0 heatwave session drafted at the domain, with the finding-N timeline."""
    factor_first = _load_test_module("test_three_layer_study_2_0_drafts_the_factor_first")
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    fixture = yaml.safe_load(HEATWAVE_2_0.read_text())
    _add_finding_n(fixture)
    session = factor_first.Session(tmp_path / "workspace", fixture)
    session.open()
    started = session.start()
    assert started["workflow_version"] == "2.0", started["workflow_version"]
    session.approve_until("domain")
    assert session.answer_and_draft() == "domain"
    return session


def _validation(preview: dict[str, Any]) -> dict[str, Any]:
    return dict(preview["pending_preview"]["validation"])


def _guided_issues(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in items if item.get("code") == CODE]


def test_the_domain_preview_blocks_on_the_ungated_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 8: on the base the marked domain draft does not load."""
    session = _session_at_domain(tmp_path, monkeypatch)
    try:
        validation = _validation(session.service.preview_elicitation_stage(session.session_id))
        errors = _guided_issues(validation["errors"])
        assert errors, validation["errors"]
        [error] = errors
        assert GUIDED_POLICY in str(error.get("path")), error
        assert TIMELINE in str(error.get("path")), error
        for text in (TIMELINE, GUIDED_POLICY, "protocol.phase", "whole_view"):
            assert text in error["message"], error
        assert "deferred" not in error["message"], error
        assert _guided_issues(validation["warnings"]) == [], validation["warnings"]
    finally:
        session.close()


def test_the_domain_approval_is_refused_until_the_timeline_is_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criteria 8 and 9: refused, unchanged, then approved after a gated redraft."""
    session = _session_at_domain(tmp_path, monkeypatch)
    try:
        session.service.preview_elicitation_stage(session.session_id)
        version_before = session.view()["base_specification_version"]
        specification_before = session.specification_bytes()

        with pytest.raises(ValueError) as refused:
            session.service.approve_elicitation_stage(session.session_id, approved_by="researcher")
        assert CODE in str(refused.value), str(refused.value)

        view = session.view()
        assert view["current_stage"] == "domain"
        assert view["stages"]["domain"]["status"] != "approved", view["stages"]["domain"]
        assert view["base_specification_version"] == version_before
        assert session.specification_bytes() == specification_before

        # One feedback message and a redraft that gates the allow on protocol.phase.
        _gate_finding_n(session.fixture)
        session.service.submit_elicitation_message(
            session.session_id,
            "Each account posts from that day's conditions: gate the timeline on protocol.phase.",
        )
        session.service.draft_elicitation(session.session_id)
        validation = _validation(session.service.preview_elicitation_stage(session.session_id))
        codes = [item.get("code") for item in validation["errors"] + validation["warnings"]]
        assert CODE not in codes, validation
        approved = session.service.approve_elicitation_stage(
            session.session_id, approved_by="researcher"
        )
        assert approved["stages"]["domain"]["status"] == "approved"
        assert approved["base_specification_version"] > version_before
    finally:
        session.close()


# --- Criterion 11: the prompt -----------------------------------------------------------


def _normalise(text: str) -> str:
    """As ``tests/test_guided_prompts_wire_the_study.py`` reads stage text."""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        while stripped.startswith("#"):
            stripped = stripped[1:].strip()
        lines.append(stripped)
    joined = " ".join(lines).replace("`", "").replace("*", "")
    joined = joined.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", joined).lower()


def _definition() -> Any:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    definition = WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        WORKFLOW_ID, "2.0"
    )
    assert definition.version == "2.0"
    return definition


DOMAIN_PHRASES: dict[str, tuple[str, ...]] = {
    "marking": ("indexed_by", "phase", "day"),
    "gate": ("allow", "protocol.phase"),
    "decision": ("whole_view", "reason"),
}


def test_the_2_0_domain_instructions_ask_for_the_marking_and_the_gate() -> None:
    """Criterion 11: the instructions as the registry serves them to a 2.0 session."""
    text = _normalise(_definition().stage("domain").instructions)
    for group, phrases in DOMAIN_PHRASES.items():
        missing = [phrase for phrase in phrases if _normalise(phrase) not in text]
        assert not missing, f"domain instructions lack {group}: {missing}"


def _between(text: str, start: str, end: str) -> str:
    """The text from the line ``start`` opens up to the line ``end`` opens."""
    match = re.search(rf"^#\s*{re.escape(start)}.*?(?=^#\s*{re.escape(end)})", text, re.M | re.S)
    assert match, f"no {start} ... {end} block"
    return match.group(0)


def test_the_2_0_domain_template_shows_both_fields() -> None:
    """Criterion 11: ``indexed_by`` on a state and ``whole_view`` on a policy."""
    template = _definition().stage("domain").template_texts["domain"]
    assert "indexed_by" in _between(template, "states:", "artifacts:"), template
    assert "whole_view" in _between(template, "visibility:", "availability:"), template


def test_the_grammar_section_lists_whole_view_among_the_visibility_mappings() -> None:
    """Criterion 11: the ``Visibility narrowing`` entry of ``instructions.md``."""
    definition = _definition()
    instructions = (WORKFLOWS / WORKFLOW_ID / definition.instructions_path).read_text()
    section = instructions.split("## Declaration grammar", 1)[1].split("\n## ", 1)[0]
    entry = section.split("**Visibility narrowing**", 1)[1].split("\n- ", 1)[0]
    entry = entry.split("\n\n", 1)[0]
    assert "whole_view" in entry, entry
