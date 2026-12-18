"""A visibility scope can select by the current phase (Issue #187).

Planned slice ``time-indexed-current-phase-scope``. On the base (``dev`` 86fadb6):

- the runtime resolves scope selectors against ``actor`` and ``state`` only, so
  ``in: protocol.phase`` resolves to nothing and a scoped list comes back empty
  at every phase;
- the compiler refuses ``protocol.phase`` with ``CONTEXT_SCOPE_INVALID`` ("must
  start with 'actor.ids' or 'state.<field>'");
- the measurement check reads a ``protocol.phase`` selector as a read of a state
  named ``protocol``.

The slice adds ``protocol.phase`` as a scope selector: the runtime resolves it to
the acting invocation's phase, the compiler accepts it and refuses every other
``protocol.*`` path, and the measurement check no longer attributes it to state.
Its criterion 6 pinned that the refusal of #185, ``CONTEXT_TIME_INDEXED_UNGATED``,
did not change; Issue #189 makes such a scope a bound and its tests
(``tests/test_time_indexed_current_phase_bound.py``) replace that pin.

Entry points: ``ContextEngine.build`` with a ``ProcessInvocation`` (criterion 1);
``StudyCompiler(...).compile`` and ``ValidationIssue.issues`` (criteria 2 and 3);
``measurement_diagnostics`` (criterion 4); ``batch_dependencies``
(criterion 5). No provider is called. Modules the slice changes are imported
inside each test, so the file collects on the base.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

TIMELINE = "heatwave-timeline"
POLICY = "agency-context"
PHASE = "protocol.phase"
UNGATED = "CONTEXT_TIME_INDEXED_UNGATED"
SCOPE_INVALID = "CONTEXT_SCOPE_INVALID"
SCOPE_PATH = f"domain.visibility.{POLICY}.scope.{TIMELINE}"

RECORDS: list[dict[str, Any]] = [
    {"day": 1, "forecast": "temperatures rise to 31C"},
    {"day": 2, "forecast": "temperatures reach 35C"},
    {"day": 3, "forecast": "peak at 39C, heat alert in force"},
    {"day": 4, "forecast": "easing to 30C"},
]

SPELLINGS = {"string": PHASE, "list": [PHASE]}


# --- helpers ------------------------------------------------------------------------


def _handed(phase: int, rule_in: Any, records: list[dict[str, Any]] | None = None) -> Any:
    """What ``ContextEngine.build`` hands over of the timeline at ``phase``."""
    from genesis.runtime import ContextEngine, ProcessInvocation

    policy = {"allow": [TIMELINE], "scope": {TIMELINE: {"field": "day", "in": rule_in}}}
    engine = ContextEngine({POLICY: policy})
    invocation = ProcessInvocation("inv-1", "run-1", "official-post", phase=phase)
    state = {TIMELINE: copy.deepcopy(records if records is not None else RECORDS)}
    return _thawed(dict(engine.build(POLICY, invocation, state).data).get(TIMELINE))


def _thawed(value: Any) -> Any:
    """The envelope's read-only view as plain lists and dicts, for comparison."""
    if isinstance(value, Mapping):
        return {key: _thawed(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thawed(item) for item in value]
    return value


def _write_package(
    root: Path,
    *,
    rule_in: Any = PHASE,
    indexed_by: str | None = None,
    scope: dict[str, Any] | None = None,
) -> Path:
    """One ``array`` timeline of ``{day, ...}`` records, one policy, one process."""
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "current-phase-scope"}
    timeline: dict[str, Any] = {
        "id": TIMELINE,
        "value_type": "array",
        "initial": copy.deepcopy(RECORDS),
    }
    if indexed_by is not None:
        timeline["indexed_by"] = indexed_by
    if scope is None:
        scope = {TIMELINE: {"field": "day", "in": rule_in}}
    visibility = {"id": POLICY, "allow": [TIMELINE], "scope": scope}
    files: dict[str, dict[str, Any]] = {
        "study": {"title": "current-phase scope"},
        "theory": {"theory_family": "exploratory"},
        "domain": {"states": [timeline], "visibility": [visibility]},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 4}},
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


def _codes(issues: list[Any], report: dict[str, Any] | None) -> list[tuple[str, str]]:
    """(code, path) of every error and warning a compile gave."""
    found = [(issue.code, issue.json_pointer) for issue in issues]
    for item in (report or {}).get("warnings") or ():
        found.append((str(item.get("code")), str(item.get("json_pointer") or item.get("path"))))
    return found


# --- Criterion 1: the runtime -------------------------------------------------------


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
@pytest.mark.parametrize("phase", [1, 2, 3, 4])
def test_the_runtime_hands_over_only_the_current_phase_record(phase: int, spelling: str) -> None:
    """Criterion 1: at phase N only the ``day: N`` record; the list spelling behaves the same."""
    handed = _handed(phase, copy.deepcopy(SPELLINGS[spelling]))
    assert handed == [RECORDS[phase - 1]], handed


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_a_string_day_is_not_kept_at_the_numeric_phase(spelling: str) -> None:
    """Criterion 1: the existing ``found in selector`` test, so ``"2"`` is not phase 2."""
    records = [*RECORDS, {"day": "2", "forecast": "a string-keyed copy of day 2"}]
    handed = _handed(2, copy.deepcopy(SPELLINGS[spelling]), records)
    assert handed == [RECORDS[1]], handed


# --- Criterion 2: compile accepts the selector -------------------------------------


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_compile_accepts_a_scope_on_the_current_phase(tmp_path: Path, spelling: str) -> None:
    """Criterion 2: an unmarked state scoped on ``protocol.phase`` compiles."""
    issues, report = _compile(tmp_path, rule_in=copy.deepcopy(SPELLINGS[spelling]))
    assert issues == [], _describe(issues)
    assert report is not None
    assert SCOPE_INVALID not in [code for code, _path in _codes(issues, report)]


# --- Criterion 3: compile refuses the rest of the namespace ------------------------


@pytest.mark.parametrize("selector", ["protocol.round", "protocol", "protocol.phase.x"])
def test_compile_refuses_any_other_protocol_selector(tmp_path: Path, selector: str) -> None:
    """Criterion 3: only ``protocol.phase`` is a selector in the namespace (a pin on the base)."""
    issues, _ = _compile(tmp_path, rule_in=selector)
    here = [i for i in issues if i.code == SCOPE_INVALID and i.json_pointer == SCOPE_PATH]
    assert here, _describe(issues)
    assert all(issue.severity == "error" for issue in here), _describe(here)


def test_an_unknown_head_is_refused_naming_protocol_phase(tmp_path: Path) -> None:
    """Criterion 3: the refusal names ``protocol.phase`` among the valid starts."""
    issues, _ = _compile(tmp_path, rule_in="stait.follows")
    here = [i for i in issues if i.code == SCOPE_INVALID and i.json_pointer == SCOPE_PATH]
    assert here, _describe(issues)
    assert any("stait.follows" in issue.message and PHASE in issue.message for issue in here), (
        _describe(here)
    )


# --- Criterion 4: the measurement check ---------------------------------------------


DETECT: dict[str, Any] = {
    "id": "detect",
    "measurement": True,
    "executor": {"mode": "semantic-evaluator", "model_profile": "mp"},
    "context_policy": "detector",
    "outputs": [{"artifact_type": "detection", "schema_ref": "detection"}],
    "state_effects": [{"field": "protocol", "op": "append", "from": "detection"}],
}

READER: dict[str, Any] = {
    "id": "official-post",
    "executor": {"mode": "generative", "model_profile": "mp"},
    "context_policy": POLICY,
}


def _leaks_naming_protocol(rule_in: Any) -> list[dict[str, str]]:
    from genesis.measurement import measurement_diagnostics

    policy = {"allow": [TIMELINE], "scope": {TIMELINE: {"field": "day", "in": rule_in}}}
    errors, _warnings = measurement_diagnostics(
        [copy.deepcopy(DETECT), copy.deepcopy(READER)], {"detector": {}, POLICY: policy}
    )
    return [
        error
        for error in errors
        if error["code"] == "MEASUREMENT_LEAK" and "state 'protocol'" in error["message"]
    ]


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_a_phase_selector_is_not_read_as_state_protocol(spelling: str) -> None:
    """Criterion 4: ``protocol.phase`` reads the scheduler's phase, not a state."""
    assert _leaks_naming_protocol(copy.deepcopy(SPELLINGS[spelling])) == []


def test_a_state_protocol_selector_is_still_read_as_state_protocol() -> None:
    """Criterion 4: a ``state.protocol`` selector still reads the measurement's state (a pin)."""
    leaks = _leaks_naming_protocol("state.protocol")
    assert len(leaks) == 1, leaks
    assert leaks[0]["path"] == "openness.processes.official-post", leaks


# --- Criterion 5: the timing analysis -----------------------------------------------


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_batch_dependencies_gives_a_phase_selector_no_reason(spelling: str) -> None:
    """Criterion 5: a pin; the batch writes every state, ``protocol`` included."""
    from genesis.information_timing import batch_dependencies

    process = {
        "id": "official-post",
        "executor": {"mode": "computational", "parameters": {"entry_point": "m:f"}},
        "context_policy": POLICY,
        "actors": {"ids": ["a1", "a2"]},
        "state_effects": [
            {"field": TIMELINE, "op": "set"},
            {"field": "protocol", "op": "set"},
        ],
    }
    policy = {
        "allow": ["posts"],
        "scope": {"posts": {"field": "day", "in": copy.deepcopy(SPELLINGS[spelling])}},
    }
    reasons = batch_dependencies(process, policy)
    assert not [reason for reason in reasons if PHASE in reason], reasons
