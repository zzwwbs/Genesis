"""A scope to the current phase bounds a time-indexed state's view (Issue #189).

Planned slice ``time-indexed-current-phase-bound``. On the base (``dev`` 8602dd4)
``_validate_time_indexed_context`` never reads a scope: the finding-N timeline,
held as an ``array`` of ``{day, ...}`` records and scoped
``{field: day, in: protocol.phase}``, is refused with
``CONTEXT_TIME_INDEXED_UNGATED`` at ``domain.visibility.agency-context.allow/
heatwave-timeline``, although the runtime hands over only the current day's
record.

The slice accepts that scope as a third way out, beside a phase gate and
``whole_view``, when all six conditions hold: the allow names the state whole
(not the bare root, not a sub-path); the value type is ``array``, ``object`` or
``json`` (``object`` when undeclared); the scope is keyed by that exact allow
entry; ``in`` is ``protocol.phase`` alone (the string or a one-entry list); and
``field`` is ``day`` or ``phase``. Every other scope is still refused, and the
path-entry message names the scope.

Fixtures: ``tests/fixtures/time_indexed_current_phase_bound_base_builds.json``
records, on the base, the build hash of #187's unmarked ``{day, ...}`` package
scoped on ``protocol.phase`` (criterion 7). The golden studies and the
``finding-n-unmarked`` packages are checked by
``tests/test_time_indexed_state_gated.py``, which must pass unchanged
(criteria 6 to 8).

Entry points: ``StudyCompiler(...).compile`` and ``ValidationIssue.issues``
(criteria 1 to 8); ``ContextEngine.build`` with a ``ProcessInvocation`` (the
runtime halves of criteria 1 and 3); ``WorkflowRegistry`` serving the 2.0
domain stage, its template texts and the workflow's ``instructions.md``
(criteria 10 to 12); the README, the architecture page and the finding's note
(criterion 13). No provider is called. Modules under ``genesis`` are imported
inside each test, so the file collects on the base.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
BASE_BUILDS = TESTS / "fixtures" / "time_indexed_current_phase_bound_base_builds.json"

UNGATED = "CONTEXT_TIME_INDEXED_UNGATED"
SCOPE_INVALID = "CONTEXT_SCOPE_INVALID"

TIMELINE = "heatwave-timeline"
NAMESPACED = f"state.{TIMELINE}"
POLICY = "agency-context"
SECOND_POLICY = "press-context"
PHASE = "protocol.phase"
DAY_3 = "peak at 39C, heat alert in force"

FORECASTS = [
    "temperatures rise to 31C",
    "temperatures reach 35C",
    DAY_3,
    "easing to 30C",
]
RECORDS: list[dict[str, Any]] = [
    {"day": n, "forecast": text} for n, text in enumerate(FORECASTS, start=1)
]
PHASE_RECORDS: list[dict[str, Any]] = [
    {"phase": n, "forecast": text} for n, text in enumerate(FORECASTS, start=1)
]
KEYED_RECORDS: dict[str, Any] = {f"day-{record['day']}": dict(record) for record in RECORDS}

# The base's refusal of the bare root, recorded byte for byte (criterion 6).
ROOT_MESSAGE = (
    "CONTEXT_TIME_INDEXED_UNGATED: "
    f"policy '{POLICY}' allows the bare root 'state', so it hands the "
    f"whole of time-indexed state '{TIMELINE}' to every actor, and the rule "
    "the runtime applies to 'state' is not a phase gate; gate the root "
    "allow on protocol.phase in available_when, or record in whole_view "
    "why the whole view is intended"
)


# --- helpers ------------------------------------------------------------------------


def _timeline(
    *,
    value_type: str | None = "array",
    initial: Any = None,
    indexed_by: str | None = "day",
) -> dict[str, Any]:
    state: dict[str, Any] = {"id": TIMELINE}
    if value_type is not None:
        state["value_type"] = value_type
    state["initial"] = copy.deepcopy(RECORDS if initial is None else initial)
    if indexed_by is not None:
        state["indexed_by"] = indexed_by
    return state


def _scope(field: str = "day", rule_in: Any = PHASE) -> dict[str, Any]:
    return {"field": field, "in": copy.deepcopy(rule_in)}


def _policy(
    allow: list[str] | None = None,
    scope: dict[str, Any] | None = None,
    policy_id: str = POLICY,
) -> dict[str, Any]:
    policy: dict[str, Any] = {"id": policy_id, "allow": list(allow or [TIMELINE])}
    if scope is None:
        scope = {TIMELINE: _scope()}
    if scope:
        policy["scope"] = copy.deepcopy(scope)
    return policy


def _write_package(
    root: Path,
    *,
    states: list[dict[str, Any]] | None = None,
    policies: list[dict[str, Any]] | None = None,
) -> Path:
    """The finding-N timeline, one process per policy reading it."""
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    states = copy.deepcopy(states if states is not None else [_timeline()])
    policies = copy.deepcopy(policies if policies is not None else [_policy()])
    base = {"schema_version": "1.0", "study_id": "current-phase-bound"}
    processes = [
        {
            "id": f"{policy['id']}-post",
            "executor": {"mode": "deterministic"},
            "context_policy": policy["id"],
            "trigger": {"phase": 0, "repeat": True},
        }
        for policy in policies
    ]
    files: dict[str, dict[str, Any]] = {
        "study": {"title": "current-phase bound"},
        "theory": {"theory_family": "exploratory"},
        "domain": {"states": states, "visibility": policies},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 4}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": processes},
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


def _allow_path(entry: str, policy: str = POLICY) -> str:
    return f"domain.visibility.{policy}.allow/{entry}"


def _all_codes(issues: list[Any], report: dict[str, Any] | None) -> list[str]:
    codes = [str(issue.code) for issue in issues]
    for item in (report or {}).get("warnings") or ():
        codes.append(str(item.get("code")))
    for item in (report or {}).get("errors") or ():
        codes.append(str(item.get("code")))
    return codes


def _assert_bound_accepted(issues: list[Any], report: dict[str, Any] | None) -> None:
    """No ``CONTEXT_TIME_INDEXED_UNGATED`` and no ``CONTEXT_SCOPE_INVALID`` anywhere."""
    codes = _all_codes(issues, report)
    assert UNGATED not in codes, _describe(issues)
    assert SCOPE_INVALID not in codes, _describe(issues)


def _refusals(issues: list[Any], path: str) -> list[Any]:
    here = [issue for issue in issues if issue.code == UNGATED and issue.json_pointer == path]
    assert here, _describe(issues)
    assert all(issue.severity == "error" for issue in here), _describe(here)
    return here


def _not_refused_at(issues: list[Any], path: str) -> None:
    here = [issue for issue in issues if issue.code == UNGATED and issue.json_pointer == path]
    assert not here, _describe(issues)


def _thawed(value: Any) -> Any:
    """The envelope's read-only view as plain lists and dicts, for comparison."""
    if isinstance(value, Mapping):
        return {str(key): _thawed(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thawed(item) for item in value]
    return value


def _handed(policy: dict[str, Any], state: dict[str, Any], phase: int) -> dict[str, Any]:
    """Everything ``ContextEngine.build`` hands over for ``policy`` at ``phase``."""
    from genesis.runtime import ContextEngine, ProcessInvocation

    runtime_policy = {key: value for key, value in policy.items() if key != "id"}
    engine = ContextEngine({POLICY: copy.deepcopy(runtime_policy)})
    invocation = ProcessInvocation("inv-1", "run-1", "official-post", phase=phase)
    data = engine.build(POLICY, invocation, copy.deepcopy(state)).data
    return dict(_thawed(dict(data)))


# --- Criterion 1: the finding-N timeline as records ---------------------------------


def test_the_finding_n_records_scoped_on_the_current_phase_compile(tmp_path: Path) -> None:
    """Criterion 1: refused on the base at ``allow/heatwave-timeline``; accepted here."""
    issues, report = _compile(tmp_path)
    _assert_bound_accepted(issues, report)
    assert issues == [], _describe(issues)
    assert report is not None


@pytest.mark.parametrize("phase", [1, 2, 3, 4])
def test_the_runtime_hands_over_only_the_current_day_record(phase: int) -> None:
    """Criterion 1: the accepted shape filters to the ``day: N`` record at phase N."""
    handed = _handed(_policy(), {TIMELINE: RECORDS}, phase)
    assert handed.get(TIMELINE) == [RECORDS[phase - 1]], handed


# --- Criterion 2: the variants that are accepted ------------------------------------


ACCEPTED: dict[str, dict[str, Any]] = {
    "in-one-entry-list": {"policies": [_policy(scope={TIMELINE: _scope(rule_in=[PHASE])})]},
    "namespaced-allow-and-key": {
        "policies": [_policy(allow=[NAMESPACED], scope={NAMESPACED: _scope()})]
    },
    "object-keyed-day-n": {"states": [_timeline(value_type="object", initial=KEYED_RECORDS)]},
    "json-keyed-day-n": {"states": [_timeline(value_type="json", initial=KEYED_RECORDS)]},
    "json-records": {"states": [_timeline(value_type="json")]},
    "undeclared-value-type": {"states": [_timeline(value_type=None, initial=KEYED_RECORDS)]},
    "indexed-by-phase-field-day": {"states": [_timeline(indexed_by="phase")]},
    "field-phase-indexed-by-day": {
        "states": [_timeline(initial=PHASE_RECORDS)],
        "policies": [_policy(scope={TIMELINE: _scope(field="phase")})],
    },
    "field-phase-indexed-by-phase": {
        "states": [_timeline(initial=PHASE_RECORDS, indexed_by="phase")],
        "policies": [_policy(scope={TIMELINE: _scope(field="phase")})],
    },
}


@pytest.mark.parametrize("case", sorted(ACCEPTED))
def test_a_variant_of_the_bound_is_accepted(tmp_path: Path, case: str) -> None:
    """Criterion 2: each variant compiles with no ``CONTEXT_TIME_INDEXED_UNGATED``."""
    issues, report = _compile(tmp_path, **copy.deepcopy(ACCEPTED[case]))
    _assert_bound_accepted(issues, report)


# --- Criterion 3: the cases that leak -----------------------------------------------


SUB_PATH = f"{TIMELINE}.day-3.forecast"
THRESHOLDS = {"id": "thresholds", "value_type": "array", "initial": [3]}
BUCKETED = [{**record, "bucket": 1 if record["day"] == 3 else 2} for record in RECORDS]

# name -> (allow entry, states, policy, runtime state)
LEAKING: dict[str, tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any]]] = {
    "scalar-sub-path": (
        SUB_PATH,
        [_timeline(value_type="object", initial=KEYED_RECORDS)],
        _policy(allow=[SUB_PATH], scope={SUB_PATH: _scope()}),
        {TIMELINE: KEYED_RECORDS},
    ),
    "scalar-value-type": (
        TIMELINE,
        [_timeline(value_type="string", initial="; ".join(FORECASTS))],
        _policy(),
        {TIMELINE: "; ".join(FORECASTS)},
    ),
    "unrelated-field": (
        TIMELINE,
        [_timeline(initial=BUCKETED)],
        _policy(scope={TIMELINE: _scope(field="bucket")}),
        {TIMELINE: BUCKETED},
    ),
    "union": (
        TIMELINE,
        [_timeline(), dict(THRESHOLDS)],
        _policy(scope={TIMELINE: _scope(rule_in=[PHASE, "state.thresholds"])}),
        {TIMELINE: RECORDS, "thresholds": [3]},
    ),
    "namespaced-allow-bare-key": (
        NAMESPACED,
        [_timeline()],
        _policy(allow=[NAMESPACED], scope={TIMELINE: _scope()}),
        {TIMELINE: RECORDS},
    ),
    "bare-allow-namespaced-key": (
        TIMELINE,
        [_timeline()],
        _policy(allow=[TIMELINE], scope={NAMESPACED: _scope()}),
        {TIMELINE: RECORDS},
    ),
}


@pytest.mark.parametrize("case", sorted(LEAKING))
def test_a_scope_that_leaks_is_refused(tmp_path: Path, case: str) -> None:
    """Criterion 3: refused at ``allow/<entry>`` (as on the base)."""
    entry, states, policy, _state = copy.deepcopy(LEAKING[case])
    issues, _ = _compile(tmp_path, states=states, policies=[policy])
    _refusals(issues, _allow_path(entry))


@pytest.mark.parametrize("case", sorted(LEAKING))
def test_the_runtime_hands_day_3_over_at_phase_1_for_each_leaking_scope(case: str) -> None:
    """Criterion 3: the runtime agrees with the refusal -- day 3 is in the phase-1 view."""
    _entry, _states, policy, state = copy.deepcopy(LEAKING[case])
    handed = _handed(policy, state, 1)
    assert DAY_3 in json.dumps(handed), handed


# --- Criterion 4: the other refusals ------------------------------------------------


OTHER_REFUSALS: dict[str, tuple[str, dict[str, Any]]] = {
    "key-field": (TIMELINE, {"policies": [_policy(scope={TIMELINE: _scope(field="__key__")})]}),
    "phase-twice": (
        TIMELINE,
        {"policies": [_policy(scope={TIMELINE: _scope(rule_in=[PHASE, PHASE])})]},
    ),
    "actor-ids": (TIMELINE, {"policies": [_policy(scope={TIMELINE: _scope(rule_in="actor.ids")})]}),
    "bare-root": ("state", {"policies": [_policy(allow=["state"], scope={"state": _scope()})]}),
    "records-sub-path": (
        f"{TIMELINE}.records",
        {
            "states": [_timeline(value_type="object", initial={"records": RECORDS})],
            "policies": [
                _policy(
                    allow=[f"{TIMELINE}.records"],
                    scope={f"{TIMELINE}.records": _scope()},
                )
            ],
        },
    ),
}


@pytest.mark.parametrize("case", sorted(OTHER_REFUSALS))
def test_another_scope_is_still_refused(tmp_path: Path, case: str) -> None:
    """Criterion 4: refused at ``allow/<entry>`` (as on the base)."""
    entry, package = copy.deepcopy(OTHER_REFUSALS[case])
    issues, _ = _compile(tmp_path, **package)
    _refusals(issues, _allow_path(entry))


# --- Criterion 5: each policy is judged by its own scope ----------------------------


def test_a_second_policy_without_a_scope_is_refused_and_the_scoped_one_is_not(
    tmp_path: Path,
) -> None:
    """Criterion 5: the unscoped policy is refused at its own path only."""
    issues, _ = _compile(tmp_path, policies=[_policy(), _policy(scope={}, policy_id=SECOND_POLICY)])
    _refusals(issues, _allow_path(TIMELINE, SECOND_POLICY))
    _not_refused_at(issues, _allow_path(TIMELINE))


def test_a_second_spelling_without_its_own_scope_is_refused_at_its_own_path(
    tmp_path: Path,
) -> None:
    """Criterion 5: a scope keyed ``heatwave-timeline`` does not bound the namespaced spelling."""
    issues, _ = _compile(tmp_path, policies=[_policy(allow=[TIMELINE, NAMESPACED])])
    _refusals(issues, _allow_path(NAMESPACED))
    _not_refused_at(issues, _allow_path(TIMELINE))


# --- Criterion 6: the message -------------------------------------------------------


def _without_protocol_phase(message: str) -> str:
    return message.replace(PHASE, "")


@pytest.mark.parametrize("entry", [TIMELINE, NAMESPACED])
def test_the_path_entry_refusal_names_the_scope_and_its_fields(tmp_path: Path, entry: str) -> None:
    """Criterion 6: #185's names, and ``scope`` with the fields ``day`` and ``phase``."""
    issues, _ = _compile(tmp_path, policies=[_policy(allow=[entry], scope={})])
    [issue] = _refusals(issues, _allow_path(entry))
    message = issue.message
    for text in (TIMELINE, POLICY, PHASE, "whole_view", "scope"):
        assert text in message, message
    rest = _without_protocol_phase(message)
    assert re.search(r"\bday\b", rest), message
    assert re.search(r"\bphase\b", rest), message


def test_the_bare_root_refusal_is_unchanged(tmp_path: Path) -> None:
    """Criterion 6: the root message is the base's, byte for byte (a pin)."""
    issues, _ = _compile(tmp_path, policies=[_policy(allow=["state"], scope={})])
    [issue] = _refusals(issues, _allow_path("state"))
    assert issue.message == ROOT_MESSAGE, issue.message


# --- Criterion 7: #187's unmarked package is unchanged ------------------------------


def _load_test_module(name: str) -> ModuleType:
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_ticpb_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_unmarked_phase_scoped_package_of_187_keeps_its_build_hash(tmp_path: Path) -> None:
    """Criterion 7: same build hash, errors and warnings as recorded on the base (a pin)."""
    from genesis.compiler import StudyCompiler

    recorded = json.loads(BASE_BUILDS.read_text())["packages"]["current-phase-scope-unmarked"]
    scope_module = _load_test_module("test_time_indexed_current_phase_scope")
    source = scope_module._write_package(tmp_path)
    build_dir = tmp_path / "build"
    build = StudyCompiler(source).compile(build_dir)
    report = json.loads((build_dir / "validation_report.json").read_text())

    def pairs(items: list[Any]) -> list[list[str]]:
        return sorted(
            [str(item.get("code")), str(item.get("json_pointer") or item.get("path"))]
            for item in items
            if isinstance(item, dict)
        )

    assert build.build_hash == recorded["build_hash"]
    assert pairs(report.get("errors") or []) == recorded["errors"]
    assert pairs(report.get("warnings") or []) == recorded["warnings"]


# --- Criteria 10 to 12: the guided path names it ------------------------------------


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


def test_the_2_0_domain_instructions_name_the_scope_as_a_way_out() -> None:
    """Criterion 10: ``scope`` on ``protocol.phase``, ``day`` records, and #185's phrases."""
    text = _normalise(_definition().stage("domain").instructions)
    for phrase in (
        "scope",
        "protocol.phase",
        "day",
        "record",
        "indexed_by",
        "phase",
        "allow",
        "whole_view",
        "reason",
    ):
        assert _normalise(phrase) in text, f"domain instructions lack {phrase!r}: {text}"
    assert re.search(r"scope[^.]*protocol\.phase|protocol\.phase[^.]*scope", text), text


def _between(text: str, start: str, end: str) -> str:
    match = re.search(rf"^#\s*{re.escape(start)}.*?(?=^#\s*{re.escape(end)})", text, re.M | re.S)
    assert match, f"no {start} ... {end} block"
    return match.group(0)


def test_the_2_0_domain_template_shows_a_scope_on_the_current_phase() -> None:
    """Criterion 11: a scope with ``field: day`` on ``protocol.phase`` in the visibility block."""
    template = _definition().stage("domain").template_texts["domain"]
    block = _between(template, "visibility:", "availability:").splitlines()
    found = False
    for index, line in enumerate(block):
        if re.search(r"field:\s*day\b", line):
            window = " ".join(block[max(0, index - 2) : index + 3])
            if PHASE in window:
                found = True
                break
    assert found, "\n".join(block)


def test_the_grammar_lists_protocol_phase_among_the_values_of_in() -> None:
    """Criterion 12: the ``Visibility narrowing`` entry of ``instructions.md``."""
    definition = _definition()
    instructions = (WORKFLOWS / WORKFLOW_ID / definition.instructions_path).read_text()
    section = instructions.split("## Declaration grammar", 1)[1].split("\n## ", 1)[0]
    entry = section.split("**Visibility narrowing**", 1)[1].split("\n- ", 1)[0]
    entry = entry.split("\n\n", 1)[0]
    assert PHASE in entry, entry


# --- Criterion 13: the documentation ------------------------------------------------


BOUND_TERMS = ("scope", PHASE, "array", "object", "json", "day", "phase")


def _line_starting(path: Path, prefix: str) -> str:
    if not path.exists():
        pytest.skip(f"{path.relative_to(REPO)} is not in this checkout")
    lines = [line for line in path.read_text().splitlines() if line.startswith(prefix)]
    assert len(lines) == 1, (prefix, lines)
    return lines[0]


@pytest.mark.parametrize(
    ("relative", "prefix"),
    [
        ("README.md", "- a visibility `allow` that hands a state marked"),
        ("README.md", "- **Time-indexed state.**"),
        ("docs/GENESIS_Architecture.md", "- **Context entitlements**"),
    ],
    ids=["readme-refusal-bullet", "readme-time-indexed-entry", "architecture-entitlements"],
)
def test_the_documentation_names_the_scope_as_the_third_way(relative: str, prefix: str) -> None:
    """Criterion 13: each entry names the scope and its conditions."""
    entry = _line_starting(REPO / relative, prefix)
    missing = [term for term in BOUND_TERMS if term not in entry]
    assert not missing, (missing, entry)
    assert re.search(r"field[^.;]*\bday\b", entry), entry


def test_finding_n_note_names_187_and_189() -> None:
    """Criterion 13: the finding's fixed note names both Issues."""
    path = REPO / "docs" / "findings" / "2026-12-02-guided-recheck.md"
    if not path.exists():
        pytest.skip("the finding is not in this checkout")
    text = path.read_text()
    section = text.split("### N.", 1)[1].split("\n### ", 1)[0]
    assert "#187" in section, section
    assert "#189" in section, section
