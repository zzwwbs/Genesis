"""An operations error caused only by a missing domain declaration is deferred (Issue #415).

Slice ``guided-path-offers-operations``, plan decision d157: the
``mode: operations`` compile errors that only a missing domain declaration
causes -- a read the context policy does not admit, a source that can only name
a state, a write to an undeclared state, and the whole-write value-type
conflict -- carry ``dependency_section: "domain"``. ``stage_scoped_issues``
then defers them at the openness and theory stages and keeps them errors at
the domain stage. Every other operations error stays ``"openness"``; codes,
paths and messages are unchanged, and compile refuses what it refused.

Entry points, as the Issue names them: ``_validate_operations_processes`` (over
the package ``StudyCompiler`` loads), ``stage_scoped_issues`` with the shipped
workflow's stages, ``StudyCompiler(source).compile(out)``, and the guided
service calls driven by the scripted helpers of
``tests/test_guided_scope_stated.py``. No provider call is made.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.service import GenesisService

ROOT = Path(__file__).resolve().parents[1]

READ_NOT_ALLOWED = "OPERATION_READ_NOT_ALLOWED"
SOURCE_UNKNOWN = "OPERATION_SOURCE_UNKNOWN"
WRITE_UNDECLARED = "OPERATION_WRITE_UNDECLARED"
WHOLE_WRITE_CONFLICT = "OPERATION_WHOLE_WRITE_CONFLICT"

DEFERRED = "(deferred until the domain stage)"


def _load_module(name: str) -> ModuleType:
    """A sibling test module, loaded by path (``tests`` is no package)."""
    path = ROOT / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_domain_deferred_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GUIDED = _load_module("test_guided_scope_stated")


def _p(process_id: str) -> str:
    return f"openness.processes.{process_id}.executor.parameters"


# --- packages ---------------------------------------------------------------------

ARTIFACTS = ("ranked", "routed")


def _operations_process(
    process_id: str,
    operations: list[dict[str, Any]],
    *,
    context_policy: str = "public",
    actors: Any = None,
    outputs: tuple[str, ...] = ("ranked",),
    state_effects: list[dict[str, Any]] | None = None,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": process_id,
        "trigger": {"phase": 1, "repeat": True},
        "context_policy": context_policy,
        "executor": {
            "mode": "operations",
            "parameters": parameters if parameters is not None else {"operations": operations},
        },
        "outputs": [
            {"artifact_type": artifact, "schema_ref": f"{artifact}-schema"} for artifact in outputs
        ],
    }
    if actors is not None:
        process["actors"] = copy.deepcopy(actors)
    if state_effects is not None:
        process["state_effects"] = copy.deepcopy(state_effects)
    return process


def _rank(source: str, **changes: Any) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "id": "top",
        "op": "rank",
        "from": source,
        "order_by": [{"field": "score", "direction": "desc"}],
        "k": 3,
        "writes": [{"output": "ranked"}],
    }
    operation.update(copy.deepcopy(changes))
    return operation


def _write_package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    states: list[dict[str, Any]],
    visibility: list[dict[str, Any]],
) -> Path:
    source = root / "pkg"
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": "operations-deferral-study"}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "operations deferral study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": states,
            "artifacts": [{"id": artifact} for artifact in ARTIFACTS],
            "visibility": visibility,
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 1}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": processes},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    (source / "schemas").mkdir()
    for artifact in ARTIFACTS:
        (source / "schemas" / f"{artifact}-schema.yaml").write_text("type: array\n")
    return source


def _operations_issues(source: Path) -> list[dict[str, Any]]:
    from genesis.compiler import _validate_operations_processes

    loaded = StudyCompiler(source)._load()
    return [dict(issue) for issue in _validate_operations_processes(loaded)]


# --- criterion 1: the package whose domain declares no states and no visibility -----

# Each case: (process, the one issue it must produce, as at 8eb6cce).
DOMAIN_CASES: dict[str, tuple[dict[str, Any], tuple[str, str, str]]] = {
    "read-from": (
        _operations_process("read-from", [_rank("events")]),
        (
            READ_NOT_ALLOWED,
            f"{_p('read-from')}.operations.0.from",
            "reads 'events', which the process context policy does not admit",
        ),
    ),
    "read-where": (
        _operations_process(
            "read-where",
            [_rank("actor.ids", where={"path": "events.kind", "op": "eq", "value": "post"})],
        ),
        (
            READ_NOT_ALLOWED,
            f"{_p('read-where')}.operations.0.where",
            "reads 'events.kind', which the process context policy does not admit",
        ),
    ),
    "read-relation": (
        _operations_process(
            "read-relation",
            [
                {
                    "id": "picked",
                    "op": "route",
                    "from": "actor.ids",
                    "item_key": "id",
                    "relation": {"from": "events", "keyed_by": "item"},
                    "writes": [{"output": "routed"}],
                }
            ],
            actors=["u1"],
            outputs=("routed",),
        ),
        (
            READ_NOT_ALLOWED,
            f"{_p('read-relation')}.operations.0.relation.from",
            "reads 'events', which the process context policy does not admit",
        ),
    ),
    "state-source": (
        _operations_process("state-source", [_rank("state.posts")]),
        (
            SOURCE_UNKNOWN,
            f"{_p('state-source')}.operations.0.from",
            "'state.posts' names no declared state, process input or context path",
        ),
    ),
    "bare-source": (
        _operations_process("bare-source", [_rank("posts")]),
        (
            SOURCE_UNKNOWN,
            f"{_p('bare-source')}.operations.0.from",
            "'posts' names no declared state, process input or context path",
        ),
    ),
    "state-write": (
        _operations_process(
            "state-write",
            [_rank("actor.ids", writes=[{"state": "posts", "op": "set"}])],
            state_effects=[{"field": "posts", "op": "set"}],
        ),
        (
            WRITE_UNDECLARED,
            f"{_p('state-write')}.operations.0.writes.0",
            "undeclared state write to 'posts' with op 'set'",
        ),
    ),
}


def _empty_domain_package(root: Path) -> Path:
    processes = [process for process, _ in DOMAIN_CASES.values()]
    return _write_package(root, processes, states=[], visibility=[])


# A fanned-out process replacing a whole json state the domain declares.
WHOLE_WRITE_PROCESS = _operations_process(
    "whole-write",
    [_rank("actor.ids", writes=[{"state": "blob", "op": "set"}])],
    actors=["u1", "u2"],
    state_effects=[{"field": "blob", "op": "set"}],
)
WHOLE_WRITE_ISSUE = (
    WHOLE_WRITE_CONFLICT,
    f"{_p('whole-write')}.operations.0.writes.0",
    "whole 'set' of json state 'blob' in a fanned-out process conflicts with sibling writes",
)


def _whole_write_package(root: Path) -> Path:
    return _write_package(
        root,
        [WHOLE_WRITE_PROCESS],
        states=[{"id": "blob", "value_type": "json", "initial": {}}],
        visibility=[],
    )


def _matching(issues: list[dict[str, Any]], expected: tuple[str, str, str]) -> list[dict[str, Any]]:
    code, path, message = expected
    found = [
        issue
        for issue in issues
        if issue["code"] == code and issue["path"] == path and issue["message"] == message
    ]
    assert found, (expected, issues)
    return found


@pytest.mark.parametrize("case", sorted(DOMAIN_CASES))
def test_a_domain_caused_error_carries_the_domain_stage(tmp_path: Path, case: str) -> None:
    issues = _operations_issues(_empty_domain_package(tmp_path))
    for issue in _matching(issues, DOMAIN_CASES[case][1]):
        assert issue["severity"] == "error", issue
        assert issue["dependency_section"] == "domain", issue


def test_a_whole_write_conflict_carries_the_domain_stage(tmp_path: Path) -> None:
    issues = _operations_issues(_whole_write_package(tmp_path))
    for issue in _matching(issues, WHOLE_WRITE_ISSUE):
        assert issue["severity"] == "error", issue
        assert issue["dependency_section"] == "domain", issue


def test_every_operations_error_of_the_empty_domain_package_carries_the_domain_stage(
    tmp_path: Path,
) -> None:
    """The package's only operations errors are the domain-caused ones."""
    issues = _operations_issues(_empty_domain_package(tmp_path))
    assert issues
    assert {issue["dependency_section"] for issue in issues} == {"domain"}, issues


# --- criterion 2: every other operations error stays openness ------------------------

OPENNESS_STATES = [{"id": "posts", "value_type": "array", "initial": []}]
OPENNESS_VISIBILITY = [{"id": "ctx", "allow": ["state.posts"]}]


def _ctx(process_id: str, operations: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return _operations_process(process_id, operations, context_policy="ctx", **extra)


# Each case: (process, code, path). The domain declares every state and read used.
OPENNESS_CASES: dict[str, tuple[dict[str, Any], str, str]] = {
    "input-source": (
        _ctx("input-source", [_rank("inputs.strategy")]),
        SOURCE_UNKNOWN,
        f"{_p('input-source')}.operations.0.from",
    ),
    "undeclared-output": (
        _ctx("undeclared-output", [_rank("state.posts", writes=[{"output": "routed"}])]),
        WRITE_UNDECLARED,
        f"{_p('undeclared-output')}.operations.0.writes.0",
    ),
    "unmatched-state-effect": (
        _ctx(
            "unmatched-state-effect",
            [_rank("state.posts", writes=[{"state": "posts", "op": "set"}])],
        ),
        WRITE_UNDECLARED,
        f"{_p('unmatched-state-effect')}.operations.0.writes.0",
    ),
    "unknown-op": (
        _ctx("unknown-op", [_rank("state.posts", op="sort")]),
        "OPERATION_UNKNOWN",
        f"{_p('unknown-op')}.operations.0",
    ),
    "parameters-invalid": (
        _ctx(
            "parameters-invalid",
            [],
            parameters={"operations": [_rank("state.posts")], "extra": 1},
        ),
        "OPERATION_PARAMETERS_INVALID",
        f"{_p('parameters-invalid')}.extra",
    ),
    "result-unknown": (
        _ctx("result-unknown", [_rank("result:nothing")]),
        "OPERATION_RESULT_UNKNOWN",
        f"{_p('result-unknown')}.operations.0.from",
    ),
    "predicate-invalid": (
        _ctx("predicate-invalid", [_rank("state.posts", where={"bogus": 1})]),
        "OPERATION_PREDICATE_INVALID",
        f"{_p('predicate-invalid')}.operations.0.where",
    ),
    "order-invalid": (
        _ctx("order-invalid", [_rank("state.posts", order_by=[])]),
        "OPERATION_ORDER_INVALID",
        f"{_p('order-invalid')}.operations.0.order_by",
    ),
    "limit-invalid": (
        _ctx("limit-invalid", [_rank("state.posts", k=0)]),
        "OPERATION_LIMIT_INVALID",
        f"{_p('limit-invalid')}.operations.0.k",
    ),
    "actor-required": (
        _ctx(
            "actor-required",
            [
                {
                    "id": "picked",
                    "op": "route",
                    "from": "state.posts",
                    "item_key": "id",
                    "relation": {"from": "state.posts", "keyed_by": "item"},
                    "writes": [{"output": "routed"}],
                }
            ],
            outputs=("routed",),
        ),
        "OPERATION_ACTOR_REQUIRED",
        f"{_p('actor-required')}.operations.0",
    ),
    "relation-invalid": (
        _ctx(
            "relation-invalid",
            [
                {
                    "id": "picked",
                    "op": "route",
                    "from": "state.posts",
                    "item_key": "id",
                    "writes": [{"output": "routed"}],
                }
            ],
            actors=["u1"],
            outputs=("routed",),
        ),
        "OPERATION_RELATION_INVALID",
        f"{_p('relation-invalid')}.operations.0.relation",
    ),
    "aggregate-invalid": (
        _ctx(
            "aggregate-invalid",
            [
                {
                    "id": "totals",
                    "op": "aggregate",
                    "from": "state.posts",
                    "group_by": "label",
                    "aggregates": [],
                    "writes": [{"output": "ranked"}],
                }
            ],
        ),
        "OPERATION_AGGREGATE_INVALID",
        f"{_p('aggregate-invalid')}.operations.0.aggregates",
    ),
}


@pytest.mark.parametrize("case", sorted(OPENNESS_CASES))
def test_an_openness_owned_error_stays_openness(tmp_path: Path, case: str) -> None:
    process, code, path = OPENNESS_CASES[case]
    source = _write_package(
        tmp_path, [process], states=OPENNESS_STATES, visibility=OPENNESS_VISIBILITY
    )
    issues = _operations_issues(source)
    found = [issue for issue in issues if issue["code"] == code and issue["path"] == path]
    assert found, (code, path, issues)
    for issue in found:
        assert issue["severity"] == "error", issue
        assert issue["dependency_section"] == "openness", issue


# --- criterion 3: deferred at openness and theory, refused at domain -----------------


def _workflow() -> Any:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    registry = WorkflowRegistry(ROOT / "workflows", checklist_ids=known_checklist_ids())
    return registry.get("three-layer-study")


def _criterion_one_issues(root: Path) -> list[dict[str, Any]]:
    issues = _operations_issues(_empty_domain_package(root / "empty"))
    issues.extend(_operations_issues(_whole_write_package(root / "whole")))
    expected = [expected for _, expected in DOMAIN_CASES.values()] + [WHOLE_WRITE_ISSUE]
    for item in expected:
        _matching(issues, item)
    return issues


@pytest.mark.parametrize("stage_id", ["openness", "theory"])
def test_the_domain_caused_errors_are_deferred_before_the_domain_stage(
    tmp_path: Path, stage_id: str
) -> None:
    from genesis.elicitation import stage_scoped_issues

    workflow = _workflow()
    issues = _criterion_one_issues(tmp_path)
    errors, warnings = stage_scoped_issues(
        issues, workflow=workflow, stage=workflow.stage(stage_id)
    )
    assert errors == [], errors
    for issue in issues:
        deferred = [
            warning
            for warning in warnings
            if warning["code"] == issue["code"]
            and warning["path"] == issue["path"]
            and warning["message"] == f"{issue['message']} {DEFERRED}"
        ]
        assert deferred, (issue, warnings)
        assert all(warning["severity"] == "warning" for warning in deferred)


def test_the_domain_stage_still_refuses_the_domain_caused_errors(tmp_path: Path) -> None:
    from genesis.elicitation import stage_scoped_issues

    workflow = _workflow()
    issues = _criterion_one_issues(tmp_path)
    errors, warnings = stage_scoped_issues(
        issues, workflow=workflow, stage=workflow.stage("domain")
    )
    described = sorted((error["code"], error["path"], error["message"]) for error in errors)
    assert described == sorted((i["code"], i["path"], i["message"]) for i in issues)
    assert all(error["severity"] == "error" for error in errors)
    assert not [
        warning for warning in warnings if str(warning.get("code", "")).startswith("OPERATION_")
    ]


@pytest.mark.parametrize("case", sorted(OPENNESS_CASES))
def test_an_openness_owned_error_is_not_deferred_at_openness(tmp_path: Path, case: str) -> None:
    from genesis.elicitation import stage_scoped_issues

    process, code, path = OPENNESS_CASES[case]
    source = _write_package(
        tmp_path, [process], states=OPENNESS_STATES, visibility=OPENNESS_VISIBILITY
    )
    workflow = _workflow()
    errors, _ = stage_scoped_issues(
        _operations_issues(source), workflow=workflow, stage=workflow.stage("openness")
    )
    assert [error for error in errors if error["code"] == code and error["path"] == path]


def _compile_refusal(source: Path, out: Path) -> list[Any]:
    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(source).compile(out)
    return list(raised.value.issues)


def test_compile_still_refuses_the_empty_domain_package_with_the_same_codes(
    tmp_path: Path,
) -> None:
    refused = _compile_refusal(_empty_domain_package(tmp_path / "empty"), tmp_path / "out-1")
    described = {(issue.code, issue.json_pointer, issue.message) for issue in refused}
    for _, expected in DOMAIN_CASES.values():
        assert expected in described, (expected, sorted(described))
    assert not (tmp_path / "out-1").exists()

    refused = _compile_refusal(_whole_write_package(tmp_path / "whole"), tmp_path / "out-2")
    described = {(issue.code, issue.json_pointer, issue.message) for issue in refused}
    assert WHOLE_WRITE_ISSUE in described, sorted(described)
    assert not (tmp_path / "out-2").exists()


# --- criteria 4 and 5: the scripted guided session at openness -----------------------


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The scripted service of ``tests/test_guided_scope_stated.py``; no provider call."""
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", GUIDED._ScriptedProvider)
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": "stage-study", "title": "Start", "description": "draft"})
    try:
        yield genesis
    finally:
        genesis.close()


GUIDED_PROCESS_ID = "rank-posts"


def _rank_executor(op: str = "rank") -> dict[str, Any]:
    artifact = GUIDED.OUTPUT["artifact_type"]
    return {
        "mode": "operations",
        "parameters": {
            "operations": [
                {
                    "id": "top",
                    "op": op,
                    "from": "state.posts",
                    "order_by": [{"field": "score", "direction": "desc"}],
                    "k": 3,
                    "writes": [{"output": artifact}],
                }
            ]
        },
    }


def _guided_draft(service: GenesisService, op: str = "rank") -> str:
    sid = GUIDED._at_openness_with_draft(service)
    process = GUIDED._process(GUIDED_PROCESS_ID, _rank_executor(op), outputs=True)
    assert process["context_policy"] == "public"
    GUIDED._set_processes(service, sid, [process])
    return sid


def _operation_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in entries if str(entry.get("code", "")).startswith("OPERATION_")]


def test_a_guided_rank_over_undeclared_state_is_approved_at_openness(
    service: GenesisService,
) -> None:
    sid = _guided_draft(service)
    validation = service.preview_elicitation_stage(sid)["pending_preview"]["validation"]

    assert _operation_entries(validation["errors"]) == [], validation["errors"]
    deferred = _operation_entries(validation["warnings"])
    assert deferred, validation["warnings"]
    assert any(warning["code"] == SOURCE_UNKNOWN for warning in deferred), deferred
    for warning in deferred:
        assert warning["message"].endswith(DEFERRED), warning
        assert GUIDED_PROCESS_ID in warning["path"], warning

    approved = service.approve_elicitation_stage(sid, approved_by="researcher")
    assert approved["stages"]["openness"]["status"] == "approved"
    assert approved["current_stage"] == "theory"


def test_a_guided_unknown_operation_is_refused_at_openness(service: GenesisService) -> None:
    sid = _guided_draft(service, op="sort")
    validation = service.preview_elicitation_stage(sid)["pending_preview"]["validation"]

    errors = _operation_entries(validation["errors"])
    assert [error["code"] for error in errors] == ["OPERATION_UNKNOWN"], errors
    assert not errors[0]["message"].endswith(DEFERRED)
    # The state the domain does not yet declare is deferred beside it.
    assert [warning["code"] for warning in _operation_entries(validation["warnings"])] == [
        SOURCE_UNKNOWN
    ]

    with pytest.raises(ValueError) as raised:
        service.approve_elicitation_stage(sid, approved_by="researcher")
    assert "unsupported operation 'sort'" in str(raised.value)
    assert service.get_elicitation(sid)["stages"]["openness"]["status"] != "approved"


def test_a_guided_unknown_operation_is_still_refused_at_openness(
    service: GenesisService,
) -> None:
    """The openness-owned error refuses approval, before and after the change."""
    sid = _guided_draft(service, op="sort")
    errors = _operation_entries(
        service.preview_elicitation_stage(sid)["pending_preview"]["validation"]["errors"]
    )
    assert "OPERATION_UNKNOWN" in [error["code"] for error in errors], errors
    with pytest.raises(ValueError):
        service.approve_elicitation_stage(sid, approved_by="researcher")
    assert service.get_elicitation(sid)["stages"]["openness"]["status"] != "approved"


# --- criterion 8: the README sentence -----------------------------------------------


def _guided_openness_refusal_paragraph() -> str:
    readme = (ROOT / "README.md").read_text()
    part_two = readme.split("# Part 2", 1)[1]
    # The paragraph is one indented line under step 3 of the guided steps.
    found = [
        line.strip()
        for line in part_two.splitlines()
        if line.strip().startswith("At the openness stage, approval also refuses")
    ]
    assert len(found) == 1, "the guided openness refusal paragraph of Part 2 is missing"
    return found[0]


def test_the_readme_says_domain_caused_operations_errors_are_deferred() -> None:
    paragraph = _guided_openness_refusal_paragraph()
    sentences = re.split(r"(?<=\.)\s+(?=[A-Z`])", paragraph)
    matching = [
        sentence
        for sentence in sentences
        if "operations" in sentence
        and "defer" in sentence.lower()
        and "domain stage" in sentence
        and "state" in sentence
        and "visibility" in sentence
        and "refuse" in sentence.lower()
    ]
    assert len(matching) == 1, sentences
