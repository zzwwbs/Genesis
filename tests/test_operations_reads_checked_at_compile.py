"""A ``mode: operations`` process's reads and actor shape are checked at compile (Issue #411).

The second part of the planned slice ``operations-checked-at-compile``: the
design note ``docs/plans/2026-12-15-core-operations-design.md`` (T3, T6, T7)
says the compiler refuses an operations process that reads a source it does not
declare (``OPERATION_SOURCE_UNKNOWN``), reads a path its context policy does not
admit (``OPERATION_READ_NOT_ALLOWED``), routes or writes a keyed entry without
one actor per invocation (``OPERATION_ACTOR_REQUIRED``), replaces a whole map
from a fanned-out process (``OPERATION_WHOLE_WRITE_CONFLICT``), or points a
route at a list relation without its ``list_field`` (``OPERATION_RELATION_INVALID``).
``P`` stands for ``openness.processes.<process id>.executor.parameters``.

The entry point is the one the Issue names: ``StudyCompiler(source).compile(out)``,
read through the raised ``ValidationIssue.issues``. The package helpers are the
ones of ``tests/test_operations_checked_at_compile.py``, loaded by path; this
file adds a process builder that varies the actors, inputs and context policy.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from genesis.compiler import StudyCompiler, ValidationIssue

ROOT = Path(__file__).resolve().parents[1]

SOURCE_UNKNOWN = "OPERATION_SOURCE_UNKNOWN"
READ_NOT_ALLOWED = "OPERATION_READ_NOT_ALLOWED"
ACTOR_REQUIRED = "OPERATION_ACTOR_REQUIRED"
WHOLE_WRITE_CONFLICT = "OPERATION_WHOLE_WRITE_CONFLICT"
RELATION_INVALID = "OPERATION_RELATION_INVALID"
RESULT_UNKNOWN = "OPERATION_RESULT_UNKNOWN"
LIMIT_INVALID = "OPERATION_LIMIT_INVALID"
STATE_EFFECT_INVALID = "STATE_EFFECT_INVALID"


def _load(name: str) -> ModuleType:
    """A sibling test module, loaded by path (``tests`` is no package)."""
    path = ROOT / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_reads_checks_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIRST_PART = _load("test_operations_checked_at_compile")

DROP = FIRST_PART.DROP
Compiled = FIRST_PART.Compiled
T2_OPERATIONS = FIRST_PART.T2_OPERATIONS
T2_OUTPUTS = FIRST_PART.T2_OUTPUTS
T2_EFFECTS = FIRST_PART.T2_EFFECTS
ALLOW: list[str] = list(FIRST_PART.ALLOW)
_route = FIRST_PART._route
_aggregate = FIRST_PART._aggregate
_rank = FIRST_PART._rank

PROCESS_ID = FIRST_PART.PROCESS_ID
P = FIRST_PART.P
OPS = FIRST_PART.OPS
POLICY = "selection-context"

# The states of the first part's package, and a json state for the whole-write rule.
STATES: list[dict[str, Any]] = [
    *FIRST_PART.STATES,
    {"id": "blob", "value_type": "json", "initial": {}},
]
FACTOR_F = [{"id": "f", "levels": ["high", "low"]}]

NO_ACTORS: Any = object()
SELECTOR = {"source": "records", "id_field": "id"}
ACTOR_LIST = ["u1", "u2"]
NOT_FANNED = {"source": "records", "id_field": "id", "fan_out": False}
PER_SELECTOR = {"source": "records", "id_field": "id", "per": {"source": "log.${actor}"}}


def _process(
    operations: list[dict[str, Any]],
    *,
    actors: Any = SELECTOR,
    outputs: tuple[str, ...] = T2_OUTPUTS,
    state_effects: tuple[dict[str, Any], ...] = T2_EFFECTS,
    inputs: list[str] | None = None,
    context_policy: str = POLICY,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": PROCESS_ID,
        "trigger": {"phase": 1, "repeat": True},
        "context_policy": context_policy,
        "executor": {"mode": "operations", "parameters": {"operations": operations}},
        "outputs": [
            {"artifact_type": artifact, "schema_ref": f"{artifact}-schema"} for artifact in outputs
        ],
        "state_effects": [dict(effect) for effect in state_effects],
    }
    if actors is not NO_ACTORS:
        process["actors"] = copy.deepcopy(actors)
    if inputs is not None:
        process["inputs"] = list(inputs)
    return process


# A rule process that produces every artifact an operations process takes as input,
# so that the compiler does not refuse the input as unproduced.
PRODUCER: dict[str, Any] = {
    "id": "produce",
    "trigger": {"phase": 0, "repeat": True},
    "context_policy": POLICY,
    "executor": {
        "mode": "rule",
        "parameters": {"rules": [], "default": {"outputs": {"selected-records": []}}},
    },
    "outputs": [{"artifact_type": "selected-records", "schema_ref": "selected-records-schema"}],
}


def _compile(
    tmp_path: Path,
    operations: list[dict[str, Any]],
    *,
    allow: list[str] | None = None,
    factors: list[dict[str, Any]] | None = None,
    **process: Any,
) -> Any:
    producer = [PRODUCER] if process.get("inputs") else []
    return Compiled(
        tmp_path,
        [*producer, _process(operations, **process)],
        allow=list(allow if allow is not None else ALLOW),
        factors=factors,
        states=STATES,
    )


def _operation_codes(compiled: Any) -> list[str]:
    return [code for code in compiled.codes() if code.startswith("OPERATION_")]


def _compiles(compiled: Any) -> Any:
    assert compiled.build is not None, compiled.described()
    assert compiled.build.build_hash
    assert _operation_codes(compiled) == [], compiled.described()
    return compiled


def _at(compiled: Any, code: str, path: str) -> list[Any]:
    return [issue for issue in compiled.with_code(code) if issue.json_pointer == path]


def _refused(compiled: Any, code: str, path: str) -> list[Any]:
    """``compiled`` was refused with ``code`` at exactly ``path``; nothing was built."""
    assert compiled.build is None, f"compiled, but {code} at {path} was expected"
    assert not compiled.out.exists(), "a refused compile wrote a build directory"
    found = _at(compiled, code, path)
    assert found, (code, path, compiled.described())
    for issue in found:
        assert issue.severity == "error", issue
        assert issue.source_file == "openness.yaml", issue
    return found


def _without(compiled: Any, code: str) -> None:
    assert code not in compiled.codes(), compiled.described()


# A whole-round aggregate whose only write is its output: no actor rule applies.
def _summary(**changes: Any) -> dict[str, Any]:
    return _aggregate(writes=[{"output": "summary"}], **changes)


SUMMARY_ONLY: dict[str, Any] = {"outputs": ("summary",), "state_effects": ()}


# === criterion 1: a valid package compiles =========================================


def test_the_t2_worked_example_compiles_with_no_operation_code(tmp_path: Path) -> None:
    compiled = _compiles(_compile(tmp_path, T2_OPERATIONS))
    assert compiled.issues == []


def test_a_route_reading_bare_states_admitted_bare_compiles(tmp_path: Path) -> None:
    operations = [_route(from_="records", relation_from="links")]
    _compiles(
        _compile(
            tmp_path,
            operations,
            allow=["records", "links"],
            outputs=("selected-records",),
            state_effects=(),
        )
    )


def test_an_aggregate_reading_an_input_artifact_compiles(tmp_path: Path) -> None:
    operations = [_summary(from_="artifacts.selected-records")]
    _compiles(
        _compile(
            tmp_path, operations, allow=["inputs"], inputs=["selected-records"], **SUMMARY_ONLY
        )
    )


def test_a_state_source_under_a_policy_admitting_state_compiles(tmp_path: Path) -> None:
    _compiles(
        _compile(tmp_path, [_summary(from_="state.records")], allow=["state"], **SUMMARY_ONLY)
    )


# === criterion 2: OPERATION_SOURCE_UNKNOWN =========================================

# (operations, extra process/package arguments, the path of the unknown source)
UNKNOWN_SOURCES: dict[str, tuple[list[dict[str, Any]], dict[str, Any], str]] = {
    "state-missing": ([_summary(from_="state.missing")], {}, f"{OPS}.0.from"),
    "bare-missing": ([_summary(from_="missing")], {}, f"{OPS}.0.from"),
    "artifact-not-an-input": (
        [_summary(from_="artifacts.other-records")],
        {"inputs": ["selected-records"], "allow": [*ALLOW, "inputs"]},
        f"{OPS}.0.from",
    ),
    "relation-state-missing": (
        [_route(relation_from="state.missing", writes=[{"output": "summary"}])],
        {},
        f"{OPS}.0.relation.from",
    ),
    "inputs-without-inputs": ([_summary(from_="inputs")], {}, f"{OPS}.0.from"),
    "undeclared-factor": (
        [_summary(from_="condition.factors.g")],
        {"factors": FACTOR_F, "allow": [*ALLOW, "condition.factors.f"]},
        f"{OPS}.0.from",
    ),
}


@pytest.mark.parametrize(
    ("operations", "extra", "path"), list(UNKNOWN_SOURCES.values()), ids=list(UNKNOWN_SOURCES)
)
def test_an_unknown_source_is_refused(
    tmp_path: Path, operations: list[dict[str, Any]], extra: dict[str, Any], path: str
) -> None:
    compiled = _compile(tmp_path, operations, **{**SUMMARY_ONLY, **extra})
    _refused(compiled, SOURCE_UNKNOWN, path)
    # The policy admits none of these, but an unknown source is reported once.
    assert _at(compiled, READ_NOT_ALLOWED, path) == [], compiled.described()


@pytest.mark.parametrize(
    "operations",
    [
        [_summary(id="early", from_="result:nowhere")],
        [_route(relation_from="result:nowhere", writes=[{"output": "summary"}])],
    ],
    ids=["from", "relation-from"],
)
def test_a_result_source_is_never_an_unknown_source(
    tmp_path: Path, operations: list[dict[str, Any]]
) -> None:
    compiled = _compile(tmp_path, operations, **SUMMARY_ONLY)
    assert compiled.with_code(RESULT_UNKNOWN), compiled.described()
    _without(compiled, SOURCE_UNKNOWN)


def test_a_known_result_source_gets_no_source_or_read_code(tmp_path: Path) -> None:
    operations = [
        _aggregate(id="first", writes=DROP),
        _rank(from_="result:first", writes=[{"output": "summary"}]),
    ]
    compiled = _compiles(_compile(tmp_path, operations, **SUMMARY_ONLY))
    _without(compiled, SOURCE_UNKNOWN)
    _without(compiled, READ_NOT_ALLOWED)


# === criterion 3: OPERATION_READ_NOT_ALLOWED for a source ==========================

# (operations, the refused arguments, the arguments with the missing entry, the path)
UNADMITTED_SOURCES: dict[str, tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], str]] = {
    "namespaced-under-bare-policy": (
        [_summary(from_="state.records")],
        {"allow": ["records"]},
        {"allow": ["records", "state.records"]},
        f"{OPS}.0.from",
    ),
    "bare-under-namespaced-policy": (
        [_summary(from_="records")],
        {"allow": ["state.records"]},
        {"allow": ["state.records", "records"]},
        f"{OPS}.0.from",
    ),
    "relation-not-admitted": (
        [_route(writes=[{"output": "summary"}])],
        {"allow": ["state.records"]},
        {"allow": ["state.records", "state.links"]},
        f"{OPS}.0.relation.from",
    ),
    "artifact-without-inputs-entry": (
        [_summary(from_="artifacts.selected-records")],
        {"allow": ["state.records"], "inputs": ["selected-records"]},
        {"allow": ["state.records", "inputs"], "inputs": ["selected-records"]},
        f"{OPS}.0.from",
    ),
    "unknown-policy": (
        [_summary(from_="state.records")],
        {"context_policy": "nowhere"},
        {"context_policy": POLICY},
        f"{OPS}.0.from",
    ),
}


@pytest.mark.parametrize(
    ("operations", "refused", "admitted", "path"),
    list(UNADMITTED_SOURCES.values()),
    ids=list(UNADMITTED_SOURCES),
)
def test_a_source_the_policy_does_not_admit_is_refused(
    tmp_path: Path,
    operations: list[dict[str, Any]],
    refused: dict[str, Any],
    admitted: dict[str, Any],
    path: str,
) -> None:
    compiled = _compile(tmp_path, operations, **{**SUMMARY_ONLY, **refused})
    _refused(compiled, READ_NOT_ALLOWED, path)
    _without(compiled, SOURCE_UNKNOWN)


@pytest.mark.parametrize(
    ("operations", "refused", "admitted", "path"),
    list(UNADMITTED_SOURCES.values()),
    ids=list(UNADMITTED_SOURCES),
)
def test_the_same_source_with_its_entry_added_compiles(
    tmp_path: Path,
    operations: list[dict[str, Any]],
    refused: dict[str, Any],
    admitted: dict[str, Any],
    path: str,
) -> None:
    _compiles(_compile(tmp_path, operations, **{**SUMMARY_ONLY, **admitted}))


def test_an_artifact_source_is_admitted_by_an_entry_beneath_inputs(tmp_path: Path) -> None:
    operations = [_summary(from_="artifacts.selected-records")]
    _compiles(
        _compile(
            tmp_path,
            operations,
            allow=["inputs.selected-records"],
            inputs=["selected-records"],
            **SUMMARY_ONLY,
        )
    )


# === criterion 4: OPERATION_READ_NOT_ALLOWED for a where ===========================

F_HIGH = {"path": "condition.factors.f", "op": "eq", "value": "high"}
LABEL_A = {"path": "record.label", "op": "eq", "value": "a"}
FACTOR_WHERES: dict[str, Any] = {
    "plain": F_HIGH,
    "in-all": {"all": [LABEL_A, F_HIGH]},
    "in-any": {"any": [LABEL_A, F_HIGH]},
    "in-not": {"not": F_HIGH},
}
BUILDERS = {"aggregate": _aggregate, "rank": _rank}


def _where_operations(kind: str, where: Any) -> list[dict[str, Any]]:
    return [BUILDERS[kind](where=where, writes=[{"output": "summary"}])]


@pytest.mark.parametrize("where", list(FACTOR_WHERES.values()), ids=list(FACTOR_WHERES))
@pytest.mark.parametrize("kind", list(BUILDERS))
def test_a_where_reading_an_unadmitted_factor_is_refused(
    tmp_path: Path, kind: str, where: Any
) -> None:
    compiled = _compile(tmp_path, _where_operations(kind, where), factors=FACTOR_F, **SUMMARY_ONLY)
    _refused(compiled, READ_NOT_ALLOWED, f"{OPS}.0.where")
    _without(compiled, SOURCE_UNKNOWN)


@pytest.mark.parametrize("entry", ["condition.factors.f", "condition.factors", "condition"])
@pytest.mark.parametrize("where", list(FACTOR_WHERES.values()), ids=list(FACTOR_WHERES))
@pytest.mark.parametrize("kind", list(BUILDERS))
def test_a_where_reading_an_admitted_factor_compiles(
    tmp_path: Path, kind: str, where: Any, entry: str
) -> None:
    compiled = _compile(
        tmp_path,
        _where_operations(kind, where),
        factors=FACTOR_F,
        allow=[*ALLOW, entry],
        **SUMMARY_ONLY,
    )
    _without(compiled, READ_NOT_ALLOWED)
    _compiles(compiled)


@pytest.mark.parametrize(
    "where",
    [
        LABEL_A,
        {"path": "protocol.phase", "op": "gte", "value": 1},
        {"path": "actor.ids", "op": "truthy"},
        {"all": [LABEL_A, {"path": "protocol.phase", "op": "gte", "value": 1}]},
        {"not": {"path": "actor.ids", "op": "truthy"}},
    ],
    ids=["record", "protocol-phase", "actor-ids", "all", "not"],
)
@pytest.mark.parametrize("kind", list(BUILDERS))
def test_a_where_reading_record_phase_or_actor_paths_needs_no_entry(
    tmp_path: Path, kind: str, where: Any
) -> None:
    compiled = _compile(tmp_path, _where_operations(kind, where), **SUMMARY_ONLY)
    _without(compiled, READ_NOT_ALLOWED)


# === criterion 5: record fields are not policy reads ===============================


def test_record_fields_are_not_policy_reads(tmp_path: Path) -> None:
    """Every record field is spelt like a namespace root the policy does not admit."""
    operations = [
        _route(
            id="first",
            item_key="condition",
            select=["events.x", "feedback"],
            relation={
                "from": "state.edges",
                "keyed_by": "item",
                "id_field": "exchanges",
                "list_field": "inputs",
            },
            writes=DROP,
        ),
        _aggregate(
            id="second",
            from_="result:first",
            group_by="events",
            aggregates=[{"name": "total", "op": "sum", "field": "feedback"}],
            writes=DROP,
        ),
        _rank(
            from_="result:second",
            order_by=[{"field": "condition", "direction": "desc"}],
            writes=[{"output": "summary"}],
        ),
    ]
    compiled = _compile(
        tmp_path, operations, allow=["state.records", "state.edges"], **SUMMARY_ONLY
    )
    _without(compiled, READ_NOT_ALLOWED)
    _compiles(compiled)


# === criterion 6: OPERATION_ACTOR_REQUIRED =========================================

NOT_ONE_ACTOR: dict[str, Any] = {
    "no-actors": NO_ACTORS,
    "fan-out-false": NOT_FANNED,
    "per-selector": PER_SELECTOR,
}
ONE_ACTOR: dict[str, Any] = {"actor-list": ACTOR_LIST, "selector": SELECTOR}
KEYED_WRITES = {
    "put": (
        {"state": "chosen", "op": "put", "key": "actor"},
        {"field": "chosen", "op": "put", "key": "actor"},
    ),
    "append": (
        {"state": "log", "op": "append", "key": "actor"},
        {"field": "log", "op": "append", "key": "actor"},
    ),
}


def _route_only(keyed_by: str) -> list[dict[str, Any]]:
    return [_route(relation_keyed_by=keyed_by, writes=[{"output": "summary"}])]


@pytest.mark.parametrize("actors", list(NOT_ONE_ACTOR.values()), ids=list(NOT_ONE_ACTOR))
@pytest.mark.parametrize("keyed_by", ["item", "actor"])
def test_a_route_without_one_actor_per_invocation_is_refused(
    tmp_path: Path, keyed_by: str, actors: Any
) -> None:
    compiled = _compile(tmp_path, _route_only(keyed_by), actors=actors, **SUMMARY_ONLY)
    _refused(compiled, ACTOR_REQUIRED, f"{OPS}.0")


@pytest.mark.parametrize("actors", list(ONE_ACTOR.values()), ids=list(ONE_ACTOR))
@pytest.mark.parametrize("keyed_by", ["item", "actor"])
def test_a_route_with_one_actor_per_invocation_compiles(
    tmp_path: Path, keyed_by: str, actors: Any
) -> None:
    compiled = _compile(tmp_path, _route_only(keyed_by), actors=actors, **SUMMARY_ONLY)
    _without(compiled, ACTOR_REQUIRED)
    _compiles(compiled)


@pytest.mark.parametrize("actors", list(NOT_ONE_ACTOR.values()), ids=list(NOT_ONE_ACTOR))
@pytest.mark.parametrize("write", list(KEYED_WRITES))
def test_a_keyed_write_without_one_actor_per_invocation_is_refused(
    tmp_path: Path, write: str, actors: Any
) -> None:
    state_write, effect = KEYED_WRITES[write]
    operations = [_aggregate(writes=[{"output": "summary"}, state_write])]
    compiled = _compile(
        tmp_path, operations, actors=actors, outputs=("summary",), state_effects=(effect,)
    )
    _refused(compiled, ACTOR_REQUIRED, f"{OPS}.0.writes.1")
    assert _at(compiled, ACTOR_REQUIRED, f"{OPS}.0") == [], compiled.described()


@pytest.mark.parametrize("actors", [NO_ACTORS, NOT_FANNED], ids=["no-actors", "fan-out-false"])
def test_a_keyed_write_keeps_state_effect_invalid_beside_actor_required(
    tmp_path: Path, actors: Any
) -> None:
    state_write, effect = KEYED_WRITES["put"]
    operations = [_aggregate(writes=[{"output": "summary"}, state_write])]
    compiled = _compile(
        tmp_path, operations, actors=actors, outputs=("summary",), state_effects=(effect,)
    )
    assert compiled.with_code(STATE_EFFECT_INVALID), compiled.described()
    _refused(compiled, ACTOR_REQUIRED, f"{OPS}.0.writes.1")


@pytest.mark.parametrize("actors", list(ONE_ACTOR.values()), ids=list(ONE_ACTOR))
@pytest.mark.parametrize("write", list(KEYED_WRITES))
def test_a_keyed_write_with_one_actor_per_invocation_compiles(
    tmp_path: Path, write: str, actors: Any
) -> None:
    state_write, effect = KEYED_WRITES[write]
    operations = [_aggregate(writes=[{"output": "summary"}, state_write])]
    compiled = _compile(
        tmp_path, operations, actors=actors, outputs=("summary",), state_effects=(effect,)
    )
    _without(compiled, ACTOR_REQUIRED)
    _compiles(compiled)


@pytest.mark.parametrize(
    "operations",
    [
        [_summary()],
        [_rank(writes=[{"output": "summary"}])],
        [_rank(writes=[{"output": "summary"}, {"state": "picked", "op": "set"}])],
    ],
    ids=["aggregate", "rank", "rank-whole-set"],
)
def test_an_operation_without_a_keyed_write_needs_no_actor(
    tmp_path: Path, operations: list[dict[str, Any]]
) -> None:
    compiled = _compile(
        tmp_path,
        operations,
        actors=NO_ACTORS,
        outputs=("summary",),
        state_effects=({"field": "picked", "op": "set"},),
    )
    _without(compiled, ACTOR_REQUIRED)
    _compiles(compiled)


# === criterion 7: OPERATION_WHOLE_WRITE_CONFLICT ===================================

FANNED_OUT: dict[str, Any] = {
    "actor-list": ACTOR_LIST,
    "selector": SELECTOR,
    "per-selector": PER_SELECTOR,
}
WHOLE_WRITES: dict[str, dict[str, Any]] = {
    "object-set": {"state": "chosen", "op": "set"},
    "object-default-op": {"state": "chosen"},
    "json-set": {"state": "blob", "op": "set"},
    "json-default-op": {"state": "blob"},
}


def _whole_write(tmp_path: Path, write: dict[str, Any], actors: Any) -> Any:
    operations = [_aggregate(writes=[{"output": "summary"}, write])]
    return _compile(
        tmp_path,
        operations,
        actors=actors,
        outputs=("summary",),
        state_effects=({"field": write["state"], "op": "set"},),
    )


@pytest.mark.parametrize("actors", list(FANNED_OUT.values()), ids=list(FANNED_OUT))
@pytest.mark.parametrize("write", list(WHOLE_WRITES.values()), ids=list(WHOLE_WRITES))
def test_a_whole_map_write_in_a_fanned_out_process_is_refused(
    tmp_path: Path, write: dict[str, Any], actors: Any
) -> None:
    _refused(_whole_write(tmp_path, write, actors), WHOLE_WRITE_CONFLICT, f"{OPS}.0.writes.1")


@pytest.mark.parametrize("actors", [NO_ACTORS, NOT_FANNED], ids=["no-actors", "fan-out-false"])
@pytest.mark.parametrize("write", list(WHOLE_WRITES.values()), ids=list(WHOLE_WRITES))
def test_a_whole_map_write_in_a_whole_round_process_is_not_a_conflict(
    tmp_path: Path, write: dict[str, Any], actors: Any
) -> None:
    _without(_whole_write(tmp_path, write, actors), WHOLE_WRITE_CONFLICT)


@pytest.mark.parametrize("actors", list(FANNED_OUT.values()), ids=list(FANNED_OUT))
@pytest.mark.parametrize("write", [{"state": "picked", "op": "set"}, {"state": "picked"}])
def test_a_whole_array_write_in_a_fanned_out_process_is_not_a_conflict(
    tmp_path: Path, write: dict[str, Any], actors: Any
) -> None:
    _without(_whole_write(tmp_path, write, actors), WHOLE_WRITE_CONFLICT)


@pytest.mark.parametrize("actors", list(FANNED_OUT.values()), ids=list(FANNED_OUT))
def test_a_per_actor_put_on_an_object_state_is_never_a_conflict(
    tmp_path: Path, actors: Any
) -> None:
    state_write, effect = KEYED_WRITES["put"]
    operations = [_aggregate(writes=[{"output": "summary"}, state_write])]
    compiled = _compile(
        tmp_path, operations, actors=actors, outputs=("summary",), state_effects=(effect,)
    )
    _without(compiled, WHOLE_WRITE_CONFLICT)


# === criterion 8: a list relation names its list ===================================


@pytest.mark.parametrize(
    ("relation_from", "allow"),
    [("state.edges", ALLOW), ("edges", [*ALLOW, "edges"])],
    ids=["namespaced", "bare"],
)
def test_a_list_relation_without_list_field_is_refused(
    tmp_path: Path, relation_from: str, allow: list[str]
) -> None:
    operations = [_route(relation={"from": relation_from, "keyed_by": "item", "id_field": "uid"})]
    compiled = _compile(
        tmp_path, operations, allow=allow, outputs=("selected-records",), state_effects=()
    )
    _refused(compiled, RELATION_INVALID, f"{OPS}.0.relation.list_field")


@pytest.mark.parametrize(
    ("relation_from", "allow"),
    [("state.edges", ALLOW), ("edges", [*ALLOW, "edges"])],
    ids=["namespaced", "bare"],
)
def test_a_list_relation_with_list_field_compiles(
    tmp_path: Path, relation_from: str, allow: list[str]
) -> None:
    relation = {
        "from": relation_from,
        "keyed_by": "item",
        "id_field": "uid",
        "list_field": "readers",
    }
    compiled = _compile(
        tmp_path,
        [_route(relation=relation)],
        allow=allow,
        outputs=("selected-records",),
        state_effects=(),
    )
    _compiles(compiled)


@pytest.mark.parametrize(
    ("operations", "extra"),
    [
        ([_route()], {}),
        (
            [_route(relation_from="artifacts.selected-records")],
            {"inputs": ["selected-records"], "allow": [*ALLOW, "inputs"]},
        ),
        (
            [
                _aggregate(id="first", writes=DROP),
                _route(relation_from="result:first"),
            ],
            {},
        ),
    ],
    ids=["object-state", "artifact", "result"],
)
def test_a_relation_that_is_not_a_list_state_needs_no_list_field(
    tmp_path: Path, operations: list[dict[str, Any]], extra: dict[str, Any]
) -> None:
    compiled = _compile(
        tmp_path, operations, outputs=("selected-records",), state_effects=(), **extra
    )
    path = f"{OPS}.{len(operations) - 1}.relation.list_field"
    assert _at(compiled, RELATION_INVALID, path) == [], compiled.described()


# === criterion 9: every problem, and no build ======================================


def test_every_new_problem_is_reported_in_one_compile(tmp_path: Path) -> None:
    """A per-selector process: a route there has no single actor, and it fans out."""
    operations = [
        _summary(id="unknown", from_="state.missing"),
        _summary(id="unadmitted", from_="records"),
        _route(
            id="routed",
            relation={"from": "state.edges", "keyed_by": "item", "id_field": "uid"},
            writes=[{"output": "summary"}],
        ),
        _aggregate(
            id="written",
            writes=[
                {"output": "summary"},
                {"state": "chosen", "op": "set"},
                {"state": "log", "op": "put", "key": "actor"},
            ],
        ),
        _rank(id="limited", k=0, writes=[{"output": "summary"}]),
    ]
    compiled = _compile(
        tmp_path,
        operations,
        actors=PER_SELECTOR,
        outputs=("summary",),
        state_effects=(
            {"field": "chosen", "op": "set"},
            {"field": "log", "op": "put", "key": "actor"},
        ),
    )
    _refused(compiled, SOURCE_UNKNOWN, f"{OPS}.0.from")
    _refused(compiled, READ_NOT_ALLOWED, f"{OPS}.1.from")
    _refused(compiled, ACTOR_REQUIRED, f"{OPS}.2")
    _refused(compiled, RELATION_INVALID, f"{OPS}.2.relation.list_field")
    _refused(compiled, WHOLE_WRITE_CONFLICT, f"{OPS}.3.writes.1")
    _refused(compiled, ACTOR_REQUIRED, f"{OPS}.3.writes.2")
    assert any(
        issue.json_pointer.startswith(f"{OPS}.4") for issue in compiled.with_code(LIMIT_INVALID)
    ), compiled.described()


def test_a_refused_compile_writes_no_build_and_returns_no_hash(tmp_path: Path) -> None:
    """The Issue's by-hand check: the T2 list with ``state.recrods`` and no actors."""
    operations = copy.deepcopy(T2_OPERATIONS)
    operations[0]["from"] = "state.recrods"
    source = FIRST_PART._write_package(
        tmp_path, [_process(operations, actors=NO_ACTORS)], allow=ALLOW, states=STATES
    )
    out = tmp_path / "build"
    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(source).compile(out)
    assert not out.exists()
    found = {(issue.code, issue.json_pointer) for issue in raised.value.issues}
    assert (SOURCE_UNKNOWN, f"{OPS}.0.from") in found, found
    assert (ACTOR_REQUIRED, f"{OPS}.0") in found, found
    assert (ACTOR_REQUIRED, f"{OPS}.0.writes.1") in found, found


# === criterion 10: only mode: operations is checked ================================


def _other_mode(process_id: str, executor: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "id": process_id,
        "executor": executor,
        "context_policy": POLICY,
        "trigger": {"phase": 1, "repeat": True},
        **extra,
    }


# `picked` is not admitted by ALLOW.
UNADMITTED_TRANSITION = _other_mode(
    "update",
    {
        "mode": "state-transition",
        "parameters": {"operations": [{"op": "set", "state": "picked", "value": []}]},
    },
    state_effects=[{"field": "picked", "op": "set"}],
)
RULE_EXECUTOR = {
    "mode": "rule",
    "parameters": {"rules": [], "default": {"outputs": {"summary": []}}},
}
SUMMARY_OUTPUT = [{"artifact_type": "summary", "schema_ref": "summary-schema"}]
RULE_WITHOUT_ACTORS = _other_mode("decide", RULE_EXECUTOR, outputs=SUMMARY_OUTPUT)
RULE_FANNED_WHOLE_SET = _other_mode(
    "decide-each",
    RULE_EXECUTOR,
    actors=dict(SELECTOR),
    information_timing={"mode": "sequential"},
    outputs=SUMMARY_OUTPUT,
    state_effects=[{"field": "chosen", "op": "set"}],
)
OTHER_MODES: dict[str, dict[str, Any]] = {
    "state-transition-unadmitted": UNADMITTED_TRANSITION,
    "rule-without-actors": RULE_WITHOUT_ACTORS,
    "rule-fanned-whole-set": RULE_FANNED_WHOLE_SET,
}
# The build hash of each package, compiled at babfd08 with no issue.
OTHER_MODES_HASHES_AT_BASE: dict[str, str] = {
    "state-transition-unadmitted": (
        "2ea1b5fe18271cd251ff50fbba6c93d76e30f2cc86becfa34c11531220cc056c"
    ),
    "rule-without-actors": "3e9d907052453cd303b1cf6d1cf96ea21a3220c5f9e01f0756ad2cca978c01f8",
    "rule-fanned-whole-set": "92eec38e971a77ef171a987dec0b5ac5e29866095556dd285251ba519c0ab919",
}


@pytest.mark.parametrize("case", list(OTHER_MODES))
def test_other_modes_compile_as_before_with_no_operation_code(tmp_path: Path, case: str) -> None:
    compiled = Compiled(tmp_path, [OTHER_MODES[case]], allow=ALLOW, states=STATES)
    assert compiled.issues == [], compiled.described()
    assert compiled.build is not None
    assert compiled.build.build_hash == OTHER_MODES_HASHES_AT_BASE[case]


# === criterion 11: the compiler version ============================================


def test_the_compiler_version_is_unchanged() -> None:
    assert StudyCompiler.compiler_version == "1.0"
