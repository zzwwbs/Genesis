"""A malformed ``mode: operations`` process is refused at compile (Issue #409).

The first part of the planned slice ``operations-checked-at-compile``: the
design note ``docs/plans/2026-12-15-core-operations-design.md`` (T3, T4, T6)
says the compiler refuses an operations list that is malformed, names an
unknown operation, refers to a result that comes later or not at all, or
writes something the process does not declare. Every problem is reported with
a code and a path, where ``P`` is
``openness.processes.<process id>.executor.parameters``.

The entry point is the one the Issue names: ``StudyCompiler(source).compile(out)``,
read through the raised ``ValidationIssue.issues``. A ``ValidationRecord``
carries no ``dependency_section``; the compiler derives its ``source_file`` from
the path's first segment, so ``openness.yaml`` is asserted in its place.

The aggregate and rank refusal tables are read from the build tests that own
them (criterion 8: "each case of" those tests), so the two cannot drift apart.
"""

from __future__ import annotations

import copy
import importlib.util
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue

ROOT = Path(__file__).resolve().parents[1]

UNKNOWN = "OPERATION_UNKNOWN"
PARAMETERS_INVALID = "OPERATION_PARAMETERS_INVALID"
RESULT_UNKNOWN = "OPERATION_RESULT_UNKNOWN"
PREDICATE_INVALID = "OPERATION_PREDICATE_INVALID"
UNDECLARED = "OPERATION_WRITE_UNDECLARED"
RELATION_INVALID = "OPERATION_RELATION_INVALID"
AGGREGATE_INVALID = "OPERATION_AGGREGATE_INVALID"
ORDER_INVALID = "OPERATION_ORDER_INVALID"
LIMIT_INVALID = "OPERATION_LIMIT_INVALID"

PROCESS_ID = "select-and-rank"
P = f"openness.processes.{PROCESS_ID}.executor.parameters"
OPS = f"{P}.operations"

DROP: Any = object()


def _load(name: str) -> ModuleType:
    """A sibling build-test module, loaded by path (``tests`` is no package)."""
    path = ROOT / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_compile_checks_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AGGREGATE_RUNS = _load("test_operations_aggregate_runs")
RANK_RUNS = _load("test_operations_rank_runs")


# --- the package: the T2 worked example of tests/test_operations_rank_runs.py ------

T2_RECORDS = [
    {"id": "r1", "label": "a", "weight": 2},
    {"id": "r2", "label": "b", "weight": 5},
    {"id": "r3", "label": "c", "weight": 1},
]
STATES: list[dict[str, Any]] = [
    {"id": "records", "value_type": "array", "initial": T2_RECORDS},
    {"id": "links", "value_type": "object", "initial": {"a": ["r1", "r2"], "b": ["r2"], "c": []}},
    {
        "id": "signals",
        "value_type": "array",
        "initial": [
            {"label": "b", "weight": 4},
            {"label": "a", "weight": 3},
            {"label": "c", "weight": 9},
        ],
    },
    {"id": "chosen-by-actor", "value_type": "object", "initial": {}},
    # Beyond T2: the relation of records, and the states the write tests name.
    {
        "id": "edges",
        "value_type": "array",
        "initial": [{"uid": "a", "readers": ["r1"]}, {"uid": "b", "readers": ["r2"]}],
    },
    {"id": "chosen", "value_type": "object", "initial": {}},
    {"id": "other-state", "value_type": "object", "initial": {}},
    {"id": "picked", "value_type": "array", "initial": []},
    {"id": "log", "value_type": "object", "initial": {}},
]
ARTIFACTS = ("selected-records", "group-totals", "ranked-items", "other-records", "summary")
ALLOW = ["state.records", "state.links", "state.signals", "state.edges"]
T2_OUTPUTS = ("selected-records", "group-totals", "ranked-items")
T2_EFFECTS: tuple[dict[str, Any], ...] = (
    {"field": "chosen-by-actor", "op": "put", "key": "actor"},
)


def _route(**changes: Any) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "id": "selected",
        "op": "route",
        "from": "state.records",
        "item_key": "label",
        "relation": {"from": "state.links", "keyed_by": "item"},
        "writes": [{"output": "selected-records"}],
    }
    return _changed(operation, changes)


def _aggregate(**changes: Any) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "id": "totals",
        "op": "aggregate",
        "from": "state.signals",
        "group_by": "label",
        "aggregates": [{"name": "count", "op": "count"}],
        "writes": [{"output": "group-totals"}],
    }
    return _changed(operation, changes)


def _rank(**changes: Any) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "id": "top",
        "op": "rank",
        "from": "state.signals",
        "order_by": [{"field": "weight", "direction": "desc"}],
        "writes": [{"output": "ranked-items"}],
    }
    return _changed(operation, changes)


def _changed(operation: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """``operation`` with ``changes`` applied; ``DROP`` removes a key.

    ``from_`` stands for ``from``, and ``relation_<key>`` changes one key of
    ``relation``.
    """
    result = copy.deepcopy(operation)
    for key, value in changes.items():
        key = "from" if key == "from_" else key
        target = result
        if key.startswith("relation_"):
            target = result["relation"]
            key = key.removeprefix("relation_")
        if value is DROP:
            target.pop(key, None)
        else:
            target[key] = copy.deepcopy(value)
    return result


T2_OPERATIONS: list[dict[str, Any]] = [
    {
        "id": "selected",
        "op": "route",
        "from": "state.records",
        "item_key": "label",
        "relation": {"from": "state.links", "keyed_by": "item"},
        "select": ["id", "label", "weight"],
        "writes": [
            {"output": "selected-records"},
            {"state": "chosen-by-actor", "op": "put", "key": "actor"},
        ],
    },
    {
        "id": "totals",
        "op": "aggregate",
        "from": "state.signals",
        "where": {
            "all": [
                {"path": "record.label", "op": "in", "value": ["a", "b"]},
                {"path": "protocol.phase", "op": "gte", "value": 1},
            ]
        },
        "group_by": "label",
        "aggregates": [
            {"name": "count", "op": "count"},
            {"name": "total", "op": "sum", "field": "weight"},
        ],
        "writes": [{"output": "group-totals"}],
    },
    {
        "id": "top",
        "op": "rank",
        "from": "result:totals",
        "order_by": [
            {"field": "total", "direction": "desc"},
            {"field": "key", "direction": "asc"},
        ],
        "k": 3,
        "writes": [{"output": "ranked-items"}],
    },
]


def _process(
    operations: Any = None,
    *,
    parameters: dict[str, Any] | None = None,
    outputs: tuple[str, ...] = T2_OUTPUTS,
    state_effects: tuple[dict[str, Any], ...] = T2_EFFECTS,
) -> dict[str, Any]:
    return {
        "id": PROCESS_ID,
        "actors": {"source": "records", "id_field": "id"},
        "trigger": {"phase": 1, "repeat": True},
        "context_policy": "selection-context",
        "executor": {
            "mode": "operations",
            "parameters": parameters if parameters is not None else {"operations": operations},
        },
        "outputs": [
            {"artifact_type": artifact, "schema_ref": f"{artifact}-schema"} for artifact in outputs
        ],
        "state_effects": [dict(effect) for effect in state_effects],
    }


def _write_package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    allow: list[str] | None = None,
    factors: list[dict[str, Any]] | None = None,
    states: list[dict[str, Any]] | None = None,
) -> Path:
    source = root / "pkg"
    source.mkdir(parents=True)
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "start": 0, "end": 1}}
    if factors is not None:
        protocol["factors"] = factors
    base = {"schema_version": "1.0", "study_id": "operations-compile-study"}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "operations compile study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": states if states is not None else STATES,
            "artifacts": [{"id": artifact} for artifact in ARTIFACTS],
            "visibility": [
                {"id": "selection-context", "allow": list(allow if allow is not None else ALLOW)}
            ],
        },
        "protocol": protocol,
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


class Compiled:
    """One compile of a fresh package: the build, or the issues it was refused with."""

    def __init__(self, root: Path, processes: list[dict[str, Any]], **package: Any):
        case = Path(tempfile.mkdtemp(dir=root))
        source = _write_package(case, processes, **package)
        self.out = case / "build"
        self.build: Any = None
        self.issues: list[Any] = []
        try:
            self.build = StudyCompiler(source).compile(self.out)
        except ValidationIssue as raised:
            self.issues = list(raised.issues)

    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]

    def described(self) -> list[tuple[str, str, str]]:
        return [(issue.code, issue.json_pointer, issue.message) for issue in self.issues]

    def with_code(self, code: str) -> list[Any]:
        return [issue for issue in self.issues if issue.code == code]


def _compile(
    tmp_path: Path, operations: Any = None, *, package: dict[str, Any] | None = None, **process: Any
) -> Compiled:
    return Compiled(tmp_path, [_process(operations, **process)], **(package or {}))


def _compiles(tmp_path: Path, operations: Any = None, **process: Any) -> Compiled:
    compiled = _compile(tmp_path, operations, **process)
    assert compiled.build is not None, compiled.described()
    assert not [code for code in compiled.codes() if code.startswith("OPERATION_")]
    return compiled


def _under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(f"{prefix}.")


def _refused(
    compiled: Compiled, code: str, *, path: str | None = None, under: str | None = None
) -> list[Any]:
    """``compiled`` was refused with ``code`` (at ``path``, or at or beneath ``under``).

    A refused compile writes no build and returns no build hash.
    """
    assert compiled.build is None, f"compiled, but {code} was expected"
    assert not compiled.out.exists(), "a refused compile wrote a build directory"
    found = compiled.with_code(code)
    if path is not None:
        found = [issue for issue in found if issue.json_pointer == path]
    if under is not None:
        found = [issue for issue in found if _under(issue.json_pointer, under)]
    assert found, (code, path, under, compiled.described())
    for issue in found:
        assert issue.severity == "error", issue
        assert issue.source_file == "openness.yaml", issue
    return found


def _assert_refused(
    tmp_path: Path,
    operations: Any,
    code: str,
    *,
    path: str | None = None,
    under: str | None = None,
    **process: Any,
) -> list[Any]:
    return _refused(_compile(tmp_path, operations, **process), code, path=path, under=under)


# === criterion 1: a valid list compiles ============================================


def test_the_t2_worked_example_list_compiles(tmp_path: Path) -> None:
    compiled = _compiles(tmp_path, T2_OPERATIONS)
    assert compiled.issues == []
    assert compiled.build.build_hash


VALID_LISTS: dict[str, list[dict[str, Any]]] = {
    "route-with-select": [_route(select=["id", "label"])],
    "route-with-id-and-list-field": [
        _route(
            relation={
                "from": "state.edges",
                "keyed_by": "item",
                "id_field": "uid",
                "list_field": "readers",
            },
            select=["id"],
        )
    ],
    "route-keyed-by-actor": [_route(relation_keyed_by="actor")],
    "aggregate-without-where": [_aggregate()],
    "rank-without-where": [_rank(k=2)],
    "rank-without-k": [_rank(where={"path": "record.weight", "op": "gt", "value": 1})],
    "rank-without-where-or-k": [_rank()],
    "result-chain": [
        _route(id="first", writes=DROP),
        _aggregate(from_="result:first"),
        _rank(from_="result:totals"),
    ],
}


@pytest.mark.parametrize("operations", list(VALID_LISTS.values()), ids=list(VALID_LISTS))
def test_a_valid_list_compiles(tmp_path: Path, operations: list[dict[str, Any]]) -> None:
    _compiles(tmp_path, operations)


# === criterion 2: OPERATION_UNKNOWN ================================================


@pytest.mark.parametrize("op", ["set", "sample", DROP], ids=["set", "sample", "no-op"])
def test_an_op_outside_core_operations_is_unknown(tmp_path: Path, op: Any) -> None:
    operations = [_route(), _rank(op=op)]
    found = _assert_refused(tmp_path, operations, UNKNOWN, path=f"{OPS}.1")
    if op is not DROP:
        assert any(op in issue.message for issue in found), found


# === criterion 3: OPERATION_PARAMETERS_INVALID =====================================


@pytest.mark.parametrize(
    "parameters",
    [{}, {"operations": []}, {"operations": {}}],
    ids=["no-operations", "empty-list", "a-mapping"],
)
def test_a_missing_empty_or_non_list_operations_is_refused(
    tmp_path: Path, parameters: dict[str, Any]
) -> None:
    _assert_refused(
        tmp_path, None, PARAMETERS_INVALID, path=f"{P}.operations", parameters=parameters
    )


def test_an_entry_that_is_not_a_mapping_is_refused(tmp_path: Path) -> None:
    _assert_refused(tmp_path, [_route(), "route"], PARAMETERS_INVALID, path=f"{OPS}.1")


def test_a_second_executor_parameter_is_refused(tmp_path: Path) -> None:
    parameters = {"operations": [_route()], "random_stream": "operations"}
    _assert_refused(
        tmp_path, None, PARAMETERS_INVALID, path=f"{P}.random_stream", parameters=parameters
    )


ENTRY_REFUSALS: dict[str, list[dict[str, Any]]] = {
    "id-empty": [_route(id="")],
    "id-number": [_route(id=3)],
    "route-where": [_route(where={"path": "record.label", "op": "eq", "value": "a"})],
    "route-foo": [_route(foo=1)],
    "aggregate-k": [_aggregate(k=3)],
    "aggregate-foo": [_aggregate(foo=1)],
    "rank-group-by": [_rank(group_by="label")],
    "rank-foo": [_rank(foo=1)],
    "route-from-missing": [_route(from_=DROP)],
    "route-from-number": [_route(from_=5)],
    "aggregate-from-missing": [_aggregate(from_=DROP)],
    "aggregate-from-number": [_aggregate(from_=5)],
    "rank-from-missing": [_rank(from_=DROP)],
    "rank-from-number": [_rank(from_=5)],
    "route-from-empty": [_route(from_="")],
    "item-key-missing": [_route(item_key=DROP)],
    "item-key-dotdot": [_route(item_key="a..b")],
    "select-empty": [_route(select=[])],
    "select-string": [_route(select="id")],
}


@pytest.mark.parametrize("operations", list(ENTRY_REFUSALS.values()), ids=list(ENTRY_REFUSALS))
def test_a_malformed_entry_is_refused(tmp_path: Path, operations: list[dict[str, Any]]) -> None:
    _assert_refused(tmp_path, operations, PARAMETERS_INVALID, under=f"{OPS}.0")


def test_two_entries_with_one_id_are_refused(tmp_path: Path) -> None:
    operations = [_route(id="twice"), _rank(id="twice")]
    found = _assert_refused(tmp_path, operations, PARAMETERS_INVALID, under=OPS)
    assert any("twice" in issue.message for issue in found), found


def test_a_malformed_entry_is_refused_at_its_own_index(tmp_path: Path) -> None:
    operations = [_route(), _aggregate(), _rank(foo=1)]
    _assert_refused(tmp_path, operations, PARAMETERS_INVALID, under=f"{OPS}.2")


# === criterion 4: OPERATION_RESULT_UNKNOWN =========================================

RESULT_REFUSALS: dict[str, tuple[list[dict[str, Any]], int]] = {
    "from-unknown": ([_rank(from_="result:nowhere")], 0),
    "from-self": ([_rank(id="self", from_="result:self")], 0),
    "from-forward": ([_rank(id="early", from_="result:later"), _aggregate(id="later")], 0),
    "relation-from-unknown": ([_route(relation_from="result:nowhere")], 0),
    "relation-from-self": ([_route(id="self", relation_from="result:self")], 0),
    "relation-from-forward": (
        [_route(id="early", relation_from="result:later"), _aggregate(id="later")],
        0,
    ),
    "route-from-forward": (
        [_rank(id="first"), _route(id="second", from_="result:third"), _aggregate(id="third")],
        1,
    ),
}


@pytest.mark.parametrize(
    ("operations", "index"), list(RESULT_REFUSALS.values()), ids=list(RESULT_REFUSALS)
)
def test_a_result_reference_to_no_earlier_operation_is_refused(
    tmp_path: Path, operations: list[dict[str, Any]], index: int
) -> None:
    _assert_refused(tmp_path, operations, RESULT_UNKNOWN, under=f"{OPS}.{index}")


@pytest.mark.parametrize(
    "operations",
    [
        [_aggregate(id="earlier", writes=DROP), _rank(from_="result:earlier")],
        [_route(id="earlier", writes=DROP), _route(id="later", relation_from="result:earlier")],
    ],
    ids=["from", "relation-from"],
)
def test_a_result_reference_to_an_earlier_operation_compiles(
    tmp_path: Path, operations: list[dict[str, Any]]
) -> None:
    _compiles(tmp_path, operations)


# === criterion 5: OPERATION_PREDICATE_INVALID ======================================

BAD_WHERES: dict[str, Any] = {
    "two-combinators": {
        "all": [{"path": "record.a", "op": "truthy"}],
        "any": [{"path": "record.b", "op": "truthy"}],
    },
    "unknown-operator": {"path": "record.a", "op": "like", "value": "x"},
    "empty-all": {"all": []},
    "unsafe-path": {"path": "record..a", "op": "eq", "value": 1},
}
BUILDERS: dict[str, Callable[..., dict[str, Any]]] = {"aggregate": _aggregate, "rank": _rank}


@pytest.mark.parametrize("where", list(BAD_WHERES.values()), ids=list(BAD_WHERES))
@pytest.mark.parametrize("kind", list(BUILDERS))
def test_a_where_the_rule_grammar_refuses_is_refused(tmp_path: Path, kind: str, where: Any) -> None:
    operations = [_route(), BUILDERS[kind](where=where)]
    _assert_refused(tmp_path, operations, PREDICATE_INVALID, path=f"{OPS}.1.where")


def _rule_grammar_wheres() -> dict[str, Any]:
    wheres = AGGREGATE_RUNS.WHERES
    assert isinstance(wheres, dict) and wheres
    return dict(wheres)


@pytest.mark.parametrize(
    "where", list(_rule_grammar_wheres().values()), ids=list(_rule_grammar_wheres())
)
@pytest.mark.parametrize("kind", list(BUILDERS))
def test_a_where_the_rule_grammar_accepts_compiles(tmp_path: Path, kind: str, where: Any) -> None:
    from genesis.runtime import _validate_condition

    _validate_condition(where)
    _compiles(tmp_path, [BUILDERS[kind](where=where)])


# === criterion 6: writes ===========================================================

ONLY_CHOSEN_PUT: tuple[dict[str, Any], ...] = ({"field": "chosen", "op": "put", "key": "actor"},)
# The four writes of UNDECLARED_STATE_WRITES in tests/test_operations_executor_runs.py.
UNDECLARED_STATE_WRITES = [
    ({"state": "chosen", "op": "set"}, "chosen", "set"),
    ({"state": "chosen", "op": "append", "key": "actor"}, "chosen", "append"),
    ({"state": "chosen", "op": "put"}, "chosen", "put"),
    ({"state": "other-state", "op": "put", "key": "actor"}, "other-state", "put"),
]
UNDECLARED_STATE_IDS = ["set-for-put", "append-for-put", "put-without-key", "undeclared-state"]


def test_a_write_to_an_undeclared_output_is_refused(tmp_path: Path) -> None:
    operations = [_route(writes=[{"output": "selected-records"}, {"output": "other-records"}])]
    found = _assert_refused(tmp_path, operations, UNDECLARED, under=f"{OPS}.0")
    assert any("other-records" in issue.message for issue in found), found


def test_a_write_to_a_state_the_domain_does_not_declare_is_refused(tmp_path: Path) -> None:
    operations = [_route(writes=[{"state": "nowhere", "op": "put", "key": "actor"}])]
    found = _assert_refused(tmp_path, operations, UNDECLARED, under=f"{OPS}.0")
    assert any("nowhere" in issue.message and "put" in issue.message for issue in found), found


@pytest.mark.parametrize(
    ("write", "state", "op"), UNDECLARED_STATE_WRITES, ids=UNDECLARED_STATE_IDS
)
def test_a_write_matching_no_state_effect_is_refused(
    tmp_path: Path, write: dict[str, Any], state: str, op: str
) -> None:
    operations = [_route(writes=[{"output": "selected-records"}, write])]
    found = _assert_refused(
        tmp_path, operations, UNDECLARED, under=f"{OPS}.0", state_effects=ONLY_CHOSEN_PUT
    )
    assert any(state in issue.message and op in issue.message for issue in found), found


@pytest.mark.parametrize(
    ("write", "declared"),
    [
        (
            {"state": "chosen", "op": "put", "key": "actor"},
            {"field": "chosen", "op": "put", "key": "actor"},
        ),
        ({"state": "picked", "op": "set"}, {"field": "picked", "op": "set"}),
        (
            {"state": "log", "op": "append", "key": "actor"},
            {"field": "log", "op": "append", "key": "actor"},
        ),
    ],
    ids=["put-keyed", "set", "append-keyed"],
)
def test_a_write_matching_its_declaration_compiles(
    tmp_path: Path, write: dict[str, Any], declared: dict[str, Any]
) -> None:
    _compiles(tmp_path, [_route(writes=[write])], outputs=(), state_effects=(declared,))


WRITE_EFFECTS: tuple[dict[str, Any], ...] = (
    {"field": "chosen", "op": "put", "key": "actor"},
    {"field": "picked", "op": "set"},
)
MALFORMED_WRITES: dict[str, Any] = {
    "writes-a-mapping": {"output": "selected-records"},
    "writes-a-string": "selected-records",
    "write-a-string": ["selected-records"],
    "write-both": [{"output": "selected-records", "state": "picked", "op": "set"}],
    "write-neither": [{"op": "set"}],
    "write-unknown-key": [{"output": "selected-records", "foo": 1}],
    "state-op-increment": [{"state": "picked", "op": "increment"}],
    "state-key-user": [{"state": "chosen", "op": "put", "key": "user"}],
    "put-without-key": [{"state": "chosen", "op": "put"}],
    "append-without-key": [{"state": "chosen", "op": "append"}],
    "set-with-key": [{"state": "picked", "op": "set", "key": "actor"}],
}


@pytest.mark.parametrize("writes", list(MALFORMED_WRITES.values()), ids=list(MALFORMED_WRITES))
def test_a_malformed_write_is_refused(tmp_path: Path, writes: Any) -> None:
    _assert_refused(
        tmp_path,
        [_route(writes=writes)],
        PARAMETERS_INVALID,
        under=f"{OPS}.0",
        state_effects=WRITE_EFFECTS,
    )


# === criterion 7: route's relation =================================================

RELATION_REFUSALS: dict[str, dict[str, Any]] = {
    "no-relation": _route(relation=DROP),
    "relation-a-string": _route(relation="state.links"),
    "relation-no-from": _route(relation_from=DROP),
    "relation-from-number": _route(relation_from=5),
    "keyed-by-pair": _route(relation_keyed_by="pair"),
    "keyed-by-missing": _route(relation_keyed_by=DROP),
    "id-field-number": _route(relation_id_field=5),
    "list-field-number": _route(relation_list_field=5),
    "relation-foo": _route(relation_foo="x"),
}


@pytest.mark.parametrize("operation", list(RELATION_REFUSALS.values()), ids=list(RELATION_REFUSALS))
def test_a_malformed_relation_is_refused(tmp_path: Path, operation: dict[str, Any]) -> None:
    _assert_refused(tmp_path, [operation], RELATION_INVALID, under=f"{OPS}.0")


# === criterion 8: aggregate and rank, from their build tests =======================


def _build_refusals(module: ModuleType) -> Iterator[Any]:
    for case_id, operation, code in module.BUILD_REFUSALS:
        yield pytest.param(operation, code, id=case_id)


@pytest.mark.parametrize(("operation", "code"), list(_build_refusals(AGGREGATE_RUNS)))
def test_each_malformed_aggregate_the_build_refuses_is_refused_at_compile(
    tmp_path: Path, operation: dict[str, Any], code: str
) -> None:
    _assert_refused(
        tmp_path, [operation], code, under=f"{OPS}.0", outputs=("summary",), state_effects=()
    )


@pytest.mark.parametrize(("operation", "code"), list(_build_refusals(RANK_RUNS)))
def test_each_malformed_rank_the_build_refuses_is_refused_at_compile(
    tmp_path: Path, operation: dict[str, Any], code: str
) -> None:
    _assert_refused(
        tmp_path, [operation], code, under=f"{OPS}.0", outputs=("summary",), state_effects=()
    )


def test_the_build_tables_are_the_ones_the_issue_names() -> None:
    """A guard on the loaded tables: each code the criterion lists is exercised."""
    codes = {code for _id, _op, code in AGGREGATE_RUNS.BUILD_REFUSALS} | {
        code for _id, _op, code in RANK_RUNS.BUILD_REFUSALS
    }
    assert codes == {
        AGGREGATE_INVALID,
        ORDER_INVALID,
        LIMIT_INVALID,
        PARAMETERS_INVALID,
        PREDICATE_INVALID,
    }


# === criterion 9: everything the build refuses, the compile refuses ================


@pytest.mark.parametrize(
    "parameters",
    [{}, {"operations": []}, {"operations": "route"}, {"operations": {"op": "route"}}],
    ids=["missing", "empty", "a-string", "a-mapping"],
)
def test_the_build_s_list_refusals_are_refused_at_compile(
    tmp_path: Path, parameters: dict[str, Any]
) -> None:
    _assert_refused(
        tmp_path, None, PARAMETERS_INVALID, path=f"{P}.operations", parameters=parameters
    )


@pytest.mark.parametrize(
    ("kind", "module"),
    [("aggregate", AGGREGATE_RUNS), ("rank", RANK_RUNS)],
    ids=["aggregate", "rank"],
)
@pytest.mark.parametrize("case", ["unknown", "self", "forward"])
def test_the_build_s_earlier_result_refusals_are_refused_at_compile(
    tmp_path: Path, kind: str, module: ModuleType, case: str
) -> None:
    builder = getattr(module, f"_{kind}")
    write = [{"output": "summary"}]
    operations = {
        "unknown": [builder(op_id="first", source="result:nowhere", writes=write)],
        "self": [builder(op_id="self", source="result:self", writes=write)],
        "forward": [
            builder(op_id="early", source="result:later"),
            builder(op_id="later", writes=write),
        ],
    }[case]
    _assert_refused(
        tmp_path,
        operations,
        RESULT_UNKNOWN,
        under=f"{OPS}.0",
        outputs=("summary",),
        state_effects=(),
    )


@pytest.mark.parametrize(
    ("kind", "module"),
    [("aggregate", AGGREGATE_RUNS), ("rank", RANK_RUNS)],
    ids=["aggregate", "rank"],
)
def test_the_build_s_undeclared_output_refusals_are_refused_at_compile(
    tmp_path: Path, kind: str, module: ModuleType
) -> None:
    operation = getattr(module, f"_{kind}")(writes=[{"output": "other-records"}])
    found = _assert_refused(
        tmp_path, [operation], UNDECLARED, under=f"{OPS}.0", outputs=("summary",), state_effects=()
    )
    assert any("other-records" in issue.message for issue in found), found


def test_every_problem_of_a_list_is_reported(tmp_path: Path) -> None:
    """An OPERATION_UNKNOWN entry and a separate OPERATION_ORDER_INVALID rank."""
    compiled = _compile(tmp_path, [_route(), _aggregate(op="sample"), _rank(order_by=[])])
    _refused(compiled, UNKNOWN, path=f"{OPS}.1")
    _refused(compiled, ORDER_INVALID, under=f"{OPS}.2")


def test_problems_of_every_kind_are_reported_together(tmp_path: Path) -> None:
    operations = [
        _route(id="", relation_keyed_by="pair"),
        _aggregate(where={"all": []}, aggregates=[{"name": "key", "op": "count"}]),
        _rank(from_="result:later", k=0, writes=[{"output": "other-records"}]),
    ]
    compiled = _compile(tmp_path, operations)
    _refused(compiled, PARAMETERS_INVALID, under=f"{OPS}.0")
    _refused(compiled, RELATION_INVALID, under=f"{OPS}.0")
    _refused(compiled, PREDICATE_INVALID, path=f"{OPS}.1.where")
    _refused(compiled, AGGREGATE_INVALID, under=f"{OPS}.1")
    _refused(compiled, RESULT_UNKNOWN, under=f"{OPS}.2")
    _refused(compiled, LIMIT_INVALID, under=f"{OPS}.2")
    _refused(compiled, UNDECLARED, under=f"{OPS}.2")


# === criterion 10: no build is written =============================================


def test_a_refused_compile_writes_no_build_and_returns_no_hash(tmp_path: Path) -> None:
    """The Issue's by-hand check: the T2 list with ``k: 0`` and ``keyed_by: pair``."""
    operations = copy.deepcopy(T2_OPERATIONS)
    operations[0]["relation"]["keyed_by"] = "pair"
    operations[2]["k"] = 0
    source = _write_package(tmp_path, [_process(operations)])
    out = tmp_path / "build"
    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(source).compile(out)
    assert not out.exists()
    paths = {(issue.code, issue.json_pointer) for issue in raised.value.issues}
    assert any(code == RELATION_INVALID and _under(path, f"{OPS}.0") for code, path in paths), paths
    assert any(code == LIMIT_INVALID and _under(path, f"{OPS}.2") for code, path in paths), paths


# === criterion 11: a factor read in a where ========================================

FACTOR_F = [{"id": "f", "levels": ["high", "low"]}]


def _factor_where(path: str) -> list[dict[str, Any]]:
    return [
        _route(),
        _aggregate(where={"path": path, "op": "eq", "value": "high"}),
    ]


def test_a_factor_read_only_in_a_where_counts_as_read(tmp_path: Path) -> None:
    compiled = _compile(
        tmp_path,
        _factor_where("condition.factors.f"),
        package={"factors": FACTOR_F, "allow": [*ALLOW, "condition.factors.f"]},
    )
    assert "FACTOR_UNREAD" not in compiled.codes(), compiled.described()
    assert "CONDITIONS_INDISTINGUISHABLE" not in compiled.codes(), compiled.described()
    assert "CONDITION_FACTOR_UNKNOWN" not in compiled.codes(), compiled.described()


def test_a_where_is_the_only_read_of_its_factor(tmp_path: Path) -> None:
    """The case above with the policy not naming the factor, so only the ``where`` reads it.

    Asserts only the factor checks: whether a policy must admit the path is the
    following part's ``OPERATION_READ_NOT_ALLOWED``.
    """
    compiled = _compile(
        tmp_path, _factor_where("condition.factors.f"), package={"factors": FACTOR_F}
    )
    assert "FACTOR_UNREAD" not in compiled.codes(), compiled.described()
    assert "CONDITIONS_INDISTINGUISHABLE" not in compiled.codes(), compiled.described()


def test_a_where_reading_an_undeclared_factor_is_refused(tmp_path: Path) -> None:
    compiled = _compile(
        tmp_path, _factor_where("condition.factors.g"), package={"factors": FACTOR_F}
    )
    assert compiled.build is None, compiled.described()
    unknown = compiled.with_code("CONDITION_FACTOR_UNKNOWN")
    assert [issue.json_pointer for issue in unknown] == [f"{OPS}.1.where"], compiled.described()
    assert "condition.factors.g" in unknown[0].message
    unread = compiled.with_code("FACTOR_UNREAD")
    assert any("'f'" in issue.message for issue in unread), compiled.described()


@pytest.mark.parametrize(
    "where",
    [
        {"path": "record.condition", "op": "eq", "value": "high"},
        {"path": "record.factors.g", "op": "eq", "value": "high"},
        {"path": "protocol.phase", "op": "gte", "value": 1},
        {
            "all": [
                {"path": "condition.factors.f", "op": "eq", "value": "high"},
                {"path": "record.label", "op": "eq", "value": "a"},
            ]
        },
    ],
    ids=["record-condition", "record-factors", "protocol-phase", "beside-a-declared-factor"],
)
def test_a_record_or_protocol_path_is_never_an_unknown_factor(tmp_path: Path, where: Any) -> None:
    compiled = _compile(
        tmp_path,
        [_route(), _rank(where=where)],
        package={"factors": FACTOR_F, "allow": [*ALLOW, "condition.factors.f"]},
    )
    assert "CONDITION_FACTOR_UNKNOWN" not in compiled.codes(), compiled.described()


# === criterion 12: only mode: operations is checked ================================


def _other_mode_process(process_id: str, executor: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "id": process_id,
        "executor": executor,
        "context_policy": "selection-context",
        "trigger": {"phase": 1, "repeat": True},
        **extra,
    }


STATE_TRANSITION = _other_mode_process(
    "update",
    {
        "mode": "state-transition",
        "parameters": {"operations": [{"op": "set", "state": "picked", "value": []}]},
    },
    state_effects=[{"field": "picked", "op": "set"}],
)
RULE = _other_mode_process(
    "decide",
    {
        "mode": "rule",
        "parameters": {
            "rules": [
                {
                    "when": {"path": "condition.factors.f", "op": "eq", "value": "high"},
                    "outputs": {"summary": []},
                }
            ],
            "default": {"outputs": {"summary": []}},
        },
    },
    outputs=[{"artifact_type": "summary", "schema_ref": "summary-schema"}],
)


@pytest.mark.parametrize(
    "processes",
    [[STATE_TRANSITION], [RULE], [STATE_TRANSITION, RULE]],
    ids=["state-transition", "rule", "both"],
)
def test_other_modes_get_no_operation_code(tmp_path: Path, processes: list[dict[str, Any]]) -> None:
    # The package of every case reads f in the rule only, so the state-transition
    # case alone is refused with FACTOR_UNREAD, exactly as at 70cdca8.
    compiled = Compiled(tmp_path, processes, factors=FACTOR_F)
    assert not [code for code in compiled.codes() if code.startswith("OPERATION_")], (
        compiled.described()
    )


def test_a_state_transition_and_a_rule_compile_to_the_same_hash(tmp_path: Path) -> None:
    compiled = Compiled(tmp_path, [STATE_TRANSITION, RULE], factors=FACTOR_F)
    assert compiled.build is not None, compiled.described()
    assert compiled.build.build_hash == OTHER_MODES_BUILD_HASH


def test_a_rule_when_reading_an_undeclared_factor_is_refused_as_before(tmp_path: Path) -> None:
    rule = copy.deepcopy(RULE)
    rule["executor"]["parameters"]["rules"][0]["when"]["path"] = "condition.factors.g"
    compiled = Compiled(tmp_path, [rule], factors=FACTOR_F)
    unknown = compiled.with_code("CONDITION_FACTOR_UNKNOWN")
    assert [issue.json_pointer for issue in unknown] == [
        "openness.processes.decide.executor.parameters.rules.0.when"
    ], compiled.described()
    assert not [code for code in compiled.codes() if code.startswith("OPERATION_")]


# The build hash of the package above, compiled at 70cdca8 (de271b4).
OTHER_MODES_BUILD_HASH = "05bc8abba3985fd9f124c797a49b9a696b56b58faea9f1eadc0d738f11f9890d"


# === criterion 13: the compiler version ============================================


def test_the_compiler_version_is_unchanged() -> None:
    assert StudyCompiler.compiler_version == "1.0"
