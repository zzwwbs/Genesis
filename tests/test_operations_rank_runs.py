"""An operations list can hold ``op: rank`` (Issue #407).

The third and last part of ``operations-executor-runs``: ``rank`` filters a
collection of records by an optional ``where``, sorts them stably by an ordered
list of fields and directions, and keeps the first ``k``, as the design note
``docs/plans/2026-12-15-core-operations-design.md`` states in T3 and T4. With it
``CORE_OPERATIONS`` is T2's three, and the note's T2 worked example
(``select-and-rank``) runs as one ``route``, ``aggregate``, ``rank`` chain. It
keeps #403's boundary: it reads only through the authorised context and writes
only the declared outputs and states, in T7's two shapes.

The entry points are the ones the Issue names: the runtime constants
``CORE_OPERATIONS`` and ``STATE_TRANSITION_OPS``, ``OperationsExecutor`` built
from the binding's parameters and the process declaration and run on a
``ProcessInvocation`` whose context ``ContextEngine.build`` made, and a
``GenesisService`` run of a compiled package with no executor override and no
provider. README's operations bullet is read for criterion 15.

Every name the slice adds is imported inside the test that uses it, so this
file collects before the slice exists.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

PARAMETERS_INVALID = "OPERATION_PARAMETERS_INVALID"
ORDER_INVALID = "OPERATION_ORDER_INVALID"
LIMIT_INVALID = "OPERATION_LIMIT_INVALID"
PREDICATE_INVALID = "OPERATION_PREDICATE_INVALID"
RESULT_UNKNOWN = "OPERATION_RESULT_UNKNOWN"

_ABSENT: Any = object()

ASC_S = [{"field": "s", "direction": "asc"}]
DESC_S = [{"field": "s", "direction": "desc"}]


# --- helpers ----------------------------------------------------------------------


def _thaw(value: Any) -> Any:
    """A plain copy of a (possibly frozen) runtime value."""
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _rank(
    *,
    op_id: str | None = "top",
    source: Any = "state.records",
    order_by: Any = _ABSENT,
    k: Any = _ABSENT,
    where: Any = None,
    writes: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "op": "rank",
        "from": source,
        "order_by": ASC_S if order_by is _ABSENT else order_by,
    }
    if op_id is not None:
        operation["id"] = op_id
    if k is not _ABSENT:
        operation["k"] = k
    if where is not None:
        operation["where"] = where
    if writes is not None:
        operation["writes"] = writes
    operation.update(extra)
    return operation


def _aggregate(**fields: Any) -> dict[str, Any]:
    return {"op": "aggregate", "from": "state.records", **fields}


def _build(
    operations: list[dict[str, Any]],
    *,
    outputs: tuple[str, ...] = ("summary",),
    state_effects: tuple[dict[str, Any], ...] = (
        {"field": "ranking", "op": "set"},
        {"field": "by-actor", "op": "put", "key": "actor"},
    ),
) -> Any:
    from genesis.runtime import OperationsExecutor

    parameters = {"operations": operations}
    process = {
        "id": "settle",
        "context_policy": "ctx",
        "executor": {"mode": "operations", "parameters": parameters},
        "outputs": [
            {"artifact_type": artifact, "schema_ref": f"{artifact}-schema"} for artifact in outputs
        ],
        "state_effects": [dict(effect) for effect in state_effects],
    }
    return OperationsExecutor(parameters, process)


def _invocation(
    state: Mapping[str, Any],
    *,
    allow: list[str],
    actors: tuple[str, ...] = (),
    inputs: Mapping[str, Any] | None = None,
    condition: Mapping[str, Any] | None = None,
    phase: int = 0,
) -> Any:
    """An invocation whose context ``ContextEngine.build`` made for ``allow``."""
    from genesis.runtime import ContextEngine, ProcessInvocation

    base = ProcessInvocation(
        "settle-1",
        "run-1",
        "settle",
        actor_ids=actors,
        phase=phase,
        inputs=dict(inputs or {}),
        condition=dict(condition or {}),
    )
    envelope = ContextEngine({"ctx": {"allow": allow}}).build("ctx", base, state)
    return dataclasses.replace(base, context=envelope)


def _run(
    executor: Any,
    state: Mapping[str, Any],
    *,
    allow: list[str] | None = None,
    **invocation: Any,
) -> Any:
    built = _invocation(
        state, allow=allow if allow is not None else ["state.records"], **invocation
    )
    result = executor.execute(built)
    assert getattr(result, "status", "succeeded") == "succeeded", result
    return result


def _summary(result: Any) -> Any:
    return _thaw(result.outputs["summary"])


def _result_of(operation: dict[str, Any], records: Any, **invocation: Any) -> Any:
    """The result of one rank over ``records``, written to the output."""
    executor = _build([{**operation, "writes": [{"output": "summary"}]}])
    return _summary(_run(executor, {"records": records}, **invocation))


def _ids(result: list[dict[str, Any]]) -> list[Any]:
    return [record["id"] for record in result]


def _effects(result: Any) -> list[dict[str, Any]]:
    effects = _thaw(result.state_effects)
    assert isinstance(effects, list), effects
    return effects


def _assert_invocation_fails(executor: Any, invocation: Any, *names: str) -> None:
    """The invocation fails: it raises, or returns a failed result, naming each of ``names``."""
    try:
        result = executor.execute(invocation)
    except Exception as exc:  # noqa: BLE001 - any raised failure fails the attempt
        for name in names:
            assert name in str(exc), (name, str(exc))
        return
    assert result.status == "failed", result
    text = json.dumps(_thaw(result.metadata), default=str)
    for name in names:
        assert name in text, (name, text)


# --- a compiled package run through the service -----------------------------------

LEADERBOARD_ORDER = [
    {"field": "clicks", "direction": "desc"},
    {"field": "article_id", "direction": "asc"},
]
ROWS = [
    {"article_id": "a3", "clicks": 5, "views": 10},
    {"article_id": "a1", "clicks": 9, "views": 20},
    {"article_id": "a4", "clicks": 5, "views": 12},
    {"article_id": "a2", "clicks": 5, "views": 30},
    {"article_id": "a5", "clicks": 2, "views": 4},
]
LEADERBOARD = [ROWS[1], ROWS[3], ROWS[0]]

DOMAIN_STATES: list[dict[str, Any]] = [
    {"id": "records", "value_type": "array", "initial": ROWS},
    {"id": "ranking", "value_type": "array", "initial": []},
    {"id": "by-actor", "value_type": "object", "initial": {}},
    {"id": "counter", "value_type": "integer", "initial": 0},
]


def _package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    end: int = 0,
    states: list[dict[str, Any]] | None = None,
    artifacts: tuple[str, ...] = ("summary",),
    visibility: list[dict[str, Any]] | None = None,
) -> Path:
    source = root / "pkg"
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": "rank-study"}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "rank study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": states if states is not None else DOMAIN_STATES,
            "artifacts": [{"id": artifact} for artifact in artifacts],
            "visibility": visibility
            if visibility is not None
            else [{"id": "ctx", "allow": ["state.records", "state.counter"]}],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": end}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": processes},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    (source / "schemas").mkdir()
    return source


def _write_schemas(source: Path, schemas: tuple[str, ...]) -> None:
    for schema in schemas:
        (source / "schemas" / f"{schema}.yaml").write_text("type: array\n")


def _settle_process(
    operations: list[dict[str, Any]],
    *,
    actors: Any = None,
    outputs: tuple[str, ...] = ("summary",),
    state_effects: tuple[dict[str, Any], ...] = ({"field": "ranking", "op": "set"},),
    **extra: Any,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": "settle",
        "executor": {"mode": "operations", "parameters": {"operations": operations}},
        "context_policy": "ctx",
        "trigger": {"phase": 0, "repeat": True},
        "outputs": [
            {"artifact_type": artifact, "schema_ref": f"{artifact}-schema"} for artifact in outputs
        ],
        "state_effects": [dict(effect) for effect in state_effects],
    }
    if actors is not None:
        process["actors"] = actors if isinstance(actors, Mapping) else list(actors)
        process["information_timing"] = {"mode": "sequential"}
    process.update(extra)
    return process


class _Service:
    """A workspace with one compiled package, run offline with no executor override."""

    def __init__(
        self,
        tmp_path: Path,
        processes: list[dict[str, Any]],
        *,
        schemas: tuple[str, ...] = ("summary-schema",),
        **package: Any,
    ):
        from genesis.service import GenesisService

        workspace = tmp_path / "ws"
        workspace.mkdir()
        source = _package(workspace, processes, **package)
        _write_schemas(source, schemas)
        self.service = GenesisService(workspace)
        self.build = self.service.compile_study(source, "builds/rank")
        self.run_id = "rank-run"
        self.service.create_run(
            {"id": self.run_id, "study_id": "rank-study", "build": self.build["path"]}
        )

    def execute(self) -> dict[str, Any]:
        try:
            return self.service.execute_run(self.run_id)
        except Exception:  # noqa: BLE001 - a failed run may be raised or returned
            return self.service.get_run(self.run_id)

    def state(self) -> dict[str, Any]:
        history = self.service.persistence.list_state_history(self.run_id)
        return history[-1][1] if history else {}

    def instances(self, artifact: str | None = None) -> list[dict[str, Any]]:
        """Stored artifact instances (not the per-attempt output records)."""
        found = []
        for row in self.service.persistence.list_artifacts(self.run_id):
            payload = json.loads(row["payload"])
            if "declared_artifact_id" not in payload:
                continue
            if artifact is None or payload["declared_artifact_id"] == artifact:
                found.append(payload)
        return found

    def events(self) -> list[dict[str, Any]]:
        return self.service.persistence.list_events(self.run_id)

    def close(self) -> None:
        self.service.close()


# === criterion 1: the operation is admitted ========================================


def test_core_operations_are_the_three_of_t2() -> None:
    from genesis.runtime import CORE_OPERATIONS

    assert CORE_OPERATIONS == ("route", "aggregate", "rank")


def test_state_transition_ops_are_unchanged() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS

    assert STATE_TRANSITION_OPS == ("set", "increment", "append", "add-relation", "remove-relation")


@pytest.mark.parametrize(
    "operation",
    [
        _rank(writes=[{"output": "summary"}]),
        _rank(k=3, writes=[{"output": "summary"}]),
        _rank(
            order_by=LEADERBOARD_ORDER,
            k=1,
            where={"path": "record.action", "op": "eq", "value": "follow"},
            writes=[{"output": "summary"}, {"state": "ranking", "op": "set"}],
        ),
        _rank(
            order_by=[{"field": "item.score", "direction": "desc"}],
            where={"path": "protocol.phase", "op": "gte", "value": 1},
            writes=[{"state": "by-actor", "op": "put", "key": "actor"}],
        ),
    ],
    ids=["plain", "with-k", "with-k-and-where", "with-where"],
)
def test_building_accepts_a_valid_rank(operation: dict[str, Any]) -> None:
    _build([operation])


@pytest.mark.parametrize("op", ["set", "sample"])
def test_building_still_refuses_an_op_outside_core_operations(op: str) -> None:
    operations = [{**_rank(writes=[{"output": "summary"}]), "op": op}]
    with pytest.raises(ValueError, match="OPERATION_UNKNOWN") as raised:
        _build(operations)
    assert op in str(raised.value)


# === criterion 2: build checks =====================================================


def _refusal(**fields: Any) -> dict[str, Any]:
    return _rank(writes=[{"output": "summary"}], **fields)


def _without(key: str) -> dict[str, Any]:
    operation = _refusal()
    del operation[key]
    return operation


BUILD_REFUSALS: list[tuple[str, dict[str, Any], str]] = [
    ("from-missing", _without("from"), PARAMETERS_INVALID),
    ("from-number", _refusal(source=5), PARAMETERS_INVALID),
    ("from-list", _refusal(source=["state.records"]), PARAMETERS_INVALID),
    ("order-by-missing", _without("order_by"), ORDER_INVALID),
    ("order-by-empty", _refusal(order_by=[]), ORDER_INVALID),
    ("order-by-mapping", _refusal(order_by={"field": "s", "direction": "asc"}), ORDER_INVALID),
    ("order-by-string", _refusal(order_by="s"), ORDER_INVALID),
    ("order-by-entry-string", _refusal(order_by=["s"]), ORDER_INVALID),
    ("order-by-entry-list", _refusal(order_by=[["s", "asc"]]), ORDER_INVALID),
    ("field-missing", _refusal(order_by=[{"direction": "asc"}]), ORDER_INVALID),
    ("field-number", _refusal(order_by=[{"field": 5, "direction": "asc"}]), ORDER_INVALID),
    ("field-empty", _refusal(order_by=[{"field": "", "direction": "asc"}]), ORDER_INVALID),
    ("field-dotdot", _refusal(order_by=[{"field": "item..s", "direction": "asc"}]), ORDER_INVALID),
    ("field-absolute", _refusal(order_by=[{"field": "/item", "direction": "asc"}]), ORDER_INVALID),
    ("direction-missing", _refusal(order_by=[{"field": "s"}]), ORDER_INVALID),
    ("direction-up", _refusal(order_by=[{"field": "s", "direction": "up"}]), ORDER_INVALID),
    (
        "direction-descending",
        _refusal(order_by=[{"field": "s", "direction": "descending"}]),
        ORDER_INVALID,
    ),
    (
        "direction-upper-case",
        _refusal(order_by=[{"field": "s", "direction": "ASC"}]),
        ORDER_INVALID,
    ),
    ("direction-null", _refusal(order_by=[{"field": "s", "direction": None}]), ORDER_INVALID),
    (
        "second-entry-bad",
        _refusal(order_by=[{"field": "s", "direction": "asc"}, {"field": "t"}]),
        ORDER_INVALID,
    ),
    ("k-zero", _refusal(k=0), LIMIT_INVALID),
    ("k-negative", _refusal(k=-1), LIMIT_INVALID),
    ("k-fraction", _refusal(k=1.5), LIMIT_INVALID),
    ("k-string", _refusal(k="3"), LIMIT_INVALID),
    ("k-true", _refusal(k=True), LIMIT_INVALID),
    ("k-null", _refusal(k=None), LIMIT_INVALID),
    (
        "where-two-combinators",
        _refusal(
            where={
                "all": [{"path": "record.a", "op": "truthy"}],
                "any": [{"path": "record.b", "op": "truthy"}],
            }
        ),
        PREDICATE_INVALID,
    ),
    (
        "where-unknown-operator",
        _refusal(where={"path": "record.a", "op": "like", "value": "x"}),
        PREDICATE_INVALID,
    ),
    ("where-empty-all", _refusal(where={"all": []}), PREDICATE_INVALID),
    (
        "where-unsafe-path",
        _refusal(where={"path": "record..a", "op": "eq", "value": 1}),
        PREDICATE_INVALID,
    ),
]


@pytest.mark.parametrize(
    ("operation", "code"),
    [(operation, code) for _id, operation, code in BUILD_REFUSALS],
    ids=[case_id for case_id, _operation, _code in BUILD_REFUSALS],
)
def test_building_refuses_a_malformed_rank(operation: dict[str, Any], code: str) -> None:
    with pytest.raises(ValueError, match=code):
        _build([operation])


@pytest.mark.parametrize(
    "operations",
    [
        [_rank(op_id="first", source="result:nowhere", writes=[{"output": "summary"}])],
        [_rank(op_id="self", source="result:self", writes=[{"output": "summary"}])],
        [
            _rank(op_id="early", source="result:later"),
            _rank(op_id="later", writes=[{"output": "summary"}]),
        ],
    ],
    ids=["unknown", "self", "forward"],
)
def test_building_refuses_a_rank_reading_no_earlier_result(
    operations: list[dict[str, Any]],
) -> None:
    referenced = next(
        operation["from"] for operation in operations if operation["from"].startswith("result:")
    )
    with pytest.raises(ValueError, match=RESULT_UNKNOWN) as raised:
        _build(operations)
    assert referenced.split(":", 1)[1] in str(raised.value)


def test_building_refuses_a_rank_writing_an_undeclared_output() -> None:
    with pytest.raises(ValueError, match="OPERATION_WRITE_UNDECLARED"):
        _build([_rank(writes=[{"output": "elsewhere"}])])


# === criterion 3: a stable order over order_by =====================================

SCORES = [
    {"id": "a", "s": 3, "note": "x"},
    {"id": "b", "s": 1, "note": "y"},
    {"id": "c", "s": 2, "note": "z"},
]


def test_one_ascending_field_orders_the_records() -> None:
    assert _ids(_result_of(_rank(order_by=ASC_S), SCORES)) == ["b", "c", "a"]


def test_one_descending_field_orders_the_records() -> None:
    assert _ids(_result_of(_rank(order_by=DESC_S), SCORES)) == ["a", "c", "b"]


def test_the_result_records_are_the_source_records_field_for_field() -> None:
    assert _result_of(_rank(order_by=DESC_S), SCORES) == [SCORES[0], SCORES[2], SCORES[1]]


def test_a_second_field_decides_between_records_equal_on_the_first() -> None:
    records = [
        {"id": "a", "g": 1, "s": 2},
        {"id": "b", "g": 2, "s": 1},
        {"id": "c", "g": 1, "s": 1},
        {"id": "d", "g": 2, "s": 5},
        {"id": "e", "g": 1, "s": 7},
    ]
    order_by = [{"field": "g", "direction": "asc"}, {"field": "s", "direction": "desc"}]
    assert _ids(_result_of(_rank(order_by=order_by), records)) == ["e", "a", "c", "d", "b"]
    order_by = [{"field": "g", "direction": "desc"}, {"field": "s", "direction": "asc"}]
    assert _ids(_result_of(_rank(order_by=order_by), records)) == ["b", "d", "c", "a", "e"]


TIES = [
    {"id": "a", "s": 1},
    {"id": "b", "s": 2},
    {"id": "c", "s": 1},
    {"id": "d", "s": 2},
    {"id": "e", "s": 1},
]


@pytest.mark.parametrize(
    ("order_by", "expected"),
    [(ASC_S, ["a", "c", "e", "b", "d"]), (DESC_S, ["b", "d", "a", "c", "e"])],
    ids=["asc", "desc"],
)
def test_records_equal_on_every_field_keep_their_source_order(
    order_by: list[dict[str, Any]], expected: list[str]
) -> None:
    assert _ids(_result_of(_rank(order_by=order_by), TIES)) == expected


@pytest.mark.parametrize("direction", ["asc", "desc"])
def test_records_all_equal_keep_their_source_order(direction: str) -> None:
    records = [{"id": name, "s": 4} for name in ("q", "a", "z", "m")]
    order_by = [{"field": "s", "direction": direction}]
    assert _ids(_result_of(_rank(order_by=order_by), records)) == ["q", "a", "z", "m"]


def test_a_dotted_field_reads_the_nested_field() -> None:
    records = [
        {"id": "a", "item": {"score": 4}},
        {"id": "b", "item": {"score": 9}},
        {"id": "c", "item": {"score": 1}},
    ]
    order_by = [{"field": "item.score", "direction": "desc"}]
    result = _result_of(_rank(order_by=order_by), records)
    assert result == [records[1], records[0], records[2]]


def test_string_fields_order_as_strings() -> None:
    records = [{"id": "pear"}, {"id": "apple"}, {"id": "fig"}]
    order_by = [{"field": "id", "direction": "asc"}]
    assert _ids(_result_of(_rank(order_by=order_by), records)) == ["apple", "fig", "pear"]


# === criterion 4: absent and null sort last ========================================

GAPS = [
    {"id": "a", "s": 2, "t": 0},
    {"id": "b", "t": 1},
    {"id": "c", "s": None, "t": 3},
    {"id": "d", "s": 5, "t": 0},
    {"id": "e", "t": 2},
]


@pytest.mark.parametrize(
    ("order_by", "expected"),
    [(ASC_S, ["a", "d", "b", "c", "e"]), (DESC_S, ["d", "a", "b", "c", "e"])],
    ids=["asc", "desc"],
)
def test_absent_and_null_come_last_in_source_order(
    order_by: list[dict[str, Any]], expected: list[str]
) -> None:
    assert _ids(_result_of(_rank(order_by=order_by), GAPS)) == expected


@pytest.mark.parametrize("direction", ["asc", "desc"])
def test_a_later_field_decides_between_records_with_no_value(direction: str) -> None:
    order_by = [
        {"field": "s", "direction": direction},
        {"field": "t", "direction": "desc"},
    ]
    head = ["a", "d"] if direction == "asc" else ["d", "a"]
    assert _ids(_result_of(_rank(order_by=order_by), GAPS)) == [*head, "c", "e", "b"]


def test_a_missing_nested_field_comes_last() -> None:
    records = [
        {"id": "a", "item": {}},
        {"id": "b", "item": {"score": 1}},
        {"id": "c"},
        {"id": "d", "item": {"score": 3}},
    ]
    order_by = [{"field": "item.score", "direction": "desc"}]
    assert _ids(_result_of(_rank(order_by=order_by), records)) == ["d", "b", "a", "c"]


# === criterion 5: k ================================================================

FIVE = [
    {"id": "a", "s": 4},
    {"id": "b", "s": 9},
    {"id": "c", "s": 1},
    {"id": "d", "s": 7},
    {"id": "e", "s": 3},
]


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (2, ["b", "d"]),
        (9, ["b", "d", "a", "e", "c"]),
        (5, ["b", "d", "a", "e", "c"]),
        (1, ["b"]),
        (_ABSENT, ["b", "d", "a", "e", "c"]),
    ],
    ids=["k-2", "k-9", "k-5", "k-1", "no-k"],
)
def test_k_keeps_the_first_k_of_the_ranking(k: Any, expected: list[str]) -> None:
    assert _ids(_result_of(_rank(order_by=DESC_S, k=k), FIVE)) == expected


def test_the_t10_leaderboard_keeps_three_with_the_tie_broken_by_article_id() -> None:
    result = _result_of(_rank(order_by=LEADERBOARD_ORDER, k=3), ROWS)
    assert result == LEADERBOARD
    assert [row["article_id"] for row in result] == ["a1", "a2", "a3"]


# === criterion 6: incomparable values fail the invocation ==========================


@pytest.mark.parametrize(
    "records",
    [
        [{"weight": 1}, {"weight": "2"}],
        [{"weight": "a"}, {"weight": 2.5}],
        [{"weight": 1}, {"weight": {"x": 1}}],
        [{"weight": 1}, {"weight": [1, 2]}],
        [{"weight": {"x": 1}}],
        [{"weight": [1]}],
        [{"weight": "a"}, {"weight": ["a"]}],
    ],
    ids=[
        "number-and-string",
        "string-and-float",
        "number-and-mapping",
        "number-and-list",
        "only-a-mapping",
        "only-a-list",
        "string-and-list",
    ],
)
def test_an_incomparable_field_fails_the_invocation_naming_the_field(
    records: list[dict[str, Any]],
) -> None:
    order_by = [{"field": "weight", "direction": "asc"}]
    executor = _build([_rank(order_by=order_by, writes=[{"output": "summary"}])])
    invocation = _invocation({"records": records}, allow=["state.records"])
    _assert_invocation_fails(executor, invocation, ORDER_INVALID, "weight")


def test_an_incomparable_second_field_fails_the_invocation() -> None:
    records = [{"s": 1, "weight": 1}, {"s": 2, "weight": "heavy"}]
    order_by = [{"field": "s", "direction": "asc"}, {"field": "weight", "direction": "asc"}]
    executor = _build([_rank(order_by=order_by, writes=[{"output": "summary"}])])
    invocation = _invocation({"records": records}, allow=["state.records"])
    _assert_invocation_fails(executor, invocation, ORDER_INVALID, "weight")


@pytest.mark.parametrize(
    ("direction", "expected"),
    [("asc", ["b", "d", "a", "c"]), ("desc", ["a", "c", "b", "d"])],
)
def test_booleans_rank_as_numbers_and_stay_booleans(direction: str, expected: list[str]) -> None:
    records = [
        {"id": "a", "f": True},
        {"id": "b", "f": False},
        {"id": "c", "f": True},
        {"id": "d", "f": False},
    ]
    order_by = [{"field": "f", "direction": direction}]
    result = _result_of(_rank(order_by=order_by), records)
    assert _ids(result) == expected
    for record in result:
        assert isinstance(record["f"], bool), record
    assert result == [next(r for r in records if r["id"] == i) for i in expected]


def test_integers_and_floats_rank_numerically() -> None:
    records = [
        {"id": "a", "s": 2},
        {"id": "b", "s": 1.5},
        {"id": "c", "s": 10},
        {"id": "d", "s": -0.5},
        {"id": "e", "s": 2.0},
    ]
    result = _result_of(_rank(order_by=ASC_S), records)
    assert _ids(result) == ["d", "b", "a", "e", "c"]
    assert result[2]["s"] == 2 and isinstance(result[2]["s"], int)
    assert isinstance(result[3]["s"], float)


def test_absent_and_null_do_not_make_a_field_incomparable() -> None:
    records = [{"id": "a", "s": "x"}, {"id": "b", "s": None}, {"id": "c"}, {"id": "d", "s": "w"}]
    assert _ids(_result_of(_rank(order_by=ASC_S), records)) == ["d", "a", "b", "c"]


# === criterion 7: records that take no part ========================================


def test_entries_that_are_not_mappings_take_no_part() -> None:
    records = [
        {"id": "a", "s": 2},
        "not-a-record",
        7,
        None,
        ["s", 0],
        {"id": "b", "s": 1},
    ]
    assert _result_of(_rank(order_by=ASC_S), records) == [{"id": "b", "s": 1}, {"id": "a", "s": 2}]


ACTIONS = [
    {"id": "a", "action": "follow", "score": 3},
    {"id": "b", "action": "ignore", "score": 9},
    {"id": "c", "action": "follow", "score": 5},
    {"id": "d", "action": "share", "score": 8},
    {"id": "e", "action": "follow", "score": 1},
    {"id": "f", "action": "follow", "score": 4},
]
SCORE_DESC = [{"field": "score", "direction": "desc"}]
FOLLOW = {"path": "record.action", "op": "eq", "value": "follow"}


def test_where_ranks_only_matching_records() -> None:
    result = _result_of(_rank(order_by=SCORE_DESC, where=FOLLOW), ACTIONS)
    assert _ids(result) == ["c", "f", "a", "e"]


def test_k_counts_only_records_passing_where() -> None:
    result = _result_of(_rank(order_by=SCORE_DESC, where=FOLLOW, k=2), ACTIONS)
    assert _ids(result) == ["c", "f"]


@pytest.mark.parametrize(
    ("phase", "expected"),
    [(2, ["b", "d", "c", "f", "a", "e"]), (1, [])],
    ids=["phase-matches", "phase-differs"],
)
def test_a_protocol_phase_predicate_applies_to_every_record(
    phase: int, expected: list[str]
) -> None:
    where = {"path": "protocol.phase", "op": "eq", "value": 2}
    result = _result_of(_rank(order_by=SCORE_DESC, where=where), ACTIONS, phase=phase)
    assert _ids(result) == expected


def test_a_context_key_named_record_does_not_replace_the_current_record() -> None:
    # A state named ``record``, admitted bare, lands at the namespace key ``record``.
    # Were it read, every record would pass (its action is follow) or none would.
    executor = _build([_rank(order_by=SCORE_DESC, where=FOLLOW, writes=[{"output": "summary"}])])
    for shadow in ({"action": "follow", "score": 100}, {"action": "ignore"}):
        state = {"records": ACTIONS, "record": shadow}
        result = _run(executor, state, allow=["state.records", "record"])
        assert _ids(_summary(result)) == ["c", "f", "a", "e"]


# === criterion 8: the source =======================================================


def test_the_source_may_be_the_values_of_a_mapping() -> None:
    records = {
        "r3": {"id": "r3", "s": 2},
        "r1": {"id": "r1", "s": 1},
        "r2": {"id": "r2", "s": 2},
    }
    assert _ids(_result_of(_rank(order_by=DESC_S), records)) == ["r3", "r2", "r1"]


def test_the_source_may_be_an_earlier_aggregate() -> None:
    records = [
        {"g": "a", "v": 2},
        {"g": "b", "v": 5},
        {"g": "c", "v": 1},
        {"g": "a", "v": 3},
        {"g": "c", "v": 9},
    ]
    executor = _build(
        [
            _aggregate(
                id="totals",
                group_by="g",
                aggregates=[{"name": "n", "op": "count"}, {"name": "t", "op": "sum", "field": "v"}],
            ),
            _rank(
                source="result:totals",
                order_by=[
                    {"field": "t", "direction": "desc"},
                    {"field": "key", "direction": "asc"},
                ],
                k=2,
                writes=[{"output": "summary"}],
            ),
        ]
    )
    result = _run(executor, {"records": records})
    assert _summary(result) == [{"key": "c", "n": 2, "t": 10}, {"key": "a", "n": 2, "t": 5}]


def test_the_source_may_be_an_earlier_route() -> None:
    items = [
        {"id": "a", "s": 1},
        {"id": "b", "s": 2},
        {"id": "c", "s": 4},
    ]
    links = {"a": ["u1"], "b": ["u2"], "c": ["u1"]}
    executor = _build(
        [
            {
                "op": "route",
                "id": "seen",
                "from": "state.items",
                "item_key": "id",
                "relation": {"from": "state.links", "keyed_by": "item"},
            },
            _rank(source="result:seen", order_by=DESC_S, writes=[{"output": "summary"}]),
        ]
    )
    result = _run(
        executor,
        {"items": items, "links": links},
        allow=["state.items", "state.links"],
        actors=("u1",),
    )
    assert _summary(result) == [{"id": "c", "s": 4}, {"id": "a", "s": 1}]


def test_a_later_rank_reads_exactly_the_earlier_rank_result() -> None:
    executor = _build(
        [
            _rank(op_id="first", order_by=DESC_S, k=3),
            _rank(
                op_id="second",
                source="result:first",
                order_by=[{"field": "id", "direction": "desc"}],
                writes=[{"output": "summary"}],
            ),
        ]
    )
    result = _run(executor, {"records": FIVE})
    # first is b, d, a (the three highest); second orders those by id descending.
    assert _summary(result) == [FIVE[3], FIVE[1], FIVE[0]]


def test_a_later_aggregate_reads_exactly_the_rank_result() -> None:
    records = [
        {"id": "a", "g": "x", "s": 4},
        {"id": "b", "g": "y", "s": 9},
        {"id": "c", "g": "x", "s": 1},
        {"id": "d", "g": "x", "s": 7},
    ]
    executor = _build(
        [
            _rank(op_id="top", order_by=DESC_S, k=2),
            {
                "op": "aggregate",
                "id": "count",
                "from": "result:top",
                "group_by": "g",
                "aggregates": [{"name": "n", "op": "count"}],
                "writes": [{"output": "summary"}],
            },
        ]
    )
    result = _run(executor, {"records": records})
    # top is b (y) then d (x): groups in first-seen order of the ranking.
    assert _summary(result) == [{"key": "y", "n": 1}, {"key": "x", "n": 1}]


def test_an_intermediate_rank_writes_nothing() -> None:
    executor = _build(
        [
            _rank(op_id="first", order_by=DESC_S),
            _rank(op_id="second", source="result:first", k=1, writes=[{"output": "summary"}]),
        ]
    )
    result = _run(executor, {"records": FIVE})
    assert _thaw(result.outputs) == {"summary": [FIVE[2]]}
    assert _thaw(result.state_effects) in ([], {}, None)


@pytest.mark.parametrize("value", [7, "records"], ids=["number", "string"])
def test_a_source_that_is_not_a_collection_fails_the_invocation(value: Any) -> None:
    executor = _build([_rank(writes=[{"output": "summary"}])])
    invocation = _invocation({"records": value}, allow=["state.records"])
    try:
        result = executor.execute(invocation)
    except Exception:  # noqa: BLE001 - raising fails the attempt
        return
    assert result.status == "failed", result


# === criterion 9: an unadmitted path reads as missing ==============================


def test_an_unadmitted_condition_factor_matches_no_record() -> None:
    where = {"path": "condition.factors.f", "op": "eq", "value": "high"}
    executor = _build(
        [
            _rank(
                order_by=SCORE_DESC,
                where=where,
                writes=[{"output": "summary"}, {"state": "ranking", "op": "set"}],
            )
        ]
    )
    condition = {"factors": {"f": "high"}}
    state = {"records": ACTIONS}
    denied = _run(executor, state, allow=["state.records"], condition=condition)
    assert _thaw(denied.outputs) == {"summary": []}
    assert _effects(denied) == [{"field": "ranking", "op": "set", "value": []}]
    admitted = _run(executor, state, allow=["state.records", "condition"], condition=condition)
    expected = [ACTIONS[1], ACTIONS[3], ACTIONS[2], ACTIONS[5], ACTIONS[0], ACTIONS[4]]
    assert _thaw(admitted.outputs) == {"summary": expected}
    assert _effects(admitted) == [{"field": "ranking", "op": "set", "value": expected}]


@pytest.mark.parametrize(
    ("source", "allow"),
    [
        ("state.records", ["state.counter"]),
        ("inputs.records", ["state.records"]),
        ("missing.records", ["state.records"]),
    ],
    ids=["state-not-admitted", "inputs-not-admitted", "missing-state-not-admitted"],
)
def test_an_unadmitted_source_gives_no_records(source: str, allow: list[str]) -> None:
    executor = _build(
        [
            _rank(
                source=source,
                order_by=SCORE_DESC,
                writes=[{"output": "summary"}, {"state": "ranking", "op": "set"}],
            )
        ]
    )
    state = {"records": ACTIONS, "counter": 1}
    inputs = {"records": ACTIONS, "state": state}
    result = _run(executor, state, allow=allow, inputs=inputs)
    assert _thaw(result.outputs) == {"summary": []}
    assert _effects(result) == [{"field": "ranking", "op": "set", "value": []}]


def test_an_admitted_inputs_source_is_read() -> None:
    executor = _build(
        [_rank(source="inputs.records", order_by=SCORE_DESC, k=2, writes=[{"output": "summary"}])]
    )
    result = _run(executor, {}, allow=["inputs.records"], inputs={"records": ACTIONS})
    assert _ids(_summary(result)) == ["b", "d"]


# === criterion 10: empty matches write [] ==========================================


@pytest.mark.parametrize(
    ("state", "where"),
    [
        ({}, None),
        ({"records": None}, None),
        ({"records": []}, None),
        ({"records": {}}, None),
        ({"records": ACTIONS}, {"path": "record.action", "op": "eq", "value": "none"}),
        ({"records": ["x", 3, None]}, None),
    ],
    ids=["nothing", "null", "empty-list", "empty-mapping", "none-pass-where", "no-mapping"],
)
def test_an_empty_rank_writes_an_empty_list_to_each_destination(
    state: dict[str, Any], where: dict[str, Any] | None
) -> None:
    executor = _build(
        [
            _rank(
                order_by=SCORE_DESC,
                k=3,
                where=where,
                writes=[
                    {"output": "summary"},
                    {"state": "ranking", "op": "set"},
                    {"state": "by-actor", "op": "put", "key": "actor"},
                ],
            )
        ]
    )
    result = _run(executor, state, actors=("u1",))
    assert _thaw(result.outputs) == {"summary": []}
    effects = sorted(_effects(result), key=lambda effect: effect["field"])
    assert effects == [
        {"field": "by-actor", "op": "put", "key": "u1", "value": []},
        {"field": "ranking", "op": "set", "value": []},
    ]


def test_an_empty_rank_replaces_the_states_in_a_run(tmp_path: Path) -> None:
    states = [
        {"id": "records", "value_type": "array", "initial": [{"id": "a", "s": 1}]},
        {"id": "ranking", "value_type": "array", "initial": [{"id": "old"}]},
        {"id": "by-actor", "value_type": "object", "initial": {"u1": [{"id": "old"}]}},
        {"id": "counter", "value_type": "integer", "initial": 0},
    ]
    operations = [
        _rank(
            where={"path": "record.s", "op": "gt", "value": 5},
            writes=[
                {"output": "summary"},
                {"state": "ranking", "op": "set"},
                {"state": "by-actor", "op": "put", "key": "actor"},
            ],
        )
    ]
    process = _settle_process(
        operations,
        actors=("u1",),
        state_effects=(
            {"field": "ranking", "op": "set"},
            {"field": "by-actor", "op": "put", "key": "actor"},
        ),
    )
    runner = _Service(tmp_path, [process], states=states)
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        state = runner.state()
        assert state["ranking"] == []
        assert state["by-actor"] == {"u1": []}
        (instance,) = runner.instances("summary")
        assert instance["value"] == []
    finally:
        runner.close()


# === criterion 11: a failed invocation commits nothing =============================


def test_a_failing_later_rank_commits_nothing_of_the_invocation(tmp_path: Path) -> None:
    records = [{"id": "a", "s": 1, "mixed": 1}, {"id": "b", "s": 2, "mixed": "two"}]
    states = [
        {"id": "records", "value_type": "array", "initial": records},
        {"id": "ranking", "value_type": "array", "initial": [{"id": "old"}]},
        *DOMAIN_STATES[2:],
    ]
    operations = [
        _rank(
            op_id="first",
            order_by=DESC_S,
            writes=[{"output": "summary"}, {"state": "ranking", "op": "set"}],
        ),
        _rank(
            op_id="second",
            order_by=[{"field": "mixed", "direction": "asc"}],
            writes=[{"output": "summary"}],
        ),
    ]
    tick = {
        "id": "tick",
        "executor": {
            "mode": "state-transition",
            "parameters": {"operations": [{"op": "increment", "state": "counter", "value": 1}]},
        },
        "context_policy": "ctx",
        "trigger": {"phase": 0},
        "state_effects": [{"field": "counter", "op": "increment"}],
    }
    settle = _settle_process(operations, dependencies={"after": ["tick"]})
    runner = _Service(tmp_path, [tick, settle], states=states)
    try:
        run = runner.execute()
        assert run["status"] == "failed", run
        failed = [
            event
            for event in runner.events()
            if event.get("process_id") == "settle" and event.get("kind") == "process_failed"
        ]
        assert failed, runner.events()
        assert failed[-1].get("classification") == "executor_exception", failed[-1]
        state = runner.state()
        assert state["ranking"] == [{"id": "old"}]
        assert runner.instances("summary") == []
        # The process before it committed, as today.
        assert state["counter"] == 1
    finally:
        runner.close()


# === criterion 12: the T2 worked example ===========================================

T2_RECORDS = [
    {"id": "r1", "label": "a", "weight": 2},
    {"id": "r2", "label": "b", "weight": 5},
    {"id": "r3", "label": "c", "weight": 1},
]
T2_STATES: list[dict[str, Any]] = [
    {"id": "records", "value_type": "array", "initial": T2_RECORDS},
    {"id": "links", "value_type": "object", "initial": {"a": ["r1", "r2"], "b": ["r2"], "c": []}},
    {
        "id": "signals",
        "value_type": "array",
        "initial": [
            {"label": "b", "weight": 4},
            {"label": "a", "weight": 3},
            {"label": "c", "weight": 9},
            {"label": "a", "weight": 2},
            {"label": "b", "weight": 1},
        ],
    },
    {"id": "chosen-by-actor", "value_type": "object", "initial": {}},
]
# The note's policy also lists ``condition.factors.mode`` and ``protocol.phase``. The
# package declares no factor, so the first is left out as the Issue allows; the
# compiler at 2c01c30 refuses the second (CONTEXT_ALLOW_UNRESOLVED), and the
# invocation namespace carries ``protocol.phase`` without it, so it is left out too.
T2_VISIBILITY = [
    {
        "id": "selection-context",
        "allow": ["state.records", "state.links", "state.signals"],
    }
]
T2_PROCESS: dict[str, Any] = {
    "id": "select-and-rank",
    "actors": {"source": "records", "id_field": "id"},
    "trigger": {"phase": 1, "repeat": True},
    "context_policy": "selection-context",
    "executor": {
        "mode": "operations",
        "parameters": {
            "operations": [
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
        },
    },
    "outputs": [
        {"artifact_type": "selected-records", "schema_ref": "selected-schema"},
        {"artifact_type": "group-totals", "schema_ref": "totals-schema"},
        {"artifact_type": "ranked-items", "schema_ref": "ranked-schema"},
    ],
    "state_effects": [{"field": "chosen-by-actor", "op": "put", "key": "actor"}],
}
T2_SELECTED = {
    "r1": [T2_RECORDS[0]],
    "r2": [T2_RECORDS[0], T2_RECORDS[1]],
    "r3": [],
}
T2_TOTALS = [{"key": "b", "count": 2, "total": 5}, {"key": "a", "count": 2, "total": 5}]
T2_TOP = [{"key": "a", "count": 2, "total": 5}, {"key": "b", "count": 2, "total": 5}]


def test_the_t2_worked_example_runs_as_one_chain(tmp_path: Path) -> None:
    runner = _Service(
        tmp_path,
        [T2_PROCESS],
        end=1,
        states=T2_STATES,
        artifacts=("selected-records", "group-totals", "ranked-items"),
        visibility=T2_VISIBILITY,
        schemas=("selected-schema", "totals-schema", "ranked-schema"),
    )
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        expected = {
            "selected-records": T2_SELECTED,
            "group-totals": {actor: T2_TOTALS for actor in ("r1", "r2", "r3")},
            "ranked-items": {actor: T2_TOP for actor in ("r1", "r2", "r3")},
        }
        for artifact, by_actor in expected.items():
            instances = [i for i in runner.instances(artifact) if i["phase"] == 1]
            assert sorted(tuple(i["actors"]) for i in instances) == [("r1",), ("r2",), ("r3",)], (
                artifact,
                instances,
            )
            for instance in instances:
                (actor,) = instance["actors"]
                assert instance["value"] == by_actor[actor], (artifact, actor, instance)
        assert runner.state()["chosen-by-actor"] == T2_SELECTED
    finally:
        runner.close()


# === criterion 13: whole round, no actors ==========================================


def test_a_process_with_no_actors_sets_the_whole_state_to_the_ranking(tmp_path: Path) -> None:
    operations = [
        _rank(
            order_by=LEADERBOARD_ORDER,
            k=3,
            writes=[{"state": "ranking", "op": "set"}, {"output": "summary"}],
        )
    ]
    process = _settle_process(operations, actors=None)
    assert "actors" not in process
    runner = _Service(tmp_path, [process], end=0)
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        assert runner.state()["ranking"] == LEADERBOARD
        (instance,) = runner.instances("summary")
        assert instance["value"] == LEADERBOARD
        assert instance["actors"] == []
    finally:
        runner.close()


def test_a_process_with_no_actors_runs_once_per_round(tmp_path: Path) -> None:
    operations = [
        _rank(
            order_by=LEADERBOARD_ORDER,
            writes=[{"state": "ranking", "op": "set"}, {"output": "summary"}],
        )
    ]
    runner = _Service(tmp_path, [_settle_process(operations)], end=1)
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        instances = runner.instances("summary")
        assert sorted(instance["phase"] for instance in instances) == [0, 1]
        full = [ROWS[1], ROWS[3], ROWS[0], ROWS[2], ROWS[4]]
        for instance in instances:
            assert instance["value"] == full
            assert instance["actors"] == []
        assert runner.state()["ranking"] == full
    finally:
        runner.close()


# === criterion 15: README ==========================================================


def test_the_readme_names_the_three_core_operations() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    bullets = re.findall(r"^- `operations` —.*$", text, re.MULTILINE)
    assert len(bullets) == 1, bullets
    assert "The core operations are `route | aggregate | rank`." in bullets[0]
    assert "The operations are `set | increment | append | add-relation | remove-relation`" in text
