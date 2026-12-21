"""An operations list can hold ``op: aggregate`` (Issue #405).

The second part of the core-operations milestone: ``aggregate`` filters a
collection of records by an optional ``where``, groups them by one field and
computes named aggregates (``count``, ``sum``, ``mean``, ``min``, ``max``), as
the design note ``docs/plans/2026-12-15-core-operations-design.md`` states in
T3 and T4. It keeps #403's boundary: it reads only through the authorised
context and writes only the declared outputs and states, in T7's two shapes.

The entry points are the ones the Issue names: the runtime constants
``CORE_OPERATIONS`` and ``STATE_TRANSITION_OPS``, ``OperationsExecutor`` built
from the binding's parameters and the process declaration and run on a
``ProcessInvocation`` whose context ``ContextEngine.build`` made, and a
``GenesisService`` run of a compiled package with no executor override and no
provider. ``_evaluate_condition`` is read only as the oracle criterion 9 names.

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
AGGREGATE_INVALID = "OPERATION_AGGREGATE_INVALID"
PREDICATE_INVALID = "OPERATION_PREDICATE_INVALID"
RESULT_UNKNOWN = "OPERATION_RESULT_UNKNOWN"

ALL_FIVE = [
    {"name": "n", "op": "count"},
    {"name": "total", "op": "sum", "field": "v"},
    {"name": "avg", "op": "mean", "field": "v"},
    {"name": "low", "op": "min", "field": "v"},
    {"name": "high", "op": "max", "field": "v"},
]


# --- helpers ----------------------------------------------------------------------


def _thaw(value: Any) -> Any:
    """A plain copy of a (possibly frozen) runtime value."""
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _aggregate(
    *,
    op_id: str | None = "summary",
    source: Any = "state.records",
    group_by: Any = "g",
    aggregates: Any = None,
    where: Any = None,
    writes: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "op": "aggregate",
        "from": source,
        "group_by": group_by,
        "aggregates": aggregates if aggregates is not None else [{"name": "n", "op": "count"}],
    }
    if op_id is not None:
        operation["id"] = op_id
    if where is not None:
        operation["where"] = where
    if writes is not None:
        operation["writes"] = writes
    operation.update(extra)
    return operation


def _build(
    operations: list[dict[str, Any]],
    *,
    outputs: tuple[str, ...] = ("summary",),
    state_effects: tuple[dict[str, Any], ...] = (
        {"field": "totals", "op": "set"},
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
    """The result of one aggregate over ``records``, written to the output."""
    executor = _build([{**operation, "writes": [{"output": "summary"}]}])
    return _summary(_run(executor, {"records": records}, **invocation))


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


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


# --- a compiled package run through the service -----------------------------------

# T10's settle row: one record per reader response, booleans summed per article.
RESPONSES = [
    {"article_id": "a2", "liked": True, "commented": False, "read_through": True},
    {"article_id": "a1", "liked": False, "commented": True, "read_through": True},
    {"article_id": "a2", "liked": True, "commented": True, "read_through": False},
]
SETTLE_AGGREGATES = [
    {"name": "responses", "op": "count"},
    {"name": "likes", "op": "sum", "field": "liked"},
    {"name": "comments", "op": "sum", "field": "commented"},
    {"name": "reads", "op": "sum", "field": "read_through"},
]
SETTLED = [
    {"key": "a2", "responses": 2, "likes": 2, "comments": 1, "reads": 1},
    {"key": "a1", "responses": 1, "likes": 0, "comments": 1, "reads": 1},
]

DOMAIN_STATES: list[dict[str, Any]] = [
    {"id": "records", "value_type": "array", "initial": RESPONSES},
    {"id": "totals", "value_type": "array", "initial": []},
    {"id": "by-actor", "value_type": "object", "initial": {}},
    {"id": "counter", "value_type": "integer", "initial": 0},
]


def _package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    end: int = 0,
    states: list[dict[str, Any]] | None = None,
) -> Path:
    source = root / "pkg"
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": "aggregate-study"}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "aggregate study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": states if states is not None else DOMAIN_STATES,
            "artifacts": [{"id": "summary"}],
            "visibility": [{"id": "ctx", "allow": ["state.records", "state.counter"]}],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": end}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": processes},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    (source / "schemas").mkdir()
    (source / "schemas" / "summary-schema.yaml").write_text("type: array\n")
    return source


def _settle_process(
    operations: list[dict[str, Any]],
    *,
    actors: Any = None,
    outputs: tuple[str, ...] = ("summary",),
    state_effects: tuple[dict[str, Any], ...] = ({"field": "totals", "op": "set"},),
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
        process["actors"] = list(actors)
        process["information_timing"] = {"mode": "sequential"}
    process.update(extra)
    return process


class _Service:
    """A workspace with one compiled package, run offline with no executor override."""

    def __init__(self, tmp_path: Path, processes: list[dict[str, Any]], **package: Any):
        from genesis.service import GenesisService

        workspace = tmp_path / "ws"
        workspace.mkdir()
        source = _package(workspace, processes, **package)
        self.service = GenesisService(workspace)
        self.build = self.service.compile_study(source, "builds/agg")
        self.run_id = "agg-run"
        self.service.create_run(
            {"id": self.run_id, "study_id": "aggregate-study", "build": self.build["path"]}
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


def test_core_operations_are_route_aggregate_and_rank() -> None:
    from genesis.runtime import CORE_OPERATIONS

    assert CORE_OPERATIONS == ("route", "aggregate", "rank")


def test_state_transition_ops_are_unchanged() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS

    assert STATE_TRANSITION_OPS == ("set", "increment", "append", "add-relation", "remove-relation")


def test_building_accepts_a_valid_aggregate() -> None:
    _build(
        [
            _aggregate(
                aggregates=ALL_FIVE,
                where={"path": "record.action", "op": "eq", "value": "follow"},
                writes=[{"output": "summary"}, {"state": "totals", "op": "set"}],
            )
        ]
    )


@pytest.mark.parametrize("op", ["set", "sample"])
def test_building_still_refuses_an_op_outside_core_operations(op: str) -> None:
    operations = [{**_aggregate(writes=[{"output": "summary"}]), "op": op}]
    with pytest.raises(ValueError, match="OPERATION_UNKNOWN") as raised:
        _build(operations)
    assert op in str(raised.value)


# === criterion 2: build checks =====================================================


def _without(key: str) -> dict[str, Any]:
    operation = _aggregate(writes=[{"output": "summary"}])
    del operation[key]
    return operation


BUILD_REFUSALS: list[tuple[str, dict[str, Any], str]] = [
    ("from-missing", _without("from"), PARAMETERS_INVALID),
    ("from-number", _aggregate(source=5, writes=[{"output": "summary"}]), PARAMETERS_INVALID),
    ("from-list", _aggregate(source=["a"], writes=[{"output": "summary"}]), PARAMETERS_INVALID),
    ("group-by-missing", _without("group_by"), AGGREGATE_INVALID),
    ("group-by-number", _aggregate(group_by=5, writes=[{"output": "summary"}]), AGGREGATE_INVALID),
    (
        "group-by-dotdot",
        _aggregate(group_by="item..id", writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    (
        "group-by-absolute",
        _aggregate(group_by="/item", writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    ("group-by-empty", _aggregate(group_by="", writes=[{"output": "summary"}]), AGGREGATE_INVALID),
    ("aggregates-missing", _without("aggregates"), AGGREGATE_INVALID),
    (
        "aggregates-empty",
        _aggregate(aggregates=[], writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    (
        "aggregates-mapping",
        _aggregate(aggregates={"name": "n", "op": "count"}, writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    (
        "aggregate-not-a-mapping",
        _aggregate(aggregates=["count"], writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    (
        "aggregate-name-missing",
        _aggregate(aggregates=[{"op": "count"}], writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    (
        "aggregate-name-repeated",
        _aggregate(
            aggregates=[{"name": "n", "op": "count"}, {"name": "n", "op": "sum", "field": "v"}],
            writes=[{"output": "summary"}],
        ),
        AGGREGATE_INVALID,
    ),
    (
        "aggregate-named-key",
        _aggregate(aggregates=[{"name": "key", "op": "count"}], writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    (
        "aggregate-op-unknown",
        _aggregate(
            aggregates=[{"name": "mid", "op": "median", "field": "v"}],
            writes=[{"output": "summary"}],
        ),
        AGGREGATE_INVALID,
    ),
    (
        "aggregate-op-missing",
        _aggregate(aggregates=[{"name": "n", "field": "v"}], writes=[{"output": "summary"}]),
        AGGREGATE_INVALID,
    ),
    *[
        (
            f"{op}-without-field",
            _aggregate(aggregates=[{"name": "x", "op": op}], writes=[{"output": "summary"}]),
            AGGREGATE_INVALID,
        )
        for op in ("sum", "mean", "min", "max")
    ],
    (
        "where-two-combinators",
        _aggregate(
            where={
                "all": [{"path": "record.a", "op": "truthy"}],
                "any": [{"path": "record.b", "op": "truthy"}],
            },
            writes=[{"output": "summary"}],
        ),
        PREDICATE_INVALID,
    ),
    (
        "where-unknown-operator",
        _aggregate(
            where={"path": "record.a", "op": "like", "value": "x"}, writes=[{"output": "summary"}]
        ),
        PREDICATE_INVALID,
    ),
    (
        "where-empty-all",
        _aggregate(where={"all": []}, writes=[{"output": "summary"}]),
        PREDICATE_INVALID,
    ),
    (
        "where-unsafe-path",
        _aggregate(
            where={"path": "record..a", "op": "eq", "value": 1}, writes=[{"output": "summary"}]
        ),
        PREDICATE_INVALID,
    ),
    (
        "where-not-a-mapping",
        _aggregate(where=["record.a"], writes=[{"output": "summary"}]),
        PREDICATE_INVALID,
    ),
]


@pytest.mark.parametrize(
    ("operation", "code"),
    [(operation, code) for _id, operation, code in BUILD_REFUSALS],
    ids=[case_id for case_id, _operation, _code in BUILD_REFUSALS],
)
def test_building_refuses_a_malformed_aggregate(operation: dict[str, Any], code: str) -> None:
    with pytest.raises(ValueError, match=code):
        _build([operation])


@pytest.mark.parametrize(
    "operations",
    [
        [_aggregate(op_id="first", source="result:nowhere", writes=[{"output": "summary"}])],
        [_aggregate(op_id="self", source="result:self", writes=[{"output": "summary"}])],
        [
            _aggregate(op_id="early", source="result:later"),
            _aggregate(op_id="later", writes=[{"output": "summary"}]),
        ],
    ],
    ids=["unknown", "self", "forward"],
)
def test_building_refuses_an_aggregate_reading_no_earlier_result(
    operations: list[dict[str, Any]],
) -> None:
    referenced = next(
        operation["from"] for operation in operations if operation["from"].startswith("result:")
    )
    with pytest.raises(ValueError, match=RESULT_UNKNOWN) as raised:
        _build(operations)
    assert referenced.split(":", 1)[1] in str(raised.value)


def test_building_refuses_an_aggregate_writing_an_undeclared_output() -> None:
    with pytest.raises(ValueError, match="OPERATION_WRITE_UNDECLARED"):
        _build([_aggregate(writes=[{"output": "elsewhere"}])])


# === criterion 3: groups in first-seen order =======================================


def test_groups_come_in_first_seen_order() -> None:
    records = [{"g": "b", "v": 1}, {"g": "a", "v": 2}, {"g": "b", "v": 3}]
    result = _result_of(
        _aggregate(
            aggregates=[{"name": "n", "op": "count"}, {"name": "t", "op": "sum", "field": "v"}]
        ),
        records,
    )
    assert result == [{"key": "b", "n": 2, "t": 4}, {"key": "a", "n": 1, "t": 2}]


def test_a_dotted_group_by_reads_the_nested_field() -> None:
    records = [
        {"item": {"id": "x"}, "v": 1},
        {"item": {"id": "y"}, "v": 2},
        {"item": {"id": "x"}, "v": 5},
    ]
    result = _result_of(
        _aggregate(group_by="item.id", aggregates=[{"name": "t", "op": "sum", "field": "v"}]),
        records,
    )
    assert result == [{"key": "x", "t": 6}, {"key": "y", "t": 2}]


def test_numeric_group_values_are_kept_as_keys() -> None:
    records = [{"g": 2}, {"g": 1}, {"g": 2}]
    assert _result_of(_aggregate(), records) == [{"key": 2, "n": 2}, {"key": 1, "n": 1}]


# === criterion 4: the five aggregates ==============================================


def test_the_five_aggregates_on_fixed_records() -> None:
    records = [
        {"g": "a", "v": 4},
        {"g": "b", "v": 10},
        {"g": "a", "v": 1},
        {"g": "a", "v": 7},
        {"g": "b", "v": -2.5},
    ]
    result = _result_of(_aggregate(aggregates=ALL_FIVE), records)
    assert result == [
        {"key": "a", "n": 3, "total": 12, "avg": 4, "low": 1, "high": 7},
        {"key": "b", "n": 2, "total": 7.5, "avg": 3.75, "low": -2.5, "high": 10},
    ]


def test_a_dotted_field_reads_the_nested_field() -> None:
    records = [{"g": "a", "m": {"v": 2}}, {"g": "a", "m": {"v": 6}}]
    aggregates = [
        {"name": "total", "op": "sum", "field": "m.v"},
        {"name": "avg", "op": "mean", "field": "m.v"},
        {"name": "low", "op": "min", "field": "m.v"},
        {"name": "high", "op": "max", "field": "m.v"},
    ]
    result = _result_of(_aggregate(aggregates=aggregates), records)
    assert result == [{"key": "a", "total": 8, "avg": 4, "low": 2, "high": 6}]


def test_an_absent_or_null_field_is_skipped_but_counted() -> None:
    records = [
        {"g": "a", "v": 2},
        {"g": "a"},
        {"g": "a", "v": None},
        {"g": "a", "v": 6},
    ]
    result = _result_of(_aggregate(aggregates=ALL_FIVE), records)
    # mean is over the two values read, not the four records.
    assert result == [{"key": "a", "n": 4, "total": 8, "avg": 4, "low": 2, "high": 6}]


# === criterion 5: booleans and other values ========================================


def test_a_boolean_field_reads_as_one_or_zero() -> None:
    records = [{"g": "a", "v": True}, {"g": "a", "v": False}, {"g": "a", "v": True}]
    (group,) = _result_of(_aggregate(aggregates=ALL_FIVE), records)
    assert group["key"] == "a"
    assert group["n"] == 3
    assert group["total"] == 2
    assert group["avg"] == pytest.approx(2 / 3)
    assert group["low"] == 0
    assert group["high"] == 1
    for name in ("total", "avg", "low", "high"):
        assert _is_number(group[name]), (name, group[name])


def test_the_t10_settle_row_sums_boolean_responses() -> None:
    result = _result_of(_aggregate(group_by="article_id", aggregates=SETTLE_AGGREGATES), RESPONSES)
    assert result == SETTLED
    for group in result:
        for name in ("likes", "comments", "reads"):
            assert _is_number(group[name]), (name, group[name])


@pytest.mark.parametrize("bad", ["3", {"x": 1}, [1, 2]], ids=["string", "mapping", "list"])
@pytest.mark.parametrize("op", ["sum", "mean", "min", "max"])
def test_a_non_numeric_field_fails_the_invocation_naming_the_aggregate(op: str, bad: Any) -> None:
    executor = _build(
        [
            _aggregate(
                aggregates=[{"name": "odd_total", "op": op, "field": "weight"}],
                writes=[{"output": "summary"}],
            )
        ]
    )
    records = [{"g": "a", "weight": 1}, {"g": "a", "weight": bad}]
    invocation = _invocation({"records": records}, allow=["state.records"])
    _assert_invocation_fails(executor, invocation, "odd_total", "weight")


# === criterion 6: a group with no value ============================================


def test_a_group_with_no_value_has_sum_zero_and_null_mean_min_max() -> None:
    records = [{"g": "a", "v": 3}, {"g": "b"}, {"g": "b", "v": None}]
    result = _result_of(_aggregate(aggregates=ALL_FIVE), records)
    assert result == [
        {"key": "a", "n": 1, "total": 3, "avg": 3, "low": 3, "high": 3},
        {"key": "b", "n": 2, "total": 0, "avg": None, "low": None, "high": None},
    ]


# === criterion 7: records that take no part ========================================


def test_records_without_a_group_value_or_not_mappings_take_no_part() -> None:
    records = [
        {"g": "a", "v": 1},
        {"v": 100},
        {"g": None, "v": 100},
        "not-a-record",
        7,
        None,
        ["g", "a"],
        {"g": "a", "v": 2},
    ]
    result = _result_of(_aggregate(aggregates=ALL_FIVE), records)
    assert result == [{"key": "a", "n": 2, "total": 3, "avg": 1.5, "low": 1, "high": 2}]


@pytest.mark.parametrize("bad", [{"id": "a"}, ["a"]], ids=["mapping", "list"])
def test_a_group_value_that_is_a_mapping_or_a_list_fails_the_invocation(bad: Any) -> None:
    executor = _build([_aggregate(writes=[{"output": "summary"}])])
    invocation = _invocation({"records": [{"g": "a"}, {"g": bad}]}, allow=["state.records"])
    try:
        result = executor.execute(invocation)
    except Exception:  # noqa: BLE001 - raising fails the attempt
        return
    assert result.status == "failed", result


# === criterion 8: the source =======================================================


def test_the_source_may_be_the_values_of_a_mapping() -> None:
    records = {"r3": {"g": "b", "v": 1}, "r1": {"g": "a", "v": 2}, "r2": {"g": "b", "v": 3}}
    result = _result_of(_aggregate(aggregates=[{"name": "t", "op": "sum", "field": "v"}]), records)
    assert result == [{"key": "b", "t": 4}, {"key": "a", "t": 2}]


def test_the_source_may_be_an_earlier_route() -> None:
    items = [
        {"id": "a", "kind": "x", "v": 1},
        {"id": "b", "kind": "y", "v": 2},
        {"id": "c", "kind": "x", "v": 4},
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
            _aggregate(
                source="result:seen",
                group_by="kind",
                aggregates=[{"name": "n", "op": "count"}, {"name": "t", "op": "sum", "field": "v"}],
                writes=[{"output": "summary"}],
            ),
        ]
    )
    result = _run(
        executor,
        {"items": items, "links": links},
        allow=["state.items", "state.links"],
        actors=("u1",),
    )
    # Only u1's routed items a and c, both of kind x.
    assert _summary(result) == [{"key": "x", "n": 2, "t": 5}]


def test_a_later_operation_reads_exactly_the_aggregate_result() -> None:
    records = [{"g": "b"}, {"g": "a"}, {"g": "b"}, {"g": "c"}]
    executor = _build(
        [
            _aggregate(op_id="first"),
            _aggregate(
                op_id="second",
                source="result:first",
                group_by="n",
                aggregates=[{"name": "groups", "op": "count"}],
                writes=[{"output": "summary"}],
            ),
        ]
    )
    result = _run(executor, {"records": records})
    # first is [{key: b, n: 2}, {key: a, n: 1}, {key: c, n: 1}]; second groups it by n.
    assert _summary(result) == [{"key": 2, "groups": 1}, {"key": 1, "groups": 2}]


def test_an_intermediate_aggregate_writes_nothing_and_the_final_one_writes_its_result() -> None:
    records = [{"g": "b"}, {"g": "a"}, {"g": "b"}]
    executor = _build(
        [
            _aggregate(op_id="first"),
            _aggregate(
                op_id="second",
                source="result:first",
                group_by="key",
                aggregates=[{"name": "t", "op": "sum", "field": "n"}],
                writes=[{"output": "summary"}],
            ),
        ]
    )
    result = _run(executor, {"records": records})
    assert _thaw(result.outputs) == {"summary": [{"key": "b", "t": 2}, {"key": "a", "t": 1}]}
    assert _thaw(result.state_effects) in ([], {}, None)


@pytest.mark.parametrize("value", [7, "records"], ids=["number", "string"])
def test_a_source_that_is_not_a_collection_fails_the_invocation(value: Any) -> None:
    executor = _build([_aggregate(writes=[{"output": "summary"}])])
    invocation = _invocation({"records": value}, allow=["state.records"])
    try:
        result = executor.execute(invocation)
    except Exception:  # noqa: BLE001 - raising fails the attempt
        return
    assert result.status == "failed", result


# === criterion 9: records filtered by where ========================================

ACTIONS = [
    {"g": "a", "action": "follow", "score": 3, "flag": True},
    {"g": "b", "action": "ignore", "score": 9, "flag": False},
    {"g": "a", "action": "ignore", "score": 1, "flag": True},
    {"g": "c", "action": "follow", "score": 5, "flag": None},
    {"g": "a", "action": "follow", "score": 8},
    {"g": "b", "action": "share", "score": 4, "flag": True},
]


def test_where_keeps_only_matching_records() -> None:
    where = {"path": "record.action", "op": "eq", "value": "follow"}
    result = _result_of(
        _aggregate(
            where=where,
            aggregates=[{"name": "n", "op": "count"}, {"name": "t", "op": "sum", "field": "score"}],
        ),
        ACTIONS,
    )
    # b has no follow record, so it does not appear.
    assert result == [{"key": "a", "n": 2, "t": 11}, {"key": "c", "n": 1, "t": 5}]


WHERES = {
    "ne": {"path": "record.action", "op": "ne", "value": "ignore"},
    "gt": {"path": "record.score", "op": "gt", "value": 3},
    "in": {"path": "record.action", "op": "in", "value": ["share", "ignore"]},
    "truthy": {"path": "record.flag", "op": "truthy"},
    "all": {
        "all": [
            {"path": "record.action", "op": "eq", "value": "follow"},
            {"path": "record.score", "op": "gt", "value": 4},
        ]
    },
    "any": {
        "any": [
            {"path": "record.action", "op": "eq", "value": "share"},
            {"path": "record.score", "op": "lt", "value": 2},
        ]
    },
    "not": {"not": {"path": "record.flag", "op": "truthy"}},
}


@pytest.mark.parametrize("where", list(WHERES.values()), ids=list(WHERES))
def test_where_agrees_with_the_rule_grammar_on_the_record(where: dict[str, Any]) -> None:
    from genesis.runtime import _evaluate_condition

    passing = [record for record in ACTIONS if _evaluate_condition(where, {"record": record})]
    expected: dict[str, dict[str, Any]] = {}
    for record in passing:
        group = expected.setdefault(record["g"], {"key": record["g"], "n": 0, "t": 0})
        group["n"] += 1
        group["t"] += record["score"]
    assert passing, "the case should keep some records"
    assert len(passing) < len(ACTIONS), "the case should drop some records"
    result = _result_of(
        _aggregate(
            where=where,
            aggregates=[{"name": "n", "op": "count"}, {"name": "t", "op": "sum", "field": "score"}],
        ),
        ACTIONS,
    )
    assert result == list(expected.values())


def test_a_where_no_record_passes_gives_an_empty_result() -> None:
    where = {"path": "record.action", "op": "eq", "value": "nothing"}
    assert _result_of(_aggregate(where=where), ACTIONS) == []


# === criterion 10: a namespace path in where =======================================


@pytest.mark.parametrize(
    ("phase", "expected"),
    [(2, [{"key": "a", "n": 3}, {"key": "b", "n": 2}, {"key": "c", "n": 1}]), (1, [])],
    ids=["phase-matches", "phase-differs"],
)
def test_a_protocol_phase_predicate_applies_to_every_record(
    phase: int, expected: list[dict[str, Any]]
) -> None:
    where = {"path": "protocol.phase", "op": "eq", "value": 2}
    assert _result_of(_aggregate(where=where), ACTIONS, phase=phase) == expected


@pytest.mark.parametrize(("open_", "count"), [(True, 3), (False, 0)], ids=["open", "closed"])
def test_an_admitted_state_predicate_applies_to_every_record(open_: bool, count: int) -> None:
    where = {
        "all": [
            {"path": "state.open", "op": "truthy"},
            {"path": "record.action", "op": "eq", "value": "follow"},
        ]
    }
    executor = _build([_aggregate(where=where, writes=[{"output": "summary"}])])
    result = _run(
        executor, {"records": ACTIONS, "open": open_}, allow=["state.records", "state.open"]
    )
    assert sum(group["n"] for group in _summary(result)) == count


def test_a_context_key_named_record_does_not_replace_the_current_record() -> None:
    # A state named ``record``, admitted bare, lands at the namespace key ``record``.
    # Were it read, every record would pass (its action is follow) or none would.
    where = {"path": "record.action", "op": "eq", "value": "follow"}
    executor = _build([_aggregate(where=where, writes=[{"output": "summary"}])])
    state = {"records": ACTIONS, "record": {"action": "follow", "g": "z"}}
    result = _run(executor, state, allow=["state.records", "record"])
    assert _summary(result) == [{"key": "a", "n": 2}, {"key": "c", "n": 1}]
    state = {"records": ACTIONS, "record": {"action": "ignore"}}
    result = _run(executor, state, allow=["state.records", "record"])
    assert _summary(result) == [{"key": "a", "n": 2}, {"key": "c", "n": 1}]


# === criterion 11: an unadmitted path reads as missing =============================


def test_an_unadmitted_condition_factor_matches_no_record() -> None:
    where = {"path": "condition.factors.f", "op": "eq", "value": "high"}
    executor = _build(
        [
            _aggregate(
                where=where,
                writes=[{"output": "summary"}, {"state": "totals", "op": "set"}],
            )
        ]
    )
    condition = {"factors": {"f": "high"}}
    state = {"records": ACTIONS}
    denied = _run(executor, state, allow=["state.records"], condition=condition)
    assert _thaw(denied.outputs) == {"summary": []}
    assert _effects(denied) == [{"field": "totals", "op": "set", "value": []}]
    admitted = _run(executor, state, allow=["state.records", "condition"], condition=condition)
    expected = [{"key": "a", "n": 3}, {"key": "b", "n": 2}, {"key": "c", "n": 1}]
    assert _thaw(admitted.outputs) == {"summary": expected}
    assert _effects(admitted) == [{"field": "totals", "op": "set", "value": expected}]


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
            _aggregate(
                source=source,
                writes=[{"output": "summary"}, {"state": "totals", "op": "set"}],
            )
        ]
    )
    state = {"records": ACTIONS, "counter": 1}
    inputs = {"records": ACTIONS, "state": state}
    result = _run(executor, state, allow=allow, inputs=inputs)
    assert _thaw(result.outputs) == {"summary": []}
    assert _effects(result) == [{"field": "totals", "op": "set", "value": []}]


def test_an_admitted_inputs_source_is_read() -> None:
    executor = _build([_aggregate(source="inputs.records", writes=[{"output": "summary"}])])
    result = _run(executor, {}, allow=["inputs.records"], inputs={"records": ACTIONS})
    assert _summary(result) == [{"key": "a", "n": 3}, {"key": "b", "n": 2}, {"key": "c", "n": 1}]


# === criterion 12: empty matches write [] ==========================================


@pytest.mark.parametrize(
    ("state", "where"),
    [
        ({}, None),
        ({"records": []}, None),
        ({"records": {}}, None),
        ({"records": ACTIONS}, {"path": "record.action", "op": "eq", "value": "none"}),
        ({"records": [{"v": 1}, {"g": None}, "x"]}, None),
    ],
    ids=["nothing", "empty-list", "empty-mapping", "none-pass-where", "no-group-value"],
)
def test_an_empty_aggregate_writes_an_empty_list_to_each_destination(
    state: dict[str, Any], where: dict[str, Any] | None
) -> None:
    executor = _build(
        [
            _aggregate(
                where=where,
                writes=[
                    {"output": "summary"},
                    {"state": "totals", "op": "set"},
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
        {"field": "totals", "op": "set", "value": []},
    ]


def test_an_empty_aggregate_replaces_the_states_in_a_run(tmp_path: Path) -> None:
    states = [
        {"id": "records", "value_type": "array", "initial": [{"v": 1}]},
        {"id": "totals", "value_type": "array", "initial": [{"key": "old", "n": 9}]},
        {"id": "by-actor", "value_type": "object", "initial": {"u1": [{"key": "old"}]}},
        {"id": "counter", "value_type": "integer", "initial": 0},
    ]
    operations = [
        _aggregate(
            writes=[
                {"output": "summary"},
                {"state": "totals", "op": "set"},
                {"state": "by-actor", "op": "put", "key": "actor"},
            ]
        )
    ]
    process = _settle_process(
        operations,
        actors=("u1",),
        state_effects=(
            {"field": "totals", "op": "set"},
            {"field": "by-actor", "op": "put", "key": "actor"},
        ),
    )
    runner = _Service(tmp_path, [process], states=states)
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        state = runner.state()
        assert state["totals"] == []
        assert state["by-actor"] == {"u1": []}
        (instance,) = runner.instances("summary")
        assert instance["value"] == []
    finally:
        runner.close()


# === criterion 13: a failed invocation commits nothing =============================


def test_a_failing_later_aggregate_commits_nothing_of_the_invocation(tmp_path: Path) -> None:
    records = [{"article_id": "a1", "liked": True, "note": "text"}]
    states = [{"id": "records", "value_type": "array", "initial": records}, *DOMAIN_STATES[1:]]
    operations = [
        _aggregate(
            op_id="first",
            group_by="article_id",
            aggregates=[{"name": "likes", "op": "sum", "field": "liked"}],
            writes=[{"output": "summary"}, {"state": "totals", "op": "set"}],
        ),
        _aggregate(
            op_id="second",
            group_by="article_id",
            aggregates=[{"name": "notes", "op": "sum", "field": "note"}],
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
        assert state["totals"] == []
        assert runner.instances("summary") == []
        # The process before it committed, as today.
        assert state["counter"] == 1
    finally:
        runner.close()


# === criteria 14 and 15: the two shapes of T7 ======================================


def test_a_process_with_no_actors_runs_once_per_round_and_sets_a_whole_state(
    tmp_path: Path,
) -> None:
    operations = [
        _aggregate(
            group_by="article_id",
            aggregates=SETTLE_AGGREGATES,
            writes=[{"state": "totals", "op": "set"}, {"output": "summary"}],
        )
    ]
    process = _settle_process(operations, actors=None)
    assert "actors" not in process
    runner = _Service(tmp_path, [process], end=1)
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        assert runner.state()["totals"] == SETTLED
        instances = runner.instances("summary")
        assert sorted(instance["phase"] for instance in instances) == [0, 1]
        for instance in instances:
            assert instance["value"] == SETTLED
            assert instance["actors"] == []
    finally:
        runner.close()


def test_a_process_over_two_actors_puts_each_actors_result(tmp_path: Path) -> None:
    operations = [
        _aggregate(
            group_by="article_id",
            aggregates=SETTLE_AGGREGATES,
            writes=[{"state": "by-actor", "op": "put", "key": "actor"}, {"output": "summary"}],
        )
    ]
    process = _settle_process(
        operations,
        actors=("u1", "u2"),
        state_effects=({"field": "by-actor", "op": "put", "key": "actor"},),
    )
    runner = _Service(tmp_path, [process])
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        assert runner.state()["by-actor"] == {"u1": SETTLED, "u2": SETTLED}
        instances = runner.instances("summary")
        assert sorted(tuple(instance["actors"]) for instance in instances) == [("u1",), ("u2",)]
        for instance in instances:
            assert instance["value"] == SETTLED
    finally:
        runner.close()


# === criterion 17: README ==========================================================


def test_the_readme_names_route_aggregate_and_rank_as_the_core_operations() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    bullets = re.findall(r"^- `operations` —.*$", text, re.MULTILINE)
    assert len(bullets) == 1, bullets
    assert "The core operations are `route | aggregate | rank`." in bullets[0]
    assert "The operations are `set | increment | append | add-relation | remove-relation`" in text
