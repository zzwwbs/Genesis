"""A package binds a process to ``executor: {mode: operations}`` and it runs (Issue #403).

The first part of the core-operations milestone: the operations executor with
``route``, built by the runtime from the package's binding and the process
declaration. It reads only through the process's authorised context and writes
only the outputs and states, with their op and key, that the process declares
(the design note ``docs/plans/2026-12-15-core-operations-design.md``, T2, T3,
T6 and T7).

The entry points are the ones the Issue names: ``ExecutorBinding``, the runtime
constants ``CORE_OPERATIONS`` and ``STATE_TRANSITION_OPS``, the operations
executor ``OperationsExecutor`` built from the binding's parameters and the
process declaration and run on a ``ProcessInvocation`` (whose context is built
by ``ContextEngine.build``), and a ``GenesisService`` run of a compiled package
with no executor override and no provider.

Every name the slice adds is imported inside the test that uses it, so this
file collects before the slice exists.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

ACTOR_REQUIRED = "OPERATION_ACTOR_REQUIRED"
UNDECLARED = "OPERATION_WRITE_UNDECLARED"

ITEMS = [
    {"id": "a", "label": "alpha", "meta": {"score": 1, "tag": "x"}},
    {"id": "b", "label": "beta", "meta": {"score": 2, "tag": "y"}},
    {"id": "c", "label": "gamma"},
]

# Keyed by item, listed out of source order so that source order is visible.
LINKS_BY_ITEM = {"c": ["u1"], "b": ["u2"], "a": ["u2", "u1"]}
# Keyed by actor, the item keys out of source order.
LINKS_BY_ACTOR = {"u1": ["c", "a"], "u2": ["b"]}


# --- helpers ----------------------------------------------------------------------


def _thaw(value: Any) -> Any:
    """A plain copy of a (possibly frozen) runtime value."""
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _route(
    *,
    op_id: str | None = "picked",
    source: str = "state.items",
    relation_from: str = "state.links",
    keyed_by: str = "item",
    item_key: str = "id",
    writes: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "op": "route",
        "from": source,
        "item_key": item_key,
        "relation": {"from": relation_from, "keyed_by": keyed_by},
    }
    if op_id is not None:
        operation["id"] = op_id
    if writes is not None:
        operation["writes"] = writes
    relation_extra = extra.pop("relation", None)
    if relation_extra:
        operation["relation"].update(relation_extra)
    operation.update(extra)
    return operation


def _declaration(
    operations: Any,
    *,
    outputs: tuple[str, ...] = ("selected",),
    state_effects: tuple[dict[str, Any], ...] = ({"field": "chosen", "op": "put", "key": "actor"},),
    parameters: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(parameters, process declaration) as the service hands them to the executor."""
    params = parameters if parameters is not None else {"operations": operations}
    process = {
        "id": "select",
        "context_policy": "ctx",
        "executor": {"mode": "operations", "parameters": params},
        "outputs": [
            {"artifact_type": artifact, "schema_ref": f"{artifact}-schema"} for artifact in outputs
        ],
        "state_effects": [dict(effect) for effect in state_effects],
    }
    return params, process


def _build(operations: Any, **declaration: Any) -> Any:
    from genesis.runtime import OperationsExecutor

    parameters, process = _declaration(operations, **declaration)
    return OperationsExecutor(parameters, process)


def _invocation(
    state: Mapping[str, Any],
    *,
    allow: list[str],
    actors: tuple[str, ...] = ("u1",),
    inputs: Mapping[str, Any] | None = None,
) -> Any:
    """An invocation whose context ``ContextEngine.build`` made for ``allow``."""
    from genesis.runtime import ContextEngine, ProcessInvocation

    base = ProcessInvocation(
        "select-1",
        "run-1",
        "select",
        actor_ids=actors,
        inputs=dict(inputs or {}),
    )
    envelope = ContextEngine({"ctx": {"allow": allow}}).build("ctx", base, state)
    return dataclasses.replace(base, context=envelope)


def _effects(result: Any) -> list[dict[str, Any]]:
    effects = _thaw(result.state_effects)
    assert isinstance(effects, list), effects
    return effects


def _run(
    executor: Any,
    state: Mapping[str, Any],
    *,
    allow: list[str] | None = None,
    actors: tuple[str, ...] = ("u1",),
    inputs: Mapping[str, Any] | None = None,
) -> Any:
    invocation = _invocation(
        state,
        allow=allow if allow is not None else ["state.items", "state.links"],
        actors=actors,
        inputs=inputs,
    )
    result = executor.execute(invocation)
    assert getattr(result, "status", "succeeded") == "succeeded", result
    return result


def _selected(result: Any, artifact: str = "selected") -> Any:
    return _thaw(result.outputs[artifact])


def _assert_invocation_fails(executor: Any, invocation: Any, code: str) -> None:
    """The invocation fails: it raises, or returns a failed result, naming ``code``."""
    try:
        result = executor.execute(invocation)
    except Exception as exc:  # noqa: BLE001 - any raised failure fails the attempt
        assert code in str(exc), str(exc)
        return
    assert result.status == "failed", result
    assert code in json.dumps(_thaw(result.metadata), default=str), result.metadata


# --- a compiled package run through the service -----------------------------------

DOMAIN_STATES: list[dict[str, Any]] = [
    {"id": "items", "value_type": "array", "initial": ITEMS},
    {"id": "links", "value_type": "object", "initial": LINKS_BY_ITEM},
    {"id": "chosen", "value_type": "object", "initial": {}},
    {"id": "log", "value_type": "object", "initial": {}},
    {"id": "picked", "value_type": "array", "initial": []},
    {"id": "other-state", "value_type": "object", "initial": {}},
    {"id": "counter", "value_type": "integer", "initial": 0},
    {"id": "amount", "value_type": "number", "initial": 7},
]


def _package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    end: int = 1,
    states: list[dict[str, Any]] | None = None,
) -> Path:
    source = root / "pkg"
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": "operations-study"}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "operations study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": states if states is not None else DOMAIN_STATES,
            "artifacts": [{"id": "selected"}, {"id": "other-records"}],
            "visibility": [
                {
                    "id": "ctx",
                    "allow": ["state.items", "state.links", "state.amount", "state.counter"],
                }
            ],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": end}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": processes},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    (source / "schemas").mkdir()
    for schema in ("selected-schema", "other-records-schema"):
        (source / "schemas" / f"{schema}.yaml").write_text("type: array\n")
    return source


def _select_process(
    operations: list[dict[str, Any]],
    *,
    actors: Any = ("u1", "u2"),
    timing: str | None = "sequential",
    outputs: tuple[str, ...] = ("selected",),
    state_effects: tuple[dict[str, Any], ...] = ({"field": "chosen", "op": "put", "key": "actor"},),
    **extra: Any,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": "select",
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
    if timing is not None:
        process["information_timing"] = {"mode": timing}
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
        self.build = self.service.compile_study(source, "builds/ops")
        self.run_id = "ops-run"
        self.service.create_run(
            {"id": self.run_id, "study_id": "operations-study", "build": self.build["path"]}
        )

    def execute(self) -> dict[str, Any]:
        return self.service.execute_run(self.run_id)

    def state(self) -> dict[str, Any]:
        history = self.service.persistence.list_state_history(self.run_id)
        return history[-1][1] if history else {}

    def state_versions(self) -> int:
        return len(self.service.persistence.list_state_history(self.run_id))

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


def _compile_refused(
    tmp_path: Path, processes: list[dict[str, Any]], code: str, *names: str
) -> None:
    """Compiling the package is refused naming ``code``: no build is written, no run created.

    Issue #409: a ``mode: operations`` process that writes what it does not
    declare no longer compiles, so the refusal comes from ``compile_study``
    rather than from building the run's executors.
    """
    from genesis.compiler import ValidationIssue
    from genesis.service import GenesisService

    workspace = tmp_path / "ws"
    workspace.mkdir()
    source = _package(workspace, processes, end=0)
    service = GenesisService(workspace)
    try:
        with pytest.raises(ValidationIssue) as raised:
            service.compile_study(source, "builds/ops")
        found = [issue for issue in raised.value.issues if issue.code == code]
        assert found, str(raised.value)
        for name in names:
            assert any(name in issue.message for issue in found), (name, str(raised.value))
        assert not (workspace / "builds" / "ops").exists()
        assert service.persistence.list_study_builds() == []
        assert service.list_runs() == []
    finally:
        service.close()


# === criterion 1: the binding ======================================================


def test_the_binding_accepts_the_operations_mode_with_its_list() -> None:
    from genesis.specification.models import ExecutorBinding

    operations = [_route(writes=[{"output": "selected"}])]
    binding = ExecutorBinding.model_validate(
        {"mode": "operations", "parameters": {"operations": operations}}
    )
    dumped = binding.model_dump(mode="json")
    assert dumped == {
        "mode": "operations",
        "model_profile": None,
        "extension_ref": None,
        "parameters": {"operations": operations},
    }


@pytest.mark.parametrize(
    "parameters",
    [{}, {"operations": []}, {"operations": "route"}],
    ids=["no-list", "empty-list", "not-a-list"],
)
def test_the_binding_does_not_require_the_list(parameters: dict[str, Any]) -> None:
    from genesis.specification.models import ExecutorBinding

    binding = ExecutorBinding.model_validate({"mode": "operations", "parameters": parameters})
    assert binding.mode == "operations"
    assert binding.parameters == parameters


# === criterion 2: the constants ====================================================


def test_core_operations_are_the_three_operations() -> None:
    from genesis.runtime import CORE_OPERATIONS

    assert CORE_OPERATIONS == ("route", "aggregate", "rank")


def test_state_transition_ops_are_unchanged() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS

    assert STATE_TRANSITION_OPS == ("set", "increment", "append", "add-relation", "remove-relation")


# === criterion 3: what the executor refuses when it is built =======================


@pytest.mark.parametrize(
    "parameters",
    [{}, {"operations": []}, {"operations": "route"}, {"operations": {"op": "route"}}],
    ids=["missing", "empty", "a-string", "a-mapping"],
)
def test_building_refuses_a_missing_empty_or_non_list_operations(
    parameters: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="operations"):
        _build(None, parameters=parameters)


@pytest.mark.parametrize("op", ["set", "sample"])
def test_building_refuses_an_op_outside_core_operations(op: str) -> None:
    operations = [{**_route(writes=[{"output": "selected"}]), "op": op}]
    with pytest.raises(ValueError, match=op):
        _build(operations)


def test_building_refuses_two_operations_with_one_id() -> None:
    operations = [
        _route(op_id="twice"),
        _route(op_id="twice", writes=[{"output": "selected"}]),
    ]
    with pytest.raises(ValueError, match="twice"):
        _build(operations)


@pytest.mark.parametrize(
    "operations",
    [
        [_route(op_id="first", source="result:nowhere", writes=[{"output": "selected"}])],
        [_route(op_id="first", relation_from="result:nowhere", writes=[{"output": "selected"}])],
        [_route(op_id="self", source="result:self", writes=[{"output": "selected"}])],
        [_route(op_id="self", relation_from="result:self", writes=[{"output": "selected"}])],
        [
            _route(op_id="early", source="result:later"),
            _route(op_id="later", writes=[{"output": "selected"}]),
        ],
        [
            _route(op_id="early", relation_from="result:later"),
            _route(op_id="later", writes=[{"output": "selected"}]),
        ],
    ],
    ids=[
        "from-unknown",
        "relation-from-unknown",
        "from-self",
        "relation-from-self",
        "from-forward",
        "relation-from-forward",
    ],
)
def test_building_refuses_a_result_reference_to_no_earlier_operation(
    operations: list[dict[str, Any]],
) -> None:
    referenced = next(
        value
        for operation in operations
        for value in (operation["from"], operation["relation"]["from"])
        if value.startswith("result:")
    )
    with pytest.raises(ValueError, match=referenced.split(":", 1)[1]):
        _build(operations)


def test_building_accepts_a_reference_to_an_earlier_operation() -> None:
    operations = [
        _route(op_id="first"),
        _route(op_id="second", source="result:first", writes=[{"output": "selected"}]),
    ]
    _build(operations)


# === criterion 4: the service builds the executor from the package ================


def test_the_service_builds_and_runs_an_operations_process(tmp_path: Path) -> None:
    operations = [
        _route(
            select=["id"],
            writes=[{"output": "selected"}, {"state": "chosen", "op": "put", "key": "actor"}],
        )
    ]
    runner = _Service(tmp_path, [_select_process(operations)], end=0)
    try:
        assert runner.execute()["status"] == "completed"
        assert runner.state()["chosen"] == {
            "u1": [{"id": "a"}, {"id": "c"}],
            "u2": [{"id": "a"}, {"id": "b"}],
        }
        by_actor = {tuple(i["actors"]): i["value"] for i in runner.instances("selected")}
        assert by_actor == {
            ("u1",): [{"id": "a"}, {"id": "c"}],
            ("u2",): [{"id": "a"}, {"id": "b"}],
        }
    finally:
        runner.close()


# === criterion 5: route keyed by item ==============================================


def test_route_by_item_selects_in_source_order_from_a_mapping_relation() -> None:
    executor = _build([_route(writes=[{"output": "selected"}])])
    result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM})
    assert _selected(result) == [ITEMS[0], ITEMS[2]]
    other = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM}, actors=("u2",))
    assert _selected(other) == [ITEMS[0], ITEMS[1]]


def test_route_by_item_reads_a_relation_of_records_with_id_and_list_fields() -> None:
    links = [
        {"item": "c", "readers": ["u1"]},
        {"item": "b", "readers": ["u2"]},
        {"item": "a", "readers": ["u2", "u1"]},
    ]
    executor = _build(
        [
            _route(
                relation={"id_field": "item", "list_field": "readers"},
                writes=[{"output": "selected"}],
            )
        ]
    )
    result = _run(executor, {"items": ITEMS, "links": links})
    assert _selected(result) == [ITEMS[0], ITEMS[2]]


def test_route_by_item_with_the_default_id_field() -> None:
    links = [{"id": "c", "readers": ["u1"]}, {"id": "a", "readers": ["u1"]}]
    executor = _build([_route(relation={"list_field": "readers"}, writes=[{"output": "selected"}])])
    result = _run(executor, {"items": ITEMS, "links": links})
    assert _selected(result) == [ITEMS[0], ITEMS[2]]


def test_route_matches_on_item_key_not_on_the_item_id() -> None:
    links = {"gamma": ["u1"], "alpha": ["u1"]}
    executor = _build([_route(item_key="label", writes=[{"output": "selected"}])])
    result = _run(executor, {"items": ITEMS, "links": links})
    assert _selected(result) == [ITEMS[0], ITEMS[2]]


def test_route_select_copies_named_fields_at_their_paths() -> None:
    executor = _build(
        [
            _route(
                select=["id", "meta.score", "meta.missing", "absent"],
                writes=[{"output": "selected"}],
            )
        ]
    )
    result = _run(executor, {"items": ITEMS, "links": {"a": ["u1"], "c": ["u1"]}})
    assert _selected(result) == [{"id": "a", "meta": {"score": 1}}, {"id": "c"}]


def test_route_without_select_copies_the_whole_item() -> None:
    executor = _build([_route(writes=[{"output": "selected"}])])
    result = _run(executor, {"items": ITEMS, "links": {"b": ["u1"]}})
    assert _selected(result) == [ITEMS[1]]


def test_route_reads_the_values_of_a_mapping_source() -> None:
    items = {"k-c": ITEMS[2], "k-a": ITEMS[0], "k-b": ITEMS[1]}
    executor = _build([_route(writes=[{"output": "selected"}])])
    result = _run(executor, {"items": items, "links": {"a": ["u1"], "c": ["u1"]}})
    assert _selected(result) == [ITEMS[2], ITEMS[0]]


# === criterion 6: route keyed by actor; the acting actor; chaining =================


def test_route_by_actor_selects_in_source_order_from_a_mapping_relation() -> None:
    executor = _build([_route(keyed_by="actor", writes=[{"output": "selected"}])])
    result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ACTOR})
    assert _selected(result) == [ITEMS[0], ITEMS[2]]
    other = _run(executor, {"items": ITEMS, "links": LINKS_BY_ACTOR}, actors=("u2",))
    assert _selected(other) == [ITEMS[1]]


def test_route_by_actor_reads_a_relation_of_records() -> None:
    links = [{"user": "u2", "follows": ["b"]}, {"user": "u1", "follows": ["c", "a"]}]
    executor = _build(
        [
            _route(
                keyed_by="actor",
                relation={"id_field": "user", "list_field": "follows"},
                writes=[{"output": "selected"}],
            )
        ]
    )
    result = _run(executor, {"items": ITEMS, "links": links})
    assert _selected(result) == [ITEMS[0], ITEMS[2]]


@pytest.mark.parametrize("keyed_by", ["item", "actor"])
@pytest.mark.parametrize("actors", [(), ("u1", "u2")], ids=["no-actor", "two-actors"])
def test_route_needs_exactly_one_acting_actor(keyed_by: str, actors: tuple[str, ...]) -> None:
    executor = _build([_route(keyed_by=keyed_by, writes=[{"output": "selected"}])])
    links = LINKS_BY_ITEM if keyed_by == "item" else LINKS_BY_ACTOR
    invocation = _invocation(
        {"items": ITEMS, "links": links}, allow=["state.items", "state.links"], actors=actors
    )
    _assert_invocation_fails(executor, invocation, ACTOR_REQUIRED)


def test_a_second_route_reads_exactly_the_first_result() -> None:
    executor = _build(
        [
            _route(op_id="first", select=["id", "label"]),
            _route(op_id="second", source="result:first", writes=[{"output": "selected"}]),
        ]
    )
    result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM})
    # The second sees the first's projected records, not the state's whole items.
    assert _selected(result) == [{"id": "a", "label": "alpha"}, {"id": "c", "label": "gamma"}]


def test_a_route_relation_may_be_an_earlier_result() -> None:
    relation_records = [
        {"id": "a", "readers": ["u1"]},
        {"id": "b", "readers": ["u2"]},
        {"id": "c", "readers": ["u1"]},
    ]
    executor = _build(
        [
            # u1's edges: the relation records keyed to u1 in ``edges`` (a and b).
            _route(op_id="edges", source="state.records", relation_from="state.edges"),
            _route(
                op_id="second",
                relation_from="result:edges",
                relation={"list_field": "readers"},
                writes=[{"output": "selected"}],
            ),
        ]
    )
    state = {"items": ITEMS, "records": relation_records, "edges": {"a": ["u1"], "b": ["u1"]}}
    result = _run(executor, state, allow=["state.items", "state.records", "state.edges"])
    # Only a: b's readers do not include u1, and c is not in the earlier result.
    assert _selected(result) == [ITEMS[0]]


# === criteria 7 and 8: only declared writes =======================================


def test_building_refuses_an_undeclared_output() -> None:
    operations = [_route(writes=[{"output": "selected"}, {"output": "other-records"}])]
    with pytest.raises(ValueError, match=UNDECLARED) as raised:
        _build(operations, outputs=("selected",))
    assert "other-records" in str(raised.value)


def test_building_accepts_declared_outputs() -> None:
    operations = [_route(writes=[{"output": "selected"}, {"output": "other-records"}])]
    _build(operations, outputs=("selected", "other-records"))


def test_compiling_a_package_writing_an_undeclared_output_is_refused(tmp_path: Path) -> None:
    operations = [
        _route(
            writes=[
                {"output": "selected"},
                {"state": "chosen", "op": "put", "key": "actor"},
                {"output": "other-records"},
            ]
        )
    ]
    _compile_refused(
        tmp_path, [_select_process(operations, outputs=("selected",))], UNDECLARED, "other-records"
    )


def test_without_a_check_the_commit_path_stores_an_undeclared_output(tmp_path: Path) -> None:
    """The defect the review reproduced: ``_put_declared_artifacts`` stores any catalogued
    output, declared or not, so the operations executor must refuse it itself.

    An executor that returns ``other-records`` for a process declaring only
    ``selected`` -- an operations executor without the declared-write check --
    gets both stored.
    """
    from genesis.runtime import ProcessResult

    process = _select_process([], outputs=("selected",), state_effects=())
    process["executor"] = {"mode": "deterministic", "supplied_at_run_time": True}

    class Unchecked:
        def execute(self, invocation: Any) -> Any:
            return ProcessResult(outputs={"selected": [ITEMS[0]], "other-records": [ITEMS[1]]})

    runner = _Service(tmp_path, [process], end=0)
    try:
        runner.service.execute_run(runner.run_id, executor_overrides={"select": Unchecked()})
        assert runner.instances("other-records"), "the commit path refused it after all"
    finally:
        runner.close()


UNDECLARED_STATE_WRITES = [
    ({"state": "chosen", "op": "set"}, "chosen", "set"),
    ({"state": "chosen", "op": "append", "key": "actor"}, "chosen", "append"),
    ({"state": "chosen", "op": "put"}, "chosen", "put"),
    ({"state": "other-state", "op": "put", "key": "actor"}, "other-state", "put"),
]
UNDECLARED_STATE_IDS = ["set-for-put", "append-for-put", "put-without-key", "undeclared-state"]


@pytest.mark.parametrize(
    ("write", "state", "op"), UNDECLARED_STATE_WRITES, ids=UNDECLARED_STATE_IDS
)
def test_building_refuses_an_undeclared_state_op_or_key(
    write: dict[str, Any], state: str, op: str
) -> None:
    operations = [_route(writes=[{"output": "selected"}, write])]
    with pytest.raises(ValueError, match=UNDECLARED) as raised:
        _build(operations)
    message = str(raised.value)
    assert state in message, message
    assert op in message, message


@pytest.mark.parametrize(
    ("write", "state", "op"), UNDECLARED_STATE_WRITES, ids=UNDECLARED_STATE_IDS
)
def test_compiling_a_package_writing_an_undeclared_state_op_or_key_is_refused(
    tmp_path: Path, write: dict[str, Any], state: str, op: str
) -> None:
    operations = [
        _route(
            writes=[
                {"output": "selected"},
                {"state": "chosen", "op": "put", "key": "actor"},
                write,
            ]
        )
    ]
    _compile_refused(tmp_path, [_select_process(operations)], UNDECLARED, state, op)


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
def test_building_accepts_a_write_matching_its_declaration(
    write: dict[str, Any], declared: dict[str, Any]
) -> None:
    _build([_route(writes=[write])], outputs=(), state_effects=(declared,))


# === criteria 9 to 12: the two write shapes ========================================


def test_a_keyed_put_becomes_the_acting_actors_entry() -> None:
    executor = _build(
        [_route(select=["id"], writes=[{"state": "chosen", "op": "put", "key": "actor"}])],
        outputs=(),
    )
    for actor, expected in (("u1", [{"id": "a"}, {"id": "c"}]), ("u2", [{"id": "a"}, {"id": "b"}])):
        result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM}, actors=(actor,))
        assert _effects(result) == [
            {"field": "chosen", "op": "put", "key": actor, "value": expected}
        ]


def test_a_keyed_append_becomes_the_existing_keyed_append_effect() -> None:
    executor = _build(
        [_route(select=["id"], writes=[{"state": "log", "op": "append", "key": "actor"}])],
        outputs=(),
        state_effects=({"field": "log", "op": "append", "key": "actor"},),
    )
    result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM})
    assert _effects(result) == [
        {"field": "log", "op": "append", "key": "u1", "value": [{"id": "a"}, {"id": "c"}]}
    ]


def test_a_whole_set_becomes_a_set_of_the_result() -> None:
    executor = _build(
        [_route(select=["id"], writes=[{"state": "picked", "op": "set"}])],
        outputs=(),
        state_effects=({"field": "picked", "op": "set"},),
    )
    result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM})
    assert _effects(result) == [
        {"field": "picked", "op": "set", "value": [{"id": "a"}, {"id": "c"}]}
    ]


def test_one_result_goes_to_every_destination_and_an_intermediate_writes_nothing() -> None:
    executor = _build(
        [
            _route(op_id="first", select=["id", "label"]),
            _route(
                op_id="second",
                source="result:first",
                select=["id"],
                writes=[{"output": "selected"}, {"state": "chosen", "op": "put", "key": "actor"}],
            ),
        ]
    )
    result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM})
    expected = [{"id": "a"}, {"id": "c"}]
    assert _thaw(result.outputs) == {"selected": expected}
    assert _effects(result) == [{"field": "chosen", "op": "put", "key": "u1", "value": expected}]


def test_an_operation_without_writes_commits_nothing() -> None:
    executor = _build([_route(op_id="only")], outputs=(), state_effects=())
    result = _run(executor, {"items": ITEMS, "links": LINKS_BY_ITEM})
    assert _thaw(result.outputs) in ({}, None)
    assert _thaw(result.state_effects) in ([], {}, None)


@pytest.mark.parametrize("timing", ["sequential", "simultaneous"])
def test_per_actor_writes_commit_side_by_side_in_a_run(tmp_path: Path, timing: str) -> None:
    operations = [
        _route(
            select=["id"],
            writes=[
                {"output": "selected"},
                {"state": "chosen", "op": "put", "key": "actor"},
                {"state": "log", "op": "append", "key": "actor"},
            ],
        )
    ]
    process = _select_process(
        operations,
        timing=timing,
        state_effects=(
            {"field": "chosen", "op": "put", "key": "actor"},
            {"field": "log", "op": "append", "key": "actor"},
        ),
    )
    runner = _Service(tmp_path, [process], end=1)
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        assert "SIMULTANEOUS_WRITE_CONFLICT" not in json.dumps(runner.events(), default=str)
        u1 = [{"id": "a"}, {"id": "c"}]
        u2 = [{"id": "a"}, {"id": "b"}]
        state = runner.state()
        assert state["chosen"] == {"u1": u1, "u2": u2}
        # Two rounds of keyed append, applied by StateStore.apply as before.
        assert state["log"] == {"u1": [u1, u1], "u2": [u2, u2]}
        instances = runner.instances("selected")
        assert sorted((i["phase"], tuple(i["actors"])) for i in instances) == [
            (0, ("u1",)),
            (0, ("u2",)),
            (1, ("u1",)),
            (1, ("u2",)),
        ]
        for instance in instances:
            assert instance["value"] == (u1 if instance["actors"] == ["u1"] else u2)
    finally:
        runner.close()


def test_a_whole_set_replaces_the_state_in_a_run(tmp_path: Path) -> None:
    operations = [
        _route(
            select=["id"],
            writes=[{"output": "selected"}, {"state": "picked", "op": "set"}],
        )
    ]
    process = _select_process(
        operations, actors=("u1",), state_effects=({"field": "picked", "op": "set"},)
    )
    runner = _Service(tmp_path, [process], end=0)
    try:
        assert runner.execute()["status"] == "completed"
        assert runner.state()["picked"] == [{"id": "a"}, {"id": "c"}]
        (instance,) = runner.instances("selected")
        assert instance["value"] == [{"id": "a"}, {"id": "c"}]
        assert instance["actors"] == ["u1"]
    finally:
        runner.close()


def test_an_intermediate_without_writes_commits_nothing_in_a_run(tmp_path: Path) -> None:
    operations = [
        _route(op_id="first", select=["id", "label"]),
        _route(
            op_id="second",
            source="result:first",
            select=["label"],
            writes=[{"state": "chosen", "op": "put", "key": "actor"}],
        ),
    ]
    runner = _Service(tmp_path, [_select_process(operations, outputs=())], end=0)
    try:
        assert runner.execute()["status"] == "completed"
        assert runner.state()["chosen"] == {
            "u1": [{"label": "alpha"}, {"label": "gamma"}],
            "u2": [{"label": "alpha"}, {"label": "beta"}],
        }
        assert runner.instances() == []
    finally:
        runner.close()


# === criteria 13 and 14: an empty match writes [] =================================

REWIRED = {"a": ["u1"], "c": ["u1"]}


def _two_rounds(select_executor: dict[str, Any]) -> list[dict[str, Any]]:
    """Round 0 routes for u1 and u2; then the relation is rewired so u2 gets nothing."""
    select = _select_process(
        [
            _route(
                select=["id"],
                writes=[{"output": "selected"}, {"state": "chosen", "op": "put", "key": "actor"}],
            )
        ]
    )
    select["executor"] = select_executor
    rewire = {
        "id": "rewire",
        "executor": {
            "mode": "state-transition",
            "parameters": {"operations": [{"op": "set", "state": "links", "value": REWIRED}]},
        },
        "context_policy": "ctx",
        "trigger": {"phase": 0},
        "dependencies": {"after": ["select"]},
        "state_effects": [{"field": "links", "op": "set"}],
    }
    return [select, rewire]


def _stale_entry_is_gone(runner: _Service) -> list[str]:
    """What the regression requires after round 1; empty when all of it holds."""
    problems = []
    state = runner.state()
    if state["links"] != REWIRED:
        problems.append(f"the relation was not rewired: {state['links']}")
    if state["chosen"].get("u2") != []:
        problems.append(f"u2's entry is {state['chosen'].get('u2')!r}, not []")
    if state["chosen"].get("u1") != [{"id": "a"}, {"id": "c"}]:
        problems.append(f"u1's entry is {state['chosen'].get('u1')!r}")
    round_two = [
        i for i in runner.instances("selected") if i["phase"] == 1 and i["actors"] == ["u2"]
    ]
    if [i["value"] for i in round_two] != [[]]:
        problems.append(f"u2's round-2 instances are {round_two!r}")
    return problems


def test_an_empty_route_replaces_the_actors_stale_entry(tmp_path: Path) -> None:
    operations_binding = {
        "mode": "operations",
        "parameters": {
            "operations": [
                _route(
                    select=["id"],
                    writes=[
                        {"output": "selected"},
                        {"state": "chosen", "op": "put", "key": "actor"},
                    ],
                )
            ]
        },
    }
    runner = _Service(tmp_path, _two_rounds(operations_binding), end=1)
    try:
        assert runner.execute()["status"] == "completed"
        assert _stale_entry_is_gone(runner) == []
    finally:
        runner.close()


def test_an_executor_that_skips_an_empty_write_leaves_the_stale_entry(tmp_path: Path) -> None:
    """The regression's control: a route that skips its write when the result is
    empty leaves u2's round-1 list in place and stores no round-2 instance for u2.
    """
    from genesis.runtime import ProcessResult

    def routed(invocation: Any) -> list[dict[str, Any]]:
        links = invocation.context.data["state"]["links"]
        actor = invocation.actor_ids[0]
        return [{"id": item["id"]} for item in ITEMS if actor in links.get(item["id"], [])]

    class SkipsEmpty:
        def execute(self, invocation: Any) -> Any:
            result = routed(invocation)
            if not result:
                return ProcessResult()
            effect = {
                "field": "chosen",
                "op": "put",
                "key": invocation.actor_ids[0],
                "value": result,
            }
            return ProcessResult(outputs={"selected": result}, state_effects=[effect])

    processes = _two_rounds({"mode": "deterministic", "supplied_at_run_time": True})
    runner = _Service(tmp_path, processes, end=1)
    try:
        runner.service.execute_run(runner.run_id, executor_overrides={"select": SkipsEmpty()})
        problems = _stale_entry_is_gone(runner)
        assert any("u2's entry is [{'id': 'a'}, {'id': 'b'}]" in p for p in problems), problems
        assert any("round-2 instances are []" in p for p in problems), problems
    finally:
        runner.close()


@pytest.mark.parametrize(
    ("state", "allow"),
    [
        ({"links": LINKS_BY_ITEM}, ["state.items", "state.links"]),
        ({"items": ITEMS}, ["state.items", "state.links"]),
        ({"items": ITEMS, "links": {"a": ["u2"]}}, ["state.items", "state.links"]),
    ],
    ids=["no-source", "no-relation", "no-match"],
)
def test_an_empty_route_writes_an_empty_list_to_each_destination(
    state: dict[str, Any], allow: list[str]
) -> None:
    executor = _build(
        [
            _route(
                writes=[
                    {"output": "selected"},
                    {"state": "chosen", "op": "put", "key": "actor"},
                    {"state": "picked", "op": "set"},
                ]
            )
        ],
        state_effects=(
            {"field": "chosen", "op": "put", "key": "actor"},
            {"field": "picked", "op": "set"},
        ),
    )
    result = _run(executor, state, allow=allow)
    assert _thaw(result.outputs) == {"selected": []}
    effects = sorted(_effects(result), key=lambda effect: effect["field"])
    assert effects == [
        {"field": "chosen", "op": "put", "key": "u1", "value": []},
        {"field": "picked", "op": "set", "value": []},
    ]


def test_an_empty_whole_set_leaves_the_state_empty_in_a_run(tmp_path: Path) -> None:
    # Issue #411: the source is a declared, admitted state whose value is empty,
    # since an undeclared ``state.missing`` is now refused at compile.
    operations = [_route(source="state.items", writes=[{"state": "picked", "op": "set"}])]
    emptied = {"picked": [{"id": "old"}], "items": []}
    states = [
        {**state, "initial": emptied[state["id"]]} if state["id"] in emptied else state
        for state in DOMAIN_STATES
    ]
    process = _select_process(
        operations, actors=("u1",), outputs=(), state_effects=({"field": "picked", "op": "set"},)
    )
    runner = _Service(tmp_path, [process], end=0, states=states)
    try:
        assert runner.execute()["status"] == "completed"
        # The initial value was [{"id": "old"}]; the empty route replaced it.
        assert runner.state()["picked"] == []
    finally:
        runner.close()


# === criteria 15 and 16: reads go through the authorised context ==================


@pytest.mark.parametrize(
    "denied",
    ["state.items", "state.links"],
    ids=["source-denied", "relation-denied"],
)
def test_a_path_the_policy_does_not_admit_reads_as_no_records(denied: str) -> None:
    executor = _build(
        [
            _route(
                select=["id"],
                writes=[{"output": "selected"}, {"state": "chosen", "op": "put", "key": "actor"}],
            )
        ]
    )
    state = {"items": ITEMS, "links": LINKS_BY_ITEM}
    # The raw invocation holds the same records as inputs too; they must not be read.
    inputs = {"items": ITEMS, "links": LINKS_BY_ITEM, "state": state}
    allow = [path for path in ("state.items", "state.links") if path != denied]
    denied_result = _run(executor, state, allow=allow, inputs=inputs)
    assert _thaw(denied_result.outputs) == {"selected": []}
    assert _effects(denied_result) == [{"field": "chosen", "op": "put", "key": "u1", "value": []}]

    admitted = _run(executor, state, allow=["state.items", "state.links"], inputs=inputs)
    expected = [{"id": "a"}, {"id": "c"}]
    assert _thaw(admitted.outputs) == {"selected": expected}
    assert _effects(admitted) == [{"field": "chosen", "op": "put", "key": "u1", "value": expected}]


def test_raw_inputs_are_not_read_at_the_inputs_path() -> None:
    executor = _build(
        [
            _route(
                source="inputs.items",
                relation_from="inputs.links",
                select=["id"],
                writes=[{"output": "selected"}],
            )
        ]
    )
    inputs = {"items": ITEMS, "links": LINKS_BY_ITEM}
    denied = _run(executor, {}, allow=[], inputs=inputs)
    assert _selected(denied) == []
    admitted = _run(executor, {}, allow=["inputs.items", "inputs.links"], inputs=inputs)
    assert _selected(admitted) == [{"id": "a"}, {"id": "c"}]


def test_a_state_admitted_bare_is_read_under_either_spelling() -> None:
    executor = _build(
        [
            _route(
                source="items",
                relation_from="links",
                select=["id"],
                writes=[{"output": "selected"}],
            )
        ]
    )
    state = {"items": ITEMS, "links": LINKS_BY_ITEM}
    expected = [{"id": "a"}, {"id": "c"}]
    assert _selected(_run(executor, state, allow=["items", "links"])) == expected
    assert _selected(_run(executor, state, allow=["state.items", "state.links"])) == expected


def test_a_state_admitted_under_state_is_read_under_either_spelling() -> None:
    executor = _build([_route(select=["id"], writes=[{"output": "selected"}])])
    state = {"items": ITEMS, "links": LINKS_BY_ITEM}
    expected = [{"id": "a"}, {"id": "c"}]
    assert _selected(_run(executor, state, allow=["state.items", "state.links"])) == expected
    assert _selected(_run(executor, state, allow=["items", "links"])) == expected


def test_an_input_artifact_is_read_at_artifacts_type() -> None:
    executor = _build(
        [
            _route(
                source="artifacts.post",
                relation_from="state.links",
                select=["id"],
                writes=[{"output": "selected"}],
            )
        ]
    )
    inputs = {f"post-{item['id']}": {"artifact_type": "post", "value": item} for item in ITEMS}
    state = {"links": LINKS_BY_ITEM}
    admitted = _run(executor, state, allow=["inputs", "state.links"], inputs=inputs)
    assert _selected(admitted) == [{"id": "a"}, {"id": "c"}]
    denied = _run(executor, state, allow=["state.links"], inputs=inputs)
    assert _selected(denied) == []


# === criterion 17: all or nothing per invocation ==================================


def test_a_route_whose_source_is_not_a_collection_fails_the_invocation() -> None:
    executor = _build([_route(source="state.amount", writes=[{"output": "selected"}])])
    invocation = _invocation(
        {"amount": 7, "links": LINKS_BY_ITEM}, allow=["state.amount", "state.links"]
    )
    try:
        result = executor.execute(invocation)
    except Exception:  # noqa: BLE001 - raising fails the attempt
        return
    assert result.status == "failed", result


def test_a_failing_later_operation_commits_nothing_of_the_invocation(tmp_path: Path) -> None:
    operations = [
        _route(
            op_id="first",
            select=["id"],
            writes=[{"output": "selected"}, {"state": "chosen", "op": "put", "key": "actor"}],
        ),
        _route(op_id="second", source="state.amount", writes=[{"output": "selected"}]),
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
    select = _select_process(operations, actors=("u1",), dependencies={"after": ["tick"]})
    runner = _Service(tmp_path, [tick, select], end=0)
    try:
        try:
            run = runner.execute()
        except Exception:  # noqa: BLE001 - a failed run may be raised or returned
            run = runner.service.get_run(runner.run_id)
        assert run["status"] == "failed", run
        failed = [
            event
            for event in runner.events()
            if event.get("process_id") == "select" and event.get("kind") == "process_failed"
        ]
        assert failed, runner.events()
        assert failed[-1].get("classification") == "executor_exception", failed[-1]
        state = runner.state()
        assert state["chosen"] == {}
        assert runner.instances("selected") == []
        # The process before it committed, as today.
        assert state["counter"] == 1
    finally:
        runner.close()
