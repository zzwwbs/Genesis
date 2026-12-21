"""The operations executor reads a state under either spelling (Issue #443).

Finding BG of the 2026-12-19 live recheck: a policy that allows ``articles``
puts the state at ``context['articles']``, and one that allows
``state.articles`` puts it at ``context['state']['articles']``. The operations
executor resolved an operation's ``from``, ``relation.from`` and ``where`` paths
literally, so a read spelled the other way handed the operation an empty
source.

The executor now tries the other spelling of a state path, but only inside the
namespace the policy delivered and only when the literal spelling is missing
there. A present ``null`` under the literal spelling wins. Reads under the
namespace's own roots (``inputs``, ``artifacts``, ``context``, ``condition``,
``events``, ``actor``, ``phase``, ``protocol``, ``time``, ``record`` in a
``where``) and ``result:<id>`` reads get no fallback.

The entry points are the ones the Issue names: ``OperationsExecutor`` built from
the binding's parameters and the process declaration, run with ``execute`` on a
``ProcessInvocation`` whose context ``ContextEngine.build`` made. Compile still
refuses mixed spellings in this part, so no compiled package is used.

Every ``genesis`` name is imported inside the helper that uses it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import pytest

ITEMS = [
    {"id": "a", "tag": "x", "score": 1},
    {"id": "b", "tag": "y", "score": 3},
    {"id": "c", "tag": "x", "score": 2},
]
# Keyed by item: the actors each item is routed to.
LINKS = {"a": ["u1"], "b": ["u2"], "c": ["u1", "u2"]}
SETTINGS = {"open": True, "tag": "x"}

STATE = {"items": ITEMS, "links": LINKS, "settings": SETTINGS}


# --- helpers ----------------------------------------------------------------------


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _rank(source: str, *, where: Any = None) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "id": "ranked",
        "op": "rank",
        "from": source,
        "order_by": [{"field": "score", "direction": "desc"}],
        "writes": [{"output": "selected"}],
    }
    if where is not None:
        operation["where"] = where
    return operation


def _aggregate(source: str, *, where: Any = None) -> dict[str, Any]:
    operation: dict[str, Any] = {
        "id": "grouped",
        "op": "aggregate",
        "from": source,
        "group_by": "tag",
        "aggregates": [
            {"name": "n", "op": "count"},
            {"name": "total", "op": "sum", "field": "score"},
        ],
        "writes": [{"output": "selected"}],
    }
    if where is not None:
        operation["where"] = where
    return operation


def _route(source: str, relation_from: str) -> dict[str, Any]:
    return {
        "id": "routed",
        "op": "route",
        "from": source,
        "item_key": "id",
        "relation": {"from": relation_from, "keyed_by": "item"},
        "writes": [{"output": "selected"}],
    }


def _executor(operations: list[dict[str, Any]]) -> Any:
    from genesis.runtime import OperationsExecutor

    process = {
        "id": "select",
        "context_policy": "ctx",
        "executor": {"mode": "operations", "parameters": {"operations": operations}},
        "outputs": [{"artifact_type": "selected", "schema_ref": "selected-schema"}],
        "state_effects": [],
    }
    return OperationsExecutor({"operations": operations}, process)


def _invocation(
    state: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    actors: tuple[str, ...] = ("u1",),
    inputs: Mapping[str, Any] | None = None,
    condition: Mapping[str, Any] | None = None,
    phase: int = 0,
) -> Any:
    """An invocation whose context ``ContextEngine.build`` made for ``policy``."""
    from genesis.runtime import ContextEngine, ProcessInvocation

    base = ProcessInvocation(
        "select-1",
        "run-1",
        "select",
        actor_ids=actors,
        inputs=dict(inputs or {}),
        condition=dict(condition or {}),
        phase=phase,
    )
    envelope = ContextEngine({"ctx": dict(policy)}).build("ctx", base, state)
    return dataclasses.replace(base, context=envelope)


def _run(
    operations: list[dict[str, Any]],
    allow: list[str],
    *,
    state: Mapping[str, Any] = STATE,
    policy: Mapping[str, Any] | None = None,
    **invocation: Any,
) -> Any:
    full_policy = {"allow": allow, **(policy or {})}
    result = _executor(operations).execute(_invocation(state, full_policy, **invocation))
    return _thaw(result.outputs).get("selected")


def _ids(records: Any) -> list[str]:
    assert isinstance(records, list), records
    return [record["id"] for record in records]


# Results with the same spelling as the allow, checked here so a regression
# test cannot pass by comparing two empty results.
RANKED = ["b", "c", "a"]
GROUPED = [{"key": "x", "n": 2, "total": 3}, {"key": "y", "n": 1, "total": 3}]
ROUTED_U1 = ["a", "c"]


def test_same_spelling_controls_are_not_empty() -> None:
    for allow, prefix in ((["items", "links"], ""), (["state.items", "state.links"], "state.")):
        assert _ids(_run([_rank(f"{prefix}items")], allow)) == RANKED
        assert _run([_aggregate(f"{prefix}items")], allow) == GROUPED
        assert _ids(_run([_route(f"{prefix}items", f"{prefix}links")], allow)) == ROUTED_U1


# --- criterion 1: bare allow, namespaced read ------------------------------------


def test_bare_allow_rank_reads_namespaced_source() -> None:
    allow = ["items"]
    assert _ids(_run([_rank("state.items")], allow)) == RANKED
    assert _run([_rank("state.items")], allow) == _run([_rank("items")], allow)


def test_bare_allow_aggregate_reads_namespaced_source() -> None:
    allow = ["items"]
    assert _run([_aggregate("state.items")], allow) == GROUPED
    assert _run([_aggregate("state.items")], allow) == _run([_aggregate("items")], allow)


def test_bare_allow_route_reads_namespaced_relation() -> None:
    allow = ["items", "links"]
    assert _ids(_run([_route("items", "state.links")], allow)) == ROUTED_U1
    assert _ids(_run([_route("items", "state.links")], allow, actors=("u2",))) == ["b", "c"]


def test_bare_allow_route_reads_namespaced_source_and_relation() -> None:
    allow = ["items", "links"]
    assert _ids(_run([_route("state.items", "state.links")], allow)) == ROUTED_U1


# --- criterion 2: namespaced allow, bare read ------------------------------------


def test_namespaced_allow_rank_reads_bare_source() -> None:
    allow = ["state.items"]
    assert _ids(_run([_rank("items")], allow)) == RANKED
    assert _run([_rank("items")], allow) == _run([_rank("state.items")], allow)


def test_namespaced_allow_aggregate_reads_bare_source() -> None:
    allow = ["state.items"]
    assert _run([_aggregate("items")], allow) == GROUPED
    assert _run([_aggregate("items")], allow) == _run([_aggregate("state.items")], allow)


def test_namespaced_allow_route_reads_bare_relation() -> None:
    allow = ["state.items", "state.links"]
    assert _ids(_run([_route("state.items", "links")], allow)) == ROUTED_U1
    assert _ids(_run([_route("state.items", "links")], allow, actors=("u2",))) == ["b", "c"]


def test_namespaced_allow_route_reads_bare_source_and_relation() -> None:
    allow = ["state.items", "state.links"]
    assert _ids(_run([_route("items", "links")], allow)) == ROUTED_U1


# --- criterion 3: where paths in the other spelling -------------------------------


def _gate(settings_path: str) -> dict[str, Any]:
    """Pass records scoring at least 2, while the other state's ``open`` is true."""
    return {
        "all": [
            {"path": "record.score", "op": "gte", "value": 2},
            {"path": f"{settings_path}.open", "op": "eq", "value": True},
        ]
    }


@pytest.mark.parametrize(
    ("allow", "same", "other"),
    [
        (["items", "settings"], "settings", "state.settings"),
        (["state.items", "state.settings"], "state.settings", "settings"),
    ],
    ids=["bare-allow", "namespaced-allow"],
)
def test_rank_where_reads_other_state_in_other_spelling(
    allow: list[str], same: str, other: str
) -> None:
    source = allow[0]
    expected = _run([_rank(source, where=_gate(same))], allow)
    assert _ids(expected) == ["b", "c"]
    assert _run([_rank(source, where=_gate(other))], allow) == expected


@pytest.mark.parametrize(
    ("allow", "same", "other"),
    [
        (["items", "settings"], "settings", "state.settings"),
        (["state.items", "state.settings"], "state.settings", "settings"),
    ],
    ids=["bare-allow", "namespaced-allow"],
)
def test_aggregate_where_reads_other_state_in_other_spelling(
    allow: list[str], same: str, other: str
) -> None:
    source = allow[0]
    where = {"path": f"{same}.tag", "op": "eq", "value": "x"}
    expected = _run([_aggregate(source, where=where)], allow)
    assert expected == GROUPED
    other_where = {"path": f"{other}.tag", "op": "eq", "value": "x"}
    assert _run([_aggregate(source, where=other_where)], allow) == expected


@pytest.mark.parametrize(
    ("allow", "other"),
    [(["items", "settings"], "state.settings"), (["state.items", "state.settings"], "settings")],
    ids=["bare-allow", "namespaced-allow"],
)
def test_where_in_other_spelling_still_filters_out(allow: list[str], other: str) -> None:
    """The fallback reads the real value, so a gate it does not meet still closes."""
    where = {"path": f"{other}.tag", "op": "eq", "value": "y"}
    assert _run([_rank(allow[0], where=where)], allow) == []


# --- criterion 4: fallback is per requested path ---------------------------------

SPLIT_STATE = {
    "split": {
        "a": [{"id": "a1", "score": 1}, {"id": "a2", "score": 2}],
        "b": [{"id": "b1", "score": 5}],
        "c": [{"id": "c1", "score": 9}],
    }
}
SPLIT_ALLOW = ["split.a", "state.split.b"]


def test_namespaced_subpath_read_is_supplied_by_bare_projection() -> None:
    result = _run([_rank("state.split.a")], SPLIT_ALLOW, state=SPLIT_STATE)
    assert _ids(result) == ["a2", "a1"]


def test_bare_subpath_read_is_supplied_by_namespaced_projection() -> None:
    result = _run([_rank("split.b")], SPLIT_ALLOW, state=SPLIT_STATE)
    assert _ids(result) == ["b1"]


@pytest.mark.parametrize("source", ["split.c", "state.split.c"])
def test_subpath_allowed_under_neither_spelling_stays_empty(source: str) -> None:
    assert _run([_rank(source)], SPLIT_ALLOW, state=SPLIT_STATE) == []


# --- criterion 5: the literal spelling wins ---------------------------------------


@pytest.mark.parametrize(
    ("source", "capped", "expected"),
    [
        ("items", "state.items", RANKED),
        ("state.items", "state.items", ["a"]),
        ("state.items", "items", RANKED),
        ("items", "items", ["a"]),
    ],
    ids=["bare-uncapped", "namespaced-capped", "namespaced-uncapped", "bare-capped"],
)
def test_literal_spelling_is_used_when_both_are_delivered(
    source: str, capped: str, expected: list[str]
) -> None:
    """Both spellings are delivered; one is capped to its first item, ``a``."""
    policy = {"cardinality": {capped: 1}}
    result = _run([_rank(source)], ["items", "state.items"], policy=policy)
    assert _ids(result) == expected


@pytest.mark.parametrize(
    ("source", "nulled"),
    [("state.items", "state.items"), ("items", "items")],
    ids=["namespaced-read", "bare-read"],
)
def test_present_null_under_literal_spelling_is_not_replaced(source: str, nulled: str) -> None:
    """A mean of non-numeric records is ``null``: the literal spelling holds ``null``."""
    policy = {"aggregate": {nulled: {"op": "mean"}}}
    allow = ["items", "state.items"]
    assert _run([_rank(source)], allow, policy=policy) == []
    assert _run([_aggregate(source)], allow, policy=policy) == []


@pytest.mark.parametrize(
    ("path", "nulled"),
    [("state.settings.open", "state.settings.open"), ("settings.open", "settings.open")],
    ids=["namespaced-read", "bare-read"],
)
def test_present_null_in_where_is_not_replaced(path: str, nulled: str) -> None:
    # A mean over no numbers is ``null``; the bare spelling stays a truthy list.
    state = {"items": ITEMS, "settings": {"open": ["yes"]}}
    allow = ["items", "settings.open", "state.settings.open"]
    policy = {"aggregate": {nulled: {"op": "mean"}}}
    where = {"path": path, "op": "truthy"}
    assert _run([_rank("items", where=where)], allow, state=state, policy=policy) == []


# --- criterion 6: a state delivered under neither spelling ------------------------


@pytest.mark.parametrize("source", ["items", "state.items"])
def test_state_not_delivered_stays_empty(source: str) -> None:
    assert _run([_rank(source)], ["links"]) == []
    assert _run([_aggregate(source)], ["state.links"]) == []


@pytest.mark.parametrize("relation", ["links", "state.links"])
def test_relation_not_delivered_routes_nothing(relation: str) -> None:
    assert _run([_route("items", relation)], ["items"]) == []


@pytest.mark.parametrize("path", ["settings.open", "state.settings.open"])
def test_where_state_not_delivered_reads_nothing(path: str) -> None:
    where = {"path": path, "op": "eq", "value": True}
    assert _run([_rank("items", where=where)], ["items"]) == []


# --- criterion 7: the namespace's own roots and result reads ----------------------

# A state named after each of the namespace's own roots, delivered under
# ``state.``, holding a value a fallback would pick up.
SHADOW_STATE = {
    "items": ITEMS,
    "condition": {"factor": "high"},
    "inputs": {"extra": {"value": 1}},
    "artifacts": {"note": [{"id": "z", "score": 99}]},
    "context": {"flag": "on"},
    "events": {"last": "seen"},
    "actor": {"ids": ["u9"], "role": "admin"},
    "protocol": {"phase": 7, "round": 3},
    "record": {"marker": "m"},
    "time": {"tick": 4},
}
SHADOW_ALLOW = ["items", *(f"state.{name}" for name in SHADOW_STATE if name != "items")]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("condition.factor", "high"),
        ("inputs.extra.value", 1),
        ("artifacts.note", [{"id": "z", "score": 99}]),
        ("context.flag", "on"),
        ("events.last", "seen"),
        ("actor.role", "admin"),
        ("protocol.round", 3),
        ("record.marker", "m"),
        ("time.tick", 4),
    ],
)
def test_reserved_root_where_gets_no_state_fallback(path: str, value: Any) -> None:
    """The literal path is missing; the same path under ``state.`` is delivered."""
    where = {"path": path, "op": "eq", "value": value}
    assert _run([_rank("items", where=where)], SHADOW_ALLOW, state=SHADOW_STATE) == []


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("actor.ids", ["u1"]),
        ("phase", 2),
        ("protocol.phase", 2),
    ],
)
def test_reserved_root_where_resolves_as_today(path: str, value: Any) -> None:
    """A present root value is read, not the shadowing state."""
    where = {"path": path, "op": "eq", "value": value}
    result = _run([_rank("items", where=where)], SHADOW_ALLOW, state=SHADOW_STATE, phase=2)
    assert _ids(result) == RANKED


def test_condition_where_reads_the_invocation_condition() -> None:
    where = {"path": "condition.factor", "op": "eq", "value": "low"}
    result = _run(
        [_rank("items", where=where)],
        [*SHADOW_ALLOW, "condition"],
        state=SHADOW_STATE,
        condition={"factor": "low"},
    )
    assert _ids(result) == RANKED


@pytest.mark.parametrize("source", ["artifacts.note", "inputs.extra", "condition.rows"])
def test_reserved_root_source_gets_no_state_fallback(source: str) -> None:
    state = {**SHADOW_STATE, "condition": {"rows": ITEMS}}
    assert _run([_rank(source)], SHADOW_ALLOW, state=state) == []


def test_context_source_reads_the_delivered_context() -> None:
    """``context.X`` is the delivered context's ``X``, as today."""
    assert _ids(_run([_rank("context.items")], SHADOW_ALLOW, state=SHADOW_STATE)) == RANKED


def test_result_read_uses_the_earlier_operation() -> None:
    first = {**_rank("items"), "id": "first", "writes": []}
    first["where"] = {"path": "record.tag", "op": "eq", "value": "x"}
    second = _rank("result:first")
    state = {**STATE, "first": [{"id": "q", "score": 0}], "result:first": [{"id": "r"}]}
    allow = ["items", "first", "state.first", "result:first"]
    assert _ids(_run([first, second], allow, state=state)) == ["c", "a"]
