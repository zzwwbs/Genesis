"""Readers of a shared state snapshot read it as the plain state (Issue #54).

``StateStore.shared_snapshot()`` freezes the state: mappings become a read-only
``dict`` subclass and lists become tuples. The state comparison
(``identical``, ``RunController._state_delta``), the type-sensitive readers
(``_cap_cardinality``, ``_aggregate_value``, predicate and condition
evaluation, the actor selectors and the scheduler's readiness) and
``StateStore.restore`` must give the same answer, to the byte, for a shared
snapshot as for the ``snapshot()`` copy of the same state version.

Every state in these tests is built by a ``StateStore`` and read back through
``snapshot()`` and ``shared_snapshot()``, so the frozen form is whatever the
store hands out. Results are compared by content through ``_thawed`` (which
turns every mapping into a ``dict`` and every tuple into a ``list``) and by
their ``json.dumps`` bytes.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

import pytest

from genesis.runtime import (
    ContextEngine,
    ProcessInvocation,
    RunController,
    Scheduler,
    StateStore,
    _aggregate_value,
    _cap_cardinality,
    _evaluate_condition,
    _evaluate_predicate,
    _selector_ids,
    expand_actor_instances,
)
from genesis.state_encoding import identical
from tests.test_state_snapshot_once import (
    DECLARED,
    INITIAL,
    SCHEMA,
    _nested_change,
    _store,
    _thawed,
)

LIST_SCHEMA: dict[str, Any] = {"xs": list, "m": dict, "ys": list, "gone": list}


def _pair(state: Mapping[str, Any]) -> tuple[dict[str, Any], Mapping[str, Any]]:
    """The ``snapshot()`` copy and the shared snapshot of one state version."""
    store = StateStore(LIST_SCHEMA, copy.deepcopy(dict(state)))
    return store.snapshot(), store.shared_snapshot()


def _bytes(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


# Transitions criterion 1 names: (before, after) for the field "xs", and the
# same change of a list nested in the mapping "m".
TRANSITIONS: dict[str, tuple[list[Any], list[Any]]] = {
    "int-to-float": ([1], [1.0]),
    "bool-to-int": ([True], [1]),
    "zero-to-negative-zero": ([0.0], [-0.0]),
    "equal": ([1, "a", 2.5], [1, "a", 2.5]),
}


# Criterion 1: identical reads a frozen pair as the plain pair it came from.


@pytest.mark.parametrize("transition", sorted(TRANSITIONS))
def test_identical_reads_frozen_lists_as_the_lists_they_came_from(transition: str) -> None:
    before, after = TRANSITIONS[transition]
    plain_before, shared_before = _pair({"xs": before})
    plain_after, shared_after = _pair({"xs": after})
    assert isinstance(shared_before["xs"], tuple)
    expected = identical(plain_before["xs"], plain_after["xs"])
    assert identical(shared_before["xs"], shared_after["xs"]) is expected


@pytest.mark.parametrize("transition", sorted(TRANSITIONS))
def test_identical_reads_frozen_mappings_as_the_dicts_they_came_from(transition: str) -> None:
    before, after = TRANSITIONS[transition]
    plain_before, shared_before = _pair({"xs": before, "m": {"a": before}})
    plain_after, shared_after = _pair({"xs": after, "m": {"a": after}})
    expected_whole = identical(plain_before, plain_after)
    expected_nested = identical(plain_before["m"], plain_after["m"])
    assert identical(shared_before, shared_after) is expected_whole
    assert identical(shared_before["m"], shared_after["m"]) is expected_nested


def test_identical_compares_tuples_with_types() -> None:
    assert identical((1,), (1.0,)) is False
    assert identical((True,), (1,)) is False
    assert identical((0.0,), (-0.0,)) is False
    assert identical((1, "a"), (1, "a")) is True


PLAIN_PAIRS: list[tuple[Any, Any, bool]] = [
    ([1], [1.0], False),
    ([True], [1], False),
    ([0.0], [-0.0], False),
    ([1, 2], [1, 2], True),
    ([1, 2], [1], False),
    ({"a": [1]}, {"a": [1.0]}, False),
    ({"a": [1]}, {"a": [1]}, True),
    ({"a": 1}, {"b": 1}, False),
    (1, 1.0, False),
    (True, 1, False),
    (None, None, True),
    ("x", "x", True),
    ([], {}, False),
]


@pytest.mark.parametrize("index", range(len(PLAIN_PAIRS)))
def test_identical_keeps_its_answers_for_plain_json_values(index: int) -> None:
    left, right, expected = PLAIN_PAIRS[index]
    assert identical(left, right) is expected


# Criterion 2: _state_delta between shared snapshots records the same delta.


def _delta_case(before: Mapping[str, Any], after: Mapping[str, Any]) -> None:
    plain_before, shared_before = _pair(before)
    plain_after, shared_after = _pair(after)
    plain = RunController._state_delta(plain_before, plain_after)
    shared = RunController._state_delta(shared_before, shared_after)
    assert sorted(shared) == sorted(plain)
    assert _thawed(shared) == plain
    assert _bytes(shared) == _bytes(plain)


@pytest.mark.parametrize("transition", sorted(TRANSITIONS))
def test_state_delta_between_shared_snapshots_matches_the_plain_delta(transition: str) -> None:
    before, after = TRANSITIONS[transition]
    _delta_case({"xs": before, "ys": [7]}, {"xs": after, "ys": [7]})


@pytest.mark.parametrize("transition", sorted(TRANSITIONS))
def test_state_delta_of_a_nested_list_matches_the_plain_delta(transition: str) -> None:
    before, after = TRANSITIONS[transition]
    _delta_case({"m": {"a": before, "b": [2]}}, {"m": {"a": after, "b": [2]}})


def test_state_delta_of_a_removed_field_matches_the_plain_delta() -> None:
    _delta_case({"xs": [1], "gone": [1, 2]}, {"xs": [1]})


# Criterion 3: the type-sensitive readers.

READER_STATE: dict[str, Any] = {
    "xs": [3, 1, 2],
    "ys": [1, 2.5, 4],
    "m": {"a": [1], "users": [{"id": "b"}, {"id": "a"}]},
}


@pytest.mark.parametrize(
    "rule",
    [1, 2, {"limit": 1, "keep": "last"}, {"limit": 2, "keep": "first"}, 10],
    ids=["first-1", "first-2", "last-1", "keep-first-2", "over-cap"],
)
def test_cap_cardinality_reads_a_shared_list_field_as_the_list(rule: Any) -> None:
    plain, shared = _pair(READER_STATE)
    expected = _cap_cardinality(plain["xs"], rule)
    actual = _cap_cardinality(shared["xs"], rule)
    assert _thawed(actual) == expected
    assert _bytes(actual) == _bytes(expected)


@pytest.mark.parametrize("op", ["count", "sum", "mean"])
def test_aggregate_value_reads_a_shared_list_field_as_the_list(op: str) -> None:
    plain, shared = _pair(READER_STATE)
    expected = _aggregate_value(plain["ys"], {"op": op})
    actual = _aggregate_value(shared["ys"], {"op": op})
    assert actual == expected
    assert _bytes(actual) == _bytes(expected)


def test_context_envelope_is_the_same_for_a_shared_snapshot() -> None:
    engine = ContextEngine(
        {
            "policy": {
                "allow": ["xs", "ys", "m"],
                "cardinality": {"xs": {"limit": 2, "keep": "last"}},
                "aggregate": {"ys": {"op": "mean"}},
            }
        }
    )
    invocation = ProcessInvocation("inv-1", "run-1", "p", phase=0)
    plain, shared = _pair(READER_STATE)
    expected = engine.build("policy", invocation, plain)
    actual = engine.build("policy", invocation, shared)
    assert _thawed(actual.data) == _thawed(expected.data)
    assert _bytes(_thawed(actual.data)) == _bytes(_thawed(expected.data))
    assert actual.content_hash == expected.content_hash


PREDICATES: dict[str, dict[str, Any]] = {
    "eq-list": {"path": "xs", "op": "eq", "value": [3, 1, 2]},
    "eq-list-other": {"path": "xs", "op": "eq", "value": [1]},
    "ne-list": {"path": "xs", "op": "ne", "value": [3, 1, 2]},
    "ne-list-other": {"path": "xs", "op": "ne", "value": [1]},
    "eq-nested-list": {"path": "m.a", "op": "eq", "value": [1]},
    "ne-nested-list": {"path": "m.a", "op": "ne", "value": [1]},
}


@pytest.mark.parametrize("name", sorted(PREDICATES))
def test_predicate_with_a_list_value_reads_a_shared_snapshot_as_the_copy(name: str) -> None:
    plain, shared = _pair(READER_STATE)
    predicate = PREDICATES[name]
    assert _evaluate_predicate(predicate, shared) is _evaluate_predicate(predicate, plain)


@pytest.mark.parametrize("combinator", ["all", "any", "not"])
def test_condition_on_a_list_value_reads_a_shared_snapshot_as_the_copy(combinator: str) -> None:
    plain, shared = _pair(READER_STATE)
    predicate = PREDICATES["eq-list"]
    condition: dict[str, Any] = (
        {"not": predicate} if combinator == "not" else {combinator: [predicate]}
    )
    expected = _evaluate_condition(condition, plain)
    assert _evaluate_condition(condition, shared) is expected


@pytest.mark.parametrize("name", ["eq-list", "ne-list-other", "eq-list-other", "ne-list"])
def test_readiness_on_a_list_condition_is_the_same_for_a_shared_snapshot(name: str) -> None:
    def ready(state: Mapping[str, Any]) -> list[str]:
        scheduler = Scheduler(
            [{"id": "p", "trigger": {"type": "condition", "predicate": PREDICATES[name]}}]
        )
        return [item.process_id for item in scheduler.ready(0, state=state)]

    plain, shared = _pair(READER_STATE)
    assert ready(shared) == ready(plain)


SELECTOR_STATE: dict[str, Any] = {
    "ys": ["b", "a", "c"],
    "m": {
        "users": [{"id": "b"}, {"id": "a"}],
        "follows": {"a": [{"id": "x"}, {"id": "y"}], "b": [{"id": "z"}]},
    },
}


def _selector_pair() -> tuple[dict[str, Any], Mapping[str, Any]]:
    store = StateStore({"ys": list, "m": dict}, copy.deepcopy(SELECTOR_STATE))
    return store.snapshot(), store.shared_snapshot()


@pytest.mark.parametrize(
    "selector",
    [{"source": "ys"}, {"source": "m.users"}, {"source": "m.follows.a"}],
    ids=["scalar-list", "record-list", "nested-record-list"],
)
def test_selector_ids_read_a_shared_list_field_as_the_list(selector: dict[str, Any]) -> None:
    plain, shared = _selector_pair()
    expected = _selector_ids(selector, plain, what="actor selector")
    assert _selector_ids(selector, shared, what="actor selector") == expected


@pytest.mark.parametrize(
    "actors",
    [
        {"source": "m.users"},
        {"source": "m.users", "fan_out": False},
        {"source": "m.users", "per": {"source": "m.follows.${actor}"}},
    ],
    ids=["fan-out", "single-group", "per"],
)
def test_actor_groups_are_the_same_for_a_shared_snapshot(actors: dict[str, Any]) -> None:
    plain, shared = _selector_pair()
    process = {"id": "p", "actors": actors}
    expected = expand_actor_instances(process, plain)
    actual = expand_actor_instances(process, shared)
    assert actual == expected
    assert _bytes(actual) == _bytes(expected)


# Criterion 4: restore from a shared snapshot stores plain lists and dicts.


def _assert_plain(value: Any, where: str = "state") -> None:
    if isinstance(value, Mapping):
        assert type(value) is dict, f"{where} is {type(value).__name__}, not dict"
        for key, item in value.items():
            _assert_plain(item, f"{where}.{key}")
    elif isinstance(value, list | tuple):
        assert type(value) is list, f"{where} is {type(value).__name__}, not list"
        for index, item in enumerate(value):
            _assert_plain(item, f"{where}[{index}]")


def test_restore_from_a_shared_snapshot_returns_the_state_and_version() -> None:
    store = _store()
    before = store.snapshot()
    version = store.version
    shared = store.shared_snapshot()
    _nested_change(store)
    assert store.snapshot() != before

    store.restore(shared, version)

    assert store.version == version
    assert store.snapshot() == before
    assert _bytes(store.snapshot()) == _bytes(before)


def test_restore_from_a_shared_snapshot_stores_plain_lists_and_dicts() -> None:
    store = _store()
    version = store.version
    shared = store.shared_snapshot()
    _nested_change(store)

    store.restore(shared, version)

    _assert_plain(store.snapshot())


def test_restore_leaves_the_shared_snapshot_handed_in_unchanged() -> None:
    store = _store()
    version = store.version
    shared = store.shared_snapshot()
    held = _bytes(_thawed(shared))
    _nested_change(store)

    store.restore(shared, version)
    store.apply([{"field": "feed", "op": "append", "value": {"id": 9}}], DECLARED)

    assert _bytes(_thawed(shared)) == held
    assert _thawed(shared) == INITIAL


def test_a_keyed_append_and_an_append_succeed_after_a_shared_restore() -> None:
    store = _store()
    version = store.version
    shared = store.shared_snapshot()
    _nested_change(store)
    store.restore(shared, version)

    store.apply(
        [
            {"field": "posts", "op": "append", "key": "a", "value": "again"},
            {"field": "feed", "op": "append", "value": {"id": 4, "tags": []}},
        ],
        DECLARED,
    )

    state = store.snapshot()
    assert state["posts"]["a"] == ["first", "again"]
    assert state["feed"][-1] == {"id": 4, "tags": []}
    assert len(state["feed"]) == len(INITIAL["feed"]) + 1
    _assert_plain(state)


# Criterion 5: restore keeps refusing what the schema refuses.


def test_restore_from_a_shared_snapshot_refuses_an_undeclared_field() -> None:
    wider = StateStore({**SCHEMA, "extra": list}, {**copy.deepcopy(INITIAL), "extra": [1]})
    store = _store()
    with pytest.raises(TypeError, match="invalid type for state field extra"):
        store.restore(wider.shared_snapshot(), 0)
    assert store.snapshot() == INITIAL


def test_restore_from_a_shared_snapshot_refuses_a_wrong_thawed_type() -> None:
    other = StateStore({**SCHEMA, "feed": dict}, {**copy.deepcopy(INITIAL), "feed": {"a": [1]}})
    store = _store()
    with pytest.raises(TypeError, match="invalid type for state field feed"):
        store.restore(other.shared_snapshot(), 0)
    assert store.snapshot() == INITIAL


def test_restore_from_a_shared_snapshot_refuses_a_negative_version() -> None:
    store = _store()
    with pytest.raises(ValueError, match="non-negative"):
        store.restore(store.shared_snapshot(), -1)
