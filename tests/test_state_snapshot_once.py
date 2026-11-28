"""The shared, read-only state snapshot a ``StateStore`` hands out (Issue #52).

``StateStore.shared_snapshot()`` returns one read-only ``Mapping`` of the
current state per state version. Neither its reader nor a later ``apply`` or
``restore`` can change it, and ``snapshot()`` keeps returning a plain, mutable
``dict`` the caller owns.

The shared snapshot may hold read-only sequences where the state holds lists,
so its content is compared through ``_thawed``, which turns every mapping into
a ``dict`` and every list or tuple into a ``list``. Byte equality is checked
separately with ``json.dumps``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

import pytest

from genesis import runtime
from genesis.runtime import StateStore

SCHEMA: dict[str, Any] = {
    "count": int,
    "ratio": float,
    "flag": bool,
    "name": str,
    "posts": dict,
    "feed": list,
}

INITIAL: dict[str, Any] = {
    "count": 3,
    "ratio": 1.0,
    "flag": True,
    "name": "alpha",
    "posts": {"a": ["first"], "meta": {"seen": 2, "weight": 0.5}},
    "feed": [{"id": 1, "tags": ["x", "y"]}, {"id": 2, "tags": []}],
}

DECLARED = set(SCHEMA)


def _store() -> StateStore:
    return StateStore(SCHEMA, copy.deepcopy(INITIAL))


def _thawed(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thawed(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thawed(item) for item in value]
    return value


def _nested_change(store: StateStore) -> int:
    """Apply a keyed append and a put into ``posts`` and an append to ``feed``."""
    return store.apply(
        [
            {"field": "posts", "op": "append", "key": "a", "value": "second"},
            {"field": "posts", "op": "put", "key": "b", "value": {"n": 1}},
            {"field": "feed", "op": "append", "value": {"id": 3, "tags": ["z"]}},
            {"field": "count", "op": "increment", "value": 1},
        ],
        DECLARED,
    )


# Criterion 1: one snapshot per state version.


def test_repeated_calls_at_one_version_return_the_same_object() -> None:
    store = _store()
    first = store.shared_snapshot()
    assert isinstance(first, Mapping)
    assert store.shared_snapshot() is first
    assert store.shared_snapshot() is first
    assert _thawed(first) == store.snapshot()


def test_apply_and_restore_each_give_a_new_snapshot_equal_to_the_state() -> None:
    store = _store()
    before_state, before_version = store.snapshot(), store.version
    first = store.shared_snapshot()

    _nested_change(store)
    after_apply = store.shared_snapshot()
    assert after_apply is not first
    assert _thawed(after_apply) == store.snapshot()
    assert store.shared_snapshot() is after_apply

    store.restore(before_state, before_version)
    after_restore = store.shared_snapshot()
    assert after_restore is not after_apply
    assert after_restore is not first
    assert _thawed(after_restore) == store.snapshot() == before_state
    assert store.shared_snapshot() is after_restore


def _count_whole_state_copies(monkeypatch: pytest.MonkeyPatch, fields: set[str]) -> list[int]:
    calls = [0]
    real_deepcopy = runtime.copy.deepcopy
    real_freeze = runtime._freeze

    def is_whole_state(value: Any) -> bool:
        return isinstance(value, Mapping) and set(value.keys()) == fields

    def counting_deepcopy(value: Any, *args: Any, **kwargs: Any) -> Any:
        if is_whole_state(value):
            calls[0] += 1
        return real_deepcopy(value, *args, **kwargs)

    def counting_freeze(value: Any) -> Any:
        if is_whole_state(value):
            calls[0] += 1
        return real_freeze(value)

    monkeypatch.setattr(runtime.copy, "deepcopy", counting_deepcopy)
    monkeypatch.setattr(runtime, "_freeze", counting_freeze)
    return calls


def test_the_shared_snapshot_copies_the_whole_state_at_most_once_per_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store()
    calls = _count_whole_state_copies(monkeypatch, set(INITIAL))

    for _ in range(5):
        store.shared_snapshot()
    assert calls[0] <= 1, f"{calls[0]} whole-state copies at one state version"

    _nested_change(store)
    calls[0] = 0
    for _ in range(5):
        store.shared_snapshot()
    assert calls[0] <= 1, f"{calls[0]} whole-state copies at the next state version"


# Criterion 2: no reader reaches another.


def _attempt(change: Any) -> bool:
    """Run ``change``; whether it was refused with ``TypeError`` or ``AttributeError``."""
    try:
        change()
    except (TypeError, AttributeError):
        return True
    return False


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda s: s.__setitem__("count", 99), id="top-level-assign"),
        pytest.param(lambda s: s.__delitem__("name"), id="top-level-delete"),
        pytest.param(lambda s: s["posts"].__setitem__("b", ["new"]), id="nested-dict-assign"),
        pytest.param(lambda s: s["posts"].__delitem__("a"), id="nested-dict-delete"),
        pytest.param(lambda s: s["posts"]["meta"].__setitem__("seen", 9), id="deep-dict-assign"),
        pytest.param(lambda s: s["posts"]["a"].append("x"), id="list-under-key-append"),
        pytest.param(lambda s: s["feed"].append({"id": 9}), id="nested-list-append"),
        pytest.param(lambda s: s["feed"].__setitem__(0, {"id": 9}), id="nested-list-assign"),
        pytest.param(lambda s: s["feed"].__delitem__(0), id="nested-list-delete"),
        pytest.param(lambda s: s["feed"][0]["tags"].append("w"), id="deep-list-append"),
        pytest.param(lambda s: s["feed"][0].__setitem__("id", 9), id="dict-in-list-assign"),
    ],
)
def test_a_change_through_the_shared_snapshot_reaches_no_other_reader(change: Any) -> None:
    store = _store()
    shared = store.shared_snapshot()
    expected = copy.deepcopy(INITIAL)

    refused = _attempt(lambda: change(shared))

    assert store.snapshot() == expected
    assert _thawed(store.shared_snapshot()) == expected
    if not refused:
        pytest.fail("the shared snapshot accepted a change that another holder of it can see")


# Criterion 3: a snapshot kept from an earlier version still shows that version.


def test_a_snapshot_taken_before_an_apply_still_shows_the_earlier_state() -> None:
    store = _store()
    shared = store.shared_snapshot()
    held_posts = shared["posts"]
    held_list = shared["posts"]["a"]
    held_feed = shared["feed"]

    _nested_change(store)
    store.apply({"name": "beta", "ratio": 2.5}, DECLARED)

    assert _thawed(shared) == INITIAL
    assert _thawed(held_posts) == INITIAL["posts"]
    assert _thawed(held_list) == ["first"]
    assert _thawed(held_feed) == INITIAL["feed"]
    now = store.snapshot()
    assert now["posts"]["a"] == ["first", "second"]
    assert now["posts"]["b"] == {"n": 1}
    assert now["feed"][-1] == {"id": 3, "tags": ["z"]}


# Criterion 4: ``snapshot()`` is still a caller-owned, mutable copy.


def test_snapshot_is_a_mutable_dict_the_caller_owns() -> None:
    store = _store()
    owned = store.snapshot()
    assert type(owned) is dict
    owned["count"] = 99
    owned["posts"]["a"].append("mine")
    owned["posts"]["meta"]["seen"] = 0
    owned["feed"][0]["tags"].append("mine")
    del owned["name"]
    assert store.snapshot() == INITIAL


def test_changing_a_snapshot_copy_does_not_reach_the_shared_snapshot() -> None:
    store = _store()
    shared = store.shared_snapshot()
    owned = store.snapshot()
    owned["count"] = 99
    owned["posts"]["a"].append("mine")
    owned["feed"].append({"id": 9})
    assert _thawed(shared) == INITIAL
    assert _thawed(store.shared_snapshot()) == INITIAL
    assert store.shared_snapshot() is shared


# Criterion 5: the commit path's apply-then-restore.


def test_restore_after_a_failed_commit_keeps_every_handed_out_snapshot() -> None:
    store = _store()
    # The commit path: state_before is taken, the effects are applied, then the
    # durable commit fails and the store is restored.
    state_before, version_before = store.snapshot(), store.version
    shared_before = store.shared_snapshot()

    _nested_change(store)
    applied_state = store.snapshot()
    shared_after_apply = store.shared_snapshot()
    assert store.version == version_before + 1

    store.restore(state_before, version_before)

    assert store.snapshot() == INITIAL
    assert store.version == version_before
    assert _thawed(shared_before) == INITIAL
    assert _thawed(shared_after_apply) == applied_state
    assert _thawed(store.shared_snapshot()) == INITIAL

    # The state given to restore is the caller's; changing it afterwards does
    # not reach the store or its shared snapshot.
    state_before["posts"]["a"].append("late")
    assert store.snapshot() == INITIAL
    assert _thawed(store.shared_snapshot()) == INITIAL


# Criterion 6: the shared snapshot writes the same JSON bytes.


def test_the_shared_snapshot_writes_the_same_json_bytes_as_snapshot() -> None:
    store = _store()
    shared = store.shared_snapshot()
    assert json.dumps(shared, sort_keys=True) == json.dumps(store.snapshot(), sort_keys=True)

    _nested_change(store)
    store.apply({"ratio": 3.0, "flag": False}, DECLARED)
    shared = store.shared_snapshot()
    plain = json.dumps(store.snapshot(), sort_keys=True)
    assert json.dumps(shared, sort_keys=True) == plain
    assert '"ratio": 3.0' in plain
    assert '"flag": false' in plain


# Criterion 8: the docstring states the snapshot contract.


def test_the_state_store_docstring_states_the_snapshot_contract() -> None:
    doc = StateStore.__doc__ or ""
    assert "shared_snapshot" in doc
    assert "snapshot()" in doc
    assert "read-only" in doc.lower()
    assert "version" in doc.lower()
