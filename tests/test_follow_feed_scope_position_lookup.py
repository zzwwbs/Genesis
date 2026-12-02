"""A digit actor id must not index a list of records by position (Issue #145).

Before this slice an actor id could not start with a digit, so a selector such
as ``state.users.${actor}.follows`` could only resolve to nothing. Accepting
integer population ids made that spelling dangerous: ``_resolve_path`` indexes a
list by any all-digit path step, so an actor id of ``0`` would silently read
``users[0]`` -- another actor's record, or the right one only by accident.

A list is not indexed by an actor id. When ``${actor}`` fills a list-indexed
step, the lookup is refused with a ``CONTEXT_SCOPE`` error that points at the
``actor_record`` entry. A literal digit step written in the package, and a
digit actor id used as a mapping key, keep their present meaning.
"""

from __future__ import annotations

from typing import Any

import pytest

from genesis.runtime import ContextEngine, ProcessInvocation, expand_actor_instances

FOLLOWS = {"actor_record": "state.users", "list": "follows"}


def _feed(rule_in: Any, state: dict[str, Any], *actors: str) -> list[str]:
    policy = {"allow": ["posts"], "scope": {"posts": {"field": "author", "in": rule_in}}}
    engine = ContextEngine({"p": policy})
    invocation = ProcessInvocation("inv", "run", "proc", actor_ids=actors)
    return [post["text"] for post in engine.build("p", invocation, state).data["posts"]]


def _scope_error(rule_in: Any, state: dict[str, Any], *actors: str) -> str:
    with pytest.raises(ValueError) as caught:
        _feed(rule_in, state, *actors)
    message = str(caught.value)
    assert message.startswith("CONTEXT_SCOPE:"), message
    return message


# The records are deliberately out of position order: position 0 is id 1, so a
# digit lookup gives actor 0 another actor's feed rather than its own.
OUT_OF_ORDER_STATE: dict[str, Any] = {
    "users": [
        {"id": 1, "follows": [0]},
        {"id": 0, "follows": [2]},
        {"id": 2, "follows": [1]},
    ],
    "posts": [
        {"author": 0, "text": "by0"},
        {"author": 1, "text": "by1"},
        {"author": 2, "text": "by2"},
    ],
}


@pytest.mark.parametrize("actor", ["0", "1", "2", "9"])
def test_the_scope_selector_refuses_a_list_indexed_by_a_digit_actor_id(actor: str) -> None:
    message = _scope_error("state.users.${actor}.follows", OUT_OF_ORDER_STATE, actor)
    assert "not indexed by an actor id" in message
    assert "actor_record" in message


def test_the_actor_record_entry_reads_the_same_population_by_id() -> None:
    # The correct spelling for the state above: actor 0 follows [2], and the
    # records' positions do not decide whose feed it sees.
    assert _feed([FOLLOWS], OUT_OF_ORDER_STATE, "0") == ["by2"]
    assert _feed([FOLLOWS], OUT_OF_ORDER_STATE, "1") == ["by0"]
    assert _feed([FOLLOWS], OUT_OF_ORDER_STATE, "2") == ["by1"]


def test_the_per_source_route_refuses_a_list_indexed_by_a_digit_actor_id() -> None:
    # The other ``${actor}`` route: a per source, resolved through _resolve_per
    # and then _selector_ids. The rows are out of position order again.
    state = {
        "users": [{"id": 0}, {"id": 1}],
        "rows": [
            {"id": "r1", "items": [{"id": "b"}]},
            {"id": "r0", "items": [{"id": "a"}]},
        ],
    }
    process = {
        "id": "proc",
        "actors": {
            "source": "users",
            "id_field": "id",
            "per": {"source": "rows.${actor}.items", "id_field": "id"},
        },
    }
    with pytest.raises(ValueError) as caught:
        expand_actor_instances(process, state)
    message = str(caught.value)
    assert message.startswith("CONTEXT_SCOPE:"), message
    assert "not indexed by an actor id" in message
    assert "actor_record" in message


def test_a_non_digit_actor_id_through_a_list_stays_an_empty_feed() -> None:
    # The behaviour criterion 13 pins: a relation held as a list of records is
    # not reached by a named actor id, and that stays an empty feed.
    for actor in ("u1", "u2", "u3"):
        assert _feed("state.users.${actor}.follows", OUT_OF_ORDER_STATE, actor) == []


def test_a_literal_digit_step_still_indexes_a_list() -> None:
    state = {
        "feeds": [{"author": "u2"}],
        "posts": [
            {"author": "u2", "text": "u2-a"},
            {"author": "u1", "text": "u1-a"},
        ],
    }
    assert _feed("state.feeds.0.author", state, "u1") == ["u2-a"]


def test_a_digit_actor_id_still_keys_a_mapping() -> None:
    # A relation keyed by actor id is the case string selectors already serve.
    state = {
        "follows": {"0": ["1"], "1": []},
        "posts": [
            {"author": "1", "text": "by1"},
            {"author": "0", "text": "by0"},
        ],
    }
    assert _feed("state.follows.${actor}", state, "0") == ["by1"]
