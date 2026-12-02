"""The actor_record scope selector: each actor's feed from its own record (Issue #145).

A scope rule's ``in`` may hold a mapping ``{actor_record, id_field, list}`` that
finds each acting actor's own record in a list-of-records population and keeps
the items whose field is in that record's list. Every test here assembles
context through the runtime's context engine with a policy given directly, as
the scope tests in ``tests/test_engine_gaps.py`` do.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

# --- helpers ----------------------------------------------------------------------


def _build(policy: dict[str, Any], state: dict[str, Any], actors: tuple[str, ...]) -> Any:
    from genesis.runtime import ContextEngine, ProcessInvocation

    engine = ContextEngine({"p": policy})
    invocation = ProcessInvocation("inv", "run", "proc", actor_ids=actors)
    return engine.build("p", invocation, state)


def _feed(rule_in: Any, state: dict[str, Any], *actors: str) -> list[str]:
    """The texts of the posts the acting actors see under ``scope.posts.in``."""
    envelope = _build(
        {"allow": ["posts"], "scope": {"posts": {"field": "author", "in": rule_in}}},
        state,
        tuple(actors),
    )
    return [post["text"] for post in envelope.data["posts"]]


FOLLOWS = {"actor_record": "state.users", "list": "follows"}

POSTS = [
    {"author": "u1", "text": "u1-a"},
    {"author": "u2", "text": "u2-a"},
    {"author": "u3", "text": "u3-a"},
    {"author": "u2", "text": "u2-b"},
    {"author": "u1", "text": "u1-b"},
]


def _state(users: Any = None, *, absent: bool = False) -> dict[str, Any]:
    state: dict[str, Any] = {"posts": [dict(post) for post in POSTS]}
    if not absent:
        state["users"] = (
            [
                {"id": "u1", "follows": ["u2"]},
                {"id": "u2", "follows": ["u1", "u3"]},
                {"id": "u3", "follows": []},
            ]
            if users is None
            else users
        )
    return state


def _scope_error(rule_in: Any, state: dict[str, Any], *actors: str) -> str:
    with pytest.raises(ValueError) as caught:
        _feed(rule_in, state, *actors)
    message = str(caught.value)
    assert message.startswith("CONTEXT_SCOPE:"), message
    return message


# --- criterion 1: the per-actor feed -----------------------------------------------


def test_each_user_sees_only_the_posts_of_the_accounts_it_follows() -> None:
    state = _state()
    assert _feed([FOLLOWS], state, "u1") == ["u2-a", "u2-b"]
    assert _feed([FOLLOWS], state, "u2") == ["u1-a", "u3-a", "u1-b"]
    assert _feed([FOLLOWS], state, "u3") == []


def test_a_single_actor_record_mapping_needs_no_list_around_it() -> None:
    state = _state()
    assert _feed(dict(FOLLOWS), state, "u1") == ["u2-a", "u2-b"]
    assert _feed(dict(FOLLOWS), state, "u2") == ["u1-a", "u3-a", "u1-b"]
    assert _feed(dict(FOLLOWS), state, "u3") == []


# --- criterion 2: union over the acting actors -------------------------------------


def test_a_multi_actor_invocation_sees_the_union_of_the_acting_actors_lists() -> None:
    users = [
        {"id": "u1", "follows": ["u2"]},
        {"id": "u2", "follows": ["u1"]},
        {"id": "u3", "follows": ["u4"]},
        {"id": "u4", "follows": []},
    ]
    state = _state(users)
    state["posts"].append({"author": "u4", "text": "u4-a"})
    # u1 follows u2, u3 follows u4: the pair sees u2 and u4, and neither actor's own.
    assert _feed([FOLLOWS], state, "u1", "u3") == ["u2-a", "u2-b", "u4-a"]


# --- criterion 3: combined with a string selector ----------------------------------


def test_an_actor_record_entry_combines_with_a_string_selector() -> None:
    state = _state()
    rule_in = ["actor.ids", dict(FOLLOWS)]
    assert _feed(rule_in, state, "u1") == ["u1-a", "u2-a", "u2-b", "u1-b"]
    assert _feed(rule_in, state, "u3") == ["u3-a"]


# --- criterion 4: id_field ---------------------------------------------------------


def test_id_field_defaults_to_id() -> None:
    state = _state()
    explicit = {**FOLLOWS, "id_field": "id"}
    assert _feed([explicit], state, "u1") == _feed([FOLLOWS], state, "u1") == ["u2-a", "u2-b"]


def test_a_population_keyed_by_another_field_is_found_by_id_field() -> None:
    users = [
        {"handle": "u1", "follows": ["u3"]},
        {"handle": "u2", "follows": ["u1"]},
    ]
    rule_in = [{"actor_record": "state.users", "id_field": "handle", "list": "follows"}]
    assert _feed(rule_in, _state(users), "u1") == ["u3-a"]
    assert _feed(rule_in, _state(users), "u2") == ["u1-a", "u1-b"]


# --- criterion 5: a field holding several identities -------------------------------


def test_a_post_with_several_authors_is_kept_when_any_is_followed() -> None:
    state = _state()
    state["posts"] = [
        {"author": ["u3", "u2"], "text": "joint"},
        {"author": ["u1", "u3"], "text": "other"},
        {"author": [], "text": "nobody"},
    ]
    assert _feed([FOLLOWS], state, "u1") == ["joint"]


# --- criterion 6: the empty set ----------------------------------------------------


def test_an_acting_actor_with_no_record_sees_nothing() -> None:
    assert _feed([FOLLOWS], _state(), "u9") == []


def test_a_matched_record_without_the_list_field_sees_nothing() -> None:
    users = [{"id": "u1"}, {"id": "u2", "follows": ["u1"]}]
    assert _feed([FOLLOWS], _state(users), "u1") == []


def test_a_matched_record_whose_list_is_none_sees_nothing() -> None:
    users = [{"id": "u1", "follows": None}, {"id": "u2", "follows": ["u1"]}]
    assert _feed([FOLLOWS], _state(users), "u1") == []


def test_an_absent_population_contributes_nothing() -> None:
    assert _feed([FOLLOWS], _state(absent=True), "u1") == []


def test_a_none_population_contributes_nothing() -> None:
    state = _state()
    state["users"] = None
    assert _feed([FOLLOWS], state, "u1") == []


def test_an_empty_population_contributes_nothing() -> None:
    assert _feed([FOLLOWS], _state([]), "u1") == []


def test_an_empty_actor_record_still_unions_with_a_string_selector() -> None:
    assert _feed(["actor.ids", dict(FOLLOWS)], _state([]), "u1") == ["u1-a", "u1-b"]


# --- criterion 7: malformed populations and records --------------------------------


@pytest.mark.parametrize(
    "population",
    [{"u1": {"follows": ["u2"]}}, "u1,u2", 7],
    ids=["mapping", "string", "number"],
)
def test_a_population_that_is_not_a_list_is_refused(population: Any) -> None:
    message = _scope_error([FOLLOWS], _state(population), "u1")
    assert "state.users" in message


def test_a_population_element_that_is_not_a_mapping_is_refused_by_index() -> None:
    users = [{"id": "a", "follows": []}, {"id": "b", "follows": []}, "c"]
    message = _scope_error([FOLLOWS], _state(users), "a")
    assert "state.users" in message
    assert re.search(r"\b2\b", message), message


def test_a_record_without_the_id_field_is_refused() -> None:
    users = [{"id": "u1", "follows": ["u2"]}, {"name": "u2", "follows": []}]
    message = _scope_error([FOLLOWS], _state(users), "u1")
    assert "state.users" in message


def test_a_record_without_a_custom_id_field_is_refused() -> None:
    users = [{"handle": "u1", "follows": ["u2"]}, {"id": "u2", "follows": []}]
    rule_in = [{"actor_record": "state.users", "id_field": "handle", "list": "follows"}]
    message = _scope_error(rule_in, _state(users), "u1")
    assert "state.users" in message


@pytest.mark.parametrize("bad_id", [True, 1.5, None], ids=["boolean", "float", "none"])
def test_an_id_that_is_not_a_string_or_integer_is_refused(bad_id: Any) -> None:
    users = [{"id": "u1", "follows": ["u2"]}, {"id": bad_id, "follows": []}]
    message = _scope_error([FOLLOWS], _state(users), "u1")
    assert "state.users" in message


# --- criterion 8: ids compared as strings, duplicates refused ----------------------


def test_an_integer_id_is_found_for_the_actor_named_by_its_string() -> None:
    users = [{"id": 7, "follows": ["u2"]}, {"id": "u2", "follows": []}]
    assert _feed([FOLLOWS], _state(users), "7") == ["u2-a", "u2-b"]


@pytest.mark.parametrize(
    ("first", "second", "named"),
    [(7, "7", "7"), ("u1", "u1", "u1")],
    ids=["int-and-string", "same-string"],
)
def test_a_duplicated_id_of_the_acting_actor_is_refused(
    first: Any, second: Any, named: str
) -> None:
    users = [
        {"id": first, "follows": ["u2"]},
        {"id": "u3", "follows": []},
        {"id": second, "follows": ["u3"]},
    ]
    message = _scope_error([FOLLOWS], _state(users), named)
    assert "state.users" in message
    assert named in message


@pytest.mark.parametrize(
    ("first", "second", "named"),
    [(7, "7", "7"), ("u1", "u1", "u1")],
    ids=["int-and-string", "same-string"],
)
def test_a_duplicated_id_of_another_actor_is_refused(first: Any, second: Any, named: str) -> None:
    users = [
        {"id": first, "follows": ["u2"]},
        {"id": "u3", "follows": ["u2"]},
        {"id": second, "follows": ["u3"]},
    ]
    message = _scope_error([FOLLOWS], _state(users), "u3")
    assert named in message


def test_a_duplicated_id_is_refused_even_when_the_actor_has_no_record() -> None:
    users = [{"id": "u2", "follows": []}, {"id": "u2", "follows": ["u1"]}]
    message = _scope_error([FOLLOWS], _state(users), "u9")
    assert "u2" in message


# --- criterion 9: the acting actor's list ------------------------------------------


@pytest.mark.parametrize(
    "bad_list",
    ["u2", {"u2": True}, 3, ["u2", {"id": "u3"}], ["u2", ["u3"]], ["u2", None]],
    ids=["string", "mapping", "number", "mapping-entry", "list-entry", "none-entry"],
)
def test_a_malformed_list_on_the_acting_actors_record_is_refused(bad_list: Any) -> None:
    users = [{"id": "u1", "follows": bad_list}, {"id": "u2", "follows": []}]
    message = _scope_error([FOLLOWS], _state(users), "u1")
    assert "state.users" in message


def test_a_tuple_list_and_scalar_entries_are_accepted() -> None:
    users = [{"id": "u1", "follows": ("u2", 3, 1.5, True)}, {"id": "u2", "follows": []}]
    assert _feed([FOLLOWS], _state(users), "u1") == ["u2-a", "u2-b"]


@pytest.mark.parametrize(
    "bad_list",
    ["u1", {"u1": True}, 3, ["u1", {"id": "u3"}]],
    ids=["string", "mapping", "number", "mapping-entry"],
)
def test_a_malformed_list_on_another_record_does_not_fail_the_call(bad_list: Any) -> None:
    users = [
        {"id": "u1", "follows": ["u2"]},
        {"id": "u2", "follows": bad_list},
        {"id": "u3", "follows": []},
    ]
    assert _feed([FOLLOWS], _state(users), "u1") == ["u2-a", "u2-b"]


# --- criterion 10: malformed entries -----------------------------------------------


@pytest.mark.parametrize(
    "entry",
    [
        {**FOLLOWS, "filter": "x"},
        {"list": "follows"},
        {"actor_record": "state.users"},
        {"actor_record": "", "list": "follows"},
        {"actor_record": "state.users", "list": ""},
        {"actor_record": "state.users", "list": "follows", "id_field": ""},
        {"actor_record": 3, "list": "follows"},
        {"actor_record": "state.users", "list": ["follows"]},
        {"actor_record": "state.users", "list": "follows", "id_field": None},
        {"actor_record": "state.users", "list": "follows.ids"},
        {"actor_record": "state.users", "list": "follows", "id_field": "meta.id"},
        {"actor_record": "users", "list": "follows"},
        {"actor_record": "actor.ids", "list": "follows"},
    ],
    ids=[
        "unknown-key",
        "no-actor-record",
        "no-list",
        "empty-actor-record",
        "empty-list",
        "empty-id-field",
        "actor-record-not-string",
        "list-not-string",
        "id-field-none",
        "dotted-list",
        "dotted-id-field",
        "actor-record-without-state",
        "actor-record-other-root",
    ],
)
def test_a_malformed_actor_record_entry_is_refused(entry: dict[str, Any]) -> None:
    _scope_error([entry], _state(), "u1")


# --- criterion 11: existing string selectors are unchanged -------------------------

# Projections and digests recorded at b1d6267, before the actor_record entry.
STRING_STATE: dict[str, Any] = {
    "posts": [
        {"author": "u1", "text": "p1"},
        {"author": "u2", "text": "p2"},
        {"author": "u3", "text": "p3"},
        {"author": "u2", "text": "p4"},
    ],
    "follows": {"u1": ["u2"], "u2": ["u1", "u3"]},
    "feeds": {"u1": [{"author": "u3"}], "u2": [{"author": "u1"}]},
    "inbox": {"u1": {"text": "hi"}, "u2": {"text": "yo"}, "u3": {"text": "no"}},
}

SELECTOR_NAMES = {
    "actor.ids": "own",
    "state.follows.${actor}": "keyed-relation",
    "state.feeds.${actor}.*.author": "wildcard",
}

RECORDED_STRING_SCOPES = [
    (
        "actor.ids",
        ("u1",),
        ["p1"],
        "f2e37835c1c5a6b2dbc2ea3b11131d43f59ad0c082760d2a187ad69cd6c9fd46",
    ),
    (
        "actor.ids",
        ("u2",),
        ["p2", "p4"],
        "478313034f75983d5fd8368a26512383636285aa01f0b45160dcef7e9b5437fe",
    ),
    (
        "actor.ids",
        ("u1", "u2"),
        ["p1", "p2", "p4"],
        "d59237db4389ee6be5bf7b6674eccb0e416c5486a6299455f7566b1d47cdd84a",
    ),
    (
        "state.follows.${actor}",
        ("u1",),
        ["p2", "p4"],
        "478313034f75983d5fd8368a26512383636285aa01f0b45160dcef7e9b5437fe",
    ),
    (
        "state.follows.${actor}",
        ("u2",),
        ["p1", "p3"],
        "b3fef0cf8cab15e7fe97fbffa991f61966863ca22466329cb2c1bc59e0c3f8cb",
    ),
    (
        "state.follows.${actor}",
        ("u1", "u2"),
        ["p1", "p2", "p3", "p4"],
        "65ac556637d4bee8f6ba71818a6321fdc537905bf63253da044126b9fdbbda6a",
    ),
    (
        "state.feeds.${actor}.*.author",
        ("u1",),
        ["p3"],
        "92d40025bbba1007f6aee86393e2351ab57e6036089e26b01f18659d11ca4019",
    ),
    (
        "state.feeds.${actor}.*.author",
        ("u2",),
        ["p1"],
        "f2e37835c1c5a6b2dbc2ea3b11131d43f59ad0c082760d2a187ad69cd6c9fd46",
    ),
    (
        "state.feeds.${actor}.*.author",
        ("u1", "u2"),
        ["p1", "p3"],
        "b3fef0cf8cab15e7fe97fbffa991f61966863ca22466329cb2c1bc59e0c3f8cb",
    ),
]


@pytest.mark.parametrize(
    ("selector", "actors", "texts", "digest"),
    RECORDED_STRING_SCOPES,
    ids=[
        f"{SELECTOR_NAMES[selector]}-{'+'.join(actors)}"
        for selector, actors, _t, _d in RECORDED_STRING_SCOPES
    ],
)
def test_a_string_selector_assembles_the_recorded_projection_and_digest(
    selector: str, actors: tuple[str, ...], texts: list[str], digest: str
) -> None:
    envelope = _build(
        {"allow": ["posts"], "scope": {"posts": {"field": "author", "in": selector}}},
        STRING_STATE,
        actors,
    )
    assert [post["text"] for post in envelope.data["posts"]] == texts
    assert envelope.content_hash == digest


@pytest.mark.parametrize(
    ("actors", "keys", "digest"),
    [
        (("u1",), ["u1"], "f99a91f6672652b7a33f745b85d426e05a7d02b13f22a697de245f2d1905d847"),
        (
            ("u1", "u3"),
            ["u1", "u3"],
            "afd39b8959127bb7f235652ec44ad6735393efbdc23fa8edc07ad3069103da67",
        ),
    ],
    ids=["u1", "u1+u3"],
)
def test_a_key_scope_assembles_the_recorded_projection_and_digest(
    actors: tuple[str, ...], keys: list[str], digest: str
) -> None:
    envelope = _build(
        {"allow": ["inbox"], "scope": {"inbox": {"field": "__key__", "in": "actor.ids"}}},
        STRING_STATE,
        actors,
    )
    assert list(envelope.data["inbox"]) == keys
    assert envelope.content_hash == digest


# --- criterion 13: the defect as it could be written before ------------------------


def test_a_path_through_a_list_of_records_still_gives_an_empty_feed() -> None:
    # The only spelling available before this slice. It resolves to nothing for
    # every actor, and string selectors keep that meaning.
    for actor in ("u1", "u2", "u3"):
        assert _feed("state.users.${actor}.follows", _state(), actor) == []
