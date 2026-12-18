"""A follow feed declared in a package compiles, is checked, and runs (Issue #147).

Part one (Issue #145) taught the runtime to resolve an ``actor_record`` entry in
a scope rule's ``in``. These tests pin the second part: the compiler accepts the
entries the runtime accepts and refuses the others by code, the measurement-leak
and information-timing analyses read the entry as a read of its population
state, and a package compiled through ``GenesisService.compile_study`` gives each
actor the feed its own record names.

Every package here is written to disk and compiled through the service, as
``tests/test_review_fixes_september.py`` ``_review_package`` does. Modules the
slice changes are imported inside each test so the file collects on the base.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

FOLLOWS: dict[str, Any] = {"actor_record": "state.users", "list": "follows"}

USERS: list[dict[str, Any]] = [
    {"id": "u1", "follows": ["u2"]},
    {"id": "u2", "follows": ["u1", "u3"]},
    {"id": "u3", "follows": []},
]

POSTS: list[dict[str, Any]] = [
    {"author": "u1", "text": "u1-a"},
    {"author": "u2", "text": "u2-a"},
    {"author": "u3", "text": "u3-a"},
    {"author": "u2", "text": "u2-b"},
    {"author": "u1", "text": "u1-b"},
]

SCOPE_PATH = "domain.visibility.feed.scope.posts"

# What the compiler said of any mapping in 'in' at 143c3ef (criterion 11).
GENERIC_REFUSAL = "selector paths must be non-empty strings"

_UNSET: Any = object()


# --- helpers ----------------------------------------------------------------------


def _users_state(initial: Any = _UNSET, value_type: str = "array") -> dict[str, Any]:
    state: dict[str, Any] = {"id": "users", "value_type": value_type}
    if initial is not _UNSET:
        state["initial"] = initial
    return state


def _reader(**extra: Any) -> dict[str, Any]:
    return {
        "id": "read",
        "executor": {
            "mode": "computational",
            "parameters": {"entry_point": "tests.follow_feed_executors:record"},
        },
        "context_policy": "feed",
        "actors": {"ids": ["u1", "u2", "u3"]},
        "trigger": {"type": "phase", "phase": 0, "repeat": False},
        **extra,
    }


def _package(
    workspace: Path,
    *,
    rule_in: Any = _UNSET,
    rule: Any = _UNSET,
    states: list[dict[str, Any]] | None = None,
    initialization: dict[str, Any] | None = None,
    processes: list[dict[str, Any]] | None = None,
    data: dict[str, Any] | None = None,
) -> Path:
    import json

    import yaml

    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "pkg"
    source.mkdir(exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "feed"}
    if rule is _UNSET:
        rule = {"field": "author", "in": [dict(FOLLOWS)] if rule_in is _UNSET else rule_in}
    policy = {"id": "feed", "allow": ["posts"], "scope": {"posts": rule}}
    if states is None:
        states = [_users_state(USERS)]
    states = [*states, {"id": "posts", "value_type": "array", "initial": POSTS}]
    domain: dict[str, Any] = {**base, "visibility": [policy], "states": states}
    if initialization is not None:
        domain["initialization"] = initialization
    files = {
        "study": {**base, "title": "feed"},
        "openness": {**base, "processes": processes or [_reader()]},
        "theory": {**base, "theory_family": "exploratory"},
        "domain": domain,
        "protocol": {**base, "time_model": {"type": "rounds", "start": 0, "end": 0}},
        "outcomes": {**base, "datasets": [], "outcomes": []},
        "models": {**base, "models": []},
    }
    for name, value in files.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump(value, sort_keys=False))
    for relative, content in (data or {}).items():
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(content))
    return source


def _diagnostics(build_or_issue: Any) -> list[tuple[str, str, str]]:
    """(code, path, message) of each diagnostic a compile gave, errors or warnings."""
    found: list[tuple[str, str, str]] = []
    if isinstance(build_or_issue, dict):
        for warning in build_or_issue.get("warnings") or ():
            if isinstance(warning, dict):
                found.append(
                    (
                        str(warning.get("code")),
                        str(warning.get("path") or warning.get("json_pointer")),
                        str(warning.get("message")),
                    )
                )
            else:
                found.append(
                    (
                        str(getattr(warning, "code", "")),
                        str(getattr(warning, "json_pointer", "")),
                        str(getattr(warning, "message", "")),
                    )
                )
        return found
    for record in build_or_issue.issues:
        found.append((record.code, record.json_pointer, record.message))
    return found


def _compile(tmp_path: Path, name: str = "ws", **package: Any) -> tuple[bool, Any]:
    """Compile a package through the service: (compiled, build or ValidationIssue)."""
    from genesis.compiler import ValidationIssue
    from genesis.service import GenesisService

    workspace = tmp_path / name
    source = _package(workspace, **package)
    service = GenesisService(workspace)
    try:
        try:
            return True, service.compile_study(source, "builds/b")
        except ValidationIssue as issue:
            return False, issue
    finally:
        service.close()


def _scope_diagnostics(result: Any) -> list[tuple[str, str, str]]:
    return [item for item in _diagnostics(result) if item[0].startswith("CONTEXT_SCOPE")]


def _compiles_clean(tmp_path: Path, **package: Any) -> None:
    compiled, result = _compile(tmp_path, **package)
    assert compiled, _diagnostics(result)
    assert _scope_diagnostics(result) == []


def _refused(tmp_path: Path, code: str, **package: Any) -> str:
    """Compile, expect a refusal with ``code`` at the scope path, return its message."""
    compiled, result = _compile(tmp_path, **package)
    assert not compiled, "the package compiled"
    scope = _scope_diagnostics(result)
    matching = [item for item in scope if item[0] == code]
    assert matching, scope
    assert all(path == SCOPE_PATH for _code, path, _message in matching), matching
    # The refusal is the reason this case is wrong, not the blanket refusal of
    # every mapping that the compiler gave before it knew the entry.
    assert not any(message == GENERIC_REFUSAL for _code, _path, message in scope), scope
    return " ".join(message for _code, _path, message in matching)


def _runtime_refusal(entry: Any, users: Any = None) -> str:
    """The runtime's CONTEXT_SCOPE reason for an ``in`` holding ``entry``."""
    from genesis.runtime import ContextEngine, ProcessInvocation

    policy = {"allow": ["posts"], "scope": {"posts": {"field": "author", "in": [entry]}}}
    engine = ContextEngine({"p": policy})
    invocation = ProcessInvocation("inv", "run", "proc", actor_ids=("u1",))
    state = {"posts": [dict(post) for post in POSTS], "users": USERS if users is None else users}
    with pytest.raises(ValueError) as caught:
        engine.build("p", invocation, state)
    message = str(caught.value)
    assert message.startswith("CONTEXT_SCOPE:"), message
    return message.removeprefix("CONTEXT_SCOPE:").strip()


def _runtime_feed(rule_in: Any, users: Any, actor: str) -> list[str]:
    from genesis.runtime import ContextEngine, ProcessInvocation

    policy = {"allow": ["posts"], "scope": {"posts": {"field": "author", "in": rule_in}}}
    engine = ContextEngine({"p": policy})
    invocation = ProcessInvocation("inv", "run", "proc", actor_ids=(actor,))
    state = {"posts": [dict(post) for post in POSTS], "users": users}
    envelope = engine.build("p", invocation, state)
    return [post["text"] for post in envelope.data["posts"]]


# --- criterion 1: the entry compiles -----------------------------------------------

HANDLE_USERS = [
    {"handle": "u1", "follows": ["u2"]},
    {"handle": "u2", "follows": ["u1", "u3"]},
    {"handle": "u3", "follows": []},
]

ACCEPTED: list[tuple[str, Any, Any]] = [
    ("list", [dict(FOLLOWS)], USERS),
    ("single-mapping", dict(FOLLOWS), USERS),
    ("id-field-handle", [{**FOLLOWS, "id_field": "handle"}], HANDLE_USERS),
    ("beside-actor-ids", ["actor.ids", dict(FOLLOWS)], USERS),
]


@pytest.mark.parametrize(
    ("rule_in", "users"),
    [(rule_in, users) for _name, rule_in, users in ACCEPTED],
    ids=[name for name, _rule_in, _users in ACCEPTED],
)
def test_a_follow_feed_entry_compiles(tmp_path: Path, rule_in: Any, users: Any) -> None:
    _compiles_clean(tmp_path, rule_in=rule_in, states=[_users_state(users)])


@pytest.mark.parametrize(
    ("rule_in", "users"),
    [(rule_in, users) for _name, rule_in, users in ACCEPTED],
    ids=[name for name, _rule_in, _users in ACCEPTED],
)
def test_every_entry_the_compiler_accepts_the_runtime_accepts(rule_in: Any, users: Any) -> None:
    # The runtime resolves each accepted form without a CONTEXT_SCOPE refusal.
    assert "u2-a" in _runtime_feed(rule_in, users, "u1")


# --- criterion 2: malformed entries, at compile and at run time ---------------------


def _part_one_malformed_entries() -> list[Any]:
    """The cases of part one's ``test_a_malformed_actor_record_entry_is_refused``.

    Read from that test's own parametrization, so a case added there is checked
    here too and the two lists cannot diverge silently.
    """
    import importlib.util

    path = Path(__file__).with_name("test_follow_feed_scope.py")
    spec = importlib.util.spec_from_file_location("_part_one_follow_feed_scope", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    test = module.test_a_malformed_actor_record_entry_is_refused
    (mark,) = [mark for mark in test.pytestmark if mark.name == "parametrize"]
    entries = list(mark.args[1])
    ids = list(mark.kwargs["ids"])
    return [pytest.param(entry, id=name) for entry, name in zip(entries, ids, strict=True)]


MALFORMED = [
    *_part_one_malformed_entries(),
    pytest.param({"actor_record": "state.", "list": "follows"}, id="bare-state-root"),
    pytest.param({"actor_record": "state./users", "list": "follows"}, id="slash-prefix"),
    pytest.param({"actor_record": "state.users..x", "list": "follows"}, id="double-dot"),
]


def test_part_one_still_lists_the_malformed_entries() -> None:
    # The import above found the cases; an empty list would make the next two
    # tests vacuous.
    assert len(_part_one_malformed_entries()) >= 13


@pytest.mark.parametrize("entry", MALFORMED)
def test_the_runtime_refuses_each_malformed_entry(entry: Any) -> None:
    assert _runtime_refusal(entry)


@pytest.mark.parametrize("entry", MALFORMED)
def test_a_malformed_entry_is_refused_at_compile_with_the_runtime_reason(
    tmp_path: Path, entry: Any
) -> None:
    reason = _runtime_refusal(entry)
    message = _refused(tmp_path, "CONTEXT_SCOPE_INVALID", rule_in=[entry])
    assert reason in message, (reason, message)
    assert GENERIC_REFUSAL not in message


# --- criterion 3: an unknown state -------------------------------------------------


def test_an_actor_record_naming_an_undeclared_state_is_refused(tmp_path: Path) -> None:
    message = _refused(
        tmp_path,
        "CONTEXT_SCOPE_STATE_UNKNOWN",
        rule_in=[{"actor_record": "state.userz", "list": "follows"}],
    )
    assert "userz" in message
    # The message lists the declared states.
    assert "users" in message.replace("userz", "")
    assert "posts" in message


# --- criterion 4: an empirically seeded state ---------------------------------------

EMPIRICAL = {"mode": "empirical", "data_source": "data/pop.json", "state_field": "pop"}
POP_ROWS = [{"id": "u1", "follows": ["u2"]}, {"id": "u2", "follows": []}]


def _empirical(actor_record: str) -> dict[str, Any]:
    return {
        "rule_in": [{"actor_record": actor_record, "list": "follows"}],
        "states": [],
        "initialization": dict(EMPIRICAL),
        "data": {"data/pop.json": POP_ROWS},
    }


@pytest.mark.parametrize(
    "actor_record", ["state.pop", "state.pop.users"], ids=["envelope", "beside-rows"]
)
def test_a_path_into_the_empirical_envelope_off_its_rows_is_refused(
    tmp_path: Path, actor_record: str
) -> None:
    message = _refused(tmp_path, "CONTEXT_SCOPE_INVALID", **_empirical(actor_record))
    assert "state.pop.rows" in message


def test_the_rows_of_an_empirically_seeded_state_compile(tmp_path: Path) -> None:
    # The seeded state_field counts as known, and its rows come from a file, so
    # they are not checked at compile.
    _compiles_clean(tmp_path, **_empirical("state.pop.rows"))


# --- criterion 5: an inline initial that cannot be a population ---------------------


@pytest.mark.parametrize(
    ("initial", "value_type"),
    [({"u1": {"follows": ["u2"]}}, "object"), ("u1,u2", "string")],
    ids=["mapping", "string"],
)
def test_an_initial_that_is_not_a_list_is_refused(
    tmp_path: Path, initial: Any, value_type: str
) -> None:
    message = _refused(
        tmp_path, "CONTEXT_SCOPE_INVALID", states=[_users_state(initial, value_type)]
    )
    assert "state.users" in message


def test_an_initial_element_that_is_not_a_mapping_is_refused_by_index(tmp_path: Path) -> None:
    users = [{"id": "u1", "follows": []}, {"id": "u2", "follows": []}, "u3"]
    message = _refused(tmp_path, "CONTEXT_SCOPE_INVALID", states=[_users_state(users)])
    assert "2" in message


def test_a_record_without_an_id_is_refused_by_index_and_field(tmp_path: Path) -> None:
    users = [{"id": "u1", "follows": ["u2"]}, {"name": "u2", "follows": []}]
    message = _refused(tmp_path, "CONTEXT_SCOPE_FIELD_UNKNOWN", states=[_users_state(users)])
    assert "1" in message
    assert "'id'" in message or '"id"' in message or " id " in f" {message} "


def test_a_record_without_the_declared_id_field_is_refused(tmp_path: Path) -> None:
    users = [{"handle": "u1", "follows": ["u2"]}, {"id": "u2", "follows": []}]
    message = _refused(
        tmp_path,
        "CONTEXT_SCOPE_FIELD_UNKNOWN",
        rule_in=[{**FOLLOWS, "id_field": "handle"}],
        states=[_users_state(users)],
    )
    assert "1" in message
    assert "handle" in message


@pytest.mark.parametrize("bad_id", [True, 1.5, None], ids=["boolean", "float", "none"])
def test_an_id_that_is_not_a_string_or_integer_is_refused(tmp_path: Path, bad_id: Any) -> None:
    users = [{"id": "u1", "follows": ["u2"]}, {"id": bad_id, "follows": []}]
    _refused(tmp_path, "CONTEXT_SCOPE_INVALID", states=[_users_state(users)])


def test_ids_equal_as_strings_are_refused(tmp_path: Path) -> None:
    users = [{"id": 7, "follows": []}, {"id": "u2", "follows": []}, {"id": "7", "follows": []}]
    message = _refused(tmp_path, "CONTEXT_SCOPE_INVALID", states=[_users_state(users)])
    assert "7" in message


def test_a_population_where_no_record_carries_the_list_is_refused(tmp_path: Path) -> None:
    users = [{"id": "u1", "friends": ["u2"]}, {"id": "u2"}]
    message = _refused(tmp_path, "CONTEXT_SCOPE_LIST_UNKNOWN", states=[_users_state(users)])
    assert "follows" in message


@pytest.mark.parametrize("bad_list", ["u1", {"u1": True}], ids=["string", "mapping"])
def test_a_record_whose_list_is_not_a_list_is_refused_by_id(tmp_path: Path, bad_list: Any) -> None:
    users = [
        {"id": "u1", "follows": ["u2"]},
        {"id": "u2", "follows": bad_list},
        {"id": "u3", "follows": []},
    ]
    message = _refused(tmp_path, "CONTEXT_SCOPE_LIST_UNKNOWN", states=[_users_state(users)])
    assert "u2" in message


def test_a_list_entry_that_is_a_mapping_is_refused(tmp_path: Path) -> None:
    users = [{"id": "u1", "follows": ["u2", {"id": "u3"}]}, {"id": "u2", "follows": []}]
    _refused(tmp_path, "CONTEXT_SCOPE_INVALID", states=[_users_state(users)])


# --- criterion 6: what a compile cannot decide is not refused -----------------------


def test_an_absent_initial_compiles(tmp_path: Path) -> None:
    _compiles_clean(tmp_path, states=[_users_state()])


def test_a_none_initial_compiles(tmp_path: Path) -> None:
    _compiles_clean(tmp_path, states=[_users_state(None)])


def test_an_empty_population_compiles(tmp_path: Path) -> None:
    _compiles_clean(tmp_path, states=[_users_state([])])


def test_a_dotted_actor_record_absent_from_the_initial_compiles(tmp_path: Path) -> None:
    _compiles_clean(
        tmp_path,
        rule_in=[{"actor_record": "state.world.users", "list": "follows"}],
        states=[{"id": "world", "value_type": "object", "initial": {"region": "north"}}],
    )


def test_records_without_the_list_beside_one_with_it_compile(tmp_path: Path) -> None:
    users = [
        {"id": "u1", "follows": ["u2"]},
        {"id": "u2"},
        {"id": "u3", "follows": None},
    ]
    _compiles_clean(tmp_path, states=[_users_state(users)])


# --- criterion 7: the measurement-leak analysis ------------------------------------


def _feed_policy(rule_in: Any) -> dict[str, Any]:
    return {"allow": ["posts"], "scope": {"posts": {"field": "author", "in": rule_in}}}


@pytest.mark.parametrize(
    "rule_in", [[dict(FOLLOWS)], dict(FOLLOWS)], ids=["list", "single-mapping"]
)
def test_policy_state_reads_counts_the_entry_as_a_read_of_its_population(rule_in: Any) -> None:
    from genesis.measurement import _policy_state_reads

    reads = _policy_state_reads(_feed_policy(rule_in))
    assert "state.users" in reads
    assert not any("actor_record" in read or "{" in read for read in reads), reads


DETECT: dict[str, Any] = {
    "id": "detect",
    "measurement": True,
    "executor": {
        "mode": "computational",
        "parameters": {"entry_point": "tests.follow_feed_executors:record"},
    },
    "context_policy": "feed",
    "outputs": [{"artifact_type": "detection", "schema_ref": "detection"}],
    "trigger": {"type": "phase", "phase": 0, "repeat": False},
    "state_effects": [{"field": "users", "op": "set"}],
}


def _leaks(tmp_path: Path, name: str, rule_in: Any) -> list[tuple[str, str, str]]:
    compiled, result = _compile(
        tmp_path, name, rule_in=rule_in, processes=[dict(DETECT), _reader()]
    )
    return [item for item in _diagnostics(result) if item[0].startswith("MEASUREMENT_")]


def test_a_feed_steered_by_a_measurement_is_reported_as_the_string_selector_is(
    tmp_path: Path,
) -> None:
    string = _leaks(tmp_path, "string", ["state.users.${actor}.follows"])
    assert [code for code, _p, _m in string] == ["MEASUREMENT_LEAK"], string
    entry = _leaks(tmp_path, "entry", [dict(FOLLOWS)])
    assert entry == string


# --- criterion 8: the information-timing analysis ----------------------------------

WRITER: dict[str, Any] = {
    "id": "read",
    "executor": {"mode": "computational", "parameters": {"entry_point": "m:f"}},
    "context_policy": "feed",
    "actors": {"ids": ["u1", "u2", "u3"]},
    "state_effects": [{"field": "users", "op": "set"}],
}


@pytest.mark.parametrize(
    "rule_in", [[dict(FOLLOWS)], dict(FOLLOWS)], ids=["list", "single-mapping"]
)
def test_batch_dependencies_reads_the_entry_as_its_population(rule_in: Any) -> None:
    from genesis.information_timing import batch_dependencies

    reasons = batch_dependencies(dict(WRITER), _feed_policy(rule_in))
    assert (
        "its scope for 'posts' is selected by actor_record 'state.users', and its own "
        "actors write 'users'"
    ) in reasons, reasons


def _timing(tmp_path: Path, name: str, rule_in: Any) -> list[tuple[str, str]]:
    reader = _reader(state_effects=[{"field": "users", "op": "set"}])
    _compiled, result = _compile(tmp_path, name, rule_in=rule_in, processes=[reader])
    return [
        (code, path)
        for code, path, _message in _diagnostics(result)
        if code.startswith("INFORMATION_TIMING")
    ]


def test_a_feed_its_own_actors_rewrite_needs_a_timing_mode_as_the_string_selector_does(
    tmp_path: Path,
) -> None:
    string = _timing(tmp_path, "string", ["state.users.${actor}.follows"])
    assert string == [
        ("INFORMATION_TIMING_REQUIRED", "openness.processes.read.information_timing")
    ], string
    assert _timing(tmp_path, "entry", [dict(FOLLOWS)]) == string


# --- criterion 9: end to end -------------------------------------------------------


def test_each_actor_of_a_compiled_package_sees_the_posts_its_own_record_follows(
    tmp_path: Path,
) -> None:
    from genesis.service import GenesisService
    from tests import follow_feed_executors

    workspace = tmp_path / "ws"
    source = _package(workspace)
    follow_feed_executors.SEEN.clear()
    service = GenesisService(workspace)
    try:
        build = service.compile_study(source, "builds/b")
        service.create_run({"id": "r", "study_id": "feed", "build": build["path"]})
        service.execute_run("r")
        events = [event for event in service.trace_run("r") if event.get("process_id") == "read"]
    finally:
        service.close()
    seen = {
        record["actors"]: [post["text"] for post in record["posts"]]
        for record in follow_feed_executors.SEEN
    }
    assert seen == {
        ("u1",): ["u2-a", "u2-b"],
        ("u2",): ["u1-a", "u3-a", "u1-b"],
        ("u3",): [],
    }
    # The recorded context agrees with what the executor was given.
    recorded = sorted(
        [post["text"] for post in (event.get("context") or {}).get("posts") or ()]
        for event in events
    )
    assert recorded == sorted(seen.values())


# --- criterion 10: string selectors unchanged ---------------------------------------

# Recorded at 143c3ef, before the compiler knew the actor_record entry.
STRING_ONLY_DIAGNOSTICS = [
    (
        "CONTEXT_SCOPE_INVALID",
        "domain.visibility.feed.scope.posts",
        "scope rule has unknown keys: filter",
    ),
    (
        "CONTEXT_SCOPE_INVALID",
        "domain.visibility.feed.scope.posts",
        "selector 'stait.follows': must start with 'actor.ids', 'state.<field>' or "
        "'protocol.phase'",
    ),
]


def test_string_selectors_give_the_recorded_diagnostics(tmp_path: Path) -> None:
    rule = {
        "field": "author",
        "in": ["actor.ids", "state.follows.${actor}", "stait.follows"],
        "filter": "x",
    }
    _compiled, result = _compile(
        tmp_path,
        rule=rule,
        states=[{"id": "follows", "value_type": "object", "initial": {"u1": ["u2"]}}],
    )
    assert sorted(_diagnostics(result)) == STRING_ONLY_DIAGNOSTICS


def test_policy_state_reads_of_string_selectors_are_unchanged() -> None:
    from genesis.measurement import _policy_state_reads

    policy = _feed_policy(["actor.ids", "state.follows.${actor}", "state.feeds.${actor}.*.author"])
    assert _policy_state_reads(policy) == [
        "actor.ids",
        "state.follows.actor",
        "state.feeds.actor.*.author",
    ]


def test_batch_dependencies_of_string_selectors_are_unchanged() -> None:
    from genesis.information_timing import batch_dependencies

    process = {**WRITER, "state_effects": [{"field": "follows", "op": "set"}]}
    policy = _feed_policy(["actor.ids", "state.follows.${actor}", "stait.follows"])
    assert batch_dependencies(process, policy) == [
        "its scope for 'posts' is selected by 'state.follows.${actor}', and its own actors "
        "write 'follows'"
    ]
