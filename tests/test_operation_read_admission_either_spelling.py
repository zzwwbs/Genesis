"""Compile admits an operation's state read under either spelling (Issue #445).

Finding BG of the 2026-12-19 live recheck: a policy allowed ``articles`` and an
operation read ``state.articles``, and compile refused the read with
``OPERATION_READ_NOT_ALLOWED`` because ``read_admitted`` compared spellings
literally. #443 made the run deliver such a read: ``_read_operation_path`` reads
the literal spelling first and, only on a missing key, the other spelling of a
declared state. This slice is the compile half: compile admits a state read
exactly when the run delivers it, under the allow entry in the spelling written
or, when no entry in that spelling lies strictly beneath the read, under the
other spelling.

The entry points are the ones the Issue names. Compile-only cases go through
``StudyCompiler(source).compile(out)`` and the raised ``ValidationIssue.issues``,
using the package helpers of ``tests/test_operations_reads_checked_at_compile.py``
loaded by path. Compile-and-run cases go through ``GenesisService.compile_study``,
``create_run`` and ``execute_run`` with no provider and no executor override,
using the ``_Service`` pattern of ``tests/test_operations_rank_runs.py``.

The two cases ``namespaced-under-bare-policy`` and ``bare-under-namespaced-policy``
that ``tests/test_operations_reads_checked_at_compile.py`` held as refusals are
moved here as admissions (criterion 1).
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]

READ_NOT_ALLOWED = "OPERATION_READ_NOT_ALLOWED"
SOURCE_UNKNOWN = "OPERATION_SOURCE_UNKNOWN"


def _load(name: str) -> ModuleType:
    """A sibling test module, loaded by path (``tests`` is no package)."""
    path = ROOT / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_either_spelling_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


READS = _load("test_operations_reads_checked_at_compile")
RANK_RUNS = _load("test_operations_rank_runs")

OPS = READS.OPS
PROCESS_ID = READS.PROCESS_ID
SUMMARY_ONLY = READS.SUMMARY_ONLY
_compile = READS._compile
_compiles = READS._compiles
_refused = READS._refused
_summary = READS._summary
_route = READS._route
_aggregate = READS._aggregate
_rank = READS._rank

TO_SUMMARY = [{"output": "summary"}]


def _message(path: str) -> str:
    """The refusal text of ``OPERATION_READ_NOT_ALLOWED``, as on ffd68b1."""
    return f"reads '{path}', which the process context policy does not admit"


def _admitted(compiled: Any) -> None:
    assert compiled.with_code(READ_NOT_ALLOWED) == [], compiled.described()
    _compiles(compiled)


def _refused_with(compiled: Any, path: str, read: str) -> None:
    """Refused with ``OPERATION_READ_NOT_ALLOWED`` at ``path``, with ffd68b1's message."""
    found = _refused(compiled, READ_NOT_ALLOWED, path)
    assert [issue.message for issue in found] == [_message(read)], compiled.described()
    assert compiled.with_code(SOURCE_UNKNOWN) == [], compiled.described()


# === criterion 1: both directions are admitted for from and relation.from ==========

# (operations, allow)
OTHER_SPELLING_SOURCES: dict[str, tuple[list[dict[str, Any]], list[str]]] = {
    # The two cases moved from tests/test_operations_reads_checked_at_compile.py.
    "namespaced-under-bare-policy": ([_summary(from_="state.records")], ["records"]),
    "bare-under-namespaced-policy": ([_summary(from_="records")], ["state.records"]),
    "aggregate-namespaced-under-bare": ([_summary(from_="state.signals")], ["signals"]),
    "aggregate-bare-under-namespaced": ([_summary(from_="signals")], ["state.signals"]),
    "rank-namespaced-under-bare": ([_rank(from_="state.signals", writes=TO_SUMMARY)], ["signals"]),
    "rank-bare-under-namespaced": ([_rank(from_="signals", writes=TO_SUMMARY)], ["state.signals"]),
    "route-from-namespaced-under-bare": (
        [_route(from_="state.records", relation_from="state.links", writes=TO_SUMMARY)],
        ["records", "state.links"],
    ),
    "route-from-bare-under-namespaced": (
        [_route(from_="records", relation_from="links", writes=TO_SUMMARY)],
        ["state.records", "links"],
    ),
    "route-relation-namespaced-under-bare": (
        [_route(from_="state.records", relation_from="state.links", writes=TO_SUMMARY)],
        ["state.records", "links"],
    ),
    "route-relation-bare-under-namespaced": (
        [_route(from_="records", relation_from="links", writes=TO_SUMMARY)],
        ["records", "state.links"],
    ),
    "route-both-namespaced-under-bare": (
        [_route(from_="state.records", relation_from="state.links", writes=TO_SUMMARY)],
        ["records", "links"],
    ),
    "route-both-bare-under-namespaced": (
        [_route(from_="records", relation_from="links", writes=TO_SUMMARY)],
        ["state.records", "state.links"],
    ),
}


@pytest.mark.parametrize(
    ("operations", "allow"),
    list(OTHER_SPELLING_SOURCES.values()),
    ids=list(OTHER_SPELLING_SOURCES),
)
def test_a_source_in_the_other_spelling_compiles(
    tmp_path: Path, operations: list[dict[str, Any]], allow: list[str]
) -> None:
    _admitted(_compile(tmp_path, operations, allow=allow, **SUMMARY_ONLY))


# === criterion 2: a where in the other spelling of a declared state ================

LABEL_A = {"path": "record.label", "op": "eq", "value": "a"}


def _wheres(path: str) -> dict[str, Any]:
    predicate = {"path": path, "op": "truthy"}
    return {
        "plain": predicate,
        "in-all": {"all": [LABEL_A, predicate]},
        "in-any": {"any": [LABEL_A, predicate]},
        "in-not": {"not": predicate},
    }


WHERE_BUILDERS = {"aggregate": _aggregate, "rank": _rank}
# (the where path, the allow): the source state.signals is admitted literally.
WHERE_DIRECTIONS: dict[str, tuple[str, list[str]]] = {
    "namespaced-under-bare": ("state.links.a", ["state.signals", "links"]),
    "bare-under-namespaced": ("links.a", ["state.signals", "state.links"]),
}


@pytest.mark.parametrize("shape", list(_wheres("x")))
@pytest.mark.parametrize("direction", list(WHERE_DIRECTIONS))
@pytest.mark.parametrize("kind", list(WHERE_BUILDERS))
def test_a_where_in_the_other_spelling_compiles(
    tmp_path: Path, kind: str, direction: str, shape: str
) -> None:
    path, allow = WHERE_DIRECTIONS[direction]
    operation = WHERE_BUILDERS[kind](where=_wheres(path)[shape], writes=TO_SUMMARY)
    _admitted(_compile(tmp_path, [operation], allow=allow, **SUMMARY_ONLY))


# === criterion 3: sub-paths and the root ===========================================

# (operations, allow)
SUBPATHS_AND_ROOT: dict[str, tuple[list[dict[str, Any]], list[str]]] = {
    "namespaced-subpath-under-bare": ([_summary(from_="state.links.a")], ["links"]),
    "bare-subpath-under-namespaced": ([_summary(from_="links.a")], ["state.links"]),
    "namespaced-subpath-under-bare-subpath": ([_summary(from_="state.links.a")], ["links.a"]),
    "bare-subpath-under-namespaced-subpath": ([_summary(from_="links.a")], ["state.links.a"]),
    "bare-under-root": ([_summary(from_="signals")], ["state"]),
    "bare-subpath-under-root": ([_summary(from_="links.a")], ["state"]),
    "bare-relation-under-root": (
        [_route(from_="state.records", relation_from="links", writes=TO_SUMMARY)],
        ["state"],
    ),
    "bare-where-under-root": (
        [_aggregate(where={"path": "links.a", "op": "truthy"}, writes=TO_SUMMARY)],
        ["state"],
    ),
}


@pytest.mark.parametrize(
    ("operations", "allow"), list(SUBPATHS_AND_ROOT.values()), ids=list(SUBPATHS_AND_ROOT)
)
def test_a_subpath_or_a_read_under_the_root_compiles(
    tmp_path: Path, operations: list[dict[str, Any]], allow: list[str]
) -> None:
    _admitted(_compile(tmp_path, operations, allow=allow, **SUMMARY_ONLY))


# === criterion 4: a read no entry admits under either spelling stays refused =======

# (operations, allow, the refused path, the read named in the message)
UNADMITTED_EITHER_WAY: dict[str, tuple[list[dict[str, Any]], list[str], str, str]] = {
    "no-entry-for-the-state": (
        [_summary(from_="state.picked")],
        ["state.records", "records"],
        f"{OPS}.0.from",
        "state.picked",
    ),
    "bare-no-entry-for-the-state": (
        [_summary(from_="picked")],
        ["state.records", "records"],
        f"{OPS}.0.from",
        "picked",
    ),
    "sibling-subpath-namespaced": (
        [_summary(from_="state.links.b")],
        ["links.a"],
        f"{OPS}.0.from",
        "state.links.b",
    ),
    "sibling-subpath-bare": (
        [_summary(from_="links.b")],
        ["state.links.a"],
        f"{OPS}.0.from",
        "links.b",
    ),
    "parent-of-the-entry-bare": (
        [_summary(from_="links")],
        ["state.links.a"],
        f"{OPS}.0.from",
        "links",
    ),
    "parent-of-the-entry-namespaced": (
        [_summary(from_="state.links")],
        ["links.a"],
        f"{OPS}.0.from",
        "state.links",
    ),
    "relation-parent-of-the-entry": (
        [_route(from_="state.records", relation_from="links", writes=TO_SUMMARY)],
        ["state.records", "state.links.a"],
        f"{OPS}.0.relation.from",
        "links",
    ),
    "where-sibling-subpath": (
        [_aggregate(where={"path": "state.links.b", "op": "truthy"}, writes=TO_SUMMARY)],
        ["state.signals", "links.a"],
        f"{OPS}.0.where",
        "state.links.b",
    ),
    "where-in-not-parent-of-the-entry": (
        [_rank(where={"not": {"path": "links", "op": "truthy"}}, writes=TO_SUMMARY)],
        ["state.signals", "state.links.a"],
        f"{OPS}.0.where",
        "links",
    ),
}


@pytest.mark.parametrize(
    ("operations", "allow", "path", "read"),
    list(UNADMITTED_EITHER_WAY.values()),
    ids=list(UNADMITTED_EITHER_WAY),
)
def test_a_read_no_entry_admits_either_way_is_refused(
    tmp_path: Path, operations: list[dict[str, Any]], allow: list[str], path: str, read: str
) -> None:
    _refused_with(_compile(tmp_path, operations, allow=allow, **SUMMARY_ONLY), path, read)


@pytest.mark.parametrize(
    ("operations", "allow", "path", "read"),
    list(UNADMITTED_EITHER_WAY.values()),
    ids=list(UNADMITTED_EITHER_WAY),
)
def test_the_refusal_keeps_its_domain_dependency_section(
    tmp_path: Path, operations: list[dict[str, Any]], allow: list[str], path: str, read: str
) -> None:
    """The issue record the operations check makes, as the deferral tests read it."""
    from genesis.compiler import StudyCompiler, _validate_operations_processes

    process = READS._process(operations, **SUMMARY_ONLY)
    source = READS.FIRST_PART._write_package(tmp_path, [process], allow=allow, states=READS.STATES)
    issues = [
        dict(issue) for issue in _validate_operations_processes(StudyCompiler(source)._load())
    ]
    refused = [issue for issue in issues if issue["code"] == READ_NOT_ALLOWED]
    assert refused == [
        {
            "code": READ_NOT_ALLOWED,
            "severity": "error",
            "dependency_section": "domain",
            "path": path,
            "message": _message(read),
        }
    ], issues


# === criterion 5: an entry beneath the read in its own spelling blocks the other ===

# (allow, the read): the literal spelling is present at run, holding only the narrower entry.
NARROWER_LITERAL: dict[str, tuple[list[str], str]] = {
    "namespaced-read": (["links", "state.links.b"], "state.links"),
    "bare-read": (["state.links", "links.b"], "links"),
}


@pytest.mark.parametrize(
    ("allow", "read"), list(NARROWER_LITERAL.values()), ids=list(NARROWER_LITERAL)
)
def test_a_read_with_a_narrower_entry_in_its_own_spelling_is_refused(
    tmp_path: Path, allow: list[str], read: str
) -> None:
    compiled = _compile(tmp_path, [_summary(from_=read)], allow=allow, **SUMMARY_ONLY)
    _refused_with(compiled, f"{OPS}.0.from", read)


@pytest.mark.parametrize(
    ("allow", "read"), list(NARROWER_LITERAL.values()), ids=list(NARROWER_LITERAL)
)
def test_a_where_with_a_narrower_entry_in_its_own_spelling_is_refused(
    tmp_path: Path, allow: list[str], read: str
) -> None:
    operation = _aggregate(where={"path": read, "op": "truthy"}, writes=TO_SUMMARY)
    compiled = _compile(tmp_path, [operation], allow=["state.signals", *allow], **SUMMARY_ONLY)
    _refused_with(compiled, f"{OPS}.0.where", read)


@pytest.mark.parametrize(
    ("allow", "read"), list(NARROWER_LITERAL.values()), ids=list(NARROWER_LITERAL)
)
def test_a_deeper_read_the_run_reaches_by_falling_back_compiles(
    tmp_path: Path, allow: list[str], read: str
) -> None:
    """``state.links.a`` is missing under ``state.links`` (only ``b``), so it falls back."""
    compiled = _compile(tmp_path, [_summary(from_=f"{read}.a")], allow=allow, **SUMMARY_ONLY)
    _admitted(compiled)


# === criterion 6: reads that are not state reads are not widened ===================

FACTOR_F = READS.FACTOR_F
ALLOW = READS.ALLOW

# (operations, extra compile arguments, the refused path, the read in the message)
NOT_STATE_READS: dict[str, tuple[list[dict[str, Any]], dict[str, Any], str, str]] = {
    "artifact-without-inputs-entry": (
        [_summary(from_="artifacts.selected-records")],
        {"allow": list(ALLOW), "inputs": ["selected-records"]},
        f"{OPS}.0.from",
        "artifacts.selected-records",
    ),
    "artifact-under-a-state-spelt-inputs": (
        [_summary(from_="artifacts.selected-records")],
        {"allow": [*ALLOW, "state.inputs"], "inputs": ["selected-records"]},
        f"{OPS}.0.from",
        "artifacts.selected-records",
    ),
    "artifact-under-a-state-spelt-artifacts": (
        [_summary(from_="artifacts.selected-records")],
        {"allow": [*ALLOW, "state.artifacts"], "inputs": ["selected-records"]},
        f"{OPS}.0.from",
        "artifacts.selected-records",
    ),
    "condition-without-entry": (
        [_summary(from_="condition.factors.f")],
        {"allow": list(ALLOW), "factors": FACTOR_F},
        f"{OPS}.0.from",
        "condition.factors.f",
    ),
    "condition-under-a-state-spelt-condition": (
        [_summary(from_="condition.factors.f")],
        {"allow": [*ALLOW, "state.condition"], "factors": FACTOR_F},
        f"{OPS}.0.from",
        "condition.factors.f",
    ),
    "where-condition-under-a-state-spelt-condition": (
        [
            _aggregate(
                where={"path": "condition.factors.f", "op": "eq", "value": "high"},
                writes=TO_SUMMARY,
            )
        ],
        {"allow": [*ALLOW, "state.condition.factors.f"], "factors": FACTOR_F},
        f"{OPS}.0.where",
        "condition.factors.f",
    ),
    "events": (
        [_summary(from_="events")],
        {"allow": list(ALLOW)},
        f"{OPS}.0.from",
        "events",
    ),
    "events-under-a-state-spelt-events": (
        [_summary(from_="events")],
        {"allow": [*ALLOW, "state.events"]},
        f"{OPS}.0.from",
        "events",
    ),
    "where-events-under-a-state-spelt-events": (
        [_aggregate(where={"path": "events.kind", "op": "truthy"}, writes=TO_SUMMARY)],
        {"allow": [*ALLOW, "state.events"]},
        f"{OPS}.0.where",
        "events.kind",
    ),
    "where-undeclared-state-namespaced-under-bare": (
        [_aggregate(where={"path": "state.nowhere.f", "op": "truthy"}, writes=TO_SUMMARY)],
        {"allow": [*ALLOW, "nowhere"]},
        f"{OPS}.0.where",
        "state.nowhere.f",
    ),
    "where-undeclared-state-bare-under-namespaced": (
        [_aggregate(where={"path": "nowhere.f", "op": "truthy"}, writes=TO_SUMMARY)],
        {"allow": [*ALLOW, "state.nowhere"]},
        f"{OPS}.0.where",
        "nowhere.f",
    ),
}


@pytest.mark.parametrize(
    ("operations", "extra", "path", "read"),
    list(NOT_STATE_READS.values()),
    ids=list(NOT_STATE_READS),
)
def test_a_read_that_is_not_a_state_read_is_not_widened(
    tmp_path: Path, operations: list[dict[str, Any]], extra: dict[str, Any], path: str, read: str
) -> None:
    compiled = _compile(tmp_path, operations, **{**SUMMARY_ONLY, **extra})
    found = _refused(compiled, READ_NOT_ALLOWED, path)
    assert [issue.message for issue in found] == [_message(read)], compiled.described()


# === criteria 7 and 8: the run delivers what compile admits ========================

_Service = RANK_RUNS._Service
_settle_process = RANK_RUNS._settle_process

RECORDS = [
    {"id": "r1", "label": "a", "weight": 2},
    {"id": "r2", "label": "b", "weight": 5},
    {"id": "r3", "label": "c", "weight": 1},
]
LINKS = {"a": ["r1", "r2"], "b": ["r2"], "c": []}
SIGNALS = [
    {"label": "b", "weight": 4},
    {"label": "a", "weight": 3},
    {"label": "c", "weight": 9},
    {"label": "a", "weight": 6},
]
SETTINGS = {"open": True}
RUN_STATES: list[dict[str, Any]] = [
    {"id": "records", "value_type": "array", "initial": RECORDS},
    {"id": "links", "value_type": "object", "initial": LINKS},
    {"id": "signals", "value_type": "array", "initial": SIGNALS},
    {"id": "settings", "value_type": "object", "initial": SETTINGS},
    {"id": "chosen-by-actor", "value_type": "object", "initial": {}},
    {"id": "totals", "value_type": "array", "initial": []},
    {"id": "ranking", "value_type": "array", "initial": []},
]


def _spelt(name: str, namespaced: bool) -> str:
    return f"state.{name}" if namespaced else name


def _route_process(source: str, relation: str) -> dict[str, Any]:
    operation = {
        "id": "selected",
        "op": "route",
        "from": source,
        "item_key": "label",
        "relation": {"from": relation, "keyed_by": "item"},
        "select": ["id", "label", "weight"],
        "writes": [
            {"output": "summary"},
            {"state": "chosen-by-actor", "op": "put", "key": "actor"},
        ],
    }
    return _settle_process(
        [operation],
        actors={"source": "records", "id_field": "id"},
        state_effects=({"field": "chosen-by-actor", "op": "put", "key": "actor"},),
    )


def _open_where(settings: str) -> dict[str, Any]:
    return {
        "all": [
            {"path": "record.label", "op": "in", "value": ["a", "b"]},
            {"path": f"{settings}.open", "op": "eq", "value": True},
        ]
    }


def _aggregate_process(source: str, settings: str) -> dict[str, Any]:
    operation = {
        "id": "totals",
        "op": "aggregate",
        "from": source,
        "where": _open_where(settings),
        "group_by": "label",
        "aggregates": [
            {"name": "count", "op": "count"},
            {"name": "total", "op": "sum", "field": "weight"},
        ],
        "writes": [{"output": "summary"}, {"state": "totals", "op": "set"}],
    }
    return _settle_process([operation], state_effects=({"field": "totals", "op": "set"},))


def _rank_process(source: str, settings: str) -> dict[str, Any]:
    operation = {
        "id": "top",
        "op": "rank",
        "from": source,
        "where": {"path": f"{settings}.open", "op": "eq", "value": True},
        "order_by": [{"field": "weight", "direction": "desc"}],
        "k": 2,
        "writes": [{"output": "summary"}, {"state": "ranking", "op": "set"}],
    }
    return _settle_process([operation], state_effects=({"field": "ranking", "op": "set"},))


# kind -> the states its policy allows. A plain kind reads every state in the
# other spelling when mixed; a "-only" kind reads only its second state so.
RUN_KINDS: dict[str, tuple[str, str]] = {
    "route": ("records", "links"),
    "route-relation-only": ("records", "links"),
    "aggregate": ("signals", "settings"),
    "aggregate-where-only": ("signals", "settings"),
    "rank": ("records", "settings"),
}
BUILDS = {"route": _route_process, "aggregate": _aggregate_process, "rank": _rank_process}


def _process_for(kind: str, policy_ns: bool, mixed: bool) -> dict[str, Any]:
    """The process of ``kind`` reading in the policy's spelling, or in the other one."""
    first, second = RUN_KINDS[kind]
    read_ns = policy_ns != mixed
    first_ns = policy_ns if kind.endswith("-only") else read_ns
    build = BUILDS[kind.split("-", 1)[0]]
    return build(_spelt(first, first_ns), _spelt(second, read_ns))


def _visibility(kind: str, policy_ns: bool) -> list[dict[str, Any]]:
    names = RUN_KINDS[kind]
    return [{"id": "ctx", "allow": [_spelt(name, policy_ns) for name in names]}]


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _observed(runner: Any) -> dict[str, Any]:
    """What a run committed: its outputs, its state and each operation's recorded digest."""
    run = runner.execute()
    assert run["status"] == "completed", run
    outputs = sorted(
        (
            (instance["phase"], tuple(instance["actors"]), _thaw(instance["value"]))
            for instance in runner.instances("summary")
        ),
        key=repr,
    )
    digests = sorted(
        (
            (
                event.get("phase"),
                tuple(event.get("actors") or ()),
                tuple(
                    (entry.get("id"), entry.get("op"), entry.get("result_sha256"))
                    for entry in _thaw(event.get("metadata") or {}).get("operations") or ()
                ),
            )
            for event in runner.events()
            if event.get("kind") == "process_completed" and event.get("process_id") == "settle"
        ),
        key=repr,
    )
    return {"outputs": outputs, "state": _thaw(runner.state()), "digests": digests}


def _run(tmp_path: Path, name: str, process: dict[str, Any], visibility: Any) -> dict[str, Any]:
    root = tmp_path / name
    root.mkdir()
    runner = _Service(root, [process], states=RUN_STATES, visibility=visibility)
    try:
        return _observed(runner)
    finally:
        runner.close()


def _not_empty(observed: dict[str, Any]) -> bool:
    return any(value for _, _, value in observed["outputs"])


@pytest.mark.parametrize("policy", ["bare-policy", "namespaced-policy"])
@pytest.mark.parametrize("kind", list(RUN_KINDS))
def test_a_mixed_spelling_package_runs_as_the_matching_one(
    tmp_path: Path, kind: str, policy: str
) -> None:
    policy_ns = policy == "namespaced-policy"
    visibility = _visibility(kind, policy_ns)
    matching = _run(tmp_path, "matching", _process_for(kind, policy_ns, False), visibility)
    assert _not_empty(matching), matching
    assert matching["digests"], matching
    mixed = _run(tmp_path, "mixed", _process_for(kind, policy_ns, True), visibility)
    assert _not_empty(mixed), mixed
    assert mixed["outputs"] == matching["outputs"]
    assert mixed["state"] == matching["state"]
    assert mixed["digests"] == matching["digests"]


POOLS = {
    "a": [{"id": "p1", "weight": 1}, {"id": "p2", "weight": 7}, {"id": "p3", "weight": 4}],
    "b": [{"id": "q1", "weight": 9}],
}


@pytest.mark.parametrize(
    ("allow", "read"),
    [(["pools", "state.pools.b"], "state.pools.a"), (["state.pools", "pools.b"], "pools.a")],
    ids=["namespaced-read", "bare-read"],
)
def test_a_deeper_read_falls_back_to_the_value_the_policy_delivers(
    tmp_path: Path, allow: list[str], read: str
) -> None:
    states = [
        {"id": "pools", "value_type": "object", "initial": POOLS},
        {"id": "ranking", "value_type": "array", "initial": []},
    ]
    operation = {
        "id": "top",
        "op": "rank",
        "from": read,
        "order_by": [{"field": "weight", "direction": "desc"}],
        "writes": [{"output": "summary"}, {"state": "ranking", "op": "set"}],
    }
    process = _settle_process([operation], state_effects=({"field": "ranking", "op": "set"},))
    runner = _Service(
        tmp_path, [process], states=states, visibility=[{"id": "ctx", "allow": allow}]
    )
    try:
        run = runner.execute()
        assert run["status"] == "completed", run
        expected = sorted(POOLS["a"], key=lambda record: -record["weight"])
        assert _thaw(runner.state()["ranking"]) == expected
        (instance,) = runner.instances("summary")
        assert _thaw(instance["value"]) == expected
    finally:
        runner.close()
