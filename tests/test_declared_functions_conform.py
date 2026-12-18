"""The conformance check's own full replay, and the calls it watches (Issue #341).

Slice ``declared-functions-conform``, part 1, of milestone
``one-package-one-record``; design note rule T6. ``GenesisService._conformance_replay``
executes a new full replay child of a completed run and, while it runs, watches
each call of a declaration-bound package function. It returns the settled child
and, in execution order, each call's invocation, executor and result or error,
so the call can be made again. Watching calls no study code, writes nothing and
leaves the child's record as an unwatched full replay would leave it.

At fa86c5e ``_conformance_replay`` does not exist, so every case that calls it
fails there.

The packages are written under ``tmp_path`` as
``tests/test_undeclared_effects_refused.py`` writes them, whose package helpers
are reused: a ``code/rules.py`` (``tests.conformance_executors.RULES``) and a
``code/declarations.yaml`` binding ``computational`` and ``stochastic``
processes. Each declared function records every call it receives in
``tests.conformance_executors.LOG``, so a test sees the calls the runtime made
without reaching into the watch.

The entry points are the ones the Issue names: ``_conformance_replay``,
``compile_study`` / ``import_package``, ``create_run``, ``execute_run``,
``resume_run``, ``replay_run``, ``get_run``, ``list_runs``,
``_replay_event_projections``, and the readers ``persistence.event_marker``,
``persistence.latest_state``, ``persistence.list_events`` and
``artifacts_for_run``. No provider is called: every case refuses a network
connection and fails if one was tried.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.errors import NotFoundError
from genesis.replay import ReplayMode
from genesis.runtime import (
    CallableExecutor,
    ProcessInvocation,
    ProcessResult,
    StochasticExecutor,
)
from genesis.service import GenesisService
from tests import conformance_executors as log
from tests.test_undeclared_effects_refused import (
    STUDY_ID,
    _entry,
    _imported_build,
    _marked,
    _package,
    _process,
)

SOURCE = "conform-source"
CALL_KEYS = {
    "process_id",
    "declaration_id",
    "reference",
    "phase",
    "actor_ids",
    "invocation_id",
    "invocation",
    "executor",
    "result",
    "error",
}
RESULT_KEYS = {"source_run_id", "child_run_id", "child", "calls"}
COMPARED_FIELDS = ("status", "outputs", "state_effects", "events", "scheduling_effects")
PLAIN_EXECUTORS = {
    ("genesis.runtime", "CallableExecutor"),
    ("genesis.runtime", "StochasticExecutor"),
}

# process id -> (function, executor class)
REPEATABLE = {
    "calc": ("calc", CallableExecutor),
    "explicit": ("explicit", CallableExecutor),
    "draw": ("draw", StochasticExecutor),
}


# -- fixtures -----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_log() -> Iterator[None]:
    log.reset()
    yield
    log.reset()


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name == "rules":
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Refuse a real connection, and fail the case if one was tried (criterion 7)."""
    tried: list[str] = []

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        tried.append("open")
        raise AssertionError("the conformance check opened a provider network connection")

    monkeypatch.setattr(providers._OPENER, "open", refuse)
    yield
    assert tried == [], "a provider network connection was attempted"


# -- packages -----------------------------------------------------------------------


def _declared(
    function: str,
    *,
    process_id: str | None = None,
    mode: str = "computational",
    effects: tuple[str, ...] = ("counter",),
    after: tuple[str, ...] = (),
    retry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _process(
        function,
        process_id=process_id or function,
        mode=mode,
        effects=effects,
        after=after,
        retry=retry,
    )


def _repeatable_package() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A mapping return, an explicit ``ProcessResult`` return and a stochastic draw."""
    processes = [
        _declared("calc"),
        _declared("explicit", effects=("ticks",), after=("calc",)),
        _declared("draw", mode="stochastic", effects=("marks",), after=("explicit",)),
    ]
    entries = [
        _entry("calc", {"states": ["counter"]}),
        _entry("explicit", {"states": ["ticks"]}),
        _entry("draw", {"states": ["marks"]}, draws_random=True),
    ]
    return processes, entries


def _counter_package() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``tally`` returns a module-level count: a different result on each call."""
    processes = [
        _declared("tally"),
        _declared("draw", mode="stochastic", effects=("marks",), after=("tally",)),
    ]
    entries = [
        _entry("tally", {"states": ["counter"]}),
        _entry("draw", {"states": ["marks"]}, draws_random=True),
    ]
    return processes, entries


PACKAGES = {"repeatable": _repeatable_package, "counter": _counter_package}


def _service(tmp_path: Path) -> GenesisService:
    return GenesisService(tmp_path / "ws")


def _build(
    service: GenesisService,
    processes: list[dict[str, Any]],
    entries: list[dict[str, Any]] | None,
    name: str = "build",
) -> str:
    source = _package(service.workspace, processes, entries, name=name, rules=log.RULES)
    return str(service.compile_study(source, f"builds/{name}")["path"])


def _run(
    service: GenesisService,
    build: str,
    run_id: str = SOURCE,
    *,
    overrides: dict[str, Any] | None = None,
) -> str:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": build})
    try:
        service.execute_run(run_id, executor_overrides=overrides)
    except Exception:  # noqa: BLE001 - a failed run may raise; the record is read
        pass
    return str(service.get_run(run_id)["status"])


def _source(tmp_path: Path, package: str = "repeatable") -> GenesisService:
    service = _service(tmp_path)
    processes, entries = PACKAGES[package]()
    build = _build(service, processes, entries)
    assert _run(service, build) == "completed"
    return service


def _replay(service: GenesisService, source: str = SOURCE) -> str:
    """An ordinary full replay; the child's id, whether or not it settled completed."""
    before = {str(run["id"]) for run in service.list_runs()}
    try:
        return str(service.replay_run(source, mode=ReplayMode.FULL)["run_id"])
    except Exception:  # noqa: BLE001 - a failed child may raise; the record is read
        (child,) = {str(run["id"]) for run in service.list_runs()} - before
        return child


def _check(service: GenesisService, source: str = SOURCE) -> dict[str, Any]:
    result = service._conformance_replay(source)  # type: ignore[attr-defined]
    assert isinstance(result, dict) or hasattr(result, "keys"), type(result)
    return dict(result)


def _run_ids(service: GenesisService) -> list[str]:
    return sorted(str(run["id"]) for run in service.list_runs())


def _logged(run_id: str) -> list[tuple[Any, ...]]:
    return [
        (e["process_id"], e["phase"], e["actor_ids"], e["invocation_id"]) for e in log.calls(run_id)
    ]


def _captured(calls: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [(c["process_id"], c["phase"], tuple(c["actor_ids"]), c["invocation_id"]) for c in calls]


def _per_function(run_id: str) -> Counter[str]:
    return Counter(entry["function"] for entry in log.calls(run_id))


def _fields(result: ProcessResult) -> dict[str, Any]:
    return {name: getattr(result, name) for name in COMPARED_FIELDS}


def _identity(record: dict[str, Any]) -> dict[str, Any]:
    manifest = record.get("manifest") or {}
    return {
        "replay_of": record.get("replay_of"),
        "replay_mode": record.get("replay_mode"),
        "executor_code": manifest.get("executor_code"),
        "code_labels": manifest.get("code_labels"),
        "executor_code_digest": (manifest.get("execution") or {}).get("executor_code_digest"),
    }


def _source_snapshot(service: GenesisService, run_id: str = SOURCE) -> dict[str, Any]:
    record = service.get_run(run_id)
    return {
        "status": record.get("status"),
        "version": record.get("version"),
        "executions": record.get("executions"),
        "marker": service.persistence.event_marker(run_id),
        "state": service.persistence.latest_state(run_id),
        "artifacts": service.artifacts_for_run(run_id),
    }


def _event_rows(service: GenesisService, run_id: str) -> list[tuple[Any, ...]]:
    return [
        (
            event.get("kind"),
            event.get("process_id"),
            event.get("phase"),
            event.get("attempt"),
        )
        for event in service.persistence.list_events(run_id)
    ]


def _failed_by(record: dict[str, Any]) -> dict[str, Any] | None:
    executions = record.get("executions") or []
    if not executions:
        return None
    reason = executions[-1].get("failed_by")
    return reason if isinstance(reason, dict) else None


# -- criterion 1: shape ---------------------------------------------------------------


def test_the_check_returns_the_settled_child_and_each_call_with_its_named_fields(
    tmp_path: Path,
) -> None:
    service = _source(tmp_path)

    result = _check(service)

    assert set(result) == RESULT_KEYS, sorted(result)
    assert result["source_run_id"] == SOURCE
    child = str(result["child_run_id"])
    assert child != SOURCE
    assert result["child"] == service.get_run(child)
    assert result["child"]["status"] in {"completed", "failed"}
    calls = result["calls"]
    assert isinstance(calls, list) and calls, calls
    for call in calls:
        assert set(call) == CALL_KEYS, sorted(call)
        function, executor_class = REPEATABLE[call["process_id"]]
        assert call["declaration_id"] == f"rules-{function}", call["declaration_id"]
        assert call["reference"] == f"package:rules:{function}", call["reference"]
        invocation = call["invocation"]
        assert isinstance(invocation, ProcessInvocation), type(invocation)
        assert invocation.run_id == child
        assert invocation.process_id == call["process_id"]
        assert invocation.invocation_id == call["invocation_id"]
        assert invocation.phase == call["phase"]
        assert tuple(invocation.actor_ids) == tuple(call["actor_ids"])
        assert type(call["executor"]) is executor_class, type(call["executor"])
        assert (call["result"] is None) != (call["error"] is None), call
        assert isinstance(call["result"], ProcessResult), call
        assert call["error"] is None
    assert {call["process_id"] for call in calls} == set(REPEATABLE)
    # Execution order: the order in which the package code saw the calls.
    assert _captured(calls) == _logged(child)


# -- criterion 2: a new, executed child every time -----------------------------------------


def test_each_check_executes_a_new_full_replay_child_after_an_ordinary_replay(
    tmp_path: Path,
) -> None:
    service = _source(tmp_path)
    ordinary = _replay(service)
    assert service.get_run(ordinary)["replay_result"]["status"] == "matched"
    ordinary_record = service.get_run(ordinary)

    first = _check(service)
    second = _check(service)

    children = {ordinary, str(first["child_run_id"]), str(second["child_run_id"])}
    assert len(children) == 3, children
    for result in (first, second):
        child = str(result["child_run_id"])
        record = service.get_run(child)
        assert record["replay_of"] == SOURCE
        assert record["replay_mode"] == "full"
        assert result["calls"], "the check's child made no watched call"
        # Executed: the package code ran in this child.
        assert log.calls(child), f"no declared function ran in {child}"
    assert service.get_run(ordinary) == ordinary_record


def test_the_checks_child_inherits_the_sources_condition_and_replay_overrides(
    tmp_path: Path,
) -> None:
    """Apart from its id and watch, the child is an ordinary full replay child.

    ``replay_run`` records the source's factors as ``replay_overrides.applied``;
    a check child that hard-codes an empty applied mapping is not the same
    record, and ``export_run`` writes that field into the bundle's lineage.
    """
    service = _service(tmp_path)
    processes, entries = _repeatable_package()
    build = _build(service, processes, entries)
    condition = {"id": "c1", "factors": {"x": "a"}}
    service.create_run(
        {
            "id": SOURCE,
            "study_id": STUDY_ID,
            "build": build,
            "condition_id": condition["id"],
            "condition": condition,
        }
    )
    service.execute_run(SOURCE)
    assert service.get_run(SOURCE)["status"] == "completed"

    ordinary = _replay(service)
    result = _check(service)
    child = str(result["child_run_id"])

    watched, unwatched = service.get_run(child), service.get_run(ordinary)
    assert watched["condition_id"] == unwatched["condition_id"] == "c1"
    assert watched["condition"] == unwatched["condition"] == condition
    assert watched["replay_overrides"] == unwatched["replay_overrides"]
    assert watched["replay_overrides"]["applied"] == {"x": "a"}


# -- criterion 3: every declaration-bound call, once -----------------------------------------


def test_every_declared_call_the_child_makes_is_captured_once_in_order(tmp_path: Path) -> None:
    service = _source(tmp_path)

    result = _check(service)

    child = str(result["child_run_id"])
    logged = _logged(child)
    assert len(logged) == 9, logged  # three processes, three phases each
    assert _captured(result["calls"]) == logged
    ids = [call["invocation_id"] for call in result["calls"]]
    assert len(ids) == len(set(ids)), ids
    for process_id in REPEATABLE:
        mine = [call for call in result["calls"] if call["process_id"] == process_id]
        assert len(mine) == len([e for e in logged if e[0] == process_id]) == 3


# -- criterion 4: only declaration-bound calls -----------------------------------------------


def _with_outside(service: GenesisService) -> tuple[str, dict[str, Any] | None, str]:
    processes = [
        _declared("calc"),
        _declared(
            "outside",
            process_id="outside",
            effects=("marks",),
            after=("calc",),
        ),
    ]
    processes[1]["executor"]["parameters"]["entry_point"] = "tests.conformance_executors:outside"
    build = _build(service, processes, [_entry("calc", {"states": ["counter"]})])
    return build, None, "outside"


def _with_marked(service: GenesisService) -> tuple[str, dict[str, Any] | None, str]:
    processes = [_declared("calc"), _marked("marked")]
    processes[1]["dependencies"] = {"after": ["calc"]}
    build = _build(service, processes, [_entry("calc", {"states": ["counter"]})])
    return build, {"marked": lambda _invocation: {"ticks": 2}}, "marked"


def _with_core(service: GenesisService) -> tuple[str, dict[str, Any] | None, str]:
    processes = [_declared("calc"), _declared("core", effects=("marks",), after=("calc",))]
    processes[1]["executor"] = {
        "mode": "rule",
        "parameters": {"rules": [], "default": {"marks": 1}},
    }
    build = _build(service, processes, [_entry("calc", {"states": ["counter"]})])
    return build, None, "core"


def _with_opaque(service: GenesisService) -> tuple[str, dict[str, Any] | None, str]:
    processes = [_declared("calc"), _declared("opaque", effects=("marks",), after=("calc",))]
    source = _package(
        service.workspace,
        processes,
        [_entry("calc", {"states": ["counter"]})],
        rules=log.RULES,
    )
    return str(_imported_build(service, source)), None, "opaque"


UNBOUND = {
    "outside-code": _with_outside,
    "supplied-at-run-time": _with_marked,
    "core-executor": _with_core,
    "imported-opaque-package-code": _with_opaque,
}


@pytest.mark.parametrize("case", list(UNBOUND), ids=list(UNBOUND))
def test_a_process_that_is_not_declaration_bound_has_no_captured_call(
    tmp_path: Path, case: str
) -> None:
    service = _service(tmp_path)
    build, overrides, other = UNBOUND[case](service)
    assert _run(service, build, overrides=overrides) == "completed"

    result = _check(service)

    child = str(result["child_run_id"])
    assert {call["process_id"] for call in result["calls"]} == {"calc"}, [
        call["process_id"] for call in result["calls"]
    ]
    assert all(call["process_id"] != other for call in result["calls"])
    assert _captured(result["calls"]) == [e for e in _logged(child) if e[0] == "calc"]
    if case in {"outside-code", "imported-opaque-package-code"}:
        # It ran in the child, and was still not captured.
        assert log.calls(child, other), f"{other} did not run in {child}"


# -- criterion 5: a captured call can be made again -------------------------------------------


def test_a_captured_call_made_again_gives_the_same_result(tmp_path: Path) -> None:
    service = _source(tmp_path)
    result = _check(service)
    child = str(result["child_run_id"])
    watched = {e["invocation_id"]: e for e in log.calls(child)}
    assert {call["process_id"] for call in result["calls"]} == set(REPEATABLE)

    for call in result["calls"]:
        before = len(log.LOG)
        again = call["executor"].execute(call["invocation"])

        assert isinstance(again, ProcessResult), type(again)
        assert _fields(again) == _fields(call["result"]), call["process_id"]
        (repeated,) = log.LOG[before:]
        first = watched[call["invocation_id"]]
        assert repeated["seed"] == first["seed"]
        if call["process_id"] == "draw":
            assert repeated["draws"] == first["draws"], (repeated, first)
        if call["process_id"] == "explicit":
            # A ProcessResult with explicit state effects is passed through.
            assert dict(call["result"].state_effects) == {"ticks": 10 * (int(call["phase"]) + 1)}
        if call["process_id"] == "calc":
            assert dict(call["result"].outputs) == {"counter": int(call["phase"]) + 1}


# -- criterion 6: an exception is captured, and the child behaves as unwatched --------------


FAILURES = {
    # Phase 1 raises on every attempt, with one attempt: the child fails.
    "fails": ({"max_attempts": 1}, None),
    # Phase 1 raises on attempt 1 only, with two attempts: the retry succeeds.
    "retried": ({"max_attempts": 2}, [1]),
}


@pytest.mark.parametrize("case", list(FAILURES), ids=list(FAILURES))
def test_a_raised_exception_is_captured_and_the_child_settles_as_an_ordinary_replay(
    tmp_path: Path, case: str
) -> None:
    retry, attempts = FAILURES[case]
    service = _service(tmp_path)
    processes = [
        _declared("flaky", retry=retry),
        _declared("explicit", effects=("ticks",), after=("flaky",)),
    ]
    entries = [_entry("flaky", {"states": ["counter"]}), _entry("explicit", {"states": ["ticks"]})]
    assert _run(service, _build(service, processes, entries)) == "completed"
    log.RAISE["flaky"] = {"phases": [1], "attempts": attempts}

    ordinary = _replay(service)
    result = _check(service)

    child = str(result["child_run_id"])
    failures = [call for call in result["calls"] if call["error"] is not None]
    assert failures, "no captured call holds the raised exception"
    for call in failures:
        assert isinstance(call["error"], log.DeclaredFailure), call["error"]
        assert call["result"] is None
        assert call["process_id"] == "flaky"
        assert call["phase"] == 1
    assert len(failures) == len(
        [
            e
            for e in log.calls(child, "flaky")
            if int(e["phase"]) == 1 and (attempts is None or e["attempt"] in attempts)
        ]
    )
    watched_record = service.get_run(child)
    ordinary_record = service.get_run(ordinary)
    assert watched_record["status"] == ordinary_record["status"]
    assert _event_rows(service, child) == _event_rows(service, ordinary)
    # Settled alike: the same failure kind and process, or none on both.
    watched_reason = _failed_by(watched_record) or {}
    ordinary_reason = _failed_by(ordinary_record) or {}
    assert watched_reason.get("kind") == ordinary_reason.get("kind")
    assert watched_reason.get("process_id") == ordinary_reason.get("process_id")
    if case == "fails":
        assert watched_record["status"] == "failed"
        assert watched_reason.get("process_id") == "flaky", watched_reason
    else:
        retried = [
            call["invocation"].attempt
            for call in result["calls"]
            if call["process_id"] == "flaky" and call["phase"] == 1
        ]
        assert retried == [1, 2], retried


# -- criterion 7: capturing changes nothing, for every fixture --------------------------------


@pytest.mark.parametrize("package", list(PACKAGES), ids=list(PACKAGES))
def test_the_checks_child_has_an_ordinary_replays_identity_and_call_counts(
    tmp_path: Path, package: str
) -> None:
    service = _source(tmp_path, package)
    source_before = _source_snapshot(service)
    ordinary = _replay(service)
    ordinary_counts = _per_function(ordinary)
    assert ordinary_counts, "the ordinary replay ran no declared function"

    result = _check(service)

    child = str(result["child_run_id"])
    assert _identity(service.get_run(child)) == _identity(service.get_run(ordinary))
    # Before settlement as many runs as an ordinary replay, and none after it: a
    # call after settlement would be made with the child's invocation, so logged
    # under the child.
    assert _per_function(child) == ordinary_counts
    # Every process id here is its function's name.
    assert Counter(call["process_id"] for call in result["calls"]) == ordinary_counts
    assert len(result["calls"]) == len(log.calls(child))
    assert _source_snapshot(service) == source_before


def test_no_declared_function_runs_after_the_check_returns(tmp_path: Path) -> None:
    service = _source(tmp_path, "counter")

    result = _check(service)
    settled = len(log.LOG)
    record = service.get_run(str(result["child_run_id"]))

    assert record["status"] in {"completed", "failed"}
    assert len(log.LOG) == settled
    assert len(result["calls"]) == settled - len(log.calls(SOURCE))


# -- criterion 8: equal results for repeatable, equally initialised fixtures -------------------


def test_a_repeatable_checks_child_records_what_an_ordinary_replay_records(
    tmp_path: Path,
) -> None:
    service = _source(tmp_path)
    ordinary = _replay(service)

    result = _check(service)

    child = str(result["child_run_id"])
    watched, unwatched = service.get_run(child), service.get_run(ordinary)
    assert watched["status"] == unwatched["status"] == "completed"
    assert watched["replay_result"] == unwatched["replay_result"]
    assert watched["replay_result"]["status"] == "matched"
    assert service._replay_event_projections(child, "child") == (
        service._replay_event_projections(ordinary, "child")
    )


# -- criterion 9: refusals before any child -------------------------------------------------


def test_a_source_that_is_not_completed_is_refused_before_any_child(tmp_path: Path) -> None:
    service = _service(tmp_path)
    processes, entries = _repeatable_package()
    build = _build(service, processes, entries)
    service.create_run({"id": "not-run", "study_id": STUDY_ID, "build": build})
    log.RAISE["calc"] = {"phases": [0], "attempts": None}
    assert _run(service, build, "failed-run") == "failed"
    log.RAISE.clear()

    for run_id in ("not-run", "failed-run"):
        before = _run_ids(service)
        calls_before = len(log.LOG)
        with pytest.raises(Exception) as refused:
            _check(service, run_id)
        assert not isinstance(refused.value, AttributeError), refused.value
        assert "CONFORMANCE_SOURCE_NOT_COMPLETED" in str(refused.value), refused.value
        assert run_id in str(refused.value), refused.value
        assert _run_ids(service) == before
        assert len(log.LOG) == calls_before


def test_a_source_with_no_compiled_build_is_refused_before_any_child(tmp_path: Path) -> None:
    service = _service(tmp_path)
    processes, entries = _repeatable_package()
    _build(service, processes, entries)
    service.create_run({"id": "no-build", "study_id": STUDY_ID})
    service.execute_run(
        "no-build",
        executor_overrides={
            "calc": lambda _i: {"counter": 1},
            "explicit": lambda _i: {"ticks": 1},
            "draw": lambda _i: {"marks": 1},
        },
    )
    assert service.get_run("no-build")["status"] == "completed"
    before = _run_ids(service)

    with pytest.raises(Exception) as refused:
        _check(service, "no-build")

    assert not isinstance(refused.value, AttributeError), refused.value
    assert "CONFORMANCE_SOURCE_MISSING" in str(refused.value), refused.value
    assert "no-build" in str(refused.value), refused.value
    assert _run_ids(service) == before


def test_an_unknown_run_is_not_found(tmp_path: Path) -> None:
    service = _source(tmp_path)
    before = _run_ids(service)

    with pytest.raises(NotFoundError):
        _check(service, "no-such-run")

    assert _run_ids(service) == before


# -- criterion 10: unwatched elsewhere ---------------------------------------------------------


def _assert_unwatched(run_id: str) -> None:
    """Each declared call in ``run_id`` was made by the build's own executor class,
    called directly by the runtime's registry."""
    entries = [e for e in log.calls(run_id) if e["function"] in {"calc", "explicit", "draw"}]
    assert entries, f"no declared function ran in {run_id}"
    for entry in entries:
        frames = entry["frames"]
        assert frames, entry
        assert frames[0] in PLAIN_EXECUTORS, (run_id, frames)
        assert len(frames) > 1 and frames[1] == ("genesis.runtime", "ExecutorRegistry"), (
            run_id,
            frames,
        )


def test_execute_replay_and_resume_install_no_watch_after_a_check(tmp_path: Path) -> None:
    service = _source(tmp_path)
    _assert_unwatched(SOURCE)
    checked = _check(service)
    captured = len(checked["calls"])
    build = str(service.get_run(SOURCE)["build"])

    # A later run.
    assert _run(service, build, "later") == "completed"
    _assert_unwatched("later")

    # An ordinary full replay, stopped part-way, then resumed in a new service:
    # the calls before the stop are replay_run's, the calls after it the resume's.
    log.STOP["explicit"] = 1
    before = set(_run_ids(service))
    with pytest.raises(KeyboardInterrupt):
        service.replay_run(SOURCE, mode=ReplayMode.FULL)
    log.STOP.clear()
    (stopped,) = set(_run_ids(service)) - before
    assert service.get_run(stopped)["status"] == "running"
    _assert_unwatched(stopped)
    resumed_from = len(log.calls(stopped))
    resumer = GenesisService(service.workspace)
    try:
        try:
            resumer.resume_run(stopped)
        except Exception:  # noqa: BLE001 - the record is read below
            pass
        assert resumer.get_run(stopped)["status"] == "completed"
    finally:
        resumer.close()
    assert len(log.calls(stopped)) > resumed_from
    _assert_unwatched(stopped)

    # Nothing was appended to the check's own calls after it returned.
    assert len(checked["calls"]) == captured
