"""The conformance check's report: second calls, comparison and status (Issue #343).

Slice ``declared-functions-conformance-report``, part 2 of ``declared-functions-conform``,
milestone ``one-package-one-record``; design note rule T6.
``GenesisService.check_conformance(run_id)`` runs the check's own full replay of a
completed run through ``_conformance_replay`` (#341). After the child settles it
makes each captured call of a declaration-bound function again, with the same
invocation and executor, compares the two results on their canonical forms
(``genesis.service._conformance_canonical``), and returns a plain report whose
``status`` the Issue's ordered table decides.

At df2b48b neither ``check_conformance`` nor ``_conformance_canonical`` exists, so
every case here fails there. Names the slice adds are imported inside each case,
so the file collects on the base.

Packages are written under ``tmp_path`` with the helpers of
``tests/test_declared_functions_conform.py`` and
``tests/test_undeclared_effects_refused.py``. Each declared function records its
calls in ``tests.conformance_executors.LOG``. No provider is called: the
``_no_network`` guard refuses a connection and fails the case if one was tried.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.errors import NotFoundError
from genesis.runtime import ProcessResult
from genesis.service import GenesisService
from tests import conformance_executors as log
from tests.test_declared_functions_conform import (
    SOURCE,
    _build,
    _declared,
    _repeatable_package,
    _run,
    _service,
    _source,
    _source_snapshot,
    _with_core,
    _with_marked,
    _with_opaque,
    _with_outside,
)
from tests.test_undeclared_effects_refused import (
    STUDY_ID,
    _bypass_build_verification,
    _entry,
    _set_closure_writes,
)

COMPARED_FIELDS = ["status", "outputs", "state_effects", "events", "scheduling_effects"]
REPORT_KEYS = {
    "run_id",
    "child_run_id",
    "child_status",
    "replay_result",
    "status",
    "reason",
    "compared_fields",
    "not_compared",
    "functions",
    "not_checked",
}
FUNCTION_KEYS = {
    "process_id",
    "declaration_id",
    "reference",
    "calls",
    "agreed",
    "disagreed",
    "disagreements",
}
DISAGREEMENT_KEYS = {"invocation_id", "phase", "actor_ids", "fields", "first", "second"}
EXCEPTION_KEYS = {"exception", "message"}
STATUSES = {"conforms", "does_not_conform", "incomplete"}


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
    """Refuse a real connection, and fail the case if one was tried."""
    tried: list[str] = []

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        tried.append("open")
        raise AssertionError("the conformance check opened a provider network connection")

    monkeypatch.setattr(providers._OPENER, "open", refuse)
    yield
    assert tried == [], "a provider network connection was attempted"


# -- helpers ------------------------------------------------------------------------


def _canonical(value: Any) -> Any:
    from genesis.service import _conformance_canonical  # type: ignore[attr-defined]

    return _conformance_canonical(value)


def _differing(first: Any, second: Any) -> list[str]:
    """The fields a disagreement names, computed from two canonical forms."""
    if set(first) == EXCEPTION_KEYS or set(second) == EXCEPTION_KEYS:
        return [] if first == second else ["exception"]
    return [name for name in COMPARED_FIELDS if first[name] != second[name]]


def _digest(value: Any) -> str:
    from genesis.runtime import _plain
    from genesis.service import _replay_canonical

    return hashlib.sha256(_replay_canonical(_plain(value)).encode()).hexdigest()


def _check(service: GenesisService, run_id: str = SOURCE) -> dict[str, Any]:
    report = service.check_conformance(run_id)  # type: ignore[attr-defined]
    assert hasattr(report, "keys"), type(report)
    return dict(report)


class _Watch:
    """Wraps the service's ``_conformance_replay`` and notes what holds when it returns."""

    def __init__(self, service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> None:
        self.service = service
        self.result: dict[str, Any] | None = None
        self.log_length: int | None = None
        self.child: dict[str, Any] | None = None
        self.child_marker: Any = None
        self.child_state: Any = None
        real = service._conformance_replay

        def wrapped(run_id: str) -> dict[str, Any]:
            result = real(run_id)
            self.result = result
            self.log_length = len(log.LOG)
            child_id = str(result["child_run_id"])
            self.child = service.get_run(child_id)
            self.child_marker = service.persistence.event_marker(child_id)
            self.child_state = service.persistence.latest_state(child_id)
            return result

        monkeypatch.setattr(service, "_conformance_replay", wrapped)

    @property
    def calls(self) -> list[dict[str, Any]]:
        assert self.result is not None, "check_conformance did not call _conformance_replay"
        return list(self.result["calls"])


def _functions(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(entry["process_id"]): entry for entry in report["functions"]}


def _not_checked(report: dict[str, Any]) -> dict[str, str]:
    return {str(entry["process_id"]): str(entry["reason"]) for entry in report["not_checked"]}


def _run_ids(service: GenesisService) -> list[str]:
    return sorted(str(run["id"]) for run in service.list_runs())


def _assert_function_entries(report: dict[str, Any]) -> None:
    for entry in report["functions"]:
        assert set(entry) == FUNCTION_KEYS, sorted(entry)
        assert entry["agreed"] + entry["disagreed"] == entry["calls"], entry
        assert entry["disagreed"] == len(entry["disagreements"]), entry
        if entry["calls"] == 0:
            assert entry["disagreements"] == [], entry
        for item in entry["disagreements"]:
            assert set(item) == DISAGREEMENT_KEYS, sorted(item)
            assert isinstance(item["actor_ids"], list), item
            for form in (item["first"], item["second"]):
                assert set(form) in (set(COMPARED_FIELDS), EXCEPTION_KEYS), form
            assert item["fields"] == _differing(item["first"], item["second"]), item
            assert item["fields"], item


def _with_never_called(service: GenesisService) -> str:
    """The repeatable package and ``never``, a declared process the run never invokes.

    ``never`` has the trigger ``{type: phase, phase: 5, repeat: true}``, which
    compile accepts, while the protocol's rounds run from 0 to 2: no round
    reaches phase 5, so neither the source nor its replay calls it.
    """
    processes, entries = _repeatable_package()
    never = _declared("flaky", process_id="never", effects=("counter",))
    never["trigger"] = {"type": "phase", "phase": 5, "repeat": True}
    processes.append(never)
    entries.append(_entry("flaky", {"states": ["counter"]}))
    return _build(service, processes, entries)


def _with_outside_counter(service: GenesisService) -> str:
    """Repeatable declared functions and outside code returning a module-level count."""
    processes = [
        _declared("calc"),
        _declared("explicit", effects=("ticks",), after=("calc",)),
        _declared("outside", process_id="outside", effects=("marks",), after=("explicit",)),
    ]
    processes[2]["executor"]["parameters"]["entry_point"] = (
        "tests.conformance_executors:outside_tally"
    )
    entries = [_entry("calc", {"states": ["counter"]}), _entry("explicit", {"states": ["ticks"]})]
    return _build(service, processes, entries)


# -- criterion 1: the report's shape ------------------------------------------------------


@pytest.mark.parametrize("package", ["repeatable", "counter"])
def test_the_report_is_plain_json_with_exactly_the_named_keys(tmp_path: Path, package: str) -> None:
    service = _source(tmp_path, package)

    report = _check(service)

    json.dumps(report)
    assert set(report) == REPORT_KEYS, sorted(report)
    assert report["run_id"] == SOURCE
    child = str(report["child_run_id"])
    assert child != SOURCE
    record = service.get_run(child)
    assert record["replay_of"] == SOURCE
    assert report["child_status"] == record["status"]
    assert report["replay_result"] == record.get("replay_result")
    assert report["status"] in STATUSES
    assert report["compared_fields"] == COMPARED_FIELDS
    assert report["not_compared"] == ["metadata"]
    assert isinstance(report["functions"], list)
    assert isinstance(report["not_checked"], list)
    if report["status"] == "conforms":
        assert report["reason"] is None
    else:
        assert isinstance(report["reason"], str) and report["reason"], report["reason"]


# -- criterion 2: one entry per declaration-bound process ------------------------------------


def test_functions_lists_each_declaration_bound_process_sorted_with_its_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    assert _run(service, _with_never_called(service)) == "completed"
    watch = _Watch(service, monkeypatch)

    report = _check(service)

    ids = [entry["process_id"] for entry in report["functions"]]
    assert ids == sorted(ids) == ["calc", "draw", "explicit", "never"], ids
    _assert_function_entries(report)
    functions = _functions(report)
    names = {"calc": "calc", "draw": "draw", "explicit": "explicit", "never": "flaky"}
    for process_id, function in names.items():
        entry = functions[process_id]
        assert entry["declaration_id"] == f"rules-{function}", entry
        assert entry["reference"] == f"package:rules:{function}", entry
        captured = [call for call in watch.calls if call["process_id"] == process_id]
        assert entry["calls"] == len(captured), (process_id, entry)
    assert functions["never"]["calls"] == 0
    assert functions["never"]["disagreements"] == []


def test_each_disagreement_names_its_invocation_and_canonical_forms_in_captured_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path, "counter")
    watch = _Watch(service, monkeypatch)

    report = _check(service)

    _assert_function_entries(report)
    tally = _functions(report)["tally"]
    captured = [call for call in watch.calls if call["process_id"] == "tally"]
    assert [item["invocation_id"] for item in tally["disagreements"]] == [
        call["invocation_id"] for call in captured
    ]
    for item, call in zip(tally["disagreements"], captured, strict=True):
        assert item["phase"] == call["phase"]
        assert item["actor_ids"] == list(call["actor_ids"])
        assert item["fields"] == ["outputs"], item
        assert item["second"] != item["first"]


def test_a_second_call_that_raises_disagrees_on_exception(tmp_path: Path) -> None:
    """``again_raises`` returns on its first call with an invocation, raises on the next."""
    service = _service(tmp_path)
    processes = [_declared("again_raises", process_id="again-raises", effects=("marks",))]
    build = _build(service, processes, [_entry("again_raises", {"states": ["marks"]})])
    assert _run(service, build) == "completed"

    report = _check(service)

    _assert_function_entries(report)
    assert report["status"] == "does_not_conform"
    assert report["reason"] == "function_disagreed"
    entry = _functions(report)["again-raises"]
    assert entry["calls"] > 0
    assert entry["disagreed"] == entry["calls"]
    for item in entry["disagreements"]:
        assert item["fields"] == ["exception"], item
        assert set(item["first"]) == set(COMPARED_FIELDS), item["first"]
        assert item["second"] == {
            "exception": "DeclaredFailure",
            "message": "again_raises was called again",
        }


# -- criterion 3: not_checked --------------------------------------------------------------


def _with_unreadable(service: GenesisService) -> tuple[str, dict[str, Any] | None, str]:
    return _with_opaque(service)


NOT_CHECKED = {
    "outside-code": (_with_outside, "outside", "outside_code"),
    "supplied-at-run-time": (_with_marked, "marked", "supplied_at_run_time"),
    "imported-opaque-package-code": (_with_opaque, "opaque", "undeclared_package_code"),
    "declarations-unreadable": (_with_unreadable, "opaque", "declarations_unreadable"),
}


@pytest.mark.parametrize("case", list(NOT_CHECKED), ids=list(NOT_CHECKED))
def test_a_labelled_process_that_is_not_declaration_bound_is_listed_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    make, process_id, reason = NOT_CHECKED[case]
    service = _service(tmp_path)
    build, overrides, _other = make(service)
    assert _run(service, build, overrides=overrides) == "completed"
    if case == "declarations-unreadable":
        # A closure declarations file that cannot be read is labelled
        # ``opaque: "unknown"`` by ``_process_code_labels``; the build is left
        # replayable and only the label is made to read so.
        import genesis.service as service_module

        real = service_module._process_code_labels

        def unreadable(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
            labels = real(*args, **kwargs)
            if process_id in labels:
                labels[process_id] = {**labels[process_id], "opaque": "unknown"}
            return labels

        monkeypatch.setattr(service_module, "_process_code_labels", unreadable)

    report = _check(service)

    assert report["not_checked"] == [{"process_id": process_id, "reason": reason}], report[
        "not_checked"
    ]
    assert [entry["process_id"] for entry in report["functions"]] == ["calc"]


def test_not_checked_is_sorted_and_omits_core_executors(tmp_path: Path) -> None:
    service = _service(tmp_path)
    processes = [
        _declared("calc"),
        _declared("outside", process_id="zz-outside", effects=("marks",), after=("calc",)),
        _declared("core", effects=("marks",), after=("calc",)),
        _declared("outside", process_id="a-outside", effects=("marks",), after=("calc",)),
    ]
    for index in (1, 3):
        processes[index]["executor"]["parameters"]["entry_point"] = (
            "tests.conformance_executors:outside"
        )
    processes[2]["executor"] = {
        "mode": "rule",
        "parameters": {"rules": [], "default": {"marks": 1}},
    }
    build = _build(service, processes, [_entry("calc", {"states": ["counter"]})])
    assert _run(service, build) == "completed"

    report = _check(service)

    assert report["not_checked"] == [
        {"process_id": "a-outside", "reason": "outside_code"},
        {"process_id": "zz-outside", "reason": "outside_code"},
    ]
    assert [entry["process_id"] for entry in report["functions"]] == ["calc"]


def test_a_core_executor_is_in_neither_list(tmp_path: Path) -> None:
    service = _service(tmp_path)
    build, overrides, core = _with_core(service)
    assert _run(service, build, overrides=overrides) == "completed"

    report = _check(service)

    assert core not in {entry["process_id"] for entry in report["functions"]}
    assert core not in _not_checked(report)
    assert report["not_checked"] == []


# -- criterion 4: equal canonical forms agree ------------------------------------------------


def test_a_mapping_return_agrees_with_an_equal_process_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    watch = _Watch(service, monkeypatch)
    _check(service)
    calc = [call for call in watch.calls if call["process_id"] == "calc"]
    assert calc

    for call in calc:
        returned = call["result"]  # ``calc`` returned a mapping
        built = ProcessResult(outputs=dict(returned.outputs))
        assert _canonical(returned) == _canonical(built)


def test_results_differing_only_in_metadata_agree() -> None:
    first = ProcessResult(outputs={"counter": 1}, state_effects={"ticks": 2})
    second = ProcessResult(
        outputs={"counter": 1},
        state_effects={"ticks": 2},
        metadata={"mode": "computational", "note": "different"},
    )

    assert _canonical(first) == _canonical(second)
    assert set(_canonical(first)) == set(COMPARED_FIELDS)


def test_equal_outputs_with_different_state_effects_disagree_on_state_effects() -> None:
    first = _canonical(ProcessResult(outputs={"counter": 1}, state_effects={"ticks": 2}))
    second = _canonical(ProcessResult(outputs={"counter": 1}, state_effects={"ticks": 3}))

    assert first != second
    assert _differing(first, second) == ["state_effects"]


def test_the_same_exception_type_and_message_agree() -> None:
    first = _canonical(log.DeclaredFailure("flaky failed at phase 1"))
    second = _canonical(log.DeclaredFailure("flaky failed at phase 1"))

    assert first == second == {"exception": "DeclaredFailure", "message": "flaky failed at phase 1"}


@pytest.mark.parametrize("pair", ["type", "message", "result"])
def test_a_different_exception_or_an_exception_against_a_result_disagrees(pair: str) -> None:
    first = _canonical(log.DeclaredFailure("boom"))
    other: Any = {
        "type": ValueError("boom"),
        "message": log.DeclaredFailure("bang"),
        "result": ProcessResult(outputs={"counter": 1}),
    }[pair]
    second = _canonical(other)

    assert first != second
    assert _differing(first, second) == ["exception"]
    assert _differing(second, first) == ["exception"]


# -- criterion 5: each field's digest ------------------------------------------------------


def test_each_compared_field_is_the_sha256_of_its_canonical_plain_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    captured = service._conformance_replay(SOURCE)["calls"]
    assert {call["process_id"] for call in captured} == {"calc", "explicit", "draw"}

    for call in captured:
        result = call["result"]
        assert isinstance(result, ProcessResult), call
        form = _canonical(result)
        assert set(form) == set(COMPARED_FIELDS), sorted(form)
        for name in COMPARED_FIELDS:
            assert form[name] == _digest(getattr(result, name)), (call["process_id"], name)


def test_a_disagreements_first_is_the_canonical_form_of_the_captured_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path, "counter")
    watch = _Watch(service, monkeypatch)

    report = _check(service)

    captured = {call["invocation_id"]: call for call in watch.calls}
    disagreements = _functions(report)["tally"]["disagreements"]
    assert disagreements
    for item in disagreements:
        call = captured[item["invocation_id"]]
        assert item["first"] == _canonical(call["result"]), item["invocation_id"]


# -- criteria 6-12: the status table, row by row --------------------------------------------


def test_row_5_a_repeatable_package_conforms(tmp_path: Path) -> None:
    service = _source(tmp_path)

    report = _check(service)

    assert report["status"] == "conforms"
    assert report["reason"] is None
    assert report["replay_result"]["status"] == "matched"
    _assert_function_entries(report)
    functions = _functions(report)
    assert set(functions) == {"calc", "explicit", "draw"}
    for entry in functions.values():
        assert entry["calls"] > 0, entry
        assert entry["disagreed"] == 0, entry


def test_row_1_a_declared_function_that_disagrees_does_not_conform(tmp_path: Path) -> None:
    service = _source(tmp_path, "counter")

    report = _check(service)

    assert report["status"] == "does_not_conform"
    assert report["reason"] == "function_disagreed"
    # Row 1 is read before row 2: this child's replay also mismatched.
    assert report["replay_result"]["status"] == "mismatched"
    _assert_function_entries(report)
    functions = _functions(report)
    tally = functions["tally"]
    assert tally["calls"] > 0
    assert tally["disagreed"] == tally["calls"]
    for item in tally["disagreements"]:
        assert item["fields"] == ["outputs"], item
    assert functions["draw"]["calls"] > 0
    assert functions["draw"]["disagreed"] == 0


def test_row_2_a_mismatched_replay_with_agreeing_functions_does_not_conform(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    assert _run(service, _with_outside_counter(service)) == "completed"

    report = _check(service)

    assert report["status"] == "does_not_conform"
    assert report["reason"] == "replay_mismatched"
    assert report["replay_result"]["status"] == "mismatched"
    _assert_function_entries(report)
    assert {entry["process_id"] for entry in report["functions"]} == {"calc", "explicit"}
    for entry in report["functions"]:
        assert entry["calls"] > 0, entry
        assert entry["disagreed"] == 0, entry
    assert _not_checked(report) == {"outside": "outside_code"}


def test_row_3_a_replay_that_is_not_comparable_is_incomplete(tmp_path: Path) -> None:
    service = _service(tmp_path)
    build, overrides, marked = _with_marked(service)
    assert _run(service, build, overrides=overrides) == "completed"

    report = _check(service)

    assert report["status"] == "incomplete"
    assert report["reason"] == "replay_not_comparable"
    assert report["replay_result"]["status"] == "not_comparable"
    assert report["replay_result"]["reason"] == "unsupplied_processes"
    assert _not_checked(report) == {marked: "supplied_at_run_time"}
    _assert_function_entries(report)
    assert _functions(report)["calc"]["disagreed"] == 0


def test_row_3_a_child_that_failed_without_a_mismatch_is_incomplete(tmp_path: Path) -> None:
    service = _service(tmp_path)
    processes = [
        _declared("flaky", retry={"max_attempts": 1}),
        _declared("explicit", effects=("ticks",), after=("flaky",)),
    ]
    entries = [_entry("flaky", {"states": ["counter"]}), _entry("explicit", {"states": ["ticks"]})]
    assert _run(service, _build(service, processes, entries)) == "completed"
    # From here on ``flaky`` raises at phase 1 on every attempt: in the child,
    # and again when the check calls it a second time.
    log.RAISE["flaky"] = {"phases": [1], "attempts": None}

    report = _check(service)

    assert report["status"] == "incomplete"
    assert report["reason"] == "replay_not_comparable"
    assert report["child_status"] == "failed"
    assert report["replay_result"] is None
    _assert_function_entries(report)
    flaky = _functions(report)["flaky"]
    assert flaky["calls"] > 0
    assert flaky["disagreed"] == 0, flaky["disagreements"]


def test_row_4_a_declared_function_never_called_is_incomplete(tmp_path: Path) -> None:
    service = _service(tmp_path)
    assert _run(service, _with_never_called(service)) == "completed"

    report = _check(service)

    assert report["status"] == "incomplete"
    assert report["reason"] == "function_not_called"
    assert report["replay_result"]["status"] == "matched"
    _assert_function_entries(report)
    functions = _functions(report)
    assert functions["never"]["calls"] == 0
    for process_id in ("calc", "explicit", "draw"):
        assert functions[process_id]["calls"] > 0
        assert functions[process_id]["disagreed"] == 0


def test_a_child_that_does_not_settle_is_reported_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    real = service.execute_run

    def refuse_the_child(run_id: str, *args: Any, **kwargs: Any) -> Any:
        if "-conformance-" in str(run_id):
            raise ValueError(f"PREFLIGHT_REFUSED: run '{run_id}' was refused before it ran")
        return real(run_id, *args, **kwargs)

    monkeypatch.setattr(service, "execute_run", refuse_the_child)
    before = len(log.LOG)

    report = _check(service)

    assert report["status"] == "incomplete"
    assert report["reason"] == "replay_not_comparable"
    assert report["child_status"] == "created"
    assert report["replay_result"] is None
    assert service.get_run(str(report["child_run_id"]))["status"] == "created"
    assert len(log.LOG) == before, "a declared function ran for a child that never executed"
    json.dumps(report)


def _not_completed(service: GenesisService) -> str:
    processes, entries = _repeatable_package()
    build = _build(service, processes, entries)
    service.create_run({"id": "not-run", "study_id": STUDY_ID, "build": build})
    return "not-run"


def _no_build(service: GenesisService) -> str:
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
    return "no-build"


REFUSALS: dict[str, tuple[Callable[..., str], Any]] = {
    "not-completed": (_not_completed, "CONFORMANCE_SOURCE_NOT_COMPLETED"),
    "missing-build": (_no_build, "CONFORMANCE_SOURCE_MISSING"),
    "unknown-run": (lambda _service: "no-such-run", NotFoundError),
    "code-changed": (None, "REPLAY_CODE_CHANGED"),
}


@pytest.mark.parametrize("case", list(REFUSALS), ids=list(REFUSALS))
def test_the_source_refusals_still_raise_before_any_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    make, expected = REFUSALS[case]
    if case == "code-changed":
        service = _source(tmp_path)
        build = Path(str(service.get_run(SOURCE)["build"]))
        if not build.is_absolute():
            build = service.resolve_path(str(build))
        # The binding entry of ``calc`` changes after the source ran.
        _set_closure_writes(build, "calc", {"states": ["counter", "ticks"]})
        _bypass_build_verification(monkeypatch)
        run_id = SOURCE
    else:
        service = _service(tmp_path)
        run_id = make(service)
    before = _run_ids(service)
    calls_before = len(log.LOG)

    if isinstance(expected, str):
        with pytest.raises(Exception) as refused:
            _check(service, run_id)
        assert not isinstance(refused.value, AttributeError), refused.value
        assert expected in str(refused.value), refused.value
    else:
        with pytest.raises(expected):
            _check(service, run_id)
    # The refusal is not reached through a missing method.
    assert callable(getattr(service, "check_conformance", None))
    assert _run_ids(service) == before
    assert len(log.LOG) == calls_before


# -- criterion 13: after settlement, once each, in order, writing nothing ---------------------


@pytest.mark.parametrize("package", ["repeatable", "counter"])
def test_second_calls_follow_settlement_once_each_in_order_and_write_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package: str
) -> None:
    service = _source(tmp_path, package)
    source_before = _source_snapshot(service)
    runs_before = _run_ids(service)
    log_before = len(log.LOG)
    watch = _Watch(service, monkeypatch)

    report = _check(service)

    assert watch.log_length is not None
    child = str(report["child_run_id"])
    calls = watch.calls
    assert calls
    # Before the child settled: the captured calls, as the package code saw them.
    replayed = log.LOG[log_before : watch.log_length]
    assert [
        (e["process_id"], e["phase"], tuple(e["actor_ids"]), e["invocation_id"]) for e in replayed
    ] == [(c["process_id"], c["phase"], tuple(c["actor_ids"]), c["invocation_id"]) for c in calls]
    # After it settled: exactly one second call per captured call, in captured order.
    again = log.LOG[watch.log_length :]
    assert [(e["process_id"], e["phase"], tuple(e["actor_ids"])) for e in again] == [
        (c["process_id"], c["phase"], tuple(c["actor_ids"])) for c in calls
    ]
    assert [e["invocation_id"] for e in again] == [c["invocation_id"] for c in calls]
    assert all(e["run_id"] == child for e in again)
    # The child is not written after it settled.
    assert service.get_run(child) == watch.child
    assert service.persistence.event_marker(child) == watch.child_marker
    assert service.persistence.latest_state(child) == watch.child_state
    # The source is never written.
    assert _source_snapshot(service) == source_before
    # Exactly one new run: the check's child.
    assert _run_ids(service) == sorted([*runs_before, child])
