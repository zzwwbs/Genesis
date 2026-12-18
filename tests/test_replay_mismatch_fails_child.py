"""A mismatched full replay child is failed with its reason (Issue #339).

Slice ``replay-mismatch-fails-child-rule`` of milestone
``one-package-one-record``, note rule T6, decisions d110, d115 amendment 1 and
d127. Until this slice a full replay child whose ``replay_result`` was
``mismatched`` was settled ``completed`` with no ``failed_by``: a replay that
did not reproduce its source read as a success. Now the transaction that
records the result moves such a child to ``failed`` with a ``failed_by`` of
kind ``replay_result_mismatch`` whose error begins ``REPLAY_RESULT_MISMATCH:``
and names what differs. A ``matched`` or ``not_comparable`` child completes as
before.

The study is the one ``tests/test_replay_result_compared.py`` builds, and its
package and wrappers are reused from there. The source here is not that
module's ``src`` but ``SOURCE``, an id distinct enough that an error naming it
can be checked.

The entry points are the ones the Issue names: ``replay_run``,
``replay_preview``, ``get_run``, ``resume_run``, ``export_run``, the readers
``persistence.latest_state``, ``persistence.event_marker``,
``persistence.list_events``, ``artifacts_for_run``, ``evaluate_outcomes`` and
``run_datasets``, and ``_compare_replay_result``, which criterion 3 observes
from inside after its reads.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis.evidence import ExportMode
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests import replay_compare_executors as executors
from tests.test_replay_result_compared import (
    STUDY_ID,
    _change_first,
    _package,
    _row_changed,
)

SOURCE = "origin-run-7"
KIND = "replay_result_mismatch"
PREFIX = "REPLAY_RESULT_MISMATCH:"
PROCESS_FIELDS = ("process_id", "actors", "phase", "invocation_id", "attempt", "event_id")
FAILED_BY_KEYS = {*PROCESS_FIELDS, "kind", "error", "at"}


@pytest.fixture(autouse=True)
def _reset_counters() -> Iterator[None]:
    executors.reset()
    yield
    executors.reset()


# -- helpers ----------------------------------------------------------------------


def _is_child(run_id: str) -> bool:
    return run_id.startswith(f"{SOURCE}-replay-")


def _service(tmp_path: Path, name: str = "ws", **package: Any) -> tuple[GenesisService, str]:
    workspace = tmp_path / name
    service = GenesisService(workspace)
    _package(workspace, **package)
    build = service.compile_study("pkg", "builds/pkg")["path"]
    return service, str(build)


def _run(
    service: GenesisService,
    build: str,
    run_id: str = SOURCE,
    *,
    overrides: dict[str, Any] | None = None,
    expected: str = "completed",
) -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": build})
    result = service.execute_run(run_id, executor_overrides=overrides)
    assert result["status"] == expected, result.get("status")


def _source(tmp_path: Path, **package: Any) -> GenesisService:
    service, build = _service(tmp_path, **package)
    _run(service, build)
    assert service.persistence.latest_state(SOURCE) is not None
    return service


def _drifting(tmp_path: Path, **package: Any) -> GenesisService:
    """A source whose full replay writes another final state (``drift_state``)."""
    return _source(tmp_path, input_fn="drift_state", **package)


def _full(service: GenesisService, source: str = SOURCE) -> tuple[str, dict[str, Any]]:
    replay = service.replay_run(source, mode=ReplayMode.FULL)
    return str(replay["run_id"]), replay


def _database(service: GenesisService) -> Path:
    return service.workspace / ".genesis" / "genesis.db"


def _word(value: Any, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(str(value))}(?![\w-])", text) is not None


def _wrap(
    monkeypatch: pytest.MonkeyPatch,
    target: Any,
    name: str,
    change: Callable[[str, Any], Any],
) -> None:
    """Rewrite ``target.name(run_id, ...)``'s answer for a replay child."""
    original = getattr(target, name)

    def wrapped(run_id: str, *args: Any, **kwargs: Any) -> Any:
        value = original(run_id, *args, **kwargs)
        if kwargs.get("datasets_out") is not None or not _is_child(str(run_id)):
            return value
        return change(str(run_id), value)

    monkeypatch.setattr(target, name, wrapped)


def _after_compare(
    service: GenesisService,
    monkeypatch: pytest.MonkeyPatch,
    then: Callable[[str, str, dict[str, Any]], None],
) -> list[str]:
    """Run ``then(child, source, result)`` inside the comparison, after its reads."""
    calls: list[str] = []
    original = service._compare_replay_result

    def compare(child_run_id: str, source_run_id: str) -> dict[str, Any]:
        result = original(child_run_id, source_run_id)
        calls.append(str(child_run_id))
        then(str(child_run_id), str(source_run_id), result)
        return result

    monkeypatch.setattr(service, "_compare_replay_result", compare)
    return calls


def _count_compares(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return _after_compare(service, monkeypatch, lambda _c, _s, _r: None)


def _failed_by(record: dict[str, Any]) -> dict[str, Any]:
    executions = record.get("executions")
    assert isinstance(executions, list) and executions, f"no execution segment: {record}"
    reason = executions[-1].get("failed_by")
    assert isinstance(reason, dict), f"the latest segment holds no failed_by: {executions}"
    return reason


def _assert_mismatch_failed(record: dict[str, Any]) -> dict[str, Any]:
    """Criterion 1's record: failed, the result kept, the reason's every field."""
    assert record["status"] == "failed", (
        f"a mismatched full replay child is {record['status']}, not failed"
    )
    result = record.get("replay_result")
    assert isinstance(result, dict) and result.get("status") == "mismatched", result
    reason = _failed_by(record)
    assert set(reason) == FAILED_BY_KEYS, sorted(reason)
    assert reason["kind"] == KIND, reason
    for field in PROCESS_FIELDS:
        assert reason[field] is None, (field, reason)
    error = reason["error"]
    assert isinstance(error, str) and error.startswith(PREFIX), error
    assert len(error) <= 300, len(error)
    assert isinstance(reason["at"], str) and reason["at"], reason
    return reason


def _assert_no_failure(record: dict[str, Any]) -> None:
    assert record["status"] == "completed", record["status"]
    for segment in record.get("executions") or []:
        assert "failed_by" not in segment, segment


def _assert_states_count(error: str, result: dict[str, Any]) -> None:
    count = len(result["differences"])
    assert _word(count, error), f"the error does not state the {count} differences: {error}"


# -- criterion 1: a mismatch fails the child --------------------------------------------


def test_a_child_whose_final_state_differs_is_failed_with_a_replay_result_mismatch(
    tmp_path: Path,
) -> None:
    """1: on the first execution the child recorded no segment, so one is appended."""
    service = _drifting(tmp_path)
    try:
        source_version = service.persistence.latest_state(SOURCE)[0]  # type: ignore[index]
        child, _replay = _full(service)
        record = service.get_run(child)
        reason = _assert_mismatch_failed(record)
        assert _word(source_version, reason["error"]), (source_version, reason["error"])
        assert SOURCE in reason["error"], reason["error"]
        assert any(entry["surface"] == "state" for entry in record["replay_result"]["differences"])
        executions = record["executions"]
        assert len(executions) == 1, executions
        assert executions[0]["failed_by"] == reason
    finally:
        service.close()


# -- criterion 2: the reason names what differs -------------------------------------------


def _only_on(result: dict[str, Any], surface: str) -> list[dict[str, Any]]:
    differences = result["differences"]
    assert differences and all(entry["surface"] == surface for entry in differences), differences
    return differences


def test_an_outcome_only_difference_names_its_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    try:
        _wrap(monkeypatch, service, "evaluate_outcomes", lambda _r, rows: _change_first(rows))
        child, _replay = _full(service)
        record = service.get_run(child)
        reason = _assert_mismatch_failed(record)
        result = record["replay_result"]
        _only_on(result, "outcomes")
        assert "per-round" in reason["error"], reason["error"]
        _assert_states_count(reason["error"], result)
    finally:
        service.close()


def test_a_dataset_only_difference_names_its_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    try:

        def change(_run_id: str, value: Any) -> Any:
            tables, dictionary = value
            tables = {key: [dict(row) for row in rows] for key, rows in tables.items()}
            _row_changed(tables, dictionary)
            return tables, dictionary

        _wrap(monkeypatch, service, "run_datasets", change)
        child, _replay = _full(service)
        record = service.get_run(child)
        reason = _assert_mismatch_failed(record)
        result = record["replay_result"]
        _only_on(result, "datasets")
        assert _word("rounds", reason["error"]), reason["error"]
        _assert_states_count(reason["error"], result)
    finally:
        service.close()


def test_an_events_only_difference_names_the_first_process_and_phase(tmp_path: Path) -> None:
    service = _source(tmp_path, report_fn="drift_artifact")
    try:
        child, _replay = _full(service)
        record = service.get_run(child)
        reason = _assert_mismatch_failed(record)
        result = record["replay_result"]
        first = _only_on(result, "events")[0]
        assert first["process_id"] in reason["error"], (first, reason["error"])
        assert _word(first["phase"], reason["error"]), (first, reason["error"])
        _assert_states_count(reason["error"], result)
    finally:
        service.close()


def test_a_child_with_many_differences_keeps_them_all_and_bounds_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """State, outcome, dataset and event differences at once: every entry stays."""
    service = _drifting(tmp_path)
    try:
        seen: dict[str, Any] = {}
        _after_compare(service, monkeypatch, lambda _c, _s, result: seen.update(result=result))
        child, _replay = _full(service)
        record = service.get_run(child)
        reason = _assert_mismatch_failed(record)
        result = record["replay_result"]
        assert result == seen["result"], "the recorded result is not the comparison's"
        assert {entry["surface"] for entry in result["differences"]} >= {"state", "events"}
        _assert_states_count(reason["error"], result)
    finally:
        service.close()


# -- criterion 3: one write ----------------------------------------------------------------


def _read_child(path: Path, run_id: str) -> tuple[str, int, dict[str, Any]]:
    other = sqlite3.connect(str(path))
    try:
        status, version, payload = other.execute(
            "SELECT status, version, payload_json FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    finally:
        other.close()
    return str(status), int(version), json.loads(payload)


def test_the_failure_and_the_result_are_visible_only_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _drifting(tmp_path)
    try:
        path = _database(service)
        inside: list[tuple[str, int, dict[str, Any]]] = []
        _after_compare(
            service, monkeypatch, lambda child, _s, _r: inside.append(_read_child(path, child))
        )
        child, _replay = _full(service)
        assert len(inside) == 1, inside
        status, version, payload = inside[0]
        assert status == "running" and payload["status"] == "running", (status, payload)
        assert "replay_result" not in payload, payload
        for segment in payload.get("executions") or []:
            assert "failed_by" not in segment, segment
        status, after, payload = _read_child(path, child)
        assert status == "failed", status
        assert after == version + 1, (version, after)
        assert payload["version"] == after
        _assert_mismatch_failed(payload)
        assert payload["replay_result"] == service.get_run(child)["replay_result"]
    finally:
        service.close()


# -- criterion 4: death before the commit ---------------------------------------------------


class _ProcessDied(BaseException):
    """The process died: no ``except Exception`` handler records anything."""


def test_a_mismatched_child_that_dies_before_the_commit_is_resumed_and_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _drifting(tmp_path)
    workspace = service.workspace
    try:

        def die(_child: str, _source: str, _result: dict[str, Any]) -> None:
            raise _ProcessDied("killed inside the settling transaction")

        calls = _after_compare(service, monkeypatch, die)
        with pytest.raises(_ProcessDied):
            service.replay_run(SOURCE, mode=ReplayMode.FULL)
        assert len(calls) == 1
        connection = service.persistence.connection
        if connection.in_transaction:
            connection.rollback()
        (child,) = [str(run["id"]) for run in service.list_runs() if _is_child(str(run["id"]))]
        record = service.get_run(child)
        assert record["status"] == "running", record["status"]
        assert "replay_result" not in record, record
        for segment in record.get("executions") or []:
            assert "failed_by" not in segment, segment
    finally:
        service.close()
    resumed = GenesisService(workspace)
    try:
        connection = resumed.persistence.connection
        connection.execute(
            "UPDATE run_leases SET expires_at = ? WHERE run_id = ?",
            ("2000-01-01T00:00:00+00:00", child),
        )
        connection.commit()
        compares = _count_compares(resumed, monkeypatch)
        resumed.resume_run(child)
        assert compares == [child], "the resume did not compare again"
        record = resumed.get_run(child)
        reason = _assert_mismatch_failed(record)
        assert SOURCE in reason["error"], reason["error"]
        # The resume recorded its own segment; the reason sits on it.
        executions = record["executions"]
        assert executions[-1]["failed_by"] == reason
        assert sum("failed_by" in segment for segment in executions) == 1, executions
    finally:
        resumed.close()


# -- criterion 5: lease lost after the work is done ------------------------------------------


def test_a_mismatched_child_whose_lease_is_lost_after_its_work_is_done_is_failed(
    tmp_path: Path,
) -> None:
    service = _drifting(tmp_path)
    try:
        lost: list[str] = []

        def lose_lease(invocation: Any) -> None:
            run_id = str(invocation.run_id)
            if _is_child(run_id) and int(invocation.phase) == 1:
                service._leases[run_id].lost.set()
                lost.append(run_id)

        executors.HOOKS["make_report"] = lose_lease
        child, _replay = _full(service)
        assert lost == [child]
        reason = _assert_mismatch_failed(service.get_run(child))
        assert SOURCE in reason["error"], reason["error"]
    finally:
        service.close()


# -- criterion 6: a repeated request runs under the next retry id ---------------------------


def test_a_repeated_request_after_a_mismatch_runs_and_compares_the_next_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _drifting(tmp_path)
    try:
        first, _replay = _full(service)
        before = service.get_run(first)
        _assert_mismatch_failed(before)
        compares = _count_compares(service, monkeypatch)
        again = service.replay_run(SOURCE, mode=ReplayMode.FULL)
        retry = str(again["run_id"])
        assert retry == f"{first}-retry2", retry
        assert compares == [retry], compares
        record = service.get_run(retry)
        assert service.persistence.event_marker(retry)[0] > 0, "the retry never executed"
        assert again["lineage"]["replay_result"] == record["replay_result"]
        _assert_mismatch_failed(record)
        assert service.get_run(first) == before
    finally:
        service.close()


# -- criterion 7: replay_run returns -----------------------------------------------------------


def test_replay_run_returns_the_failed_child_and_its_result(tmp_path: Path) -> None:
    service = _drifting(tmp_path)
    try:
        replay = service.replay_run(SOURCE, mode=ReplayMode.FULL)
        child = str(replay["run_id"])
        assert _is_child(child), child
        record = service.get_run(child)
        _assert_mismatch_failed(record)
        assert replay["lineage"]["replay_result"] == record["replay_result"]
        assert replay["source_run_id"] == SOURCE
        assert replay["mode"] == "full"
    finally:
        service.close()


# -- criterion 8: not_comparable is never failed --------------------------------------------------


def _unsupplied(tmp_path: Path, mp: pytest.MonkeyPatch) -> tuple[GenesisService, str]:
    service, build = _service(tmp_path, input_fn="drift_state", marked=True)
    _run(service, build, overrides={"mark": lambda _invocation: {"marks": 1}})
    return service, SOURCE


def _source_not_completed(tmp_path: Path, mp: pytest.MonkeyPatch) -> tuple[GenesisService, str]:
    service, build = _service(tmp_path, input_fn="drift_state")

    def pause_source(invocation: Any) -> None:
        if invocation.run_id == SOURCE and int(invocation.phase) == 0:
            run = service.get_run(SOURCE)
            service.transition_run(SOURCE, "paused", run["version"])

    executors.HOOKS["make_report"] = pause_source
    _run(service, build, expected="paused")
    executors.HOOKS.clear()
    return service, SOURCE


def _source_state_missing(tmp_path: Path, mp: pytest.MonkeyPatch) -> tuple[GenesisService, str]:
    service = _drifting(tmp_path)
    original = service.persistence.latest_state
    armed = _armed()

    def latest_state(run_id: str, *args: Any, **kwargs: Any) -> Any:
        if armed["on"] and run_id == SOURCE:
            return None
        return original(run_id, *args, **kwargs)

    mp.setattr(service.persistence, "latest_state", latest_state)
    return service, SOURCE


def _armed() -> dict[str, bool]:
    """Set in the child's last turn: later reads are the comparison's."""
    armed = {"on": False}

    def arm(invocation: Any) -> None:
        if _is_child(str(invocation.run_id)) and int(invocation.phase) == 1:
            armed["on"] = True

    executors.HOOKS["make_report"] = arm
    return armed


def _surface_unreadable(tmp_path: Path, mp: pytest.MonkeyPatch) -> tuple[GenesisService, str]:
    """The state differs and is recorded; then the child's outcomes cannot be read."""
    service = _drifting(tmp_path)
    original = service.evaluate_outcomes
    armed = _armed()

    def evaluate_outcomes(run_id: str, *args: Any, **kwargs: Any) -> Any:
        if armed["on"] and _is_child(str(run_id)) and kwargs.get("datasets_out") is None:
            raise RuntimeError("injected outcomes read failure")
        return original(run_id, *args, **kwargs)

    mp.setattr(service, "evaluate_outcomes", evaluate_outcomes)
    return service, SOURCE


def _source_changed(tmp_path: Path, mp: pytest.MonkeyPatch) -> tuple[GenesisService, str]:
    service = _drifting(tmp_path)
    original = service.persistence.event_marker
    armed = _armed()
    reads = {"n": 0}

    def marker(run_id: str) -> tuple[int, int]:
        count, rowid = original(run_id)
        if armed["on"] and run_id == SOURCE:
            reads["n"] += 1
            return count + reads["n"], rowid + reads["n"]
        return count, rowid

    mp.setattr(service.persistence, "event_marker", marker)
    return service, SOURCE


NOT_COMPARABLE: dict[str, Callable[[Path, pytest.MonkeyPatch], tuple[GenesisService, str]]] = {
    "unsupplied_processes": _unsupplied,
    "source_not_completed": _source_not_completed,
    "source_state_missing": _source_state_missing,
    "surface_unreadable": _surface_unreadable,
    "source_changed": _source_changed,
}


@pytest.mark.parametrize("reason", sorted(NOT_COMPARABLE))
def test_a_not_comparable_child_is_completed_without_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """Every source here drifts, so each child would differ were it compared."""
    service, source = NOT_COMPARABLE[reason](tmp_path, monkeypatch)
    try:
        child, replay = _full(service, source)
        record = service.get_run(child)
        result = record["replay_result"]
        assert result["status"] == "not_comparable", result
        assert result["reason"] == reason, result
        assert replay["lineage"]["replay_result"] == result
        _assert_no_failure(record)
    finally:
        service.close()


def test_a_not_comparable_child_with_partial_differences_is_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``surface_unreadable`` after the state was compared and found to differ."""
    service, source = _surface_unreadable(tmp_path, monkeypatch)
    try:
        child, _replay = _full(service, source)
        record = service.get_run(child)
        result = record["replay_result"]
        assert result["status"] == "not_comparable", result
        assert any(entry["surface"] == "state" for entry in result.get("differences") or []), result
        _assert_no_failure(record)
    finally:
        service.close()


# -- criterion 9: matched completes -----------------------------------------------------------


def test_a_matched_child_completes_and_a_repeat_returns_it_without_comparing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    try:
        compares = _count_compares(service, monkeypatch)
        child, first = _full(service)
        record = service.get_run(child)
        assert record["replay_result"]["status"] == "matched", record["replay_result"]
        _assert_no_failure(record)
        assert compares == [child]
        again = service.replay_run(SOURCE, mode=ReplayMode.FULL)
        assert again["run_id"] == child
        assert again["lineage"]["replay_result"] == record["replay_result"]
        assert compares == [child], "the repeated request compared again"
        assert service.get_run(child) == record
    finally:
        service.close()


# -- criterion 10: the source is untouched --------------------------------------------------------


def _source_snapshot(service: GenesisService) -> tuple[Any, ...]:
    record = service.get_run(SOURCE)
    return (
        record["status"],
        record["version"],
        json.dumps(record.get("executions"), sort_keys=True, default=str),
        json.dumps(record, sort_keys=True, default=str),
        service.persistence.event_marker(SOURCE),
        service.persistence.latest_state(SOURCE),
        sorted(
            json.dumps(row, sort_keys=True, default=str)
            for row in service.artifacts_for_run(SOURCE)
        ),
    )


def test_the_source_is_untouched_when_its_mismatched_child_fails(tmp_path: Path) -> None:
    service = _drifting(tmp_path)
    try:
        before = _source_snapshot(service)
        child, _replay = _full(service)
        _assert_mismatch_failed(service.get_run(child))
        assert _source_snapshot(service) == before
    finally:
        service.close()


# -- criterion 11: the child's evidence remains ----------------------------------------------------


def _evidence(service: GenesisService, run_id: str) -> dict[str, Any]:
    tables, dictionary = service.run_datasets(run_id)
    return {
        "marker": service.persistence.event_marker(run_id),
        "events": json.dumps(service.persistence.list_events(run_id), sort_keys=True, default=str),
        "artifacts": sorted(
            json.dumps(row, sort_keys=True, default=str)
            for row in service.artifacts_for_run(run_id)
        ),
        "state": service.persistence.latest_state(run_id),
        "tables": json.dumps(tables, sort_keys=True, default=str),
        "dictionary": json.dumps(dictionary, sort_keys=True, default=str),
    }


def test_the_failed_childs_evidence_equals_its_completed_view_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The completed view is read inside the comparison, after its reads.

    ``rounds`` is an ``each_completed_round`` dataset, so a failed child that
    loses its final round no longer equals the view it was compared on.
    """
    service = _drifting(tmp_path)
    workspace = service.workspace
    try:
        seen: dict[str, Any] = {}
        _after_compare(
            service, monkeypatch, lambda child, _s, _r: seen.update(view=_evidence(service, child))
        )
        child, _replay = _full(service)
        _assert_mismatch_failed(service.get_run(child))
        view = seen["view"]
        assert len(json.loads(view["tables"])["rounds"]) == 2, view["tables"]
        assert _evidence(service, child) == view
    finally:
        service.close()
    reopened = GenesisService(workspace)
    try:
        _assert_mismatch_failed(reopened.get_run(child))
        assert _evidence(reopened, child) == view
        reopened.export_run(child, "exports/failed-child", mode=ExportMode.REPRODUCIBILITY)
        bundle = workspace / "exports" / "failed-child"
        assert bundle.is_dir() and any(bundle.iterdir()), "the export wrote nothing"
    finally:
        reopened.close()


# -- criterion 12: other runs are untouched -----------------------------------------------


def test_an_ordinary_run_settles_completed_with_no_replay_result(tmp_path: Path) -> None:
    service = _drifting(tmp_path)
    try:
        _run(service, str(service.get_run(SOURCE)["build"]), "plain-run")
        record = service.get_run("plain-run")
        assert "replay_result" not in record
        _assert_no_failure(record)
    finally:
        service.close()


def test_a_partial_replay_of_a_drifting_source_completes_with_no_replay_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _drifting(tmp_path)
    try:
        compares = _count_compares(service, monkeypatch)
        preview = service.replay_preview(SOURCE, mode=ReplayMode.PARTIAL, boundary="phase:1")
        replay = service.replay_run(
            SOURCE,
            mode=ReplayMode.PARTIAL,
            boundary="phase:1",
            preview_token=preview["preview_token"],
        )
        record = service.get_run(str(replay["run_id"]))
        assert "replay_result" not in record
        assert "replay_result" not in replay["lineage"]
        _assert_no_failure(record)
        assert compares == []
    finally:
        service.close()


def test_an_artifact_replay_of_a_drifting_source_carries_no_replay_result(tmp_path: Path) -> None:
    service = _drifting(tmp_path)
    try:
        before = {str(run["id"]) for run in service.list_runs()}
        artifact_id = f"report-{SOURCE}-make-report-0-attempt-1"
        replay = service.replay_run(SOURCE, mode=ReplayMode.ARTIFACT, artifact_ids=(artifact_id,))
        assert "replay_result" not in replay
        assert "replay_result" not in replay["lineage"]
        assert {str(run["id"]) for run in service.list_runs()} == before
    finally:
        service.close()


def test_a_branch_replay_completes_with_no_replay_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_marked_executor_needs_override import (
        _BRANCH,
        RUN,
        _completed_source,
        _two_marked,
    )

    _workspace, service = _two_marked(tmp_path, branchable=True)
    try:
        _completed_source(service)
        compares = _count_compares(service, monkeypatch)
        preview = service.replay_preview(RUN, mode=ReplayMode.BRANCH, boundary="phase:1", **_BRANCH)
        replay = service.replay_run(
            RUN,
            mode=ReplayMode.BRANCH,
            boundary="phase:1",
            preview_token=preview["preview_token"],
            **_BRANCH,
        )
        record = service.get_run(str(replay["run_id"]))
        assert "replay_result" not in record
        assert "replay_result" not in replay["lineage"]
        _assert_no_failure(record)
        assert compares == []
    finally:
        service.close()


def _store_mismatched_completed(service: GenesisService, run_id: str) -> dict[str, Any]:
    """Rewrite a completed child as one recorded mismatched before this change."""
    connection = service.persistence.connection
    (payload,) = connection.execute(
        "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    record = json.loads(payload)
    assert record["status"] == "completed", record["status"]
    record["replay_result"] = {
        "status": "mismatched",
        "differences": [{"surface": "state", "source_state_version": 4, "child_state_version": 4}],
        "source_imported": False,
        "surfaces_compared": ["state", "outcomes", "datasets", "events"],
    }
    connection.execute(
        "UPDATE runs SET payload_json = ? WHERE run_id = ?",
        (json.dumps(record, sort_keys=True, separators=(",", ":")), run_id),
    )
    connection.commit()
    return service.get_run(run_id)


def test_a_child_recorded_completed_and_mismatched_before_this_change_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    try:
        child, _replay = _full(service)
        stored = _store_mismatched_completed(service, child)
        assert stored["status"] == "completed"
        assert stored["replay_result"]["status"] == "mismatched"
        compares = _count_compares(service, monkeypatch)
        again = service.replay_run(SOURCE, mode=ReplayMode.FULL)
        assert again["run_id"] == child
        assert again["lineage"]["replay_result"] == stored["replay_result"]
        assert compares == []
        service.export_run(child, "exports/legacy", mode=ExportMode.REPRODUCIBILITY)
        assert service.get_run(child) == stored
    finally:
        service.close()
