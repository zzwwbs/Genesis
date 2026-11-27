"""A cell its event cap stopped is not a result (Issue #3, plan decision d6).

Found by the 2026-11-21 review of 4622d76: when a run stops on ``max_events``
it is still moved to ``completed`` with ``stopped_by`` recorded on an execution,
and a protocol's cross-run aggregates read it as a finished cell. Its numbers
count what it managed before the cap, so they could read as a treatment effect.

These sit beside ``test_a_cell_that_failed_is_not_averaged_as_if_it_finished``
in ``tests/test_results_say_what_the_run_did.py`` and use the same ``_service``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from genesis.service import GenesisService
from tests.test_run_interruption import _service

# A cell its event cap stopped (2026-11-21 review of 4622d76, plan decision d6):
# the run is moved to completed, but its numbers count what it managed before
# the cap, not what the study would have produced.
CELLS = ("run-policy-strict-1", "run-policy-lenient-1")


def _tick(_invocation: Any) -> dict[str, Any]:
    return {}


def _counted(aggregates: list[dict[str, Any]], condition_id: str) -> list[dict[str, Any]]:
    """The aggregate entries of one condition that carry at least one run."""
    return [
        entry
        for entry in aggregates
        if entry["group"].get("condition_id") == condition_id and entry["runs"] > 0
    ]


def _counter_count(aggregates: list[dict[str, Any]], condition_id: str) -> dict[str, Any]:
    (entry,) = [e for e in _counted(aggregates, condition_id) if e["field"] == "counter_count"]
    return entry


def _mark_capped(service: GenesisService, run_id: str) -> None:
    """Record that one stored run was stopped by its event cap.

    A study with no model profiles keeps no execution segment of its own, so one
    is recorded first, as the service does when it writes ``stopped_by``.
    """
    service.persistence.record_run_execution(run_id, {"model_concurrency": {}})
    service.persistence.update_latest_run_execution(run_id, {"stopped_by": "max_events"})


def test_a_cell_stopped_by_its_event_cap_adds_nothing_to_aggregates(tmp_path: Path) -> None:
    service = _service(tmp_path, end=4)
    try:
        result = service.execute_protocol("run", executor_overrides={"tick": _tick}, max_events=2)
        assert _counted(result["aggregates"], "policy-strict") == []
        assert _counted(result["aggregates"], "policy-lenient") == []
        assert result["aggregates"] == []
    finally:
        service.close()


def test_a_capped_cell_is_listed_under_capped_runs(tmp_path: Path) -> None:
    service = _service(tmp_path, end=4)
    try:
        result = service.execute_protocol("run", executor_overrides={"tick": _tick}, max_events=2)
        expected = {cell: ["max_events"] for cell in CELLS}
        assert result["capped_runs"] == expected
        assert result["failed_runs"] == []
        assert result["paused_runs"] == {}
        stored = service.get_run("run")["outcomes"][-1]
        assert stored["capped_runs"] == expected
    finally:
        service.close()


def test_every_cell_capped_still_reads_completed(tmp_path: Path) -> None:
    service = _service(tmp_path, end=4)
    try:
        result = service.execute_protocol("run", executor_overrides={"tick": _tick}, max_events=2)
        assert result["status"] == "completed"
    finally:
        service.close()


def test_an_uncapped_protocol_is_aggregated_as_before(tmp_path: Path) -> None:
    service = _service(tmp_path, end=4)
    try:
        result = service.execute_protocol("run", executor_overrides={"tick": _tick})
        for condition in ("policy-strict", "policy-lenient"):
            entry = _counter_count(result["aggregates"], condition)
            assert entry["runs"] == 1
            assert entry["mean"] == 4.0
        assert result["capped_runs"] == {}
        assert result["status"] == "completed"
    finally:
        service.close()


def test_aggregates_skip_a_marked_run_and_keep_an_unmarked_one(tmp_path: Path) -> None:
    service = _service(tmp_path, end=4)
    try:
        service.execute_protocol("run", executor_overrides={"tick": _tick})
        assert all(service.get_run(cell)["status"] == "completed" for cell in CELLS)
        _mark_capped(service, "run-policy-strict-1")
        aggregates = service._cross_run_aggregates(list(CELLS))
        assert _counted(aggregates, "policy-strict") == []
        lenient = _counter_count(aggregates, "policy-lenient")
        assert lenient["runs"] == 1
        assert lenient["mean"] == 4.0
    finally:
        service.close()


def test_a_cap_on_an_earlier_execution_still_keeps_the_run_out(tmp_path: Path) -> None:
    service = _service(tmp_path, end=4)
    try:
        service.execute_protocol("run", executor_overrides={"tick": _tick})
        _mark_capped(service, "run-policy-strict-1")
        # A later segment with no stop of its own: the cap is on the earlier one.
        service.persistence.record_run_execution("run-policy-strict-1", {"model_concurrency": {}})
        executions = service.get_run("run-policy-strict-1")["executions"]
        assert len(executions) == 2 and executions[0]["stopped_by"] == "max_events"
        assert "stopped_by" not in executions[-1]

        aggregates = service._cross_run_aggregates(list(CELLS))
        assert _counted(aggregates, "policy-strict") == []
        assert _counter_count(aggregates, "policy-lenient")["mean"] == 4.0

        # The protocol's summary over the same stored runs says the same.
        result = service.execute_protocol("run", executor_overrides={"tick": _tick})
        assert result["capped_runs"] == {"run-policy-strict-1": ["max_events"]}
        assert _counted(result["aggregates"], "policy-strict") == []
        assert _counter_count(result["aggregates"], "policy-lenient")["mean"] == 4.0
    finally:
        service.close()
