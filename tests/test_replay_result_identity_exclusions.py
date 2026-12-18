"""Declared study fields win over the replay comparison's engine exclusions (#333).

Criterion 6 says a row field that a dataset's declared ``fields`` step or an
outcome's declared output names is study data and is compared exactly, even
when its name is also an engine exclusion (``size`` on a declared-artifact row,
or ``experiment_id``). ``_replay_mapped_row`` applied those exclusions before
the study-field guard, so a declared field with either name was not compared.
These cases pin the guard on dataset rows and on outcome rows, and keep the
engine exclusions working for fields no declaration names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService

SRC = "src"
CHILD = "child"
CATALOG = ("input", "report")


def _dataset_plan(*names: str) -> dict[str, Any]:
    return {"datasets": [{"id": "reports", "fields": [{"name": name} for name in names]}]}


def _outcome_plan(*names: str) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = {"outcomes": [{"id": "reports", "output_schema": "reports"}]}
    schemas = {
        "reports": {
            "type": "object",
            "properties": {name: {"type": "integer"} for name in names},
        }
    }
    return plan, schemas


def _artifact_row(run_id: str, **values: Any) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "artifact_id": f"report-{run_id}-attempt-1",
        "declared_artifact_id": "report",
        **values,
    }


def _compare_dataset_rows(
    plan: dict[str, Any],
    source_rows: list[dict[str, Any]],
    child_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return GenesisService._compare_replay_datasets(
        plan,
        ({"reports": source_rows}, {}),
        ({"reports": child_rows}, {}),
        SRC,
        CHILD,
        CATALOG,
    )


def _compare_outcome_rows(
    plan: dict[str, Any],
    schemas: dict[str, Any],
    source_rows: list[dict[str, Any]],
    child_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return GenesisService._compare_replay_outcomes(
        plan, schemas, source_rows, child_rows, SRC, CHILD, CATALOG
    )


@pytest.mark.parametrize(
    ("field", "source_value", "child_value"),
    [
        ("size", 3, 99),
        ("experiment_id", "source-exp", "child-exp"),
    ],
)
def test_a_declared_dataset_field_named_like_an_exclusion_is_compared(
    field: str, source_value: Any, child_value: Any
) -> None:
    """A dataset's ``fields`` step names ``size`` or ``experiment_id``."""
    plan = _dataset_plan(field)
    differences = _compare_dataset_rows(
        plan,
        [_artifact_row(SRC, **{field: source_value})],
        [_artifact_row(CHILD, **{field: child_value})],
    )
    assert differences == [{"surface": "datasets", "dataset_id": "reports"}], differences


@pytest.mark.parametrize("field", ["size", "experiment_id"])
def test_a_declared_dataset_field_named_like_an_exclusion_matches_when_equal(
    field: str,
) -> None:
    plan = _dataset_plan(field)
    differences = _compare_dataset_rows(
        plan,
        [_artifact_row(SRC, **{field: 7})],
        [_artifact_row(CHILD, **{field: 7})],
    )
    assert differences == [], differences


@pytest.mark.parametrize(
    ("field", "source_value", "child_value"),
    [
        ("size", 3, 99),
        ("experiment_id", "source-exp", "child-exp"),
    ],
)
def test_a_declared_outcome_field_named_like_an_exclusion_is_compared(
    field: str, source_value: Any, child_value: Any
) -> None:
    """An outcome's declared output names ``size`` or ``experiment_id``."""
    plan, schemas = _outcome_plan(field)
    source_row = _artifact_row(SRC, outcome_id="reports", **{field: source_value})
    child_row = _artifact_row(CHILD, outcome_id="reports", **{field: child_value})
    differences = _compare_outcome_rows(plan, schemas, [source_row], [child_row])
    assert differences == [{"surface": "outcomes", "outcome_id": "reports"}], differences


@pytest.mark.parametrize("field", ["size", "experiment_id"])
def test_a_declared_outcome_field_named_like_an_exclusion_matches_when_equal(
    field: str,
) -> None:
    plan, schemas = _outcome_plan(field)
    source_row = _artifact_row(SRC, outcome_id="reports", **{field: 7})
    child_row = _artifact_row(CHILD, outcome_id="reports", **{field: 7})
    differences = _compare_outcome_rows(plan, schemas, [source_row], [child_row])
    assert differences == [], differences


def test_engine_size_and_experiment_id_are_still_left_out_of_dataset_rows() -> None:
    """No declaration names them, so the engine exclusions still apply."""
    plan = _dataset_plan()
    differences = _compare_dataset_rows(
        plan,
        [_artifact_row(SRC, size=3, experiment_id="source-exp")],
        [_artifact_row(CHILD, size=99, experiment_id="child-exp")],
    )
    assert differences == [], differences


def test_engine_size_and_experiment_id_are_still_left_out_of_outcome_rows() -> None:
    plan, schemas = _outcome_plan()
    source_row = _artifact_row(SRC, outcome_id="reports", size=3, experiment_id="source-exp")
    child_row = _artifact_row(CHILD, outcome_id="reports", size=99, experiment_id="child-exp")
    differences = _compare_outcome_rows(plan, schemas, [source_row], [child_row])
    assert differences == [], differences


# -- an unreadable surface names the side that raised (review S1) ----------------


@pytest.mark.parametrize(("failing", "side"), [("child", "child"), ("src", "source")])
def test_a_failed_run_record_read_names_the_side_that_raised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
    side: str,
) -> None:
    service = GenesisService(tmp_path)
    try:

        def read(run_id: str) -> dict[str, Any]:
            if run_id == failing:
                raise RuntimeError("run record unavailable")
            return {"run_id": run_id}

        monkeypatch.setattr(service, "get_run", read)
        result = service._compare_replay_result("child", "src")
        assert result["reason"] == "surface_unreadable", result
        assert result["surface"] == "state", result
        assert result["side"] == side, result
        assert "run record unavailable" in result["error"], result
    finally:
        service.close()


def test_a_failed_event_marker_read_names_the_events_surface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = GenesisService(tmp_path)
    try:
        monkeypatch.setattr(
            service,
            "get_run",
            lambda run_id: {"run_id": run_id, "status": "completed", "version": 1},
        )

        def fail(_run_id: str) -> int:
            raise RuntimeError("event marker unavailable")

        monkeypatch.setattr(service.persistence, "event_marker", fail)
        result = service._compare_replay_result("child", "src")
        assert result["reason"] == "surface_unreadable", result
        assert result["surface"] == "events", result
        assert result["side"] == "source", result
        assert "event marker unavailable" in result["error"], result
    finally:
        service.close()
