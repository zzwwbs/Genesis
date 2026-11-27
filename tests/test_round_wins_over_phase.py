"""A state field named ``phase`` never hides the round a snapshot belongs to.

A state dataset's ``phase`` column says which round each row is. A study whose
state stores its own field called ``phase`` (a lifecycle stage such as
"draft") had that value written into the column instead, so a per-round table
could no longer say which round a row was. The round now wins the column, and
the stored value is kept beside it as ``state_phase``.
"""

from __future__ import annotations

from typing import Any

from genesis.outcome_plan import materialize_datasets

STATE = [
    {"state_version": 1, "_round": 1, "score": 4, "phase": "draft"},
    {"state_version": 2, "_round": 2, "score": 5, "phase": "review"},
    {"state_version": 3, "_round": 3, "score": 6},
]


def _rows(source: dict[str, Any]) -> list[dict[str, Any]]:
    tables = materialize_datasets({"datasets": [{"id": "d", "source": source}]}, {"state": STATE})
    return list(tables["d"])


def test_each_round_keeps_its_round_and_its_stored_phase() -> None:
    rows = _rows({"kind": "state", "snapshot": "each_completed_round"})
    assert [(row["phase"], row.get("state_phase")) for row in rows] == [
        (1, "draft"),
        (2, "review"),
        (3, None),
    ]


def test_a_named_phase_field_is_its_own_column() -> None:
    rows = _rows({"kind": "state", "state": "phase", "snapshot": "each_completed_round"})
    assert [(row["phase"], row["state_phase"]) for row in rows] == [
        (1, "draft"),
        (2, "review"),
        (3, None),
    ]
    [final] = _rows({"kind": "state", "state": "phase", "snapshot": "final"})
    assert final["phase"] == 3 and final["state_phase"] is None


def test_a_snapshot_without_a_round_keeps_its_stored_phase() -> None:
    tables = materialize_datasets(
        {"datasets": [{"id": "d", "source": {"kind": "state", "snapshot": "final"}}]},
        {"state": [{"state_version": 1, "phase": "draft"}]},
    )
    assert tables["d"][0]["phase"] == "draft"


def test_a_stored_state_phase_is_not_overwritten() -> None:
    tables = materialize_datasets(
        {"datasets": [{"id": "d", "source": {"kind": "state", "snapshot": "final"}}]},
        {"state": [{"state_version": 1, "_round": 2, "phase": "draft", "state_phase": "x"}]},
    )
    [row] = tables["d"]
    assert (row["phase"], row["state_phase"], row["from_state_phase"]) == (2, "x", "draft")
