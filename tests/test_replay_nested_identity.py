"""Run identity nested in engine dataset-row fields is reduced, study data is not (#337).

A faithful full replay of ``large-chain-package`` recorded ``mismatched`` on four
dataset tables at 7ff2934. The row diff made for Issue #337 found only these
differences between the source's and the child's rows:

- ``input_refs``: a JSON list of artifact ids, each ``<catalog>-<run>-...``;
- ``exposures``: a JSON list of objects whose ``source_artifact_id`` is such an id;
- ``context_hash``: a hash over a context that differs only in the run id;
- ``size`` on the engine's attempt-artifact rows (no ``declared_artifact_id``),
  where the source carries its provider-call record and the child does not;
- the dataset dictionary's ``columns.experiment_id`` entry, whose
  ``observed_types`` is ``["str"]`` in the source and ``[]`` in the child.

The researcher decided (d127, and the 2026-12-12 decision on the last two) that
each is left out or reduced on the engine's own field only. A field of the same
name that a dataset's ``fields`` step or an outcome's declared output defines is
study data and is still compared exactly, in the rows and in the dictionary.

The ids below use the engine's real shapes: the child's run id is the source's
followed by ``-replay-<hash>``, as a full replay names it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from genesis.service import GenesisService

SRC = "t-cell-1"
CHILD = "t-cell-1-replay-b0bb2cb898a8"
OTHER = "t-cell-2"
CATALOG = ("article", "user-action", "detection")
DATASET = "engagement"


def _plan(*fields: str) -> dict[str, Any]:
    return {"datasets": [{"id": DATASET, "fields": [{"name": name} for name in fields]}]}


def _refs(*ids: str) -> str:
    """A list the dataset stores as JSON text, as ``_parquet_safe`` does."""
    return json.dumps(list(ids))


def _exposures(*sources: str, recipients: tuple[str, ...] = ("u1",)) -> str:
    return json.dumps(
        [
            {
                "artifact_type": "user-action",
                "phase": 0,
                "policy_id": "user-act-context",
                "recipient_ids": list(recipients),
                "source_artifact_id": source,
            }
            for source in sources
        ]
    )


def _event_row(run_id: str, **values: Any) -> dict[str, Any]:
    """An events-sourced dataset row, the shape of large-chain's ``analytics``."""
    row: dict[str, Any] = {
        "run_id": run_id,
        "event_id": f"{run_id}-user-act-u1-0-attempt-1",
        "invocation_id": f"{run_id}-user-act-u1-0",
        "parent_events": _refs(f"{run_id}-user-interpret-u1-0-attempt-1"),
        "input_refs": _refs(f"user-action-{run_id}-user-interpret-u1-0-attempt-1"),
        "exposures": _exposures(f"user-action-{run_id}-user-interpret-u1-0-attempt-1"),
        "context_hash": f"hash-of-{run_id}",
        "phase": 0,
        "clicked": 1,
    }
    row.update(values)
    return row


def _attempt_row(run_id: str, **values: Any) -> dict[str, Any]:
    """An engine attempt-artifact row: no ``declared_artifact_id``."""
    row: dict[str, Any] = {
        "run_id": run_id,
        "artifact_id": f"{run_id}-evaluate-clickbait-w1-0-attempt-1",
        "invocation_id": f"{run_id}-evaluate-clickbait-w1-0",
        "producer_event": f"{run_id}-evaluate-clickbait-w1-0-attempt-1",
        "outputs": '{"clickbait_score": 3}',
        "content_hash": "same-content",
        "size": 1004 if run_id == SRC else 473,
    }
    row.update(values)
    return row


def _dictionary(experiment_types: list[str], **columns: Any) -> dict[str, Any]:
    entry_columns: dict[str, Any] = {
        "clicked": {"observed_types": ["int"]},
        "experiment_id": {
            "observed_types": experiment_types,
            "origin": "engine: the run and cell the row belongs to",
        },
    }
    entry_columns.update(columns)
    return {DATASET: {"rows": 1, "fields": [], "where": [], "columns": entry_columns}}


def _compare(
    source_rows: list[dict[str, Any]],
    child_rows: list[dict[str, Any]],
    *,
    plan: dict[str, Any] | None = None,
    source_dictionary: dict[str, Any] | None = None,
    child_dictionary: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return GenesisService._compare_replay_datasets(
        plan if plan is not None else _plan(),
        ({DATASET: source_rows}, source_dictionary or {}),
        ({DATASET: child_rows}, child_dictionary or {}),
        SRC,
        CHILD,
        CATALOG,
    )


MISMATCH = [{"surface": "datasets", "dataset_id": DATASET}]


# -- criterion 2: identity lists nested in engine fields are reduced -------------


def test_input_refs_differing_only_in_run_identity_compare_equal() -> None:
    # Hold every other new field equal, so only input_refs decides.
    source = _event_row(SRC)
    child = _event_row(CHILD)
    for row in (source, child):
        row["exposures"] = _exposures("shared-source")
        row["context_hash"] = "same"
    source["input_refs"] = _refs(
        f"article-{SRC}-create-article-w1-0-attempt-1",
        f"{SRC}-user-interpret-u1-0-attempt-1",
    )
    child["input_refs"] = _refs(
        f"article-{CHILD}-create-article-w1-0-attempt-1",
        f"{CHILD}-user-interpret-u1-0-attempt-1",
    )
    differences = _compare([source], [child])
    assert differences == [], differences


def test_exposures_differing_only_in_source_artifact_identity_compare_equal() -> None:
    source = _event_row(SRC)
    child = _event_row(CHILD)
    for row in (source, child):
        row["input_refs"] = _refs("shared-ref")
        row["context_hash"] = "same"
    source["exposures"] = _exposures(
        f"user-action-{SRC}-user-interpret-u1-0-attempt-1",
        f"article-{SRC}-create-article-w1-0-attempt-1",
    )
    child["exposures"] = _exposures(
        f"user-action-{CHILD}-user-interpret-u1-0-attempt-1",
        f"article-{CHILD}-create-article-w1-0-attempt-1",
    )
    differences = _compare([source], [child])
    assert differences == [], differences


# -- criterion 3: the engine's context_hash is left out ----------------------------


def test_rows_differing_only_in_engine_context_hash_compare_equal() -> None:
    source = _event_row(SRC)
    child = _event_row(CHILD)
    for row in (source, child):
        row["input_refs"] = _refs("shared-ref")
        row["exposures"] = _exposures("shared-source")
    source["context_hash"] = "6d940ef3d99e79d6"
    child["context_hash"] = "2fcea539e4a81d64"
    differences = _compare([source], [child])
    assert differences == [], differences


# -- criterion 4: the engine's size is left out on every row ----------------------


def test_attempt_artifact_rows_differing_only_in_engine_size_compare_equal() -> None:
    source = _attempt_row(SRC, size=1004)
    child = _attempt_row(CHILD, size=473)
    assert "declared_artifact_id" not in source
    differences = _compare([source], [child])
    assert differences == [], differences


# -- the dictionary's engine experiment_id column entry is left out ---------------


def test_dictionaries_differing_only_in_engine_experiment_id_column_compare_equal() -> None:
    row_source = _attempt_row(SRC, size=1)
    row_child = _attempt_row(CHILD, size=1)
    differences = _compare(
        [row_source],
        [row_child],
        source_dictionary=_dictionary(["str"]),
        child_dictionary=_dictionary([]),
    )
    assert differences == [], differences


# -- criteria 2-4 and 7 together: a row shaped as large-chain's ------------------


def test_a_large_chain_shaped_row_and_dictionary_compare_equal() -> None:
    """Every difference the row diff found, at once, on both row kinds."""
    differences = _compare(
        [_event_row(SRC, experiment_id="t"), _attempt_row(SRC, experiment_id="t")],
        [_event_row(CHILD, experiment_id=None), _attempt_row(CHILD, experiment_id=None)],
        source_dictionary=_dictionary(["str"]),
        child_dictionary=_dictionary([]),
    )
    assert differences == [], differences


# -- criterion 5: a declared study field of an excluded name is still compared ----

# Values that the engine-field handling would make equal, so only the study-field
# guard can keep them apart.
_STUDY_PAIRS: dict[str, tuple[Any, Any]] = {
    "input_refs": (
        _refs(f"article-{SRC}-create-article-w1-0-attempt-1"),
        _refs(f"article-{CHILD}-create-article-w1-0-attempt-1"),
    ),
    "exposures": (
        _exposures(f"user-action-{SRC}-x-attempt-1"),
        _exposures(f"user-action-{CHILD}-x-attempt-1"),
    ),
    "context_hash": ("study-hash-a", "study-hash-b"),
    "size": (3, 99),
}


@pytest.mark.parametrize("field", sorted(_STUDY_PAIRS))
def test_a_declared_dataset_field_named_like_a_new_exclusion_is_compared(field: str) -> None:
    source_value, child_value = _STUDY_PAIRS[field]
    source = {**_attempt_row(SRC, size=7), field: source_value}
    child = {**_attempt_row(CHILD, size=7), field: child_value}
    differences = _compare([source], [child], plan=_plan(field))
    assert differences == MISMATCH, differences


@pytest.mark.parametrize("field", sorted(_STUDY_PAIRS))
def test_a_declared_dataset_field_named_like_a_new_exclusion_matches_when_equal(
    field: str,
) -> None:
    source_value, _child_value = _STUDY_PAIRS[field]
    source = {**_attempt_row(SRC, size=7), field: source_value}
    child = {**_attempt_row(CHILD, size=7), field: source_value}
    differences = _compare([source], [child], plan=_plan(field))
    assert differences == [], differences


@pytest.mark.parametrize("field", sorted(_STUDY_PAIRS))
def test_a_declared_outcome_field_named_like_a_new_exclusion_is_compared(field: str) -> None:
    source_value, child_value = _STUDY_PAIRS[field]
    plan = {"outcomes": [{"id": "reach", "output_schema": "reach"}]}
    schemas = {"reach": {"type": "object", "properties": {field: {}}}}
    source = {"outcome_id": "reach", "run_id": SRC, field: source_value}
    child = {"outcome_id": "reach", "run_id": CHILD, field: child_value}
    differences = GenesisService._compare_replay_outcomes(
        plan, schemas, [source], [child], SRC, CHILD, CATALOG
    )
    assert differences == [{"surface": "outcomes", "outcome_id": "reach"}], differences


def test_a_declared_experiment_id_field_keeps_its_dictionary_entry_compared() -> None:
    """The dataset defines ``experiment_id`` itself, so its column is study data."""
    differences = _compare(
        [_attempt_row(SRC, size=1, experiment_id="e")],
        [_attempt_row(CHILD, size=1, experiment_id="e")],
        plan=_plan("experiment_id"),
        source_dictionary=_dictionary(["str"]),
        child_dictionary=_dictionary([]),
    )
    assert differences == MISMATCH, differences


def test_another_dictionary_column_still_differs() -> None:
    differences = _compare(
        [_attempt_row(SRC, size=1)],
        [_attempt_row(CHILD, size=1)],
        source_dictionary=_dictionary(["str"], clicked={"observed_types": ["int"]}),
        child_dictionary=_dictionary([], clicked={"observed_types": ["float"]}),
    )
    assert differences == MISMATCH, differences


def test_a_dictionary_row_count_still_differs() -> None:
    source_dictionary = _dictionary(["str"])
    child_dictionary = _dictionary([])
    child_dictionary[DATASET]["rows"] = 2
    differences = _compare(
        [_attempt_row(SRC, size=1)],
        [_attempt_row(CHILD, size=1)],
        source_dictionary=source_dictionary,
        child_dictionary=child_dictionary,
    )
    assert differences == MISMATCH, differences


@pytest.mark.parametrize(
    "change",
    [
        {"clicked": 0},
        {"phase": 1},
        {
            "exposures": _exposures(
                f"user-action-{CHILD}-user-interpret-u1-0-attempt-1", recipients=("u2",)
            )
        },
    ],
    ids=["study-value", "phase", "exposure-recipients"],
)
def test_a_study_value_beside_reduced_identity_still_differs(change: dict[str, Any]) -> None:
    source = _event_row(SRC)
    child = _event_row(CHILD, **change)
    differences = _compare([source], [child])
    assert differences == MISMATCH, differences


@pytest.mark.parametrize("field", ["outputs", "content_hash"])
def test_an_attempt_artifact_row_still_compares_outputs_and_content_hash(field: str) -> None:
    source = _attempt_row(SRC, size=7)
    child = {**_attempt_row(CHILD, size=7), field: "something else"}
    differences = _compare([source], [child])
    assert differences == MISMATCH, differences


# -- criterion 6: only the side's own identity is reduced ------------------------


def test_unrelated_ids_in_a_reduced_list_are_compared_as_they_are() -> None:
    source = _event_row(SRC, context_hash="same")
    child = _event_row(CHILD, context_hash="same")
    source["input_refs"] = _refs("external-ref", f"article-{SRC}-create-article-w1-0-attempt-1")
    child["input_refs"] = _refs("external-ref", f"article-{CHILD}-create-article-w1-0-attempt-1")
    for row in (source, child):
        row["exposures"] = _exposures("shared-source")
    assert _compare([source], [child]) == [], "own-run and unrelated ids must match"

    child["input_refs"] = _refs("other-ref", f"article-{CHILD}-create-article-w1-0-attempt-1")
    differences = _compare([source], [child])
    assert differences == MISMATCH, differences


@pytest.mark.parametrize("field", ["input_refs", "exposures"])
def test_a_list_element_naming_a_different_run_is_a_mismatch(field: str) -> None:
    make = _refs if field == "input_refs" else _exposures
    source = _event_row(SRC, context_hash="same")
    child = _event_row(CHILD, context_hash="same")
    source[field] = make(f"article-{SRC}-create-article-w1-0-attempt-1")
    child[field] = make(f"article-{OTHER}-create-article-w1-0-attempt-1")
    differences = _compare([source], [child])
    assert differences == MISMATCH, differences


@pytest.mark.parametrize("field", ["input_refs", "exposures"])
def test_a_source_element_naming_the_child_run_is_a_mismatch(field: str) -> None:
    make = _refs if field == "input_refs" else _exposures
    source = _event_row(SRC, context_hash="same")
    child = _event_row(CHILD, context_hash="same")
    source[field] = make(f"article-{CHILD}-create-article-w1-0-attempt-1")
    child[field] = make(f"article-{CHILD}-create-article-w1-0-attempt-1")
    differences = _compare([source], [child])
    assert differences == MISMATCH, differences
