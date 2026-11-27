"""An export, an aggregate and a manifest must describe the run that happened.

Found by the 2026-11-20 review, each reproduced before these tests were written:

* a Parquet file took its columns from its first row, so a second outcome's
  values were dropped while the CSV beside it kept them;
* a protocol's cross-run aggregates included cells that failed part-way, so a
  crash read as a treatment effect;
* a count with no field counted a ``value`` column a dataset does not have, and
  an outcome filter written in the dataset ``where`` grammar matched nothing --
  both returned 0 without a word;
* the run manifest recorded the profile named after the model id, not the one
  ``endpoint_ref`` made the run call;
* an imported run was recorded ``completed`` whatever it had been.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from genesis.analysis import AnalysisExporter
from genesis.service import GenesisService
from tests.test_dataset_export import STUDY
from tests.test_endpoint_binding import _profile
from tests.test_endpoint_binding import _service as _endpoint_service
from tests.test_run_interruption import _service

OUTCOME_ROWS = [
    {"outcome_id": "a", "score_mean": 2.5, "score_missing": 0},
    {"outcome_id": "b", "clicks_sum": 7, "clicks_missing": 1},
]


def test_a_parquet_file_keeps_columns_its_first_row_lacks(tmp_path: Path) -> None:
    AnalysisExporter.rows_to_parquet(OUTCOME_ROWS, tmp_path / "outcomes.parquet")
    table = pq.read_table(tmp_path / "outcomes.parquet")
    assert set(table.column_names) == {
        "outcome_id",
        "score_mean",
        "score_missing",
        "clicks_sum",
        "clicks_missing",
    }
    assert table.to_pylist()[1]["clicks_sum"] == 7


def test_a_bundle_s_parquet_and_csv_carry_the_same_columns(tmp_path: Path) -> None:
    AnalysisExporter().export_bundle(OUTCOME_ROWS, tmp_path / "bundle")
    header = (tmp_path / "bundle" / "outcomes.csv").read_text().splitlines()[0].split(",")
    assert set(pq.read_table(tmp_path / "bundle" / "outcomes.parquet").column_names) == set(header)


def test_a_cell_that_failed_is_not_averaged_as_if_it_finished(tmp_path: Path) -> None:
    service = _service(tmp_path, end=4)

    def fail_strict(invocation: Any) -> dict[str, Any]:
        if invocation.phase == 3 and invocation.condition.get("id") == "policy-strict":
            raise ValueError("a bug in study code")
        return {}

    try:
        result = service.execute_protocol("run", executor_overrides={"tick": fail_strict})
        assert result["failed_runs"] == ["run-policy-strict-1"]
        by_condition = {a["group"]["condition_id"]: a for a in result["aggregates"]}
        assert by_condition["policy-lenient"]["mean"] == 4.0
        # The strict cell stopped after two rounds; its 2 is not a result.
        strict = by_condition.get("policy-strict")
        assert strict is None or strict["runs"] == 0
    finally:
        service.close()


def _evaluated(tmp_path: Path, outcomes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    service = GenesisService(tmp_path)
    try:
        draft = service.create_specification({**STUDY, "outcomes": outcomes})
        service.approve_specification("tables", draft["version"], "researcher")
        build = service.compile_study(None, "builds/t", specification_id="tables")["path"]
        service.create_run({"id": "run", "study_id": "tables", "build": build})
        service.execute_run("run", executor_overrides={"tick": lambda _inv: {}})
        return {row["outcome_id"]: row for row in service.evaluate_outcomes("run")}
    finally:
        service.close()


def test_a_count_with_no_field_counts_the_dataset_s_rows(tmp_path: Path) -> None:
    rows = _evaluated(
        tmp_path, [{"id": "rows", "source": "rounds", "aggregation": {"op": "count"}}]
    )
    counts = [value for key, value in rows["rows"].items() if key.endswith("_count")]
    assert counts == [3]


def test_a_filter_in_the_where_grammar_is_honoured_or_refused(tmp_path: Path) -> None:
    """Either reading is defensible; matching nothing in silence is not."""
    outcome = {
        "id": "kept",
        "source": "rounds",
        "filters": [{"field": "counter", "op": "gte", "value": 0}],
        "aggregation": {"op": "count", "field": "counter"},
    }
    try:
        rows = _evaluated(tmp_path, [outcome])
    except ValueError as refused:
        assert "OUTCOME_FILTER" in str(refused)
        return
    assert rows["kept"]["counter_count"] == 3


def test_the_manifest_records_the_profile_the_run_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _endpoint_service(
        tmp_path,
        monkeypatch,
        endpoint_ref="named",
        package_parameters={},
        profiles=[
            _profile("mp", "https://by-model-id.test", parameters={"temperature": 0.9}),
            _profile("named", "https://named.test"),
        ],
    )
    try:
        assert service.execute_run("r")["status"] == "completed"
        recorded = service.get_run("r")["manifest"]["resolved_profiles"]["mp"]
        called = service.get_model_profile("named")
        assert recorded["endpoint_hash"] == service._profile_identity(called)
        assert recorded["parameters"] == dict(called.get("parameters", {}))
    finally:
        service.close()


def test_an_imported_run_keeps_the_status_it_was_exported_with(tmp_path: Path) -> None:
    source = _service(tmp_path / "source", end=3)

    def fail_in_round_two(invocation: Any) -> dict[str, Any]:
        if invocation.phase == 2:
            raise ValueError("a bug in study code")
        return {}

    target = GenesisService(tmp_path / "target")
    try:
        with pytest.raises(ValueError, match="a bug in study code"):
            source.execute_run("run", executor_overrides={"tick": fail_in_round_two})
        assert source.get_run("run")["status"] == "failed"
        source.export_run("run", "exports/bundle")
        shutil.copytree(source.workspace / "exports/bundle", target.workspace / "imports/bundle")
        imported = target.import_run("imports/bundle")
        assert target.get_run(imported["run_id"])["status"] == "failed"
    finally:
        source.close()
        target.close()
