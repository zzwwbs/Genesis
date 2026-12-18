"""A missing key pauses, protocol summaries keep conditions apart, bundles name their source.

- A provider key that disappears mid-run raised ``PROVIDER_CREDENTIAL``, which
  nothing classified as a pause, so the run failed and could not be resumed;
  and a run or protocol with no key at all started anyway, so a protocol created
  every cell before the first call found out.
- The protocol summary pooled every condition of an outcome into one mean, and
  averaged the ``*_missing`` counts as though they were measures.
- Every exported bundle claimed to be a replay of itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from genesis.provider_errors import provider_pause_reason
from genesis.replay import ReplayMode
from tests.test_release_qualification import GoldenProvider, _workspace_for
from tests.test_replay_execution import RaisingProvider, _source_run
from tests.test_run_interruption import _raising_at
from tests.test_run_interruption import _service as _tick_service

# The golden community study marks enact-response supplied_at_run_time, so a run
# of it supplies that process (issue #293). This executor returns what the
# build's inert executor returned, so the run under test is unchanged.
ENACT_SUPPLIED = {"enact-response": lambda _invocation: {}}

MISSING_KEY = (
    "PROVIDER_CREDENTIAL: credential unavailable; set GENESIS_GOLDEN_KEY "
    "or store an api_key on the model profile"
)


def test_a_missing_credential_is_a_reason_to_pause() -> None:
    reason = provider_pause_reason(ValueError(MISSING_KEY))
    assert reason == {"kind": "provider_credential", "status": None, "error": MISSING_KEY}


def test_a_key_that_disappears_mid_run_pauses_it_and_resume_completes(tmp_path: Path) -> None:
    service = _tick_service(tmp_path)
    try:
        paused = service.execute_run(
            "run", executor_overrides={"tick": _raising_at(2, MISSING_KEY)}
        )
        assert paused["status"] == "paused"
        reason = service.get_run("run")["executions"][-1]["paused_by"]
        assert reason["kind"] == "provider_credential" and reason["phase"] == 2
        assert service.resume_run("run")["status"] == "completed"
    finally:
        service.close()


def test_a_run_with_no_key_is_refused_before_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real provider client: nothing may be dispatched, so nothing is called.
    monkeypatch.delenv("GENESIS_GOLDEN_KEY", raising=False)
    service = _workspace_for(tmp_path, "community_formation")
    try:
        with pytest.raises(ValueError, match="^PROVIDER_CREDENTIAL") as refused:
            service.execute_run("community-formation-run", executor_overrides=ENACT_SUPPLIED)
        assert "GENESIS_GOLDEN_KEY" in str(refused.value)
        run = service.get_run("community-formation-run")
        assert run["status"] == "created"
        assert service.trace_run("community-formation-run", evidence=False) == []
    finally:
        service.close()


def test_a_protocol_with_no_key_creates_no_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GENESIS_GOLDEN_KEY", raising=False)
    service = _workspace_for(tmp_path, "platform_governance")
    try:
        planned = service.execute_protocol("platform-governance-run", plan_only=True)
        # The build binds only creator-model; member-model exists but nothing calls it.
        assert planned["credentials_missing"] == ["creator-model"]
        before = {run["id"] for run in service.list_runs()}
        with pytest.raises(ValueError, match="^PROVIDER_CREDENTIAL"):
            service.execute_protocol("platform-governance-run", replications=2)
        assert {run["id"] for run in service.list_runs()} == before
        monkeypatch.setenv("GENESIS_GOLDEN_KEY", "present")
        planned = service.execute_protocol("platform-governance-run", plan_only=True)
        assert planned["credentials_missing"] == []
    finally:
        service.close()


def test_a_supplied_executor_needs_no_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A test double stands in for the provider client; it has no key to check.
    monkeypatch.delenv("GENESIS_GOLDEN_KEY", raising=False)
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", GoldenProvider)
    service = _workspace_for(tmp_path, "community_formation")
    try:
        run = service.execute_run("community-formation-run", executor_overrides=ENACT_SUPPLIED)
        assert run["status"] == "completed"
    finally:
        service.close()


def test_the_protocol_summary_keeps_conditions_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", GoldenProvider)
    service = _workspace_for(tmp_path, "platform_governance")
    try:
        summary = service.execute_protocol("platform-governance-run", replications=2)
        aggregates = summary["aggregates"]
        assert aggregates
        # Missing counts are not measures to average.
        assert not [entry for entry in aggregates if entry["field"].endswith("_missing")]
        engagement = [
            entry
            for entry in aggregates
            if entry["outcome_id"] == "governance-engagement" and entry["field"] == "phase_count"
        ]
        conditions = sorted(entry["group"]["condition_id"] for entry in engagement)
        assert conditions == ["transparency-hidden", "transparency-visible"]
        for entry in engagement:
            assert entry["runs"] == 2
            # These conditions declare no factors; the group still says so.
            assert entry["group"]["factors"] == {}
            assert entry["group"]["experiment_id"] == "platform-governance-run"
            assert entry["mean"] == 7.0
            # The missing count travels with the measure it qualifies, summed.
            assert entry["missing"] == 0
    finally:
        service.close()


def test_an_ordinary_run_bundle_claims_no_replay_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source_run(tmp_path, monkeypatch)
    try:
        bundle = service.workspace / "exports" / "bundle"
        service.export_run("source-1", bundle)
        lineage = json.loads((bundle / "replay_lineage.json").read_text())
        assert lineage == {}
    finally:
        service.close()


def test_a_replay_bundle_names_its_source_and_how_it_was_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source_run(tmp_path, monkeypatch)
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", RaisingProvider)
    try:
        first = service.replay_run("source-1", mode=ReplayMode.FULL)["run_id"]
        second = service.replay_run(first, mode=ReplayMode.FULL)["run_id"]
        bundle = service.workspace / "exports" / "bundle"
        service.export_run(second, bundle)
        lineage = json.loads((bundle / "replay_lineage.json").read_text())
        assert lineage["source_run_id"] == first
        assert lineage["root_source_run_id"] == "source-1"
        assert lineage["mode"] == ReplayMode.FULL.value
        assert set(lineage) >= {"boundary", "justification", "overrides"}
    finally:
        service.close()
