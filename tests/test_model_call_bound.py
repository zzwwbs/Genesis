"""The protocol plan says how many model calls it could make, before any are paid for.

``plan_only`` reported how many runs a protocol would create and nothing about
what each would spend. It now reports an upper bound on model calls per model
profile -- actors x rounds the process can fire in x attempts x the calls an
attempt may send (1 + ``max_repairs`` when its output has a schema) -- per run
and for the whole protocol, counting each world from its own population, and names any
process whose actors cannot be counted before the run (a fan-out over what the run
itself produces). Provider-level retries of a failed HTTP request are not counted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.test_release_qualification import GoldenProvider, _workspace_for


def test_the_protocol_plan_bounds_its_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", GoldenProvider)
    service = _workspace_for(tmp_path, "platform_governance")
    try:
        planned = service.execute_protocol(
            "platform-governance-run", replications=2, plan_only=True
        )
        # Neither process repeats, so each runs once per run: formulate-strategy
        # with up to 2 attempts, generate-content with 1. Both outputs have a
        # schema, so an attempt may send one repair call besides: (2 + 1) x 2.
        assert planned["model_calls"] == {
            "per_run": {"creator-model": 6},
            "total": {"creator-model": 24},
            "unbounded": [],
        }
        # A real run never exceeds the bound it was quoted.
        result = service.execute_protocol("platform-governance-run", replications=2)
        made = sum(
            1
            for run_id in result["runs"]
            for event in service.trace_run(run_id, evidence=False)
            if event.get("kind") == "process_completed"
            and event.get("process_id") in {"formulate-strategy", "generate-content"}
        )
        assert made <= 24
    finally:
        service.close()


def _build(tmp_path: Path, processes: list[dict[str, Any]]) -> Path:
    build = tmp_path / "build"
    build.mkdir()
    (build / "processes.json").write_text(json.dumps(processes))
    (build / "protocol.json").write_text(
        json.dumps({"time_model": {"type": "rounds", "start": 1, "end": 4}})
    )
    (build / "model_profiles.json").write_text(
        json.dumps([{"id": "m1", "model": "a"}, {"id": "m2", "model": "b"}])
    )
    return build


def test_each_process_is_bounded_by_its_actors_rounds_and_attempts(tmp_path: Path) -> None:
    generative = {"mode": "generative", "model_profile": "m1"}
    build = _build(
        tmp_path,
        [
            {
                "id": "write",
                "executor": generative,
                "actors": ["a", "b", "c"],
                "trigger": {"phase": 1, "repeat": True},
                "retry_policy": {"max_attempts": 3},
            },
            # Fires once, in round 2.
            {"id": "once", "executor": generative, "trigger": {"phase": 2}},
            # Fires in rounds 3 and 4 only.
            {"id": "late", "executor": generative, "trigger": {"phase": 3, "repeat": True}},
            {"id": "calc", "executor": {"mode": "deterministic"}},
            {
                "id": "react",
                "executor": {"mode": "generative", "model_profile": "m2"},
                "actors": {
                    "ids": ["a"],
                    "fan_out": True,
                    "per": {"source": "clicks.${actor}.opened", "id_field": "article_id"},
                },
            },
        ],
    )
    bound = GenesisService._model_call_bound(build)
    assert bound["per_run"] == {"m1": 3 * 4 * 3 + 1 + 2, "m2": None}
    [unbounded] = bound["unbounded"]
    assert unbounded["process"] == "react" and unbounded["model_profile"] == "m2"
    assert "per" in unbounded["reason"]


def test_actors_drawn_from_state_the_run_writes_are_not_counted_at_the_start(
    tmp_path: Path,
) -> None:
    build = _build(
        tmp_path,
        [
            {
                "id": "join",
                "executor": {"mode": "deterministic"},
                "state_effects": [{"field": "members", "op": "append"}],
            },
            {
                "id": "post",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": {"source": "members", "id_field": "id", "fan_out": True},
            },
        ],
    )
    (build / "state_model.json").write_text(
        json.dumps([{"id": "members", "initial": [{"id": "a"}]}])
    )
    bound = GenesisService._model_call_bound(build)
    assert bound["per_run"] == {"m1": None}
    assert "members" in bound["unbounded"][0]["reason"]


def _schema_bound(tmp_path: Path, profile: dict[str, Any]) -> dict[str, Any]:
    build = _build(
        tmp_path,
        [
            {
                "id": "write",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": ["a", "b"],
                "outputs": [{"artifact_type": "note", "schema_ref": "note-schema"}],
                "retry_policy": {"max_attempts": 2},
            },
            # No schema, so nothing to repair: one call per attempt.
            {"id": "free", "executor": {"mode": "generative", "model_profile": "m1"}},
        ],
    )
    (build / "model_profiles.json").write_text(json.dumps([{"id": "m1", "model": "a", **profile}]))
    return GenesisService._model_call_bound(build)["per_run"]


@pytest.mark.parametrize(
    ("profile", "calls_per_attempt"),
    [({}, 2), ({"max_repairs": 0}, 1), ({"max_repairs": 3}, 4)],
    ids=["default-one-repair", "no-repairs", "three-repairs"],
)
def test_a_schema_bound_process_counts_its_repair_calls(
    tmp_path: Path, profile: dict[str, Any], calls_per_attempt: int
) -> None:
    """An attempt whose output breaks its schema is sent again, up to `max_repairs` times."""
    assert _schema_bound(tmp_path, profile) == {"m1": 2 * 2 * calls_per_attempt + 1}


def test_a_larger_world_raises_the_bound(tmp_path: Path) -> None:
    """A run may be given another population than the package's own; the bound follows it."""
    build = _build(
        tmp_path,
        [
            {
                "id": "post",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": {"source": "population.rows", "id_field": "id", "fan_out": True},
            }
        ],
    )
    (build / "data").mkdir()
    (build / "data" / "small.json").write_text(json.dumps([{"id": "a"}, {"id": "b"}]))
    (build / "data" / "big.json").write_text(json.dumps([{"id": f"n{n}"} for n in range(5)]))
    (build / "initialization.json").write_text(
        json.dumps({"mode": "empirical", "data_source": "data/small.json"})
    )
    assert GenesisService._model_call_bound(build)["per_run"] == {"m1": 2}
    assert GenesisService._model_call_bound(build, data_source="data/big.json")["per_run"] == {
        "m1": 5
    }
