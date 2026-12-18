"""Results that must not move unless a change means them to.

Fixes to the outcome and dataset code repeatedly changed results nobody had
pinned; one put every article of a final snapshot in round 40, and only a
by-hand re-evaluation of stored runs caught it. Two baselines guard that:

- the golden studies, compiled and run end to end with deterministic
  executors, and their outcomes and dataset tables;
- a corpus of hand-built relations run through ``materialize_datasets`` and the
  analysis engine, one case per semantic this code has had to settle.

An intended change regenerates the baselines, and the diff is reviewed:

    GENESIS_UPDATE_BASELINES=1 ./.venv/bin/python -m pytest tests/test_golden_baselines.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from genesis.analysis import AnalysisEngine, OutcomePlan
from genesis.outcome_plan import materialize_datasets
from tests.test_clickbait_end_to_end import _overrides, _service
from tests.test_release_qualification import GoldenProvider, _workspace_for

BASELINES = Path(__file__).parent / "golden_baselines"


def _canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str, sort_keys=True))


def _check(name: str, captured: Any) -> None:
    path = BASELINES / f"{name}.json"
    captured = _canonical(captured)
    if os.environ.get("GENESIS_UPDATE_BASELINES") == "1":
        BASELINES.mkdir(exist_ok=True)
        path.write_text(json.dumps(captured, indent=1, sort_keys=True) + "\n")
        return
    assert path.is_file(), f"no baseline at {path}; generate it with GENESIS_UPDATE_BASELINES=1"
    expected = json.loads(path.read_text())
    for key in sorted(set(expected) | set(captured)):
        assert captured.get(key) == expected.get(key), f"{name}: {key} moved from its baseline"


def _results(service: Any, run_id: str) -> dict[str, Any]:
    tables, dictionary = service.run_datasets(run_id)
    return {
        "outcomes": service.evaluate_outcomes(run_id),
        "tables": tables,
        "dictionary": dictionary,
    }


def test_the_golden_studies_reproduce_their_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", GoldenProvider)
    captured: dict[str, Any] = {}

    service = _workspace_for(tmp_path, "platform_governance")
    try:
        protocol = service.execute_protocol("platform-governance-run", replications=2)
        for run_id in protocol["runs"]:
            captured[f"platform_governance/{run_id}"] = _results(service, run_id)
    finally:
        service.close()

    service = _workspace_for(tmp_path, "community_formation")
    try:
        service.execute_run(
            "community-formation-run",
            # enact-response is marked supplied_at_run_time; this executor returns
            # what the build's inert one did, so the results are unchanged (#293).
            executor_overrides={"enact-response": lambda _invocation: {}},
        )
        captured["community_formation"] = _results(service, "community-formation-run")
    finally:
        service.close()

    service, build = _service(tmp_path / "clickbait")
    try:
        condition = {
            "id": "governance-disclosed-peer-visibility-high",
            "factors": {"governance": "disclosed", "peer-visibility": "high"},
        }
        service.create_run(
            {
                "id": "clickbait-run",
                "study_id": "clickbait-mini",
                "build": build,
                "condition_id": condition["id"],
                "condition": condition,
                "replication": 1,
            }
        )
        service.execute_run("clickbait-run", executor_overrides=_overrides())
        captured["clickbait_mini"] = _results(service, "clickbait-run")
    finally:
        service.close()

    _check("golden_studies", captured)


def _artifact(artifact_id: str, declared: str, value: Any, **extra: Any) -> dict[str, Any]:
    payload = {"declared_artifact_id": declared, "value": value, **extra}
    return {"artifact_id": artifact_id, "phase": extra.get("phase", 1), "payload": payload}


def _datasets(datasets: list[dict[str, Any]], sources: dict[str, Any]) -> Any:
    return materialize_datasets({"datasets": datasets}, sources)


def _corpus() -> dict[str, Any]:
    artifacts = {
        "artifacts": [
            _artifact("a1", "score", 7),
            _artifact("a2", "score", 7.0),
            _artifact("a3", "item", {"title": "t", "phase": 2}),
            _artifact("a4", "item", {"title": "own", "value": {"inner": 1}}),
            _artifact("a5", "items", [{"x": 1}, {"x": 2}]),
            _artifact("a6", "value", 5),
            _artifact("a7", "item", {}),
        ]
    }
    events = {
        "events": [
            {"phase": 1, "rating": True, "k": 1},
            {"phase": 1, "rating": 1, "k": 1.0},
            {"phase": 2, "rating": 7.0, "k": True},
            {"phase": 2, "rating": 7, "k": 2},
            {"phase": 3, "rating": None, "k": 2},
        ]
    }
    rows = [
        {"phase": 1, "rating": 7, "liked": 1, "group": "a"},
        {"phase": 1, "rating": 7.0, "liked": 1, "group": "a"},
        {"phase": 2, "rating": True, "liked": 0, "group": "b"},
        {"phase": 2, "rating": None, "liked": None, "group": "b"},
        {"phase": 3, "rating": 3, "liked": 0, "group": {"nested": 1}},
    ]
    state = [
        {"state_version": 1, "_round": 1, "score": 4, "phase": "draft"},
        {"state_version": 2, "_round": 2, "score": None},
        {"state_version": 3, "_round": 3, "other": 1},
    ]
    explode_rows = {
        "events": [
            {
                "run_id": "r",
                "phase": 3,
                "factor_policy": "strict",
                "state_delta": {
                    "phase": "draft",
                    "note": "kept",
                    "rows": [{"user": "u1", "phase": 9}, {"user": "u2"}],
                },
                "articles": [{"id": "x1", "phase": 2}, {"id": "x2"}],
                "tally": {"up": 3, "down": 1},
            }
        ]
    }
    engine = AnalysisEngine()

    def outcome(**fields: Any) -> Any:
        return engine.evaluate(OutcomePlan(id="o", source="rows", **fields), {"rows": rows})

    return {
        "artifacts/each-payload-shape": _datasets(
            [
                {"id": "scores", "source": {"kind": "artifacts", "artifact_type": "score"}},
                {"id": "items", "source": {"kind": "artifacts", "artifact_type": "item"}},
                {"id": "lists", "source": {"kind": "artifacts", "artifact_type": "items"}},
                {"id": "named-value", "source": {"kind": "artifacts", "artifact_type": "value"}},
            ],
            artifacts,
        ),
        "artifacts/explode-a-list-payload": _datasets(
            [
                {
                    "id": "exploded",
                    "source": {"kind": "artifacts", "artifact_type": "items"},
                    "explode": "value",
                }
            ],
            artifacts,
        ),
        "explode/records-containers-and-mappings": _datasets(
            [
                {"id": "nested", "source": {"kind": "events"}, "explode": "state_delta.rows"},
                {"id": "own-round", "source": {"kind": "events"}, "explode": "articles"},
                {"id": "mapping", "source": {"kind": "events"}, "explode": "tally"},
            ],
            explode_rows,
        ),
        "fields/missing-values-stay-missing": _datasets(
            [
                {
                    "id": "derived",
                    "source": {"kind": "events"},
                    "fields": [
                        {
                            "name": "high",
                            "op": "comparison",
                            "operator": "gte",
                            "field": "rating",
                            "value": 7,
                        },
                        {
                            "name": "same",
                            "op": "comparison",
                            "operator": "eq",
                            "field": "rating",
                            "value": 1,
                        },
                        {
                            "name": "half",
                            "op": "arithmetic",
                            "operator": "divide",
                            "field": "rating",
                            "value": 2,
                        },
                    ],
                }
            ],
            events,
        ),
        "where/true-is-not-one-and-seven-is-seven-point-zero": _datasets(
            [
                {
                    "id": "eq-one",
                    "source": {"kind": "events"},
                    "where": [{"field": "rating", "op": "eq", "value": 1}],
                },
                {
                    "id": "eq-seven",
                    "source": {"kind": "events"},
                    "where": [{"field": "rating", "op": "eq", "value": 7}],
                },
                {
                    "id": "ne-seven",
                    "source": {"kind": "events"},
                    "where": [{"field": "rating", "op": "ne", "value": 7}],
                },
            ],
            events,
        ),
        "deduplicate/numbers-by-value-booleans-apart": _datasets(
            [{"id": "dedup", "source": {"kind": "events"}, "deduplicate_on": ["k"]}], events
        ),
        "state/named-fields-and-the-round": {
            snapshot: _datasets(
                [
                    {"id": name, "source": {"kind": "state", "state": name, "snapshot": snapshot}}
                    for name in ("score", "phase", "missing")
                ],
                {"state": state},
            )
            for snapshot in ("final", "each_completed_round")
        },
        "outcomes/group-filter-and-missing": {
            "grouped-by-rating": outcome(select="liked", aggregation="count", group_by="rating"),
            "grouped-by-structure": outcome(select="liked", aggregation="sum", group_by="group"),
            "filtered-to-seven": outcome(
                select="liked", aggregation="sum", filters=[{"rating": 7}]
            ),
            "mean-with-missing": outcome(select="liked", aggregation="mean"),
        },
    }


def test_the_dataset_corpus_reproduces_its_tables() -> None:
    corpus: dict[str, Any] = {}
    for name, case in _corpus().items():
        corpus[name] = case
    _check("dataset_corpus", corpus)
