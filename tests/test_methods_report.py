"""An exported bundle's ``methods.json`` says how its results were produced (OUTC-003).

It held only the run id and the engine name. Everything a methods section needs
was already recorded -- the build, the condition and its factors, the seeds,
the models and their parameters, how each process ended, a run cut short by its
event cap, and every pause -- but none of it travelled with the export.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.test_dataset_export import STUDY
from tests.test_release_qualification import GoldenProvider, _workspace_for
from tests.test_run_interruption import CREDIT, _raising_at


def _methods(service: GenesisService, run_id: str) -> dict[str, Any]:
    bundle = service.workspace / "exports" / run_id
    service.export_run(run_id, bundle)
    return json.loads((bundle / "methods.json").read_text())


def _tick_run(tmp_path: Path, **run: Any) -> GenesisService:
    service = GenesisService(tmp_path)
    draft = service.create_specification(STUDY)
    service.approve_specification("tables", draft["version"], "researcher")
    build = service.compile_study(None, "builds/tables", specification_id="tables")["path"]
    service.create_run(
        {
            "id": "run",
            "study_id": "tables",
            "build": build,
            "condition_id": "policy-strict",
            "condition": {"id": "policy-strict", "factors": {"policy": "strict"}},
            "replication": 2,
            **run,
        }
    )
    return service


def test_methods_name_the_build_condition_seeds_and_how_each_process_ended(
    tmp_path: Path,
) -> None:
    service = _tick_run(tmp_path)
    try:
        assert (
            service.execute_run("run", executor_overrides={"tick": _raising_at(2, CREDIT)})[
                "status"
            ]
            == "paused"
        )
        assert service.resume_run("run")["status"] == "completed"
        manifest = service.get_run("run")["manifest"]
        methods = _methods(service, "run")
        assert methods["run_id"] == "run" and methods["engine"] == "genesis-local"
        assert methods["study_id"] == "tables"
        assert methods["build_hash"] == manifest["build_hash"]
        assert methods["genesis_version"] == manifest["genesis_version"]
        assert methods["condition"] == {"id": "policy-strict", "factors": {"policy": "strict"}}
        assert methods["replication"] == 2
        assert methods["seeds"] == manifest["seeds"]
        assert methods["processes"] == {
            "tick": {"completed": 3, "failed": 0, "skipped": 0, "fallback": 0, "repaired": 0}
        }
        assert methods["stopped_by"] == []
        [pause] = methods["pauses"]
        assert pause["kind"] == "provider_credit" and pause["status"] == 402
        assert pause["process_id"] == "tick" and pause["phase"] == 2
        assert methods["models"] == {}
    finally:
        service.close()


def test_methods_say_a_run_was_cut_short_by_its_event_cap(tmp_path: Path) -> None:
    service = _tick_run(tmp_path, max_events=1)
    try:
        service.execute_run("run", executor_overrides={"tick": lambda _invocation: {}})
        methods = _methods(service, "run")
        assert methods["stopped_by"] == ["max_events"]
        assert methods["processes"]["tick"]["completed"] == 1
    finally:
        service.close()


def test_methods_name_each_model_and_its_parameters_but_no_endpoint_or_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", GoldenProvider)
    service = _workspace_for(tmp_path, "community_formation")
    try:
        service.execute_run(
            "community-formation-run",
            # enact-response is marked supplied_at_run_time; this executor returns
            # what the build's inert one did, so the results are unchanged (#293).
            executor_overrides={"enact-response": lambda _invocation: {}},
        )
        methods = _methods(service, "community-formation-run")
        assert methods["models"]["member-model"] == {
            "model": "member-gpt",
            "parameters": {"temperature": 0.5},
        }
        text = json.dumps(methods)
        assert "example.test" not in text and "api_key" not in text
        assert all(
            set(counts) == {"completed", "failed", "skipped", "fallback", "repaired"}
            for counts in methods["processes"].values()
        )
    finally:
        service.close()
