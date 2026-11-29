"""A model bound by endpoint_ref runs at its local profile's max_concurrency.

Finding 1 of the 2026-11-28 Gemini pilot. Concurrency was looked up by the
compiled model id, so a model bound through ``endpoint_ref`` to a profile with
another id found no profile: the execution recorded ``model_concurrency: {}``
and every process ran at 1. A per-profile override was checked against the
compiled model ids too, so the local profile id the researcher can see was
refused and the compiled id accepted.

The limit, the override and the record now all name the local profile the
model runs on -- the one ``_runtime_profile`` resolves.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from genesis.providers import ProviderRequest, ProviderResponse
from genesis.service import GenesisService
from tests.test_concurrent_model_calls import LIVE_PROFILE, STUDY, _TextProvider
from tests.test_endpoint_binding import _profile
from tests.test_endpoint_binding import _service as _reproduction_service

ACTORS = ["a1", "a2", "a3", "a4"]


def _study(models: dict[str, str | None], processes: dict[str, str]) -> dict[str, Any]:
    """STUDY with the given models (id -> endpoint_ref) and batched processes
    (process id -> the model it calls)."""
    study = json.loads(json.dumps(STUDY))
    study["models"] = [
        {
            "id": model_id,
            "provider": "openai-compatible",
            "model": "m1",
            "parameters": {},
            **({"endpoint_ref": ref} if ref else {}),
        }
        for model_id, ref in models.items()
    ]
    template = study["processes"][0]
    study["processes"] = [
        {
            **json.loads(json.dumps(template)),
            "id": process_id,
            "executor": {"mode": "generative", "model_profile": model_id},
            "actors": list(ACTORS),
        }
        for process_id, model_id in processes.items()
    ]
    return study


def _bound_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    study: dict[str, Any],
    profiles: dict[str, int],
) -> GenesisService:
    """A compiled build of ``study`` with runs run-a and run-b, and one local
    profile per entry of ``profiles`` (profile id -> max_concurrency)."""
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _TextProvider)
    _TextProvider.constructed.clear()
    _TextProvider.retries = []
    workspace = tmp_path / "ws"
    service = GenesisService(workspace)
    for profile_id, limit in profiles.items():
        service.create_model_profile(
            {
                **LIVE_PROFILE,
                "id": profile_id,
                "model": "m1",
                "api_key_env": "GENESIS_C_KEY",
                "max_concurrency": limit,
            }
        )
    draft = service.create_specification(study)
    schemas = workspace / ".genesis" / "specifications" / study["id"] / "schemas"
    schemas.mkdir(parents=True, exist_ok=True)
    (schemas / "compose-out.yaml").write_text(
        "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
    )
    revised = service.update_specification(study["id"], {"description": "x"}, draft["version"])
    service.approve_specification(study["id"], revised["version"], "researcher")
    compiled = service.compile_study(None, "builds/c", specification_id=study["id"])
    for run_id in ("run-a", "run-b"):
        service.create_run({"id": run_id, "study_id": study["id"], "build": compiled["path"]})
    return service


def _capture_limits(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, int]]:
    """Record the per-process ``max_concurrency`` mapping each RunController is given."""
    import genesis.service as service_module

    seen: list[dict[str, int]] = []
    original = service_module.RunController

    class Capturing(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(dict(kwargs.get("max_concurrency") or {}))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("genesis.service.RunController", Capturing)
    return seen


def _one_bound_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    """Model ``mp`` bound to local profile ``named`` (max_concurrency 4); no profile ``mp``."""
    return _bound_service(
        tmp_path,
        monkeypatch,
        _study({"mp": "named"}, {"compose": "mp"}),
        {"named": 4},
    )


# --- Criteria 1 and 9: the profile's limit is honoured --------------------------


def test_a_bound_model_runs_at_its_profile_s_limit(tmp_path, monkeypatch) -> None:
    service = _one_bound_model(tmp_path, monkeypatch)
    limits = _capture_limits(monkeypatch)
    try:
        assert service.execute_run("run-a")["status"] == "completed"
        execution = service.get_run("run-a")["executions"][-1]
        assert execution["model_concurrency"] == {
            "named": {"max_concurrency": 4, "source": "profile"}
        }
        assert limits[-1] == {"compose": 4}
        assert execution["processes"]["compose"]["max_concurrency"] == 4
        assert execution["processes"]["compose"]["concurrent"] is True
    finally:
        service.close()


def test_regression_the_pilot_s_binding_records_its_profile_s_limit(tmp_path, monkeypatch) -> None:
    """The reproduction in the Issue: model_concurrency was {} on 654c1fc."""
    service = _reproduction_service(
        tmp_path,
        monkeypatch,
        endpoint_ref="named",
        package_parameters={},
        profiles=[_profile("named", "https://named.test", max_concurrency=4)],
    )
    try:
        assert service.execute_run("r")["status"] == "completed"
        assert service.get_run("r")["executions"][-1]["model_concurrency"] == {
            "named": {"max_concurrency": 4, "source": "profile"}
        }
    finally:
        service.close()


def test_regression_the_pilot_s_profile_id_is_accepted_as_the_override_key(
    tmp_path, monkeypatch
) -> None:
    service = _reproduction_service(
        tmp_path,
        monkeypatch,
        endpoint_ref="named",
        package_parameters={},
        profiles=[_profile("named", "https://named.test", max_concurrency=4)],
    )
    try:
        assert service.execute_run("r", max_concurrency={"named": 2})["status"] == "completed"
        assert service.get_run("r")["executions"][-1]["model_concurrency"] == {
            "named": {"max_concurrency": 2, "source": "override"}
        }
    finally:
        service.close()


# --- Criterion 2: an override keyed by the profile ------------------------------


def test_an_override_keyed_by_the_profile_id_is_applied(tmp_path, monkeypatch) -> None:
    service = _one_bound_model(tmp_path, monkeypatch)
    limits = _capture_limits(monkeypatch)
    try:
        assert service.execute_run("run-a", max_concurrency={"named": 2})["status"] == "completed"
        execution = service.get_run("run-a")["executions"][-1]
        assert execution["model_concurrency"] == {
            "named": {"max_concurrency": 2, "source": "override"}
        }
        assert limits[-1] == {"compose": 2}
        assert execution["processes"]["compose"]["max_concurrency"] == 2
    finally:
        service.close()


def test_an_integer_override_applies_to_the_bound_profile(tmp_path, monkeypatch) -> None:
    service = _one_bound_model(tmp_path, monkeypatch)
    limits = _capture_limits(monkeypatch)
    try:
        assert service.execute_run("run-a", max_concurrency=3)["status"] == "completed"
        execution = service.get_run("run-a")["executions"][-1]
        assert execution["model_concurrency"] == {
            "named": {"max_concurrency": 3, "source": "override"}
        }
        assert limits[-1] == {"compose": 3}
    finally:
        service.close()


# --- Criterion 4: two models on one profile --------------------------------------


def _two_models_one_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    return _bound_service(
        tmp_path,
        monkeypatch,
        _study({"m-one": "shared", "m-two": "shared"}, {"p1": "m-one", "p2": "m-two"}),
        {"shared": 4},
    )


def test_two_models_bound_to_one_profile_give_one_entry(tmp_path, monkeypatch) -> None:
    service = _two_models_one_profile(tmp_path, monkeypatch)
    limits = _capture_limits(monkeypatch)
    try:
        assert service.execute_run("run-a")["status"] == "completed"
        execution = service.get_run("run-a")["executions"][-1]
        assert execution["model_concurrency"] == {
            "shared": {"max_concurrency": 4, "source": "profile"}
        }
        assert limits[-1] == {"p1": 4, "p2": 4}
    finally:
        service.close()


def test_an_override_of_a_shared_profile_reaches_both_models(tmp_path, monkeypatch) -> None:
    service = _two_models_one_profile(tmp_path, monkeypatch)
    limits = _capture_limits(monkeypatch)
    try:
        assert service.execute_run("run-a", max_concurrency={"shared": 2})["status"] == (
            "completed"
        )
        execution = service.get_run("run-a")["executions"][-1]
        assert execution["model_concurrency"] == {
            "shared": {"max_concurrency": 2, "source": "override"}
        }
        assert limits[-1] == {"p1": 2, "p2": 2}
    finally:
        service.close()


# --- Criterion 5: the override names a profile, not a compiled model ------------


def test_an_override_keyed_by_the_compiled_model_id_is_refused(tmp_path, monkeypatch) -> None:
    service = _one_bound_model(tmp_path, monkeypatch)
    try:
        with pytest.raises(ValueError, match="MAX_CONCURRENCY") as refused:
            service.execute_run("run-a", max_concurrency={"mp": 2})
        message = str(refused.value)
        assert re.search(r"(?<![\w-])mp(?![\w-])", message)
        assert re.search(r"(?<![\w-])named(?![\w-])", message)
        assert service.get_run("run-a")["status"] == "created"
        assert service.get_run("run-a").get("executions", []) == []
    finally:
        service.close()


def _overlapping_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    """Model ``a`` bound to profile ``b``, model ``b`` bound to profile ``c``."""
    return _bound_service(
        tmp_path,
        monkeypatch,
        _study({"a": "b", "b": "c"}, {"pa": "a", "pb": "b"}),
        {"b": 3, "c": 3},
    )


def test_a_key_that_is_both_a_profile_and_a_model_id_means_the_profile(
    tmp_path, monkeypatch
) -> None:
    service = _overlapping_ids(tmp_path, monkeypatch)
    limits = _capture_limits(monkeypatch)
    try:
        assert service.execute_run("run-a", max_concurrency={"b": 2})["status"] == "completed"
        execution = service.get_run("run-a")["executions"][-1]
        assert execution["model_concurrency"] == {
            "b": {"max_concurrency": 2, "source": "override"},
            "c": {"max_concurrency": 3, "source": "profile"},
        }
        assert limits[-1] == {"pa": 2, "pb": 3}
    finally:
        service.close()


def test_a_compiled_id_that_is_no_used_profile_is_refused_naming_its_profile(
    tmp_path, monkeypatch
) -> None:
    service = _overlapping_ids(tmp_path, monkeypatch)
    try:
        with pytest.raises(ValueError, match="MAX_CONCURRENCY") as refused:
            service.execute_run("run-a", max_concurrency={"a": 2})
        message = str(refused.value)
        # Names the key it refused and the profile id to use instead.
        assert re.search(r"(?<![\w-])a(?![\w-])", message)
        assert re.search(r"(?<![\w-])b(?![\w-])", message)
        assert service.get_run("run-a")["status"] == "created"
    finally:
        service.close()


# --- Criterion 6: an unused or unknown profile is refused ------------------------


def test_an_override_for_a_profile_no_model_resolves_to_is_refused(tmp_path, monkeypatch) -> None:
    service = _bound_service(
        tmp_path,
        monkeypatch,
        _study({"mp": "named"}, {"compose": "mp"}),
        {"named": 4, "elsewhere": 4},
    )
    try:
        with pytest.raises(ValueError, match="MAX_CONCURRENCY.*elsewhere"):
            service.execute_run("run-a", max_concurrency={"elsewhere": 2})
        assert service.get_run("run-a")["status"] == "created"
    finally:
        service.close()


def test_an_override_for_a_profile_only_an_unused_model_resolves_to_is_refused(
    tmp_path, monkeypatch
) -> None:
    service = _bound_service(
        tmp_path,
        monkeypatch,
        _study({"mp": "named", "spare": "idle"}, {"compose": "mp"}),
        {"named": 4, "idle": 4},
    )
    try:
        with pytest.raises(ValueError, match="MAX_CONCURRENCY.*idle"):
            service.execute_run("run-a", max_concurrency={"idle": 2})
        assert service.get_run("run-a")["status"] == "created"
    finally:
        service.close()


def test_a_protocol_refuses_a_compiled_id_override_before_creating_a_cell(
    tmp_path, monkeypatch
) -> None:
    service = _one_bound_model(tmp_path, monkeypatch)
    try:
        before = sorted(run["id"] for run in service.list_runs())
        with pytest.raises(ValueError, match="MAX_CONCURRENCY"):
            service.execute_protocol("run-a", max_concurrency={"mp": 2})
        assert sorted(run["id"] for run in service.list_runs()) == before
        assert service.get_run("run-a")["status"] == "created"
    finally:
        service.close()


def test_a_protocol_applies_an_override_keyed_by_the_profile(tmp_path, monkeypatch) -> None:
    service = _one_bound_model(tmp_path, monkeypatch)
    try:
        result = service.execute_protocol("run-a", max_concurrency={"named": 2})
        assert result["status"] == "completed"
        cell = service.get_run(result["runs"][0])
        assert cell["executions"][-1]["model_concurrency"] == {
            "named": {"max_concurrency": 2, "source": "override"}
        }
    finally:
        service.close()


# --- Criterion 8: an unused dangling binding does not refuse the run ------------


def test_an_unused_model_with_a_dangling_endpoint_ref_does_not_refuse(
    tmp_path, monkeypatch
) -> None:
    service = _bound_service(
        tmp_path,
        monkeypatch,
        _study({"mp": "named", "spare": "absent"}, {"compose": "mp"}),
        {"named": 4},
    )
    try:
        assert service.execute_run("run-a")["status"] == "completed"
        assert service.execute_run("run-b", max_concurrency={"named": 2})["status"] == ("completed")
        assert service.get_run("run-a")["executions"][-1]["model_concurrency"] == {
            "named": {"max_concurrency": 4, "source": "profile"}
        }
        assert service.get_run("run-b")["executions"][-1]["model_concurrency"] == {
            "named": {"max_concurrency": 2, "source": "override"}
        }
    finally:
        service.close()


# --- Criterion 7: the CLI and the API ---------------------------------------------


def _build_path(service: GenesisService) -> str:
    return str(service.get_run("run-a")["build"])


def test_cli_accepts_the_profile_id_as_the_override_key(tmp_path, monkeypatch, capsys) -> None:
    from genesis.cli import main

    service = _one_bound_model(tmp_path, monkeypatch)
    build = _build_path(service)
    service.close()
    main(
        [
            "run",
            str(tmp_path / "ws"),
            "--run-id",
            "cli-run",
            "--output",
            build,
            "--max-concurrency",
            "named=2",
        ]
    )
    capsys.readouterr()
    service = GenesisService(tmp_path / "ws")
    try:
        run = service.get_run("cli-run")
        assert run["status"] == "completed"
        assert run["executions"][-1]["model_concurrency"] == {
            "named": {"max_concurrency": 2, "source": "override"}
        }
    finally:
        service.close()


def test_cli_refuses_the_compiled_id_and_creates_no_run(tmp_path, monkeypatch) -> None:
    from genesis.cli import main

    service = _one_bound_model(tmp_path, monkeypatch)
    build = _build_path(service)
    service.close()
    with pytest.raises(SystemExit) as refused:
        main(
            [
                "run",
                str(tmp_path / "ws"),
                "--run-id",
                "cli-stray",
                "--output",
                build,
                "--max-concurrency",
                "mp=2",
            ]
        )
    message = str(refused.value.code)
    assert "MAX_CONCURRENCY" in message
    assert "named" in message
    service = GenesisService(tmp_path / "ws")
    try:
        with pytest.raises(KeyError):
            service.get_run("cli-stray")
    finally:
        service.close()


def test_api_execute_applies_an_override_keyed_by_the_profile(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    service = _one_bound_model(tmp_path, monkeypatch)
    try:
        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        response = client.post("/runs/run-a/execute", json={"max_concurrency": {"named": 2}})
        assert response.status_code == 200, response.text
        fetched = client.get("/runs/run-a").json()
        assert fetched["executions"][-1]["model_concurrency"] == {
            "named": {"max_concurrency": 2, "source": "override"}
        }
        refused = client.post("/runs/run-b/execute", json={"max_concurrency": {"mp": 2}})
        assert refused.status_code >= 400
        assert "MAX_CONCURRENCY" in refused.text
        assert service.get_run("run-b")["status"] == "created"
    finally:
        service.close()


def test_api_resume_records_an_override_keyed_by_the_profile(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    # One actor: the run pauses on its first call, as in the CON-003 resume test.
    study = _study({"mp": "named"}, {"compose": "mp"})
    study["processes"][0].pop("actors")
    service = _bound_service(tmp_path, monkeypatch, study, {"named": 4})
    calls: list[ProviderRequest] = []
    original = _TextProvider.generate

    def pause_on_first_call(self: _TextProvider, request: ProviderRequest) -> ProviderResponse:
        if not calls:
            run = service.get_run("run-a")
            service.transition_run("run-a", "paused", run["version"])
        calls.append(request)
        return original(self, request)

    monkeypatch.setattr(_TextProvider, "generate", pause_on_first_call)
    try:
        assert service.execute_run("run-a")["status"] == "paused"
        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        response = client.post("/runs/run-a/resume", json={"max_concurrency": {"named": 2}})
        assert response.status_code == 200, response.text
        executions = service.get_run("run-a")["executions"]
        assert [execution["model_concurrency"] for execution in executions] == [
            {"named": {"max_concurrency": 4, "source": "profile"}},
            {"named": {"max_concurrency": 2, "source": "override"}},
        ]
    finally:
        service.close()
