"""Issue #123: a package model whose provider GENESIS cannot call is reported.

Finding 5 of the 2026-11-30 heatwave end-to-end test: the experiment-design
draft wrote ``provider: google`` into ``models.yaml``, the package compiled with
no word about it, and the guided preview said nothing either. Only a run
refused it, in ``_build_executors``, with ``MODEL_PROVIDER``.

Compilation now reports such a model with the warning
``MODEL_PROVIDER_UNSUPPORTED``, which reaches the build's validation report,
package inspection and the guided preview. One constant names the providers a
run can call, and the compiler and the run both read it.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.assistant import StudyAssistant
from genesis.compiler import StudyCompiler
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
WORKSPACE_SPECS = REPO / "genesis-workspace" / ".genesis" / "specifications"
CODE = "MODEL_PROVIDER_UNSUPPORTED"
SUPPORTED = {"openai-compatible", "answer-pool"}


# --- helpers ------------------------------------------------------------------------


def _mini(
    tmp_path: Path, providers: dict[str, str], extra: tuple[dict[str, Any], ...] = ()
) -> Path:
    """A copy of clickbait_mini whose models take the given providers (by model id),
    with ``extra`` models appended."""
    package = tmp_path / "pkg"
    shutil.copytree(MINI, package)
    path = package / "models.yaml"
    document = yaml.safe_load(path.read_text())
    for model in document["models"]:
        if model["id"] in providers:
            model["provider"] = providers[model["id"]]
    document["models"].extend(extra)
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return package


def _set_model_fields(package: Path, model_id: str, **fields: Any) -> None:
    path = package / "models.yaml"
    document = yaml.safe_load(path.read_text())
    for model in document["models"]:
        if model["id"] == model_id:
            model.update(fields)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _compile(package: Path, output: Path) -> tuple[Any, list[dict[str, Any]]]:
    build = StudyCompiler(package).compile(output)
    report = json.loads((output / "validation_report.json").read_text())
    return build, list(report["warnings"])


def _unsupported(warnings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [warning for warning in warnings if warning.get("code") == CODE]


# --- criterion 1: the provider is reported --------------------------------------------


def test_a_model_with_provider_google_is_reported_at_compile(tmp_path: Path) -> None:
    package = _mini(tmp_path, {"creator-model": "google"})
    _build, warnings = _compile(package, tmp_path / "build")
    reported = _unsupported(warnings)
    assert len(reported) == 1, warnings
    [warning] = reported
    assert warning["severity"] == "warning"
    assert warning["path"] == "/models/creator-model/provider"
    for named in ("creator-model", "google", "openai-compatible", "answer-pool"):
        assert named in warning["message"], warning["message"]
    # The other warnings of the unchanged package are still there.
    assert {w["code"] for w in warnings} >= {"STATE_NEVER_WRITTEN", "CONTEXT_UNBOUNDED"}


def test_package_inspection_reports_it_as_a_warning(tmp_path: Path) -> None:
    package = _mini(tmp_path, {"creator-model": "google"})
    report = StudyAssistant().inspect_package(package).as_dict()
    assert report["valid"] is True
    reported = [issue for issue in report["issues"] if issue["code"] == CODE]
    assert len(reported) == 1, report["issues"]
    [issue] = reported
    assert issue["severity"] == "warning"
    assert issue["json_pointer"] == "/models/creator-model/provider"
    for named in ("creator-model", "google", "openai-compatible", "answer-pool"):
        assert named in issue["message"], issue["message"]


# --- criterion 2: where it is quiet, and an unbound model ------------------------------


@pytest.mark.parametrize("provider", sorted(SUPPORTED))
@pytest.mark.parametrize("endpoint_ref", [None, "local-profile"])
def test_a_supported_provider_is_not_reported(
    tmp_path: Path, provider: str, endpoint_ref: str | None
) -> None:
    package = _mini(tmp_path, {"creator-model": provider, "evaluator-model": provider})
    if endpoint_ref is not None:
        _set_model_fields(package, "creator-model", endpoint_ref=endpoint_ref)
        _set_model_fields(package, "evaluator-model", endpoint_ref=endpoint_ref)
    _build, warnings = _compile(package, tmp_path / "build")
    assert _unsupported(warnings) == []


def test_a_model_no_process_binds_is_reported_too(tmp_path: Path) -> None:
    spare = {
        "id": "spare-model",
        "provider": "google",
        "model": "gemini-x",
        "capabilities": ["structured-output"],
        "parameters": {"temperature": 0},
    }
    package = _mini(tmp_path, {}, extra=(spare,))
    _build, warnings = _compile(package, tmp_path / "build")
    reported = _unsupported(warnings)
    assert [w["path"] for w in reported] == ["/models/spare-model/provider"], warnings
    assert "spare-model" in reported[0]["message"]
    assert "google" in reported[0]["message"]


def test_each_unsupported_model_is_reported_once(tmp_path: Path) -> None:
    package = _mini(tmp_path, {"creator-model": "google", "evaluator-model": "openai"})
    _build, warnings = _compile(package, tmp_path / "build")
    paths = sorted(w["path"] for w in _unsupported(warnings))
    assert paths == ["/models/creator-model/provider", "/models/evaluator-model/provider"]


# --- criterion 3: one constant, read by the compiler and the run -----------------------


def test_one_constant_names_exactly_the_providers_a_run_can_call() -> None:
    # The Issue does not name the constant; it is found wherever GENESIS defines
    # it at module level, and it must be one object read by all three readers.
    import genesis.compiler
    import genesis.service
    import genesis.specification.models  # noqa: F401

    found = {
        id(value): (name, attribute, value)
        for name, module in list(sys.modules.items())
        if name == "genesis" or name.startswith("genesis.")
        for attribute, value in list(vars(module).items())
        if isinstance(value, (set, frozenset)) and value == SUPPORTED
    }
    assert len(found) == 1, (
        "expected exactly one module-level set of the supported providers, found "
        f"{sorted((name, attribute) for name, attribute, _ in found.values())}"
    )
    [(_module, _attribute, value)] = found.values()
    assert set(value) == {"openai-compatible", "answer-pool"}


def _profile(model_id: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "provider": "openai-compatible",
        "base_url": "https://example.test/v1",
        "model": model_id,
        "api_key_env": "GENESIS_FAKE_KEY",
    }


def _executors(service: GenesisService, build_path: Path) -> dict[str, Any]:
    return service._build_executors(
        build_path,
        json.loads((build_path / "processes.json").read_text()),
        service._build_schema_catalog(build_path),
        service._build_model_profiles(build_path),
        service._build_prompt_templates(build_path),
    )


@pytest.mark.parametrize("provider", ["google", "openai", "deterministic-mock"])
def test_a_provider_outside_the_constant_is_reported_and_refused_by_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("GENESIS_FAKE_KEY", "not-a-real-key")
    package = _mini(tmp_path, {"creator-model": provider, "evaluator-model": provider})
    workspace = tmp_path / "workspace"
    service = GenesisService(workspace)
    try:
        # Each model resolves to a local profile, so the run reaches its provider
        # check rather than stopping at the profile lookup.
        service.create_model_profile(_profile("creator-model"))
        service.create_model_profile(_profile("evaluator-model"))
        build_path = workspace / "builds" / "mini"
        _build, warnings = _compile(package, build_path)
        assert sorted(w["path"] for w in _unsupported(warnings)) == [
            "/models/creator-model/provider",
            "/models/evaluator-model/provider",
        ]
        with pytest.raises(ValueError, match=r"^MODEL_PROVIDER\b"):
            _executors(service, build_path)
        # The run's preflight list leaves out what it cannot call.
        _hash, used = service._used_model_profiles({"build": str(build_path)}, None)
        assert used == []
    finally:
        service.close()


@pytest.mark.parametrize("provider", sorted(SUPPORTED))
def test_a_provider_in_the_constant_is_neither_reported_nor_refused_for_its_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("GENESIS_FAKE_KEY", "not-a-real-key")
    package = _mini(tmp_path, {"creator-model": provider, "evaluator-model": provider})
    workspace = tmp_path / "workspace"
    service = GenesisService(workspace)
    try:
        service.create_model_profile(_profile("creator-model"))
        service.create_model_profile(_profile("evaluator-model"))
        build_path = workspace / "builds" / "mini"
        _build, warnings = _compile(package, build_path)
        assert _unsupported(warnings) == []
        try:
            _executors(service, build_path)
        except ValueError as exc:
            # Drift between the local profile and the compiled one may be refused;
            # the provider may not.
            assert not str(exc).startswith("MODEL_PROVIDER"), exc
        _hash, used = service._used_model_profiles({"build": str(build_path)}, None)
        assert sorted(profile["id"] for profile in used) == ["creator-model", "evaluator-model"]
    finally:
        service.close()


# --- criterion 4: the guided preview ----------------------------------------------------


def _preview_at_experiment_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> dict[str, Any]:
    from tests import test_elicitation_approval as approval

    models = [
        {
            "id": "study-model",
            "provider": provider,
            "model": "gemini-2.5-flash",
            "capabilities": ["structured-output"],
            "parameters": {"temperature": 0.7},
        }
    ]
    monkeypatch.setitem(
        approval.STAGE_PATCHES,
        "experiment-design",
        [
            {"op": "replace", "path": "/protocol/time_model/end", "value": 20},
            {"op": "replace", "path": "/models/models", "value": models},
        ],
    )
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", approval.StageScriptedProvider)
    service = GenesisService(tmp_path / "workspace")
    try:
        service.create_model_profile(
            {
                "id": "assistant",
                "provider": "openai-compatible",
                "base_url": "https://example.test/v1",
                "model": "m",
                "api_key_env": "GENESIS_FAKE_KEY",
            }
        )
        service.create_specification(
            {"id": "stage-study", "title": "Start", "description": "draft"}
        )
        session = service.start_elicitation(
            {
                "specification_id": "stage-study",
                "workflow_id": "three-layer-study",
                "model_profile_id": "assistant",
                "researcher_id": "researcher",
            }
        )
        session_id = session["session_id"]
        for _stage in ("study-foundation", "openness", "theory", "domain"):
            approval._answer(service, session_id)
            approval._draft_and_approve(service, session_id)
        assert service.get_elicitation(session_id)["current_stage"] == "experiment-design"
        approval._answer(service, session_id)
        service.draft_elicitation(session_id)
        preview = service.preview_elicitation_stage(session_id)["pending_preview"]
        assert "provider: " + provider in preview["yaml_files"]["models.yaml"]
        return dict(preview)
    finally:
        service.close()


def test_the_guided_preview_reports_a_drafted_provider_google(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    preview = _preview_at_experiment_design(tmp_path, monkeypatch, "google")
    reported = [w for w in preview["validation"]["warnings"] if w.get("code") == CODE]
    assert len(reported) == 1, preview["validation"]
    assert "study-model" in reported[0]["message"]
    assert "google" in reported[0]["message"]


def test_the_guided_preview_is_quiet_for_a_drafted_supported_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    preview = _preview_at_experiment_design(tmp_path, monkeypatch, "openai-compatible")
    assert [w for w in preview["validation"]["warnings"] if w.get("code") == CODE] == []


# --- criterion 5: existing studies compile unchanged ------------------------------------

# Build hashes each package compiles to on the base (b959ec5), before the check
# existed. A package whose models all name a supported provider keeps its hash.
BASE_HASHES: dict[str, str] = {
    "clickbait_mini": "d07c8e1f07d11f96b1c96325bbb799333ac7c977d68247869a79f98dff81c2fe",
    "clickbait-2x2-v6": "87794ac94c673a32aeb8db0d46472e7a3dabbe09876766284f2b6e87ee055da8",
    "clickbait-2x2-v5-full": "24a4708fe144947ea8235370dbe624c096ebb04ecc1924feda0ad1daaba17450",
    "clickbait-2x2-v5-smoke": "2bd4e4851e88e16ac6c2289a132423478f503e9e04ef139f375b97527de113ef",
}
PACKAGES: dict[str, Path] = {
    "clickbait_mini": MINI,
    "clickbait-2x2-v6": WORKSPACE_SPECS / "clickbait-2x2-v6",
    "clickbait-2x2-v5-full": WORKSPACE_SPECS / "clickbait-2x2-v5-full",
    "clickbait-2x2-v5-smoke": WORKSPACE_SPECS / "clickbait-2x2-v5-smoke",
}


@pytest.mark.parametrize("name", list(PACKAGES))
def test_a_clickbait_package_compiles_unchanged_and_reports_nothing_new(
    tmp_path: Path, name: str
) -> None:
    source = PACKAGES[name]
    if not source.is_dir():
        pytest.skip(f"{source} is not present in this checkout")
    copy_of = tmp_path / name
    shutil.copytree(source, copy_of)
    build, warnings = _compile(copy_of, tmp_path / "build")
    assert _unsupported(warnings) == []
    assert build.build_hash == BASE_HASHES[name]
