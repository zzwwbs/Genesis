"""Issue #125: a package model a run would call, with no local profile, is reported.

Finding 5 of the 2026-11-30 heatwave end-to-end test, its ``endpoint_ref`` half:
the draft wrote a ``models.yaml`` whose model had no ``endpoint_ref`` and no local
profile, and nothing said so until a run was refused by ``_runtime_profile``.

``GenesisService.compile_study`` and the guided preview now report such a model
with the warning ``MODEL_PROFILE_UNRESOLVED``. The warning is decided by
``_runtime_profile_id``, the rule a run uses, and depends on the workspace's
profile store, so it is never written into the build.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
WORKSPACE_SPECS = REPO / "genesis-workspace" / ".genesis" / "specifications"
CODE = "MODEL_PROFILE_UNRESOLVED"
GENERATIVE_MODES = {"generative", "semantic-evaluator"}


# --- helpers ------------------------------------------------------------------------


def _profile(profile_id: str) -> dict[str, Any]:
    return {
        "id": profile_id,
        "provider": "openai-compatible",
        "base_url": "https://example.test/v1",
        "model": profile_id,
        "api_key_env": "GENESIS_FAKE_KEY",
    }


def _service(tmp_path: Path, profiles: tuple[str, ...] = ()) -> GenesisService:
    service = GenesisService(tmp_path / "workspace")
    for profile_id in profiles:
        service.create_model_profile(_profile(profile_id))
    return service


def _package(service: GenesisService, source: Path = MINI, name: str = "pkg") -> str:
    """A copy of ``source`` inside the service's workspace; returns its relative path."""
    relative = f"studies/{name}"
    target = service.workspace / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)
    return relative


def _edit_models(service: GenesisService, package: str, edit: Any) -> None:
    path = service.workspace / package / "models.yaml"
    document = yaml.safe_load(path.read_text())
    edit(document["models"])
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _set_model_fields(service: GenesisService, package: str, model_id: str, **fields: Any) -> None:
    def edit(models: list[dict[str, Any]]) -> None:
        for model in models:
            if model["id"] == model_id:
                model.update(fields)

    _edit_models(service, package, edit)


def _edit_processes(service: GenesisService, package: str, edit: Any) -> None:
    path = service.workspace / package / "openness.yaml"
    document = yaml.safe_load(path.read_text())
    edit(document["processes"])
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _unresolved(warnings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [warning for warning in warnings if warning.get("code") == CODE]


def _reported_models(warnings: list[dict[str, Any]]) -> list[str]:
    """The model id each unresolved warning's path names, sorted."""
    return sorted(warning["path"].split("/")[2] for warning in _unresolved(warnings))


def _compile(service: GenesisService, package: str, output: str = "builds/pkg") -> dict[str, Any]:
    return service.compile_study(package, output)


# --- criterion 1: the missing profile is reported -----------------------------------


def test_with_no_local_profiles_both_bound_models_are_reported(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        package = _package(service)
        result = _compile(service, package)
        reported = _unresolved(result["warnings"])
        assert len(reported) == 2, result["warnings"]
        by_model = {warning["path"]: warning for warning in reported}
        assert set(by_model) == {"/models/creator-model", "/models/evaluator-model"}
        for model_id in ("creator-model", "evaluator-model"):
            warning = by_model[f"/models/{model_id}"]
            assert warning["severity"] == "warning"
            assert model_id in warning["message"], warning["message"]
        # The package's own warnings are still there.
        assert {w["code"] for w in result["warnings"]} >= {
            "STATE_NEVER_WRITTEN",
            "CONTEXT_UNBOUNDED",
        }
    finally:
        service.close()


def test_a_local_profile_for_one_model_leaves_only_the_other_reported(tmp_path: Path) -> None:
    service = _service(tmp_path, ("creator-model",))
    try:
        package = _package(service)
        result = _compile(service, package)
        reported = _unresolved(result["warnings"])
        assert [w["path"] for w in reported] == ["/models/evaluator-model"], result["warnings"]
        assert reported[0]["severity"] == "warning"
        assert "evaluator-model" in reported[0]["message"]
    finally:
        service.close()


def test_with_both_local_profiles_nothing_is_reported(tmp_path: Path) -> None:
    service = _service(tmp_path, ("creator-model", "evaluator-model"))
    try:
        package = _package(service)
        assert _unresolved(_compile(service, package)["warnings"]) == []
    finally:
        service.close()


# --- criterion 2: an endpoint_ref no profile has ----------------------------------------


@pytest.mark.parametrize("same_id_profile", [False, True], ids=["no-id-profile", "id-profile"])
def test_an_endpoint_ref_with_no_profile_is_reported_at_its_path(
    tmp_path: Path, same_id_profile: bool
) -> None:
    profiles = ("evaluator-model", "creator-model") if same_id_profile else ("evaluator-model",)
    service = _service(tmp_path, profiles)
    try:
        package = _package(service)
        _set_model_fields(service, package, "creator-model", endpoint_ref="missing-profile")
        result = _compile(service, package)
        reported = _unresolved(result["warnings"])
        assert len(reported) == 1, result["warnings"]
        [warning] = reported
        assert warning["path"] == "/models/creator-model/endpoint_ref"
        assert warning["severity"] == "warning"
        assert "creator-model" in warning["message"]
        assert "missing-profile" in warning["message"]
    finally:
        service.close()


def test_an_endpoint_ref_whose_profile_exists_is_not_reported(tmp_path: Path) -> None:
    service = _service(tmp_path, ("missing-profile", "evaluator-model"))
    try:
        package = _package(service)
        _set_model_fields(service, package, "creator-model", endpoint_ref="missing-profile")
        assert _unresolved(_compile(service, package)["warnings"]) == []
    finally:
        service.close()


# --- criterion 3: reported exactly when the run's lookup fails ----------------------------

RULE_CASES: dict[str, tuple[tuple[str, ...], dict[str, Any]]] = {
    # name: (local profiles, endpoint_ref of creator-model or absent)
    "no-profiles": ((), {}),
    "creator-profile": (("creator-model",), {}),
    "both-profiles": (("creator-model", "evaluator-model"), {}),
    "ref-missing": (("evaluator-model",), {"endpoint_ref": "missing-profile"}),
    "ref-missing-id-present": (
        ("creator-model", "evaluator-model"),
        {"endpoint_ref": "missing-profile"},
    ),
    "ref-present": (("missing-profile",), {"endpoint_ref": "missing-profile"}),
}
# Criterion 3 also names a model whose endpoint_ref is a URL. The package schema
# refuses one (every ``*_ref`` must be a stable kebab-case id), so no package that
# ``compile_study`` accepts can carry it, and that case is not reachable here.


@pytest.mark.parametrize("case", list(RULE_CASES))
def test_a_model_is_reported_exactly_when_the_run_cannot_resolve_its_profile(
    tmp_path: Path, case: str
) -> None:
    profiles, fields = RULE_CASES[case]
    service = _service(tmp_path, profiles)
    try:
        package = _package(service)
        if fields:
            _set_model_fields(service, package, "creator-model", **fields)
        result = _compile(service, package)
        build_path = Path(result["path"])
        compiled_models = json.loads((build_path / "model_profiles.json").read_text())
        processes = json.loads((build_path / "processes.json").read_text())
        bound = {
            process["executor"]["model_profile"]
            for process in processes
            if process["executor"].get("mode") in GENERATIVE_MODES
            and process["executor"].get("model_profile")
        }
        unresolvable = set()
        for compiled in compiled_models:
            model_id = str(compiled["id"])
            if model_id not in bound:
                continue
            try:
                service._runtime_profile(model_id, compiled)
            except Exception:
                unresolvable.add(model_id)
        assert bound == {"creator-model", "evaluator-model"}
        assert _reported_models(result["warnings"]) == sorted(unresolvable), (
            case,
            result["warnings"],
        )
        # The no-profiles case must report both, so the comparison is not vacuous.
        if case == "no-profiles":
            assert unresolvable == {"creator-model", "evaluator-model"}
    finally:
        service.close()


# --- criterion 4: what is not reported ------------------------------------------------------


def test_an_unsupported_provider_keeps_its_own_warning_and_no_other(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        package = _package(service)
        _set_model_fields(service, package, "creator-model", provider="google")
        result = _compile(service, package)
        assert _reported_models(result["warnings"]) == ["evaluator-model"], result["warnings"]
        unsupported = [
            w for w in result["warnings"] if w.get("code") == "MODEL_PROVIDER_UNSUPPORTED"
        ]
        assert [w["path"] for w in unsupported] == ["/models/creator-model/provider"]
    finally:
        service.close()


def test_a_model_bound_only_by_another_mode_or_by_none_is_not_reported(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    try:
        package = _package(service)

        def add_models(models: list[dict[str, Any]]) -> None:
            for model_id in ("rule-model", "spare-model"):
                models.append(
                    {
                        "id": model_id,
                        "provider": "openai-compatible",
                        "model": f"frozen-{model_id}",
                        "capabilities": ["structured-output"],
                        "parameters": {"temperature": 0},
                    }
                )

        def bind_rule(processes: list[dict[str, Any]]) -> None:
            for process in processes:
                if process["id"] == "apply-governance":
                    assert process["executor"]["mode"] == "rule"
                    process["executor"]["model_profile"] = "rule-model"

        _edit_models(service, package, add_models)
        _edit_processes(service, package, bind_rule)
        result = _compile(service, package)
        # The two models the generative processes bind are still reported, once each.
        assert _reported_models(result["warnings"]) == ["creator-model", "evaluator-model"], result[
            "warnings"
        ]
    finally:
        service.close()


def test_a_model_bound_by_several_processes_is_reported_once(tmp_path: Path) -> None:
    # In clickbait_mini creator-model is bound by form-strategy and write-article,
    # and evaluator-model by detect-clickbait and interpret-article.
    service = _service(tmp_path)
    try:
        package = _package(service)
        result = _compile(service, package)
        processes = json.loads((Path(result["path"]) / "processes.json").read_text())
        bindings = [
            process["executor"].get("model_profile")
            for process in processes
            if process["executor"].get("mode") in GENERATIVE_MODES
        ]
        assert bindings.count("creator-model") == 2
        assert bindings.count("evaluator-model") == 2
        assert _reported_models(result["warnings"]) == ["creator-model", "evaluator-model"]
    finally:
        service.close()


# --- criterion 5: the guided preview -------------------------------------------------------

DRAFTED_MODEL = "study-model"

BOUND_PROCESSES = [
    {
        "id": "compose-message",
        "trigger": {"phase": 1, "repeat": True},
        "executor": {
            "mode": "generative",
            "model_profile": DRAFTED_MODEL,
            "parameters": {"temperature": 0.7},
        },
        "context_policy": "public",
        "prompt_ref": "compose-message",
        "openness_rationale": "What members write cannot be fixed in advance.",
        "closure_rationale": "Only the output schema is fixed.",
        "outputs": [{"artifact_type": "message", "schema_ref": "message-schema"}],
    }
]

MESSAGE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string", "minLength": 1}},
    "required": ["text"],
}


def _drafted_models() -> list[dict[str, Any]]:
    return [
        {
            "id": DRAFTED_MODEL,
            "provider": "openai-compatible",
            "model": "frozen-study-model",
            "capabilities": ["structured-output"],
            "parameters": {"temperature": 0.7},
        }
    ]


def _guided_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, bind: bool
) -> tuple[GenesisService, str, dict[str, Any]]:
    """A guided session whose experiment-design draft is pending, with its preview.

    With ``bind``, the openness stage creates a generative process bound to the
    model the experiment-design stage drafts; without it, the stock openness patch
    (one deterministic process, no model) is kept and the drafted model is unbound.
    The caller closes the service.
    """
    from tests import test_elicitation_approval as approval

    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    if bind:
        monkeypatch.setitem(
            approval.STAGE_PATCHES,
            "openness",
            [
                {"op": "replace", "path": "/openness/processes", "value": BOUND_PROCESSES},
                {
                    "op": "add",
                    "path": "/prompts/compose-message",
                    "value": "Write a message. {context}",
                },
            ],
        )
    design = [
        {"op": "replace", "path": "/protocol/time_model/end", "value": 20},
        {"op": "replace", "path": "/models/models", "value": _drafted_models()},
    ]
    if bind:
        design.append({"op": "add", "path": "/schemas/message-schema", "value": MESSAGE_SCHEMA})
    monkeypatch.setitem(approval.STAGE_PATCHES, "experiment-design", design)
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", approval.StageScriptedProvider)
    service = GenesisService(tmp_path / "workspace")
    try:
        service.create_model_profile(_profile("assistant"))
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
        preview = dict(service.preview_elicitation_stage(session_id)["pending_preview"])
        models = yaml.safe_load(preview["yaml_files"]["models.yaml"])["models"]
        assert [(m["id"], m["provider"]) for m in models] == [(DRAFTED_MODEL, "openai-compatible")]
        assert "endpoint_ref" not in models[0] or not models[0]["endpoint_ref"]
    except BaseException:
        service.close()
        raise
    return service, session_id, preview


def _bindings(preview: dict[str, Any]) -> list[tuple[str, str | None]]:
    return [
        (process["executor"]["mode"], process["executor"].get("model_profile"))
        for process in preview["candidate_form"]["processes"]
    ]


def test_the_guided_preview_reports_a_bound_model_without_a_profile_until_it_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, session_id, preview = _guided_session(tmp_path, monkeypatch, bind=True)
    try:
        assert ("generative", DRAFTED_MODEL) in _bindings(preview)
        reported = _unresolved(preview["validation"]["warnings"])
        assert len(reported) == 1, preview["validation"]["warnings"]
        [warning] = reported
        assert warning["severity"] == "warning"
        assert warning["path"] == f"/models/{DRAFTED_MODEL}"
        assert DRAFTED_MODEL in warning["message"]

        service.create_model_profile(_profile(DRAFTED_MODEL))
        fresh = service.preview_elicitation_stage(session_id)["pending_preview"]
        assert ("generative", DRAFTED_MODEL) in _bindings(fresh)
        assert _unresolved(fresh["validation"]["warnings"]) == []
    finally:
        service.close()


def test_the_guided_preview_is_quiet_for_a_drafted_model_nothing_binds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _session_id, preview = _guided_session(tmp_path, monkeypatch, bind=False)
    try:
        assert all(model is None for _mode, model in _bindings(preview)), _bindings(preview)
        assert _unresolved(preview["validation"]["warnings"]) == []
    finally:
        service.close()


# --- criterion 6: never in the build; existing studies stay quiet ---------------------------

# The base hash of clickbait_mini, as pinned in tests/test_model_binding_checked.py.
MINI_BASE_HASH = "d07c8e1f07d11f96b1c96325bbb799333ac7c977d68247869a79f98dff81c2fe"


def test_the_build_is_the_same_with_and_without_local_profiles(tmp_path: Path) -> None:
    from tests.test_model_binding_checked import BASE_HASHES

    assert BASE_HASHES["clickbait_mini"] == MINI_BASE_HASH
    bare = _service(tmp_path / "bare")
    try:
        without = _compile(bare, _package(bare))
        assert len(_unresolved(without["warnings"])) == 2
    finally:
        bare.close()
    stocked = _service(tmp_path / "stocked", ("creator-model", "evaluator-model"))
    try:
        with_profiles = _compile(stocked, _package(stocked))
        assert _unresolved(with_profiles["warnings"]) == []
    finally:
        stocked.close()
    assert without["build_hash"] == with_profiles["build_hash"] == MINI_BASE_HASH
    report_without = (Path(without["path"]) / "validation_report.json").read_text()
    report_with = (Path(with_profiles["path"]) / "validation_report.json").read_text()
    assert report_without == report_with
    assert CODE not in report_without
    manifest = (Path(without["path"]) / "build_manifest.json").read_text()
    assert CODE not in manifest


@pytest.mark.parametrize(
    ("name", "profiles"),
    [
        ("clickbait-2x2-v6", ("deepseek",)),
        ("clickbait-2x2-v5-full", ("deepseek",)),
    ],
)
def test_a_workspace_clickbait_package_with_its_profile_reports_nothing(
    tmp_path: Path, name: str, profiles: tuple[str, ...]
) -> None:
    from tests.test_model_binding_checked import BASE_HASHES

    source = WORKSPACE_SPECS / name
    if not source.is_dir():
        pytest.skip(f"{source} is not present in this checkout")
    service = _service(tmp_path, profiles)
    try:
        result = _compile(service, _package(service, source, name), f"builds/{name}")
        assert _unresolved(result["warnings"]) == []
        assert result["build_hash"] == BASE_HASHES[name]
    finally:
        service.close()


# --- criterion 7: an unreadable profile store adds nothing and fails nothing ----------------

UNREADABLE_STORES = {"malformed-json": "{not json", "not-an-object": "[1, 2, 3]"}


@pytest.mark.parametrize("store", list(UNREADABLE_STORES))
def test_compile_over_an_unreadable_profile_store_succeeds_without_the_warning(
    tmp_path: Path, store: str
) -> None:
    service = _service(tmp_path)
    try:
        package = _package(service)
        path = service.workspace / ".genesis" / "model-profiles.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(UNREADABLE_STORES[store])
        result = _compile(service, package)
        assert result["build_hash"] == MINI_BASE_HASH
        assert _unresolved(result["warnings"]) == []
    finally:
        service.close()


@pytest.mark.parametrize("store", list(UNREADABLE_STORES))
def test_the_guided_preview_over_an_unreadable_profile_store_is_produced_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: str
) -> None:
    service, session_id, _preview = _guided_session(tmp_path, monkeypatch, bind=True)
    try:
        path = service.workspace / ".genesis" / "model-profiles.json"
        path.write_text(UNREADABLE_STORES[store])
        fresh = service.preview_elicitation_stage(session_id)["pending_preview"]
        assert ("generative", DRAFTED_MODEL) in _bindings(fresh)
        assert _unresolved(fresh["validation"]["warnings"]) == []
    finally:
        service.close()
