"""The experiment-design draft offers the session's own model profile as the default binding.

Issue #157 (finding I of the 2026-11-30 authoring recheck): on a Gemini session the
experiment-design draft wrote ``model: gpt-4.1-mini``, the model of the embedded
models template, because the draft request never named the session's profile.

The draft request of the stage that owns ``/models`` must carry a section that
names the session profile's id as the ``endpoint_ref`` to write, its provider and
its model, and says that this is the default binding unless the researcher's
answers name another model or profile. Nothing else of the stored profile (no
credential, endpoint, timeout, pool or echo pattern) reaches the request.

Requests are built as in ``tests/test_guided_prompts_wire_the_study.py``: through
``create_model_profile``, ``start_elicitation`` and
``GenesisService._assemble_draft_request``, with no provider call.

What the tests read, after normalising case, backticks, asterisks, YAML comment
markers, quotes and whitespace:

- the section's distinctive phrases: "default binding" and "unless the researcher";
- each value as ``<key><up to 8 non-alphanumeric characters><value>``, so
  ``endpoint_ref: assistant``, ``endpoint_ref = assistant`` or
  ``endpoint_ref`: `assistant`` all match, for the keys ``endpoint_ref``,
  ``provider`` and ``model``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from genesis.elicitation import ElicitationAssistant, ElicitationTurn, WorkflowRegistry
from genesis.service import GenesisService

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
WORKFLOW_ID = "three-layer-study"
MODELS_STAGE = "experiment-design"
OTHER_STAGES = ("study-foundation", "openness", "theory", "domain")

SECTION_PHRASES: tuple[str, ...] = ("default binding", "unless the researcher")
DISTINCTIVE_PHRASE = "default binding"

ASSISTANT_PROFILE = {
    "id": "assistant",
    "provider": "openai-compatible",
    "base_url": "https://example.test/v1",
    "model": "scripted-model",
    "api_key_env": "GENESIS_FAKE_KEY",
}

SECRET_KEY = "fixture-unshareable-credential-zq7-4491"
SECRET_ENV = "GENESIS_GEMINI_PRIVATE_KEY_ENV"
SECRET_HOST = "gemini-gateway.private-endpoint.test"
SECRET_TIMEOUT = 173.25
GEMINI_PROFILE = {
    "id": "gemini-flash",
    "provider": "openai-compatible",
    "base_url": f"https://{SECRET_HOST}/v1beta/openai",
    "model": "gemini-2.5-flash",
    "api_key_env": SECRET_ENV,
    "api_key": SECRET_KEY,
    "timeout": SECRET_TIMEOUT,
}

POOL_PATH = "pools/private-answer-pool-8812.json"
ECHO_PATTERN = r"ECHOMARK-(\w+)-zz"
POOL_PROFILE = {
    "id": "pooled",
    "provider": "answer-pool",
    "model": "pooled-model",
    "pool": POOL_PATH,
    "echo": {"summary": ECHO_PATTERN},
}


def _normalise(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        while stripped.startswith("#"):
            stripped = stripped[1:].strip()
        lines.append(stripped)
    joined = " ".join(lines)
    for mark in ("`", "*", '"', "'", "’", "‘"):
        joined = joined.replace(mark, "")
    return re.sub(r"\s+", " ", joined).lower()


def _names(text: str, key: str, value: str) -> bool:
    pattern = (
        re.escape(key.lower()) + r"[^a-z0-9]{0,8}" + re.escape(value.lower()) + r"(?![a-z0-9.-])"
    )
    return re.search(pattern, _normalise(text)) is not None


def _has_section(text: str) -> bool:
    normalised = _normalise(text)
    return all(phrase in normalised for phrase in SECTION_PHRASES)


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    monkeypatch.delenv(SECRET_ENV, raising=False)
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(ASSISTANT_PROFILE)
    genesis.create_specification({"id": "study", "title": "Heatwave study", "description": "draft"})
    return genesis


def _session(service: GenesisService, stage_id: str, profile_id: str = "assistant"):
    session = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": profile_id,
            "researcher_id": "researcher",
        }
    )
    stored = service._elicitation_engine.require_session(session["session_id"])
    stored.current_stage = stage_id
    stored.turns = [
        ElicitationTurn(
            id=1,
            stage_id=stage_id,
            question="Opening question?",
            answer="A researcher answer for this stage.",
        )
    ]
    return stored


def _draft(service: GenesisService, stored, stage_id: str) -> str:
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID)
    return service._assemble_draft_request(stored, workflow, workflow.stage(stage_id))


def _evaluation(stored, stage_id: str) -> str:
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID)
    return ElicitationAssistant().assemble_evaluation_request(
        workflow,
        workflow.stage(stage_id),
        stored,
        pending_answer="Another researcher answer.",
        clarification_state={"turns_used": 1, "turns_remaining": 5},
    )


def _rewrite_store(service: GenesisService, content: str) -> None:
    service._model_profiles_path().write_text(content)


# --- Criterion 1 -----------------------------------------------------------------


def test_draft_names_the_session_profile_as_the_default_binding(service: GenesisService) -> None:
    stored = _session(service, MODELS_STAGE)
    request = _draft(service, stored, MODELS_STAGE)
    assert _has_section(request), f"section phrases {SECTION_PHRASES} missing"
    assert _names(request, "endpoint_ref", "assistant")
    assert _names(request, "provider", "openai-compatible")
    assert _names(request, "model", "scripted-model")


# --- Criterion 2 -----------------------------------------------------------------


def test_draft_names_a_second_profile_and_not_the_first(service: GenesisService) -> None:
    service.create_model_profile(GEMINI_PROFILE)
    stored = _session(service, MODELS_STAGE, "gemini-flash")
    request = _draft(service, stored, MODELS_STAGE)
    assert _has_section(request)
    assert _names(request, "endpoint_ref", "gemini-flash")
    assert _names(request, "model", "gemini-2.5-flash")
    assert _names(request, "provider", "openai-compatible")
    assert not _names(request, "endpoint_ref", "assistant")


# --- Criterion 3 -----------------------------------------------------------------


def test_draft_carries_no_credential_or_endpoint_of_the_profile(service: GenesisService) -> None:
    service.create_model_profile(GEMINI_PROFILE)
    stored = _session(service, MODELS_STAGE, "gemini-flash")
    request = _draft(service, stored, MODELS_STAGE)
    assert _has_section(request)
    assert _names(request, "endpoint_ref", "gemini-flash")
    lowered = request.lower()
    for secret in (SECRET_KEY, SECRET_ENV, SECRET_HOST, str(SECRET_TIMEOUT), "private-endpoint"):
        assert secret.lower() not in lowered, f"draft request carries {secret!r}"


def test_draft_carries_no_pool_or_echo_of_an_answer_pool_profile(
    service: GenesisService,
) -> None:
    service.create_model_profile(POOL_PROFILE)
    stored = _session(service, MODELS_STAGE, "pooled")
    request = _draft(service, stored, MODELS_STAGE)
    assert _has_section(request)
    assert _names(request, "endpoint_ref", "pooled")
    assert _names(request, "model", "pooled-model")
    lowered = request.lower()
    for secret in (POOL_PATH, "private-answer-pool-8812", ECHO_PATTERN, "echomark"):
        assert secret.lower() not in lowered, f"draft request carries {secret!r}"


# --- Criterion 4 -----------------------------------------------------------------


def test_draft_offers_neither_the_template_model_nor_the_default_profile(
    service: GenesisService,
) -> None:
    stored = _session(service, MODELS_STAGE)
    request = _draft(service, stored, MODELS_STAGE)
    assert "gpt-4.1-mini" not in request.lower()
    assert not _names(request, "endpoint_ref", "default")


# --- Criterion 5 -----------------------------------------------------------------


def _assert_built_without_section(service: GenesisService, stored) -> None:
    request = _draft(service, stored, MODELS_STAGE)
    assert not _has_section(request)
    assert DISTINCTIVE_PHRASE not in _normalise(request)
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID)
    stage = workflow.stage(MODELS_STAGE)
    assert workflow.instructions_text().strip() in request
    assert stage.instructions.strip() in request
    for relpath in stage.templates.values():
        template = (WORKFLOWS / WORKFLOW_ID / relpath).read_text()
        assert template in request, f"template {relpath} missing"
    assert "## Canonical schemas" in request


def _profiles_without_model(service: GenesisService, model: object) -> str:
    profiles = json.loads(service._model_profiles_path().read_text())
    if model is None:
        profiles["assistant"].pop("model", None)
    else:
        profiles["assistant"]["model"] = model
    return json.dumps(profiles)


@pytest.mark.parametrize(
    "breakage",
    [
        "profile-removed",
        "invalid-json",
        "not-an-object",
        "no-model",
        "empty-model",
    ],
)
def test_unreadable_profile_omits_the_section_and_raises_nothing(
    service: GenesisService, breakage: str
) -> None:
    stored = _session(service, MODELS_STAGE)
    if breakage == "profile-removed":
        content = json.dumps({})
    elif breakage == "invalid-json":
        content = "{ this is not json"
    elif breakage == "not-an-object":
        content = json.dumps([ASSISTANT_PROFILE])
    elif breakage == "no-model":
        content = _profiles_without_model(service, None)
    else:
        content = _profiles_without_model(service, "")
    _rewrite_store(service, content)
    _assert_built_without_section(service, stored)


def test_store_read_error_omits_the_section_and_raises_nothing(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = _session(service, MODELS_STAGE)

    def unreadable(self: GenesisService) -> dict:
        raise OSError("profile store unreadable")

    monkeypatch.setattr(GenesisService, "_load_model_profiles", unreadable)
    _assert_built_without_section(service, stored)


def test_store_that_is_a_directory_omits_the_section_and_raises_nothing(
    service: GenesisService,
) -> None:
    stored = _session(service, MODELS_STAGE)
    path = service._model_profiles_path()
    path.unlink()
    path.mkdir()
    _assert_built_without_section(service, stored)


# --- Criterion 6 -----------------------------------------------------------------


@pytest.mark.parametrize("stage_id", OTHER_STAGES)
def test_other_stage_drafts_carry_no_section(service: GenesisService, stage_id: str) -> None:
    stored = _session(service, stage_id)
    request = _draft(service, stored, stage_id)
    assert DISTINCTIVE_PHRASE not in _normalise(request)
    assert not _names(request, "endpoint_ref", "assistant")


def test_experiment_design_evaluation_carries_no_section(service: GenesisService) -> None:
    stored = _session(service, MODELS_STAGE)
    request = _evaluation(stored, MODELS_STAGE)
    assert DISTINCTIVE_PHRASE not in _normalise(request)
    assert not _names(request, "endpoint_ref", "assistant")


def test_experiment_design_evaluation_no_longer_offers_the_template_model(
    service: GenesisService,
) -> None:
    stored = _session(service, MODELS_STAGE)
    request = _evaluation(stored, MODELS_STAGE)
    assert "gpt-4.1-mini" not in request.lower()


# --- Constraint: building the request writes nothing -----------------------------


def test_building_the_draft_does_not_write_the_profile_store(service: GenesisService) -> None:
    service.create_model_profile(GEMINI_PROFILE)
    stored = _session(service, MODELS_STAGE, "gemini-flash")
    path = service._model_profiles_path()
    before = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns
    profile_id = stored.model_profile_id
    _draft(service, stored, MODELS_STAGE)
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == before_mtime
    assert stored.model_profile_id == profile_id
