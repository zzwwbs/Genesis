"""The elicitation assistant's request format on its two calls.

Issue #78 (second part of ``elicitation-schema-enforced``, pilot finding 7)
and issue #115 (``elicitation-draft-format``, finding 1 of the 2026-11-30
heatwave test): when GENESIS adds the assistant's ``response_format`` (the
provider reports ``structured_output`` and the profile sets none), the
evaluation call sends ``json_schema`` built from ``AssistantEvaluation``, and
the draft call sends ``{"type": "json_object"}``. The draft call does not send
the ``SpecificationPatch`` schema as ``json_schema``: a patch's operation values
are free-form, and a provider fitting them to the patch schema mangled nested
content. The schema is still given in the draft prompt and the reply is still
validated against it. A generic HTTP 400 to the evaluation's schema is retried
once with ``{"type": "json_object"}`` and the attempt's entry in
``last_assistant_attempts`` records ``degraded_parameters``; a 400 to the
draft's ``json_object`` is not re-sent with the same body and records no
degradation. An explicit ``response_format``, and the intent check's and
read-back's requests, are unchanged.

The request parameters are read from a recording provider fake installed in
place of ``OpenAICompatibleProvider``, as ``_repair_test_service`` in
``tests/test_elicitation_conversation.py`` does. The request bodies and the 400
paths use the real provider built by ``_elicitation_provider`` against a faked
``providers._OPENER.open`` that captures each request's JSON body, as
``tests/test_study_schema_request.py`` does. Retry waits are made zero.
"""

from __future__ import annotations

import io
import json
import urllib.error
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.providers import ProviderCapabilities, ProviderResponse
from genesis.service import GenesisService

KEY_ENV = "GENESIS_ELICITATION_SCHEMA_TEST_API_KEY"
GEMINI_400 = json.dumps(
    [
        {
            "error": {
                "code": 400,
                "message": "Invalid JSON payload received.",
                "status": "INVALID_ARGUMENT",
            }
        }
    ]
).encode()
JSON_OBJECT = {"type": "json_object"}
FOUNDATION_DECISIONS = ("focal-question", "simulation-boundary", "comparison-objective")
EVALUATION_MARKER = "Evaluate the researcher's most recent answer"
INTENT_MARKER = "What the researcher said, in their own words"
READBACK_MARKER = "Compiled package declarations"


def _ready_evaluation() -> str:
    return json.dumps(
        {
            "status": "ready_to_draft",
            "summary": "The foundation is sufficiently specified.",
            "evidence": [{"claim": "Researcher supplied the scope.", "source_turns": [1]}],
            "decision_coverage": [
                {"decision_id": decision_id, "status": "covered", "evidence_turns": [1]}
                for decision_id in FOUNDATION_DECISIONS
            ],
            "ambiguities": [],
        }
    )


def _patch() -> str:
    return json.dumps(
        {
            "stage_id": "study-foundation",
            "base_specification_version": 1,
            "operations": [{"op": "replace", "path": "/study/title", "value": "Scoped study"}],
            "evidence": [{"target": "/study/title", "source_turns": [1]}],
            "assumptions": [],
            "unresolved_questions": [],
            "affected_checklist_items": [],
        }
    )


def _evaluation_format() -> dict[str, Any]:
    from genesis.elicitation import AssistantEvaluation

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "AssistantEvaluation",
            "schema": AssistantEvaluation.model_json_schema(),
        },
    }


def _start(genesis: GenesisService) -> str:
    session = genesis.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    return str(session["session_id"])


# -- The recording fake: request parameters ----------------------------------


def _recording_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    responses: list[str],
    *,
    capabilities: Callable[[], ProviderCapabilities] | None = None,
    parameters: dict[str, Any] | None = None,
) -> tuple[GenesisService, Any]:
    """Copy of ``_repair_test_service`` with a ``capabilities()`` the test controls."""

    class RecordingProvider:
        provider = "recording"

        def __init__(self) -> None:
            self.responses = list(responses)
            self.requests: list[Any] = []

        def capabilities(self) -> ProviderCapabilities:
            if capabilities is None:
                return ProviderCapabilities(structured_output=True)
            return capabilities()

        def generate(self, request: Any) -> ProviderResponse:
            self.requests.append(request)
            text = self.responses.pop(0)
            return ProviderResponse(text, self.provider, "m", f"req-{len(self.requests)}")

    provider = RecordingProvider()
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", lambda **_kwargs: provider)
    genesis = GenesisService(tmp_path / "workspace")
    profile: dict[str, Any] = {
        "id": "assistant",
        "provider": "openai-compatible",
        "base_url": "https://example.test/v1",
        "model": "m",
        "api_key_env": "GENESIS_FAKE_KEY",
    }
    if parameters is not None:
        profile["parameters"] = parameters
    genesis.create_model_profile(profile)
    genesis.create_specification(
        {"id": "study", "title": "Cooperation study", "description": "draft"}
    )
    return genesis, provider


def test_evaluation_requests_carry_the_assistant_evaluation_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genesis, provider = _recording_service(
        tmp_path, monkeypatch, ["not json", '{"status":', _ready_evaluation()]
    )
    try:
        result = genesis.submit_elicitation_message(_start(genesis), "A scoped study.")
        assert len(result["turns"]) == 1
        assert len(provider.requests) == 3
        for request in provider.requests:
            assert request.parameters["response_format"] == _evaluation_format()
            assert "strict" not in request.parameters["response_format"]["json_schema"]
    finally:
        genesis.close()


def test_draft_requests_carry_json_object_not_the_patch_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #115 criterion 1: the first draft attempt and each repair attempt.
    genesis, provider = _recording_service(
        tmp_path,
        monkeypatch,
        [_ready_evaluation(), '{"stage_id":', "not json", _patch()],
    )
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        result = genesis.draft_elicitation(session_id)
        assert result["status"] == "awaiting_approval"
        assert len(provider.requests) == 4
        assert provider.requests[0].parameters["response_format"] == _evaluation_format()
        for request in provider.requests[1:]:
            assert request.parameters["response_format"] == JSON_OBJECT
            assert "json_schema" not in request.parameters["response_format"]
            assert "json_schema" not in request.parameters
    finally:
        genesis.close()


def _resolve(schema: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    if ref is None:
        return node
    assert ref.startswith("#/$defs/"), ref
    return dict(schema["$defs"][ref.removeprefix("#/$defs/")])


def test_evaluation_schema_constrains_the_checklist_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genesis, provider = _recording_service(tmp_path, monkeypatch, [_ready_evaluation()])
    try:
        genesis.submit_elicitation_message(_start(genesis), "A scoped study.")
        response_format = provider.requests[0].parameters["response_format"]
        assert response_format["type"] == "json_schema"
        schema = response_format["json_schema"]["schema"]
        updates = schema["properties"]["checklist_updates"]
        update = _resolve(schema, updates["items"])
        status = _resolve(schema, update["properties"]["proposed_status"])
        assert sorted(status["enum"]) == sorted(
            ["unresolved", "partial", "complete", "not_applicable"]
        )
    finally:
        genesis.close()


def _no_structured_output() -> ProviderCapabilities:
    return ProviderCapabilities(structured_output=False)


def _capabilities_raise() -> ProviderCapabilities:
    raise ValueError("capabilities unknown")


@pytest.mark.parametrize(
    "capabilities",
    [_no_structured_output, _capabilities_raise],
    ids=["structured-output-false", "capabilities-raise"],
)
def test_no_format_is_added_outside_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capabilities: Callable[[], ProviderCapabilities],
) -> None:
    genesis, provider = _recording_service(
        tmp_path,
        monkeypatch,
        [_ready_evaluation(), _patch()],
        capabilities=capabilities,
        parameters={"temperature": 0.3},
    )
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        genesis.draft_elicitation(session_id)
        assert len(provider.requests) == 2
        for request in provider.requests:
            assert dict(request.parameters) == {"temperature": 0.3}
    finally:
        genesis.close()


def test_explicit_format_and_other_parameters_are_sent_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genesis, provider = _recording_service(
        tmp_path,
        monkeypatch,
        [_ready_evaluation(), _patch()],
        parameters={"temperature": 0.3, "response_format": {"type": "json_object"}},
    )
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        genesis.draft_elicitation(session_id)
        assert len(provider.requests) == 2
        for request in provider.requests:
            assert dict(request.parameters) == {
                "temperature": 0.3,
                "response_format": {"type": "json_object"},
            }
    finally:
        genesis.close()


def test_other_profile_parameters_are_sent_beside_the_added_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #115 criterion 2: beside the evaluation's schema and the draft's json_object.
    genesis, provider = _recording_service(
        tmp_path,
        monkeypatch,
        [_ready_evaluation(), "not json", _patch()],
        parameters={"temperature": 0.3},
    )
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        genesis.draft_elicitation(session_id)
        assert dict(provider.requests[0].parameters) == {
            "temperature": 0.3,
            "response_format": _evaluation_format(),
        }
        assert len(provider.requests) == 3
        for request in provider.requests[1:]:
            assert dict(request.parameters) == {
                "temperature": 0.3,
                "response_format": JSON_OBJECT,
            }
    finally:
        genesis.close()


# -- The real provider with a faked opener: request bodies -------------------


class _Response:
    status = 200

    def __init__(self, content: str) -> None:
        self._body = json.dumps(
            {
                "id": "chatcmpl-elicitation",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            }
        ).encode()

    def read(self, amt: int | None = None) -> bytes:
        return self._body if amt is None else self._body[:amt]

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


Step = str | tuple[int, bytes]


def _kind(body: dict[str, Any]) -> str:
    text = "\n".join(str(message.get("content", "")) for message in body.get("messages", []))
    if INTENT_MARKER in text:
        return "intent"
    if READBACK_MARKER in text:
        return "readback"
    if EVALUATION_MARKER in text:
        return "evaluation"
    return "draft"


def _opener(
    monkeypatch: pytest.MonkeyPatch, steps: dict[str, Sequence[Step]]
) -> list[dict[str, Any]]:
    """Answer each request with the next step for its kind; the last step repeats.

    The kind is read from the request's messages (evaluation, draft, intent or
    readback). A ``str`` step is a 200 reply with that content; an
    ``(status, body)`` step is an ``HTTPError``. Returns every captured body,
    in order.
    """
    monkeypatch.setattr(providers, "retry_wait", lambda *_args, **_kwargs: 0.0)
    bodies: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        body = json.loads(request.data or b"{}")
        bodies.append(body)
        kind = _kind(body)
        counts[kind] = counts.get(kind, 0) + 1
        sequence = steps[kind]
        step = sequence[min(counts[kind], len(sequence)) - 1]
        if isinstance(step, str):
            return _Response(step)
        status, error_body = step
        raise urllib.error.HTTPError(
            request.full_url,
            status,
            "Refused",
            None,  # type: ignore[arg-type]
            io.BytesIO(error_body),
        )

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return bodies


def _real_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    parameters: dict[str, Any] | None = None,
) -> GenesisService:
    monkeypatch.setenv(KEY_ENV, "test-key")
    genesis = GenesisService(tmp_path / "workspace")
    profile: dict[str, Any] = {
        "id": "assistant",
        "provider": "openai-compatible",
        "base_url": "https://example.test/v1",
        "model": "assistant-model-v1",
        "api_key_env": KEY_ENV,
    }
    if parameters is not None:
        profile["parameters"] = parameters
    genesis.create_model_profile(profile)
    genesis.create_specification(
        {"id": "study", "title": "Cooperation study", "description": "draft"}
    )
    return genesis


def _replaced(body: dict[str, Any], value: Any) -> dict[str, Any]:
    return {**body, "response_format": value}


def test_rejected_schema_falls_back_to_json_object_and_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, {"evaluation": [(400, GEMINI_400), _ready_evaluation()]})
    genesis = _real_service(tmp_path, monkeypatch)
    try:
        result = genesis.submit_elicitation_message(_start(genesis), "A scoped study.")
        assert len(result["turns"]) == 1
        assert result["status"] == "awaiting_approval"
        assert len(bodies) == 2
        assert bodies[0]["response_format"] == _evaluation_format()
        assert bodies[1] == _replaced(bodies[0], JSON_OBJECT)
        attempts = result["last_assistant_attempts"]
        assert len(attempts) == 1
        assert attempts[0]["status"] == "valid"
        assert attempts[0]["degraded_parameters"] == ["response_format"]
    finally:
        genesis.close()


def test_rejected_draft_json_object_is_not_resent_and_not_recorded_as_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #115 criterion 6: the draft's added json_object has no other
    # format to fall back to, so a 400 fails the draft as unavailable.
    bodies = _opener(
        monkeypatch,
        {"evaluation": [_ready_evaluation()], "draft": [(400, GEMINI_400), _patch()]},
    )
    genesis = _real_service(tmp_path, monkeypatch)
    try:
        session_id = _start(genesis)
        answered = genesis.submit_elicitation_message(session_id, "A scoped study.")
        assert "degraded_parameters" not in answered["last_assistant_attempts"][0]
        before = genesis.get_elicitation(session_id)
        with pytest.raises(ValueError, match="ASSISTANT_UNAVAILABLE"):
            genesis.draft_elicitation(session_id)
        drafts = [body for body in bodies if _kind(body) == "draft"]
        assert len(drafts) == 1
        assert drafts[0]["response_format"] == JSON_OBJECT
        failed = genesis.get_elicitation(session_id)
        attempts = failed["last_assistant_attempts"]
        assert len(attempts) == 1
        assert attempts[0]["status"] == "unavailable"
        assert "degraded_parameters" not in attempts[0]
        assert set(attempts[0]) == {"attempt", "status", "error"}
        assert failed["status"] == before["status"]
        assert (
            failed["stages"]["study-foundation"]["status"]
            == before["stages"]["study-foundation"]["status"]
        )
        assert genesis._elicitation_store.get(session_id).pending_patch is None
    finally:
        genesis.close()


def test_a_repair_after_a_degraded_call_asks_for_the_schema_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(
        monkeypatch,
        {"evaluation": [(400, GEMINI_400), "not json", _ready_evaluation()]},
    )
    genesis = _real_service(tmp_path, monkeypatch)
    try:
        result = genesis.submit_elicitation_message(_start(genesis), "A scoped study.")
        assert len(result["turns"]) == 1
        assert len(bodies) == 3
        assert bodies[0]["response_format"] == _evaluation_format()
        assert bodies[1]["response_format"] == JSON_OBJECT
        assert bodies[2]["response_format"] == _evaluation_format()
        attempts = result["last_assistant_attempts"]
        assert [entry["status"] for entry in attempts] == ["invalid", "valid"]
        assert attempts[0]["degraded_parameters"] == ["response_format"]
        assert "degraded_parameters" not in attempts[1]
    finally:
        genesis.close()


def test_exhausted_attempts_record_each_attempts_own_degradation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Attempt 1 degrades and is invalid; attempt 2 is invalid without
    # degrading; attempt 3 degrades and is invalid.
    bodies = _opener(
        monkeypatch,
        {
            "evaluation": [
                (400, GEMINI_400),
                "not json",
                "still not json",
                (400, GEMINI_400),
                '{"status":',
            ]
        },
    )
    genesis = _real_service(tmp_path, monkeypatch)
    try:
        session_id = _start(genesis)
        with pytest.raises(ValueError, match="ASSISTANT_OUTPUT_INVALID"):
            genesis.submit_elicitation_message(session_id, "A scoped study.")
        assert len(bodies) == 5
        assert [body["response_format"] for body in bodies] == [
            _evaluation_format(),
            JSON_OBJECT,
            _evaluation_format(),
            _evaluation_format(),
            JSON_OBJECT,
        ]
        failed = genesis.get_elicitation(session_id)
        assert failed["status"] == "awaiting_answer"
        assert failed["turns"] == []
        attempts = failed["last_assistant_attempts"]
        assert [entry["status"] for entry in attempts] == ["invalid", "invalid", "invalid"]
        assert attempts[0]["degraded_parameters"] == ["response_format"]
        assert "degraded_parameters" not in attempts[1]
        assert attempts[2]["degraded_parameters"] == ["response_format"]
    finally:
        genesis.close()


def test_fallback_rejected_too_leaves_the_answer_awaited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, {"evaluation": [(400, GEMINI_400)]})
    genesis = _real_service(tmp_path, monkeypatch)
    try:
        session_id = _start(genesis)
        with pytest.raises(ValueError, match="ASSISTANT_UNAVAILABLE"):
            genesis.submit_elicitation_message(session_id, "A scoped study.")
        assert len(bodies) == 2
        assert bodies[0]["response_format"] == _evaluation_format()
        assert bodies[1] == _replaced(bodies[0], JSON_OBJECT)
        failed = genesis.get_elicitation(session_id)
        assert failed["status"] == "awaiting_answer"
        assert failed["turns"] == []
        attempts = failed["last_assistant_attempts"]
        assert len(attempts) == 1
        assert attempts[0]["status"] == "unavailable"
        assert set(attempts[0]) == {"attempt", "status", "error"}
    finally:
        genesis.close()


def test_explicit_format_is_sent_unchanged_and_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, {"evaluation": [(400, GEMINI_400), _ready_evaluation()]})
    genesis = _real_service(
        tmp_path, monkeypatch, parameters={"response_format": {"type": "json_object"}}
    )
    try:
        session_id = _start(genesis)
        with pytest.raises(ValueError, match="ASSISTANT_UNAVAILABLE"):
            genesis.submit_elicitation_message(session_id, "A scoped study.")
        assert len(bodies) == 1
        assert bodies[0]["response_format"] == {"type": "json_object"}
        failed = genesis.get_elicitation(session_id)
        assert failed["status"] == "awaiting_answer"
        assert failed["turns"] == []
        assert [entry["status"] for entry in failed["last_assistant_attempts"]] == ["unavailable"]
    finally:
        genesis.close()


def test_intent_check_request_is_unchanged_and_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    bodies = _opener(
        monkeypatch,
        {
            "evaluation": [_ready_evaluation()],
            "draft": [_patch()],
            "intent": [(400, GEMINI_400), json.dumps({"findings": []})],
        },
    )
    genesis = _real_service(tmp_path, monkeypatch)
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        genesis.draft_elicitation(session_id)
        genesis.preview_elicitation_stage(session_id)
        intent = [body for body in bodies if _kind(body) == "intent"]
        assert len(intent) == 1
        assert "response_format" not in intent[0]
        parameters = {
            key: value for key, value in intent[0].items() if key not in {"model", "messages"}
        }
        assert parameters == {"temperature": 0.1}
        check = genesis.get_elicitation(session_id)["pending_preview"]["intent_check"]
        assert check["status"] == "unavailable"
    finally:
        genesis.close()


def test_readback_request_is_unchanged_and_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, {"readback": [(400, GEMINI_400), "A reading."]})
    genesis = _real_service(tmp_path, monkeypatch)
    try:
        build = genesis.workspace / "builds" / "b1"
        build.mkdir(parents=True)
        (build / "build_manifest.json").write_text(json.dumps({"build_hash": "abc123"}))
        with pytest.raises(ValueError, match="PROVIDER_HTTP"):
            genesis.readback_build("builds/b1", model_profile_id="assistant")
        assert len(bodies) == 1
        assert _kind(bodies[0]) == "readback"
        assert "response_format" not in bodies[0]
        parameters = {
            key: value for key, value in bodies[0].items() if key not in {"model", "messages"}
        }
        assert parameters == {"temperature": 0.1}
    finally:
        genesis.close()
