"""The elicitation draft call asks for ``json_object``, not the patch schema.

Issue #115 (``elicitation-draft-format``, finding 1 of the 2026-11-30 heatwave
end-to-end test). When GENESIS adds the draft call's ``response_format`` (the
provider reports ``structured_output`` and the profile sets none), it sends
``{"type": "json_object"}``. Under the ``SpecificationPatch`` ``json_schema``,
whose operation ``value`` is unconstrained, Gemini mangled nested values. The
draft prompt still carries the schema as text, an explicit profile
``response_format`` still wins on both calls, and a nested operation value
reaches the pending patch intact.

The harnesses are the ones in ``tests/test_elicitation_schema_request.py``:
the recording fake for request parameters and prompts, and the real provider
against a faked ``providers._OPENER.open`` for request bodies. Criterion 7
reaches the stages owning ``/openness`` and ``/schemas`` by approving the
earlier stages as ``tests/test_elicitation_approval.py`` does.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.service import GenesisService
from tests.test_elicitation_approval import STAGE_DECISIONS, STAGE_PATCHES
from tests.test_elicitation_schema_request import (
    GEMINI_400,
    JSON_OBJECT,
    _evaluation_format,
    _kind,
    _opener,
    _patch,
    _ready_evaluation,
    _real_service,
    _recording_service,
    _Response,
    _start,
)

PATCH_SCHEMA_FILE = (
    Path(__file__).resolve().parents[1]
    / "workflows"
    / "three-layer-study"
    / "schemas"
    / "specification-patch.schema.json"
)
REPAIR_MARKER = "Respond with ONLY one corrected JSON object matching this schema:\n"
EXPLICIT_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "ResearcherChosen",
        "schema": {"type": "object", "properties": {"anything": {"type": "string"}}},
    },
}


def _patch_schema_text() -> str:
    return json.dumps(json.loads(PATCH_SCHEMA_FILE.read_text()), indent=2)


def _parameters(body: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in body.items() if key not in {"model", "messages"}}


# -- Criterion 1: the draft body through the real provider -------------------


def test_every_draft_body_carries_json_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(
        monkeypatch,
        {"evaluation": [_ready_evaluation()], "draft": ["not json", '{"stage_id":', _patch()]},
    )
    genesis = _real_service(tmp_path, monkeypatch, parameters={"temperature": 0.3})
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        result = genesis.draft_elicitation(session_id)
        assert result["status"] == "awaiting_approval"
        evaluations = [body for body in bodies if _kind(body) == "evaluation"]
        drafts = [body for body in bodies if _kind(body) == "draft"]
        assert len(evaluations) == 1
        assert evaluations[0]["response_format"] == _evaluation_format()
        assert len(drafts) == 3
        for body in drafts:
            assert body["response_format"] == JSON_OBJECT
            assert "json_schema" not in body
            assert _parameters(body) == {"temperature": 0.3, "response_format": JSON_OBJECT}
        attempts = result["last_assistant_attempts"]
        assert [entry["status"] for entry in attempts] == ["invalid", "invalid", "valid"]
        assert all("degraded_parameters" not in entry for entry in attempts)
    finally:
        genesis.close()


# -- Criterion 3: the schema is still asked for in the prompt ----------------


def test_draft_and_repair_prompts_still_carry_the_patch_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genesis, provider = _recording_service(
        tmp_path, monkeypatch, [_ready_evaluation(), "not json", _patch()]
    )
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        genesis.draft_elicitation(session_id)
        assert len(provider.requests) == 3
        schema_text = _patch_schema_text()
        first, repair = provider.requests[1].prompt, provider.requests[2].prompt
        assert "## Response schema\n" + schema_text in first
        assert REPAIR_MARKER + schema_text in repair
    finally:
        genesis.close()


# -- Criterion 5: an explicit format wins on both calls ----------------------


@pytest.mark.parametrize(
    "explicit",
    [EXPLICIT_SCHEMA_FORMAT, JSON_OBJECT],
    ids=["json-schema", "json-object"],
)
def test_explicit_profile_format_is_sent_unchanged_on_both_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: dict[str, Any]
) -> None:
    genesis, provider = _recording_service(
        tmp_path,
        monkeypatch,
        [_ready_evaluation(), "not json", _patch()],
        parameters={"temperature": 0.3, "response_format": explicit},
    )
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        genesis.draft_elicitation(session_id)
        assert len(provider.requests) == 3
        for request in provider.requests:
            assert dict(request.parameters) == {"temperature": 0.3, "response_format": explicit}
    finally:
        genesis.close()


@pytest.mark.parametrize(
    "explicit",
    [EXPLICIT_SCHEMA_FORMAT, JSON_OBJECT],
    ids=["json-schema", "json-object"],
)
def test_explicit_profile_format_refused_on_the_draft_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: dict[str, Any]
) -> None:
    bodies = _opener(
        monkeypatch,
        {"evaluation": [_ready_evaluation()], "draft": [(400, GEMINI_400), _patch()]},
    )
    genesis = _real_service(tmp_path, monkeypatch, parameters={"response_format": explicit})
    try:
        session_id = _start(genesis)
        genesis.submit_elicitation_message(session_id, "A scoped study.")
        with pytest.raises(ValueError, match="ASSISTANT_UNAVAILABLE"):
            genesis.draft_elicitation(session_id)
        drafts = [body for body in bodies if _kind(body) == "draft"]
        assert len(drafts) == 1
        assert drafts[0]["response_format"] == explicit
        attempts = genesis.get_elicitation(session_id)["last_assistant_attempts"]
        assert [entry["status"] for entry in attempts] == ["unavailable"]
        assert "degraded_parameters" not in attempts[0]
    finally:
        genesis.close()


# -- Criterion 7: a nested value reaches the pending patch -------------------

NESTED_PROCESSES = [
    {
        "id": "observe-feed",
        "executor": {"mode": "deterministic", "parameters": {"function": "observe"}},
        "context_policy": "public",
    },
    {
        "id": "compose-message",
        "actors": {"source": "population.members", "id_field": "id", "fan_out": True},
        "trigger": {"phase": 1, "repeat": True},
        "dependencies": {"after": ["observe-feed"]},
        "executor": {
            "mode": "generative",
            "model_profile": "study-model",
            "parameters": {"temperature": 0.7, "stop": ["\n\n", "END"]},
        },
        "context_policy": "public",
        "prompt_ref": "compose-message",
        "openness_rationale": "What members write cannot be fixed in advance.",
        "outputs": [{"artifact_type": "message", "schema_ref": "message-schema"}],
    },
]

NESTED_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "minLength": 1},
        "tone": {"type": "string", "enum": ["calm", "urgent"]},
        "mentions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"member_id": {"type": "string"}, "weight": {"type": "number"}},
                "required": ["member_id"],
            },
        },
    },
    "required": ["text", "tone"],
}

NESTED_OPERATIONS = {
    "openness": [{"op": "replace", "path": "/openness/processes", "value": NESTED_PROCESSES}],
    "experiment-design": [
        {"op": "replace", "path": "/protocol/time_model/end", "value": 20},
        {"op": "add", "path": "/schemas/message-schema", "value": NESTED_SCHEMA},
    ],
}


def _stage_aware_opener(monkeypatch: pytest.MonkeyPatch, nested_stage: str) -> list[dict[str, Any]]:
    """Answer each evaluation and draft for the stage its prompt names.

    The draft for ``nested_stage`` carries the nested operations; every other
    stage drafts the patch ``tests/test_elicitation_approval.py`` approves.
    """
    monkeypatch.setattr(providers, "retry_wait", lambda *_args, **_kwargs: 0.0)
    bodies: list[dict[str, Any]] = []

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        body = json.loads(request.data or b"{}")
        bodies.append(body)
        prompt = "\n".join(str(message.get("content", "")) for message in body["messages"])
        kind = _kind(body)
        if kind == "evaluation":
            match = re.search(r"## Current stage\n.* — ([a-z0-9-]+)", prompt)
            stage_id = match.group(1) if match else "study-foundation"
            turn_match = re.search(r"Pending researcher turn: (\d+)", prompt)
            turn = int(turn_match.group(1)) if turn_match else 1
            return _Response(
                json.dumps(
                    {
                        "status": "ready_to_draft",
                        "summary": "Stage settled.",
                        "evidence": [{"claim": "Answer accepted.", "source_turns": [turn]}],
                        "decision_coverage": [
                            {"decision_id": decision, "status": "covered", "evidence_turns": [turn]}
                            for decision in STAGE_DECISIONS[stage_id]
                        ],
                        "ambiguities": [],
                    }
                )
            )
        assert kind == "draft", kind
        stage_match = re.search(r"## Stage: .*\(([a-z0-9-]+)\)", prompt)
        assert stage_match is not None
        stage_id = stage_match.group(1)
        base_match = re.search(r"Base specification version: (\d+)", prompt)
        base = int(base_match.group(1)) if base_match else 1
        operations = (
            NESTED_OPERATIONS[stage_id] if stage_id == nested_stage else STAGE_PATCHES[stage_id]
        )
        return _Response(
            json.dumps(
                {
                    "stage_id": stage_id,
                    "base_specification_version": base,
                    "operations": operations,
                    "evidence": [
                        {"target": operation["path"], "source_turns": [1]}
                        for operation in operations
                    ],
                    "assumptions": [],
                    "unresolved_questions": [],
                    "affected_checklist_items": [],
                }
            )
        )

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return bodies


def _reach_stage(genesis: GenesisService, session_id: str, stage_id: str) -> None:
    while genesis.get_elicitation(session_id)["current_stage"] != stage_id:
        genesis.submit_elicitation_message(session_id, "An answer.")
        genesis.draft_elicitation(session_id)
        genesis.preview_elicitation_stage(session_id)
        genesis.approve_elicitation_stage(session_id, approved_by="researcher")


def _draft_nested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_id: str
) -> tuple[GenesisService, str, list[dict[str, Any]]]:
    bodies = _stage_aware_opener(monkeypatch, stage_id)
    genesis = _real_service(tmp_path, monkeypatch)
    session_id = _start(genesis)
    _reach_stage(genesis, session_id, stage_id)
    genesis.submit_elicitation_message(session_id, "An answer.")
    bodies.clear()
    genesis.draft_elicitation(session_id)
    return genesis, session_id, bodies


def _stored_values(genesis: GenesisService, session_id: str) -> dict[str, Any]:
    pending = genesis._elicitation_store.get(session_id).pending_patch
    assert pending is not None
    return {operation["path"]: operation["value"] for operation in pending["operations"]}


def test_nested_process_reaches_the_pending_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genesis, session_id, bodies = _draft_nested(tmp_path, monkeypatch, "openness")
    try:
        assert genesis.get_elicitation(session_id)["status"] == "awaiting_approval"
        assert len(bodies) == 1
        assert bodies[0]["response_format"] == JSON_OBJECT
        values = _stored_values(genesis, session_id)
        assert values["/openness/processes"] == NESTED_PROCESSES
    finally:
        genesis.close()


def test_nested_json_schema_reaches_the_pending_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genesis, session_id, bodies = _draft_nested(tmp_path, monkeypatch, "experiment-design")
    try:
        assert genesis.get_elicitation(session_id)["status"] == "awaiting_approval"
        assert len(bodies) == 1
        assert bodies[0]["response_format"] == JSON_OBJECT
        values = _stored_values(genesis, session_id)
        assert values["/schemas/message-schema"] == NESTED_SCHEMA
    finally:
        genesis.close()
