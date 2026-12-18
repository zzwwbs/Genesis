"""A version's response schema is checked on the raw reply, not a pydantic dump.

Issue #175 round 1 review, finding 1: the local contract check validated
``AssistantEvaluation.model_dump()``. For a non-consequential ambiguity without
a ``decision_id`` the dump carries ``decision_id: null`` while the bundled
contract types that field as a string and requires it, so a reply the base
accepts was newly refused. The check now runs against the raw payload, with the
pydantic models deciding which fields are required and nullable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.providers import ProviderResponse
from genesis.service import GenesisService

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
DECISIONS = ("focal-question", "simulation-boundary", "comparison-objective")
PROFILE = {
    "id": "assistant",
    "provider": "openai-compatible",
    "base_url": "https://example.test/v1",
    "model": "scripted-model",
    "api_key_env": "GENESIS_FAKE_KEY",
}


class ScriptedProvider:
    provider = "scripted"
    ambiguities: list[dict[str, Any]] = []

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: Any) -> Any:
        if "Evaluate the researcher's most recent answer" in request.prompt:
            payload: dict[str, Any] = {
                "status": "ready_to_draft",
                "summary": "Stage settled.",
                "evidence": [{"claim": "The researcher answered.", "source_turns": [1]}],
                "decision_coverage": [
                    {"decision_id": decision, "status": "covered", "evidence_turns": [1]}
                    for decision in DECISIONS
                ],
                "ambiguities": [dict(item) for item in type(self).ambiguities],
            }
        else:
            payload = {}
        text = json.dumps(payload)
        return ProviderResponse(text, self.provider, "scripted-model", "req-1", parsed=payload)


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", ScriptedProvider)
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(PROFILE)
    return genesis


@pytest.mark.parametrize(
    "ambiguity",
    [
        {
            "id": "minor-note",
            "question": "A note?",
            "reason": "Only a note.",
            "consequential": False,
        },
        {
            "id": "minor-note",
            "question": "A note?",
            "reason": "Only a note.",
            "consequential": False,
            "decision_id": None,
        },
    ],
)
def test_a_non_consequential_ambiguity_without_a_decision_id_is_accepted(
    service: GenesisService, ambiguity: dict[str, Any]
) -> None:
    ScriptedProvider.ambiguities = [ambiguity]
    session = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    view = service.submit_elicitation_message(
        str(session["session_id"]), "The study asks how groups form."
    )
    assert view["status"] == "awaiting_approval"


def test_a_whole_package_that_is_gone_is_named_as_an_unknown_version(tmp_path: Path) -> None:
    """A session whose workflow package has gone is refused by version, not id.

    Issue #175 round 1 review, non-blocking suggestion: the guarantee says every
    action whose recorded version is not held is refused with
    ``WORKFLOW_VERSION_UNKNOWN``, whether the version or the whole package went.
    """
    from genesis.elicitation import WorkflowRegistry

    registry = WorkflowRegistry(tmp_path / "workflows")
    with pytest.raises(ValueError, match="^WORKFLOW_VERSION_UNKNOWN"):
        registry.get("removed-study", "1")
