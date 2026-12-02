"""Issue #151: a researcher's edit of a drafted section keeps the draft's evidence.

Finding E of the 2026-11-30 authoring recheck: with the openness draft pending,
an edit of ``openness.yaml`` (even resubmitting the drafted file unchanged) was
refused ``ASSISTANT_EVIDENCE_INVALID: uncovered operation '/prompts...'``,
although the draft had passed the same check. ``edit_elicitation_draft`` kept
only the draft's evidence and assumptions whose target was exactly an
operation's path, while ``validate_evidence`` also accepts a target above or
below the operation.

Every state here is reached through real answers and a scripted draft through
``draft_elicitation``; nothing is set on the session by hand.
"""

from __future__ import annotations

import json as _json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml

from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.test_elicitation_approval import StageScriptedProvider, _answer, _draft_and_approve

SPEC_ID = "drafted-edit-study"
PROMPT_TEXT = "Compose a short public message."
PROCESSES = [
    {
        "id": "compose-message",
        "executor": {"mode": "deterministic"},
        "context_policy": "public",
        "openness_rationale": "message content is the phenomenon",
    }
]
OPENNESS_OP = {"op": "replace", "path": "/openness/processes", "value": PROCESSES}
OPENNESS_EVIDENCE = {"target": "/openness/processes", "source_turns": [2]}
ADD_PROMPT_OP = {"op": "add", "path": "/prompts/compose", "value": PROMPT_TEXT}
REPLACE_PROMPTS_OP = {"op": "replace", "path": "/prompts", "value": {"compose": PROMPT_TEXT}}


class OpennessDraftProvider(StageScriptedProvider):
    """The approval suite's scripted provider, whose openness draft is set per test."""

    operations: ClassVar[list[dict[str, Any]]] = []
    evidence: ClassVar[list[dict[str, Any]]] = []
    assumptions: ClassVar[list[dict[str, Any]]] = []

    def generate(self, request) -> ProviderResponse:
        response = super().generate(request)
        if "Evaluate the researcher's most recent answer" in request.prompt:
            return response
        draft = _json.loads(response.text)
        if draft["stage_id"] == "openness":
            cls = type(self)
            draft["operations"] = list(cls.operations)
            draft["evidence"] = list(cls.evidence)
            draft["assumptions"] = list(cls.assumptions)
        text = _json.dumps(draft)
        return ProviderResponse(text, self.provider, "m", "req-draft", parsed=_json.loads(text))


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", OpennessDraftProvider)
    monkeypatch.setattr(OpennessDraftProvider, "operations", [])
    monkeypatch.setattr(OpennessDraftProvider, "evidence", [])
    monkeypatch.setattr(OpennessDraftProvider, "assumptions", [])
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": SPEC_ID, "title": "Start", "description": "draft"})
    return genesis


# --- helpers ------------------------------------------------------------------------


def _drafted_openness(
    service: GenesisService,
    *,
    operations: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    assumptions: list[dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """A session whose openness draft is accepted and previewed; its session view."""
    OpennessDraftProvider.operations = operations
    OpennessDraftProvider.evidence = evidence
    OpennessDraftProvider.assumptions = assumptions or []
    started = service.start_elicitation(
        {"specification_id": SPEC_ID, "model_profile_id": "assistant"}
    )
    session_id = str(started["session_id"])
    _answer(service, session_id)
    _draft_and_approve(service, session_id)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    _answer(service, session_id)

    service.draft_elicitation(session_id)
    view = service.preview_elicitation_stage(session_id)

    assert view["status"] == "awaiting_approval"
    assert view["pending_preview"] is not None
    assert "openness.yaml" in view["pending_preview"]["yaml_files"]
    assert view["pending_preview"]["candidate_form"]["prompts"] == {"compose": PROMPT_TEXT}
    return session_id, view


def _stored_patch(service: GenesisService, session_id: str) -> dict[str, Any] | None:
    patch = service._elicitation_store.get(session_id).pending_patch
    return None if patch is None else dict(patch)


def _drafted_section(view: dict[str, Any]) -> str:
    return str(view["pending_preview"]["yaml_files"]["openness.yaml"])


def _dump(value: Any) -> str:
    return yaml.safe_dump(value, sort_keys=False)


def _within(target: str, section: str) -> bool:
    return target == section or target.startswith(section + "/")


def _fingerprint(service: GenesisService, session_id: str) -> dict[str, Any]:
    view = service.get_elicitation(session_id)
    stage = view["stages"][view["current_stage"]]
    return {
        "status": view["status"],
        "stage_status": stage["status"],
        "review_mode": stage["review_mode"],
        "turn_count": stage["turn_count"],
        "turns": view["turns"],
        "pending_patch": _stored_patch(service, session_id),
        "pending_preview": view["pending_preview"],
        "version": service.get_specification(SPEC_ID)["version"],
    }


def _evidence_above(service: GenesisService) -> tuple[str, dict[str, Any]]:
    """Criterion 1's draft: ``add /prompts/compose`` evidenced at ``/prompts``."""
    return _drafted_openness(
        service,
        operations=[OPENNESS_OP, ADD_PROMPT_OP],
        evidence=[OPENNESS_EVIDENCE, {"target": "/prompts", "source_turns": [2]}],
    )


# --- criteria 1 to 3: the unchanged edit is accepted ---------------------------------


def test_an_unchanged_edit_is_accepted_when_prompts_evidence_sits_above_the_operation(
    service: GenesisService,
) -> None:
    """Criterion 1, the regression: on the base the edit was refused
    ``ASSISTANT_EVIDENCE_INVALID: uncovered operation '/prompts/compose'``."""
    session_id, view = _evidence_above(service)
    drafted = _drafted_section(view)

    result = service.edit_elicitation_draft(session_id, "openness.yaml", drafted)

    preview = result["pending_preview"]
    assert preview is not None
    assert yaml.safe_load(preview["yaml_files"]["openness.yaml"]) == yaml.safe_load(drafted)
    assert preview["candidate_form"]["prompts"] == {"compose": PROMPT_TEXT}
    assert result["status"] == "awaiting_approval"


def test_an_unchanged_edit_is_accepted_when_prompts_evidence_sits_below_the_operation(
    service: GenesisService,
) -> None:
    """Criterion 2: the recheck's shape, a ``/prompts`` operation evidenced below it."""
    session_id, view = _drafted_openness(
        service,
        operations=[OPENNESS_OP, REPLACE_PROMPTS_OP],
        evidence=[OPENNESS_EVIDENCE, {"target": "/prompts/compose", "source_turns": [2]}],
    )
    drafted = _drafted_section(view)

    result = service.edit_elicitation_draft(session_id, "openness.yaml", drafted)

    preview = result["pending_preview"]
    assert preview is not None
    assert yaml.safe_load(preview["yaml_files"]["openness.yaml"]) == yaml.safe_load(drafted)
    assert preview["candidate_form"]["prompts"] == {"compose": PROMPT_TEXT}


@pytest.mark.parametrize(
    ("prompt_op", "assumption_target"),
    [
        pytest.param(ADD_PROMPT_OP, "/prompts", id="assumption-above"),
        pytest.param(REPLACE_PROMPTS_OP, "/prompts/compose", id="assumption-below"),
    ],
)
def test_an_unchanged_edit_is_accepted_when_an_assumption_covers_the_prompts_operation(
    service: GenesisService, prompt_op: dict[str, Any], assumption_target: str
) -> None:
    """Criterion 3: the ``/prompts`` operation is covered by an assumption at another depth."""
    session_id, view = _drafted_openness(
        service,
        operations=[OPENNESS_OP, prompt_op],
        evidence=[OPENNESS_EVIDENCE],
        assumptions=[{"target": assumption_target, "statement": "One compose prompt."}],
    )
    drafted = _drafted_section(view)

    result = service.edit_elicitation_draft(session_id, "openness.yaml", drafted)

    preview = result["pending_preview"]
    assert preview is not None
    assert preview["candidate_form"]["prompts"] == {"compose": PROMPT_TEXT}
    patch = _stored_patch(service, session_id)
    assert patch is not None
    assert patch["assumptions"] == [
        {"target": assumption_target, "statement": "One compose prompt."}
    ]


# --- criterion 4: a changed field previews and approves -------------------------------


def test_a_changed_field_over_the_draft_previews_and_approves(service: GenesisService) -> None:
    """Criterion 4: the changed rationale and the drafted prompt both reach the package."""
    session_id, view = _evidence_above(service)
    before = service.get_specification(SPEC_ID)
    openness = yaml.safe_load(_drafted_section(view))
    openness["processes"][0]["openness_rationale"] = "edited by the researcher"

    result = service.edit_elicitation_draft(session_id, "openness.yaml", _dump(openness))

    preview = result["pending_preview"]
    previewed = yaml.safe_load(preview["yaml_files"]["openness.yaml"])
    assert previewed["processes"][0]["openness_rationale"] == "edited by the researcher"
    assert preview["candidate_form"]["prompts"] == {"compose": PROMPT_TEXT}
    assert service.get_specification(SPEC_ID)["version"] == before["version"]

    service.approve_elicitation_stage(session_id, approved_by="researcher")

    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    approved = yaml.safe_load(after["files"]["openness.yaml"])
    assert approved["processes"][0]["openness_rationale"] == "edited by the researcher"
    assert after["form"]["prompts"] == {"compose": PROMPT_TEXT}


# --- criteria 5 and 6: what the pending patch carries --------------------------------


def test_the_edit_keeps_the_draft_s_prompts_operation_and_its_covering_items(
    service: GenesisService,
) -> None:
    """Criterion 5: the draft's ``/prompts`` operation and every item that covered it
    are kept as drafted; ``/openness`` is evidenced by the edit turn alone."""
    prompts_evidence = {"target": "/prompts", "source_turns": [2]}
    prompts_assumption = {"target": "/prompts/compose", "statement": "One compose prompt."}
    openness_assumption = {
        "target": "/openness/processes/0/context_policy",
        "statement": "Public context.",
    }
    session_id, view = _drafted_openness(
        service,
        operations=[OPENNESS_OP, ADD_PROMPT_OP],
        evidence=[OPENNESS_EVIDENCE, prompts_evidence],
        assumptions=[openness_assumption, prompts_assumption],
    )
    drafted = _stored_patch(service, session_id)
    assert drafted is not None
    drafted_prompt_ops = [op for op in drafted["operations"] if _within(op["path"], "/prompts")]
    assert drafted_prompt_ops == [ADD_PROMPT_OP]

    result = service.edit_elicitation_draft(session_id, "openness.yaml", _drafted_section(view))

    turn = result["turns"][-1]
    assert turn["response_mode"] == "edited"
    assert turn["answer"].startswith("Manual edit of openness.yaml")
    patch = _stored_patch(service, session_id)
    assert patch is not None
    assert [op for op in patch["operations"] if _within(op["path"], "/prompts")] == (
        drafted_prompt_ops
    )
    assert [op["path"] for op in patch["operations"] if _within(op["path"], "/openness")] == [
        "/openness"
    ]
    assert prompts_evidence in patch["evidence"]
    assert prompts_assumption in patch["assumptions"]
    assert [item for item in patch["evidence"] if _within(item["target"], "/openness")] == [
        {"target": "/openness", "source_turns": [turn["id"]]}
    ]
    assert [item for item in patch["assumptions"] if _within(item["target"], "/openness")] == []


def test_the_edited_patch_passes_the_draft_s_own_evidence_check(service: GenesisService) -> None:
    """Criterion 6: items that cover no operation left after the edit are dropped, so
    the stored patch passes ``validate_evidence`` as it stands."""
    from genesis.elicitation import SpecificationPatch

    session_id, view = _drafted_openness(
        service,
        operations=[OPENNESS_OP, ADD_PROMPT_OP],
        evidence=[
            {"target": "/openness/processes/0", "source_turns": [2]},
            {"target": "/prompts", "source_turns": [2]},
        ],
        assumptions=[{"target": "/openness/processes", "statement": "One process."}],
    )

    service.edit_elicitation_draft(session_id, "openness.yaml", _drafted_section(view))

    stored = _stored_patch(service, session_id)
    assert stored is not None
    patch = SpecificationPatch.model_validate(stored)
    patch.validate_evidence()
    patch.validate_owned_paths(("/openness", "/prompts"))
    paths = [op.path for op in patch.operations]
    for item in (*patch.evidence, *patch.assumptions):
        assert any(
            item.target == path
            or item.target.startswith(path + "/")
            or path.startswith(item.target + "/")
            for path in paths
        ), item.target


# --- criterion 7: what an edit still refuses, over a pending draft --------------------


@pytest.mark.parametrize("filename", ["theory.yaml", "openness.yml", "openness"])
def test_an_edit_of_a_section_the_stage_does_not_own_is_still_refused(
    service: GenesisService, filename: str
) -> None:
    """Criterion 7: ``PATCH_PATH_FORBIDDEN``, and the session as it was."""
    session_id, _view = _evidence_above(service)
    before = _fingerprint(service, session_id)

    with pytest.raises(ValueError) as refused:
        service.edit_elicitation_draft(session_id, filename, "theory_family: exploratory\n")

    assert str(refused.value).startswith("PATCH_PATH_FORBIDDEN")
    assert _fingerprint(service, session_id) == before


def test_an_edit_that_is_not_a_mapping_is_still_refused(service: GenesisService) -> None:
    """Criterion 7: ``VALIDATION_ERROR``, and the session as it was."""
    session_id, _view = _evidence_above(service)
    before = _fingerprint(service, session_id)

    with pytest.raises(ValueError) as refused:
        service.edit_elicitation_draft(session_id, "openness.yaml", "- a list\n- not a mapping\n")

    assert str(refused.value).startswith("VALIDATION_ERROR")
    assert _fingerprint(service, session_id) == before
