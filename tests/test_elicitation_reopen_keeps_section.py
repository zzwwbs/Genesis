"""Issue #119: reopening an approved stage keeps its accepted sections as the draft.

Finding 4 of the 2026-11-30 heatwave end-to-end test: reopening openness cleared
the stage's clarification progress and decisions and dropped any pending patch,
so a one-field change needed a new answer, a model evaluation and a model draft.
After the change, reopening leaves the stage where a successful draft leaves it:
in review, with a pending patch of no operations over the session's base, so a
small change is one edit, a preview and an approval.

Every approved state here is reached by real answers, drafts and approvals with
the scripted fake provider, never by setting the session by hand.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from genesis.intent_check import SYSTEM as INTENT_SYSTEM
from genesis.service import GenesisService
from tests.test_elicitation_api import _profile
from tests.test_elicitation_api import client as client  # noqa: F401  (pytest fixture)
from tests.test_elicitation_approval import _answer, _draft_and_approve
from tests.test_elicitation_edit_without_draft import (
    SPEC_ID,
    DraftFailingProvider,
    _start,
)
from tests.test_elicitation_edit_without_draft import service as service  # noqa: F401

STAGES = ("study-foundation", "openness", "theory", "domain", "experiment-design")
DEPENDANTS = ("theory", "domain", "experiment-design")
KEPT = ("turn_count", "limit_reached", "asked_questions", "deferred_questions", "decision_coverage")


# --- helpers ------------------------------------------------------------------------


def _approved_through(service: GenesisService, count: int) -> str:  # noqa: F811
    """A session whose first ``count`` stages were answered, drafted and approved."""
    session_id = _start(service)
    for _stage in STAGES[:count]:
        _answer(service, session_id)
        _draft_and_approve(service, session_id)
    view = service.get_elicitation(session_id)
    for stage_id in STAGES[:count]:
        assert view["stages"][stage_id]["status"] == "approved", stage_id
    if count == len(STAGES):
        assert view["status"] == "completed"
    else:
        assert view["current_stage"] == STAGES[count]
    return session_id


def _stored(service: GenesisService, session_id: str) -> Any:  # noqa: F811
    return service._elicitation_store.get(session_id)


def _stored_patch(service: GenesisService, session_id: str) -> dict[str, Any] | None:  # noqa: F811
    patch = _stored(service, session_id).pending_patch
    return None if patch is None else dict(patch)


def _progress(service: GenesisService, session_id: str, stage_id: str) -> dict[str, Any]:  # noqa: F811
    progress = _stored(service, session_id).stages[stage_id]
    return progress.model_dump(mode="json")


def _package_bytes(service: GenesisService) -> dict[str, bytes]:  # noqa: F811
    """Every file of the specification's directory, metadata.json included."""
    directory = service._specification_dir(SPEC_ID)
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _sections(specification: dict[str, Any]) -> dict[str, Any]:
    return {name: yaml.safe_load(text) for name, text in specification["files"].items()}


def _accepted_openness(service: GenesisService) -> dict[str, Any]:  # noqa: F811
    return dict(yaml.safe_load(service.get_specification(SPEC_ID)["files"]["openness.yaml"]))


def _edited_openness(service: GenesisService) -> dict[str, Any]:  # noqa: F811
    """The accepted openness section with one field changed."""
    openness = _accepted_openness(service)
    openness["processes"][0]["openness_rationale"] = "Messages stay open-ended."
    return openness


def _dump(value: Any) -> str:
    return yaml.safe_dump(value, sort_keys=False)


# --- criteria 1 to 3: what reopening leaves ------------------------------------------


def test_reopening_leaves_the_stage_in_review_with_an_empty_pending_patch(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1, the regression: on the base the session was awaiting_answer
    with no pending patch."""
    session_id = _approved_through(service, 3)
    version = service.get_specification(SPEC_ID)["version"]
    assert service.get_elicitation(session_id)["base_specification_version"] == version

    result = service.reopen_elicitation_stage(session_id, "openness")

    assert result["current_stage"] == "openness"
    assert result["status"] == "awaiting_approval"
    assert result["stages"]["openness"]["status"] == "awaiting_approval"
    assert result["stages"]["openness"]["review_mode"] is True
    assert result["pending_preview"] is None
    patch = _stored_patch(service, session_id)
    assert patch is not None
    assert patch["stage_id"] == "openness"
    assert patch["base_specification_version"] == version
    assert patch["base_specification_version"] == result["base_specification_version"]
    assert list(patch["operations"]) == []
    assert _stored(service, session_id).pending_preview is None


def test_reopening_keeps_the_stage_s_progress_turns_and_package(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 2."""
    session_id = _approved_through(service, 3)
    progress = _progress(service, session_id, "openness")
    turns = service.get_elicitation(session_id)["turns"]
    package = _package_bytes(service)
    specification = service.get_specification(SPEC_ID)
    assert "metadata.json" in package

    result = service.reopen_elicitation_stage(session_id, "openness")

    after = _progress(service, session_id, "openness")
    for field in KEPT:
        assert after[field] == progress[field], field
    assert result["turns"] == turns
    assert _package_bytes(service) == package
    assert service.get_specification(SPEC_ID) == specification


def test_reopening_offers_the_edit_on_the_accepted_section(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3: on the base only submit_message was offered for the stage."""
    session_id = _approved_through(service, 3)
    accepted = _accepted_openness(service)

    result = service.reopen_elicitation_stage(session_id, "openness")

    actions = result["allowed_actions"]
    for action in ("edit_draft", "preview", "draft", "submit_message", "revise", "cancel"):
        assert action in actions, (action, actions)
    assert "approve" not in actions
    sections = result["editable_sections"]
    assert "openness.yaml" in sections
    assert yaml.safe_load(sections["openness.yaml"]) == accepted


# --- criterion 4: the kept draft, previewed and approved unchanged --------------------


def test_the_kept_draft_previews_and_approves_to_the_accepted_package(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 4."""
    session_id = _approved_through(service, 3)
    before = service.get_specification(SPEC_ID)
    service.reopen_elicitation_stage(session_id, "openness")

    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]

    assert previewed is not None
    assert (
        yaml.safe_load(previewed["yaml_files"]["openness.yaml"])
        == _sections(before)["openness.yaml"]
    )
    assert previewed["validation"]["errors"] == []
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    assert _sections(after) == _sections(before)


# --- criteria 5 and 6: one edit, then approval, then the dependants -------------------


def _reopen_edit_and_approve(
    service: GenesisService,  # noqa: F811
    session_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reopen openness, make one edit, approve; return the version before and the edit."""
    before = service.get_specification(SPEC_ID)
    service.reopen_elicitation_stage(session_id, "openness")
    edited = _edited_openness(service)
    turns_before = len(service.get_elicitation(session_id)["turns"])

    result = service.edit_elicitation_draft(session_id, "openness.yaml", _dump(edited))

    assert len(result["turns"]) == turns_before + 1
    turn = result["turns"][-1]
    assert turn["response_mode"] == "edited"
    patch = _stored_patch(service, session_id)
    assert patch is not None
    assert patch["operations"] == [{"op": "replace", "path": "/openness", "value": edited}]
    assert patch["evidence"] == [{"target": "/openness", "source_turns": [turn["id"]]}]
    approved = service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert approved["current_stage"] == "theory"
    return before, edited


def test_one_edit_after_reopening_is_approved_with_only_that_change(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 5: no answer and no draft call between the reopen and the approval."""
    session_id = _approved_through(service, len(STAGES))
    DraftFailingProvider.requests.clear()

    before, edited = _reopen_edit_and_approve(service, session_id)

    assert DraftFailingProvider.requests == []
    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    sections = _sections(after)
    assert sections["openness.yaml"] == edited
    for filename, value in _sections(before).items():
        if filename == "openness.yaml":
            continue
        assert sections[filename] == value, filename


def test_the_dependants_are_re_approved_and_the_session_completes_again(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6, from a completed session."""
    session_id = _approved_through(service, len(STAGES))
    _before, edited = _reopen_edit_and_approve(service, session_id)

    for index, stage_id in enumerate(DEPENDANTS):
        view = service.get_elicitation(session_id)
        assert view["current_stage"] == stage_id
        assert view["stages"][stage_id]["status"] == "needs_review"
        assert "approve" in view["allowed_actions"]
        version = service.get_specification(SPEC_ID)["version"]

        result = service.approve_elicitation_stage(session_id, approved_by="researcher")

        specification = service.get_specification(SPEC_ID)
        assert specification["version"] == version + 1, stage_id
        assert _sections(specification)["openness.yaml"] == edited, stage_id
        if index + 1 < len(DEPENDANTS):
            assert result["current_stage"] == DEPENDANTS[index + 1]
    final = service.get_elicitation(session_id)
    assert final["status"] == "completed"
    assert all(item["status"] == "approved" for item in final["stages"].values())
    specification = service.get_specification(SPEC_ID)
    assert specification["status"] == "approved"
    assert specification["approved_version"] == specification["version"]


# --- criterion 7: provider calls -----------------------------------------------------


def test_reopening_makes_no_provider_call_and_the_edit_only_the_intent_check_s(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 7."""
    session_id = _approved_through(service, 3)
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    DraftFailingProvider.requests.clear()

    service.reopen_elicitation_stage(session_id, "openness")

    assert DraftFailingProvider.requests == []
    service.edit_elicitation_draft(session_id, "openness.yaml", _dump(_edited_openness(service)))
    calls = list(DraftFailingProvider.requests)
    assert len(calls) == 1, [call.prompt[:80] for call in calls]
    assert calls[0].system == INTENT_SYSTEM


# --- criterion 8: a refused reopen ----------------------------------------------------


def test_reopening_a_stage_that_is_not_approved_is_refused_and_changes_nothing(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 8: the current stage, still clarifying, is not approved."""
    session_id = _approved_through(service, 3)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == "domain"
    assert view["stages"]["domain"]["status"] != "approved"
    stored = _stored(service, session_id).model_dump(mode="json")
    package = _package_bytes(service)

    with pytest.raises(ValueError) as refused:
        service.reopen_elicitation_stage(session_id, "domain")

    assert str(refused.value).startswith("ELICITATION_STATE_CONFLICT")
    assert service.get_elicitation(session_id) == view
    assert _stored(service, session_id).model_dump(mode="json") == stored
    assert _package_bytes(service) == package


# --- criterion 9: through the API -----------------------------------------------------


def test_the_api_reopens_edits_and_approves(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 9: reopen, one edit, approve, each 200; the version advances by one."""
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    _profile(client)
    started = client.post(
        "/elicitation/sessions",
        json={
            "specification_id": "api-study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        },
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["session_id"]
    for answer in ("A foundation answer.", "Keep messages deterministic."):
        for route, body in (
            ("messages", {"answer": answer}),
            ("draft", {}),
            ("preview", {}),
            ("approve", {"approved_by": "researcher"}),
        ):
            response = client.post(f"/elicitation/sessions/{session_id}/{route}", json=body)
            assert response.status_code == 200, (route, response.text)
    assert response.json()["current_stage"] == "theory"
    service = client.app.state.service
    before = service.get_specification("api-study")

    reopened = client.post(
        f"/elicitation/sessions/{session_id}/reopen", json={"stage_id": "openness"}
    )
    assert reopened.status_code == 200, reopened.text
    assert reopened.json()["status"] == "awaiting_approval"
    openness = yaml.safe_load(before["files"]["openness.yaml"])
    openness["processes"][0]["openness_rationale"] = "Edited through the API."
    edited = client.post(
        f"/elicitation/sessions/{session_id}/edit",
        json={
            "filename": "openness.yaml",
            "content": _dump(openness),
            "expected_version": reopened.json()["base_specification_version"],
        },
    )
    assert edited.status_code == 200, edited.text
    approved = client.post(
        f"/elicitation/sessions/{session_id}/approve", json={"approved_by": "researcher"}
    )
    assert approved.status_code == 200, approved.text

    after = service.get_specification("api-study")
    assert after["version"] == before["version"] + 1
    assert yaml.safe_load(after["files"]["openness.yaml"]) == openness
    assert approved.json()["current_stage"] == "theory"
