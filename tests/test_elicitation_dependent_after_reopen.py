"""Issue #153: a dependent stage after a reopen is edited, previewed and approved.

Finding G of the 2026-11-30 authoring recheck: after reopening openness and
approving a change, theory and domain were ``needs_review``; an edit was refused
as not draft-ready, a preview as having no pending patch, and the approval
offered on a stage never approved refused ``…was never approved…``. Only a new
message to the assistant moved them on.

After the change, a stage approved before is in review on its accepted sections
(an edit, a preview, or a re-approval with no edit); a stage never approved is
edited when its required decisions are covered, and approved only through the
reviewed patch; and every action the session offers passes its state
preconditions.

Every state here is reached by real answers, drafts, edits, reopens and
approvals with the scripted fake provider, never by setting the session by hand.
"""

from __future__ import annotations

import json as _json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from genesis.intent_check import SYSTEM as INTENT_SYSTEM
from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.test_elicitation_api import _profile
from tests.test_elicitation_api import client as client  # noqa: F401  (pytest fixture)
from tests.test_elicitation_approval import _answer
from tests.test_elicitation_edit_without_draft import SPEC_ID, DraftFailingProvider
from tests.test_elicitation_edit_without_draft import service as service  # noqa: F401
from tests.test_elicitation_reopen_keeps_section import (
    STAGES,
    _approved_through,
    _dump,
    _package_bytes,
    _reopen_edit_and_approve,
    _sections,
    _stored,
)

# A refusal for the session's or the stage's state, never acceptable for an offered action.
STATE_REFUSALS = (
    "STAGE_INCOMPLETE: the stage is not draft-ready",
    "was never approved",
    "ELICITATION_STATE_CONFLICT",
    "STAGE_INCOMPLETE: request a draft and preview",
)
DECISIONS_REFUSAL = "STAGE_INCOMPLETE: simulation-critical decisions remain unresolved: "
# Issue #253, criterion 5: a content refusal keeps its leading code and names the error.
CONTENT_REFUSAL = r"^(STAGE_INCOMPLETE|SPECIFICATION_INVALID): (?s:.*)an injected validation error"
# An actor as the package writes it back, so the written section equals the edit.
OBSERVER = {
    "id": "observer",
    "theory_role": None,
    "description": None,
    "origin": None,
    "approval": None,
}
INJECTED = {
    "code": "INJECTED_INVALID",
    "severity": "error",
    "source_file": "theory.yaml",
    "json_pointer": "/theory/theory_family",
    "message": "an injected validation error",
}


# --- helpers ------------------------------------------------------------------------


def _view(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    return service.get_elicitation(session_id)


def _snapshot(service: GenesisService, session_id: str) -> tuple[Any, dict[str, bytes]]:  # noqa: F811
    return _stored(service, session_id).model_dump(mode="json"), _package_bytes(service)


def _accepted_section(service: GenesisService, filename: str) -> dict[str, Any]:  # noqa: F811
    return dict(yaml.safe_load(service.get_specification(SPEC_ID)["files"][filename]))


def _edited_theory(service: GenesisService) -> dict[str, Any]:  # noqa: F811
    """The accepted theory section with one field changed."""
    theory = _accepted_section(service, "theory.yaml")
    theory["theory_family"] = "custom"
    return theory


def _edited_domain(service: GenesisService) -> dict[str, Any]:  # noqa: F811
    """The accepted domain section with one field changed."""
    domain = _accepted_section(service, "domain.yaml")
    domain["actors"] = [*list(domain.get("actors") or []), dict(OBSERVER)]
    return domain


EDITS: dict[str, tuple[str, Callable[[GenesisService], dict[str, Any]]]] = {
    "theory": ("theory.yaml", _edited_theory),
    "domain": ("domain.yaml", _edited_domain),
}


def _edit(service: GenesisService, session_id: str) -> tuple[dict[str, Any], dict[str, Any]]:  # noqa: F811
    """Edit the current stage's section with one field changed; return the view and the edit."""
    stage_id = _view(service, session_id)["current_stage"]
    filename, build = EDITS[stage_id]
    edited = build(service)
    return service.edit_elicitation_draft(session_id, filename, _dump(edited)), edited


def _approve(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    """Approve the current stage, previewing first when the session asks for a preview."""
    actions = _view(service, session_id)["allowed_actions"]
    if "approve" not in actions and "preview" in actions:
        service.preview_elicitation_stage(session_id)
    return service.approve_elicitation_stage(session_id, approved_by="researcher")


def _domain_clarification(self: Any, prompt: str) -> ProviderResponse:
    """The scripted clarification, its open question aimed at the domain decision."""
    reply = _CLARIFICATION(self, prompt)
    text = reply.text.replace(
        "/study/extensions/genesis.elicitation/comparison-objective", "/domain/initialization"
    )
    return ProviderResponse(text, reply.provider, "m", "req-clarify", parsed=_json.loads(text))


_CLARIFICATION = DraftFailingProvider._clarification


def _openness_reapproved(
    service: GenesisService,  # noqa: F811
    *,
    domain: str | None,
) -> str:
    """Approve the first three stages, optionally answer domain, reopen openness,
    edit and approve it. ``domain`` is ``None`` (not answered), ``"ready"`` or
    ``"clarifying"`` (one required decision left unresolved)."""
    session_id = _approved_through(service, 3)
    if domain is not None:
        original = DraftFailingProvider._clarification
        DraftFailingProvider.clarify = domain == "clarifying"
        DraftFailingProvider._clarification = _domain_clarification  # type: ignore[method-assign]
        try:
            _answer(service, session_id)
        finally:
            DraftFailingProvider.clarify = False
            DraftFailingProvider._clarification = original  # type: ignore[method-assign]
        status = _view(service, session_id)["stages"]["domain"]["status"]
        assert status == ("draft_ready" if domain == "ready" else "clarifying")
    _reopen_edit_and_approve(service, session_id)
    view = _view(service, session_id)
    assert view["current_stage"] == "theory"
    assert view["stages"]["theory"]["status"] == "needs_review"
    return session_id


def _on_theory(service: GenesisService, *, domain: str | None = None) -> str:  # noqa: F811
    """Theory, approved before, marked for review after openness was re-approved."""
    return _openness_reapproved(service, domain=domain)


def _on_never_approved_domain(
    service: GenesisService,  # noqa: F811
    *,
    covered: bool = True,
) -> str:
    """Domain, never approved, marked for review; theory re-approved with no edit."""
    session_id = _openness_reapproved(service, domain="ready" if covered else "clarifying")
    approvals = service.get_specification(SPEC_ID).get("elicitation_approvals", [])
    assert not any(item.get("stage") == "domain" for item in approvals)
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    view = _view(service, session_id)
    assert view["current_stage"] == "domain"
    assert view["stages"]["domain"]["status"] == "needs_review"
    return session_id


def _on_approved_domain(service: GenesisService) -> str:  # noqa: F811
    """From a completed session: reopen openness, edit and approve it, re-approve
    theory; domain, approved before, is marked for review."""
    session_id = _approved_through(service, len(STAGES))
    _reopen_edit_and_approve(service, session_id)
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    view = _view(service, session_id)
    assert view["current_stage"] == "domain"
    assert view["stages"]["domain"]["status"] == "needs_review"
    return session_id


@contextmanager
def _injected_inspection_error(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every package inspection reports one validation error while active."""
    from genesis.assistant import AssistantResponse, StudyAssistant

    original = StudyAssistant.inspect_package

    def inspect(self: Any, source: Any) -> Any:
        report = original(self, source)
        return AssistantResponse(
            kind=report.kind,
            valid=False,
            summary=report.summary,
            issues=[*report.issues, dict(INJECTED)],
            guidance=report.guidance,
            suggestions=report.suggestions,
        )

    with monkeypatch.context() as patched:
        patched.setattr(StudyAssistant, "inspect_package", inspect)
        patched.setattr(StudyAssistant, "validate_package", inspect)
        yield


# --- criteria 1 and 2: a stage approved before, edited ------------------------------


def test_theory_marked_for_review_is_edited_with_no_message(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1: on the base the edit was refused as not draft-ready."""
    session_id = _on_theory(service)
    turns = len(_view(service, session_id)["turns"])
    actions = _view(service, session_id)["allowed_actions"]
    assert "edit_draft" in actions, actions
    assert "theory.yaml" in _view(service, session_id)["editable_sections"]

    result, edited = _edit(service, session_id)

    assert result["current_stage"] == "theory"
    previewed = result["pending_preview"]
    assert previewed is not None
    assert yaml.safe_load(previewed["yaml_files"]["theory.yaml"]) == edited
    assert edited["theory_family"] == "custom"
    # Only the edit's own turn was recorded: no message was sent.
    assert len(result["turns"]) == turns + 1
    assert result["turns"][-1]["response_mode"] == "edited"
    # The constraint: a stage a reopen marked shows needs_review until approved.
    assert result["stages"]["theory"]["status"] == "needs_review"


def test_the_approved_edit_of_theory_writes_only_that_section(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 2."""
    session_id = _on_theory(service)
    before = service.get_specification(SPEC_ID)
    _result, edited = _edit(service, session_id)

    result = _approve(service, session_id)

    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    sections = _sections(after)
    assert sections["theory.yaml"] == edited
    for filename, value in _sections(before).items():
        if filename == "theory.yaml":
            continue
        assert sections[filename] == value, filename
    assert result["stages"]["theory"]["status"] == "approved"
    assert result["current_stage"] == "domain"


# --- criterion 3: the invalidation rules ---------------------------------------------


def test_the_approved_theory_edit_adds_no_invalidation(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3(a): no rule key of the bundled workflow lies under /theory."""
    session_id = _on_theory(service)
    invalidations = list(_view(service, session_id)["invalidations"])
    _edit(service, session_id)

    result = _approve(service, session_id)

    assert result["stages"]["theory"]["status"] == "approved"
    assert result["invalidations"] == invalidations


def test_the_approved_domain_edit_marks_its_dependants_by_the_rules(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3(b): an edit of domain covers domain.states, so experiment-design
    gains its own entry, beside the reopen's."""
    session_id = _on_approved_domain(service)
    invalidations = list(_view(service, session_id)["invalidations"])
    assert any(
        item["stage"] == "experiment-design"
        and item["reason"].startswith("Upstream stage 'openness' was reopened")
        for item in invalidations
    )
    _result, edited = _edit(service, session_id)

    result = _approve(service, session_id)

    assert result["stages"]["domain"]["status"] == "approved"
    assert _sections(service.get_specification(SPEC_ID))["domain.yaml"] == edited
    added = result["invalidations"][len(invalidations) :]
    assert result["invalidations"][: len(invalidations)] == invalidations
    assert {
        "stage": "experiment-design",
        "reason": "domain.states changed during domain revision",
        "affected_paths": ["domain.states"],
    } in added
    assert all(item["affected_paths"] == ["domain.states"] for item in added), added


def test_re_approving_domain_with_no_edit_adds_no_invalidation(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3(b), the pin: the re-approval with no edit marks nothing."""
    session_id = _on_approved_domain(service)
    invalidations = list(_view(service, session_id)["invalidations"])

    result = service.approve_elicitation_stage(session_id, approved_by="researcher")

    assert result["stages"]["domain"]["status"] == "approved"
    assert result["invalidations"] == invalidations


# --- criterion 4: preview and re-approval with no edit -------------------------------


def test_theory_previews_and_re_approves_its_accepted_sections(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 4: on the base the preview was refused as having no pending patch."""
    session_id = _on_theory(service)
    before = service.get_specification(SPEC_ID)

    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]

    assert previewed is not None
    assert (
        yaml.safe_load(previewed["yaml_files"]["theory.yaml"]) == _sections(before)["theory.yaml"]
    )
    assert _view(service, session_id)["stages"]["theory"]["status"] == "needs_review"
    result = service.approve_elicitation_stage(session_id, approved_by="researcher")
    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    assert _sections(after) == _sections(before)
    assert result["stages"]["theory"]["status"] == "approved"
    assert result["current_stage"] == "domain"


# --- criteria 5 and 6: a stage never approved ----------------------------------------


def test_never_approved_domain_is_approved_only_through_an_edit(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 5: on the base approve was offered and refused, and the edit refused."""
    session_id = _on_never_approved_domain(service)
    before = service.get_specification(SPEC_ID)
    actions = _view(service, session_id)["allowed_actions"]
    assert "approve" not in actions, actions
    assert "edit_draft" in actions, actions
    assert "domain.yaml" in _view(service, session_id)["editable_sections"]

    result, edited = _edit(service, session_id)

    assert result["pending_preview"] is not None
    assert yaml.safe_load(result["pending_preview"]["yaml_files"]["domain.yaml"]) == edited
    assert "approve" in result["allowed_actions"], result["allowed_actions"]
    assert result["stages"]["domain"]["status"] == "needs_review"
    approved = service.approve_elicitation_stage(session_id, approved_by="researcher")
    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    assert _sections(after)["domain.yaml"] == edited
    assert any(
        item.get("stage") == "domain" and item.get("revision") == after["version"]
        for item in after["elicitation_approvals"]
    )
    assert approved["stages"]["domain"]["status"] == "approved"
    assert approved["current_stage"] == "experiment-design"


def test_never_approved_domain_with_open_decisions_is_offered_only_a_message(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6."""
    session_id = _on_never_approved_domain(service, covered=False)
    view = _view(service, session_id)
    actions = view["allowed_actions"]
    for action in ("edit_draft", "preview", "approve"):
        assert action not in actions, (action, actions)
    assert "submit_message" in actions
    domain = _accepted_section(service, "domain.yaml")
    calls: dict[str, Callable[[], Any]] = {
        "edit_draft": lambda: service.edit_elicitation_draft(
            session_id, "domain.yaml", _dump({**domain, "actors": [{"id": "observer"}]})
        ),
        "preview": lambda: service.preview_elicitation_stage(session_id),
        "approve": lambda: service.approve_elicitation_stage(session_id, approved_by="researcher"),
    }
    for action, call in calls.items():
        stored, package = _snapshot(service, session_id)
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value).startswith(DECISIONS_REFUSAL), (action, str(refused.value))
        assert _snapshot(service, session_id) == (stored, package), action
    assert _view(service, session_id) == view


# --- criterion 7: what is offered passes its state preconditions ---------------------


def _theory_edited(service: GenesisService) -> str:  # noqa: F811
    session_id = _on_theory(service)
    _edit(service, session_id)
    return session_id


def _never_approved_domain_edited(service: GenesisService) -> str:  # noqa: F811
    session_id = _on_never_approved_domain(service)
    _edit(service, session_id)
    return session_id


def _approved_domain_edited(service: GenesisService) -> str:  # noqa: F811
    session_id = _on_approved_domain(service)
    _edit(service, session_id)
    return session_id


SCENARIOS: dict[str, Callable[[GenesisService], str]] = {
    "theory-approved-before": _on_theory,
    "theory-edited": _theory_edited,
    "domain-never-approved": _on_never_approved_domain,
    "domain-never-approved-edited": _never_approved_domain_edited,
    "domain-decisions-open": lambda service: _on_never_approved_domain(service, covered=False),
    "domain-approved-before": _on_approved_domain,
    "domain-approved-before-edited": _approved_domain_edited,
}
NOT_CALLED = {"submit_message", "revise", "reopen_stage", "cancel"}


def _call(service: GenesisService, session_id: str, action: str) -> Any:  # noqa: F811
    if action == "edit_draft":
        return _edit(service, session_id)
    if action == "preview":
        return service.preview_elicitation_stage(session_id)
    if action == "approve":
        return service.approve_elicitation_stage(session_id, approved_by="researcher")
    if action == "draft":
        return service.draft_elicitation(session_id)
    raise AssertionError(f"no call for offered action {action!r}")


def _fresh(service: GenesisService) -> GenesisService:  # noqa: F811
    """A second service on a new workspace, prepared as the fixture prepares one."""
    root = service.workspace.parent / f"copy-{len(list(service.workspace.parent.iterdir()))}"
    genesis = GenesisService(root)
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


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_every_offered_action_passes_its_state_preconditions(
    service: GenesisService,  # noqa: F811
    scenario: str,
) -> None:
    """Criterion 7: each offered action is called on its own copy of the scenario."""
    build = SCENARIOS[scenario]
    session_id = build(service)
    view = _view(service, session_id)
    assert view["stages"][view["current_stage"]]["status"] in {"needs_review", "awaiting_approval"}
    offered = [action for action in view["allowed_actions"] if action not in NOT_CALLED]
    refusals: list[tuple[str, str]] = []
    for action in offered:
        copy = _fresh(service)
        copy_id = build(copy)
        try:
            _call(copy, copy_id, action)
        except ValueError as exc:
            if any(marker in str(exc) for marker in STATE_REFUSALS):
                refusals.append((action, str(exc)))
    assert refusals == [], refusals


# --- criterion 8: a refusal for the package's content --------------------------------


def test_a_content_refusal_leaves_the_edit_offered(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 8."""
    session_id = _on_theory(service)
    before = service.get_specification(SPEC_ID)

    with _injected_inspection_error(monkeypatch):
        stored, package = _snapshot(service, session_id)
        with pytest.raises(ValueError, match=CONTENT_REFUSAL):
            service.approve_elicitation_stage(session_id, approved_by="researcher")
        assert _snapshot(service, session_id) == (stored, package)
        actions = _view(service, session_id)["allowed_actions"]
        assert "edit_draft" in actions, actions

    _result, edited = _edit(service, session_id)
    result = _approve(service, session_id)
    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    assert _sections(after)["theory.yaml"] == edited
    assert result["stages"]["theory"]["status"] == "approved"


# --- criterion 9: through the API -----------------------------------------------------


def test_the_api_edits_and_approves_the_dependent_stages(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 9: theory (approved before) and domain (never approved) after a reopen."""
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
    base = f"/elicitation/sessions/{session_id}"

    def post(route: str, body: dict[str, Any]) -> dict[str, Any]:
        response = client.post(f"{base}/{route}", json=body)
        assert response.status_code == 200, (route, response.text)
        return dict(response.json())

    def get() -> dict[str, Any]:
        response = client.get(base)
        assert response.status_code == 200, response.text
        return dict(response.json())

    for answer in ("A foundation answer.", "Keep messages deterministic.", "A theory answer."):
        post("messages", {"answer": answer})
        post("draft", {})
        post("preview", {})
        post("approve", {"approved_by": "researcher"})
    assert get()["current_stage"] == "domain"
    post("messages", {"answer": "A domain answer."})
    assert get()["stages"]["domain"]["status"] == "draft_ready"
    service = client.app.state.service

    def accepted(filename: str) -> dict[str, Any]:
        return dict(yaml.safe_load(service.get_specification("api-study")["files"][filename]))

    reopened = post("reopen", {"stage_id": "openness"})
    openness = accepted("openness.yaml")
    openness["processes"][0]["openness_rationale"] = "Edited through the API."
    post(
        "edit",
        {
            "filename": "openness.yaml",
            "content": _dump(openness),
            "expected_version": reopened["base_specification_version"],
        },
    )
    post("approve", {"approved_by": "researcher"})

    # Theory, approved before.
    on_theory = get()
    assert on_theory["current_stage"] == "theory"
    assert on_theory["stages"]["theory"]["status"] == "needs_review"
    assert "edit_draft" in on_theory["allowed_actions"], on_theory["allowed_actions"]
    theory = accepted("theory.yaml")
    theory["theory_family"] = "custom"
    edited = post(
        "edit",
        {
            "filename": "theory.yaml",
            "content": _dump(theory),
            "expected_version": on_theory["base_specification_version"],
        },
    )
    assert yaml.safe_load(edited["pending_preview"]["yaml_files"]["theory.yaml"]) == theory
    if "approve" not in edited["allowed_actions"]:
        post("preview", {})
    post("approve", {"approved_by": "researcher"})
    assert accepted("theory.yaml") == theory

    # Domain, never approved.
    on_domain = get()
    assert on_domain["current_stage"] == "domain"
    assert on_domain["stages"]["domain"]["status"] == "needs_review"
    assert "edit_draft" in on_domain["allowed_actions"], on_domain["allowed_actions"]
    assert "approve" not in on_domain["allowed_actions"], on_domain["allowed_actions"]
    domain = accepted("domain.yaml")
    domain["actors"] = [*list(domain.get("actors") or []), dict(OBSERVER)]
    edited = post(
        "edit",
        {
            "filename": "domain.yaml",
            "content": _dump(domain),
            "expected_version": on_domain["base_specification_version"],
        },
    )
    assert "approve" in edited["allowed_actions"], edited["allowed_actions"]
    approved = post("approve", {"approved_by": "researcher"})
    assert accepted("domain.yaml") == domain
    assert approved["current_stage"] == "experiment-design"
    approvals = service.get_specification("api-study")["elicitation_approvals"]
    assert any(item.get("stage") == "domain" for item in approvals)


# --- criterion 10: provider calls -----------------------------------------------------


def test_only_the_edits_intent_checks_call_the_provider(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 10: from the re-approval of openness to the approval of domain."""
    session_id = _on_theory(service, domain="ready")
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    DraftFailingProvider.requests.clear()

    edits = 0
    for stage_id in ("theory", "domain"):
        assert _view(service, session_id)["current_stage"] == stage_id
        _edit(service, session_id)
        edits += 1
        result = _approve(service, session_id)
        assert result["stages"][stage_id]["status"] == "approved", stage_id

    calls = list(DraftFailingProvider.requests)
    assert all(call.system == INTENT_SYSTEM for call in calls), [call.prompt[:80] for call in calls]
    assert len(calls) == edits


# --- criterion 11: the stage status a reopen marks -----------------------------------


def test_the_dependent_stages_show_needs_review_until_approved(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11, a pin: the marked stages show needs_review until approved."""
    session_id = _on_theory(service, domain="ready")
    view = _view(service, session_id)
    assert view["stages"]["theory"]["status"] == "needs_review"
    assert view["stages"]["domain"]["status"] == "needs_review"
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    view = _view(service, session_id)
    assert view["stages"]["theory"]["status"] == "approved"
    assert view["stages"]["domain"]["status"] == "needs_review"
