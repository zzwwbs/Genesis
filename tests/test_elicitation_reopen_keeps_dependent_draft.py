"""Issue #267: a reopen keeps the pending draft of the stage the session is on.

Finding W of the guided rechecks: the domain was awaiting approval after a
feedback round when its refusal required reopening openness. The reopen marked
the domain ``needs_review`` and replaced the session's one pending patch with
openness's empty reopen patch, so the domain's draft was lost and the domain
was answered again from the start.

After the change, the reopen holds the domain's draft for the domain in the same
session write that replaces the pending patch, and the stage advance that makes
the domain current again restores it: awaiting approval, ``needs_review``, its
base moved to the session's current version, with no preview stored.

The field that holds kept drafts is the Developer's to name and shape, so these
tests find a held draft by its content: a patch-shaped mapping anywhere in the
saved session other than its pending patch and preview.

Every state here is reached by real answers, drafts, edits, reopens and
approvals with the scripted fake provider, never by setting the session by hand.
The exception is criterion 8, which loads a session saved without the new field.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from genesis.elicitation import ElicitationSessionStore
from genesis.intent_check import SYSTEM as INTENT_SYSTEM
from genesis.service import GenesisService
from tests.test_elicitation_api import _profile
from tests.test_elicitation_api import client as client  # noqa: F401  (pytest fixture)
from tests.test_elicitation_approval import _answer
from tests.test_elicitation_dependent_after_reopen import (
    NOT_CALLED,
    OBSERVER,
    STATE_REFUSALS,
    _call,
    _domain_clarification,
    _fresh,
    _injected_inspection_error,
)
from tests.test_elicitation_edit_without_draft import SPEC_ID, DraftFailingProvider
from tests.test_elicitation_edit_without_draft import service as service  # noqa: F401
from tests.test_elicitation_reopen_keeps_section import (
    STAGES,
    _approved_through,
    _dump,
    _edited_openness,
    _package_bytes,
    _sections,
    _stored,
)

# The fields of a session as the previous code saved it (dev at 8cc4cc2).
PREVIOUS_SESSION_FIELDS = (
    "session_id",
    "specification_id",
    "workflow_id",
    "workflow_version",
    "model_profile_id",
    "researcher_id",
    "current_stage",
    "status",
    "base_specification_version",
    "current_question",
    "current_suggestions",
    "stages",
    "turns",
    "pending_patch",
    "pending_preview",
    "last_assistant_attempts",
    "invalidations",
    "created_at",
    "updated_at",
)
# Where a held draft is never looked for: the live patch and preview, and the
# session's history, which records edits as text and attempts as raw replies.
NOT_HELD = ("pending_patch", "pending_preview", "turns", "last_assistant_attempts")
CONTENT = ("operations", "evidence", "assumptions")


# --- helpers ------------------------------------------------------------------------


def _view(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    return service.get_elicitation(session_id)


def _patches_in(value: Any) -> list[dict[str, Any]]:
    """Every patch-shaped mapping (one with ``operations``) nested in ``value``."""
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if "operations" in value and isinstance(value["operations"], list):
            found.append(value)
        for item in value.values():
            found.extend(_patches_in(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_patches_in(item))
    return found


def _held_in(dumped: dict[str, Any]) -> list[dict[str, Any]]:
    """The drafts a saved session holds outside its pending patch and preview."""
    held: list[dict[str, Any]] = []
    for key, value in dumped.items():
        if key in NOT_HELD:
            continue
        held.extend(_patches_in(value))
    return held


def _held(service: GenesisService, session_id: str) -> list[dict[str, Any]]:  # noqa: F811
    return _held_in(_stored(service, session_id).model_dump(mode="json"))


def _content(patch: dict[str, Any]) -> dict[str, Any]:
    return {key: patch.get(key) for key in CONTENT}


def _held_for_domain(held: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [patch for patch in held if patch.get("stage_id", "domain") == "domain"]


def _pending(service: GenesisService, session_id: str) -> dict[str, Any] | None:  # noqa: F811
    patch = _stored(service, session_id).pending_patch
    return None if patch is None else dict(patch)


def _edited_domain_draft(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    """The pending domain draft's section with one more actor than any fresh draft has."""
    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]
    domain = dict(yaml.safe_load(previewed["yaml_files"]["domain.yaml"]))
    # Each actor as the package writes it back, so the written section equals the edit.
    actors = [{**OBSERVER, **actor} for actor in domain.get("actors") or []]
    domain["actors"] = [*actors, {**OBSERVER, "id": f"observer-{len(actors)}"}]
    return domain


def _edit_domain(
    service: GenesisService,  # noqa: F811
    session_id: str,
    domain: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Edit the pending domain draft once; return the edited section and the patch."""
    edited = domain if domain is not None else _edited_domain_draft(service, session_id)
    service.edit_elicitation_draft(session_id, "domain.yaml", _dump(edited))
    patch = _pending(service, session_id)
    assert patch is not None
    assert patch["stage_id"] == "domain"
    assert patch["operations"] == [{"op": "replace", "path": "/domain", "value": edited}]
    return edited, patch


def _domain_drafted(
    service: GenesisService,  # noqa: F811
    domain: Callable[[GenesisService, str], dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Study-foundation, openness and theory approved; the domain answered, drafted
    to awaiting_approval and edited once. Returns the session, the edited section
    and the domain's patch."""
    session_id = _approved_through(service, 3)
    _answer(service, session_id)
    drafted = service.draft_elicitation(session_id)
    assert drafted["current_stage"] == "domain"
    assert drafted["status"] == "awaiting_approval"
    edited, patch = _edit_domain(
        service, session_id, None if domain is None else domain(service, session_id)
    )
    view = _view(service, session_id)
    assert view["status"] == "awaiting_approval"
    assert view["stages"]["domain"]["status"] == "awaiting_approval"
    return session_id, edited, patch


def _reopened(
    service: GenesisService,  # noqa: F811
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """The fixture of criteria 1-6: the drafted, edited domain, then openness reopened."""
    session_id, edited, patch = _domain_drafted(service)
    service.reopen_elicitation_stage(session_id, "openness")
    return session_id, edited, patch


def _approve(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    """Approve the current stage, previewing first when the session asks for a preview."""
    actions = _view(service, session_id)["allowed_actions"]
    if "approve" not in actions and "preview" in actions:
        service.preview_elicitation_stage(session_id)
    return service.approve_elicitation_stage(session_id, approved_by="researcher")


def _approve_openness_with_an_edit(
    service: GenesisService,  # noqa: F811
    session_id: str,
    openness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Edit the reopened openness once and approve it; return the edit."""
    assert _view(service, session_id)["current_stage"] == "openness"
    edited = openness if openness is not None else _edited_openness(service)
    service.edit_elicitation_draft(session_id, "openness.yaml", _dump(edited))
    result = _approve(service, session_id)
    assert result["current_stage"] == "theory"
    return edited


def _reapprove_theory(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    view = _view(service, session_id)
    assert view["current_stage"] == "theory"
    assert view["stages"]["theory"]["status"] == "needs_review"
    return service.approve_elicitation_stage(session_id, approved_by="researcher")


def _restored(
    service: GenesisService,  # noqa: F811
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Criterion 2's state: openness approved with one edit, theory re-approved,
    the session back on the domain. Returns the session, the domain edit, the
    domain's patch and the openness edit."""
    session_id, edited, patch = _reopened(service)
    openness = _approve_openness_with_an_edit(service, session_id)
    _reapprove_theory(service, session_id)
    return session_id, edited, patch, openness


def _assert_restored(
    service: GenesisService,  # noqa: F811
    session_id: str,
    patch: dict[str, Any],
) -> None:
    view = _view(service, session_id)
    assert view["current_stage"] == "domain"
    assert view["status"] == "awaiting_approval"
    assert view["stages"]["domain"]["status"] == "needs_review"
    stored = _stored(service, session_id)
    pending = _pending(service, session_id)
    assert pending is not None, "the domain's draft was not restored"
    assert pending["stage_id"] == "domain"
    assert _content(pending) == _content(patch)
    assert pending["base_specification_version"] == stored.base_specification_version
    assert stored.base_specification_version == service.get_specification(SPEC_ID)["version"]
    assert stored.pending_preview is None
    assert _held_for_domain(_held(service, session_id)) == []


def _record_saves(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every session file written from now on, as it was read back after the save."""
    saves: list[dict[str, Any]] = []
    original = ElicitationSessionStore._save

    def _save(self: ElicitationSessionStore) -> None:
        original(self)
        path = self._path
        if path is not None and path.exists():
            saves.append(json.loads(path.read_text()))

    monkeypatch.setattr(ElicitationSessionStore, "_save", _save)
    return saves


def _store_path(service: GenesisService) -> Path:  # noqa: F811
    path = service._elicitation_store._path
    assert path is not None
    return Path(path)


# --- criterion 1: the reopen keeps the draft -----------------------------------------


def test_the_reopen_holds_the_domain_s_draft_unchanged(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1, the regression: on the base the reopen kept nothing of the draft."""
    session_id, _edited, patch = _domain_drafted(service)
    version = service.get_specification(SPEC_ID)["version"]

    result = service.reopen_elicitation_stage(session_id, "openness")

    assert result["current_stage"] == "openness"
    assert result["status"] == "awaiting_approval"
    assert result["stages"]["domain"]["status"] == "needs_review"
    assert result["stages"]["openness"]["status"] == "awaiting_approval"
    reopen_patch = _pending(service, session_id)
    assert reopen_patch is not None
    assert reopen_patch["stage_id"] == "openness"
    assert reopen_patch["base_specification_version"] == version
    assert list(reopen_patch["operations"]) == []
    held = _held_for_domain(_held(service, session_id))
    assert [_content(item) for item in held] == [_content(patch)]


# --- criterion 2: the restore --------------------------------------------------------


def test_the_session_returns_to_the_domain_with_its_draft_at_the_current_base(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 2: on the base the domain was awaiting_answer with no pending patch."""
    session_id, _edited, patch = _domain_drafted(service)
    DraftFailingProvider.requests.clear()

    service.reopen_elicitation_stage(session_id, "openness")
    _approve_openness_with_an_edit(service, session_id)
    version = service.get_specification(SPEC_ID)["version"]
    assert version > patch["base_specification_version"]
    result = _reapprove_theory(service, session_id)

    assert result["current_stage"] == "domain"
    assert result["status"] == "awaiting_approval"
    assert result["stages"]["domain"]["status"] == "needs_review"
    assert result["pending_preview"] is None
    _assert_restored(service, session_id, patch)
    # Neither the reopen nor the restore called the provider (the intent check is off).
    assert DraftFailingProvider.requests == []


# --- criterion 3: the restored draft against the revised upstream --------------------


def test_the_restored_draft_previews_on_the_revised_openness_and_approves(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 3."""
    session_id, edited, patch, openness = _restored(service)
    _assert_restored(service, session_id, patch)
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    DraftFailingProvider.requests.clear()

    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]

    assert previewed is not None
    assert previewed["validation"]["errors"] == []
    assert yaml.safe_load(previewed["yaml_files"]["openness.yaml"]) == openness
    assert yaml.safe_load(previewed["yaml_files"]["domain.yaml"]) == edited
    assert previewed["intent_check"]["status"] not in {"not_run", "disabled"}
    assert any(call.system == INTENT_SYSTEM for call in DraftFailingProvider.requests)

    before = service.get_specification(SPEC_ID)
    approved = service.approve_elicitation_stage(session_id, approved_by="researcher")

    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    sections = _sections(after)
    assert sections["domain.yaml"] == edited
    assert sections["openness.yaml"] == openness
    assert approved["stages"]["domain"]["status"] == "approved"
    assert approved["current_stage"] == "experiment-design"
    assert _held_for_domain(_held(service, session_id)) == []


def test_the_restored_draft_s_preview_reads_the_revised_package(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3: the preview's current form is the package after openness's edit."""
    session_id, _edited, _patch, openness = _restored(service)

    result = service.preview_elicitation_stage(session_id)

    previewed = result["pending_preview"]
    assert previewed["base_package_version"] == service.get_specification(SPEC_ID)["version"]
    rationale = openness["processes"][0]["openness_rationale"]
    # The editable form is flat by canonical field, not keyed by section file.
    assert previewed["candidate_form"]["processes"][0]["openness_rationale"] == rationale


# --- criterion 4: a draft the revised openness no longer supports --------------------


def _domain_naming_compose_message(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    """The drafted domain section with an update declared by openness's process."""
    domain = _edited_domain_draft(service, session_id)
    domain["states"] = [{"id": "posts", "value_type": "integer"}]
    domain["updates"] = [{"state": "posts", "op": "increment", "declared_by": "compose-message"}]
    return domain


def _openness_renaming_compose_message(service: GenesisService) -> dict[str, Any]:  # noqa: F811
    openness = _edited_openness(service)
    assert openness["processes"][0]["id"] == "compose-message"
    openness["processes"][0]["id"] = "write-message"
    return openness


def test_a_restored_draft_naming_a_removed_process_is_refused_as_its_operations_are(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 4: the restored draft's error is the one its operations report on
    the revised package, its approval is refused as theirs is, and it stays
    pending and editable."""
    session_id, edited, patch = _domain_drafted(service, _domain_naming_compose_message)
    service.reopen_elicitation_stage(session_id, "openness")
    _approve_openness_with_an_edit(service, session_id, _openness_renaming_compose_message(service))
    _reapprove_theory(service, session_id)
    _assert_restored(service, session_id, patch)
    package = _package_bytes(service)

    restored_errors = service.preview_elicitation_stage(session_id)["pending_preview"][
        "validation"
    ]["errors"]
    assert any(
        "compose-message" in str(error.get("message")) and "no such process" in error["message"]
        for error in restored_errors
    ), restored_errors
    with pytest.raises(ValueError) as restored_refusal:
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert _package_bytes(service) == package
    pending = _pending(service, session_id)
    assert pending is not None
    assert _content(pending) == _content(patch)
    assert "edit_draft" in _view(service, session_id)["allowed_actions"]

    # A draft with the same operations on the same revised package.
    _edit_domain(service, session_id, edited)
    same_errors = service.preview_elicitation_stage(session_id)["pending_preview"]["validation"][
        "errors"
    ]
    assert restored_errors == same_errors
    with pytest.raises(ValueError) as same_refusal:
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert str(restored_refusal.value) == str(same_refusal.value)
    assert _package_bytes(service) == package
    assert _view(service, session_id)["stages"]["domain"]["status"] == "needs_review"


# --- criterion 5: what is offered on the restored domain ----------------------------


def _on_restored_domain(service: GenesisService) -> str:  # noqa: F811
    session_id, _edited, _patch, _openness = _restored(service)
    return session_id


def test_every_action_offered_on_the_restored_domain_passes_its_state_preconditions(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 5: each offered action is called on its own copy of the state."""
    session_id = _on_restored_domain(service)
    view = _view(service, session_id)
    assert view["current_stage"] == "domain"
    assert view["stages"]["domain"]["status"] == "needs_review"
    actions = view["allowed_actions"]
    assert "edit_draft" in actions, actions
    assert "approve" in actions, actions
    offered = [action for action in actions if action not in NOT_CALLED]
    refusals: list[tuple[str, str]] = []
    for action in offered:
        copy = _fresh(service)
        copy_id = _on_restored_domain(copy)
        try:
            _call(copy, copy_id, action)
        except ValueError as exc:
            if any(marker in str(exc) for marker in STATE_REFUSALS):
                refusals.append((action, str(exc)))
    assert refusals == [], refusals


def test_the_api_restores_previews_and_approves_the_domain_draft(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 5, through the HTTP API."""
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
    drafted = post("draft", {})
    assert drafted["status"] == "awaiting_approval"
    previewed = post("preview", {})["pending_preview"]
    domain = dict(yaml.safe_load(previewed["yaml_files"]["domain.yaml"]))
    actors = [{**OBSERVER, **actor} for actor in domain.get("actors") or []]
    domain["actors"] = [*actors, dict(OBSERVER)]
    post(
        "edit",
        {
            "filename": "domain.yaml",
            "content": _dump(domain),
            "expected_version": drafted["base_specification_version"],
        },
    )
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
    assert get()["current_stage"] == "theory"
    post("approve", {"approved_by": "researcher"})

    on_domain = get()
    assert on_domain["current_stage"] == "domain"
    assert on_domain["status"] == "awaiting_approval"
    assert on_domain["stages"]["domain"]["status"] == "needs_review"
    assert "edit_draft" in on_domain["allowed_actions"], on_domain["allowed_actions"]
    assert "approve" in on_domain["allowed_actions"], on_domain["allowed_actions"]
    restored = post("preview", {})["pending_preview"]
    assert yaml.safe_load(restored["yaml_files"]["domain.yaml"]) == domain
    assert yaml.safe_load(restored["yaml_files"]["openness.yaml"]) == openness
    assert restored["validation"]["errors"] == []
    approved = post("approve", {"approved_by": "researcher"})
    assert approved["stages"]["domain"]["status"] == "approved"
    assert approved["current_stage"] == "experiment-design"
    assert accepted("domain.yaml") == domain
    assert accepted("openness.yaml") == openness


# --- criterion 6: further reopens ----------------------------------------------------


def test_a_second_reopen_before_the_domain_is_reached_keeps_its_draft(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6: openness reopened again while the session is on theory."""
    session_id, _edited, patch = _reopened(service)
    _approve_openness_with_an_edit(service, session_id)
    assert _view(service, session_id)["current_stage"] == "theory"

    service.reopen_elicitation_stage(session_id, "openness")

    held = _held_for_domain(_held(service, session_id))
    assert [_content(item) for item in held] == [_content(patch)]
    _approve(service, session_id)
    _reapprove_theory(service, session_id)
    _assert_restored(service, session_id, patch)


def test_the_edited_restored_draft_is_the_one_restored_after_the_next_reopen(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6: never the older draft."""
    session_id, _edited, first, _openness = _restored(service)
    _assert_restored(service, session_id, first)
    newer_section = _edited_domain_draft(service, session_id)
    _newer, newer = _edit_domain(service, session_id, newer_section)
    assert _content(newer) != _content(first)

    service.reopen_elicitation_stage(session_id, "openness")

    held = _held_for_domain(_held(service, session_id))
    assert [_content(item) for item in held] == [_content(newer)]
    _approve(service, session_id)
    _reapprove_theory(service, session_id)
    _assert_restored(service, session_id, newer)


# --- criterion 7: a dependent stage with no draft, as today (pins) ------------------


def test_a_clarifying_domain_is_restored_with_no_draft_as_today(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 7, a pin: nothing pending at the reopen, nothing restored."""
    session_id = _approved_through(service, 3)
    original = DraftFailingProvider._clarification
    DraftFailingProvider.clarify = True
    DraftFailingProvider._clarification = _domain_clarification  # type: ignore[method-assign]
    try:
        _answer(service, session_id)
    finally:
        DraftFailingProvider.clarify = False
        DraftFailingProvider._clarification = original  # type: ignore[method-assign]
    assert _view(service, session_id)["stages"]["domain"]["status"] == "clarifying"
    assert _pending(service, session_id) is None

    service.reopen_elicitation_stage(session_id, "openness")
    _approve_openness_with_an_edit(service, session_id)
    _reapprove_theory(service, session_id)

    view = _view(service, session_id)
    assert view["current_stage"] == "domain"
    assert view["status"] == "awaiting_answer"
    assert view["stages"]["domain"]["status"] == "needs_review"
    assert _pending(service, session_id) is None
    assert _held(service, session_id) == []


def test_a_reopen_from_a_completed_session_re_approves_the_domain_as_today(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 7, a pin: an approved domain is re-approved from its accepted sections."""
    session_id = _approved_through(service, len(STAGES))
    accepted = _sections(service.get_specification(SPEC_ID))["domain.yaml"]

    service.reopen_elicitation_stage(session_id, "openness")
    _approve_openness_with_an_edit(service, session_id)
    _reapprove_theory(service, session_id)

    view = _view(service, session_id)
    assert view["current_stage"] == "domain"
    assert view["status"] == "awaiting_answer"
    assert view["stages"]["domain"]["status"] == "needs_review"
    assert _pending(service, session_id) is None
    assert _held(service, session_id) == []
    result = service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert result["stages"]["domain"]["status"] == "approved"
    assert _sections(service.get_specification(SPEC_ID))["domain.yaml"] == accepted


# --- criterion 8: saved sessions ------------------------------------------------------


def test_a_session_saved_without_the_new_field_loads_and_behaves_as_before(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 8, a pin: a session file written by the previous code."""
    session_id, edited, _patch = _domain_drafted(service)
    path = _store_path(service)
    saved = json.loads(path.read_text())
    for session in saved["sessions"].values():
        for key in list(session):
            if key not in PREVIOUS_SESSION_FIELDS:
                del session[key]
    path.write_text(json.dumps(saved))
    previous = saved["sessions"][session_id]

    loaded = ElicitationSessionStore(path).get(session_id).model_dump(mode="json")

    assert {key: loaded[key] for key in PREVIOUS_SESSION_FIELDS} == previous
    assert _held_in(loaded) == []
    # A new service on the workspace carries on with it as before.
    reloaded = GenesisService(service.workspace)
    result = _approve(reloaded, session_id)
    assert result["stages"]["domain"]["status"] == "approved"
    assert _sections(reloaded.get_specification(SPEC_ID))["domain.yaml"] == edited


def test_a_held_draft_survives_reloading_the_session_file(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 8: the reopened session, read back from its file, still holds the draft."""
    session_id, _edited, patch = _reopened(service)
    path = _store_path(service)

    loaded = ElicitationSessionStore(path).get(session_id).model_dump(mode="json")

    held = _held_for_domain(_held_in(loaded))
    assert [_content(item) for item in held] == [_content(patch)]
    reloaded = GenesisService(service.workspace)
    _approve_openness_with_an_edit(reloaded, session_id)
    _reapprove_theory(reloaded, session_id)
    _assert_restored(reloaded, session_id, patch)


# --- criterion 9: the reopen's writes -------------------------------------------------


def test_every_write_of_the_reopen_holds_the_draft_pending_or_kept(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 9: no saved state shows the draft lost and not held."""
    session_id, _edited, patch = _domain_drafted(service)
    saves = _record_saves(monkeypatch)

    service.reopen_elicitation_stage(session_id, "openness")

    assert saves, "the reopen wrote nothing"
    for index, saved in enumerate(saves):
        session = saved["sessions"][session_id]
        pending = session["pending_patch"]
        pending_domain = (
            pending is not None
            and pending.get("stage_id") == "domain"
            and _content(pending) == _content(patch)
        )
        held = [
            item
            for item in _held_for_domain(_held_in(session))
            if _content(item) == _content(patch)
        ]
        assert pending_domain or held, f"save {index} shows the draft lost and not held"
        if pending is not None and pending.get("stage_id") == "openness":
            assert held, f"save {index} replaced the draft without holding it"
    final = saves[-1]["sessions"][session_id]
    assert final["pending_patch"]["stage_id"] == "openness"


def test_a_refused_reopen_leaves_the_session_file_byte_identical(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 9, a pin: the domain is not approved, so its reopen is refused."""
    session_id, _edited, _patch = _domain_drafted(service)
    path = _store_path(service)
    before = path.read_bytes()
    package = _package_bytes(service)

    with pytest.raises(ValueError, match="ELICITATION_STATE_CONFLICT"):
        service.reopen_elicitation_stage(session_id, "domain")

    assert path.read_bytes() == before
    assert _package_bytes(service) == package


# --- criterion 10: the restore's writes -----------------------------------------------


def test_the_write_that_makes_the_domain_current_restores_its_draft(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 10: the restore is in the advance's own write, and the approval's
    clean-up afterwards leaves it in place."""
    session_id, _edited, patch = _reopened(service)
    _approve_openness_with_an_edit(service, session_id)
    saves = _record_saves(monkeypatch)

    result = _reapprove_theory(service, session_id)

    sessions = [saved["sessions"][session_id] for saved in saves]
    on_domain = [index for index, item in enumerate(sessions) if item["current_stage"] == "domain"]
    assert on_domain, "the approval never made the domain current"
    for index in on_domain:
        session = sessions[index]
        pending = session["pending_patch"]
        assert pending is not None, f"save {index} is on the domain with no pending draft"
        assert pending["stage_id"] == "domain"
        assert _content(pending) == _content(patch)
        assert pending["base_specification_version"] == session["base_specification_version"]
        assert _held_for_domain(_held_in(session)) == [], f"save {index} still holds the draft"
        assert session["pending_preview"] is None
    assert result["current_stage"] == "domain"
    _assert_restored(service, session_id, patch)


def test_a_refused_approval_before_the_advance_keeps_the_draft_held(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 10: theory's re-approval refused for the package's content."""
    session_id, _edited, patch = _reopened(service)
    _approve_openness_with_an_edit(service, session_id)
    held = _held_for_domain(_held(service, session_id))
    assert [_content(item) for item in held] == [_content(patch)]
    path = _store_path(service)

    with _injected_inspection_error(monkeypatch):
        stored = path.read_bytes()
        package = _package_bytes(service)
        with pytest.raises(ValueError, match="an injected validation error"):
            service.approve_elicitation_stage(session_id, approved_by="researcher")
        assert path.read_bytes() == stored
        assert _package_bytes(service) == package

    held = _held_for_domain(_held(service, session_id))
    assert [_content(item) for item in held] == [_content(patch)]
    _reapprove_theory(service, session_id)
    _assert_restored(service, session_id, patch)
