"""Issue #117: a stage's YAML can be edited when no draft is pending.

Finding 2 of the 2026-11-30 heatwave end-to-end test: when a stage's draft
failed, ``edit_elicitation_draft`` refused with ``ELICITATION_STATE_CONFLICT:
generate a draft before editing`` and the portal hid its editor, so the
researcher could only move on by spelling out the YAML in a revision message.

Every failed-draft state here is reached by a real ``draft_elicitation`` call
whose fake provider keeps replying with invalid output, never by setting the
session by hand.
"""

from __future__ import annotations

import json as _json
import shutil
import subprocess
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml
from fastapi.testclient import TestClient

from genesis.intent_check import SYSTEM as INTENT_SYSTEM
from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.test_elicitation_api import ApiScriptedProvider, _profile
from tests.test_elicitation_api import client as client  # noqa: F401  (pytest fixture)
from tests.test_elicitation_approval import (
    STAGE_DECISIONS,
    StageScriptedProvider,
    _answer,
    _draft_and_approve,
    _evaluation_stage,
    _pending_turn,
)

SPEC_ID = "edit-study"
UNSUPPORTED = {
    "verdict": "unsupported",
    "declaration": "/study/title",
    "researcher_said": None,
    "draft_says": "title: Edited by hand",
    "consequence": "the title is not grounded in what the researcher said",
}
EARLIER_STAGES = ("study-foundation", "openness", "theory", "domain")


class DraftFailingProvider(StageScriptedProvider):
    """Scripted evaluation, a draft reply that can be made to stay invalid,
    a scripted intent check, and a log of every request it receives."""

    draft_fails: ClassVar[bool] = False
    clarify: ClassVar[bool] = False
    requests: ClassVar[list[Any]] = []

    def generate(self, request) -> ProviderResponse:
        type(self).requests.append(request)
        prompt = request.prompt
        if request.system == INTENT_SYSTEM:
            text = _json.dumps({"findings": [UNSUPPORTED]})
            return ProviderResponse(text, self.provider, "m", "req-intent")
        if "Evaluate the researcher's most recent answer" in prompt:
            if type(self).clarify:
                return self._clarification(prompt)
            return super().generate(request)
        if type(self).draft_fails:
            return ProviderResponse("this is not a patch", self.provider, "m", "req-bad")
        return super().generate(request)

    def _clarification(self, prompt: str) -> ProviderResponse:
        stage_id = _evaluation_stage(prompt)
        pending_turn = _pending_turn(prompt)
        open_decision = STAGE_DECISIONS[stage_id][-1]
        text = _json.dumps(
            {
                "status": "needs_clarification",
                "summary": "One decision is still open.",
                "evidence": [{"claim": "Partly specified.", "source_turns": [pending_turn]}],
                "decision_coverage": [
                    {
                        "decision_id": decision_id,
                        "status": "unresolved" if decision_id == open_decision else "covered",
                        "evidence_turns": [] if decision_id == open_decision else [pending_turn],
                    }
                    for decision_id in STAGE_DECISIONS[stage_id]
                ],
                "ambiguities": [
                    {
                        "id": "open-comparison",
                        "decision_id": open_decision,
                        "target_paths": [
                            "/study/extensions/genesis.elicitation/comparison-objective"
                        ],
                        "question": "What should the comparison be?",
                        "reason": "The comparison decides the design.",
                        "consequential": True,
                        "suggestions": [
                            {"label": "A", "value": "Compare A."},
                            {"label": "B", "value": "Compare B."},
                            {"label": "C", "value": "Compare C."},
                        ],
                    }
                ],
            }
        )
        return ProviderResponse(text, self.provider, "m", "req-clarify", parsed=_json.loads(text))


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", DraftFailingProvider)
    monkeypatch.setattr(DraftFailingProvider, "draft_fails", False)
    monkeypatch.setattr(DraftFailingProvider, "clarify", False)
    monkeypatch.setattr(DraftFailingProvider, "requests", [])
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


def _start(service: GenesisService) -> str:
    started = service.start_elicitation(
        {"specification_id": SPEC_ID, "model_profile_id": "assistant"}
    )
    return str(started["session_id"])


def _ready_at(service: GenesisService, stage_id: str) -> str:
    """A session whose current stage is ``stage_id`` and ready to draft."""
    session_id = _start(service)
    for _earlier in EARLIER_STAGES:
        if service.get_elicitation(session_id)["current_stage"] == stage_id:
            break
        _answer(service, session_id)
        _draft_and_approve(service, session_id)
    assert service.get_elicitation(session_id)["current_stage"] == stage_id
    _answer(service, session_id)
    view = service.get_elicitation(session_id)
    assert view["stages"][stage_id]["status"] == "draft_ready"
    assert view["clarification"]["remaining_decisions"] == []
    return session_id


def _fail_draft(service: GenesisService, session_id: str) -> dict[str, Any]:
    """Make a real draft call fail, and return the state it leaves."""
    DraftFailingProvider.draft_fails = True
    with pytest.raises(ValueError, match="ASSISTANT_OUTPUT_INVALID"):
        service.draft_elicitation(session_id)
    view = service.get_elicitation(session_id)
    assert view["status"] == "awaiting_approval"
    assert view["stages"][view["current_stage"]]["status"] == "draft_ready"
    assert not view["stages"][view["current_stage"]]["review_mode"]
    assert view["pending_preview"] is None
    assert _stored_patch(service, session_id) is None
    return view


def _failed_draft_at(service: GenesisService, stage_id: str) -> str:
    session_id = _ready_at(service, stage_id)
    _fail_draft(service, session_id)
    return session_id


def _stored_patch(service: GenesisService, session_id: str) -> dict[str, Any] | None:
    patch = service._elicitation_store.get(session_id).pending_patch
    return None if patch is None else dict(patch)


def _accepted(service: GenesisService) -> dict[str, Any]:
    return dict(service.get_specification(SPEC_ID)["files"])


def _accepted_section(service: GenesisService, filename: str) -> dict[str, Any]:
    return dict(yaml.safe_load(_accepted(service)[filename]))


def _edited_study(service: GenesisService) -> dict[str, Any]:
    study = _accepted_section(service, "study.yaml")
    study["title"] = "Edited by hand"
    return study


def _dump(value: Any) -> str:
    return yaml.safe_dump(value, sort_keys=False)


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


# --- criteria 1 to 4: the edit after a failed draft, through the service ------------


def test_an_owned_section_can_be_edited_after_a_failed_draft(service: GenesisService) -> None:
    """Criterion 1, the regression: on the base this raised
    ``ELICITATION_STATE_CONFLICT: generate a draft before editing``."""
    session_id = _failed_draft_at(service, "study-foundation")
    edited = _edited_study(service)

    result = service.edit_elicitation_draft(session_id, "study.yaml", _dump(edited))

    preview = result["pending_preview"]
    assert preview is not None
    assert yaml.safe_load(preview["yaml_files"]["study.yaml"])["title"] == "Edited by hand"
    patch = _stored_patch(service, session_id)
    assert patch is not None
    assert patch["operations"] == [{"op": "replace", "path": "/study", "value": edited}]
    assert patch["stage_id"] == "study-foundation"
    assert patch["base_specification_version"] == result["base_specification_version"]


def test_the_edit_after_a_failed_draft_can_be_approved(service: GenesisService) -> None:
    """Criterion 2: only the edited section changes; the rest is the accepted package."""
    session_id = _failed_draft_at(service, "study-foundation")
    before = service.get_specification(SPEC_ID)
    edited = _edited_study(service)
    service.edit_elicitation_draft(session_id, "study.yaml", _dump(edited))

    service.approve_elicitation_stage(session_id, approved_by="researcher")

    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    assert yaml.safe_load(after["files"]["study.yaml"]) == edited
    for filename, text in before["files"].items():
        if filename == "study.yaml":
            continue
        assert yaml.safe_load(after["files"][filename]) == yaml.safe_load(text), filename


def test_the_edit_s_evidence_is_the_researcher_s_edit_turn(service: GenesisService) -> None:
    """Criterion 3."""
    session_id = _failed_draft_at(service, "study-foundation")
    before = service.get_elicitation(session_id)

    result = service.edit_elicitation_draft(session_id, "study.yaml", _dump(_edited_study(service)))

    assert len(result["turns"]) == len(before["turns"]) + 1
    turn = result["turns"][-1]
    assert turn["response_mode"] == "edited"
    assert turn["answer"].startswith("Manual edit of study.yaml")
    patch = _stored_patch(service, session_id)
    assert patch is not None
    assert patch["evidence"] == [{"target": "/study", "source_turns": [turn["id"]]}]
    assert (
        result["stages"]["study-foundation"]["turn_count"]
        == before["stages"]["study-foundation"]["turn_count"]
    )


def test_the_edit_leaves_the_session_where_a_draft_leaves_it(service: GenesisService) -> None:
    """Criterion 4, on a stage that owns one section."""
    session_id = _failed_draft_at(service, "study-foundation")
    version = service.get_specification(SPEC_ID)["version"]

    result = service.edit_elicitation_draft(session_id, "study.yaml", _dump(_edited_study(service)))

    assert result["status"] == "awaiting_approval"
    assert result["stages"]["study-foundation"]["status"] == "awaiting_approval"
    assert result["stages"]["study-foundation"]["review_mode"] is True
    assert service.get_specification(SPEC_ID)["version"] == version


def test_a_second_edit_of_another_section_keeps_the_first(service: GenesisService) -> None:
    """Criterion 4, on experiment design, which owns protocol and outcomes."""
    session_id = _failed_draft_at(service, "experiment-design")
    version = service.get_specification(SPEC_ID)["version"]
    protocol = _accepted_section(service, "protocol.yaml")
    protocol["time_model"]["end"] = 30
    outcomes = _accepted_section(service, "outcomes.yaml")

    service.edit_elicitation_draft(session_id, "protocol.yaml", _dump(protocol))
    result = service.edit_elicitation_draft(session_id, "outcomes.yaml", _dump(outcomes))

    patch = _stored_patch(service, session_id)
    assert patch is not None
    operations = {operation["path"]: operation for operation in patch["operations"]}
    assert operations == {
        "/protocol": {"op": "replace", "path": "/protocol", "value": protocol},
        "/outcomes": {"op": "replace", "path": "/outcomes", "value": outcomes},
    }
    assert {item["target"] for item in patch["evidence"]} == {"/protocol", "/outcomes"}
    assert result["status"] == "awaiting_approval"
    assert result["stages"]["experiment-design"]["status"] == "awaiting_approval"
    assert result["stages"]["experiment-design"]["review_mode"] is True
    assert yaml.safe_load(result["pending_preview"]["yaml_files"]["protocol.yaml"]) == protocol
    assert service.get_specification(SPEC_ID)["version"] == version


# --- criterion 5: what stays refused -------------------------------------------------


def test_an_edit_while_the_stage_is_still_clarifying_is_refused(
    service: GenesisService,
) -> None:
    """Criterion 5(a): a stage that is not ready to draft cannot be edited."""
    session_id = _start(service)
    DraftFailingProvider.clarify = True
    _answer(service, session_id)
    view = service.get_elicitation(session_id)
    assert view["stages"]["study-foundation"]["status"] not in {
        "draft_ready",
        "awaiting_approval",
    }
    before = _fingerprint(service, session_id)

    with pytest.raises(ValueError) as refused:
        service.edit_elicitation_draft(session_id, "study.yaml", _dump(_edited_study(service)))

    assert str(refused.value).startswith("STAGE_INCOMPLETE:")
    assert _fingerprint(service, session_id) == before


def test_an_edit_with_a_required_decision_unresolved_is_refused(
    service: GenesisService,
) -> None:
    """Criterion 5(a): draft_ready, a required decision unresolved, no review mode.

    The answer is real; the reopened decision is set on the stored session, as
    no scripted evaluation can mark a stage draft_ready with a decision open.
    """
    session_id = _ready_at(service, "study-foundation")
    service._elicitation_store.update(
        session_id,
        lambda stored: stored.stages["study-foundation"].decision_coverage.__setitem__(
            "focal-question", "unresolved"
        ),
    )
    with pytest.raises(ValueError, match="^STAGE_INCOMPLETE:"):
        service.draft_elicitation(session_id)
    before = _fingerprint(service, session_id)
    assert before["stage_status"] == "draft_ready"
    assert before["review_mode"] is False

    with pytest.raises(ValueError) as refused:
        service.edit_elicitation_draft(session_id, "study.yaml", _dump(_edited_study(service)))

    assert str(refused.value).startswith("STAGE_INCOMPLETE:")
    assert _fingerprint(service, session_id) == before


@pytest.mark.parametrize("filename", ["theory.yaml", "study.yml", "study"])
def test_an_edit_of_a_section_the_stage_does_not_own_is_refused(
    service: GenesisService, filename: str
) -> None:
    """Criterion 5(b)."""
    session_id = _failed_draft_at(service, "study-foundation")
    before = _fingerprint(service, session_id)

    with pytest.raises(ValueError) as refused:
        service.edit_elicitation_draft(session_id, filename, "theory_family: exploratory\n")

    assert str(refused.value).startswith("PATCH_PATH_FORBIDDEN")
    assert _fingerprint(service, session_id) == before


def test_an_edit_that_is_not_a_mapping_is_refused(service: GenesisService) -> None:
    """Criterion 5(c)."""
    session_id = _failed_draft_at(service, "study-foundation")
    before = _fingerprint(service, session_id)

    with pytest.raises(ValueError) as refused:
        service.edit_elicitation_draft(session_id, "study.yaml", "- a list\n- not a mapping\n")

    assert str(refused.value).startswith("VALIDATION_ERROR")
    assert _fingerprint(service, session_id) == before


def test_an_edit_the_preview_refuses_is_refused(service: GenesisService) -> None:
    """Criterion 5(d): the preview's own error, and the session as it was."""
    session_id = _failed_draft_at(service, "study-foundation")
    before = _fingerprint(service, session_id)
    invalid = {**_accepted_section(service, "study.yaml"), "owners": "nobody"}

    with pytest.raises(ValueError) as refused:
        service.edit_elicitation_draft(session_id, "study.yaml", _dump(invalid))

    assert str(refused.value).startswith("SCHEMA_INVALID:study")
    assert _fingerprint(service, session_id) == before


# --- criterion 8: the session view carries the accepted sections --------------------


@pytest.mark.parametrize(
    ("stage_id", "filenames"),
    [
        pytest.param("study-foundation", {"study.yaml"}, id="study-foundation"),
        pytest.param("openness", {"openness.yaml"}, id="openness"),
        pytest.param(
            "experiment-design",
            {"protocol.yaml", "outcomes.yaml", "models.yaml"},
            id="experiment-design",
        ),
    ],
)
def test_the_session_view_carries_the_owned_sections_accepted_yaml(
    service: GenesisService, stage_id: str, filenames: set[str]
) -> None:
    """Criterion 8: one entry per owned canonical YAML section, from the package."""
    session_id = _failed_draft_at(service, stage_id)
    view = service.get_elicitation(session_id)
    assert "edit_draft" in view["allowed_actions"]
    assert view["pending_preview"] is None

    sections = view["editable_sections"]

    assert set(sections) == filenames
    for filename, text in sections.items():
        assert yaml.safe_load(text) == _accepted_section(service, filename), filename


@pytest.mark.parametrize("stage_id", ["study-foundation", "experiment-design"])
def test_every_editable_section_is_accepted_by_the_edit(
    service: GenesisService, stage_id: str
) -> None:
    """Criterion 9's producer/consumer check: the real keys are real filenames."""
    session_id = _failed_draft_at(service, stage_id)
    sections = service.get_elicitation(session_id)["editable_sections"]
    assert sections

    for filename, text in sections.items():
        result = service.edit_elicitation_draft(session_id, filename, text)
        assert filename in result["pending_preview"]["yaml_files"], filename


# --- criterion 10: provider calls ---------------------------------------------------


def test_the_edit_makes_only_the_intent_check_s_call(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 10: no draft-generation call; one intent call, as for a draft."""
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    session_id = _failed_draft_at(service, "study-foundation")
    DraftFailingProvider.requests.clear()

    result = service.edit_elicitation_draft(session_id, "study.yaml", _dump(_edited_study(service)))

    calls = list(DraftFailingProvider.requests)
    assert len(calls) == 1, [call.prompt[:80] for call in calls]
    assert calls[0].system == INTENT_SYSTEM
    assert "Base specification version:" not in calls[0].prompt
    check = result["pending_preview"]["intent_check"]
    assert check["status"] == "ok"
    assert [item["verdict"] for item in check["findings"]] == ["unsupported"]


# --- criteria 6 and 7: through the API ----------------------------------------------


def _api_ready_session(client: TestClient) -> str:  # noqa: F811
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
    answered = client.post(
        f"/elicitation/sessions/{session_id}/messages",
        json={"answer": "A foundation answer.", "expected_version": 1},
    )
    assert answered.status_code == 200, answered.text
    assert answered.json()["stages"]["study-foundation"]["status"] == "draft_ready"
    return session_id


def _api_fail_drafts(monkeypatch: pytest.MonkeyPatch) -> None:
    generate = ApiScriptedProvider.generate

    def invalid_draft(self, request):  # noqa: ANN001, ANN202
        if "Evaluate the researcher's most recent answer" in request.prompt:
            return generate(self, request)
        return type(
            "R",
            (),
            {"text": "this is not a patch", "provider": "scripted", "model": "m", "parsed": None},
        )()

    monkeypatch.setattr(ApiScriptedProvider, "generate", invalid_draft)


def _api_failed_draft(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> str:  # noqa: F811
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    session_id = _api_ready_session(client)
    _api_fail_drafts(monkeypatch)
    failed = client.post(f"/elicitation/sessions/{session_id}/draft", json={"expected_version": 1})
    assert failed.status_code != 200
    assert "ASSISTANT_OUTPUT_INVALID" in failed.text
    view = client.get(f"/elicitation/sessions/{session_id}").json()
    assert view["pending_preview"] is None
    assert view["stages"]["study-foundation"]["status"] == "draft_ready"
    return session_id


def _api_edited_study(client: TestClient) -> str:  # noqa: F811
    service = client.app.state.service
    study = yaml.safe_load(service.get_specification("api-study")["files"]["study.yaml"])
    study["title"] = "Edited through the API"
    return _dump(study)


def test_the_api_edits_and_approves_after_a_failed_draft(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 6: on the base the edit named ``generate a draft before editing``."""
    session_id = _api_failed_draft(client, monkeypatch)
    service = client.app.state.service
    version = service.get_specification("api-study")["version"]

    edited = client.post(
        f"/elicitation/sessions/{session_id}/edit",
        json={
            "filename": "study.yaml",
            "content": _api_edited_study(client),
            "expected_version": version,
        },
    )

    assert edited.status_code == 200, edited.text
    preview = edited.json()["pending_preview"]["yaml_files"]["study.yaml"]
    assert yaml.safe_load(preview)["title"] == "Edited through the API"
    approved = client.post(
        f"/elicitation/sessions/{session_id}/approve", json={"approved_by": "researcher"}
    )
    assert approved.status_code == 200, approved.text
    after = service.get_specification("api-study")
    assert after["version"] == version + 1
    assert yaml.safe_load(after["files"]["study.yaml"])["title"] == "Edited through the API"


def test_allowed_actions_offer_the_edit_after_a_failed_draft(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 7: edit_draft beside draft, then approve and edit_draft."""
    session_id = _api_failed_draft(client, monkeypatch)
    view = client.get(f"/elicitation/sessions/{session_id}").json()
    assert "draft" in view["allowed_actions"]
    assert "edit_draft" in view["allowed_actions"]
    assert "editable_sections" in view

    edited = client.post(
        f"/elicitation/sessions/{session_id}/edit",
        json={"filename": "study.yaml", "content": _api_edited_study(client)},
    )

    assert edited.status_code == 200, edited.text
    assert "approve" in edited.json()["allowed_actions"]
    assert "edit_draft" in edited.json()["allowed_actions"]


def test_allowed_actions_withhold_the_edit_where_it_is_refused(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 7: no edit_draft while clarifying, or draft_ready with a decision open."""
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
    ).json()
    assert started["stages"]["study-foundation"]["status"] not in {
        "draft_ready",
        "awaiting_approval",
    }
    assert "edit_draft" not in started["allowed_actions"]

    session_id = started["session_id"]
    answered = client.post(
        f"/elicitation/sessions/{session_id}/messages",
        json={"answer": "A foundation answer.", "expected_version": 1},
    )
    assert answered.status_code == 200, answered.text
    service = client.app.state.service
    service._elicitation_store.update(
        session_id,
        lambda stored: stored.stages["study-foundation"].decision_coverage.__setitem__(
            "focal-question", "unresolved"
        ),
    )
    view = client.get(f"/elicitation/sessions/{session_id}").json()
    assert view["stages"]["study-foundation"]["status"] == "draft_ready"
    assert not view["stages"]["study-foundation"]["review_mode"]
    assert "edit_draft" not in view["allowed_actions"]


# --- criterion 9: the portal's editor ------------------------------------------------

_UI_HARNESS = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
class FakeElement {
  constructor(tag, id) {
    this.tagName = String(tag).toUpperCase(); this.id = id || '';
    this.children = []; this.style = {}; this.dataset = {}; this.attributes = {};
    this.hidden = false; this.open = false; this.disabled = false;
    this.textContent = ''; this._innerHTML = ''; this._value = '';
    const classes = new Set();
    this.classList = {
      add: (...names) => names.forEach(name => classes.add(name)),
      remove: (...names) => names.forEach(name => classes.delete(name)),
      toggle: (name, force) => {
        const on = force === undefined ? !classes.has(name) : Boolean(force);
        if (on) classes.add(name); else classes.delete(name);
        return on;
      },
      contains: name => classes.has(name),
    };
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(text) { this._innerHTML = text; this.children = []; }
  get options() { return this.children.filter(child => child.tagName === 'OPTION'); }
  get value() {
    if (this.tagName !== 'SELECT') return this._value;
    const options = this.options;
    const chosen = options.find(option => option.value === this._value);
    return chosen ? chosen.value : (options.length ? options[0].value : '');
  }
  set value(text) { this._value = text; }
  get selectedIndex() { return this.options.findIndex(option => option.value === this.value); }
  appendChild(child) { this.children.push(child); return child; }
  append(...items) { items.forEach(item => this.appendChild(item)); }
  prepend(child) { this.children.unshift(child); }
  replaceChildren(...items) { this.children = []; this._innerHTML = ''; this.append(...items); }
  removeChild(child) { this.children = this.children.filter(item => item !== child); }
  remove() {}
  setAttribute(name, text) { this.attributes[name] = String(text); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener() {} removeEventListener() {} focus() {} blur() {} click() {}
  scrollIntoView() {} closest() { return null; }
  querySelector() { return new FakeElement('div'); }
  querySelectorAll() { return []; }
}
const elements = new Map();
elements.set('draft-editor-file', new FakeElement('select', 'draft-editor-file'));
elements.set('draft-editor-content', new FakeElement('textarea', 'draft-editor-content'));
global.document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new FakeElement('div', id));
    return elements.get(id);
  },
  createElement: tag => new FakeElement(tag),
  createTextNode: text => ({textContent: text}),
  querySelectorAll() { return []; },
  querySelector() { return new FakeElement('div'); },
  addEventListener() {},
  body: new FakeElement('body'),
};
global.window = global; global.innerWidth = 1200;
global.addEventListener = () => {};
global.location = {hash: ''}; global.history = {replaceState() {}};
global.confirm = () => true; global.alert = () => {};
global.fetch = async () => { throw new Error('no network in this test'); };
const html = fs.readFileSync(process.argv[2], 'utf8');
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
request = async () => { throw new Error('no network in this test'); };
const scenario = JSON.parse(process.argv[3]);
vm.runInThisContext(`elicitationWorkflow = ${JSON.stringify({stages: [{
  id: 'experiment-design', title: 'Experiment design',
  owned_paths: ['/protocol', '/outcomes', '/models', '/schemas'],
}]})};`);
renderElicitation(scenario.session);
const editor = document.getElementById('draft-editor');
const select = document.getElementById('draft-editor-file');
const content = document.getElementById('draft-editor-content');
assert.equal(editor.hidden, false, 'the draft editor must be shown');
const listed = select.options.map(option => option.value).sort();
assert.deepEqual(listed, Object.keys(scenario.expected).sort());
for (const [name, text] of Object.entries(scenario.expected)) {
  select.value = name;
  loadDraftEditorFile();
  assert.equal(content.value, text, `selecting ${name} must load its text`);
}
"""

_PROTOCOL_TEXT = "schema_version: '1.0'\ntime_model:\n  type: rounds\n  end: 20\n"
_OUTCOMES_TEXT = "schema_version: '1.0'\noutcomes: []\ndatasets: []\n"


def _ui_session(*, pending_preview: Any, allowed: list[str]) -> dict[str, Any]:
    return {
        "session_id": "session-1",
        "specification_id": "ui-study",
        "workflow_id": "three-layer-study",
        "model_profile_id": "assistant",
        "researcher_id": "researcher",
        "current_stage": "experiment-design",
        "status": "awaiting_approval",
        "base_specification_version": 5,
        "current_question": "Review the draft.",
        "current_suggestions": [],
        "clarification": {
            "turns_used": 1,
            "turns_remaining": 5,
            "max_turns": 6,
            "limit_reached": False,
            "deferred_questions": [],
            "required_decisions": 5,
            "covered_decisions": 5,
            "remaining_decisions": [],
        },
        "stages": {
            "experiment-design": {
                "id": "experiment-design",
                "status": "draft_ready" if pending_preview is None else "awaiting_approval",
                "turn_count": 1,
                "review_mode": pending_preview is not None,
            }
        },
        "turns": [],
        "invalidations": [],
        "pending_preview": pending_preview,
        "last_assistant_attempts": [],
        "allowed_actions": allowed,
        "editable_sections": {
            "protocol.yaml": _PROTOCOL_TEXT,
            "outcomes.yaml": _OUTCOMES_TEXT,
        },
    }


def _run_editor(scenario: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    ui = Path(__file__).parents[1] / "src/genesis/static/ui.html"
    return subprocess.run(
        [node, "-", str(ui), _json.dumps(scenario)],
        input=_UI_HARNESS,
        text=True,
        capture_output=True,
        timeout=60,
    )


def test_the_portal_editor_opens_on_the_accepted_sections_without_a_preview() -> None:
    """Criterion 9: no preview, edit_draft allowed, two editable sections."""
    session = _ui_session(pending_preview=None, allowed=["draft", "edit_draft", "revise", "cancel"])
    scenario = {"session": session, "expected": session["editable_sections"]}

    result = _run_editor(scenario)

    assert result.returncode == 0, result.stdout + result.stderr


def test_the_portal_editor_still_reads_the_preview_when_there_is_one() -> None:
    """Criterion 9: with a preview, the editor reads ``pending_preview.yaml_files``."""
    preview_files = {
        "protocol.yaml": "schema_version: '1.0'\ntime_model:\n  type: rounds\n  end: 99\n",
        "outcomes.yaml": "schema_version: '1.0'\noutcomes: []\ntraces: []\n",
        "study.yaml": "title: upstream, not owned by this stage\n",
    }
    preview = {
        "yaml_files": preview_files,
        "diff": [],
        "validation": {"errors": [], "warnings": []},
        "intent_check": {"status": "disabled", "findings": [], "acknowledged": []},
    }
    session = _ui_session(
        pending_preview=preview,
        allowed=["approve", "revise", "submit_message", "draft", "edit_draft", "cancel"],
    )
    expected = {name: preview_files[name] for name in ("protocol.yaml", "outcomes.yaml")}

    result = _run_editor({"session": session, "expected": expected})

    assert result.returncode == 0, result.stdout + result.stderr
