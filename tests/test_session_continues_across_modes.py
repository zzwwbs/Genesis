"""Issue #371: an elicitation session continues across a change of mode.

A guided session refused at openness for study code changes to agent mode, an
agent proposes the package code and its declaration, the researcher approves,
and the session returns to the guided path for the remaining stages: one
session, one specification and one record.

The tests reach the slice only through the entry points the Issue names:

- ``GenesisService.change_elicitation_mode(session_id, mode, *, requested_by,
  agent_id=None)`` and ``POST /elicitation/sessions/{id}/mode`` under
  ``execute_elicitation_mutation`` (criteria 1 to 5);
- ``get_elicitation`` and its ``mode_changes`` (criterion 2);
- ``record_elicitation_statement``, ``propose_elicitation_edit``,
  ``submit_elicitation_message``, ``draft_elicitation``,
  ``preview_elicitation_stage``, ``reopen_elicitation_stage`` and
  ``approve_elicitation_stage`` after a change (criteria 6 to 10 and 13);
- ``compile_study``, ``_process_code_labels``, ``get_specification`` and
  ``get_package_snapshot`` (criteria 10 to 12);
- ``docs/GENESIS_Architecture.md`` §5.1 and §7, read as text (criterion 14).

The new method and field are reached only inside the tests, so the file
collects before the slice's code exists. Every test is offline: the intent
check is off (``GENESIS_INTENT_CHECK=0``) unless a test turns on its scripted
check, the provider is scripted, and every change of mode runs with a provider
that raises on any call.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from genesis.app import _service_error, create_app
from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_code_proposals_previewed import RULES, _code
from tests.test_agent_declared_code_session_completed import (
    BIND,
    COMPUTATIONAL_REASON,
    DECLARATIONS,
    NEW_DECLARATIONS,
    NEW_ID,
    _guided_errors,
    _normalized_text,
    _section_5_1,
    _today,
    _write_live,
)
from tests.test_agent_edits_through_session import (
    AGENT,
    CONTRADICTED,
    PROFILE,
    RESEARCHER,
    SPEC_ID,
    STAGE_ORDER,
    AgentScriptedProvider,
    _completed_agent_session,
    _drive_to,
    _proposal,
    _spec_state,
    _start_agent,
    _start_guided,
    _store_bytes,
    _store_path,
    _stored,
    service,  # noqa: F401  (the offline service fixture)
)

REPO = Path(__file__).resolve().parent.parent
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"
BASE_URL = "http://127.0.0.1"
GUIDED = "GUIDED_NEEDS_STUDY_CODE"
OTHER_AGENT = "agent-9"
ENTRY_KEYS = {"from", "to", "agent_id", "requested_by", "stage_id", "at"}
# What a change of mode may write in the stored session.
CHANGED_FIELDS = {"mode", "agent_id", "mode_changes", "pending_preview", "updated_at"}
EXISTING_OPERATIONS = {
    "submit_message",
    "record_statement",
    "propose",
    "draft",
    "edit_draft",
    "approve",
    "revise",
    "reopen_stage",
    "cancel",
}


# --- helpers ------------------------------------------------------------------------


@contextmanager
def _no_model_call() -> Iterator[None]:
    """Every provider call inside raises; the block must make none."""
    before = AgentScriptedProvider.forbid
    AgentScriptedProvider.forbid = True
    calls = len(AgentScriptedProvider.calls)
    try:
        yield
    finally:
        AgentScriptedProvider.forbid = before
    assert len(AgentScriptedProvider.calls) == calls


def _change(
    service: GenesisService,  # noqa: F811
    session_id: str,
    mode: str,
    *,
    requested_by: str = RESEARCHER,
    agent_id: Any = None,
) -> dict[str, Any]:
    with _no_model_call():
        if agent_id is None:
            return service.change_elicitation_mode(session_id, mode, requested_by=requested_by)
        return service.change_elicitation_mode(
            session_id, mode, requested_by=requested_by, agent_id=agent_id
        )


def _to_agent(service: GenesisService, session_id: str, agent: str = AGENT) -> dict[str, Any]:  # noqa: F811
    return _change(service, session_id, "agent", agent_id=agent)


def _to_guided(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    return _change(service, session_id, "guided")


def _guided_draft(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    """Answer, draft and preview the current stage on the guided path."""
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.draft_elicitation(session_id)
    return service.preview_elicitation_stage(session_id)


def _guided_approve(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    _guided_draft(service, session_id)
    return service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)


def _agent_propose(
    service: GenesisService,  # noqa: F811
    session_id: str,
    operations: list[dict[str, Any]] | None = None,
    agent: str = AGENT,
) -> dict[str, Any]:
    stage = str(service.get_elicitation(session_id)["current_stage"])
    service.record_elicitation_statement(
        session_id, f"The researcher's account of {stage}.", recorded_by=agent
    )
    proposal = _proposal(service, session_id, operations=operations)
    return service.propose_elicitation_edit(session_id, proposal, proposed_by=agent)


def _dump(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    return _stored(service, session_id).model_dump(mode="json")


def _without(dumped: dict[str, Any], keys: set[str]) -> dict[str, Any]:
    return {key: value for key, value in dumped.items() if key not in keys}


def _preview_of(view: dict[str, Any]) -> dict[str, Any]:
    return view.get("pending_preview") or view


def _code_files(service: GenesisService, specification_id: str) -> dict[str, bytes]:  # noqa: F811
    code_dir = service._specification_dir(specification_id) / "code"
    if not code_dir.exists():
        return {}
    return {
        path.relative_to(code_dir).as_posix(): path.read_bytes()
        for path in sorted(code_dir.rglob("*"))
        if path.is_file()
    }


def _guided_with_preview(service: GenesisService) -> str:  # noqa: F811
    """A guided session at study-foundation with a drafted, previewed patch."""
    session_id = _start_guided(service)
    _guided_draft(service, session_id)
    stored = _stored(service, session_id)
    assert stored.pending_patch is not None
    assert stored.pending_preview is not None
    return session_id


# --- 1. A change keeps the session ---------------------------------------------------


def test_change_to_agent_and_back_keeps_the_session(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_with_preview(service)
    before = _dump(service, session_id)
    spec_before = _spec_state(service)

    view = _to_agent(service, session_id)
    after = _dump(service, session_id)
    assert view["mode"] == "agent"
    assert view["agent_id"] == AGENT
    assert view["session_id"] == session_id
    assert after["mode"] == "agent"
    assert after["agent_id"] == AGENT
    assert after["pending_preview"] is None
    assert _without(after, CHANGED_FIELDS) == _without(before, CHANGED_FIELDS)
    for key in ("session_id", "specification_id", "current_stage", "stages", "turns"):
        assert after[key] == before[key], key
    assert after["pending_patch"] == before["pending_patch"]
    assert after["pending_proposed_by"] is None
    assert _spec_state(service) == spec_before

    # The agent's proposal replaces the guided draft, then the session returns.
    _agent_propose(service, session_id)
    proposed = _dump(service, session_id)
    assert proposed["pending_proposed_by"] == AGENT
    assert proposed["pending_preview"] is not None
    spec_before = _spec_state(service)

    view = _to_guided(service, session_id)
    back = _dump(service, session_id)
    assert view["mode"] == "guided"
    assert view["agent_id"] is None
    assert back["mode"] == "guided"
    assert back["agent_id"] is None
    assert back["pending_preview"] is None
    assert back["pending_patch"] == proposed["pending_patch"]
    assert back["pending_proposed_by"] == AGENT
    assert _without(back, CHANGED_FIELDS) == _without(proposed, CHANGED_FIELDS)
    assert _spec_state(service) == spec_before


# --- 2. The record of each change ----------------------------------------------------


def test_each_change_appends_one_entry_in_order(service: GenesisService) -> None:  # noqa: F811
    session_id = _start_guided(service)
    assert service.get_elicitation(session_id)["mode_changes"] == []

    _guided_approve(service, session_id)
    _to_agent(service, session_id)
    _agent_propose(service, session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == "theory"
    _to_guided(service, session_id)

    changes = service.get_elicitation(session_id)["mode_changes"]
    assert len(changes) == 2
    assert all(set(entry) == ENTRY_KEYS for entry in changes)
    first, second = changes
    assert {key: first[key] for key in ENTRY_KEYS - {"at"}} == {
        "from": "guided",
        "to": "agent",
        "agent_id": AGENT,
        "requested_by": RESEARCHER,
        "stage_id": "openness",
    }
    assert {key: second[key] for key in ENTRY_KEYS - {"at"}} == {
        "from": "agent",
        "to": "guided",
        "agent_id": AGENT,
        "requested_by": RESEARCHER,
        "stage_id": "theory",
    }
    first_at = datetime.fromisoformat(str(first["at"]))
    second_at = datetime.fromisoformat(str(second["at"]))
    assert first_at <= second_at


def test_a_session_that_never_changes_reports_no_changes(
    service: GenesisService,  # noqa: F811
) -> None:
    for session_id in (_start_guided(service), _start_agent(service, "other-study")):
        assert service.get_elicitation(session_id)["mode_changes"] == []


def test_a_session_saved_without_the_field_loads_with_no_changes(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.close()
    path = _store_path(service)
    saved = json.loads(path.read_text())
    for stored in saved["sessions"].values():
        stored.pop("mode_changes", None)
    path.write_text(json.dumps(saved))

    resumed = GenesisService(service.workspace)
    try:
        assert resumed.get_elicitation(session_id)["mode_changes"] == []
        with _no_model_call():
            resumed.change_elicitation_mode(
                session_id, "agent", requested_by=RESEARCHER, agent_id=AGENT
            )
        changes = resumed.get_elicitation(session_id)["mode_changes"]
        assert [(entry["from"], entry["to"]) for entry in changes] == [("guided", "agent")]
    finally:
        resumed.close()


# --- 3. Refusals write nothing -------------------------------------------------------


def _assert_refused(
    service: GenesisService,  # noqa: F811
    session_id: str,
    code: str,
    mode: str,
    **kwargs: Any,
) -> str:
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with _no_model_call(), pytest.raises(ValueError, match=rf"^{code}") as refused:
        service.change_elicitation_mode(session_id, mode, **kwargs)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before
    return str(refused.value)


@pytest.mark.parametrize(
    "requested_by",
    [AGENT, "assistant", PROFILE, "someone-else", ""],
    ids=["agent", "assistant", "model-profile", "stranger", "blank"],
)
@pytest.mark.parametrize("direction", ["to-agent", "to-guided"])
def test_only_the_researcher_may_change_the_mode(
    service: GenesisService,  # noqa: F811
    direction: str,
    requested_by: str,
) -> None:
    if direction == "to-agent":
        session_id = _guided_with_preview(service)
        _assert_refused(
            service,
            session_id,
            "VALIDATION_ERROR",
            "agent",
            requested_by=requested_by,
            agent_id=OTHER_AGENT,
        )
    else:
        session_id = _start_agent(service)
        _assert_refused(
            service, session_id, "VALIDATION_ERROR", "guided", requested_by=requested_by
        )


_MISSING = object()
INVALID_AGENT_IDS: dict[str, Any] = {
    "missing": _MISSING,
    "none": None,
    "empty": "",
    "blank": "   ",
    "not-a-string": 7,
    "researcher": RESEARCHER,
    "assistant": "assistant",
    "model-profile": PROFILE,
}


def _start_message(service: GenesisService, agent_id: Any) -> str:  # noqa: F811
    """``start_elicitation``'s message for the same ``agent_id``."""
    payload: dict[str, Any] = {
        "specification_id": "never-created",
        "model_profile_id": PROFILE,
        "researcher_id": RESEARCHER,
        "mode": "agent",
    }
    if agent_id is not _MISSING:
        payload["agent_id"] = agent_id
    with pytest.raises(ValueError, match=r"^VALIDATION_ERROR") as refused:
        service.start_elicitation(payload)
    return str(refused.value)


@pytest.mark.parametrize("case", list(INVALID_AGENT_IDS))
def test_change_to_agent_refuses_an_invalid_agent_id(
    service: GenesisService,  # noqa: F811
    case: str,
) -> None:
    agent_id = INVALID_AGENT_IDS[case]
    expected = _start_message(service, agent_id)
    session_id = _guided_with_preview(service)
    kwargs: dict[str, Any] = {"requested_by": RESEARCHER}
    if agent_id is not _MISSING:
        kwargs["agent_id"] = agent_id
    message = _assert_refused(service, session_id, "VALIDATION_ERROR", "agent", **kwargs)
    assert message == expected


@pytest.mark.parametrize("mode", ["manual", "Agent", "GUIDED", ""])
def test_change_refuses_an_unknown_mode(service: GenesisService, mode: str) -> None:  # noqa: F811
    session_id = _guided_with_preview(service)
    _assert_refused(
        service, session_id, "VALIDATION_ERROR", mode, requested_by=RESEARCHER, agent_id=AGENT
    )


@pytest.mark.parametrize("mode", ["guided", "agent"])
def test_change_to_the_current_mode_is_a_state_conflict(
    service: GenesisService,  # noqa: F811
    mode: str,
) -> None:
    if mode == "guided":
        session_id = _guided_with_preview(service)
        _assert_refused(
            service, session_id, "ELICITATION_STATE_CONFLICT", "guided", requested_by=RESEARCHER
        )
    else:
        session_id = _start_agent(service)
        _assert_refused(
            service,
            session_id,
            "ELICITATION_STATE_CONFLICT",
            "agent",
            requested_by=RESEARCHER,
            agent_id=OTHER_AGENT,
        )


@pytest.mark.parametrize("status", ["completed", "cancelled"])
def test_change_of_a_closed_session_is_a_state_conflict(
    service: GenesisService,  # noqa: F811
    status: str,
) -> None:
    if status == "completed":
        session_id = _completed_agent_session(service)
    else:
        session_id = _start_agent(service)
        service._elicitation_engine.cancel(session_id)
    assert _stored(service, session_id).status == status
    _assert_refused(
        service, session_id, "ELICITATION_STATE_CONFLICT", "guided", requested_by=RESEARCHER
    )


def test_change_of_a_session_whose_workflow_version_is_not_held_is_refused(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_with_preview(service)
    path = _store_path(service)
    saved = json.loads(path.read_text())
    saved["sessions"][session_id]["workflow_version"] = "999"
    path.write_text(json.dumps(saved))
    # Every other action refuses this session the same way.
    with pytest.raises(ValueError, match=r"^WORKFLOW_VERSION_UNKNOWN"):
        service.submit_elicitation_message(session_id, "Another answer.")
    _assert_refused(
        service,
        session_id,
        "WORKFLOW_VERSION_UNKNOWN",
        "agent",
        requested_by=RESEARCHER,
        agent_id=AGENT,
    )


# --- 4. The route ---------------------------------------------------------------------


@pytest.fixture
def client(service: GenesisService) -> TestClient:  # noqa: F811
    return TestClient(create_app(service=service), base_url=BASE_URL)


def _mode_url(session_id: str) -> str:
    return f"/elicitation/sessions/{session_id}/mode"


def _status_for(code: str) -> int:
    return _service_error(ValueError(f"{code}: refused")).status_code


def _to_agent_body(**extra: Any) -> dict[str, Any]:
    return {"mode": "agent", "requested_by": RESEARCHER, "agent_id": AGENT, **extra}


def test_route_changes_the_mode_inside_the_mutation_path(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _guided_with_preview(service)
    operations: list[str] = []
    original = service.execute_elicitation_mutation

    def recording(*args: Any, **kwargs: Any) -> Any:
        operations.append(str(kwargs.get("operation")))
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "execute_elicitation_mutation", recording)
    with _no_model_call():
        response = client.post(_mode_url(session_id), json=_to_agent_body())
    assert response.status_code == 200, response.text
    assert response.json()["mode"] == "agent"
    assert response.json()["agent_id"] == AGENT
    assert len(operations) == 1
    assert operations[0] and operations[0] not in EXISTING_OPERATIONS | {"None"}

    back = client.post(_mode_url(session_id), json={"mode": "guided", "requested_by": RESEARCHER})
    assert back.status_code == 200, back.text
    assert back.json()["mode"] == "guided"
    assert back.json()["agent_id"] is None
    assert operations == [operations[0], operations[0]]
    assert len(service.get_elicitation(session_id)["mode_changes"]) == 2


@pytest.mark.parametrize(
    "headers",
    [{"Origin": "http://example.com"}, {"Sec-Fetch-Site": "cross-site"}],
    ids=["foreign-origin", "cross-site"],
)
def test_route_refuses_another_site_and_writes_nothing(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    headers: dict[str, str],
) -> None:
    session_id = _guided_with_preview(service)
    store_before = _store_bytes(service)
    refused = client.post(_mode_url(session_id), json=_to_agent_body(), headers=headers)
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "FORBIDDEN_ORIGIN"
    assert _store_bytes(service) == store_before

    accepted = client.post(
        _mode_url(session_id), json=_to_agent_body(), headers={"Origin": BASE_URL}
    )
    assert accepted.status_code == 200, accepted.text


def test_route_refuses_a_stale_expected_version(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_with_preview(service)
    base = int(service.get_elicitation(session_id)["base_specification_version"])
    store_before = _store_bytes(service)
    stale = client.post(_mode_url(session_id), json=_to_agent_body(expected_version=base + 98))
    assert stale.status_code == _status_for("PATCH_BASE_STALE")
    assert stale.json()["error"]["code"] == "PATCH_BASE_STALE"
    assert _store_bytes(service) == store_before

    current = client.post(_mode_url(session_id), json=_to_agent_body(expected_version=base))
    assert current.status_code == 200, current.text


def test_route_replays_the_same_idempotency_key(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_with_preview(service)
    headers = {"Idempotency-Key": "mode-1"}
    first = client.post(_mode_url(session_id), json=_to_agent_body(), headers=headers)
    assert first.status_code == 200, first.text
    second = client.post(_mode_url(session_id), json=_to_agent_body(), headers=headers)
    assert second.status_code == 200, second.text
    assert second.json() == first.json()
    assert len(service.get_elicitation(session_id)["mode_changes"]) == 1


def test_route_refusal_is_reported_with_its_code(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_with_preview(service)
    store_before = _store_bytes(service)
    refused = client.post(_mode_url(session_id), json=_to_agent_body(requested_by=AGENT))
    assert refused.status_code == _status_for("VALIDATION_ERROR")
    assert refused.json()["error"]["code"] == "VALIDATION_ERROR"
    assert _store_bytes(service) == store_before


# --- 5. Interruption ------------------------------------------------------------------


def test_failure_inside_the_store_update_leaves_the_session_and_retries(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _guided_with_preview(service)
    store = service._elicitation_store
    store_before = _store_bytes(service)
    preview_before = _stored(service, session_id).pending_preview
    original = store._save
    raised: list[int] = []

    def failing() -> None:
        if not raised:
            raised.append(1)
            raise RuntimeError("INJECTED: the session store save failed")
        original()

    monkeypatch.setattr(store, "_save", failing)
    with _no_model_call(), pytest.raises(RuntimeError, match="INJECTED"):
        service.change_elicitation_mode(
            session_id, "agent", requested_by=RESEARCHER, agent_id=AGENT
        )
    assert raised == [1]
    assert _store_bytes(service) == store_before
    stored = _stored(service, session_id)
    assert stored.mode == "guided"
    assert stored.agent_id is None
    assert stored.pending_preview == preview_before
    assert service.get_elicitation(session_id)["mode_changes"] == []

    view = _to_agent(service, session_id)
    assert view["mode"] == "agent"
    assert len(service.get_elicitation(session_id)["mode_changes"]) == 1
    assert _stored(service, session_id).pending_preview is None


# --- 6. The former agent cannot write -------------------------------------------------


def test_former_agent_cannot_record_or_propose_after_the_return(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _start_guided(service)
    _to_agent(service, session_id)
    _agent_propose(service, session_id)
    _to_guided(service, session_id)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)

    with pytest.raises(ValueError, match=r"^ELICITATION_STATE_CONFLICT"):
        service.record_elicitation_statement(session_id, "Another account.", recorded_by=AGENT)
    proposal = _proposal(service, session_id)
    with pytest.raises(ValueError, match=r"^ELICITATION_STATE_CONFLICT"):
        service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


# --- 7. Only the researcher approves a session that has been in agent mode -----------


@pytest.mark.parametrize("approved_by", [AGENT, "someone-else"], ids=["former-agent", "stranger"])
def test_after_a_return_to_guided_only_the_researcher_approves(
    service: GenesisService,  # noqa: F811
    approved_by: str,
) -> None:
    session_id = _start_guided(service)
    _to_agent(service, session_id)
    _to_guided(service, session_id)
    _guided_draft(service, session_id)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=r"^STAGE_APPROVAL_REQUIRED"):
        service.approve_elicitation_stage(session_id, approved_by=approved_by)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before

    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["current_stage"] == "openness"


def test_after_a_return_to_guided_an_acknowledgement_by_another_name_is_refused_first(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    AgentScriptedProvider.findings = [dict(CONTRADICTED)]
    session_id = _start_guided(service)
    _to_agent(service, session_id)
    _to_guided(service, session_id)
    view = _guided_draft(service, session_id)
    findings = _preview_of(view)["intent_check"]["findings"]
    finding_ids = [finding["id"] for finding in findings]
    assert finding_ids
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=r"^STAGE_APPROVAL_REQUIRED"):
        service.approve_elicitation_stage(
            session_id, approved_by="someone-else", acknowledged_findings=finding_ids
        )
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


def test_after_a_change_to_agent_only_the_researcher_approves(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _start_guided(service)
    _to_agent(service, session_id)
    _agent_propose(service, session_id)
    store_before = _store_bytes(service)
    for name in (AGENT, "someone-else"):
        with pytest.raises(ValueError, match=r"^STAGE_APPROVAL_REQUIRED"):
            service.approve_elicitation_stage(session_id, approved_by=name)
    assert _store_bytes(service) == store_before
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["current_stage"] == "openness"


def test_a_session_only_ever_guided_keeps_todays_approval_rule(
    service: GenesisService,  # noqa: F811
) -> None:
    """A pin: a name other than the researcher, ``assistant`` or the profile approves."""
    session_id = _start_guided(service)
    _guided_draft(service, session_id)
    approved = service.approve_elicitation_stage(session_id, approved_by="someone-else")
    assert approved["current_stage"] == "openness"


# --- 8. A guided approval writes no code ---------------------------------------------

CHANGED_RULES = RULES + "\n\n# changed by the agent\n"


def _agent_code_pending_in_guided(service: GenesisService) -> str:  # noqa: F811
    """An agent proposal with code operations, pending after a return to guided."""
    session_id = _start_guided(service)
    _guided_approve(service, session_id)
    _write_live(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})
    _to_agent(service, session_id)
    _agent_propose(service, session_id, [BIND, _code("replace", "rules.py", CHANGED_RULES)])
    assert _stored(service, session_id).pending_preview is not None
    _to_guided(service, session_id)
    stored = _stored(service, session_id)
    assert any(str(op["path"]).startswith("/code/") for op in stored.pending_patch["operations"])
    assert stored.pending_preview is None
    return session_id


def _assert_approval_writes_nothing(
    service: GenesisService,  # noqa: F811
    session_id: str,
    **kwargs: Any,
) -> None:
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    code_before = _code_files(service, SPEC_ID)
    with pytest.raises(ValueError):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER, **kwargs)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before
    assert _code_files(service, SPEC_ID) == code_before


def test_guided_approval_of_a_pending_agent_code_proposal_is_refused_without_a_preview(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_code_pending_in_guided(service)
    _assert_approval_writes_nothing(service, session_id)


def test_guided_approval_of_a_pending_agent_code_proposal_is_refused_after_a_preview(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_code_pending_in_guided(service)
    code_before = _code_files(service, SPEC_ID)
    spec_before = _spec_state(service)
    # The guided preview itself refuses the code operations.
    try:
        view = service.preview_elicitation_stage(session_id)
    except ValueError:
        pass
    else:
        errors = _preview_of(view)["validation"]["errors"]
        assert any("/code/" in json.dumps(error) for error in errors), errors
    assert _code_files(service, SPEC_ID) == code_before
    assert _spec_state(service) == spec_before
    _assert_approval_writes_nothing(service, session_id)


def test_guided_needs_review_approval_of_a_pending_code_proposal_is_refused(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """8(b): a needs-review stage approves without a preview, so only the guard refuses."""
    from tests.test_agent_declared_code_session_completed import OPENNESS_WITH_CODE

    session_id = _start_agent(service)
    _drive_to(service, session_id, "openness")
    _agent_propose(service, session_id, copy.deepcopy(OPENNESS_WITH_CODE))
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    service.reopen_elicitation_stage(session_id, "study-foundation")
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == "openness"
    assert view["stages"]["openness"]["status"] == "needs_review"

    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    AgentScriptedProvider.findings = [dict(CONTRADICTED)]
    proposed = _agent_propose(
        service, session_id, [BIND, _code("replace", "rules.py", CHANGED_RULES)]
    )
    finding_ids = [
        finding["id"] for finding in proposed["pending_preview"]["intent_check"]["findings"]
    ]
    assert service.get_elicitation(session_id)["stages"]["openness"]["status"] == "needs_review"
    _to_guided(service, session_id)
    assert _stored(service, session_id).pending_preview is None
    _assert_approval_writes_nothing(service, session_id, acknowledged_findings=finding_ids)
    _assert_approval_writes_nothing(service, session_id)
    assert _code_files(service, SPEC_ID)["rules.py"] == RULES.encode()


# --- 9. A preview belongs to the mode it ran under -----------------------------------


def test_approval_after_a_change_needs_a_fresh_preview(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_with_preview(service)
    _to_agent(service, session_id)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=r"^STAGE_INCOMPLETE"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before
    service.preview_elicitation_stage(session_id)
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["current_stage"] == "openness"

    # The other way: an agent proposal previewed, then a return to guided.
    _agent_propose(service, session_id)
    _to_guided(service, session_id)
    store_before = _store_bytes(service)
    with pytest.raises(ValueError, match=r"^STAGE_INCOMPLETE"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _store_bytes(service) == store_before
    service.preview_elicitation_stage(session_id)
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["current_stage"] == "theory"


def test_the_next_preview_runs_under_the_new_modes_checks(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_elicitation_approval import STAGE_PATCHES

    session_id = _start_guided(service)
    _guided_approve(service, session_id)
    _write_live(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})
    monkeypatch.setitem(STAGE_PATCHES, "openness", [BIND])
    view = _guided_draft(service, session_id)
    errors = _guided_errors(_preview_of(view))
    assert [error["message"] for error in errors] == [_today("proc-score", COMPUTATIONAL_REASON)]

    _to_agent(service, session_id)
    assert _stored(service, session_id).pending_preview is None
    view = service.preview_elicitation_stage(session_id)
    assert _guided_errors(_preview_of(view)) == []


# --- 10 to 13. End to end, offline ---------------------------------------------------

NEW_OPENNESS = [
    BIND,
    _code("add", "rules.py", RULES),
    _code("add", "declarations.yaml", NEW_DECLARATIONS),
]
GUIDED_TAIL = ("theory", "domain", "experiment-design")


def _start_guided_new(service: GenesisService) -> str:  # noqa: F811
    started = service.start_elicitation(
        {"specification_id": NEW_ID, "model_profile_id": PROFILE, "researcher_id": RESEARCHER}
    )
    return str(started["session_id"])


def _openness_processes(service: GenesisService) -> Any:  # noqa: F811
    path = service._specification_dir(NEW_ID) / "openness.yaml"
    return yaml.safe_load(path.read_text()).get("processes")


def _across_modes(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Criterion 10's one session, (a) to (c), with what the later criteria read."""
    from tests.test_elicitation_approval import STAGE_PATCHES

    record: dict[str, Any] = {}
    session_id = _start_guided_new(service)
    record["session_id"] = session_id

    # (a) guided: study-foundation approved, openness refused for study code.
    _guided_approve(service, session_id)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    monkeypatch.setitem(STAGE_PATCHES, "openness", [BIND])
    view = _guided_draft(service, session_id)
    guided_errors = _guided_errors(_preview_of(view))
    assert [error["message"] for error in guided_errors] == [
        _today("proc-score", COMPUTATIONAL_REASON)
    ]
    spec_before = _spec_state(service, NEW_ID)
    with pytest.raises(ValueError) as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _today("proc-score", COMPUTATIONAL_REASON) in str(refused.value)
    assert _spec_state(service, NEW_ID) == spec_before
    assert service.get_elicitation(session_id)["stages"]["openness"]["status"] != "approved"

    # (b) agent mode: the agent proposes the bound process with its code.
    _to_agent(service, session_id)
    proposed = _agent_propose(service, session_id, copy.deepcopy(NEW_OPENNESS))
    assert _guided_errors(proposed["pending_preview"]) == []
    record["openness_operations"] = list(_stored(service, session_id).pending_patch["operations"])
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["openness"]["status"] == "approved"
    assert approved["current_stage"] == "theory"
    record["code_after_agent"] = _code_files(service, NEW_ID)
    record["processes_after_agent"] = _openness_processes(service)

    # (c) back to guided for the remaining stages.
    _to_guided(service, session_id)
    record["guided_patches"] = {}
    for stage in GUIDED_TAIL:
        assert service.get_elicitation(session_id)["current_stage"] == stage
        _guided_draft(service, session_id)
        record["guided_patches"][stage] = copy.deepcopy(_stored(service, session_id).pending_patch)
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    return record


def test_one_session_completes_across_modes(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 10(d)."""
    record = _across_modes(service, monkeypatch)
    session_id = record["session_id"]
    view = service.get_elicitation(session_id)
    assert view["session_id"] == session_id
    assert view["status"] == "completed"
    assert view["mode"] == "guided"
    assert {stage: view["stages"][stage]["status"] for stage in STAGE_ORDER} == dict.fromkeys(
        STAGE_ORDER, "approved"
    )
    assert [
        service_session.session_id for service_session in service._elicitation_store.list_sessions()
    ] == [session_id]

    changes = view["mode_changes"]
    assert [(c["from"], c["to"], c["stage_id"], c["agent_id"]) for c in changes] == [
        ("guided", "agent", "openness", AGENT),
        ("agent", "guided", "theory", AGENT),
    ]
    assert all(change["requested_by"] == RESEARCHER for change in changes)

    specification = service.get_specification(NEW_ID)
    assert specification["provenance"]["origin"] == "elicitation"
    assert specification["provenance"]["sessions"] == [session_id]
    approvals = specification["elicitation_approvals"]
    assert {entry["stage"] for entry in approvals} == set(STAGE_ORDER)
    assert all(entry["approved_by"] == RESEARCHER for entry in approvals)
    openness = [entry for entry in approvals if entry["stage"] == "openness"]
    assert openness
    assert all(entry.get("proposed_by") == AGENT for entry in openness)
    assert all("proposed_by" not in entry for entry in approvals if entry["stage"] != "openness")

    versions = [int(item["version"]) for item in service.persistence.list_package_versions(NEW_ID)]
    assert versions == list(range(versions[0], versions[0] + len(versions)))
    snapshot = service.get_package_snapshot(NEW_ID, versions[-1])
    snapshot_code = {
        name[len("code/") :]: text
        for name, text in snapshot["files"].items()
        if name.startswith("code/")
    }
    live = _code_files(service, NEW_ID)
    assert set(live) == {"rules.py", "declarations.yaml"}
    assert snapshot_code == {name: data.decode("utf-8") for name, data in live.items()}


def test_the_session_across_modes_compiles_with_the_approved_code(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 11."""
    from genesis.service import _process_code_labels

    record = _across_modes(service, monkeypatch)
    build = service.compile_study(None, "builds/across-modes", specification_id=NEW_ID)
    assert not build.get("issues"), build.get("issues")
    build_path = Path(build["path"])
    if not build_path.is_absolute():
        build_path = service.resolve_path(build_path)
    approved = {
        str(op["path"])[len("/code/") :]: str(op["value"]).encode("utf-8")
        for op in record["openness_operations"]
        if str(op["path"]).startswith("/code/")
    }
    assert approved == {"rules.py": RULES.encode(), "declarations.yaml": NEW_DECLARATIONS.encode()}
    for name, data in approved.items():
        assert (build_path / "closure" / "code" / name).read_bytes() == data, name
    processes = json.loads((build_path / "processes.json").read_text())
    labels = _process_code_labels(processes, build_path)
    assert labels["proc-score"]["opaque"] is False
    assert labels["proc-score"]["outside_code"] is False


def _references(processes: Any) -> list[str]:
    found: list[str] = []
    for process in processes or []:
        parameters = (process.get("executor") or {}).get("parameters") or {}
        for key in ("entry_point", "function"):
            if key in parameters:
                found.append(str(parameters[key]))
    return found


def test_the_guided_stages_write_no_code(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 12."""
    record = _across_modes(service, monkeypatch)
    for stage, patch in record["guided_patches"].items():
        assert patch is not None, stage
        paths = [str(op["path"]) for op in patch["operations"]]
        assert not any(path.startswith("/code/") for path in paths), (stage, paths)
        assert "supplied_at_run_time" not in json.dumps(patch), stage
    processes = _openness_processes(service)
    assert processes == record["processes_after_agent"]
    assert all(reference.startswith("package:") for reference in _references(processes))
    assert not any(
        (process.get("executor") or {}).get("supplied_at_run_time") for process in processes
    )
    assert _code_files(service, NEW_ID) == record["code_after_agent"]


def test_reapproval_after_the_session_reads_the_current_mode(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 13: the T2 rule, read by the session's current mode."""
    record = _across_modes(service, monkeypatch)
    session_id = record["session_id"]
    service.reopen_elicitation_stage(session_id, "study-foundation")
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = service.get_elicitation(session_id)
    assert view["mode"] == "guided"
    assert view["current_stage"] == "openness"
    assert view["stages"]["openness"]["status"] == "needs_review"

    store_before = _store_bytes(service)
    spec_before = _spec_state(service, NEW_ID)
    with pytest.raises(ValueError) as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _today("proc-score", COMPUTATIONAL_REASON) in str(refused.value)
    assert _store_bytes(service) == store_before
    assert _spec_state(service, NEW_ID) == spec_before

    _to_agent(service, session_id)
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["openness"]["status"] == "approved"
    assert _code_files(service, NEW_ID) == record["code_after_agent"]


# --- 14. Documentation ----------------------------------------------------------------


def test_architecture_section_describes_the_change_of_mode() -> None:
    """Criterion 14: §5.1 says each rule in its own words; the route list names ``mode``.

    Each check names terms the paragraph cannot make its point without; the
    wording around them is the Developer's.
    """
    section = _normalized_text(_section_5_1())
    lowered = section.lower()
    # The researcher may change an open session's mode, in either direction.
    assert "change_elicitation_mode" in section or "change of mode" in lowered
    assert re.search(r"either direction|and back|in both directions", lowered)
    # The session, its specification and its record stay one.
    assert re.search(r"(one|same) session", lowered)
    # Each change is recorded.
    assert "mode_changes" in section
    # A session that has been in agent mode is approved only by its researcher.
    assert re.search(r"(been|was ever|ever been) in agent mode", lowered)
    assert "researcher_id" in section
    # A guided session never writes code.
    assert re.search(r"guided (path|session)[^.]*(never|no|not|refuses)[^.]*code", lowered)

    text = read_private(ARCHITECTURE)
    start = text.index("### HTTP")
    end = text.index("### Web UI", start)
    routes = text[start:end]
    line = next(item for item in routes.splitlines() if "/elicitation/sessions..." in item)
    assert re.search(r"(?<=[/( `])mode(?=[/) `,;])", line), line
