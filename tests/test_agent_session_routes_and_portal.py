"""Issue #367: an agent works an elicitation session through the HTTP server.

The slice adds two routes, each a thin call inside
``execute_elicitation_mutation``:

- ``POST /elicitation/sessions/{id}/statements`` with
  ``{statement, recorded_by, question?, expected_version?}`` calls
  ``record_elicitation_statement``;
- ``POST /elicitation/sessions/{id}/proposals`` with
  ``{proposal, proposed_by, expected_version?}`` calls
  ``propose_elicitation_edit``.

The session view (``get_elicitation`` and ``GET /elicitation/sessions/{id}``)
adds ``recorded_by`` to each turn and ``pending_proposed_by`` to the view.

The tests reach the slice only through those routes, ``POST
/elicitation/sessions``, ``POST /approve``, ``GET /elicitation/sessions/{id}``,
``GenesisService.get_elicitation`` and ``docs/GENESIS_Architecture.md`` read
as text. Session set-up and the service-side comparison reuse the existing
service methods. Every test is offline: the intent check is off and the
provider is scripted (``tests/test_agent_edits_through_session.py``'s
fixture); where a test pins "no model call" the provider raises on any call.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from genesis.app import _service_error, create_app
from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_code_proposals_previewed import (
    RULES,
    _code,
    _declaration,
    _declarations_text,
)
from tests.test_agent_edits_through_session import (
    AGENT,
    PROFILE,
    RESEARCHER,
    SPEC_ID,
    STAGE_ORDER,
    AgentScriptedProvider,
    _drive_to,
    _spec_state,
    _start_agent,
    _start_guided,
    _store_bytes,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_elicitation_approval import STAGE_PATCHES

REPO = Path(__file__).resolve().parent.parent
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"
BASE_URL = "http://127.0.0.1"
SESSIONS = "/elicitation/sessions"

# The guided view's keys and turn keys on dev at a854d74, before this slice.
GUIDED_VIEW_KEYS = {
    "session_id",
    "specification_id",
    "workflow_id",
    "workflow_version",
    "model_profile_id",
    "researcher_id",
    "mode",
    "agent_id",
    "current_stage",
    "status",
    "base_specification_version",
    "current_question",
    "current_suggestions",
    "clarification",
    "stages",
    "turns",
    "invalidations",
    "pending_preview",
    "last_assistant_attempts",
    "allowed_actions",
    "editable_sections",
}
# Issue #373 adds ``created_at`` to each view turn, so the portal can place a
# change of mode among a stage's turns.
GUIDED_TURN_KEYS = {
    "id",
    "stage_id",
    "question",
    "answer",
    "response_mode",
    "provider",
    "model",
    "created_at",
}

BOUND = "package:rules:score"
DECLARATIONS = _declarations_text(_declaration("score-rule", "rules", "score"))
BIND = {
    "op": "replace",
    "path": "/openness/processes",
    "value": [
        {
            "id": "proc-score",
            "executor": {"mode": "computational", "parameters": {"entry_point": BOUND}},
            "context_policy": "public",
            "trigger": {"type": "phase", "phase": 0, "repeat": True},
        }
    ],
}
OPENNESS_WITH_CODE = [
    BIND,
    _code("add", "rules.py", RULES),
    _code("add", "declarations.yaml", DECLARATIONS),
]


@pytest.fixture
def client(service: GenesisService) -> TestClient:  # noqa: F811
    return TestClient(create_app(service=service), base_url=BASE_URL)


# --- helpers ------------------------------------------------------------------------


def _url(session_id: str, action: str) -> str:
    return f"{SESSIONS}/{session_id}/{action}"


def _error_code(response: Any) -> str:
    return str(response.json()["error"]["code"])


def _status_for(code: str) -> int:
    """The status ``_service_error`` gives a domain code today."""
    return _service_error(ValueError(f"{code}: refused")).status_code


def _start_payload(**extra: Any) -> dict[str, Any]:
    return {
        "specification_id": SPEC_ID,
        "model_profile_id": PROFILE,
        "researcher_id": RESEARCHER,
        **extra,
    }


def _http_start_agent(client: TestClient) -> str:
    response = client.post(SESSIONS, json=_start_payload(mode="agent", agent_id=AGENT))
    assert response.status_code == 201, response.text
    return str(response.json()["session_id"])


def _get(client: TestClient, session_id: str) -> dict[str, Any]:
    response = client.get(f"{SESSIONS}/{session_id}")
    assert response.status_code == 200, response.text
    return dict(response.json())


def _state(client: TestClient, service: GenesisService, session_id: str) -> tuple[Any, ...]:  # noqa: F811
    return _store_bytes(service), _spec_state(service), _get(client, session_id)


def _http_proposal(
    view: dict[str, Any],
    operations: list[dict[str, Any]] | None = None,
    *,
    stage_id: str | None = None,
) -> dict[str, Any]:
    """A proposal for the view's current stage, built from the view alone."""
    stage = str(view["current_stage"])
    ops = operations if operations is not None else list(STAGE_PATCHES[stage])
    cited = [int(view["turns"][-1]["id"])]
    return {
        "stage_id": stage_id or stage,
        "base_specification_version": int(view["base_specification_version"]),
        "operations": ops,
        "evidence": [{"target": op["path"], "source_turns": list(cited)} for op in ops],
        "assumptions": [],
        "unresolved_questions": [],
        "affected_checklist_items": [],
    }


def _record(client: TestClient, session_id: str, statement: str, **headers: str) -> Any:
    return client.post(
        _url(session_id, "statements"),
        json={"statement": statement, "recorded_by": AGENT},
        headers=headers or None,
    )


def _record_ok(client: TestClient, session_id: str, statement: str) -> dict[str, Any]:
    response = _record(client, session_id, statement)
    assert response.status_code == 200, response.text
    return dict(response.json())


def _propose_ok(client: TestClient, session_id: str, proposal: dict[str, Any]) -> dict[str, Any]:
    response = client.post(
        _url(session_id, "proposals"), json={"proposal": proposal, "proposed_by": AGENT}
    )
    assert response.status_code == 200, response.text
    return dict(response.json())


def _agent_with_statement(client: TestClient) -> str:
    session_id = _http_start_agent(client)
    _record_ok(client, session_id, "The study is about neighbourhood trust.")
    return session_id


def _route_request(client: TestClient, route: str, session_id: str) -> dict[str, Any]:
    """A valid body for ``route`` on an agent session that has one statement."""
    if route == "statements":
        return {"statement": "The researcher adds a detail.", "recorded_by": AGENT}
    return {"proposal": _http_proposal(_get(client, session_id)), "proposed_by": AGENT}


ROUTES = ["statements", "proposals"]


# --- 1. Start ------------------------------------------------------------------------


def test_agent_mode_start_over_http_returns_the_agent_view(
    client: TestClient,
) -> None:
    response = client.post(SESSIONS, json=_start_payload(mode="agent", agent_id=AGENT))
    assert response.status_code == 201
    view = response.json()
    assert view["mode"] == "agent"
    assert view["agent_id"] == AGENT
    assert _get(client, view["session_id"])["agent_id"] == AGENT


@pytest.mark.parametrize(
    "agent_id",
    [None, "", "   ", RESEARCHER, "assistant", PROFILE],
    ids=["missing", "empty", "blank", "researcher", "assistant", "model-profile"],
)
def test_agent_mode_start_over_http_refuses_an_invalid_agent_id(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    agent_id: str | None,
) -> None:
    payload = _start_payload(mode="agent")
    if agent_id is not None:
        payload["agent_id"] = agent_id
    sessions_before = service._elicitation_store.list_sessions()
    listed_before = client.get(SESSIONS).json()
    response = client.post(SESSIONS, json=payload)
    assert response.status_code == 422
    assert _error_code(response) == "VALIDATION_ERROR"
    assert service._elicitation_store.list_sessions() == sessions_before
    assert client.get(SESSIONS).json() == listed_before


# --- 2. Statements -------------------------------------------------------------------


def test_statement_route_records_the_agent_turn_without_a_model_call(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _http_start_agent(client)
    stage = _get(client, session_id)["current_stage"]
    spec_before = _spec_state(service)
    monkeypatch.setattr(AgentScriptedProvider, "forbid", True)
    calls_before = len(AgentScriptedProvider.calls)

    response = client.post(
        _url(session_id, "statements"),
        json={
            "statement": "The study is about neighbourhood trust.",
            "recorded_by": AGENT,
            "question": "What is the study about?",
        },
    )
    assert response.status_code == 200, response.text
    view = response.json()
    assert view["session_id"] == session_id
    last = view["turns"][-1]
    assert last["answer"] == "The study is about neighbourhood trust."
    assert last["stage_id"] == stage
    assert last["recorded_by"] == AGENT
    assert len(AgentScriptedProvider.calls) == calls_before
    assert _spec_state(service) == spec_before
    assert _get(client, session_id)["turns"][-1]["recorded_by"] == AGENT


# --- 3. Proposals --------------------------------------------------------------------


def test_proposal_route_stores_a_pending_preview_with_its_proposer(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_with_statement(client)
    spec_before = _spec_state(service)
    view = _propose_ok(client, session_id, _http_proposal(_get(client, session_id)))
    assert view["session_id"] == session_id
    assert view["pending_preview"] is not None
    assert view["pending_proposed_by"] == AGENT
    assert _get(client, session_id)["pending_proposed_by"] == AGENT
    assert _spec_state(service) == spec_before


def test_openness_code_proposal_over_http_previews_as_the_service_does(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _start_agent(service)
    _drive_to(service, session_id, "openness")
    _record_ok(client, session_id, "The score rule sets the counter each phase.")
    proposal = _http_proposal(_get(client, session_id), copy.deepcopy(OPENNESS_WITH_CODE))
    spec_before = _spec_state(service)

    over_http = _propose_ok(client, session_id, proposal)["pending_preview"]
    assert _spec_state(service) == spec_before
    assert over_http["declarations"]
    assert "code/rules.py" in over_http["diffs"]

    # The same proposal through the service, on the same pinned base.
    direct = service.propose_elicitation_edit(
        session_id, copy.deepcopy(proposal), proposed_by=AGENT
    )["pending_preview"]
    assert over_http["declarations"] == direct["declarations"]
    assert over_http["diffs"]["code/rules.py"] == direct["diffs"]["code/rules.py"]


# --- 4. Refusals pass through unchanged ---------------------------------------------


def _guided_with_turn(service: GenesisService) -> str:  # noqa: F811
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    return session_id


REFUSALS = [
    pytest.param("statements", "guided", "ELICITATION_STATE_CONFLICT", id="statement-guided"),
    pytest.param("statements", "wrong-agent", "VALIDATION_ERROR", id="statement-wrong-agent"),
    pytest.param("statements", "blank", "VALIDATION_ERROR", id="statement-blank"),
    pytest.param("proposals", "guided", "ELICITATION_STATE_CONFLICT", id="proposal-guided"),
    pytest.param("proposals", "wrong-agent", "VALIDATION_ERROR", id="proposal-wrong-agent"),
    pytest.param("proposals", "other-stage", "ASSISTANT_OUTPUT_INVALID", id="proposal-other-stage"),
]


@pytest.mark.parametrize(("route", "case", "code"), REFUSALS)
def test_new_route_passes_the_service_refusal_through_unchanged(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    route: str,
    case: str,
    code: str,
) -> None:
    if case == "guided":
        session_id = _guided_with_turn(service)
    else:
        session_id = _agent_with_statement(client)
    view = _get(client, session_id)

    if route == "statements":
        body: dict[str, Any] = {
            "statement": "   " if case == "blank" else "Another account.",
            "recorded_by": "someone-else" if case == "wrong-agent" else AGENT,
        }
    else:
        if case == "guided":
            view = {**view, "turns": view["turns"] or [{"id": 1}]}
        other = "theory" if case == "other-stage" else None
        body = {
            "proposal": _http_proposal(view, stage_id=other),
            "proposed_by": "someone-else" if case == "wrong-agent" else AGENT,
        }

    before = _state(client, service, session_id)
    response = client.post(_url(session_id, route), json=body)
    assert response.status_code == _status_for(code), response.text
    assert _error_code(response) == code
    assert _state(client, service, session_id) == before


# --- 5. The Origin check ------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "headers",
    [{"Origin": "http://example.com"}, {"Sec-Fetch-Site": "cross-site"}],
    ids=["foreign-origin", "cross-site"],
)
def test_new_route_refuses_another_site_and_writes_nothing(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    route: str,
    headers: dict[str, str],
) -> None:
    session_id = _agent_with_statement(client)
    body = _route_request(client, route, session_id)
    before = _state(client, service, session_id)

    refused = client.post(_url(session_id, route), json=body, headers=headers)
    assert refused.status_code == 403
    assert _error_code(refused) == "FORBIDDEN_ORIGIN"
    assert _state(client, service, session_id) == before

    # The same request from the server's own page is accepted: the route exists
    # and the 403 above came from the Origin check alone.
    accepted = client.post(_url(session_id, route), json=body, headers={"Origin": BASE_URL})
    assert accepted.status_code == 200, accepted.text


# --- 6. The idempotent path ----------------------------------------------------------


def _count_previews(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> list[str]:  # noqa: F811
    calls: list[str] = []
    original = service.preview_elicitation_stage

    def counting(session_id: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(session_id)
        return original(session_id, *args, **kwargs)

    monkeypatch.setattr(service, "preview_elicitation_stage", counting)
    return calls


@pytest.mark.parametrize("route", ROUTES)
def test_new_route_replays_the_same_idempotency_key(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    session_id = _agent_with_statement(client)
    body = _route_request(client, route, session_id)
    turns_before = len(_get(client, session_id)["turns"])
    previews = _count_previews(service, monkeypatch)
    headers = {"Idempotency-Key": f"{route}-1"}

    first = client.post(_url(session_id, route), json=body, headers=headers)
    assert first.status_code == 200, first.text
    previews_after_first = len(previews)
    second = client.post(_url(session_id, route), json=body, headers=headers)
    assert second.status_code == 200
    assert second.json() == first.json()

    assert len(previews) == previews_after_first
    turns = _get(client, session_id)["turns"]
    if route == "statements":
        assert len(turns) == turns_before + 1
    else:
        assert previews_after_first == 1
        assert len(turns) == turns_before


@pytest.mark.parametrize("route", ROUTES)
def test_new_route_refuses_a_reused_key_with_a_different_body(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    route: str,
) -> None:
    session_id = _agent_with_statement(client)
    body = _route_request(client, route, session_id)
    headers = {"Idempotency-Key": f"{route}-conflict"}
    first = client.post(_url(session_id, route), json=body, headers=headers)
    assert first.status_code == 200, first.text

    changed = copy.deepcopy(body)
    if route == "statements":
        changed["statement"] = "A different account."
    else:
        changed["proposal"]["operations"][0] = {
            **changed["proposal"]["operations"][0],
            "value": "A different value",
        }
    before = _state(client, service, session_id)
    conflict = client.post(_url(session_id, route), json=changed, headers=headers)
    assert conflict.status_code == _status_for("IDEMPOTENCY_CONFLICT")
    assert _error_code(conflict) == "IDEMPOTENCY_CONFLICT"
    assert _state(client, service, session_id) == before


@pytest.mark.parametrize("route", ROUTES)
def test_new_route_refuses_a_stale_expected_version(
    client: TestClient,
    service: GenesisService,  # noqa: F811
    route: str,
) -> None:
    session_id = _agent_with_statement(client)
    body = _route_request(client, route, session_id)
    base = int(_get(client, session_id)["base_specification_version"])
    before = _state(client, service, session_id)

    stale = client.post(_url(session_id, route), json={**body, "expected_version": base + 98})
    assert stale.status_code == _status_for("PATCH_BASE_STALE")
    assert _error_code(stale) == "PATCH_BASE_STALE"
    assert _state(client, service, session_id) == before

    # The session's own base version is accepted.
    current = client.post(_url(session_id, route), json={**body, "expected_version": base})
    assert current.status_code == 200, current.text


# --- 7. A whole agent session over HTTP ----------------------------------------------


def test_agent_session_completes_over_http_and_only_the_researcher_approves(
    client: TestClient,
) -> None:
    session_id = _http_start_agent(client)
    for stage in STAGE_ORDER:
        view = _get(client, session_id)
        assert view["current_stage"] == stage
        view = _record_ok(client, session_id, f"The researcher's account of {stage}.")
        view = _propose_ok(client, session_id, _http_proposal(view))
        assert view["pending_proposed_by"] == AGENT
        approvals_before = (
            client.get(f"/specifications/{SPEC_ID}").json().get("elicitation_approvals", [])
        )

        refused = client.post(_url(session_id, "approve"), json={"approved_by": AGENT})
        assert refused.status_code == _status_for("STAGE_APPROVAL_REQUIRED")
        assert _error_code(refused) == "STAGE_APPROVAL_REQUIRED"
        still = _get(client, session_id)
        assert still["current_stage"] == stage
        assert still["stages"][stage]["status"] != "approved"
        assert still["pending_preview"] is not None
        assert still["pending_proposed_by"] == AGENT
        assert (
            client.get(f"/specifications/{SPEC_ID}").json().get("elicitation_approvals", [])
            == approvals_before
        )

        approved = client.post(
            _url(session_id, "approve"), json={"approved_by": view["researcher_id"]}
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["stages"][stage]["status"] == "approved"

    final = _get(client, session_id)
    assert final["status"] == "completed"
    specification = client.get(f"/specifications/{SPEC_ID}")
    assert specification.status_code == 200
    approvals = specification.json()["elicitation_approvals"]
    agent_approvals = approvals[-len(STAGE_ORDER) :]
    assert [record["stage"] for record in agent_approvals] == list(STAGE_ORDER)
    assert all(record["proposed_by"] == AGENT for record in agent_approvals)
    assert all(record["approved_by"] == RESEARCHER for record in agent_approvals)


# --- 8. The session view ------------------------------------------------------------


def test_view_turns_carry_their_recorder(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    agent = _agent_with_statement(client)
    for view in (service.get_elicitation(agent), _get(client, agent)):
        assert [turn["recorded_by"] for turn in view["turns"]] == [AGENT]

    guided = _guided_with_turn(service)
    for view in (service.get_elicitation(guided), _get(client, guided)):
        assert view["turns"]
        assert all(turn["recorded_by"] is None for turn in view["turns"])


def test_view_turn_from_a_researcher_edit_has_no_recorder(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_with_statement(client)
    _propose_ok(client, session_id, _http_proposal(_get(client, session_id)))
    study = yaml.safe_load(service.get_specification(SPEC_ID)["files"]["study.yaml"])
    study["title"] = "Edited by the researcher"
    service.edit_elicitation_draft(session_id, "study.yaml", yaml.safe_dump(study))
    turns = service.get_elicitation(session_id)["turns"]
    assert turns[0]["recorded_by"] == AGENT
    assert turns[-1]["response_mode"] == "edited"
    assert turns[-1]["recorded_by"] is None


def _proposers(client: TestClient, service: GenesisService, session_id: str) -> list[Any]:  # noqa: F811
    return [
        service.get_elicitation(session_id)["pending_proposed_by"],
        _get(client, session_id)["pending_proposed_by"],
    ]


def test_view_pending_proposer_is_cleared_by_a_researcher_edit(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_with_statement(client)
    assert _proposers(client, service, session_id) == [None, None]
    _propose_ok(client, session_id, _http_proposal(_get(client, session_id)))
    assert _proposers(client, service, session_id) == [AGENT, AGENT]
    study = yaml.safe_load(service.get_specification(SPEC_ID)["files"]["study.yaml"])
    study["title"] = "Edited by the researcher"
    service.edit_elicitation_draft(session_id, "study.yaml", yaml.safe_dump(study))
    assert _proposers(client, service, session_id) == [None, None]


def test_view_pending_proposer_is_cleared_by_a_model_draft(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_with_statement(client)
    _propose_ok(client, session_id, _http_proposal(_get(client, session_id)))
    assert _proposers(client, service, session_id) == [AGENT, AGENT]
    service.draft_elicitation(session_id)
    assert _proposers(client, service, session_id) == [None, None]


def test_view_pending_proposer_is_cleared_by_approval_and_advance(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_with_statement(client)
    _propose_ok(client, session_id, _http_proposal(_get(client, session_id)))
    assert _proposers(client, service, session_id) == [AGENT, AGENT]
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    assert _proposers(client, service, session_id) == [None, None]

    # A reopen, a proposal on the reopened stage and its approval: the advance
    # restores the kept openness draft, which is not the agent's proposal.
    _record_ok(client, session_id, "The openness account.")
    _propose_ok(client, session_id, _http_proposal(_get(client, session_id)))
    assert _proposers(client, service, session_id) == [AGENT, AGENT]
    service.reopen_elicitation_stage(session_id, "study-foundation")
    assert _proposers(client, service, session_id) == [None, None]
    _record_ok(client, session_id, "The foundation, again.")
    _propose_ok(client, session_id, _http_proposal(_get(client, session_id)))
    assert _proposers(client, service, session_id) == [AGENT, AGENT]
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == "openness"
    assert _proposers(client, service, session_id) == [None, None]


def test_guided_view_adds_only_the_two_new_keys(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_with_turn(service)
    service.draft_elicitation(session_id)
    for view in (service.get_elicitation(session_id), _get(client, session_id)):
        assert set(view) == GUIDED_VIEW_KEYS | {"mode_changes", "pending_proposed_by"}
        assert view["mode"] == "guided"
        assert view["agent_id"] is None
        assert view["mode_changes"] == []
        assert view["pending_proposed_by"] is None
        assert view["turns"]
        for turn in view["turns"]:
            assert set(turn) == GUIDED_TURN_KEYS | {"recorded_by"}
            assert turn["recorded_by"] is None


def test_guided_view_keeps_every_other_value(
    client: TestClient,
    service: GenesisService,  # noqa: F811
) -> None:
    """The guided view, the additive keys left out, is what the session holds."""
    session_id = _guided_with_turn(service)
    view = _get(client, session_id)
    stored = service._elicitation_store.get(session_id)
    stripped = {
        key: value
        for key, value in view.items()
        if key not in {"mode_changes", "pending_proposed_by"}
    }
    stripped["turns"] = [
        {key: value for key, value in turn.items() if key != "recorded_by"}
        for turn in view["turns"]
    ]
    assert set(stripped) == GUIDED_VIEW_KEYS
    assert stripped["turns"] == [
        {
            "id": turn.id,
            "stage_id": turn.stage_id,
            "question": turn.question,
            "answer": turn.answer,
            "response_mode": turn.response_mode,
            "provider": turn.provider,
            "model": turn.model,
            "created_at": turn.created_at,
        }
        for turn in stored.turns
    ]
    assert stripped["pending_preview"] == stored.pending_preview
    assert stripped["status"] == stored.status
    assert stripped["current_stage"] == stored.current_stage
    assert json.loads(json.dumps(stripped)) == stripped


# --- 9. Architecture ----------------------------------------------------------------


def _section(text: str, heading: str, following: str) -> str:
    start = text.index(heading)
    end = text.index(following, start + len(heading))
    return text[start:end]


def test_architecture_names_the_routes_and_view_keys_for_agent_sessions() -> None:
    text = read_private(ARCHITECTURE)
    lifecycle = _section(text, "### 5.1", "### 5.2")
    agent = lifecycle[lifecycle.index("**Agent-mode sessions.**") :]
    agent = agent[: agent.index("\n\n")]
    for needle in ("/statements", "/proposals", "recorded_by", "pending_proposed_by"):
        assert needle in agent, needle


def test_architecture_lists_the_new_routes_under_the_origin_check() -> None:
    text = read_private(ARCHITECTURE)
    interfaces = _section(text, "## 7. Interfaces", "## 8.")
    line = next(
        line for line in interfaces.splitlines() if line.startswith("- `/elicitation/sessions")
    )
    assert "statements" in line
    assert "proposals" in line
    assert "Origin check" in line
