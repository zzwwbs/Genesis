"""Issue #359: an agent works inside an elicitation session.

The agent records the researcher's statements as turns and submits edits as
proposals that carry evidence. A proposal is previewed against the session's
pinned base and changes nothing in the specification; only the researcher's
approval of the stage applies it, and the agent can never approve.

Every test is offline: the provider is scripted, and where a test pins "no
model call" the provider raises on any call. The methods this slice adds
(``record_elicitation_statement``, ``propose_elicitation_edit``) and the
fields it adds (``mode``, ``agent_id``, ``pending_proposed_by``,
``recorded_by``) are reached only inside the tests, so the file collects
before the slice's code exists.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml

from genesis.elicitation import SpecificationPatch
from genesis.intent_check import SYSTEM as INTENT_SYSTEM
from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_elicitation_approval import STAGE_PATCHES, StageScriptedProvider

SPEC_ID = "agent-study"
PROFILE = "scripted-profile"
AGENT = "agent-7"
RESEARCHER = "researcher"
STAGE_ORDER = ("study-foundation", "openness", "theory", "domain", "experiment-design")
AGENT_RECORD_KEYS = ("proposed_by", "evidence", "assumptions")
CONTRADICTED = {
    "verdict": "contradicted",
    "declaration": "/study/title",
    "researcher_said": "The study is about neighbourhood trust.",
    "draft_says": "title: Agent title",
    "consequence": "the title does not name what the researcher said",
}
ABSENT = "<absent>"


class AgentScriptedProvider(StageScriptedProvider):
    """The stage-approval script, a scripted intent check, and a call log.

    ``forbid`` makes every call raise, so a test can pin that a path makes no
    model call. ``on_intent`` runs once, inside the first intent-check request
    that arrives after it is set.
    """

    forbid: ClassVar[bool] = False
    findings: ClassVar[list[dict[str, Any]]] = []
    on_intent: ClassVar[Callable[[], None] | None] = None
    calls: ClassVar[list[Any]] = []

    def generate(self, request) -> ProviderResponse:
        type(self).calls.append(request)
        if type(self).forbid:
            raise AssertionError("PROVIDER_CALLED: this path must make no model call")
        if request.system == INTENT_SYSTEM:
            hook = type(self).on_intent
            if hook is not None:
                type(self).on_intent = None
                hook()
            text = json.dumps({"findings": list(type(self).findings)})
            return ProviderResponse(text, self.provider, "m", "req-intent")
        return super().generate(request)


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GenesisService]:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", AgentScriptedProvider)
    monkeypatch.setattr(AgentScriptedProvider, "forbid", False)
    monkeypatch.setattr(AgentScriptedProvider, "findings", [])
    monkeypatch.setattr(AgentScriptedProvider, "on_intent", None)
    monkeypatch.setattr(AgentScriptedProvider, "calls", [])
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": PROFILE,
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": SPEC_ID, "title": "Start", "description": "draft"})
    try:
        yield genesis
    finally:
        genesis.close()


# --- helpers ------------------------------------------------------------------------


def _start_agent(service: GenesisService, specification_id: str = SPEC_ID) -> str:
    started = service.start_elicitation(
        {
            "specification_id": specification_id,
            "model_profile_id": PROFILE,
            "researcher_id": RESEARCHER,
            "mode": "agent",
            "agent_id": AGENT,
        }
    )
    return str(started["session_id"])


def _start_guided(service: GenesisService) -> str:
    started = service.start_elicitation(
        {"specification_id": SPEC_ID, "model_profile_id": PROFILE, "researcher_id": RESEARCHER}
    )
    return str(started["session_id"])


def _store_path(service: GenesisService) -> Path:
    return service.workspace / ".genesis" / "elicitation-sessions.json"


def _store_bytes(service: GenesisService) -> bytes:
    return _store_path(service).read_bytes()


def _spec_state(service: GenesisService, specification_id: str = SPEC_ID) -> tuple[Any, ...]:
    """Every file's bytes, ``metadata.json``'s version, and the package-version list."""
    directory = service._specification_dir(specification_id)
    files = {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
    version = json.loads((directory / "metadata.json").read_text())["version"]
    versions = service.persistence.list_package_versions(specification_id)
    return files, version, versions


def _stored(service: GenesisService, session_id: str) -> Any:
    return service._elicitation_store.get(session_id)


def _proposed_by(service: GenesisService, session_id: str) -> Any:
    return getattr(_stored(service, session_id), "pending_proposed_by", ABSENT)


def _state(service: GenesisService, session_id: str) -> str:
    return str(service.get_elicitation(session_id)["current_stage"])


def _proposal(
    service: GenesisService,
    session_id: str,
    *,
    operations: list[dict[str, Any]] | None = None,
    turns: list[int] | None = None,
    assumptions: list[dict[str, Any]] | None = None,
    stage_id: str | None = None,
    base: int | None = None,
) -> dict[str, Any]:
    """A proposal for the current stage, each operation's evidence citing ``turns``."""
    view = service.get_elicitation(session_id)
    stage = stage_id or str(view["current_stage"])
    ops = operations if operations is not None else list(STAGE_PATCHES[str(view["current_stage"])])
    cited = turns if turns is not None else [int(view["turns"][-1]["id"])]
    return {
        "stage_id": stage,
        "base_specification_version": (
            base if base is not None else int(view["base_specification_version"])
        ),
        "operations": ops,
        "evidence": [{"target": op["path"], "source_turns": list(cited)} for op in ops],
        "assumptions": list(assumptions or []),
        "unresolved_questions": [],
        "affected_checklist_items": [],
    }


def _normalized(proposal: dict[str, Any]) -> dict[str, Any]:
    return SpecificationPatch.model_validate(proposal).model_dump(mode="json")


def _state_and_propose(
    service: GenesisService, session_id: str, **kwargs: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record a statement, then propose the stage's sections citing it."""
    stage = _state(service, session_id)
    service.record_elicitation_statement(
        session_id, f"The researcher's account of {stage}.", recorded_by=AGENT
    )
    proposal = _proposal(service, session_id, **kwargs)
    view = service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    return proposal, view


def _approve_current_stage(service: GenesisService, session_id: str) -> dict[str, Any]:
    _state_and_propose(service, session_id)
    return service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)


def _drive_to(service: GenesisService, session_id: str, stage_id: str) -> None:
    while _state(service, session_id) != stage_id:
        _approve_current_stage(service, session_id)


def _completed_agent_session(service: GenesisService) -> str:
    session_id = _start_agent(service)
    for _stage in STAGE_ORDER:
        _approve_current_stage(service, session_id)
    assert service.get_elicitation(session_id)["status"] == "completed"
    return session_id


def _cancelled_agent_session(service: GenesisService) -> str:
    # ``cancel_elicitation`` deletes the session; the engine's cancel is what
    # leaves a stored session whose status is ``cancelled``.
    session_id = _start_agent(service)
    service._elicitation_engine.cancel(session_id)
    assert _stored(service, session_id).status == "cancelled"
    return session_id


def _needs_review_theory(service: GenesisService) -> str:
    """An agent session whose current stage is ``theory``, marked ``needs_review``.

    Theory is approved once, then ``openness`` is reopened and re-approved, so
    the advance lands on a theory stage the reopen marked.
    """
    session_id = _start_agent(service)
    _drive_to(service, session_id, "domain")
    service.reopen_elicitation_stage(session_id, "openness")
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == "theory"
    assert view["stages"]["theory"]["status"] == "needs_review"
    assert view["pending_preview"] is None
    return session_id


def _accepted_section(service: GenesisService, filename: str) -> Any:
    return yaml.safe_load(service.get_specification(SPEC_ID)["files"][filename])


# --- 1. Start -----------------------------------------------------------------------


def test_start_defaults_to_guided_mode(service: GenesisService) -> None:
    view = service.get_elicitation(_start_guided(service))
    assert view["mode"] == "guided"
    assert view["agent_id"] is None


def test_start_agent_mode_records_the_agent(service: GenesisService) -> None:
    session_id = _start_agent(service)
    view = service.get_elicitation(session_id)
    assert view["mode"] == "agent"
    assert view["agent_id"] == AGENT
    assert view["researcher_id"] == RESEARCHER


@pytest.mark.parametrize(
    "agent_id",
    [None, "", "   ", RESEARCHER, "assistant", PROFILE],
    ids=["missing", "empty", "blank", "researcher", "assistant", "model-profile"],
)
def test_start_agent_mode_refuses_an_invalid_agent_id(
    service: GenesisService, agent_id: str | None
) -> None:
    payload: dict[str, Any] = {
        "specification_id": "fresh-study",
        "model_profile_id": PROFILE,
        "researcher_id": RESEARCHER,
        "mode": "agent",
    }
    if agent_id is not None:
        payload["agent_id"] = agent_id
    sessions_before = service._elicitation_store.list_sessions()
    with pytest.raises(ValueError, match=r"^VALIDATION_ERROR: .*agent_id"):
        service.start_elicitation(payload)
    assert service._elicitation_store.list_sessions() == sessions_before
    assert not service._specification_dir("fresh-study").exists()
    with pytest.raises(KeyError):
        service.get_specification("fresh-study")


@pytest.mark.parametrize("mode", ["manual", "Agent", "GUIDED"])
def test_start_refuses_an_unknown_mode(service: GenesisService, mode: str) -> None:
    sessions_before = service._elicitation_store.list_sessions()
    with pytest.raises(ValueError, match=r"^VALIDATION_ERROR: .*mode"):
        service.start_elicitation(
            {
                "specification_id": "fresh-study",
                "model_profile_id": PROFILE,
                "researcher_id": RESEARCHER,
                "mode": mode,
                "agent_id": AGENT,
            }
        )
    assert service._elicitation_store.list_sessions() == sessions_before
    assert not service._specification_dir("fresh-study").exists()


# --- 2 and 8. Sessions saved before this change ---------------------------------


def test_session_saved_without_the_new_keys_loads_as_guided(service: GenesisService) -> None:
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.close()
    path = _store_path(service)
    saved = json.loads(path.read_text())
    for stored in saved["sessions"].values():
        for key in ("mode", "agent_id", "pending_proposed_by"):
            stored.pop(key, None)
        for turn in stored["turns"]:
            turn.pop("recorded_by", None)
    path.write_text(json.dumps(saved))

    resumed = GenesisService(service.workspace)
    try:
        view = resumed.get_elicitation(session_id)
        assert view["mode"] == "guided"
        assert view["agent_id"] is None
        loaded = resumed._elicitation_store.get(session_id)
        assert loaded.turns
        assert all(getattr(turn, "recorded_by", ABSENT) is None for turn in loaded.turns)
        assert getattr(loaded, "pending_proposed_by", ABSENT) is None
        # The old session continues through the guided path as it did.
        resumed.draft_elicitation(session_id)
        resumed.preview_elicitation_stage(session_id)
        advanced = resumed.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
        assert advanced["current_stage"] == "openness"
    finally:
        resumed.close()


# --- 3. Recording statements --------------------------------------------------------


@pytest.mark.parametrize(
    "question", [None, "What did the researcher say?"], ids=["current-question", "given-question"]
)
@pytest.mark.parametrize("status", ["awaiting_answer", "awaiting_approval"])
def test_statement_is_recorded_as_a_turn_without_a_model_call(
    service: GenesisService, status: str, question: str | None
) -> None:
    session_id = _start_agent(service)
    if status == "awaiting_approval":
        _state_and_propose(service, session_id)
    assert _stored(service, session_id).status == status
    before = _stored(service, session_id).model_dump(mode="json")
    spec_before = _spec_state(service)

    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    service.record_elicitation_statement(
        session_id, "We study trust between neighbours.", recorded_by=AGENT, question=question
    )
    assert AgentScriptedProvider.calls == []

    after = _stored(service, session_id).model_dump(mode="json")
    unchanged = {key: value for key, value in before.items() if key not in {"turns", "updated_at"}}
    assert {key: after[key] for key in unchanged} == unchanged
    assert after["turns"][:-1] == before["turns"]
    turn = after["turns"][-1]
    assert turn["id"] == len(before["turns"]) + 1
    assert turn["stage_id"] == before["current_stage"]
    assert turn["question"] == (question or before["current_question"])
    assert turn["answer"] == "We study trust between neighbours."
    assert turn["response_mode"] == "free_form"
    assert turn["recorded_by"] == AGENT
    view_turn = service.get_elicitation(session_id)["turns"][-1]
    assert view_turn["answer"] == "We study trust between neighbours."
    assert _spec_state(service) == spec_before


# --- 4. Statement refusals ----------------------------------------------------------


def _statement_case(service: GenesisService, case: str) -> tuple[str, str, str, str]:
    """(session_id, statement, recorded_by, expected code) for one refusal."""
    if case == "guided":
        return _start_guided(service), "A statement.", AGENT, "ELICITATION_STATE_CONFLICT"
    if case == "completed":
        return (
            _completed_agent_session(service),
            "A statement.",
            AGENT,
            "ELICITATION_STATE_CONFLICT",
        )
    if case == "cancelled":
        return (
            _cancelled_agent_session(service),
            "A statement.",
            AGENT,
            "ELICITATION_STATE_CONFLICT",
        )
    session_id = _start_agent(service)
    if case == "researcher-records":
        return session_id, "A statement.", RESEARCHER, "VALIDATION_ERROR"
    if case == "stranger-records":
        return session_id, "A statement.", "someone-else", "VALIDATION_ERROR"
    if case == "empty-statement":
        return session_id, "", AGENT, "VALIDATION_ERROR"
    assert case == "blank-statement"
    return session_id, "  \n\t ", AGENT, "VALIDATION_ERROR"


@pytest.mark.parametrize(
    "case",
    [
        "guided",
        "completed",
        "cancelled",
        "researcher-records",
        "stranger-records",
        "empty-statement",
        "blank-statement",
    ],
)
def test_statement_refusal_leaves_the_store_byte_identical(
    service: GenesisService, case: str
) -> None:
    session_id, statement, recorded_by, code = _statement_case(service, case)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{code}"):
        service.record_elicitation_statement(session_id, statement, recorded_by=recorded_by)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


# --- 5. An accepted proposal --------------------------------------------------------


def test_accepted_proposal_is_pending_and_previewed_against_the_pinned_base(
    service: GenesisService,
) -> None:
    session_id = _start_agent(service)
    assumptions = [{"target": "/study/description", "statement": "The setting is a city."}]
    package_hash = service._package_content_hash(service._specification_dir(SPEC_ID))
    proposal, view = _state_and_propose(service, session_id, assumptions=assumptions)

    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(proposal)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT
    assert stored.status == "awaiting_approval"
    assert stored.stages["study-foundation"].status == "awaiting_approval"
    assert stored.stages["study-foundation"].review_mode is True

    preview = view["pending_preview"]
    assert preview is not None
    assert preview["base_package_version"] == 1
    assert preview["package_hash"] == package_hash
    assert preview["evidence"] == _normalized(proposal)["evidence"]
    assert preview["assumptions"] == assumptions
    assert yaml.safe_load(preview["yaml_files"]["study.yaml"])["title"] == "Stage-approval study"
    assert view["status"] == "awaiting_approval"
    assert stored.pending_preview == preview


def test_accepted_proposal_runs_the_intent_check(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    AgentScriptedProvider.findings = [dict(CONTRADICTED)]
    session_id = _start_agent(service)
    AgentScriptedProvider.calls.clear()
    _proposal_sent, view = _state_and_propose(service, session_id)
    intent_requests = [call for call in AgentScriptedProvider.calls if call.system == INTENT_SYSTEM]
    assert len(intent_requests) == 1
    check = view["pending_preview"]["intent_check"]
    assert check["status"] == "ok"
    assert [finding["verdict"] for finding in check["findings"]] == ["contradicted"]


def test_proposal_on_a_stage_marked_needs_review_keeps_the_mark(
    service: GenesisService,
) -> None:
    session_id = _needs_review_theory(service)
    proposal, view = _state_and_propose(service, session_id)
    stored = _stored(service, session_id)
    assert stored.stages["theory"].status == "needs_review"
    # Put in review as a researcher's edit puts it, so approval does not gate on
    # the model-reported decision coverage the agent session never gathered.
    assert stored.stages["theory"].review_mode is True
    assert stored.pending_patch == _normalized(proposal)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT
    assert view["pending_preview"]["base_package_version"] == stored.base_specification_version


# --- 6. Refused proposals -----------------------------------------------------------


def _proposal_case(service: GenesisService, case: str) -> tuple[str, dict[str, Any], str, str]:
    """(session_id, proposal, proposed_by, expected code) for one refusal."""
    if case == "guided":
        session_id = _start_guided(service)
        service.submit_elicitation_message(session_id, "A complete bounded governance study.")
        return session_id, _proposal(service, session_id), AGENT, "ELICITATION_STATE_CONFLICT"
    if case == "completed":
        session_id = _completed_agent_session(service)
        return (
            session_id,
            _proposal(service, session_id, operations=STAGE_PATCHES["experiment-design"]),
            AGENT,
            "ELICITATION_STATE_CONFLICT",
        )
    if case == "cancelled":
        session_id = _cancelled_agent_session(service)
        return (
            session_id,
            _proposal(service, session_id, turns=[]),
            AGENT,
            ("ELICITATION_STATE_CONFLICT"),
        )
    if case == "protected-path":
        session_id = _start_agent(service)
        _drive_to(service, session_id, "experiment-design")
        service.record_elicitation_statement(session_id, "Add a factor.", recorded_by=AGENT)
        operations = [
            {"op": "add", "path": "/protocol/factors/-", "value": {"id": "f1", "levels": ["a"]}}
        ]
        return (
            session_id,
            _proposal(service, session_id, operations=operations),
            AGENT,
            "PATCH_PATH_FORBIDDEN",
        )
    session_id = _start_agent(service)
    service.record_elicitation_statement(session_id, "We study trust.", recorded_by=AGENT)
    good = _proposal(service, session_id)
    if case == "researcher-proposes":
        return session_id, good, RESEARCHER, "VALIDATION_ERROR"
    if case == "stranger-proposes":
        return session_id, good, "someone-else", "VALIDATION_ERROR"
    if case == "no-operations":
        return (
            session_id,
            _proposal(service, session_id, operations=[]),
            AGENT,
            ("VALIDATION_ERROR"),
        )
    if case == "another-stage":
        return (
            session_id,
            _proposal(
                service, session_id, stage_id="openness", operations=STAGE_PATCHES["openness"]
            ),
            AGENT,
            "ASSISTANT_OUTPUT_INVALID",
        )
    if case == "extra-key":
        return (
            session_id,
            {**good, "rationale": "not a patch key"},
            AGENT,
            ("ASSISTANT_OUTPUT_INVALID"),
        )
    if case == "bad-operation":
        bad = dict(good)
        bad["operations"] = [{"op": "move", "path": "/study/title", "value": "x"}]
        bad["evidence"] = [{"target": "/study/title", "source_turns": [1]}]
        return session_id, bad, AGENT, "ASSISTANT_OUTPUT_INVALID"
    if case == "stale-base":
        return session_id, _proposal(service, session_id, base=0), AGENT, "PATCH_BASE_STALE"
    if case == "unowned-path":
        operations = [{"op": "replace", "path": "/theory/theory_family", "value": "exploratory"}]
        return (
            session_id,
            _proposal(service, session_id, operations=operations),
            AGENT,
            "PATCH_PATH_FORBIDDEN",
        )
    if case == "unknown-turn":
        return (
            session_id,
            _proposal(service, session_id, turns=[99]),
            AGENT,
            ("ASSISTANT_EVIDENCE_INVALID"),
        )
    if case == "uncovered-operation":
        uncovered = dict(good)
        uncovered["evidence"] = good["evidence"][:1]
        return session_id, uncovered, AGENT, "ASSISTANT_EVIDENCE_INVALID"
    if case == "stray-evidence":
        stray = dict(good)
        stray["evidence"] = [
            *good["evidence"],
            {"target": "/protocol/factors", "source_turns": [1]},
        ]
        return session_id, stray, AGENT, "ASSISTANT_EVIDENCE_INVALID"
    assert case == "stray-assumption"
    stray = dict(good)
    stray["assumptions"] = [{"target": "/protocol/factors", "statement": "None needed."}]
    return session_id, stray, AGENT, "ASSISTANT_EVIDENCE_INVALID"


@pytest.mark.parametrize(
    "case",
    [
        "guided",
        "completed",
        "cancelled",
        "researcher-proposes",
        "stranger-proposes",
        "no-operations",
        "another-stage",
        "extra-key",
        "bad-operation",
        "stale-base",
        "unowned-path",
        "protected-path",
        "unknown-turn",
        "uncovered-operation",
        "stray-evidence",
        "stray-assumption",
    ],
)
def test_proposal_refusal_leaves_session_and_specification_byte_identical(
    service: GenesisService, case: str
) -> None:
    session_id, proposal, proposed_by, code = _proposal_case(service, case)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{code}"):
        service.propose_elicitation_edit(session_id, proposal, proposed_by=proposed_by)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


# --- 7. The specification is untouched ----------------------------------------------


def test_accepted_proposal_and_preview_change_nothing_in_the_specification(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    session_id = _start_agent(service)
    files_before, version_before, versions_before = _spec_state(service)
    _proposal_sent, view = _state_and_propose(service, session_id)
    assert view["pending_preview"] is not None
    service.preview_elicitation_stage(session_id)
    files_after, version_after, versions_after = _spec_state(service)
    assert files_after == files_before
    assert version_after == version_before == 1
    assert versions_after == versions_before


# --- 8. A later proposal, and who proposed the pending patch ------------------------


def test_later_proposal_replaces_the_pending_one(service: GenesisService) -> None:
    session_id = _start_agent(service)
    first_ops = [
        {"op": "replace", "path": "/study/title", "value": "First title"},
        {"op": "replace", "path": "/study/description", "value": "First description."},
    ]
    second_ops = [
        {"op": "replace", "path": "/study/title", "value": "Second title"},
        {"op": "replace", "path": "/study/description", "value": "Second description."},
    ]
    _state_and_propose(service, session_id, operations=first_ops)
    second = _proposal(service, session_id, operations=second_ops)
    service.propose_elicitation_edit(session_id, second, proposed_by=AGENT)
    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(second)
    assert yaml.safe_load(stored.pending_preview["yaml_files"]["study.yaml"])["title"] == (
        "Second title"
    )
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT


def test_researcher_edit_after_a_proposal_clears_the_proposer(service: GenesisService) -> None:
    session_id = _start_agent(service)
    _state_and_propose(service, session_id)
    assert _proposed_by(service, session_id) == AGENT
    study = _accepted_section(service, "study.yaml")
    study["title"] = "Edited by the researcher"
    service.edit_elicitation_draft(session_id, "study.yaml", yaml.safe_dump(study))
    assert _proposed_by(service, session_id) is None
    stored = _stored(service, session_id)
    assert stored.pending_patch is not None
    assert stored.turns[-1].response_mode == "edited"


def test_model_draft_after_a_proposal_clears_the_proposer(service: GenesisService) -> None:
    session_id = _start_agent(service)
    _state_and_propose(service, session_id)
    assert _proposed_by(service, session_id) == AGENT
    service.draft_elicitation(session_id)
    assert _stored(service, session_id).pending_patch is not None
    assert _proposed_by(service, session_id) is None


def test_reopen_advance_and_approval_clear_the_proposer(service: GenesisService) -> None:
    session_id = _start_agent(service)
    _approve_current_stage(service, session_id)
    # Approval cleared it: the next stage has no pending proposal.
    assert _state(service, session_id) == "openness"
    assert _proposed_by(service, session_id) is None

    # A reopen replaces the pending proposal, and keeps it for its own stage.
    _state_and_propose(service, session_id)
    assert _proposed_by(service, session_id) == AGENT
    service.reopen_elicitation_stage(session_id, "study-foundation")
    assert _state(service, session_id) == "study-foundation"
    assert _proposed_by(service, session_id) is None

    # A proposal on the reopened stage, approved: the advance restores the kept
    # openness draft, which is not the agent's proposal as submitted.
    _state_and_propose(service, session_id)
    assert _proposed_by(service, session_id) == AGENT
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    stored = _stored(service, session_id)
    assert stored.current_stage == "openness"
    assert stored.pending_patch is not None
    assert stored.pending_patch["stage_id"] == "openness"
    assert getattr(stored, "pending_proposed_by", ABSENT) is None


# --- 9. Statements and proposals in turn --------------------------------------------


def test_revised_proposal_cites_a_later_statement(service: GenesisService) -> None:
    session_id = _start_agent(service)
    _first, _view = _state_and_propose(service, session_id)
    service.record_elicitation_statement(
        session_id, "Actually, the title should name the city.", recorded_by=AGENT
    )
    later_turn = int(service.get_elicitation(session_id)["turns"][-1]["id"])
    assert later_turn == 2
    revised_ops = [
        {"op": "replace", "path": "/study/title", "value": "Trust in one city"},
        {"op": "replace", "path": "/study/description", "value": "Revised description."},
    ]
    revised = _proposal(service, session_id, operations=revised_ops, turns=[later_turn])
    view = service.propose_elicitation_edit(session_id, revised, proposed_by=AGENT)
    assert _stored(service, session_id).pending_patch == _normalized(revised)
    assert view["pending_preview"]["evidence"] == [
        {"target": "/study/title", "source_turns": [2]},
        {"target": "/study/description", "source_turns": [2]},
    ]


# --- 10. The agent cannot approve ---------------------------------------------------


@pytest.mark.parametrize(
    "approved_by", [AGENT, "someone-else", ""], ids=["agent", "stranger", "blank"]
)
def test_only_the_session_researcher_can_approve(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, approved_by: str
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    AgentScriptedProvider.findings = [dict(CONTRADICTED)]
    session_id = _start_agent(service)
    _proposal_sent, view = _state_and_propose(service, session_id)
    finding_ids = [finding["id"] for finding in view["pending_preview"]["intent_check"]["findings"]]
    assert finding_ids

    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=r"^STAGE_APPROVAL_REQUIRED"):
        service.approve_elicitation_stage(
            session_id, approved_by=approved_by, acknowledged_findings=finding_ids
        )
    # Refused before any acknowledgement or re-preview was written.
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before

    # The proposal is still pending and the researcher can approve it.
    approved = service.approve_elicitation_stage(
        session_id, approved_by=RESEARCHER, acknowledged_findings=finding_ids
    )
    assert approved["current_stage"] == "openness"
    assert service.get_specification(SPEC_ID)["elicitation_approvals"][-1]["approved_by"] == (
        RESEARCHER
    )


# --- 11. The researcher approves ----------------------------------------------------


def test_researcher_approval_writes_the_preview_and_records_the_proposer(
    service: GenesisService,
) -> None:
    session_id = _start_agent(service)
    assumptions = [{"target": "/study/description", "statement": "The setting is a city."}]
    proposal, view = _state_and_propose(service, session_id, assumptions=assumptions)
    previewed = view["pending_preview"]["yaml_files"]

    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["study-foundation"]["status"] == "approved"
    metadata = service.get_specification(SPEC_ID)
    assert metadata["version"] == 2
    assert _accepted_section(service, "study.yaml") == yaml.safe_load(previewed["study.yaml"])
    record = metadata["elicitation_approvals"][-1]
    assert record["stage"] == "study-foundation"
    assert record["approved_by"] == RESEARCHER
    assert record["proposed_by"] == AGENT
    assert record["evidence"] == _normalized(proposal)["evidence"]
    assert record["assumptions"] == assumptions
    assert session_id in metadata["provenance"]["sessions"]
    assert approved["turns"][0]["answer"] == "The researcher's account of study-foundation."
    assert _stored(service, session_id).turns[0].recorded_by == AGENT


def test_agent_session_that_creates_the_specification_records_elicitation_origin(
    service: GenesisService,
) -> None:
    session_id = _start_agent(service, specification_id="new-agent-study")
    _approve_current_stage(service, session_id)
    metadata = service.get_specification("new-agent-study")
    assert metadata["provenance"]["origin"] == "elicitation"
    assert session_id in metadata["provenance"]["sessions"]
    assert metadata["elicitation_approvals"][-1]["proposed_by"] == AGENT


def test_researcher_edit_over_a_proposal_is_approved_without_agent_keys(
    service: GenesisService,
) -> None:
    session_id = _start_agent(service)
    _state_and_propose(service, session_id)
    study = _accepted_section(service, "study.yaml")
    study["title"] = "Edited by the researcher"
    service.edit_elicitation_draft(session_id, "study.yaml", yaml.safe_dump(study))
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    record = service.get_specification(SPEC_ID)["elicitation_approvals"][-1]
    assert record["approved_by"] == RESEARCHER
    assert not any(key in record for key in AGENT_RECORD_KEYS)
    modes = [turn["response_mode"] for turn in approved["turns"]]
    assert modes == ["free_form", "edited"]
    stored_turns = _stored(service, session_id).turns
    assert stored_turns[0].recorded_by == AGENT


def test_guided_approval_record_has_no_agent_keys(service: GenesisService) -> None:
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    record = service.get_specification(SPEC_ID)["elicitation_approvals"][-1]
    assert record["approved_by"] == RESEARCHER
    assert not any(key in record for key in AGENT_RECORD_KEYS)


# --- 12. The pinned base ------------------------------------------------------------


@pytest.mark.parametrize("change", ["update-specification", "file-rewritten"])
def test_approval_refuses_after_the_specification_changed(
    service: GenesisService, change: str
) -> None:
    session_id = _start_agent(service)
    proposal, _view = _state_and_propose(service, session_id)
    if change == "update-specification":
        form = service.get_specification(SPEC_ID)["form"]
        form["prompts"] = {"outside": "A change made outside the session."}
        service.update_specification(SPEC_ID, form, 1)
    else:
        path = service._specification_dir(SPEC_ID) / "study.yaml"
        study = yaml.safe_load(path.read_text())
        study["description"] = "Rewritten on disk."
        path.write_text(yaml.safe_dump(study, sort_keys=False))
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=r"^PATCH_BASE_STALE"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _spec_state(service) == spec_before
    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(proposal)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT


# --- 13. Approval re-checks the proposal --------------------------------------------


def test_approval_refuses_a_candidate_the_preview_refuses(service: GenesisService) -> None:
    session_id = _start_agent(service)
    _drive_to(service, session_id, "experiment-design")
    operations = [{"op": "replace", "path": "/protocol/time_model/end", "value": "never"}]
    proposal, view = _state_and_propose(service, session_id, operations=operations)
    assert view["pending_preview"]["validation"]["errors"]
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=r"^SPECIFICATION_INVALID"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _spec_state(service) == spec_before
    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(proposal)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT


# --- 14. What a failure leaves ------------------------------------------------------


def test_unacknowledged_intent_finding_leaves_the_proposal_pending(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    AgentScriptedProvider.findings = [dict(CONTRADICTED)]
    session_id = _start_agent(service)
    proposal, _view = _state_and_propose(service, session_id)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=r"^INTENT_UNACKNOWLEDGED"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _spec_state(service) == spec_before
    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(proposal)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT


# --- 15. Failure and restart --------------------------------------------------------


def _fail_preview_once(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    original = service._patch_preview.preview
    raised: list[int] = []

    def failing(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if not raised:
            raised.append(1)
            raise RuntimeError("INJECTED: the preview failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(service._patch_preview, "preview", failing)
    return raised


def test_preview_failure_keeps_the_proposal_without_a_preview(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _start_agent(service)
    service.record_elicitation_statement(session_id, "We study trust.", recorded_by=AGENT)
    proposal = _proposal(service, session_id)
    spec_before = _spec_state(service)
    raised = _fail_preview_once(service, monkeypatch)
    with pytest.raises(RuntimeError, match="INJECTED"):
        service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    assert raised == [1]
    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(proposal)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT
    assert stored.pending_preview is None
    assert stored.status == "awaiting_approval"
    assert stored.stages["study-foundation"].status == "awaiting_approval"
    assert stored.stages["study-foundation"].review_mode is True
    assert _spec_state(service) == spec_before

    # A new service on the same workspace loads the same proposal, unpreviewed.
    resumed = GenesisService(service.workspace)
    try:
        loaded = resumed._elicitation_store.get(session_id)
        assert loaded.pending_patch == _normalized(proposal)
        assert getattr(loaded, "pending_proposed_by", ABSENT) == AGENT
        assert loaded.pending_preview is None
        with pytest.raises(ValueError, match=r"^STAGE_INCOMPLETE"):
            resumed.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
        assert _spec_state(resumed) == spec_before
        resumed.preview_elicitation_stage(session_id)
        approved = resumed.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
        assert approved["current_stage"] == "openness"
        record = resumed.get_specification(SPEC_ID)["elicitation_approvals"][-1]
        assert record["approved_by"] == RESEARCHER
        assert record["proposed_by"] == AGENT
    finally:
        resumed.close()


def test_restart_on_a_needs_review_stage_approves_by_re_previewing(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _needs_review_theory(service)
    service.record_elicitation_statement(session_id, "Keep it exploratory.", recorded_by=AGENT)
    operations = [{"op": "replace", "path": "/theory/theory_family", "value": "exploratory"}]
    proposal = _proposal(service, session_id, operations=operations)
    _fail_preview_once(service, monkeypatch)
    with pytest.raises(RuntimeError, match="INJECTED"):
        service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    spec_before = _spec_state(service)

    resumed = GenesisService(service.workspace)
    try:
        loaded = resumed._elicitation_store.get(session_id)
        assert loaded.stages["theory"].status == "needs_review"
        assert loaded.pending_patch == _normalized(proposal)
        assert getattr(loaded, "pending_proposed_by", ABSENT) == AGENT
        assert loaded.pending_preview is None
        assert _spec_state(resumed) == spec_before

        previews: list[dict[str, Any]] = []
        original = resumed._patch_preview.preview

        def recording(*args: Any, **kwargs: Any) -> dict[str, Any]:
            result = original(*args, **kwargs)
            previews.append(result)
            return result

        monkeypatch.setattr(resumed._patch_preview, "preview", recording)
        approved = resumed.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
        assert previews, "approval wrote without previewing the proposal"
        assert approved["stages"]["theory"]["status"] == "approved"
        written = yaml.safe_load(resumed.get_specification(SPEC_ID)["files"]["theory.yaml"])
        assert written == yaml.safe_load(previews[-1]["yaml_files"]["theory.yaml"])
        record = resumed.get_specification(SPEC_ID)["elicitation_approvals"][-1]
        assert record["stage"] == "theory"
        assert record["proposed_by"] == AGENT
    finally:
        resumed.close()


def test_exception_inside_the_approval_transaction_rolls_back_and_retries(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _start_agent(service)
    assumptions = [{"target": "/study/description", "statement": "The setting is a city."}]
    proposal, _view = _state_and_propose(service, session_id, assumptions=assumptions)
    spec_before = _spec_state(service)
    original = service._record_stage_approval
    raised: list[int] = []

    def failing(*args: Any, **kwargs: Any) -> None:
        if not raised:
            raised.append(1)
            raise RuntimeError("INJECTED: the approval record failed")
        original(*args, **kwargs)

    monkeypatch.setattr(service, "_record_stage_approval", failing)
    with pytest.raises(RuntimeError, match="INJECTED"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert raised == [1]
    assert _spec_state(service) == spec_before
    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(proposal)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT

    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["current_stage"] == "openness"
    metadata = service.get_specification(SPEC_ID)
    assert metadata["version"] == 2
    assert len(service.persistence.list_package_versions(SPEC_ID)) == len(spec_before[2]) + 1
    record = metadata["elicitation_approvals"][-1]
    assert record["approved_by"] == RESEARCHER
    assert record["proposed_by"] == AGENT
    assert record["evidence"] == _normalized(proposal)["evidence"]
    assert record["assumptions"] == assumptions


# --- 16. Concurrent arrival ---------------------------------------------------------


def test_a_later_proposal_survives_the_first_ones_stale_preview(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    session_id = _start_agent(service)
    service.record_elicitation_statement(session_id, "We study trust.", recorded_by=AGENT)
    first = _proposal(
        service,
        session_id,
        operations=[
            {"op": "replace", "path": "/study/title", "value": "First title"},
            {"op": "replace", "path": "/study/description", "value": "First description."},
        ],
    )
    second = _proposal(
        service,
        session_id,
        operations=[
            {"op": "replace", "path": "/study/title", "value": "Second title"},
            {"op": "replace", "path": "/study/description", "value": "Second description."},
        ],
    )
    second_outcome: list[Any] = []

    def submit_second() -> None:
        try:
            second_outcome.append(
                service.propose_elicitation_edit(session_id, second, proposed_by=AGENT)
            )
        except Exception as exc:  # recorded: the intent check swallows errors
            second_outcome.append(exc)

    AgentScriptedProvider.on_intent = submit_second
    with pytest.raises(ValueError, match=r"^ELICITATION_STATE_CONFLICT"):
        service.propose_elicitation_edit(session_id, first, proposed_by=AGENT)
    assert len(second_outcome) == 1
    assert isinstance(second_outcome[0], dict), second_outcome[0]

    stored = _stored(service, session_id)
    assert stored.pending_patch == _normalized(second)
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT
    if stored.pending_preview is not None:
        title = yaml.safe_load(stored.pending_preview["yaml_files"]["study.yaml"])["title"]
        assert title == "Second title"


# --- 17. The architecture page ------------------------------------------------------


def test_architecture_page_describes_agent_mode_sessions() -> None:
    page = read_private(Path(__file__).resolve().parents[1] / "docs" / "GENESIS_Architecture.md")
    start = page.index("### 5.1 Specification lifecycle (two paths, one record)")
    rest = page[start + 1 :]
    end = rest.find("\n### ")
    section = (rest if end < 0 else rest[:end]).lower()
    assert "agent" in section
    assert "agent_id" in section or "agent id" in section
    assert "record_elicitation_statement" in section or "statement" in section
    assert "turn" in section
    assert "model call" in section
    assert "propose_elicitation_edit" in section or "proposal" in section
    assert "pinned base" in section
    assert "proposed_by" in section
    assert "evidence" in section
    assert "assumptions" in section
    assert "researcher" in section
