"""Issue #447: a declaration fault is refused at the stage that can fix it.

Finding BH of the 2026-12-19 recheck: the openness preview listed a bound
declaration with no ``evidence_refs`` only in ``compile_errors``, and a declared
read the binding process's context policy does not admit was listed only in the
domain preview's ``compile_errors``; neither refused anything until experiment
design. Here:

- at openness, ``DECLARATION_UNSTATED`` (no ``evidence_refs``, ``assumption`` or
  ``rationale``) is in the preview's ``validation.errors`` and refuses the
  approval (criteria 1 to 4);
- at domain, a context-policy ``DECLARATION_READ_UNDECLARED`` is in the preview's
  ``validation.errors`` and refuses the approval, in agent mode and in guided
  mode after an agent-mode openness (criteria 5, 6 and 6a);
- an unchanged re-approval of a marked openness or domain stage is refused for
  the same faults (criterion 7);
- the final stage and ``compile_study`` refuse exactly as before (criterion 8);
- the README and the architecture page say so (criterion 11).

Every session is driven offline through the service's entry points the Issue
names: ``start_elicitation``, ``record_elicitation_statement``,
``propose_elicitation_edit``, ``preview_elicitation_stage``,
``approve_elicitation_stage``, ``reopen_elicitation_stage``,
``change_elicitation_mode``, ``submit_elicitation_message``,
``draft_elicitation`` (the scripted stage provider) and
``edit_elicitation_draft``. The intent check is off and the compiler is real.
Agent-only paths forbid every provider call.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_code_proposals_previewed import RULES, RULES_REVISED, _code, _declaration
from tests.test_agent_edits_through_session import (
    AGENT,
    RESEARCHER,
    STAGE_ORDER,
    AgentScriptedProvider,
    _proposal,
    _start_agent,
    _stored,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_elicitation_approval import STAGE_PATCHES
from tests.test_elicitation_evidence_checked_before_approval import (
    BIND,
    imported,  # noqa: F401  (the imported-origin workspace fixture)
)
from tests.test_elicitation_evidence_checked_before_approval import (
    STUDY as IMPORTED_STUDY,
)

REPO = Path(__file__).resolve().parent.parent
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"
README = REPO / "README.md"

UNSTATED = "DECLARATION_UNSTATED"
READ = "DECLARATION_READ_UNDECLARED"
PARAMETER = "DECLARATION_PARAMETER_UNDECLARED"
WRITE = "DECLARATION_WRITE_UNDECLARED"
INVALID = "SPECIFICATION_INVALID"
NO_COMPILE = "SPECIFICATION_INVALID: the package does not compile:"
FINAL = STAGE_ORDER[-1]

# A specification the session creates, so its record's origin is "elicitation".
STUDY = "faults-study"
DECLARATION = "score-rule"
PROCESS = "proc-score"
POLICY = "score-view"
STATE = "ticks"
OTHER_STATE = "counter"
ARTIFACT = "article"
_OMIT = object()


# --- the package the sessions build -------------------------------------------------


def _entry(declaration_id: str = DECLARATION, function: str = "score", **fields: Any) -> dict:
    """``_declaration`` with ``fields`` set; a field given ``_OMIT`` is removed."""
    entry = _declaration(declaration_id, "rules", function)
    for key, value in fields.items():
        if value is _OMIT:
            entry.pop(key, None)
        else:
            entry[key] = copy.deepcopy(value)
    return entry


def _declarations(*entries: dict[str, Any], study: str = STUDY) -> str:
    return yaml.safe_dump(
        {"schema_version": "1.0", "study_id": study, "functions": list(entries)},
        sort_keys=False,
    )


def _process(
    process_id: str = PROCESS, function: str = "score", policy: str = POLICY, **extra: Any
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": process_id,
        "executor": {
            "mode": "computational",
            "parameters": {"entry_point": f"package:rules:{function}"},
        },
        "context_policy": policy,
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
    }
    process.update(copy.deepcopy(extra))
    return process


def _openness(
    *entries: dict[str, Any],
    processes: list[dict[str, Any]] | None = None,
    rules: str = RULES,
) -> list[dict[str, Any]]:
    """Bind ``proc-score`` (or ``processes``) and add ``rules.py`` and the declarations."""
    return [
        {"op": "replace", "path": "/openness/processes", "value": processes or [_process()]},
        _code("add", "rules.py", rules),
        _code("add", "declarations.yaml", _declarations(*(entries or (_entry(),)))),
    ]


def _state_reader(**fields: Any) -> list[dict[str, Any]]:
    """``score-rule``, with valid refs, reading ``reads.states: [ticks]``."""
    return _openness(_entry(reads={"states": [STATE]}, **fields))


def _artifact_reader() -> list[dict[str, Any]]:
    """``proc-score`` takes the artifact ``article`` that ``proc-compose`` produces;
    ``score-rule`` reads it under ``reads.artifacts``."""
    return _openness(
        _entry(reads={"artifacts": [ARTIFACT]}),
        _entry("compose-rule", "other"),
        processes=[
            _process(inputs=[ARTIFACT]),
            _process(
                "proc-compose",
                "other",
                "public",
                outputs=[{"artifact_type": ARTIFACT, "schema_ref": "article-schema"}],
            ),
        ],
        rules=RULES_REVISED,
    )


def _domain_value(allow: list[str]) -> dict[str, Any]:
    """The domain's states, artifact and the policy ``proc-score`` names."""
    return {
        "actors": [{"id": "member"}],
        "states": [
            {"id": STATE, "value_type": "integer", "initial": 0},
            {"id": OTHER_STATE, "value_type": "integer", "initial": 0},
        ],
        "artifacts": [{"id": ARTIFACT}],
        "visibility": [{"id": POLICY, "allow": list(allow)}],
    }


def _domain(allow: list[str]) -> list[dict[str, Any]]:
    return [
        {"op": "replace", "path": f"/domain/{key}", "value": value}
        for key, value in _domain_value(allow).items()
    ]


# Neither spelling of ``ticks`` nor the ``state`` root; ``counter`` is a declared
# state, so the allow entry itself resolves.
REFUSING = [OTHER_STATE]
ADMITTING = {"bare": [STATE], "namespaced": [f"state.{STATE}"]}


# --- session helpers ------------------------------------------------------------------


def _spec_dir(service: GenesisService) -> Path:  # noqa: F811
    return service._specification_dir(STUDY)


def _hash(service: GenesisService) -> str:  # noqa: F811
    return str(service._package_content_hash(_spec_dir(service)))


def _version(service: GenesisService) -> int:  # noqa: F811
    return int(service.get_specification(STUDY)["version"])


def _validation(view: dict[str, Any]) -> dict[str, Any]:
    preview = view.get("pending_preview") or view
    return dict(preview["validation"])


def _errors(view: dict[str, Any]) -> list[dict[str, Any]]:
    return list(_validation(view).get("errors") or [])


def _compile_errors(view: dict[str, Any]) -> list[dict[str, Any]]:
    return list(_validation(view).get("compile_errors") or [])


def _naming(errors: list[dict[str, Any]], code: str, *words: str) -> list[dict[str, Any]]:
    return [
        error
        for error in errors
        if error.get("code") == code
        and all(word in str(error.get("message", "")) for word in words)
    ]


def _with_code(errors: list[dict[str, Any]], *codes: str) -> list[dict[str, Any]]:
    return [error for error in errors if error.get("code") in codes]


def _propose(
    service: GenesisService,  # noqa: F811
    session_id: str,
    operations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Record a turn, propose ``operations`` for the current stage and preview it."""
    stage = service.get_elicitation(session_id)["current_stage"]
    service.record_elicitation_statement(
        session_id, f"The researcher's account of {stage}.", recorded_by=AGENT
    )
    proposal = _proposal(service, session_id, operations=copy.deepcopy(operations))
    service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    return service.preview_elicitation_stage(session_id)


def _approve(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    return service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)


def _refused(service: GenesisService, session_id: str) -> str:  # noqa: F811
    """The approval's refusal message; fails when the approval succeeds."""
    with pytest.raises(ValueError) as refused:
        _approve(service, session_id)
    return str(refused.value)


def _agent_through(
    service: GenesisService,  # noqa: F811
    last: str,
    openness: list[dict[str, Any]],
    domain: list[str] | None = None,
) -> str:
    """An agent session, every stage before ``last`` proposed, previewed and approved."""
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    session_id = _start_agent(service, STUDY)
    for stage in STAGE_ORDER[: STAGE_ORDER.index(last)]:
        if stage == "openness":
            operations = openness
        elif stage == "domain":
            operations = _domain(domain if domain is not None else ADMITTING["bare"])
        else:
            operations = list(STAGE_PATCHES[stage])
        _propose(service, session_id, operations)
        _approve(service, session_id)
    assert service.get_elicitation(session_id)["current_stage"] == last
    return session_id


def _assert_not_approved(
    service: GenesisService,  # noqa: F811
    session_id: str,
    stage: str,
    version: int,
    content_hash: str,
) -> None:
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == stage
    assert view["stages"][stage]["status"] != "approved"
    assert _version(service) == version
    assert _hash(service) == content_hash


# === Openness: criteria 1 to 4 ===========================================================

MISSING_REFS = {"absent": _OMIT, "empty-list": [], "empty-string": [""], "blank": ["  "]}


@pytest.mark.parametrize("refs", list(MISSING_REFS.values()), ids=list(MISSING_REFS))
def test_openness_refuses_a_bound_declaration_without_refs(
    service: GenesisService,  # noqa: F811
    refs: Any,
) -> None:
    """Criterion 1."""
    session_id = _agent_through(service, "openness", [])
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, _openness(_entry(evidence_refs=refs)))

    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert DECLARATION in message and "evidence_refs" in message, message

    errors = _errors(view)
    assert len(_naming(errors, UNSTATED, DECLARATION, "evidence_refs")) == 1, errors
    _assert_not_approved(service, session_id, "openness", version, content_hash)
    assert AgentScriptedProvider.calls == []


@pytest.mark.parametrize("value", [_OMIT, "  "], ids=["absent", "blank"])
@pytest.mark.parametrize("field", ["assumption", "rationale"])
def test_openness_refuses_a_bound_declaration_without_a_statement(
    service: GenesisService,  # noqa: F811
    field: str,
    value: Any,
) -> None:
    """Criterion 2: a missing ``assumption`` or ``rationale``, refs present."""
    session_id = _agent_through(service, "openness", [])
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, _openness(_entry(**{field: value})))

    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert DECLARATION in message and field in message, message

    errors = _errors(view)
    assert len(_naming(errors, UNSTATED, DECLARATION, field)) == 1, errors
    _assert_not_approved(service, session_id, "openness", version, content_hash)
    assert AgentScriptedProvider.calls == []


def test_openness_with_refs_previews_clean_and_is_approved(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3: non-blank refs, no declaration entry in ``validation.errors``."""
    session_id = _agent_through(service, "openness", [])
    view = _propose(service, session_id, _openness(_entry(evidence_refs=["turn-2"])))
    assert _with_code(_errors(view), UNSTATED, READ, PARAMETER, WRITE) == [], _errors(view)
    approved = _approve(service, session_id)
    assert approved["stages"]["openness"]["status"] == "approved"
    assert AgentScriptedProvider.calls == []


ADMISSION_FAULTS = {
    # A read of a state the domain does not (yet) declare.
    "read-undeclared-state": (_entry(reads={"states": [STATE]}), READ),
    # A parameter the package does not declare.
    "parameter-undeclared": (
        _entry(parameters=[{"name": "context.data.ticks", "type": "any"}]),
        PARAMETER,
    ),
    # A write of a state the process's state_effects do not name.
    "write-undeclared-state": (_entry(writes={"states": [STATE]}), WRITE),
}


def _write_stored_domain(service: GenesisService, allow: list[str]) -> None:  # noqa: F811
    """Give the stored package a domain declaring ``ticks`` and a policy refusing it."""
    path = _spec_dir(service) / "domain.yaml"
    domain = yaml.safe_load(path.read_text())
    domain.update(_domain_value(allow))
    path.write_text(yaml.safe_dump(domain, sort_keys=False))


@pytest.mark.parametrize("domain", ["default", "declared"])
@pytest.mark.parametrize(
    ("entry", "code"), list(ADMISSION_FAULTS.values()), ids=list(ADMISSION_FAULTS)
)
def test_openness_is_not_refused_for_an_admission_fault(
    service: GenesisService,  # noqa: F811
    entry: dict[str, Any],
    code: str,
    domain: str,
) -> None:
    """Criterion 3: openness defers read, parameter and write admission, whether the
    domain declares nothing yet or already declares the state under a policy that
    does not admit it."""
    session_id = _agent_through(service, "openness", [])
    if domain == "declared":
        _write_stored_domain(service, REFUSING)
    view = _propose(service, session_id, _openness(entry))
    assert _with_code(_compile_errors(view), code), _compile_errors(view)
    assert _with_code(_errors(view), UNSTATED, READ, PARAMETER, WRITE) == [], _errors(view)
    approved = _approve(service, session_id)
    assert approved["stages"]["openness"]["status"] == "approved"


def test_an_imported_declaration_without_refs_is_not_refused_at_any_stage(
    imported: GenesisService,  # noqa: F811
) -> None:
    """Criterion 4: an imported-origin specification needs no ``evidence_refs``."""
    AgentScriptedProvider.forbid = True
    session_id = _start_agent(imported, IMPORTED_STUDY)
    for stage in STAGE_ORDER:
        imported.record_elicitation_statement(
            session_id, f"The researcher's account of {stage}.", recorded_by=AGENT
        )
        operations = [BIND] if stage == "openness" else list(STAGE_PATCHES[stage])
        proposal = _proposal(imported, session_id, operations=copy.deepcopy(operations))
        imported.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
        view = imported.preview_elicitation_stage(session_id)
        assert _with_code(_errors(view), UNSTATED) == [], (stage, _errors(view))
        imported.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert imported.get_elicitation(session_id)["status"] == "completed"
    assert imported.get_specification(IMPORTED_STUDY)["provenance"]["origin"] == "imported"


# === Domain: criteria 5, 6 and 6a =========================================================


def test_domain_refuses_a_state_read_its_policy_does_not_admit(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 5: the policy allows neither ``ticks``, ``state.ticks`` nor ``state``."""
    session_id = _agent_through(service, "domain", _state_reader())
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, _domain(REFUSING))

    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    for word in (DECLARATION, STATE, PROCESS):
        assert word in message, message

    found = _naming(_errors(view), READ, DECLARATION, f"'{STATE}'", PROCESS)
    assert len(found) == 1, _errors(view)
    assert "context policy" in found[0]["message"]
    _assert_not_approved(service, session_id, "domain", version, content_hash)
    assert AgentScriptedProvider.calls == []


@pytest.mark.parametrize("allow", list(ADMITTING.values()), ids=list(ADMITTING))
def test_domain_approves_a_state_read_its_policy_admits(
    service: GenesisService,  # noqa: F811
    allow: list[str],
) -> None:
    """Criterion 5: refused first, then a revised proposal allowing ``ticks`` (either
    spelling) previews clean and is approved."""
    session_id = _agent_through(service, "domain", _state_reader())
    _propose(service, session_id, _domain(REFUSING))
    assert _refused(service, session_id).startswith(INVALID)

    view = _propose(service, session_id, _domain(allow))
    assert _with_code(_errors(view), READ) == [], _errors(view)
    approved = _approve(service, session_id)
    assert approved["stages"]["domain"]["status"] == "approved"


def test_domain_refuses_an_artifact_read_its_policy_has_no_inputs_for(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6: ``reads.artifacts`` and a policy with no ``inputs`` entry."""
    session_id = _agent_through(service, "domain", _artifact_reader())
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, _domain([STATE]))

    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    for word in (DECLARATION, ARTIFACT, PROCESS):
        assert word in message, message

    found = _naming(_errors(view), READ, DECLARATION, f"'{ARTIFACT}'", PROCESS)
    assert len(found) == 1, _errors(view)
    assert "does not allow inputs" in found[0]["message"]
    _assert_not_approved(service, session_id, "domain", version, content_hash)

    view = _propose(service, session_id, _domain([STATE, "inputs"]))
    assert _with_code(_errors(view), READ) == [], _errors(view)
    assert _approve(service, session_id)["stages"]["domain"]["status"] == "approved"
    assert AgentScriptedProvider.calls == []


# --- 6a. Agent openness, then guided ------------------------------------------------------


def _guided_draft(service: GenesisService, session_id: str) -> None:  # noqa: F811
    """Answer and draft the current stage through the scripted stage provider."""
    AgentScriptedProvider.forbid = False
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.draft_elicitation(session_id)


def _guided_domain_edit(
    service: GenesisService,  # noqa: F811
    session_id: str,
    allow: list[str],
) -> dict[str, Any]:
    """Edit the guided domain draft's ``domain.yaml`` and preview it."""
    domain = yaml.safe_load((_spec_dir(service) / "domain.yaml").read_text())
    domain.update(_domain_value(allow))
    service.edit_elicitation_draft(session_id, "domain.yaml", yaml.safe_dump(domain))
    return service.preview_elicitation_stage(session_id)


def _mixed_through_theory(service: GenesisService) -> str:  # noqa: F811
    """Agent-mode foundation and openness (valid refs, ``reads.states: [ticks]``),
    then guided mode, theory approved from a guided draft; the session is at domain."""
    session_id = _agent_through(service, "theory", _state_reader())
    AgentScriptedProvider.forbid = True
    changed = service.change_elicitation_mode(session_id, "guided", requested_by=RESEARCHER)
    assert changed["mode"] == "guided"
    _guided_draft(service, session_id)
    service.preview_elicitation_stage(session_id)
    _approve(service, session_id)
    view = service.get_elicitation(session_id)
    assert view["mode"] == "guided" and view["current_stage"] == "domain"
    return session_id


def test_guided_domain_refuses_the_read_after_an_agent_openness(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6a: the recheck's flow."""
    session_id = _mixed_through_theory(service)
    _guided_draft(service, session_id)
    version, content_hash = _version(service), _hash(service)
    view = _guided_domain_edit(service, session_id, REFUSING)

    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    for word in (DECLARATION, STATE, PROCESS):
        assert word in message, message
    assert len(_naming(_errors(view), READ, DECLARATION, f"'{STATE}'", PROCESS)) == 1, _errors(view)
    _assert_not_approved(service, session_id, "domain", version, content_hash)

    view = _guided_domain_edit(service, session_id, ADMITTING["bare"])
    assert _with_code(_errors(view), READ) == [], _errors(view)
    assert _approve(service, session_id)["stages"]["domain"]["status"] == "approved"


# === Re-approval: criterion 7 ==============================================================


def _completed_agent(service: GenesisService) -> str:  # noqa: F811
    """A valid agent session (refs present, the read admitted), completed."""
    session_id = _agent_through(service, FINAL, _state_reader())
    _propose(service, session_id, list(STAGE_PATCHES[FINAL]))
    _approve(service, session_id)
    assert service.get_elicitation(session_id)["status"] == "completed"
    return session_id


def _completed_mixed(service: GenesisService) -> str:  # noqa: F811
    """Criterion 6a's session, domain admitted, experiment design guided, completed."""
    session_id = _mixed_through_theory(service)
    _guided_draft(service, session_id)
    _guided_domain_edit(service, session_id, ADMITTING["bare"])
    _approve(service, session_id)
    _guided_draft(service, session_id)
    service.preview_elicitation_stage(session_id)
    _approve(service, session_id)
    assert service.get_elicitation(session_id)["status"] == "completed"
    return session_id


def _reopened(
    service: GenesisService,  # noqa: F811
    session_id: str,
    stage: str,
    start: str = STAGE_ORDER[0],
) -> None:
    """Bring ``stage`` to ``needs_review`` with no pending patch.

    A reopened stage keeps its accepted sections as its pending draft; the stages
    after it are marked for review with none. So ``start`` is reopened and
    re-approved, and every stage after it and before ``stage`` is re-approved
    unchanged. A guided session reopens ``theory``, since the guided path refuses
    the study code an openness re-approval would carry.
    """
    service.reopen_elicitation_stage(session_id, start)
    service.preview_elicitation_stage(session_id)
    _approve(service, session_id)
    for earlier in STAGE_ORDER[STAGE_ORDER.index(start) + 1 : STAGE_ORDER.index(stage)]:
        assert service.get_elicitation(session_id)["current_stage"] == earlier
        assert _stored(service, session_id).pending_patch is None, earlier
        _approve(service, session_id)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == stage
    assert view["stages"][stage]["status"] == "needs_review"
    assert _stored(service, session_id).pending_patch is None


def _write_stored_declarations(service: GenesisService, **fields: Any) -> None:  # noqa: F811
    (_spec_dir(service) / "code" / "declarations.yaml").write_text(
        _declarations(_entry(reads={"states": [STATE]}, **fields))
    )


def test_an_unchanged_openness_reapproval_is_refused_without_refs(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 7, openness."""
    session_id = _completed_agent(service)
    _reopened(service, session_id, "openness")
    _write_stored_declarations(service, evidence_refs=_OMIT)
    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert DECLARATION in message and "evidence_refs" in message, message
    assert service.get_elicitation(session_id)["stages"]["openness"]["status"] == "needs_review"
    assert AgentScriptedProvider.calls == []


def test_an_unchanged_openness_reapproval_with_refs_is_approved(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 7, openness, the control."""
    session_id = _completed_agent(service)
    _reopened(service, session_id, "openness")
    approved = _approve(service, session_id)
    assert approved["stages"]["openness"]["status"] == "approved"


@pytest.mark.parametrize("session", ["agent", "guided-after-agent"])
def test_an_unchanged_domain_reapproval_is_refused_for_an_unadmitted_read(
    service: GenesisService,  # noqa: F811
    session: str,
) -> None:
    """Criterion 7, domain, in agent mode and in guided mode after an agent openness."""
    if session == "agent":
        session_id = _completed_agent(service)
        _reopened(service, session_id, "domain")
    else:
        session_id = _completed_mixed(service)
        _reopened(service, session_id, "domain", start="theory")
        assert service.get_elicitation(session_id)["mode"] == "guided"
    _write_stored_domain(service, REFUSING)
    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    for word in (DECLARATION, STATE, PROCESS):
        assert word in message, message
    assert service.get_elicitation(session_id)["stages"]["domain"]["status"] == "needs_review"


@pytest.mark.parametrize("session", ["agent", "guided-after-agent"])
def test_an_unchanged_domain_reapproval_of_an_admitted_read_is_approved(
    service: GenesisService,  # noqa: F811
    session: str,
) -> None:
    """Criterion 7, domain, the control."""
    if session == "agent":
        session_id = _completed_agent(service)
        _reopened(service, session_id, "domain")
    else:
        session_id = _completed_mixed(service)
        _reopened(service, session_id, "domain", start="theory")
        assert service.get_elicitation(session_id)["mode"] == "guided"
    approved = _approve(service, session_id)
    assert approved["stages"]["domain"]["status"] == "approved"


# === What stays: criterion 8 ===============================================================

STORED_FAULTS = {"no-refs": "evidence_refs", "unadmitted-read": STATE}


def _write_fault(service: GenesisService, fault: str) -> None:  # noqa: F811
    if fault == "no-refs":
        _write_stored_declarations(service, evidence_refs=_OMIT)
    else:
        _write_stored_domain(service, REFUSING)


def _issue_messages(service: GenesisService, name: str) -> list[str]:  # noqa: F811
    with pytest.raises(ValueError) as caught:
        service.compile_study(None, f"builds/{name}", specification_id=STUDY)
    issues = getattr(caught.value, "issues", None)
    assert issues is not None, str(caught.value)
    return [
        str(issue.get("message", "") if isinstance(issue, dict) else getattr(issue, "message", ""))
        for issue in issues
    ]


@pytest.mark.parametrize("fault", list(STORED_FAULTS))
def test_experiment_design_still_refuses_a_stored_fault(
    service: GenesisService,  # noqa: F811
    fault: str,
) -> None:
    """Criterion 8: the fault is in the experiment-design preview's ``compile_errors``,
    and its approval is refused as the package not compiling."""
    session_id = _agent_through(service, FINAL, _state_reader())
    _write_fault(service, fault)
    view = _propose(service, session_id, list(STAGE_PATCHES[FINAL]))
    word = STORED_FAULTS[fault]
    assert _naming(_compile_errors(view), UNSTATED if fault == "no-refs" else READ, word)
    message = _refused(service, session_id)
    assert message.startswith(NO_COMPILE), message
    assert DECLARATION in message and word in message, message
    assert service.get_elicitation(session_id)["status"] != "completed"


@pytest.mark.parametrize("fault", list(STORED_FAULTS))
def test_the_final_reapproval_and_compile_study_still_refuse_a_stored_fault(
    service: GenesisService,  # noqa: F811
    fault: str,
) -> None:
    """Criterion 8: the unchanged final re-approval and ``compile_study``."""
    session_id = _completed_agent(service)
    _write_fault(service, fault)
    word = STORED_FAULTS[fault]
    assert any(
        DECLARATION in message and word in message for message in _issue_messages(service, fault)
    )
    # Reach the final stage with a valid package: after Issue #447 the unchanged
    # re-approval of openness or domain refuses a fault that stage owns, so the
    # fault is written once the final stage is in hand (as
    # test_the_reapproval_of_a_declaration_without_refs_is_refused does).
    if fault == "no-refs":
        _write_stored_declarations(service)
    else:
        _write_stored_domain(service, ADMITTING["bare"])
    _reopened(service, session_id, FINAL)
    _write_fault(service, fault)
    message = _refused(service, session_id)
    assert message.startswith(NO_COMPILE), message
    assert DECLARATION in message and word in message, message


def test_a_valid_session_compiles(service: GenesisService) -> None:  # noqa: F811
    """Criterion 10's precondition: the completed valid session compiles cleanly."""
    _completed_agent(service)
    build = service.compile_study(None, "builds/valid", specification_id=STUDY)
    assert not build.get("issues"), build.get("issues")
    manifest = json.loads(
        (service.resolve_path(Path(build["path"])) / "build_manifest.json").read_text()
        if not Path(build["path"]).is_absolute()
        else (Path(build["path"]) / "build_manifest.json").read_text()
    )
    for key in ("source_hash", "build_hash", "package_closure_digest"):
        assert manifest[key]


# === Documentation: criterion 11 ===========================================================


def _sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    return [sentence.lower() for sentence in re.split(r"(?<=[.;])\s+(?=[A-Z*`(])", flat)]


def _says_openness_refuses_refs(text: str) -> bool:
    return any(
        "openness" in sentence
        and "evidence_refs" in sentence
        and re.search(r"refus|cannot be approved|not approved|blocks", sentence)
        for sentence in _sentences(text)
    )


def _says_domain_refuses_policy_read(text: str) -> bool:
    return any(
        "domain" in sentence
        and "polic" in sentence
        and "read" in sentence
        and re.search(r"refus|cannot be approved|not approved|blocks", sentence)
        and "admit" in sentence
        for sentence in _sentences(text)
    )


def _between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    stop = text.find(end, begin + len(start))
    return text[begin : stop if stop != -1 else None]


def _architecture_paragraph(heading: str) -> str:
    text = read_private(ARCHITECTURE)
    return _between(text, heading, "\n\n")


@pytest.mark.parametrize(
    "heading",
    ["**Agent-mode code at the openness stage.**", "**Study-code references.**"],
    ids=["agent-mode-code", "study-code-references"],
)
def test_the_architecture_page_says_where_each_fault_is_refused(heading: str) -> None:
    """Criterion 11: each paragraph names the openness preview's and the domain
    preview's refusal, and that the final stage and ``compile_study`` still refuse."""
    paragraph = _architecture_paragraph(heading)
    assert _says_openness_refuses_refs(paragraph), paragraph
    assert _says_domain_refuses_policy_read(paragraph), paragraph
    lowered = paragraph.lower()
    assert "preview" in lowered
    assert "compile_study" in paragraph
    assert re.search(r"final stage|experiment.design", lowered), paragraph


def test_the_readme_says_where_each_fault_is_refused() -> None:
    """Criterion 11: the declarations guidance and the stage-by-stage walkthrough."""
    text = README.read_text(encoding="utf-8")
    declarations = _between(
        text, "### Study code: where it lives and how it is pinned", "### State ids"
    )
    walkthrough = _between(text, "## 2. Specification — guided three-layer elicitation", "## 3.")
    assert _says_openness_refuses_refs(declarations), "declarations section"
    assert _says_domain_refuses_policy_read(declarations), "declarations section"
    assert _says_openness_refuses_refs(walkthrough), "walkthrough"
    assert _says_domain_refuses_policy_read(walkthrough), "walkthrough"
