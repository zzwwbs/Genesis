"""Issue #459: a declaration fault is refused at the first stage that can fix it.

Finding BM of the 2026-12-21 blind-agent authoring test: a ``DECLARATION_INVALID``
declaration was listed only in the openness preview's ``compile_errors`` and the
stage was approved; an undeclared ``parameters`` name was listed, never refused,
until experiment design. Here:

- at a stage that owns ``/openness``, ``DECLARATION_INVALID`` is in the preview's
  ``validation.errors`` and refuses the approval, whether or not the declaration is
  bound and whatever the stored provenance (criteria 1 to 4); theory and domain
  leave a stored one in ``compile_errors`` only (criterion 5);
- at a stage that owns ``/domain``, ``DECLARATION_PARAMETER_UNDECLARED`` is refused
  for an undeclared ``context.data.*``, ``inputs.*`` or rootless name, and for the
  admission form "its context policy does not allow it" (criteria 6, 7, 10, 11);
  an undeclared ``condition.*`` name and the admission forms "its inputs do not
  include it" and "its reads_condition does not cover it" are not (criterion 8);
  openness and theory refuse no parameter (criterion 9);
- the final stage and ``compile_study`` refuse as before (criterion 12), and each
  refused entry is the compiler's (criterion 14);
- README Part 1 and the architecture page say so (criterion 15).

Every session is driven offline through the service's entry points:
``start_elicitation``, ``record_elicitation_statement``,
``propose_elicitation_edit``, ``preview_elicitation_stage``,
``approve_elicitation_stage``, ``reopen_elicitation_stage``,
``change_elicitation_mode``, ``submit_elicitation_message``,
``draft_elicitation`` (the scripted stage provider), ``edit_elicitation_draft``
and ``compile_study``. The intent check is off and the compiler is real. The
helpers are those of ``tests/test_declaration_faults_reported_at_their_stage.py``
and ``tests/test_compile_errors_name_their_stage.py``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_code_proposals_previewed import RULES, RULES_REVISED, _code
from tests.test_agent_edits_through_session import (
    AGENT,
    RESEARCHER,
    STAGE_ORDER,
    AgentScriptedProvider,
    _proposal,
    _start_agent,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_compile_errors_name_their_stage import _run
from tests.test_declaration_faults_reported_at_their_stage import (
    ADMITTING,
    ARTIFACT,
    DECLARATION,
    FINAL,
    INVALID,
    NO_COMPILE,
    OTHER_STATE,
    PARAMETER,
    POLICY,
    PROCESS,
    REFUSING,
    STATE,
    STUDY,
    _agent_through,
    _approve,
    _assert_not_approved,
    _compile_errors,
    _completed_agent,
    _declarations,
    _domain,
    _entry,
    _errors,
    _guided_domain_edit,
    _guided_draft,
    _hash,
    _issue_messages,
    _openness,
    _process,
    _propose,
    _refused,
    _reopened,
    _spec_dir,
    _version,
    _with_code,
    _write_stored_declarations,
    _write_stored_domain,
)
from tests.test_elicitation_approval import STAGE_PATCHES
from tests.test_elicitation_evidence_checked_before_approval import (
    STUDY as IMPORTED_STUDY,
)
from tests.test_elicitation_evidence_checked_before_approval import (
    imported,  # noqa: F401  (the imported-origin workspace fixture)
)

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"

SHAPE = "DECLARATION_INVALID"
FIELDS = ("code", "path", "message")
OTHER_POLICY = "open-view"
NOT_DECLARED = "which the package does not declare"
CONTEXT_REFUSAL = "its context policy does not allow it"
INPUTS_REFUSAL = "its inputs do not include it"
CONDITION_REFUSAL = "its reads_condition does not cover it"


# --- the packages -------------------------------------------------------------------------


def _declarations_text(study: str, **document: Any) -> str:
    """A declarations document: ``score-rule`` and ``document``'s extra keys."""
    body: dict[str, Any] = {"schema_version": "1.0", "study_id": study, "functions": [_entry()]}
    body.update(copy.deepcopy(document))
    return yaml.safe_dump(body, sort_keys=False)


# Each shape fault, as the text of ``code/declarations.yaml`` for a study id.
SHAPE_FAULTS: dict[str, Callable[[str], str]] = {
    "parameters-mapping": lambda study: _declarations(
        _entry(parameters={"context.data.ticks": "any"}), study=study
    ),
    "reads-key-state": lambda study: _declarations(_entry(reads={"state": [STATE]}), study=study),
    "writes-key-inputs": lambda study: _declarations(
        _entry(writes={"inputs": [ARTIFACT]}), study=study
    ),
    "unknown-top-level-key": lambda study: _declarations_text(study, notes="kept here"),
    "not-valid-yaml": lambda study: "schema_version: '1.0'\nfunctions: [\n  {id: score-rule\n",
    "not-a-mapping": lambda study: "- score-rule\n",
}


def _corrected(study: str) -> str:
    return _declarations(_entry(), study=study)


def _unbound_processes() -> list[dict[str, Any]]:
    """Processes that bind no package code (``compose-message``, deterministic)."""
    return copy.deepcopy(STAGE_PATCHES["openness"][0]["value"])


def _openness_with(declarations: str, *, bound: bool) -> list[dict[str, Any]]:
    """``rules.py``, ``declarations`` and processes binding ``score`` or nothing."""
    processes = [_process()] if bound else _unbound_processes()
    return [
        {"op": "replace", "path": "/openness/processes", "value": processes},
        _code("add", "rules.py", RULES),
        _code("add", "declarations.yaml", declarations),
    ]


def _parameter_entry(name: str, **fields: Any) -> dict[str, Any]:
    return _entry(parameters=[{"name": name, "type": "any"}], **fields)


def _parameter_openness(name: str) -> list[dict[str, Any]]:
    """``proc-score`` binds ``score-rule``, which names the parameter ``name``."""
    return _openness(_parameter_entry(name))


def _input_parameter_openness() -> list[dict[str, Any]]:
    """``proc-score`` takes ``article`` from ``proc-compose``; ``score-rule`` names
    the parameter ``inputs.article``."""
    return _openness(
        _parameter_entry(f"inputs.{ARTIFACT}"),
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


def _domain_value(
    policies: dict[str, list[str]], artifacts: list[str] | None = None
) -> dict[str, Any]:
    return {
        "actors": [{"id": "member"}],
        "states": [
            {"id": STATE, "value_type": "integer", "initial": 0},
            {"id": OTHER_STATE, "value_type": "integer", "initial": 0},
        ],
        "artifacts": [
            {"id": artifact} for artifact in (artifacts if artifacts is not None else [ARTIFACT])
        ],
        "visibility": [{"id": policy, "allow": list(allow)} for policy, allow in policies.items()],
    }


def _domain_with(
    policies: dict[str, list[str]], artifacts: list[str] | None = None
) -> list[dict[str, Any]]:
    return [
        {"op": "replace", "path": f"/domain/{key}", "value": value}
        for key, value in _domain_value(policies, artifacts).items()
    ]


def _write_domain_with(
    service: GenesisService,  # noqa: F811
    policies: dict[str, list[str]],
    artifacts: list[str] | None = None,
) -> None:
    path = _spec_dir(service) / "domain.yaml"
    domain = yaml.safe_load(path.read_text())
    domain.update(_domain_value(policies, artifacts))
    path.write_text(yaml.safe_dump(domain, sort_keys=False))


def _key(error: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(error.get(name) for name in FIELDS)


def _assert_is_the_compilers(view: dict[str, Any], code: str) -> list[dict[str, Any]]:
    """Criterion 14: each ``code`` entry of ``validation.errors`` is
    ``{code, path, source_file: "package", message}`` and is a compile error."""
    refused = _with_code(_errors(view), code)
    assert refused, _errors(view)
    compiled = {_key(error) for error in _compile_errors(view)}
    for error in refused:
        assert set(error) >= {"code", "path", "source_file", "message"}, error
        assert error["source_file"] == "package", error
        assert _key(error) in compiled, (error, _compile_errors(view))
    return refused


# === Criteria 1, 2 and 14: openness refuses a declaration's shape ============================


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
@pytest.mark.parametrize("fault", list(SHAPE_FAULTS))
def test_openness_refuses_a_malformed_declaration(
    service: GenesisService,  # noqa: F811
    fault: str,
    bound: bool,
) -> None:
    """Criteria 1 and 14."""
    session_id = _agent_through(service, "openness", [])
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, _openness_with(SHAPE_FAULTS[fault](STUDY), bound=bound))

    refused = _assert_is_the_compilers(view, SHAPE)
    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert any(error["message"] in message for error in refused), message
    _assert_not_approved(service, session_id, "openness", version, content_hash)
    assert AgentScriptedProvider.calls == []


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
@pytest.mark.parametrize("fault", list(SHAPE_FAULTS))
def test_openness_approves_the_corrected_declaration(
    service: GenesisService,  # noqa: F811
    fault: str,
    bound: bool,
) -> None:
    """Criterion 2: refused, then the same proposal with the shape corrected previews
    with no ``DECLARATION_INVALID`` in ``validation.errors`` and is approved."""
    session_id = _agent_through(service, "openness", [])
    _propose(service, session_id, _openness_with(SHAPE_FAULTS[fault](STUDY), bound=bound))
    assert _refused(service, session_id).startswith(INVALID)

    view = _propose(service, session_id, _openness_with(_corrected(STUDY), bound=bound))
    assert _with_code(_errors(view), SHAPE) == [], _errors(view)
    assert _with_code(_compile_errors(view), SHAPE) == [], _compile_errors(view)
    approved = _approve(service, session_id)
    assert approved["stages"]["openness"]["status"] == "approved"


@pytest.mark.parametrize("fault", ["parameters-mapping", "unknown-top-level-key"])
def test_openness_refuses_a_malformed_declaration_of_an_imported_specification(
    imported: GenesisService,  # noqa: F811
    fault: str,
) -> None:
    """Criterion 3: the stored record's origin is ``imported``."""
    AgentScriptedProvider.forbid = True
    session_id = _start_agent(imported, IMPORTED_STUDY)
    for stage in STAGE_ORDER[: STAGE_ORDER.index("openness") + 1]:
        imported.record_elicitation_statement(
            session_id, f"The researcher's account of {stage}.", recorded_by=AGENT
        )
        if stage == "openness":
            operations = [
                {
                    "op": "replace",
                    "path": "/openness/processes",
                    "value": [_process(policy="public")],
                },
                _code("replace", "declarations.yaml", SHAPE_FAULTS[fault](IMPORTED_STUDY)),
            ]
        else:
            operations = list(STAGE_PATCHES[stage])
        proposal = _proposal(imported, session_id, operations=copy.deepcopy(operations))
        imported.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
        view = imported.preview_elicitation_stage(session_id)
        if stage != "openness":
            imported.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert imported.get_specification(IMPORTED_STUDY)["provenance"]["origin"] == "imported"
    _assert_is_the_compilers(view, SHAPE)
    with pytest.raises(ValueError) as refused:
        imported.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert str(refused.value).startswith(INVALID), str(refused.value)
    view = imported.get_elicitation(session_id)
    assert view["current_stage"] == "openness"
    assert view["stages"]["openness"]["status"] != "approved"
    assert AgentScriptedProvider.calls == []


def test_an_unchanged_openness_reapproval_is_refused_for_a_malformed_declaration(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 4."""
    session_id = _completed_agent(service)
    _reopened(service, session_id, "openness")
    _write_stored_declarations(service, parameters={"context.data.ticks": "any"})
    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert "parameters must be a list" in message, message
    assert service.get_elicitation(session_id)["stages"]["openness"]["status"] == "needs_review"
    assert AgentScriptedProvider.calls == []


def test_an_openness_on_workflow_one_refuses_a_malformed_declaration(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1 under the recorded 1.0 workflow: the rule reads the stage's owned
    sections, so the same refusal holds (as slice 1's 1.0 test records it)."""
    AgentScriptedProvider.forbid = True
    session_id = _start_agent(service, STUDY)
    stored = service._elicitation_engine.require_session(session_id)
    stored.workflow_version = "1.0"
    service._elicitation_store.put(stored)
    assert service.get_elicitation(session_id)["workflow_version"] == "1.0"
    _propose(service, session_id, list(STAGE_PATCHES["study-foundation"]))
    _approve(service, session_id)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    view = _propose(
        service, session_id, _openness_with(SHAPE_FAULTS["parameters-mapping"](STUDY), bound=True)
    )
    _assert_is_the_compilers(view, SHAPE)
    assert _refused(service, session_id).startswith(INVALID)


# === Criterion 5: theory and domain do not refuse a stored shape fault =======================


@pytest.mark.parametrize("stage", ["theory", "domain"])
def test_a_stored_malformed_declaration_is_not_refused_after_openness(
    service: GenesisService,  # noqa: F811
    stage: str,
) -> None:
    """Criterion 5: listed in ``compile_errors`` as blocking, not in ``errors``."""
    session_id = _agent_through(service, stage, _openness(_entry()))
    _write_stored_declarations(service, parameters={"context.data.ticks": "any"})
    operations = _domain(ADMITTING["bare"]) if stage == "domain" else list(STAGE_PATCHES[stage])
    view = _propose(service, session_id, operations)
    found = _with_code(_compile_errors(view), SHAPE)
    assert found, _compile_errors(view)
    for error in found:
        assert error.get("blocking") is True, error
    assert _with_code(_errors(view), SHAPE) == [], _errors(view)


# === Criteria 6, 7 and 14: domain refuses an undeclared parameter ============================

CONTEXT = f"context.data.{STATE}"
INPUT = f"inputs.{ARTIFACT}"

# name -> (openness, refusing domain, fixing domain or None, words the message names)
DOMAIN_REFUSED: dict[str, tuple[Callable[[], list[dict[str, Any]]], Any, Any, tuple[str, ...]]] = {
    "a-context-no-policy": (
        lambda: _parameter_openness(CONTEXT),
        lambda: _domain(REFUSING),
        lambda: _domain([STATE]),
        (f"'{CONTEXT}'", NOT_DECLARED),
    ),
    "b-input-undeclared": (
        _input_parameter_openness,
        lambda: _domain_with({POLICY: [STATE, "inputs"]}, artifacts=[]),
        lambda: _domain_with({POLICY: [STATE, "inputs"]}),
        (f"'{INPUT}'", NOT_DECLARED),
    ),
    "c-no-root": (
        lambda: _parameter_openness("threshold"),
        lambda: _domain([STATE]),
        None,
        ("'threshold'", NOT_DECLARED),
    ),
    "d-context-binding-policy": (
        lambda: _parameter_openness(CONTEXT),
        lambda: _domain_with({POLICY: [OTHER_STATE], OTHER_POLICY: [STATE]}),
        lambda: _domain_with({POLICY: [STATE], OTHER_POLICY: [STATE]}),
        (f"'{CONTEXT}'", PROCESS, CONTEXT_REFUSAL),
    ),
}


def _naming_all(errors: list[dict[str, Any]], *words: str) -> list[dict[str, Any]]:
    return [
        error
        for error in _with_code(errors, PARAMETER)
        if all(word in str(error.get("message", "")) for word in words)
    ]


@pytest.mark.parametrize("kind", list(DOMAIN_REFUSED))
def test_domain_refuses_an_undeclared_parameter(
    service: GenesisService,  # noqa: F811
    kind: str,
) -> None:
    """Criteria 6 and 14."""
    openness, refusing, _, words = DOMAIN_REFUSED[kind]
    session_id = _agent_through(service, "domain", openness())
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, refusing())

    refused = _assert_is_the_compilers(view, PARAMETER)
    assert len(_naming_all(refused, DECLARATION, *words)) == 1, refused
    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert any(error["message"] in message for error in refused), message
    _assert_not_approved(service, session_id, "domain", version, content_hash)
    assert AgentScriptedProvider.calls == []


@pytest.mark.parametrize(
    "kind", [kind for kind, case in DOMAIN_REFUSED.items() if case[2] is not None]
)
def test_domain_approves_the_proposal_that_declares_the_parameter(
    service: GenesisService,  # noqa: F811
    kind: str,
) -> None:
    """Criterion 7: refused first; the fixing domain proposal previews with no
    ``DECLARATION_PARAMETER_UNDECLARED`` in ``validation.errors`` and is approved."""
    openness, refusing, fixing, _ = DOMAIN_REFUSED[kind]
    session_id = _agent_through(service, "domain", openness())
    _propose(service, session_id, refusing())
    assert _refused(service, session_id).startswith(INVALID)

    view = _propose(service, session_id, fixing())
    assert _with_code(_errors(view), PARAMETER) == [], _errors(view)
    approved = _approve(service, session_id)
    assert approved["stages"]["domain"]["status"] == "approved"


# === Criterion 8: what domain cannot fix stays a compile error ===============================

# name -> (openness, domain, words the compile error names)
DOMAIN_DEFERRED: dict[str, tuple[Callable[[], list[dict[str, Any]]], Any, tuple[str, ...]]] = {
    "condition-undeclared": (
        lambda: _parameter_openness("condition.factors.tone"),
        lambda: _domain([STATE]),
        ("'condition.factors.tone'", NOT_DECLARED),
    ),
    "inputs-not-included": (
        lambda: _parameter_openness(INPUT),
        lambda: _domain([STATE]),
        (f"'{INPUT}'", PROCESS, INPUTS_REFUSAL),
    ),
    "reads-condition-not-covering": (
        lambda: _parameter_openness("condition.id"),
        lambda: _domain([STATE]),
        ("'condition.id'", PROCESS, CONDITION_REFUSAL),
    ),
}


@pytest.mark.parametrize("kind", list(DOMAIN_DEFERRED))
def test_domain_does_not_refuse_a_parameter_it_cannot_fix(
    service: GenesisService,  # noqa: F811
    kind: str,
) -> None:
    """Criterion 8: listed in ``compile_errors``, not in ``errors``; domain is
    approved, and the experiment-design approval is refused for it."""
    openness, domain, words = DOMAIN_DEFERRED[kind]
    session_id = _agent_through(service, "domain", openness())
    view = _propose(service, session_id, domain())
    assert len(_naming_all(_compile_errors(view), DECLARATION, *words)) == 1, _compile_errors(view)
    assert _with_code(_errors(view), PARAMETER) == [], _errors(view)
    assert _approve(service, session_id)["stages"]["domain"]["status"] == "approved"

    view = _propose(service, session_id, list(STAGE_PATCHES[FINAL]))
    assert _naming_all(_compile_errors(view), DECLARATION, *words), _compile_errors(view)
    message = _refused(service, session_id)
    assert message.startswith(NO_COMPILE), message
    for word in words:
        assert word in message, message
    assert service.get_elicitation(session_id)["status"] != "completed"


# === Criterion 9: openness and theory refuse no parameter ====================================

EARLY = {
    "context": lambda: _parameter_openness(CONTEXT),
    "input": lambda: _parameter_openness(INPUT),
    "no-root": lambda: _parameter_openness("threshold"),
    "condition": lambda: _parameter_openness("condition.factors.tone"),
}


@pytest.mark.parametrize("stage", ["openness", "theory"])
@pytest.mark.parametrize("kind", list(EARLY))
def test_openness_and_theory_refuse_no_parameter(
    service: GenesisService,  # noqa: F811
    kind: str,
    stage: str,
) -> None:
    """Criterion 9."""
    session_id = _agent_through(service, "openness", [])
    view = _propose(service, session_id, EARLY[kind]())
    if stage == "theory":
        _approve(service, session_id)
        view = _propose(service, session_id, list(STAGE_PATCHES["theory"]))
    assert _with_code(_compile_errors(view), PARAMETER), _compile_errors(view)
    assert _with_code(_errors(view), PARAMETER) == [], _errors(view)
    assert _approve(service, session_id)["stages"][stage]["status"] == "approved"


@pytest.mark.parametrize(
    "name",
    [
        "openness-parameter-context",
        "openness-parameter-inputs",
        "theory-parameter-context",
        "theory-parameter-inputs",
    ],
)
def test_the_slice_one_parameter_scenarios_refuse_no_parameter(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 9: slice 1's scenarios, run as recorded."""
    session_id, view = _run(service, name)
    assert _with_code(_compile_errors(view), PARAMETER), _compile_errors(view)
    assert _with_code(_errors(view), PARAMETER) == [], _errors(view)
    stage = service.get_elicitation(session_id)["current_stage"]
    assert _approve(service, session_id)["stages"][stage]["status"] == "approved"


# === Criterion 10: guided domain after an agent openness =====================================


def _mixed_parameter_through_theory(service: GenesisService) -> str:  # noqa: F811
    """Agent-mode foundation and openness naming ``context.data.ticks``, then guided
    mode, theory approved from a guided draft; the session is at domain."""
    session_id = _agent_through(service, "theory", _parameter_openness(CONTEXT))
    AgentScriptedProvider.forbid = True
    changed = service.change_elicitation_mode(session_id, "guided", requested_by=RESEARCHER)
    assert changed["mode"] == "guided"
    _guided_draft(service, session_id)
    service.preview_elicitation_stage(session_id)
    _approve(service, session_id)
    view = service.get_elicitation(session_id)
    assert view["mode"] == "guided" and view["current_stage"] == "domain"
    return session_id


def test_guided_domain_refuses_the_parameter_after_an_agent_openness(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 10."""
    session_id = _mixed_parameter_through_theory(service)
    _guided_draft(service, session_id)
    version, content_hash = _version(service), _hash(service)
    view = _guided_domain_edit(service, session_id, REFUSING)

    refused = _assert_is_the_compilers(view, PARAMETER)
    assert len(_naming_all(refused, DECLARATION, f"'{CONTEXT}'")) == 1, refused
    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert CONTEXT in message, message
    _assert_not_approved(service, session_id, "domain", version, content_hash)

    view = _guided_domain_edit(service, session_id, ADMITTING["bare"])
    assert _with_code(_errors(view), PARAMETER) == [], _errors(view)
    assert _approve(service, session_id)["stages"]["domain"]["status"] == "approved"


# === Criterion 11: an unchanged domain re-approval ===========================================


def _completed_with_parameter(service: GenesisService) -> str:  # noqa: F811
    """An agent session naming ``context.data.ticks``, the domain allowing it, completed."""
    session_id = _agent_through(service, FINAL, _parameter_openness(CONTEXT))
    _propose(service, session_id, list(STAGE_PATCHES[FINAL]))
    _approve(service, session_id)
    assert service.get_elicitation(session_id)["status"] == "completed"
    return session_id


def test_an_unchanged_domain_reapproval_is_refused_for_an_undeclared_parameter(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11."""
    session_id = _completed_with_parameter(service)
    _reopened(service, session_id, "domain")
    _write_stored_domain(service, REFUSING)
    message = _refused(service, session_id)
    assert message.startswith(INVALID), message
    assert DECLARATION in message and CONTEXT in message, message
    assert service.get_elicitation(session_id)["stages"]["domain"]["status"] == "needs_review"


def test_an_unchanged_domain_reapproval_of_an_allowed_parameter_is_approved(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11, the control."""
    session_id = _completed_with_parameter(service)
    _reopened(service, session_id, "domain")
    approved = _approve(service, session_id)
    assert approved["stages"]["domain"]["status"] == "approved"


# === Criterion 12: the final stage and compile_study refuse as before ========================

# name -> (stored declaration fields, stored domain policies, stored artifacts, words)
STORED: dict[
    str, tuple[dict[str, Any], dict[str, list[str]], list[str] | None, tuple[str, ...]]
] = {
    "invalid": (
        {"parameters": {"context.data.ticks": "any"}},
        {POLICY: [STATE]},
        None,
        ("parameters must be a list",),
    ),
    "a-context-no-policy": (
        {"parameters": [{"name": CONTEXT, "type": "any"}]},
        {POLICY: [OTHER_STATE]},
        None,
        (DECLARATION, f"'{CONTEXT}'"),
    ),
    "b-input-undeclared": (
        {"parameters": [{"name": INPUT, "type": "any"}]},
        {POLICY: [STATE]},
        [],
        (DECLARATION, f"'{INPUT}'", NOT_DECLARED),
    ),
    "c-no-root": (
        {"parameters": [{"name": "threshold", "type": "any"}]},
        {POLICY: [STATE]},
        None,
        (DECLARATION, "'threshold'", NOT_DECLARED),
    ),
    "d-context-binding-policy": (
        {"parameters": [{"name": f"context.data.{OTHER_STATE}", "type": "any"}]},
        {POLICY: [STATE], OTHER_POLICY: [OTHER_STATE]},
        None,
        (DECLARATION, f"'context.data.{OTHER_STATE}'", CONTEXT_REFUSAL),
    ),
    "condition-undeclared": (
        {"parameters": [{"name": "condition.factors.tone", "type": "any"}]},
        {POLICY: [STATE]},
        None,
        (DECLARATION, "'condition.factors.tone'", NOT_DECLARED),
    ),
    "inputs-not-included": (
        {"parameters": [{"name": INPUT, "type": "any"}]},
        {POLICY: [STATE]},
        None,
        (DECLARATION, f"'{INPUT}'", INPUTS_REFUSAL),
    ),
    "reads-condition-not-covering": (
        {"parameters": [{"name": "condition.id", "type": "any"}]},
        {POLICY: [STATE]},
        None,
        (DECLARATION, "'condition.id'", CONDITION_REFUSAL),
    ),
}


def _write_stored(service: GenesisService, kind: str) -> None:  # noqa: F811
    fields, policies, artifacts, _ = STORED[kind]
    _write_stored_declarations(service, **fields)
    _write_domain_with(service, policies, artifacts)


@pytest.mark.parametrize("kind", list(STORED))
def test_compile_study_and_the_final_reapproval_still_refuse_a_stored_fault(
    service: GenesisService,  # noqa: F811
    kind: str,
) -> None:
    """Criterion 12."""
    words = STORED[kind][3]
    session_id = _completed_agent(service)
    _write_stored(service, kind)
    messages = _issue_messages(service, kind)
    assert any(all(word in message for word in words) for message in messages), messages

    # Reach the final stage with the valid package, then store the fault: an
    # unchanged openness or domain re-approval may refuse it on the way.
    _write_stored_declarations(service)
    _write_stored_domain(service, ADMITTING["bare"])
    _reopened(service, session_id, FINAL)
    _write_stored(service, kind)
    message = _refused(service, session_id)
    assert message.startswith(NO_COMPILE), message
    for word in words:
        assert word in message, message


# === Criterion 15: the documentation ========================================================

_REFUSES = r"refus|cannot be approved|not approved|blocks"


def _sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    return [sentence.lower() for sentence in re.split(r"(?<=[.;])\s+(?=[A-Z*`(])", flat)]


def _missing(text: str) -> list[str]:
    """What ``text`` does not say among criterion 15's statements."""
    sentences = _sentences(text)
    missing = []
    if not any(
        "openness" in s and "declaration_invalid" in s and re.search(_REFUSES, s) for s in sentences
    ):
        missing.append(
            "the openness preview refuses a malformed declaration as DECLARATION_INVALID"
        )
    if not any(
        "domain" in s
        and "declaration_parameter_undeclared" in s
        and "parameter" in s.replace("declaration_parameter_undeclared", "")
        and re.search(_REFUSES, s)
        for s in sentences
    ):
        missing.append(
            "the domain preview refuses an undeclared parameter as DECLARATION_PARAMETER_UNDECLARED"
        )
    if not any(
        "compile_study" in s and re.search(r"final stage|experiment.design", s) for s in sentences
    ):
        missing.append("the final stage and compile_study still refuse both")
    return missing


def _paragraph(text: str, marker: str) -> str:
    """The blank-line-delimited paragraph holding ``marker``."""
    found = [paragraph for paragraph in text.split("\n\n") if marker in paragraph]
    assert found, f"no paragraph holds {marker!r}"
    return found[0]


def _between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    stop = text.find(end, begin + len(start))
    return text[begin : stop if stop != -1 else None]


README_PLACES: dict[str, Callable[[str], str]] = {
    "agent-proposal-paragraph": lambda text: _paragraph(
        text, "Package code is proposed at the `openness` stage"
    ),
    "declarations-section": lambda text: _between(
        text, "### Study code: where it lives and how it is pinned", "### State ids"
    ),
    "walkthrough": lambda text: _between(
        text, "## 2. Specification — guided three-layer elicitation", "## 3."
    ),
}


@pytest.mark.parametrize("place", list(README_PLACES))
def test_the_readme_says_where_each_shape_and_parameter_fault_is_refused(place: str) -> None:
    """Criterion 15: README Part 1, in each of the three places."""
    text = README.read_text(encoding="utf-8")
    assert _missing(README_PLACES[place](text)) == []


@pytest.mark.parametrize(
    "heading",
    ["**Agent-mode code at the openness stage.**", "**Study-code references.**"],
    ids=["agent-mode-code", "study-code-references"],
)
def test_the_architecture_page_says_where_each_shape_and_parameter_fault_is_refused(
    heading: str,
) -> None:
    """Criterion 15: each named paragraph of the architecture page."""
    paragraph = _paragraph(read_private(ARCHITECTURE), heading)
    assert _missing(paragraph) == []
