"""Issue #457: every compile error in a preview says whether it blocks the stage.

Finding BM of the 2026-12-21 blind-agent authoring test: ``validation.compile_errors``
mixed faults a later stage clears with faults no later stage clears, and said
neither. Each entry now carries ``blocking`` and, when it is not blocking,
``clears_at`` -- the id of the later stage of the session's workflow whose
sections clear it. A declared state or artifact read or write the domain has not
declared yet, an undeclared ``context.data.*`` or ``inputs.*`` parameter, and a
theory feedback slot the consumer's policy does not yet allow are cleared at
``domain``. The mark changes no approval.

Every session is driven offline through the service's entry points:
``start_elicitation``, ``record_elicitation_statement``,
``propose_elicitation_edit``, ``preview_elicitation_stage``,
``approve_elicitation_stage``, ``get_elicitation``, ``change_elicitation_mode``,
``submit_elicitation_message``, ``draft_elicitation`` (the scripted stage
provider), ``edit_elicitation_draft`` and ``compile_study``. The intent check is
off and the compiler is real. The helpers are those of
``tests/test_declaration_faults_reported_at_their_stage.py`` and
``tests/test_agent_edits_through_session.py``.

Criteria 12 and 13 compare against ``tests/fixtures/compile_errors_name_their_stage/
base.json``, recorded from the base commit 242dcc9 with the scenarios below: each
scenario's ``validation.errors``, ``warnings``, ``compile_errors`` (code, path,
source_file, message, in order), ``compile_warnings`` and the stage approval's
outcome, and the build hash ``compile_study`` gives the clickbait fixture.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_edits_through_session import (
    RESEARCHER,
    STAGE_ORDER,
    AgentScriptedProvider,
    _start_agent,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_declaration_faults_reported_at_their_stage import (
    _OMIT,
    ARTIFACT,
    FINAL,
    PARAMETER,
    POLICY,
    PROCESS,
    READ,
    REFUSING,
    STATE,
    STUDY,
    UNSTATED,
    WRITE,
    _artifact_reader,
    _domain,
    _entry,
    _guided_domain_edit,
    _guided_draft,
    _naming,
    _openness,
    _process,
    _propose,
    _spec_dir,
    _state_reader,
    _write_stored_domain,
)
from tests.test_elicitation_approval import STAGE_PATCHES
from tests.test_operations_domain_errors_deferred import _operations_process, _rank

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"
BASE = REPO / "tests" / "fixtures" / "compile_errors_name_their_stage" / "base.json"
CLICKBAIT = REPO / "tests" / "fixtures" / "clickbait_v6_operations"

INVALID_DECLARATION = "DECLARATION_INVALID"
FEEDBACK_POLICY = "THEORY_FEEDBACK_POLICY_MISSING"
FEEDBACK_CONTEXT = "FEEDBACK_CONTEXT_MISSING"
OPERATION_READ = "OPERATION_READ_NOT_ALLOWED"
REF_CONTEXT_POLICY = "REF_CONTEXT_POLICY"
REF_SCHEMA = "REF_SCHEMA"
REF_PROMPT = "REF_PROMPT"
OUTCOME_SOURCE = "OUTCOME_SOURCE_UNKNOWN"
NOT_DECLARED = "which the package does not declare"
SLOT = "prior-ticks"
FIELDS = ("code", "path", "source_file", "message")


# --- the packages the scenarios propose -------------------------------------------------


def _theory_feedback() -> list[dict[str, Any]]:
    """A theory whose feedback binding injects ``prior-ticks`` into ``proc-score``."""
    return [
        {"op": "replace", "path": "/theory/theory_family", "value": "exploratory"},
        {
            "op": "replace",
            "path": "/theory/feedback",
            "value": [
                {
                    "id": "tick-feedback",
                    "source": STATE,
                    "target": PROCESS,
                    "relation": "Prior ticks feed the next round's scoring.",
                    "execution": {
                        "kind": "feedback_context",
                        "consumer_process": PROCESS,
                        "context_slot": SLOT,
                        "lag_rounds": 1,
                        "initial": {"policy": "declared_default", "value": {}},
                        "source": {"id": STATE, "kind": "state"},
                        "reason": "Scoring reads last round's ticks.",
                    },
                }
            ],
        },
    ]


def _state_read_write() -> list[dict[str, Any]]:
    """``score-rule`` reads and writes ``ticks``; ``proc-score``'s effects name it."""
    return _openness(
        _entry(reads={"states": [STATE]}, writes={"states": [STATE]}),
        processes=[_process(state_effects=[{"field": STATE, "op": "set"}])],
    )


def _parameter(name: str) -> list[dict[str, Any]]:
    return _openness(_entry(parameters=[{"name": name, "type": "any"}]))


def _operations() -> list[dict[str, Any]]:
    """An operations process reading ``events``, which policy ``public`` does not admit."""
    process = _operations_process("read-from", [_rank("events")])
    return [{"op": "replace", "path": "/openness/processes", "value": [process]}]


def _domain_without_ticks() -> list[dict[str, Any]]:
    return list(STAGE_PATCHES["domain"])


# --- stored-file hooks: a fault written before a stage is proposed ------------------------


def _refusing_domain(service: GenesisService) -> None:  # noqa: F811
    """The stored domain declares ``ticks`` under a policy that does not admit it."""
    _write_stored_domain(service, REFUSING)


def _slotless_domain(service: GenesisService) -> None:  # noqa: F811
    """The stored domain declares ``ticks`` and the policy, without the feedback slot."""
    _write_stored_domain(service, [STATE])


def _ghost_outcome(service: GenesisService) -> None:  # noqa: F811
    """An outcome in ``/outcomes`` (experiment design's) with an unknown source."""
    path = _spec_dir(service) / "outcomes.yaml"
    outcomes = yaml.safe_load(path.read_text())
    outcomes["outcomes"] = [{"id": "ghost-outcome", "source": "ghost-source"}]
    path.write_text(yaml.safe_dump(outcomes, sort_keys=False))


def _ghost_feedback_target(service: GenesisService) -> None:  # noqa: F811
    """A stored theory feedback whose target is no process and whose source is
    undeclared: one ``FEEDBACK_CONTEXT_MISSING`` the compiler gives
    ``dependency_section: openness`` and one it gives ``domain``, both under
    ``/theory``, a section a later stage owns."""
    path = _spec_dir(service) / "theory.yaml"
    theory = yaml.safe_load(path.read_text())
    theory["feedback"] = [
        {"id": "ghost-feedback", "source": STATE, "target": "ghost-process", "relation": "r"}
    ]
    path.write_text(yaml.safe_dump(theory, sort_keys=False))


def _ghost_prompt(service: GenesisService) -> None:  # noqa: F811
    """The stored, approved openness process now names a prompt that is absent."""
    path = _spec_dir(service) / "openness.yaml"
    openness = yaml.safe_load(path.read_text())
    openness["processes"][0]["prompt_ref"] = "ghost"
    path.write_text(yaml.safe_dump(openness, sort_keys=False))


# --- scenarios ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    """An agent session proposed and approved up to ``stage``, then ``stage`` previewed.

    ``plan`` gives a stage's operations (``STAGE_PATCHES`` otherwise); ``before``
    runs a hook just before a stage's proposal.
    """

    stage: str
    plan: dict[str, Callable[[], list[dict[str, Any]]]] = field(default_factory=dict)
    before: dict[str, Callable[[GenesisService], None]] = field(default_factory=dict)


def _also(stage: str, scenario: Scenario) -> Scenario:
    return Scenario(stage, scenario.plan, scenario.before)


OPEN_STATE = Scenario("openness", {"openness": _state_read_write})
OPEN_ARTIFACT_READ = Scenario("openness", {"openness": _artifact_reader})
OPEN_ARTIFACT_WRITE = Scenario(
    "openness", {"openness": lambda: _openness(_entry(writes={"artifacts": [ARTIFACT]}))}
)
OPEN_POLICY_READ = Scenario("openness", {"openness": _state_reader}, {"openness": _refusing_domain})
OPEN_PARAMETER_CONTEXT = Scenario(
    "openness", {"openness": lambda: _parameter("context.data.ticks")}
)
OPEN_PARAMETER_INPUTS = Scenario("openness", {"openness": lambda: _parameter("inputs.article")})
OPEN_OPERATIONS = Scenario("openness", {"openness": _operations})

SCENARIOS: dict[str, Scenario] = {
    # Criterion 3.
    "openness-state-read-write": OPEN_STATE,
    "openness-artifact-read": OPEN_ARTIFACT_READ,
    "openness-artifact-write": OPEN_ARTIFACT_WRITE,
    "theory-state-read-write": _also("theory", OPEN_STATE),
    "theory-artifact-read": _also("theory", OPEN_ARTIFACT_READ),
    "theory-artifact-write": _also("theory", OPEN_ARTIFACT_WRITE),
    # Criterion 4.
    "openness-policy-read": OPEN_POLICY_READ,
    "theory-policy-read": _also("theory", OPEN_POLICY_READ),
    # Criterion 5.
    "theory-feedback-no-policy": Scenario(
        "theory", {"openness": _openness, "theory": _theory_feedback}
    ),
    "theory-feedback-policy-without-slot": Scenario(
        "theory", {"openness": _openness, "theory": _theory_feedback}, {"theory": _slotless_domain}
    ),
    # Criterion 6.
    "openness-parameter-context": OPEN_PARAMETER_CONTEXT,
    "openness-parameter-inputs": OPEN_PARAMETER_INPUTS,
    "theory-parameter-context": _also("theory", OPEN_PARAMETER_CONTEXT),
    "theory-parameter-inputs": _also("theory", OPEN_PARAMETER_INPUTS),
    # Criterion 7: the faults still present at domain and at experiment design.
    "domain-faults-still-present": Scenario(
        "domain",
        {
            "openness": lambda: _openness(
                _entry(
                    reads={"states": [STATE]},
                    writes={"states": [STATE]},
                    parameters=[{"name": "context.data.ticks", "type": "any"}],
                )
            ),
            "theory": _theory_feedback,
            "domain": _domain_without_ticks,
        },
    ),
    "domain-policy-read": Scenario(
        "domain", {"openness": _state_reader, "domain": lambda: _domain(REFUSING)}
    ),
    "final-faults-still-present": Scenario(
        FINAL,
        {
            "openness": _state_reader,
            "theory": _theory_feedback,
            "domain": lambda: _domain([STATE]),
        },
        {FINAL: _refusing_domain},
    ),
    # Criterion 9.
    "openness-declaration-invalid": Scenario(
        "openness",
        {"openness": lambda: _openness(_entry(parameters={"context.data.ticks": "any"}))},
    ),
    "openness-declaration-unstated": Scenario(
        "openness", {"openness": lambda: _openness(_entry(evidence_refs=_OMIT))}
    ),
    # Criterion 10.
    "openness-operations": OPEN_OPERATIONS,
    "theory-operations": _also("theory", OPEN_OPERATIONS),
    "domain-later-section": Scenario("domain", before={"domain": _ghost_outcome}),
    "openness-dependency-reached": Scenario(
        "openness", before={"openness": _ghost_feedback_target}
    ),
    "theory-earlier-section": Scenario("theory", before={"theory": _ghost_prompt}),
}

# The scenarios whose preview's ``compile_errors`` is not empty on the base.
CRITERION_3 = {
    "openness-state-read-write": (("states", READ), ("states", WRITE)),
    "theory-state-read-write": (("states", READ), ("states", WRITE)),
    "openness-artifact-read": (("artifacts", READ),),
    "theory-artifact-read": (("artifacts", READ),),
    "openness-artifact-write": (("artifacts", WRITE),),
    "theory-artifact-write": (("artifacts", WRITE),),
}


def _run(service: GenesisService, name: str) -> tuple[str, dict[str, Any]]:  # noqa: F811
    """Drive scenario ``name`` and return its session id and its stage's preview."""
    scenario = SCENARIOS[name]
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    session_id = _start_agent(service, STUDY)
    view: dict[str, Any] = {}
    for stage in STAGE_ORDER[: STAGE_ORDER.index(scenario.stage) + 1]:
        hook = scenario.before.get(stage)
        if hook is not None:
            hook(service)
        builder = scenario.plan.get(stage)
        operations = builder() if builder is not None else list(STAGE_PATCHES[stage])
        view = _propose(service, session_id, operations)
        if stage != scenario.stage:
            service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == scenario.stage
    assert AgentScriptedProvider.calls == []
    return session_id, view


def _validation(view: dict[str, Any]) -> dict[str, Any]:
    preview = view.get("pending_preview") or view
    return dict(preview["validation"])


def _compile_errors(view: dict[str, Any]) -> list[dict[str, Any]]:
    return list(_validation(view).get("compile_errors") or [])


def _compile_warnings(view: dict[str, Any]) -> list[dict[str, Any]]:
    return list(_validation(view).get("compile_warnings") or [])


def _with_code(errors: list[dict[str, Any]], *codes: str) -> list[dict[str, Any]]:
    return [error for error in errors if error.get("code") in codes]


def _later(stage: str, stages: tuple[str, ...] = STAGE_ORDER) -> tuple[str, ...]:
    return stages[stages.index(stage) + 1 :]


def _assert_marked(errors: list[dict[str, Any]], stage: str, stages: tuple[str, ...]) -> None:
    """Criterion 1's shape for every entry."""
    for error in errors:
        assert isinstance(error.get("blocking"), bool), error
        if error["blocking"]:
            assert "clears_at" not in error, error
        else:
            assert error.get("clears_at") in _later(stage, stages), error


def _assert_clears_at(errors: list[dict[str, Any]], stage: str | None) -> None:
    """Each of ``errors`` (not empty) is deferred to ``stage``, or blocking when None."""
    assert errors, "no compile error of the expected kind"
    for error in errors:
        if stage is None:
            assert error.get("blocking") is True, error
            assert "clears_at" not in error, error
        else:
            assert error.get("blocking") is False, error
            assert error.get("clears_at") == stage, error


def _key(error: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(error.get(name) for name in FIELDS)


# === Criterion 1: every preview path carries the mark ======================================


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_compile_error_of_an_agent_preview_is_marked(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 1 for the agent proposal's preview, and ``pending_preview`` agrees."""
    session_id, view = _run(service, name)
    errors = _compile_errors(view)
    assert errors, "the scenario must produce compile errors"
    _assert_marked(errors, SCENARIOS[name].stage, STAGE_ORDER)
    pending = service.get_elicitation(session_id)["pending_preview"]
    assert pending["validation"]["compile_errors"] == errors


def test_the_proposal_view_carries_the_same_marks(service: GenesisService) -> None:  # noqa: F811
    """Criterion 1: the view ``propose_elicitation_edit`` returns, when it holds a
    preview, has the marks the stage preview has."""
    from tests.test_agent_edits_through_session import AGENT, _proposal

    session_id, _ = _run(service, "theory-state-read-write")
    proposal = _proposal(service, session_id, operations=list(STAGE_PATCHES["theory"]))
    proposed = service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    previewed = service.preview_elicitation_stage(session_id)
    errors = _compile_errors(previewed)
    assert errors
    _assert_marked(errors, "theory", STAGE_ORDER)
    if proposed.get("pending_preview"):
        assert _compile_errors(proposed) == errors
    assert (
        service.get_elicitation(session_id)["pending_preview"]["validation"]["compile_errors"]
        == errors
    )


def _agent_then_guided_theory(service: GenesisService) -> str:  # noqa: F811
    """Agent-mode foundation and openness (``reads.states: [ticks]``), then guided."""
    session_id = _run_through(service, "theory", {"openness": _state_reader})
    changed = service.change_elicitation_mode(session_id, "guided", requested_by=RESEARCHER)
    assert changed["mode"] == "guided"
    return session_id


def _run_through(
    service: GenesisService,  # noqa: F811
    last: str,
    plan: dict[str, Callable[[], list[dict[str, Any]]]],
) -> str:
    """An agent session with every stage before ``last`` proposed and approved."""
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    session_id = _start_agent(service, STUDY)
    for stage in STAGE_ORDER[: STAGE_ORDER.index(last)]:
        builder = plan.get(stage)
        _propose(service, session_id, builder() if builder else list(STAGE_PATCHES[stage]))
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    return session_id


def test_a_guided_draft_preview_is_marked(service: GenesisService) -> None:  # noqa: F811
    """Criterion 1, guided draft: the theory draft after an agent-mode openness that
    reads ``ticks``; the read and the unknown policy clear at domain."""
    session_id = _agent_then_guided_theory(service)
    _guided_draft(service, session_id)
    view = service.preview_elicitation_stage(session_id)
    errors = _compile_errors(view)
    assert errors
    _assert_marked(errors, "theory", STAGE_ORDER)
    _assert_clears_at(_naming(errors, READ, f"'{STATE}'", NOT_DECLARED), "domain")
    _assert_clears_at(_with_code(errors, REF_CONTEXT_POLICY), "domain")
    assert (
        service.get_elicitation(session_id)["pending_preview"]["validation"]["compile_errors"]
        == errors
    )


def test_a_guided_edit_preview_is_marked(service: GenesisService) -> None:  # noqa: F811
    """Criterion 1, guided edit: the domain edit whose policy refuses the read; at
    domain that read is blocking (criterion 7)."""
    session_id = _agent_then_guided_theory(service)
    _guided_draft(service, session_id)
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    _guided_draft(service, session_id)
    view = _guided_domain_edit(service, session_id, REFUSING)
    errors = _compile_errors(view)
    assert errors
    _assert_marked(errors, "domain", STAGE_ORDER)
    _assert_clears_at(_naming(errors, READ, f"'{STATE}'", "context policy"), None)
    assert (
        service.get_elicitation(session_id)["pending_preview"]["validation"]["compile_errors"]
        == errors
    )


# === Criterion 2: the last stage blocks on everything ======================================


def test_every_compile_error_at_the_last_stage_is_blocking(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 2."""
    _, view = _run(service, "final-faults-still-present")
    _assert_clears_at(_compile_errors(view), None)


# === Criteria 3 to 6: cleared at domain ======================================================


@pytest.mark.parametrize(
    ("name", "kind", "code"),
    [(name, kind, code) for name, pairs in CRITERION_3.items() for kind, code in pairs],
)
def test_an_undeclared_state_or_artifact_access_clears_at_domain(
    service: GenesisService,  # noqa: F811
    name: str,
    kind: str,
    code: str,
) -> None:
    """Criterion 3: ``reads``/``writes`` of ``states``/``artifacts`` the domain does
    not declare yet, at openness and at theory."""
    _, view = _run(service, name)
    found = [
        error
        for error in _with_code(_compile_errors(view), code)
        if str(error.get("path", "")).endswith(f"/{kind}")
        and NOT_DECLARED in str(error.get("message", ""))
    ]
    _assert_clears_at(found, "domain")


@pytest.mark.parametrize("name", ["openness-policy-read", "theory-policy-read"])
def test_a_read_the_policy_does_not_admit_clears_at_domain(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 4."""
    _, view = _run(service, name)
    _assert_clears_at(
        _naming(_compile_errors(view), READ, f"'{STATE}'", PROCESS, "context policy"), "domain"
    )


@pytest.mark.parametrize(
    "name", ["theory-feedback-no-policy", "theory-feedback-policy-without-slot"]
)
def test_a_feedback_slot_the_policy_lacks_clears_at_domain(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 5: and it is not listed in ``compile_warnings``."""
    _, view = _run(service, name)
    _assert_clears_at(_naming(_compile_errors(view), FEEDBACK_POLICY, SLOT, POLICY), "domain")
    assert _with_code(_compile_warnings(view), FEEDBACK_POLICY) == [], _compile_warnings(view)


@pytest.mark.parametrize(
    ("name", "parameter"),
    [
        ("openness-parameter-context", "context.data.ticks"),
        ("openness-parameter-inputs", "inputs.article"),
        ("theory-parameter-context", "context.data.ticks"),
        ("theory-parameter-inputs", "inputs.article"),
    ],
)
def test_an_undeclared_context_or_input_parameter_clears_at_domain(
    service: GenesisService,  # noqa: F811
    name: str,
    parameter: str,
) -> None:
    """Criterion 6."""
    _, view = _run(service, name)
    _assert_clears_at(_naming(_compile_errors(view), PARAMETER, f"'{parameter}'"), "domain")


# === Criterion 7: domain is the deadline ======================================================


@pytest.mark.parametrize(
    ("name", "codes"),
    [
        ("domain-faults-still-present", (READ, WRITE, PARAMETER, FEEDBACK_POLICY)),
        ("domain-policy-read", (READ,)),
        ("final-faults-still-present", (READ, FEEDBACK_POLICY)),
    ],
)
def test_a_fault_still_present_at_domain_or_later_is_blocking(
    service: GenesisService,  # noqa: F811
    name: str,
    codes: tuple[str, ...],
) -> None:
    """Criterion 7: each named code is present and every such entry is blocking."""
    _, view = _run(service, name)
    errors = _compile_errors(view)
    for code in codes:
        assert _with_code(errors, code), (code, errors)
    _assert_clears_at(_with_code(errors, READ, WRITE, PARAMETER, FEEDBACK_POLICY), None)


# === Criterion 8: end to end ===================================================================

DEFERRED_BY_DOMAIN = ((READ, f"'{STATE}'"), (WRITE, f"'{STATE}'"), (FEEDBACK_POLICY, SLOT))


def test_the_faults_marked_for_domain_are_gone_after_domain(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 8: marked ``clears_at: domain`` at openness and theory; the domain
    proposal declaring ``ticks`` and allowing the read and the slot clears them."""
    AgentScriptedProvider.forbid = True
    session_id = _start_agent(service, STUDY)
    _propose(service, session_id, list(STAGE_PATCHES["study-foundation"]))
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    view = _propose(service, session_id, _state_read_write())
    for code, word in DEFERRED_BY_DOMAIN[:2]:
        _assert_clears_at(_naming(_compile_errors(view), code, word), "domain")
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    view = _propose(service, session_id, _theory_feedback())
    for code, word in DEFERRED_BY_DOMAIN:
        _assert_clears_at(_naming(_compile_errors(view), code, word), "domain")
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    view = _propose(service, session_id, _domain([STATE, f"feedback.{SLOT}"]))
    errors = _compile_errors(view)
    for code, word in DEFERRED_BY_DOMAIN:
        assert _naming(errors, code, word) == [], errors
    _assert_marked(errors, "domain", STAGE_ORDER)
    assert AgentScriptedProvider.calls == []


# === Criterion 9: declaration shape and statement block now ===================================


def test_a_malformed_declaration_is_blocking_at_openness(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 9: ``parameters`` given as a mapping."""
    _, view = _run(service, "openness-declaration-invalid")
    _assert_clears_at(_naming(_compile_errors(view), INVALID_DECLARATION, "parameters"), None)


def test_an_unstated_declaration_is_blocking_at_openness(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 9: and it is still in ``validation.errors``."""
    _, view = _run(service, "openness-declaration-unstated")
    _assert_clears_at(_naming(_compile_errors(view), UNSTATED, "evidence_refs"), None)
    assert _naming(list(_validation(view).get("errors") or []), UNSTATED, "evidence_refs")


# === Criterion 10: the dependency section, then the section ====================================


@pytest.mark.parametrize("name", ["openness-operations", "theory-operations"])
def test_an_operation_fault_with_a_domain_dependency_clears_at_domain(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 10: an openness path, ``dependency_section: domain``."""
    _, view = _run(service, name)
    _assert_clears_at(_with_code(_compile_errors(view), OPERATION_READ), "domain")


@pytest.mark.parametrize(
    ("name", "code", "stage"),
    [
        # ``dependency_section: domain`` under an openness path.
        ("openness-state-read-write", REF_CONTEXT_POLICY, "domain"),
        ("theory-state-read-write", REF_CONTEXT_POLICY, "domain"),
        # ``dependency_section: schemas``, which experiment design owns.
        ("openness-operations", REF_SCHEMA, "experiment-design"),
    ],
)
def test_the_compiler_dependency_section_names_the_clearing_stage(
    service: GenesisService,  # noqa: F811
    name: str,
    code: str,
    stage: str,
) -> None:
    """Criterion 10, rule 2, beside the operation fault."""
    _, view = _run(service, name)
    _assert_clears_at(_with_code(_compile_errors(view), code), stage)


def test_a_dependency_on_a_reached_stage_blocks_under_a_later_section(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 10: a theory feedback whose target is no process carries
    ``dependency_section: openness``; at openness it is blocking although
    ``/theory`` is a later stage's section. Its undeclared source, with
    ``dependency_section: domain``, clears at domain."""
    _, view = _run(service, "openness-dependency-reached")
    errors = _compile_errors(view)
    _assert_clears_at(_naming(errors, FEEDBACK_CONTEXT, "is not a declared process"), None)
    _assert_clears_at(_naming(errors, FEEDBACK_CONTEXT, "not declared in the domain"), "domain")


def test_a_fault_in_a_later_section_clears_at_its_owner(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 10, rule 3: an ``/outcomes`` fault with no dependency, previewed at
    domain, clears at experiment design."""
    _, view = _run(service, "domain-later-section")
    _assert_clears_at(_with_code(_compile_errors(view), OUTCOME_SOURCE), "experiment-design")


@pytest.mark.parametrize(
    ("name", "code"),
    [
        # An ``/openness`` fault with no dependency, previewed at theory.
        ("theory-earlier-section", REF_PROMPT),
        # ``dependency_section: domain`` previewed at domain.
        ("domain-faults-still-present", REF_CONTEXT_POLICY),
    ],
)
def test_a_fault_in_a_reached_section_is_blocking(
    service: GenesisService,  # noqa: F811
    name: str,
    code: str,
) -> None:
    """Criterion 10: a fault the previewed or an earlier stage owns is blocking."""
    _, view = _run(service, name)
    _assert_clears_at(_with_code(_compile_errors(view), code), None)


# === Criterion 11: compile_warnings, less the deferred entries =================================


def _base() -> dict[str, Any]:
    return json.loads(BASE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_compile_warnings_are_the_base_less_the_deferred(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 11: same entries, ``owned_by`` and order as on the base, less every
    entry whose compile error is marked ``blocking: false``; none added."""
    _, view = _run(service, name)
    errors = _compile_errors(view)
    for error in errors:
        assert isinstance(error.get("blocking"), bool), error
    deferred = {_key(error) for error in errors if error["blocking"] is False}
    expected = [
        warning
        for warning in _base()["scenarios"][name]["compile_warnings"]
        if _key(warning) not in deferred
    ]
    assert _compile_warnings(view) == expected


def test_a_malformed_declaration_stays_out_of_compile_warnings(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11(a): blocking, and not in ``compile_warnings``, as today."""
    _, view = _run(service, "openness-declaration-invalid")
    _assert_clears_at(_with_code(_compile_errors(view), INVALID_DECLARATION), None)
    assert _with_code(_compile_warnings(view), INVALID_DECLARATION) == []


def test_a_deferred_operation_fault_leaves_compile_warnings(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11(b)."""
    _, view = _run(service, "openness-operations")
    assert _with_code(_compile_errors(view), OPERATION_READ)
    assert _with_code(_compile_warnings(view), OPERATION_READ) == [], _compile_warnings(view)


def test_a_deferred_feedback_fault_leaves_compile_warnings(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11(c)."""
    _, view = _run(service, "theory-feedback-no-policy")
    assert _with_code(_compile_errors(view), FEEDBACK_POLICY)
    assert _with_code(_compile_warnings(view), FEEDBACK_POLICY) == [], _compile_warnings(view)


def test_a_blocking_fault_in_an_earlier_section_stays_in_compile_warnings(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11(d): ``REF_PROMPT`` under ``/openness``, previewed at theory."""
    _, view = _run(service, "theory-earlier-section")
    _assert_clears_at(_with_code(_compile_errors(view), REF_PROMPT), None)
    kept = _with_code(_compile_warnings(view), REF_PROMPT)
    assert kept and all(warning.get("owned_by") == "openness" for warning in kept), kept


# === Criterion 11a: the recorded workflow decides ===============================================


def test_a_session_on_workflow_one_is_marked_by_its_stages(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 11a: a session that recorded the 1.0 workflow."""
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    AgentScriptedProvider.forbid = True
    session_id = _start_agent(service, STUDY)
    stored = service._elicitation_engine.require_session(session_id)
    stored.workflow_version = "1.0"
    service._elicitation_store.put(stored)
    assert service.get_elicitation(session_id)["workflow_version"] == "1.0"
    workflow = WorkflowRegistry(REPO / "workflows", checklist_ids=known_checklist_ids()).get(
        "three-layer-study", "1.0"
    )
    stages = tuple(stage.id for stage in workflow.stages)

    _propose(service, session_id, list(STAGE_PATCHES["study-foundation"]))
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = _propose(service, session_id, _state_read_write())
    errors = _compile_errors(view)
    assert errors
    _assert_marked(errors, "openness", stages)
    _assert_clears_at(_naming(errors, READ, f"'{STATE}'", NOT_DECLARED), "domain")
    assert service.get_elicitation(session_id)["workflow_version"] == "1.0"


# === Criteria 12 and 13: nothing else changes (pins of the base) ===============================


def _approval(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    try:
        approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    except ValueError as refused:
        return {"approved": False, "message": str(refused)}
    stage_status = {stage: approved["stages"][stage]["status"] for stage in STAGE_ORDER}
    return {"approved": True, "message": None, "stages": stage_status}


def _snapshot(service: GenesisService, name: str) -> dict[str, Any]:  # noqa: F811
    """What criteria 12 and 13 compare: a scenario's preview and its approval."""
    session_id, view = _run(service, name)
    validation = _validation(view)
    return {
        "stage": SCENARIOS[name].stage,
        "errors": list(validation.get("errors") or []),
        "warnings": list(validation.get("warnings") or []),
        "compile_errors": [
            {key: error.get(key) for key in FIELDS} for error in _compile_errors(view)
        ],
        "compile_warnings": _compile_warnings(view),
        "approval": _approval(service, session_id),
    }


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_errors_warnings_and_approval_are_as_on_the_base(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 12."""
    snapshot = _snapshot(service, name)
    base = _base()["scenarios"][name]
    assert snapshot["errors"] == base["errors"]
    assert snapshot["warnings"] == base["warnings"]
    assert snapshot["approval"] == base["approval"]


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_compile_error_fields_and_order_are_as_on_the_base(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 13: code, path, source_file and message, in order."""
    snapshot = _snapshot(service, name)
    assert snapshot["compile_errors"] == _base()["scenarios"][name]["compile_errors"]


def _build_hash(service: GenesisService) -> str:  # noqa: F811
    shutil.copytree(CLICKBAIT, service.workspace / "clickbait")
    build = service.compile_study("clickbait", "builds/clickbait")
    path = Path(build["path"])
    path = path if path.is_absolute() else service.resolve_path(path)
    return str(json.loads((path / "build_manifest.json").read_text())["build_hash"])


def test_the_clickbait_build_hash_is_as_on_the_base(service: GenesisService) -> None:  # noqa: F811
    """Criterion 13: ``compile_study`` of the existing clickbait fixture."""
    assert _build_hash(service) == _base()["clickbait_build_hash"]


# === Criterion 14: the documentation =============================================================


def _sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    return [sentence.lower() for sentence in re.split(r"(?<=[.;])\s+(?=[A-Z*`(])", flat)]


def _says_the_mark(text: str) -> list[str]:
    """What is missing from ``text`` among criterion 14's statements."""
    sentences = _sentences(text)
    missing = []
    if not any("blocking" in s and "compile" in s for s in sentences):
        missing.append("each compile error carries `blocking`")
    if not any("clears_at" in s and "stage" in s for s in sentences):
        missing.append("`clears_at` names the later stage that clears it")
    if not any(
        "domain" in s and re.search(r"\bstates?\b|\bartifacts?\b", s) and re.search(r"read|writ", s)
        for s in sentences
    ):
        missing.append("an undeclared state or artifact read or write is cleared at domain")
    if not any("feedback" in s and "domain" in s for s in sentences):
        missing.append("a theory feedback slot is cleared at domain")
    if not any(
        "approv" in s
        and re.search(r"changes no|does not change|do not change|never changes|not change", s)
        for s in sentences
    ):
        missing.append("the mark changes no approval")
    return missing


def _section(text: str, start: str) -> str:
    begin = text.index(start)
    ends = [
        position
        for marker in ("\n## ", "\n### ", "\n# ")
        if (position := text.find(marker, begin + len(start))) != -1
    ]
    return text[begin : min(ends) if ends else None]


def test_the_readme_says_what_the_mark_means() -> None:
    """Criterion 14: README Part 1's agent-mode authoring section, which holds the
    paragraph "Package code is proposed at the `openness` stage"."""
    text = README.read_text(encoding="utf-8")
    section = _section(text, "### Authoring through an elicitation session in agent mode")
    assert "Package code is proposed at the `openness` stage" in section
    assert _says_the_mark(section) == []


def test_the_architecture_page_says_what_the_mark_means() -> None:
    """Criterion 14: one paragraph of the architecture page says all of it."""
    text = read_private(ARCHITECTURE)
    paragraphs = [paragraph for paragraph in text.split("\n\n") if "clears_at" in paragraph]
    assert paragraphs, "no paragraph names clears_at"
    gaps = [_says_the_mark(paragraph) for paragraph in paragraphs]
    assert any(gap == [] for gap in gaps), gaps
