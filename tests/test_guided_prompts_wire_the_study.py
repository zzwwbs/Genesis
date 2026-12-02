"""The guided openness, domain and experiment-design stages ask for the study's wiring.

Issue #155 (findings F and I of the 2026-11-30 authoring recheck): every stage
drafted validly, but the drafts did not connect, because no prompt asked what
each process reads and from where, which state it writes, how each read state is
seeded, or which site reads each factor.

Each question must reach BOTH requests of its stage: the evaluation request
(``ElicitationAssistant.assemble_evaluation_request``) and the draft request
(``GenesisService._assemble_draft_request``). A question carried only in
``critical_decisions`` reaches the evaluation request and not the draft.

The tests pin distinctive phrases. Matching is case-insensitive, ignores
backticks, asterisks, YAML comment markers and line breaks, and treats a
typographic apostrophe as a plain one. Every phrase of a group must appear in
the request:

Openness
  read-source:  "through its context_policy", "artifact named in inputs"
  producer:     "must be produced by a declared process", "producer"
  writes:       "which declared state", "state_effects"
Domain
  seeding:      "how it is seeded", "inline initial", "initialization source",
                "a process that writes it"
  empty-initial: "empty initial", "only for state that a process fills"
  treatment-gate: "each treatment changes", "condition.factors.<factor id>",
                "available_when", "availability", "allow",
                "factor id from the researcher's answers"
Experiment design
  factor-site:  "which approved site reads each factor"
  factor-ids:   "factor id", "equal to the ids those sites read"
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from genesis.elicitation import ElicitationAssistant, ElicitationTurn, WorkflowRegistry
from genesis.service import GenesisService

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
WORKFLOW_ID = "three-layer-study"

OPENNESS_QUESTIONS: dict[str, tuple[str, ...]] = {
    "read-source": ("through its context_policy", "artifact named in inputs"),
    "producer": ("must be produced by a declared process", "producer"),
    "writes": ("which declared state", "state_effects"),
}
DOMAIN_QUESTIONS: dict[str, tuple[str, ...]] = {
    "seeding": (
        "how it is seeded",
        "inline initial",
        "initialization source",
        "a process that writes it",
    ),
    "empty-initial": ("empty initial", "only for state that a process fills"),
    "treatment-gate": (
        "each treatment changes",
        "condition.factors.<factor id>",
        "available_when",
        "availability",
        "allow",
        "factor id from the researcher's answers",
    ),
}
EXPERIMENT_QUESTIONS: dict[str, tuple[str, ...]] = {
    "factor-site": ("which approved site reads each factor",),
    "factor-ids": ("factor id", "equal to the ids those sites read"),
}

# Phrases specific to the new questions, none of which a study-foundation or
# theory request carries outside the shared instructions.md.
DISTINCTIVE_PHRASES: tuple[str, ...] = (
    "through its context_policy",
    "artifact named in inputs",
    "must be produced by a declared process",
    "which declared state",
    "how it is seeded",
    "inline initial",
    "initialization source",
    "a process that writes it",
    "empty initial",
    "only for state that a process fills",
    "each treatment changes",
    "condition.factors.<factor id>",
    "factor id from the researcher's answers",
    "which approved site reads each factor",
    "equal to the ids those sites read",
)

# The critical decisions of the three stages as they are before this slice:
# their ids and required flags must not change, and none is added as required (criterion 5).
EXPECTED_DECISIONS: dict[str, list[tuple[str, bool]]] = {
    "openness": [
        ("open-processes", True),
        ("actors-and-triggers", True),
        ("information-context", True),
        ("outputs-and-consumers", True),
        ("executor-bindings", True),
        ("trace-and-retry", True),
    ],
    "domain": [
        ("actors-and-population", True),
        ("process-state", True),
        ("artifacts-and-lifecycle", True),
        ("visibility-and-availability", True),
        ("updates-and-mechanisms", True),
        ("initialization-and-provenance", True),
    ],
    "experiment-design": [
        ("time-and-termination", True),
        ("conditions-and-interventions", True),
        ("randomness-and-matching", True),
        ("model-and-schema-freezing", True),
        ("outcome-plan", True),
    ],
}


def _normalise(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        while stripped.startswith("#"):
            stripped = stripped[1:].strip()
        lines.append(stripped)
    joined = " ".join(lines)
    joined = joined.replace("`", "").replace("*", "")
    joined = joined.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", joined).lower()


def _missing(text: str, phrases: tuple[str, ...]) -> list[str]:
    normalised = _normalise(text)
    return [phrase for phrase in phrases if _normalise(phrase) not in normalised]


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "scripted-model",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": "study", "title": "Heatwave study", "description": "draft"})
    return genesis


def _requests(service: GenesisService, stage_id: str) -> dict[str, str]:
    """Build the evaluation and the draft request of one stage, with no provider call."""
    session = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    stored = service._elicitation_engine.require_session(session["session_id"])
    stored.current_stage = stage_id
    stored.turns = [
        ElicitationTurn(
            id=1,
            stage_id=stage_id,
            question="Opening question?",
            answer="A researcher answer for this stage.",
        )
    ]
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID)
    stage = workflow.stage(stage_id)
    evaluation = ElicitationAssistant().assemble_evaluation_request(
        workflow,
        stage,
        stored,
        pending_answer="Another researcher answer.",
        clarification_state={"turns_used": 1, "turns_remaining": 5},
    )
    draft = service._assemble_draft_request(stored, workflow, stage)
    return {"evaluation": evaluation, "draft": draft}


def _cases(questions: dict[str, tuple[str, ...]]) -> list:
    return [
        pytest.param(kind, group, id=f"{kind}-{group}")
        for kind in ("evaluation", "draft")
        for group in questions
    ]


@pytest.mark.parametrize(("kind", "group"), _cases(OPENNESS_QUESTIONS))
def test_openness_requests_ask_what_each_process_reads_and_writes(
    service: GenesisService, kind: str, group: str
) -> None:
    request = _requests(service, "openness")[kind]
    missing = _missing(request, OPENNESS_QUESTIONS[group])
    assert not missing, f"openness {kind} request lacks {group} phrases: {missing}"


@pytest.mark.parametrize(("kind", "group"), _cases(DOMAIN_QUESTIONS))
def test_domain_requests_ask_how_read_state_is_seeded_and_where_treatments_gate(
    service: GenesisService, kind: str, group: str
) -> None:
    request = _requests(service, "domain")[kind]
    missing = _missing(request, DOMAIN_QUESTIONS[group])
    assert not missing, f"domain {kind} request lacks {group} phrases: {missing}"


@pytest.mark.parametrize(("kind", "group"), _cases(EXPERIMENT_QUESTIONS))
def test_experiment_design_requests_ask_which_site_reads_each_factor(
    service: GenesisService, kind: str, group: str
) -> None:
    request = _requests(service, "experiment-design")[kind]
    missing = _missing(request, EXPERIMENT_QUESTIONS[group])
    assert not missing, f"experiment-design {kind} request lacks {group} phrases: {missing}"


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
@pytest.mark.parametrize("stage_id", ["study-foundation", "theory"])
def test_foundation_and_theory_requests_carry_no_wiring_question(
    service: GenesisService, stage_id: str, kind: str
) -> None:
    request = _requests(service, stage_id)[kind]
    shared = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID).instructions_text().strip()
    assert shared in request
    stage_only = _normalise(request.replace(shared, ""))
    present = [phrase for phrase in DISTINCTIVE_PHRASES if _normalise(phrase) in stage_only]
    assert not present, f"{stage_id} {kind} request carries wiring phrases: {present}"


def test_wiring_stages_keep_their_decision_ids_and_required_flags() -> None:
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID)
    for stage_id, expected in EXPECTED_DECISIONS.items():
        stage = workflow.stage(stage_id)
        actual = {decision.id: decision.required for decision in stage.critical_decisions}
        for decision_id, required in expected:
            assert actual.get(decision_id) is required, (stage_id, decision_id)
        added = set(actual) - {decision_id for decision_id, _ in expected}
        assert not [decision_id for decision_id in added if actual[decision_id]], (
            f"{stage_id} gained a required decision: {sorted(added)}"
        )
