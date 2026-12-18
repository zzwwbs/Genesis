"""The 2.0 drafting prompts keep a factor the researcher named.

Issue #191 (slice ``drafting-prompts-keep-design``, finding J of the 2026-12-02
guided recheck). The experiment-design preview refused the factor
``warning-timing`` with ``FACTOR_UNREAD``; the redraft deleted the factor and
declared two bare conditions. On the base no experiment-design or
study-foundation request of a 2.0 session tells the assistant never to remove
or rename a named factor to clear an error, nor what clears such an error.

Each criterion holds for BOTH requests of its stage: the evaluation request
(``ElicitationAssistant.assemble_evaluation_request``) and the draft request
(``GenesisService._assemble_draft_request``), built as
``tests/test_guided_prompts_wire_the_study.py`` builds them, with no provider
call. Phrases are matched by that module's ``_normalise``/``_missing``:
case-insensitive, ignoring backticks, asterisks, YAML comment markers and line
breaks.

Experiment design (criterion 1)
  keep-factor: "never remove or rename a factor", "to clear an error",
               "FACTOR_UNREAD", "bare conditions"
Study foundation (criterion 2)
  keep-factor: "never remove or rename a factor", "to clear an error"
1.0 (criterion 3): a 1.0 session's experiment-design requests carry none of
  the new phrases.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

TESTS = Path(__file__).resolve().parent
WORKFLOWS = TESTS.parent / "workflows"
WORKFLOW_ID = "three-layer-study"

EXPERIMENT_PHRASES: tuple[str, ...] = (
    "never remove or rename a factor",
    "to clear an error",
    "FACTOR_UNREAD",
    "bare conditions",
)
FOUNDATION_PHRASES: tuple[str, ...] = (
    "never remove or rename a factor",
    "to clear an error",
)
NEW_PHRASES: tuple[str, ...] = (
    "never remove or rename a factor",
    "to clear an error",
)


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its matching helpers are the same ones."""
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_keep_design_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GUIDED = _load_test_module("test_guided_prompts_wire_the_study")
_normalise = GUIDED._normalise
_missing = GUIDED._missing


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from genesis.service import GenesisService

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


def _requests(service: Any, stage_id: str, version: str | None = None) -> dict[str, str]:
    """Build the evaluation and the draft request of one stage, with no provider call.

    ``version`` None is the shipped (latest, 2.0) package; "1.0" is the kept one.
    """
    from genesis.elicitation import (
        ElicitationAssistant,
        ElicitationTurn,
        WorkflowRegistry,
        known_checklist_ids,
    )

    session = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    stored = service._elicitation_engine.require_session(session["session_id"])
    workflow = WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        WORKFLOW_ID, version
    )
    stored.workflow_version = workflow.version
    stored.current_stage = stage_id
    stored.turns = [
        ElicitationTurn(
            id=1,
            stage_id=stage_id,
            question="Opening question?",
            answer="A researcher answer for this stage.",
        )
    ]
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


# --- Criterion 1: experiment design keeps a named factor ------------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_experiment_design_requests_say_never_remove_a_named_factor_to_clear_an_error(
    service: Any, kind: str
) -> None:
    requests = _requests(service, "experiment-design")
    missing = _missing(requests[kind], EXPERIMENT_PHRASES)
    assert not missing, f"2.0 experiment-design {kind} request lacks: {missing}"


# --- Criterion 2: study foundation keeps a named factor -------------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_study_foundation_requests_say_never_remove_a_named_factor_to_clear_an_error(
    service: Any, kind: str
) -> None:
    requests = _requests(service, "study-foundation")
    missing = _missing(requests[kind], FOUNDATION_PHRASES)
    assert not missing, f"2.0 study-foundation {kind} request lacks: {missing}"


# --- Criterion 3: a 1.0 session is served its kept text --------------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_a_1_0_experiment_design_request_carries_none_of_the_new_phrases(
    service: Any, kind: str
) -> None:
    requests = _requests(service, "experiment-design", "1.0")
    normalised = _normalise(requests[kind])
    present = [phrase for phrase in NEW_PHRASES if _normalise(phrase) in normalised]
    assert not present, f"1.0 experiment-design {kind} request carries: {present}"
