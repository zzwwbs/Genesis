"""The 2.0 drafting texts state a factor level's shape and an artifact_type's shape.

Issue #295 (the 2026-12-07 and 2026-12-08 guided clickbait tests): the first
study-foundation draft gave its factor levels as records (``{id: none, name:
...}``) and the first openness draft gave ``artifact_type: clickbait_assessment``.
The models refused both, as they should, and each refusal cost a second paid
provider call, because neither stage's drafting text said what shape the value
takes.

The fix is one sentence at the end of each of the two 2.0 stage ``instructions``.
These tests pin each sentence on its stage and on both requests that render it,
and check, through the real draft path with a scripted provider, that the shape
each sentence forbids is an invalid first attempt and the shape it gives is a
valid one. No real provider is called.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from genesis.elicitation import ElicitationAssistant, ElicitationTurn, WorkflowRegistry
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
FOUNDATION = "study-foundation"
OPENNESS = "openness"

#: Criterion 1, the end of the 2.0 study-foundation instructions.
LEVEL_SENTENCE = (
    "A factor's levels are plain values, each a string, a number or a boolean, as in "
    "levels: [none, penalty]; a level is never a record such as {id: none, name: No "
    "penalty}, and what each level means is said in the comparison objective, not in "
    "the level."
)

#: Criterion 2, the end of the 2.0 openness instructions.
ARTIFACT_TYPE_SENTENCE = (
    "Every artifact_type is a kebab-case id: lowercase letters and digits, beginning "
    "with a letter, in words joined by single hyphens, as in clickbait-assessment, "
    "never clickbait_assessment."
)

#: The left-out-rule sentence of Issue #289, now directly before criterion 2's.
LEFT_OUT_RULE_SENTENCE = (
    "When the researcher leaves a rule out of the package, record an assumption that "
    "names the rule and says it is not built: no process performs it, and the study "
    "runs without it. Never record a left-out rule as supplied, performed or assumed "
    "elsewhere, such as externally, by the platform or at run time."
)

SENTENCES = {FOUNDATION: LEVEL_SENTENCE, OPENNESS: ARTIFACT_TYPE_SENTENCE}

# Phrases the existing stage-text tests pin; the new sentences are appended after
# them, so each must still be there.
FOUNDATION_KEPT = (
    "draft one factor under /protocol/factors with a kebab-case id and its levels",
    "condition.factors.<id>",
    "An empty list is right only when the study compares nothing.",
    "Never remove or rename a factor the researcher named in order to clear an error",
)
OPENNESS_KEPT = (
    "from is a dotted path into the output",
    "say so instead of drafting an effect that cannot apply",
    "as needing code rather than drafting it as an executor",
    "parameters.reads_condition",
    LEFT_OUT_RULE_SENTENCE,
)


def _flat(text: str) -> str:
    """``text`` with every run of whitespace folded to one space."""
    return " ".join(text.split())


def _instructions(stage_id: str) -> str:
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID, "2.0")
    return _flat(workflow.stage(stage_id).instructions)


# --- criteria 1 and 2: each stage's instructions end with its sentence ------------------


@pytest.mark.parametrize("stage_id", [FOUNDATION, OPENNESS])
def test_the_2_0_instructions_end_with_the_shape_sentence_once(stage_id: str) -> None:
    instructions = _instructions(stage_id)
    sentence = _flat(SENTENCES[stage_id])
    assert instructions.count(sentence) == 1, (
        f"the {stage_id} shape sentence must appear exactly once"
    )
    assert instructions.endswith(sentence), instructions[-600:]


@pytest.mark.parametrize(
    "phrase", FOUNDATION_KEPT, ids=[f"phrase{n}" for n in range(len(FOUNDATION_KEPT))]
)
def test_the_study_foundation_instructions_keep_their_phrases(phrase: str) -> None:
    assert _flat(phrase) in _instructions(FOUNDATION)


@pytest.mark.parametrize(
    "phrase", OPENNESS_KEPT, ids=[f"phrase{n}" for n in range(len(OPENNESS_KEPT))]
)
def test_the_openness_instructions_keep_their_phrases(phrase: str) -> None:
    assert _flat(phrase) in _instructions(OPENNESS)


def test_the_left_out_rule_sentence_directly_precedes_the_artifact_type_sentence() -> None:
    instructions = _instructions(OPENNESS)
    assert instructions.count(_flat(LEFT_OUT_RULE_SENTENCE)) == 1
    pair = _flat(LEFT_OUT_RULE_SENTENCE + " " + ARTIFACT_TYPE_SENTENCE)
    assert instructions.endswith(pair), instructions[-800:]


# --- criterion 3: both requests of each stage carry its sentence ------------------------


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
    genesis.create_specification(
        {"id": "study", "title": "Clickbait study", "description": "draft"}
    )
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
    assert session["workflow_version"] == "2.0", session["workflow_version"]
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
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID, "2.0")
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


@pytest.mark.parametrize("kind", ["draft", "evaluation"])
@pytest.mark.parametrize("stage_id", [FOUNDATION, OPENNESS])
def test_the_2_0_requests_carry_the_shape_sentence(
    service: GenesisService, stage_id: str, kind: str
) -> None:
    request = _flat(_requests(service, stage_id)[kind])
    assert _flat(SENTENCES[stage_id]) in request, (
        f"the 2.0 {stage_id} {kind} request does not state the shape its drafts must take"
    )


# --- criterion 4: the real draft path, with a scripted provider -------------------------


def _load_test_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_shapes_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FACTOR_FIRST = _load_test_module("test_three_layer_study_2_0_drafts_the_factor_first")
HEATWAVE_2_0 = FACTOR_FIRST.HEATWAVE_2_0

RECORD_LEVELS = [{"id": "none", "name": "No penalty"}, {"id": "penalty", "name": "Penalty"}]
PLAIN_LEVELS = ["none", "penalty"]
HEATWAVE_ARTIFACT_TYPE = "post-record"
UNDERSCORE_TYPE = "clickbait_assessment"
KEBAB_TYPE = "clickbait-assessment"


class ShapeProvider(FACTOR_FIRST.HEATWAVE.HeatwaveProvider):  # type: ignore[name-defined,misc]
    """The heatwave script, except that the target stage's drafts come from a queue.

    Each draft request of ``stage_id`` takes the next operation list from
    ``drafts``; every other request is answered as the heatwave script answers it.
    """

    def __init__(
        self, fixture: dict[str, Any], stage_id: str, drafts: list[list[dict[str, Any]]]
    ) -> None:
        super().__init__(fixture)
        self.stage_id = stage_id
        self.drafts = list(drafts)

    def generate(self, request: Any) -> Any:
        prompt = request.prompt
        stage = re.search(r"Stage: .*\((.*)\)", prompt)
        if (
            not prompt.startswith("# What the researcher said")
            and "Evaluate the researcher's most recent answer" not in prompt
            and stage is not None
            and stage.group(1) == self.stage_id
        ):
            assert self.drafts, "the scripted drafter has no draft left"
            self.fixture["stages"][self.stage_id]["draft"] = self.drafts.pop(0)
        return super().generate(request)


def _foundation_draft(levels: list[Any]) -> list[dict[str, Any]]:
    fixture = yaml.safe_load(HEATWAVE_2_0.read_text())
    operations = copy.deepcopy(fixture["stages"][FOUNDATION]["draft"])
    factor = next(op for op in operations if op["path"] == "/protocol/factors")
    factor["value"][0]["levels"] = copy.deepcopy(levels)
    return list(operations)


def _rename(value: Any, old: str, new: str) -> Any:
    """``value`` with ``old`` renamed to ``new`` as an artifact type and in each reference."""
    if isinstance(value, dict):
        return {key: _rename(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [_rename(item, old, new) for item in value]
    if isinstance(value, str) and (value == old or value.startswith(old + ".")):
        return new + value[len(old) :]
    return value


def _openness_draft(artifact_type: str) -> list[dict[str, Any]]:
    """The heatwave openness draft with its artifact type renamed, its schema_ref kept."""
    fixture = yaml.safe_load(HEATWAVE_2_0.read_text())
    operations = copy.deepcopy(fixture["stages"][OPENNESS]["draft"])
    processes = next(op for op in operations if op["path"] == "/openness/processes")
    renamed = []
    for process in processes["value"]:
        outputs = process.get("outputs", [])
        process = _rename(
            {key: item for key, item in process.items() if key != "outputs"},
            HEATWAVE_ARTIFACT_TYPE,
            artifact_type,
        )
        process["outputs"] = [
            {
                **output,
                "artifact_type": artifact_type
                if output["artifact_type"] == HEATWAVE_ARTIFACT_TYPE
                else output["artifact_type"],
            }
            for output in outputs
        ]
        renamed.append(process)
    processes["value"] = renamed
    return list(operations)


def _draft_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage_id: str,
    drafts: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Run the 2.0 heatwave session to ``stage_id`` and draft it with ``drafts``."""
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    session = FACTOR_FIRST.Session(tmp_path / "workspace", yaml.safe_load(HEATWAVE_2_0.read_text()))
    session.provider = ShapeProvider(session.fixture, stage_id, drafts)
    session.open()
    try:
        view = session.start()
        assert view["workflow_version"] == "2.0", view["workflow_version"]
        session.approve_until(stage_id)
        assert session.view()["current_stage"] == stage_id
        session.answer_and_draft()
        assert not session.provider.drafts, "every scripted draft was requested"
        return list(session.view()["last_assistant_attempts"])
    finally:
        session.close()


def _statuses(attempts: list[dict[str, Any]]) -> list[tuple[int, str]]:
    return [(int(attempt["attempt"]), str(attempt["status"])) for attempt in attempts]


def test_a_study_foundation_draft_with_record_levels_is_an_invalid_first_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = _draft_attempts(
        tmp_path,
        monkeypatch,
        FOUNDATION,
        [_foundation_draft(RECORD_LEVELS), _foundation_draft(PLAIN_LEVELS)],
    )
    assert _statuses(attempts) == [(1, "invalid"), (2, "valid")], attempts
    assert "levels" in attempts[0]["error"], attempts[0]["error"]


def test_a_study_foundation_draft_with_plain_levels_is_valid_first_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = _draft_attempts(tmp_path, monkeypatch, FOUNDATION, [_foundation_draft(PLAIN_LEVELS)])
    assert _statuses(attempts) == [(1, "valid")], attempts


def test_an_openness_draft_with_an_underscore_artifact_type_is_an_invalid_first_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = _draft_attempts(
        tmp_path,
        monkeypatch,
        OPENNESS,
        [_openness_draft(UNDERSCORE_TYPE), _openness_draft(KEBAB_TYPE)],
    )
    assert _statuses(attempts) == [(1, "invalid"), (2, "valid")], attempts
    error = attempts[0]["error"]
    assert "artifact_type" in error, error
    assert "^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$" in error, error


def test_an_openness_draft_with_a_kebab_case_artifact_type_is_valid_first_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = _draft_attempts(tmp_path, monkeypatch, OPENNESS, [_openness_draft(KEBAB_TYPE)])
    assert _statuses(attempts) == [(1, "valid")], attempts
