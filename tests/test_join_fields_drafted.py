"""The experiment-design drafting text asks for the actor and phase fields in each schema.

Issue #291 (finding BD of the 2026-12-07 and 2026-12-08 guided clickbait tests):
openness declared outputs with ``actor_fields`` and ``phase_fields`` such as
``creator_id`` and ``phase``, and the first experiment-design draft gave the
matching closed schemas without those properties. The preview refused each one
with ``OUTPUT_ENGINE_FIELD_INVALID`` ("schema '<ref>' has no field '<name>'"),
because the experiment-design stage text asked for "complete output schemas" and
said nothing about the fields openness named.

The fix is one sentence at the end of the 2.0 experiment-design stage
``instructions``. These tests pin that sentence on the stage, on both requests
that render it, and check that a schema written as the sentence says is the one
the compiler accepts.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.elicitation import ElicitationAssistant, ElicitationTurn, WorkflowRegistry
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
STAGE_ID = "experiment-design"
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"

JOIN_FIELDS_SENTENCE = (
    "Every field an output names in actor_fields or phase_fields is a property of that "
    "output's schema, the schema its schema_ref names: give each actor field type string "
    "and each phase field type integer. The engine writes these fields and outcomes join "
    "on them, so a schema that lacks one is refused at the preview."
)

# Phrases the existing experiment-design stage-text tests rely on; the new sentence
# is appended after them, so each must still be there.
KEPT_PHRASES = (
    "complete output schemas",
    "Ask which approved site reads each factor",
    "Do NOT elicit operational settings",
    "Experiment design does not declare, rename or remove a factor",
    "Never declare bare conditions in place of a factor the researcher named.",
)


def _flat(text: str) -> str:
    """``text`` with every run of whitespace folded to one space."""
    return " ".join(text.split())


def _instructions() -> str:
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID)
    return _flat(workflow.stage(STAGE_ID).instructions)


# --- criterion 1: the stage instructions end with the sentence ---------------------------


def test_experiment_design_instructions_end_with_the_join_fields_sentence() -> None:
    instructions = _instructions()
    sentence = _flat(JOIN_FIELDS_SENTENCE)
    assert instructions.count(sentence) == 1, "the join-fields sentence must appear exactly once"
    assert instructions.endswith(sentence), "the join-fields sentence must end the instructions"


@pytest.mark.parametrize(
    "phrase", KEPT_PHRASES, ids=[f"phrase{n}" for n in range(len(KEPT_PHRASES))]
)
def test_experiment_design_instructions_keep_their_existing_phrases(phrase: str) -> None:
    assert _flat(phrase) in _instructions()


# --- criterion 2: both experiment-design requests carry it (regression for BD) -----------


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


@pytest.mark.parametrize("kind", ["draft", "evaluation"])
def test_experiment_design_requests_carry_the_join_fields_sentence(
    service: GenesisService, kind: str
) -> None:
    request = _flat(_requests(service, STAGE_ID)[kind])
    assert _flat(JOIN_FIELDS_SENTENCE) in request, (
        f"the experiment-design {kind} request does not say that an actor_fields or "
        "phase_fields field belongs in the output's schema"
    )


# --- criterion 3: a schema drafted as the sentence says is the one the preview accepts ---


def _engine_field_messages(package: Path, build: Path) -> list[str]:
    """The OUTPUT_ENGINE_FIELD_INVALID messages the real compiler gives for ``package``."""
    try:
        StudyCompiler(package).compile(build)
    except ValidationIssue as refused:
        return [
            str(issue.message)
            for issue in refused.issues
            if str(issue.code) == "OUTPUT_ENGINE_FIELD_INVALID"
        ]
    return []


def _closed_schema(fields: dict[str, Any]) -> dict[str, Any]:
    properties = {"title": {"type": "string"}, **fields}
    return {
        "type": "object",
        "properties": properties,
        "required": ["title"],
        "additionalProperties": False,
    }


def _package(
    tmp_path: Path, output: dict[str, Any], schema: dict[str, Any], **process: Any
) -> Path:
    """The clickbait mini package with the article-title output and schema replaced."""
    package = tmp_path / "package"
    shutil.copytree(MINI, package)
    openness_path = package / "openness.yaml"
    openness = yaml.safe_load(openness_path.read_text())
    writer = next(p for p in openness["processes"] if p["id"] == "write-article")
    writer["outputs"] = [
        {"artifact_type": "article-title", "schema_ref": "article-title", **output},
        {"artifact_type": "article-body", "schema_ref": "article-body"},
    ]
    writer.update(process)
    openness_path.write_text(yaml.safe_dump(openness, sort_keys=False))
    (package / "schemas" / "article-title.yaml").write_text(yaml.safe_dump(schema, sort_keys=False))
    return package


LIST_FORM = {"actor_fields": ["author_id"], "phase_fields": ["phase"]}
AS_THE_SENTENCE_SAYS = {"author_id": {"type": "string"}, "phase": {"type": "integer"}}


def test_preview_refuses_a_closed_schema_without_the_join_fields(tmp_path: Path) -> None:
    package = _package(tmp_path, LIST_FORM, _closed_schema({}))
    messages = _engine_field_messages(package, tmp_path / "build")
    assert "schema 'article-title' has no field 'author_id'" in messages, messages
    assert "schema 'article-title' has no field 'phase'" in messages, messages


def test_preview_accepts_the_schema_the_sentence_asks_for(tmp_path: Path) -> None:
    package = _package(tmp_path, LIST_FORM, _closed_schema(AS_THE_SENTENCE_SAYS))
    assert _engine_field_messages(package, tmp_path / "build") == []


def test_preview_accepts_the_mapping_form_when_the_schema_follows_the_sentence(
    tmp_path: Path,
) -> None:
    paired_actors = {
        "fan_out": True,
        "source": "population.creators",
        "id_field": "id",
        "role": "user",
        "per": {
            "source": "clicks.${actor}.opened",
            "id_field": "article_id",
            "role": "opened-article",
        },
    }
    output = {
        "actor_fields": {"user_id": "user", "article_id": "opened-article"},
        "phase_fields": ["phase"],
    }
    fields = {
        "user_id": {"type": "string"},
        "article_id": {"type": "string"},
        "phase": {"type": "integer"},
    }
    package = _package(tmp_path, output, _closed_schema(fields), actors=paired_actors)
    assert _engine_field_messages(package, tmp_path / "build") == []

    # The same paired output against a schema that lacks the fields is refused,
    # so the acceptance above is the check passing rather than being skipped.
    refused = _package(tmp_path / "refused", output, _closed_schema({}), actors=paired_actors)
    messages = _engine_field_messages(refused, tmp_path / "refused-build")
    assert "schema 'article-title' has no field 'user_id'" in messages, messages
    assert "schema 'article-title' has no field 'article_id'" in messages, messages
