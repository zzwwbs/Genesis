"""Issue #271: the intent check goes through each statement made for the stage.

Finding Z' of the second 2026-12-07 guided recheck: after Issue #261 asked for
every finding in one response, the first experiment-design preview still held
back three problems already in the draft, among them a reacted-to field the
researcher stated that the output schema left out. Every instruction of the
shared task walked from the draft's declarations to the turns, so a statement
the draft leaves out had no declaration to start from.

The fix is one fixed paragraph in the shared task, after the #261 paragraph and
before "Report ONLY these two". These tests pin its text, its place, that it is
the only change to any request's bytes (removing it gives back the request at
9aaa9e3), that the request the service sends for an experiment-design preview
carries it, and that an omission finding of the shape it asks for reaches the
preview and blocks approval until acknowledged.

Entry points: ``assemble_intent_request`` (``genesis.intent_check``), and
``GenesisService`` driven through answers, drafts, previews and approvals with
the scripted ``StageScriptedProvider``, whose received intent requests are read.
"""

from __future__ import annotations

import hashlib
import json as _json
import re
import textwrap
from pathlib import Path
from typing import Any

import pytest

from genesis.elicitation import WorkflowRegistry
from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.test_domain_keeps_stated_updates import FIXED_INTENT_INPUTS
from tests.test_elicitation_approval import StageScriptedProvider, _answer

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
DESIGN_STAGE = "experiment-design"
STAGES_BEFORE_DESIGN = ("study-foundation", "openness", "theory", "domain")

INTENT_HEADING = "# What the researcher said, in their own words"
REVIEW_HEADING = "# Declarations under review"
TASK_HEADING = "# Your task"

#: The paragraph the Issue fixes, as one line.
PARAGRAPH = (
    "Then go the other way. Take each statement the researcher made in a turn of "
    "the stage under review, one at a time, and check that the declarations under "
    "review carry it. A field, a grouping, a condition or a value the researcher "
    "stated that the draft leaves out, or carries only in part, is contradicted: "
    "quote the statement, and give as the declaration the path of the section that "
    "should carry it."
)
WRAPPED_PARAGRAPH = textwrap.fill(PARAGRAPH, 78)

#: The Issue #261 paragraph, as it sits in ``_TASK`` at 9aaa9e3.
PARAGRAPH_261_WRAPPED = (
    "Review every declaration under review before you answer, and report every\n"
    "contradicted and every unsupported declaration in this one response, not only\n"
    "the first you find. The researcher fixes them together, and a finding left for\n"
    "a later preview costs them another round."
)
REPORT_ONLY = "Report ONLY these two"
NOTHING_QUALIFIES = "If nothing qualifies, return an empty list."
RETURN_EXACTLY = "Return exactly:"
#: Updated on purpose by Issue #289: the exemption applies only to a true limitation.
ASSUMPTIONS_SENTENCE = (
    'A limitation the draft states under "What the draft records as assumptions" '
    "is not a silent omission when it is true: do not report a declaration as "
    "contradicted or unsupported for leaving out what such an assumption truly says "
    "the draft cannot express."
)
#: The exemption sentence before Issue #289, as it sat at 9aaa9e3.
ASSUMPTIONS_SENTENCE_BEFORE_289 = (
    'A limitation the draft states under "What the draft records as assumptions" '
    "is not a silent omission: do not report a declaration as contradicted or "
    "unsupported for leaving out what such an assumption says the draft cannot express."
)
#: Issue #289 adds this sentence after the one above, a blank line between them.
CHECKED_SENTENCE_289 = (
    "Check each assumption against the declarations as you check a declaration. An "
    "assumption that says the draft does something no declaration does, such as a "
    "rule supplied, performed or assumed outside the package, by the platform or at "
    "run time, is contradicted. So is an assumption that says something cannot be "
    "expressed when the draft expresses it, or expresses the same kind of thing for "
    "another case, such as a grouping on another field. Report it with the "
    "assumption's target as the declaration and the assumption, quoted, as draft_says."
)
MODEL_PROFILE_SENTENCE = (
    "A model bound to the session's model profile, as stated under \"The session's "
    'model profile", is not a choice the drafter made unsupported: do not report it '
    "as unsupported. A model or profile the researcher named that the draft does not "
    "bind is still reported as contradicted."
)

#: The same as ``FIXED_PROFILE`` in ``tests/test_intent_check_knows_model_binding.py``.
FIXED_PROFILE = {
    "id": "gemini-session",
    "provider": "openai-compatible",
    "model": "gemini-3.8-flash",
}
TWO_ASSUMPTIONS = [
    {"target": "/domain/states/0", "statement": "Repost counts start at zero."},
    {"target": "/domain/updates", "statement": "Concern is never decremented."},
]

#: Request digests at 9aaa9e3, before the paragraph. Kept here as literals: the
#: shared constants are updated by this Issue, and removing the paragraph from a
#: new request must give these back.
BASE_9AAA9E3_SHA256 = "2b000c1a530cdb2a7d39e0b0324c4d29c3ccb894ff019b776537ee86a8cddce0"
DOMAIN_2_0_9AAA9E3_SHA256 = "8d08a9368f2406693313812ebace6dc69a50aefb700123dcc298c15f3bfe41a0"
MODEL_PROFILE_9AAA9E3_SHA256 = "29142d7f9c57025eb81a9ea36feb24d7e66162f1b7101cfc85e0c3d92a3209b7"
#: Further 9aaa9e3 digests, computed by the Test Author with the code at 9aaa9e3,
#: so the guarantee is checked with assumptions and a model profile as well.
ASSUMPTIONS_9AAA9E3_SHA256 = "8e68b04239b99e5908b6228d505e561f0fe0042e4087b8153a1a9ada824627a0"
ASSUMPTIONS_PROFILE_9AAA9E3_SHA256 = (
    "05459de85074c3cb137cd1c1d2a2abc0d5ded8c64b7a70b16778214781f306d9"
)
DOMAIN_2_0_ASSUMPTIONS_PROFILE_9AAA9E3_SHA256 = (
    "88ce892a0d79c61558624f988b72c5ff30f2f59084a64ae80402b768142d2263"
)

#: What the researcher states in the experiment-design turn, and the field the
#: draft's output schema leaves out.
STATED_FIELD = "reacted_to_post_id"
DESIGN_ANSWER = (
    "Each action record must carry a reacted_to_post_id field naming the post the "
    "agent reacted to, and outcomes are grouped by phase and by condition."
)
OMISSION_FINDING = {
    "verdict": "contradicted",
    "declaration": "/experiment/outputs/action/fields",
    "researcher_said": "Each action record must carry a reacted_to_post_id field",
    "draft_says": "the action output schema has no reacted_to_post_id field",
    "consequence": "an action cannot be traced back to the post it reacted to",
}


# --- readers ------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _task(request: str) -> str:
    return request[request.index(f"\n{TASK_HEADING}\n") :]


def _stage_text(version: str) -> str:
    stage = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID, version).stage("domain")
    return str(stage.intent_check or "")


def _build(*extra: Any, **keywords: Any) -> str:
    from genesis.intent_check import assemble_intent_request

    return str(assemble_intent_request(*FIXED_INTENT_INPUTS, *extra, **keywords))


_PARAGRAPH_WITH_SEPARATOR = re.compile(
    r"\n\n" + r"\s+".join(re.escape(word) for word in PARAGRAPH.split())
)


def _without_paragraph(request: str) -> str:
    """The request with the new paragraph and the blank line before it removed."""
    stripped, count = _PARAGRAPH_WITH_SEPARATOR.subn("", request)
    assert count == 1, "the paragraph is not in the request exactly once"
    return stripped


STAGE_TEXTS = pytest.mark.parametrize(
    "version", [None, "2.0", "1.0"], ids=["no-stage-text", "domain-2-0", "domain-1-0"]
)


# --- criterion 1: the task checks each statement ------------------------------------


def test_the_task_carries_the_paragraph_exactly_once() -> None:
    request = _build()
    assert _collapsed(request).count(PARAGRAPH) == 1, request
    assert _collapsed(_task(request)).count(PARAGRAPH) == 1, _task(request)


# --- criterion 2: wrapped, and where it sits ----------------------------------------


@STAGE_TEXTS
def test_the_paragraph_follows_the_261_paragraph_and_precedes_report_only(
    version: str | None,
) -> None:
    text = _stage_text(version) if version else ""
    task = _task(_build(text))
    expected = f"{PARAGRAPH_261_WRAPPED}\n\n{WRAPPED_PARAGRAPH}\n\n{REPORT_ONLY}"
    assert task.count(expected) == 1, task


# --- criterion 3: the assumptions and model-profile sentences keep their place -------


@pytest.mark.parametrize("version", [None, "2.0"], ids=["no-stage-text", "domain-2-0"])
def test_the_two_exception_sentences_keep_their_place_and_order(version: str | None) -> None:
    text = _stage_text(version) if version else ""
    task = _collapsed(_task(_build(text, TWO_ASSUMPTIONS, model_profile=FIXED_PROFILE)))
    assert task.count(PARAGRAPH) == 1, task
    assert task.index(PARAGRAPH) < task.index(REPORT_ONLY)
    assert task.count(ASSUMPTIONS_SENTENCE) == 1, task
    assert task.count(MODEL_PROFILE_SENTENCE) == 1, task
    assumptions = task.index(ASSUMPTIONS_SENTENCE)
    profile = task.index(MODEL_PROFILE_SENTENCE)
    assert task.index(NOTHING_QUALIFIES) < assumptions < profile < task.index(RETURN_EXACTLY)
    # Issue #289: its checking sentence sits between the two exception sentences.
    assert task.count(CHECKED_SENTENCE_289) == 1, task
    assert assumptions < task.index(CHECKED_SENTENCE_289) < profile


# --- criterion 4: nothing else changed ----------------------------------------------


def test_without_the_paragraph_the_request_is_the_one_at_9aaa9e3() -> None:
    assert _sha(_without_paragraph(_build())) == BASE_9AAA9E3_SHA256


def test_without_the_paragraph_the_2_0_domain_request_is_the_one_at_9aaa9e3() -> None:
    request = _build(_stage_text("2.0"))
    assert _sha(_without_paragraph(request)) == DOMAIN_2_0_9AAA9E3_SHA256


def test_without_the_paragraph_the_model_profile_request_is_the_one_at_9aaa9e3() -> None:
    request = _build(model_profile=FIXED_PROFILE)
    assert _sha(_without_paragraph(request)) == MODEL_PROFILE_9AAA9E3_SHA256


def test_without_the_paragraph_the_1_0_domain_request_is_the_one_at_9aaa9e3() -> None:
    request = _build(_stage_text("1.0"))
    assert _sha(_without_paragraph(request)) == BASE_9AAA9E3_SHA256


@pytest.mark.parametrize(
    ("version", "profiled", "digest"),
    [
        (None, False, ASSUMPTIONS_9AAA9E3_SHA256),
        (None, True, ASSUMPTIONS_PROFILE_9AAA9E3_SHA256),
        ("2.0", True, DOMAIN_2_0_ASSUMPTIONS_PROFILE_9AAA9E3_SHA256),
    ],
    ids=["assumptions", "assumptions-profile", "domain-2-0-assumptions-profile"],
)
def test_with_assumptions_and_a_profile_only_the_paragraph_is_added(
    version: str | None, profiled: bool, digest: str
) -> None:
    text = _stage_text(version) if version else ""
    keywords: dict[str, Any] = {"model_profile": FIXED_PROFILE} if profiled else {}
    request = _build(text, TWO_ASSUMPTIONS, **keywords)
    # Updated on purpose by Issue #289, which changes the exemption sentence and adds
    # the checking sentence after it. Undoing that change gives back the request at
    # 9aaa9e3 plus this paragraph, so the digests above are kept unchanged.
    assert request.count(f"{ASSUMPTIONS_SENTENCE}\n\n{CHECKED_SENTENCE_289}\n\n") == 1
    request = request.replace(
        f"{ASSUMPTIONS_SENTENCE}\n\n{CHECKED_SENTENCE_289}\n\n",
        f"{ASSUMPTIONS_SENTENCE_BEFORE_289}\n\n",
        1,
    )
    assert _sha(_without_paragraph(request)) == digest


# --- criteria 6 and 7: the service ----------------------------------------------------


class OmissionReader(StageScriptedProvider):
    """Scripted drafting, and an intent reader that reports one omission finding."""

    intent_prompts: list[str] = []

    def generate(self, request: Any) -> ProviderResponse:
        if INTENT_HEADING not in request.prompt:
            return super().generate(request)
        type(self).intent_prompts.append(request.prompt)
        is_design = f"\n{REVIEW_HEADING} (stage: {DESIGN_STAGE})\n" in request.prompt
        findings = [OMISSION_FINDING] if is_design else []
        text = _json.dumps({"findings": findings})
        return ProviderResponse(text, "scripted", "m", "req-intent")


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", OmissionReader)
    monkeypatch.setattr(OmissionReader, "intent_prompts", [])
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": "statement-study", "title": "Start", "description": "d"})
    return genesis


def _previewed_design(service: GenesisService) -> str:
    """A 2.0 session approved up to experiment design, whose draft is previewed."""
    started = service.start_elicitation(
        {"specification_id": "statement-study", "model_profile_id": "assistant"}
    )
    session_id = str(started["session_id"])
    assert service.get_elicitation(session_id)["workflow_version"] == "2.0"
    for stage in STAGES_BEFORE_DESIGN:
        assert service.get_elicitation(session_id)["current_stage"] == stage
        _answer(service, session_id, f"What I say for {stage}.")
        service.draft_elicitation(session_id)
        service.preview_elicitation_stage(session_id)
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert service.get_elicitation(session_id)["current_stage"] == DESIGN_STAGE
    _answer(service, session_id, DESIGN_ANSWER)
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    return session_id


def _design_requests() -> list[str]:
    marker = f"\n{REVIEW_HEADING} (stage: {DESIGN_STAGE})\n"
    return [prompt for prompt in OmissionReader.intent_prompts if marker in prompt]


def _under_review(request: str) -> str:
    start = request.index(f"{REVIEW_HEADING} (stage: {DESIGN_STAGE})")
    end = request.index("\n# ", start + 1)
    return request[start:end]


def test_the_experiment_design_request_the_service_sends_checks_each_statement(
    service: GenesisService,
) -> None:
    _previewed_design(service)
    [request] = _design_requests()
    # The draft's output schema leaves the stated field out.
    assert STATED_FIELD not in _under_review(request), _under_review(request)
    assert _collapsed(_task(request)).count(PARAGRAPH) == 1, request
    # The stage's own turn is labelled as the declarations under review are.
    stage_turns = re.findall(rf"### turn \d+ \(stage: {re.escape(DESIGN_STAGE)}\)\n(.*)", request)
    assert stage_turns == [DESIGN_ANSWER], request
    assert request.count(f"{REVIEW_HEADING} (stage: {DESIGN_STAGE})") == 1


def test_an_omission_finding_reaches_the_preview_and_blocks_approval(
    service: GenesisService,
) -> None:
    from genesis.intent_check import finding_id

    session_id = _previewed_design(service)
    check = dict(service.get_elicitation(session_id)["pending_preview"]["intent_check"])
    assert check["status"] == "ok", check
    [finding] = check["findings"]
    assert finding["verdict"] == "contradicted"
    assert finding["declaration"] == OMISSION_FINDING["declaration"]
    assert finding["researcher_said"] == OMISSION_FINDING["researcher_said"]
    assert finding["draft_says"] == OMISSION_FINDING["draft_says"]
    assert finding["id"] == finding_id(OMISSION_FINDING)

    with pytest.raises(ValueError) as raised:
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    message = str(raised.value)
    assert message.startswith("INTENT_UNACKNOWLEDGED"), message
    assert finding["id"] in message

    view = service.approve_elicitation_stage(
        session_id, approved_by="researcher", acknowledged_findings=[finding["id"]]
    )
    assert view["stages"][DESIGN_STAGE]["status"] == "approved"
