"""An assumption buys an exemption only when it is true (Issue #289).

Findings BF and BC of the 2026-12-08 and 2026-12-07 guided rechecks. Openness
recorded rules the researcher left out as "assumed as external platform
distribution", and experiment design recorded that a channel breakdown "requires
multi-attribute slicing" when it is a grouping on a field. Since Issue #259 the
intent-check request shows the draft's assumptions, and its task told the reader
not to report an omission an assumption explains. Nothing asked whether the
assumption was true, so any assumption bought the exemption.

The task now carries two sentences whenever an assumption is shown: the
exemption, limited to a true limitation, and a sentence asking the reader to
check each assumption against the declarations and report a false one as
contradicted. The 2.0 openness drafting text says a rule left out is recorded as
not built. A request that shows no assumptions is byte-identical to before.

Entry points: ``assemble_intent_request`` (``genesis.intent_check``), the 2.0
workflow loaded through ``WorkflowRegistry``, and ``GenesisService`` with a
scripted drafting provider and a scripted intent reader. No provider is called.
"""

from __future__ import annotations

import hashlib
import json as _json
import re
from pathlib import Path
from typing import Any

import pytest

from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.test_domain_keeps_stated_updates import BASE_INTENT_SHA256, FIXED_INTENT_INPUTS
from tests.test_elicitation_approval import StageScriptedProvider, _answer
from tests.test_intent_check_knows_model_binding import (
    FIXED_PROFILE,
    MODEL_PROFILE_INTENT_SHA256,
)
from tests.test_intent_check_reads_assumptions import BASE_DOMAIN_2_0_INTENT_SHA256

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
README = REPO / "README.md"

INTENT_HEADING = "# What the researcher said, in their own words"
REVIEW_HEADING = "# Declarations under review (stage: "
TASK_HEADING = "# Your task"
ASSUMPTIONS_HEADING = "# What the draft records as assumptions"
RETURN_EXACTLY = "Return exactly:"
NOTHING_QUALIFIES = "If nothing qualifies, return an empty list."

#: Criterion 1, as the Issue states it.
TASK_SENTENCE = (
    'A limitation the draft states under "What the draft records as assumptions" '
    "is not a silent omission when it is true: do not report a declaration as "
    "contradicted or unsupported for leaving out what such an assumption truly says "
    "the draft cannot express."
)
#: Criterion 2, as the Issue states it.
CHECKED_SENTENCE = (
    "Check each assumption against the declarations as you check a declaration. An "
    "assumption that says the draft does something no declaration does, such as a "
    "rule supplied, performed or assumed outside the package, by the platform or at "
    "run time, is contradicted. So is an assumption that says something cannot be "
    "expressed when the draft expresses it, or expresses the same kind of thing for "
    "another case, such as a grouping on another field. Report it with the "
    "assumption's target as the declaration and the assumption, quoted, as draft_says."
)
#: The exemption sentence before this Issue, which no request may carry any more.
OLD_TASK_SENTENCE = (
    'A limitation the draft states under "What the draft records as assumptions" '
    "is not a silent omission: do not report a declaration as contradicted or "
    "unsupported for leaving out what such an assumption says the draft cannot express."
)
MODEL_PROFILE_SENTENCE = (
    "A model bound to the session's model profile, as stated under \"The session's "
    'model profile", is not a choice the drafter made unsupported: do not report it '
    "as unsupported. A model or profile the researcher named that the draft does not "
    "bind is still reported as contradicted."
)
#: Criterion 8, as the Issue states it.
OPENNESS_SENTENCE = (
    "When the researcher leaves a rule out of the package, record an assumption that "
    "names the rule and says it is not built: no process performs it, and the study "
    "runs without it. Never record a left-out rule as supplied, performed or assumed "
    "elsewhere, such as externally, by the platform or at run time."
)

#: Finding BF's wording (docs/findings/2026-12-08-guided-clickbait-recheck.md).
BF_TARGET = "/openness/processes"
BF_STATEMENT = (
    "Feed distribution is omitted from openness processes and assumed as external "
    "platform distribution."
)
BF_ASSUMPTION = {"target": BF_TARGET, "statement": BF_STATEMENT}
BF_LINE = f"- {BF_TARGET}: {BF_STATEMENT}"

#: Finding BC's claim (docs/findings/2026-12-07-guided-clickbait.md).
BC_TARGET = "/experiment/outcomes"
BC_STATEMENT = (
    "A breakdown of engagement by channel requires multi-attribute slicing, which "
    "the outcome grammar cannot express, so it is left out."
)
BC_ASSUMPTION = {"target": BC_TARGET, "statement": BC_STATEMENT}
BC_LINE = f"- {BC_TARGET}: {BC_STATEMENT}"

TWO_ASSUMPTIONS = [
    {"target": "/domain/states/0", "statement": "Repost counts start at zero."},
    {"target": "/domain/updates", "statement": "Concern is never decremented."},
]

#: A left-out rule recorded as the criterion 8 sentence asks.
NOT_BUILT_STATEMENT = (
    "Leaderboard ranking is not built: no process performs it, and the study runs without it."
)
NOT_BUILT_ASSUMPTION = {"target": "/openness/processes", "statement": NOT_BUILT_STATEMENT}

#: The finding the scripted reader returns for BF's assumption (criterion 7).
BF_FINDING = {
    "verdict": "contradicted",
    "declaration": BF_TARGET,
    "researcher_said": None,
    "draft_says": BF_STATEMENT,
    "consequence": "nothing distributes the feed, so no agent sees a post",
}


# --- readers ------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _task(request: str) -> str:
    return request[request.index(f"\n{TASK_HEADING}\n") :]


def _workflow(version: str) -> Any:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    return WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        "three-layer-study", version
    )


def _domain_2_0_text() -> str:
    return str(_workflow("2.0").stage("domain").intent_check or "")


def _openness_instructions(version: str) -> str:
    return str(_workflow(version).stage("openness").instructions)


def _build(*extra: Any, **keywords: Any) -> str:
    from genesis.intent_check import assemble_intent_request

    return str(assemble_intent_request(*FIXED_INTENT_INPUTS, *extra, **keywords))


def _assumptions_paragraph(profiled: bool) -> str:
    """The exact bytes criterion 3 places before "Return exactly:"."""
    tail = f"{MODEL_PROFILE_SENTENCE}\n\n" if profiled else ""
    return f"{TASK_SENTENCE}\n\n{CHECKED_SENTENCE}\n\n{tail}{RETURN_EXACTLY}"


# --- criteria 1 and 2: the exact sentences -------------------------------------------


def test_the_exemption_sentence_is_the_criterion_1_text() -> None:
    from genesis import intent_check

    assert intent_check.ASSUMPTIONS_TASK_SENTENCE == TASK_SENTENCE
    request = _build("", TWO_ASSUMPTIONS)
    assert TASK_SENTENCE in _task(request), _task(request)
    assert OLD_TASK_SENTENCE not in request


def test_the_checking_sentence_is_the_criterion_2_text() -> None:
    from genesis import intent_check

    assert getattr(intent_check, "ASSUMPTIONS_CHECKED_SENTENCE", None) == CHECKED_SENTENCE
    request = _build("", TWO_ASSUMPTIONS)
    assert CHECKED_SENTENCE in _task(request), _task(request)


# --- criterion 3: where the two sentences sit ----------------------------------------


@pytest.mark.parametrize("profiled", [False, True], ids=["no-profile", "profile"])
@pytest.mark.parametrize("version", [None, "2.0"], ids=["no-stage-text", "domain-2-0"])
def test_both_sentences_sit_once_in_order_before_return_exactly(
    version: str | None, profiled: bool
) -> None:
    text = _domain_2_0_text() if version else ""
    keywords: dict[str, Any] = {"model_profile": FIXED_PROFILE} if profiled else {}
    request = _build(text, TWO_ASSUMPTIONS, **keywords)
    task = _task(request)
    assert request.count(TASK_SENTENCE) == 1, task
    assert request.count(CHECKED_SENTENCE) == 1, task
    assert task.count(_assumptions_paragraph(profiled)) == 1, task
    # The paragraph follows "If nothing qualifies" as a paragraph of its own.
    assert f"{NOTHING_QUALIFIES}\n\n{TASK_SENTENCE}\n\n" in task, task
    # Without the two sentences, the task is the one without assumptions.
    plain = _task(_build(text, **keywords))
    assert task.replace(f"{TASK_SENTENCE}\n\n{CHECKED_SENTENCE}\n\n", "", 1) == plain


ASSUMPTION_FREE = [
    pytest.param(None, id="none"),
    pytest.param([], id="empty-list"),
    pytest.param((), id="empty-tuple"),
    pytest.param([{"target": "/domain"}], id="no-statement"),
    pytest.param([{"target": "/domain", "statement": "  \n "}], id="blank-statement"),
    pytest.param(["a bare string", 42, None], id="not-mappings"),
]


@pytest.mark.parametrize("profiled", [False, True], ids=["no-profile", "profile"])
@pytest.mark.parametrize("assumptions", ASSUMPTION_FREE)
def test_neither_sentence_appears_without_a_shown_assumption(
    assumptions: Any, profiled: bool
) -> None:
    keywords: dict[str, Any] = {"model_profile": FIXED_PROFILE} if profiled else {}
    for text in ("", _domain_2_0_text()):
        request = _build(text, assumptions, **keywords)
        assert ASSUMPTIONS_HEADING not in request
        assert _collapsed(TASK_SENTENCE) not in _collapsed(request)
        assert _collapsed(CHECKED_SENTENCE) not in _collapsed(request)


# --- criterion 4: no assumptions, the bytes of today ---------------------------------


@pytest.mark.parametrize("assumptions", ASSUMPTION_FREE)
def test_a_request_without_assumptions_keeps_its_three_digests(assumptions: Any) -> None:
    assert _sha(_build("", assumptions)) == BASE_INTENT_SHA256
    assert _sha(_build(_domain_2_0_text(), assumptions)) == BASE_DOMAIN_2_0_INTENT_SHA256
    assert _sha(_build("", assumptions, model_profile=FIXED_PROFILE)) == (
        MODEL_PROFILE_INTENT_SHA256
    )


# --- criterion 5: regression, finding BF ---------------------------------------------


def test_bf_an_assumed_external_rule_is_put_to_the_check() -> None:
    request = _build("", [BF_ASSUMPTION])
    section = f"{ASSUMPTIONS_HEADING}\n\n{BF_LINE}\n\n"
    assert section in request, request
    task = _task(request)
    assert request.index(BF_LINE) < request.index(CHECKED_SENTENCE)
    assert task.count(CHECKED_SENTENCE) == 1, task
    assert OLD_TASK_SENTENCE not in request


# --- criterion 6: regression, finding BC ---------------------------------------------


def test_bc_a_claim_that_a_grouping_cannot_be_expressed_is_put_to_the_check() -> None:
    request = _build("", [BC_ASSUMPTION])
    assert f"{ASSUMPTIONS_HEADING}\n\n{BC_LINE}\n\n" in request, request
    task = _task(request)
    assert request.index(BC_LINE) < request.index(CHECKED_SENTENCE)
    assert task.count(CHECKED_SENTENCE) == 1, task
    # The sentence names the false impossibility claim and the grouping case.
    assert "cannot be expressed when the draft expresses it" in CHECKED_SENTENCE
    assert "such as a grouping on another field" in CHECKED_SENTENCE


# --- the service ---------------------------------------------------------------------


class BFReader(StageScriptedProvider):
    """Scripted drafting that records assumptions, and a scripted intent reader.

    Drafting and evaluation go to ``StageScriptedProvider``; each drafting request is
    captured, and the stage's patch gets the assumptions set for it. The intent
    reader captures each request and, for the openness stage, returns the findings
    set for it.
    """

    assumptions: dict[str, list[dict[str, Any]]] = {}
    openness_findings: list[dict[str, Any]] = []
    intent_prompts: list[str] = []
    draft_prompts: dict[str, list[str]] = {}

    def generate(self, request: Any) -> ProviderResponse:
        prompt = request.prompt
        if INTENT_HEADING in prompt:
            type(self).intent_prompts.append(prompt)
            is_openness = f"\n{REVIEW_HEADING}openness)\n" in prompt
            findings = list(type(self).openness_findings) if is_openness else []
            return ProviderResponse(
                _json.dumps({"findings": findings}), "scripted", "m", "req-intent"
            )
        response = super().generate(request)
        if "Evaluate the researcher's most recent answer" in prompt:
            return response
        payload = _json.loads(response.text)
        stage_id = payload["stage_id"]
        type(self).draft_prompts.setdefault(stage_id, []).append(prompt)
        payload["assumptions"] = list(type(self).assumptions.get(stage_id, []))
        text = _json.dumps(payload)
        return ProviderResponse(text, "scripted", "m", "req-1", parsed=_json.loads(text))


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", BFReader)
    monkeypatch.setattr(BFReader, "assumptions", {})
    monkeypatch.setattr(BFReader, "openness_findings", [])
    monkeypatch.setattr(BFReader, "intent_prompts", [])
    monkeypatch.setattr(BFReader, "draft_prompts", {})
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
    genesis.create_specification({"id": "bf-study", "title": "Start", "description": "d"})
    return genesis


def _previewed_openness(service: GenesisService) -> str:
    """A 2.0 session past study foundation, whose openness draft is previewed."""
    started = service.start_elicitation(
        {"specification_id": "bf-study", "model_profile_id": "assistant"}
    )
    session_id = str(started["session_id"])
    assert service.get_elicitation(session_id)["workflow_version"] == "2.0"
    _answer(service, session_id)
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    _answer(service, session_id, "Leave the leaderboard ranking out of the package.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    return session_id


def _openness_requests() -> list[str]:
    marker = f"\n{REVIEW_HEADING}openness)\n"
    return [prompt for prompt in BFReader.intent_prompts if marker in prompt]


# --- criterion 7: a false assumption, reported, blocks until acknowledged ------------


def test_a_contradicted_assumption_blocks_approval_until_acknowledged(
    service: GenesisService,
) -> None:
    from genesis.intent_check import finding_id

    BFReader.assumptions = {"openness": [BF_ASSUMPTION]}
    BFReader.openness_findings = [BF_FINDING]
    session_id = _previewed_openness(service)

    [request] = _openness_requests()
    assert BF_LINE in request
    task = _task(request)
    assert task.count(TASK_SENTENCE) == 1, task
    assert task.count(CHECKED_SENTENCE) == 1, task
    assert task.index(TASK_SENTENCE) < task.index(CHECKED_SENTENCE)

    check = dict(service.get_elicitation(session_id)["pending_preview"]["intent_check"])
    assert check["status"] == "ok", check
    [finding] = check["findings"]
    assert finding["verdict"] == "contradicted"
    assert finding["declaration"] == BF_TARGET
    assert finding["researcher_said"] is None
    assert finding["draft_says"] == BF_STATEMENT
    assert finding["id"] == finding_id(BF_FINDING)

    with pytest.raises(ValueError) as raised:
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    message = str(raised.value)
    assert message.startswith("INTENT_UNACKNOWLEDGED"), message
    assert finding["id"] in message

    view = service.approve_elicitation_stage(
        session_id, approved_by="researcher", acknowledged_findings=[finding["id"]]
    )
    assert view["stages"]["openness"]["status"] == "approved"


# --- criterion 8: the 2.0 openness drafting text ------------------------------------


#: Issue #295 appended the artifact_type sentence after the left-out-rule sentence.
ARTIFACT_TYPE_SENTENCE = (
    "Every artifact_type is a kebab-case id: lowercase letters and digits, beginning "
    "with a letter, in words joined by single hyphens, as in clickbait-assessment, "
    "never clickbait_assessment."
)


def test_the_2_0_openness_left_out_rule_sentence_is_followed_by_the_artifact_type_sentence() -> (
    None
):
    # Issue #295: this test replaces
    # ``test_the_2_0_openness_instructions_end_with_the_left_out_rule_sentence``, which
    # asserted ``text.endswith(OPENNESS_SENTENCE)``. The left-out-rule sentence still
    # appears once, and is now followed immediately by the artifact_type sentence.
    text = _collapsed(_openness_instructions("2.0"))
    assert text.count(OPENNESS_SENTENCE) == 1
    assert (OPENNESS_SENTENCE + " " + ARTIFACT_TYPE_SENTENCE) in text, text[-800:]


def test_the_existing_openness_phrases_are_still_present() -> None:
    text = _collapsed(_openness_instructions("2.0"))
    for phrase in (
        "from is a dotted path into the output",
        "say so instead of drafting an effect that cannot apply",
        "as needing code rather than drafting it as an executor",
        "parameters.reads_condition",
    ):
        assert phrase in text, phrase


def test_the_1_0_openness_instructions_do_not_carry_the_sentence() -> None:
    text = _collapsed(_openness_instructions("1.0"))
    assert "not built" not in text
    assert _collapsed(OPENNESS_SENTENCE) not in text


# --- criterion 9: the drafting text reaches the drafter, and its assumption the check --


def test_a_not_built_assumption_drafted_at_openness_reaches_the_intent_check(
    service: GenesisService,
) -> None:
    BFReader.assumptions = {"openness": [NOT_BUILT_ASSUMPTION]}
    session_id = _previewed_openness(service)

    drafts = BFReader.draft_prompts.get("openness", [])
    assert drafts, BFReader.draft_prompts.keys()
    assert _collapsed(drafts[-1]).count(OPENNESS_SENTENCE) == 1, drafts[-1]

    # The real draft path accepted the reply: the preview shows its assumption.
    preview = service.get_elicitation(session_id)["pending_preview"]
    assert NOT_BUILT_ASSUMPTION in list(preview["assumptions"]), preview["assumptions"]
    assert preview["intent_check"]["status"] == "ok", preview["intent_check"]

    [request] = _openness_requests()
    line = f"- {NOT_BUILT_ASSUMPTION['target']}: {NOT_BUILT_STATEMENT}"
    assert f"{ASSUMPTIONS_HEADING}\n\n{line}\n\n" in request, request
    assert _task(request).count(CHECKED_SENTENCE) == 1


# --- criterion 11: the README says what the check and the openness stage do ----------


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("`", "").replace("*", "")).lower()


def _part_2_line(start: str) -> str:
    part_2 = README.read_text().split("# Part 2", 1)[1]
    [line] = [line for line in part_2.splitlines() if line.strip().startswith(start)]
    return _normalised(line)


def test_readme_says_the_intent_check_reads_each_assumption_against_the_draft() -> None:
    paragraph = _part_2_line("The **Intent** check")
    assert "assumption" in paragraph, paragraph
    assert "cannot be expressed" in paragraph, paragraph
    sentences = [part for part in re.split(r"(?<=\.)\s", paragraph) if "assumption" in part]
    assert any("contradiction" in part for part in sentences), sentences


def test_readme_says_a_rule_left_out_at_openness_is_recorded_as_not_built() -> None:
    paragraph = _part_2_line("At the openness stage, approval also refuses")
    assert "not built" in paragraph, paragraph
    sentences = [part for part in re.split(r"(?<=\.)\s", paragraph) if "not built" in part]
    assert any("assumption" in part for part in sentences), sentences
