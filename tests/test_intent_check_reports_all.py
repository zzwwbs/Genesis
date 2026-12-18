"""Issue #261: the intent check asks for every finding in one response.

Finding Z of the 2026-12-07 guided recheck: the experiment-design draft had
three slips against the researcher's answers, all present in the first draft,
yet each preview reported exactly one of them. The shared task said "For each
declaration under review, decide one of:" and nothing asked for every finding
in one response, so a reader that stopped at its first finding met the task as
written. The consuming side (``parse_intent_findings``, the service, the UI)
already carries every finding.

The fix is one fixed paragraph in the shared task, between the decision list
and "Report ONLY these two". These tests pin its text, its place, that it is the
only change to any request's bytes, and that a multi-finding reply reaches the
preview whole.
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

INTENT_HEADING = "# What the researcher said, in their own words"
TASK_HEADING = "# Your task"

#: The paragraph the Issue fixes, as one line.
PARAGRAPH = (
    "Review every declaration under review before you answer, and report every "
    "contradicted and every unsupported declaration in this one response, not only "
    "the first you find. The researcher fixes them together, and a finding left for "
    "a later preview costs them another round."
)
#: The same paragraph as the new digests assume it sits in ``_TASK``: wrapped at
#: 78 columns like the paragraphs around it (``textwrap.fill(PARAGRAPH, 78)``).
WRAPPED_PARAGRAPH = (
    "Review every declaration under review before you answer, and report every\n"
    "contradicted and every unsupported declaration in this one response, not only\n"
    "the first you find. The researcher fixes them together, and a finding left for\n"
    "a later preview costs them another round."
)
#: The paragraph Issue #271 adds directly after this one, wrapped the same way.
#: The tests below that pin what follows this paragraph, or compare with the
#: b9c5e2f digests, were updated on purpose by Issue #271 to account for it.
PARAGRAPH_271 = (
    "Then go the other way. Take each statement the researcher made in a turn of "
    "the stage under review, one at a time, and check that the declarations under "
    "review carry it. A field, a grouping, a condition or a value the researcher "
    "stated that the draft leaves out, or carries only in part, is contradicted: "
    "quote the statement, and give as the declaration the path of the section that "
    "should carry it."
)
WRAPPED_PARAGRAPH_271 = textwrap.fill(PARAGRAPH_271, 78)
DECISION_LIST_END = "it should be recorded as an assumption, not asserted."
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

#: The request digests at b9c5e2f, before the paragraph. Kept here as literals:
#: the shared constants are updated by this Issue, and removing the paragraph
#: from a new request must give these back.
B9C5E2F_INTENT_SHA256 = "ec216d5510fb49aa3c53e005c3699ab0cc408289d6ae18e5499a9da882c943a6"
B9C5E2F_DOMAIN_2_0_INTENT_SHA256 = (
    "c1c93e82f81c0d1edf8b7a4133ccf437097d872475dd023b8fba6d5ee670770a"
)

TWO_ASSUMPTIONS = [
    {"target": "/domain/states/0", "statement": "Repost counts start at zero."},
    {"target": "/domain/updates", "statement": "Concern is never decremented."},
]

# The three experiment-design slips of the 2026-12-07 recheck, as one reply.
SLIP_MAXIMUM = {
    "verdict": "unsupported",
    "declaration": "/experiment/measures/concern/maximum",
    "researcher_said": None,
    "draft_says": "maximum: 10",
    "consequence": "concern is clipped at 10, a bound the researcher never set",
}
SLIP_REACTED_TO = {
    "verdict": "unsupported",
    "declaration": "/experiment/outputs/action/fields",
    "researcher_said": None,
    "draft_says": "no field names the post the action reacted to",
    "consequence": "an action cannot be traced back to the post it answered",
}
SLIP_ACTIONS = {
    "verdict": "contradicted",
    "declaration": "/experiment/outputs/action/enum",
    "researcher_said": "each agent can like, repost, reply or ignore",
    "draft_says": "enum: [like, repost]",
    "consequence": "agents can never reply or ignore, so those outcomes are never measured",
}
THREE_SLIPS = [SLIP_MAXIMUM, SLIP_REACTED_TO, SLIP_ACTIONS]


# --- readers ------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _task(request: str) -> str:
    return request[request.index(f"\n{TASK_HEADING}\n") :]


def _stage_text(version: str) -> str:
    stage = WorkflowRegistry(WORKFLOWS).get("three-layer-study", version).stage("domain")
    return str(stage.intent_check or "")


def _build(*extra: Any, **keywords: Any) -> str:
    from genesis.intent_check import assemble_intent_request

    return assemble_intent_request(*FIXED_INTENT_INPUTS, *extra, **keywords)


_PARAGRAPH_WITH_SEPARATOR = re.compile(
    r"\n\n" + r"\s+".join(re.escape(word) for word in PARAGRAPH.split())
)


def _without_paragraph(request: str) -> str:
    """The request with the paragraph and the blank line before it removed."""
    stripped, count = _PARAGRAPH_WITH_SEPARATOR.subn("", request)
    assert count == 1, "the paragraph is not in the request exactly once"
    return stripped


_PARAGRAPH_271_WITH_SEPARATOR = re.compile(
    r"\n\n" + r"\s+".join(re.escape(word) for word in PARAGRAPH_271.split())
)


def _without_both_paragraphs(request: str) -> str:
    """The request without this Issue's paragraph nor Issue #271's, each with the
    blank line before it: the request as it was at b9c5e2f."""
    stripped, count = _PARAGRAPH_271_WITH_SEPARATOR.subn("", request)
    assert count == 1, "the Issue #271 paragraph is not in the request exactly once"
    return _without_paragraph(stripped)


STAGE_TEXTS = pytest.mark.parametrize("version", [None, "2.0"], ids=["no-stage-text", "domain-2-0"])


# --- criterion 1: the task asks for every finding -----------------------------------


def test_the_task_carries_the_paragraph_exactly_once() -> None:
    request = _build()
    assert _collapsed(request).count(PARAGRAPH) == 1, request
    assert _collapsed(_task(request)).count(PARAGRAPH) == 1, _task(request)


# --- criterion 2: where it sits -----------------------------------------------------


@STAGE_TEXTS
@pytest.mark.parametrize("assumed", [False, True], ids=["no-assumptions", "assumptions"])
def test_the_paragraph_sits_between_the_decision_list_and_report_only(
    version: str | None, assumed: bool
) -> None:
    text = _stage_text(version) if version else ""
    request = _build(text, TWO_ASSUMPTIONS) if assumed else _build(text)
    task = _collapsed(_task(request))
    assert task.count(PARAGRAPH) == 1, task
    position = task.index(PARAGRAPH)
    assert task.index(DECISION_LIST_END) < position < task.index(REPORT_ONLY)


@STAGE_TEXTS
def test_the_paragraph_is_its_own_paragraph(version: str | None) -> None:
    """One blank line on each side: after the decision list, before Issue #271's paragraph.

    Updated on purpose by Issue #271: its paragraph now sits between this one and
    Report ONLY, with one blank line on each side.
    """
    text = _stage_text(version) if version else ""
    task = _task(_build(text))
    expected = (
        f"{DECISION_LIST_END}\n\n{WRAPPED_PARAGRAPH}\n\n{WRAPPED_PARAGRAPH_271}\n\n{REPORT_ONLY}"
    )
    assert task.count(expected) == 1, task


# --- criterion 3: the assumptions sentence keeps its place ---------------------------


@STAGE_TEXTS
def test_the_assumptions_sentence_still_follows_report_only(version: str | None) -> None:
    text = _stage_text(version) if version else ""
    task = _collapsed(_task(_build(text, TWO_ASSUMPTIONS)))
    assert task.count(ASSUMPTIONS_SENTENCE) == 1, task
    sentence = task.index(ASSUMPTIONS_SENTENCE)
    assert task.index(PARAGRAPH) < task.index(REPORT_ONLY)
    assert task.index(NOTHING_QUALIFIES) < sentence < task.index(RETURN_EXACTLY)


# --- criterion 4: nothing else changed ----------------------------------------------


def test_without_the_paragraph_the_request_is_the_one_at_b9c5e2f() -> None:
    # Updated on purpose by Issue #271: its paragraph is removed as well.
    assert _sha(_without_both_paragraphs(_build())) == B9C5E2F_INTENT_SHA256


def test_without_the_paragraph_the_2_0_domain_request_is_the_one_at_b9c5e2f() -> None:
    request = _build(_stage_text("2.0"))
    # Updated on purpose by Issue #271: its paragraph is removed as well.
    assert _sha(_without_both_paragraphs(request)) == B9C5E2F_DOMAIN_2_0_INTENT_SHA256


@STAGE_TEXTS
def test_with_assumptions_only_the_paragraph_is_added(version: str | None) -> None:
    """The assumptions sentence still lands before "Return exactly:" alone."""
    text = _stage_text(version) if version else ""
    plain = _without_paragraph(_build(text))
    assumed = _without_paragraph(_build(text, TWO_ASSUMPTIONS))
    # Updated on purpose by Issue #289: its checking sentence follows the exemption.
    sentence_removed = assumed.replace(
        f"{ASSUMPTIONS_SENTENCE}\n\n{CHECKED_SENTENCE_289}\n\n{RETURN_EXACTLY}", RETURN_EXACTLY
    )
    assert _task(sentence_removed) == _task(plain)


# --- criterion 7: the 1.0 domain request carries the same shared paragraph ----------


def test_a_1_0_domain_request_carries_the_shared_paragraph() -> None:
    request = _build(_stage_text("1.0"))
    task = _task(request)
    assert _collapsed(task).count(PARAGRAPH) == 1, task
    # The task is shared: the 1.0 request's task is the one every stage reads.
    assert task == _task(_build())


def test_a_1_0_domain_intent_request_sent_by_the_service_carries_the_paragraph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml  # type: ignore[import-untyped]

    from tests.test_domain_keeps_stated_updates import HEATWAVE, _is_intent

    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    fixture = yaml.safe_load(HEATWAVE.FIXTURE.read_text())
    service = HEATWAVE._service(tmp_path)
    provider = HEATWAVE.HeatwaveProvider(fixture)
    service._elicitation_provider = (  # type: ignore[method-assign]
        lambda _profile_id, **_kwargs: provider
    )
    try:
        session, _attempts, preview = HEATWAVE._drive(service, fixture, stop_stage="domain")
        assert preview is not None
        assert session["workflow_version"] == "1.0"
        requests = [prompt for prompt in provider.requests if _is_intent(prompt, "domain")]
        assert requests, "no domain intent request was sent"
        for request in requests:
            assert _collapsed(_task(request)).count(PARAGRAPH) == 1, request
    finally:
        service.close()


# --- criterion 6: the preview shows every finding -----------------------------------


class ThreeFindingProvider(StageScriptedProvider):
    """Scripted drafting, and an intent reader that reports three slips at once."""

    intent_prompts: list[str] = []

    def generate(self, request: Any) -> ProviderResponse:
        if INTENT_HEADING not in request.prompt:
            return super().generate(request)
        type(self).intent_prompts.append(request.prompt)
        text = _json.dumps({"findings": THREE_SLIPS})
        return ProviderResponse(text, "scripted", "m", "req-intent")


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", ThreeFindingProvider)
    monkeypatch.setattr(ThreeFindingProvider, "intent_prompts", [])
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
    genesis.create_specification({"id": "intent-study", "title": "Start", "description": "draft"})
    return genesis


def _drafted(service: GenesisService) -> str:
    started = service.start_elicitation(
        {"specification_id": "intent-study", "model_profile_id": "assistant"}
    )
    session_id = str(started["session_id"])
    _answer(service, session_id)
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    return session_id


def _check(service: GenesisService, session_id: str) -> dict[str, Any]:
    return dict(service.get_elicitation(session_id)["pending_preview"]["intent_check"])


def test_a_three_finding_reply_reaches_the_preview_whole(service: GenesisService) -> None:
    from genesis.intent_check import finding_id

    session_id = _drafted(service)
    check = _check(service, session_id)
    assert check["status"] == "ok"
    findings = check["findings"]
    assert len(findings) == 3, findings
    assert findings[0]["verdict"] == "contradicted"
    assert findings[0]["declaration"] == SLIP_ACTIONS["declaration"]
    assert sorted(item["declaration"] for item in findings) == sorted(
        slip["declaration"] for slip in THREE_SLIPS
    )
    assert [item["verdict"] for item in findings[1:]] == ["unsupported", "unsupported"]
    ids = [item["id"] for item in findings]
    assert len(set(ids)) == 3, ids
    # The ids are those of the reply, which the request does not enter into.
    assert sorted(ids) == sorted(finding_id(slip) for slip in THREE_SLIPS)

    with pytest.raises(ValueError) as raised:
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    message = str(raised.value)
    assert message.startswith("INTENT_UNACKNOWLEDGED"), message
    assert findings[0]["id"] in message

    view = service.approve_elicitation_stage(
        session_id, approved_by="researcher", acknowledged_findings=[findings[0]["id"]]
    )
    assert view["stages"]["study-foundation"]["status"] == "approved"


def test_the_request_the_service_sends_asks_for_every_finding(service: GenesisService) -> None:
    _drafted(service)
    [request] = ThreeFindingProvider.intent_prompts
    assert _collapsed(_task(request)).count(PARAGRAPH) == 1, request
