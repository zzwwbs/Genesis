"""The intent check reads the draft's recorded assumptions (Issue #259).

Finding Y of the 2026-12-07 guided recheck: the intent check reported the
openness draft ``contradicted`` for leaving out a repost-count state effect
"without indicating that the grammar cannot express it", while the same draft's
``assumptions`` said exactly that. The request was built from the preview's YAML
alone, so the reader never saw what the draft had recorded.

The request now carries the draft's assumptions in a section of its own, and the
task tells the reader that a limitation stated there is not a silent omission.
A request with no assumptions to show is byte-identical to the request before.

Entry points: ``assemble_intent_request`` (``genesis.intent_check``) and
``GenesisService`` with its elicitation calls, a scripted drafting provider and a
scripted intent reader that captures the request. No provider is called.
"""

from __future__ import annotations

import hashlib
import json as _json
from pathlib import Path
from typing import Any

import pytest

from genesis.elicitation import WorkflowRegistry
from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.test_domain_keeps_stated_updates import BASE_INTENT_SHA256, FIXED_INTENT_INPUTS
from tests.test_elicitation_approval import StageScriptedProvider, _answer

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"

INTENT_HEADING = "# What the researcher said, in their own words"
REVIEW_HEADING = "# Declarations under review (stage: "
APPROVED_HEADING = "# Declarations already approved in other layers"
TASK_HEADING = "# Your task"
ASSUMPTIONS_HEADING = "# What the draft records as assumptions"
BASE_SECTIONS = [INTENT_HEADING, REVIEW_HEADING, APPROVED_HEADING, TASK_HEADING]
#: Updated on purpose by Issue #289: the exemption applies only to a true limitation.
SENTENCE = (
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
REPORT_ONLY = "Report ONLY these two"
RETURN_EXACTLY = "Return exactly:"

#: sha256 of ``assemble_intent_request(*FIXED_INTENT_INPUTS, <2.0 domain intent_check>)``.
#: Computed at fe9e6b1 and updated on purpose by Issue #261 for the paragraph added to
#: the shared task; without that paragraph the digest is the earlier
#: c1c93e82f81c0d1edf8b7a4133ccf437097d872475dd023b8fba6d5ee670770a. Updated on
#: purpose again by Issue #271 for the paragraph it adds to the shared task; without
#: that paragraph the digest is the 9aaa9e3 one,
#: 8d08a9368f2406693313812ebace6dc69a50aefb700123dcc298c15f3bfe41a0.
BASE_DOMAIN_2_0_INTENT_SHA256 = "a966e585b1136a0c565b893679d6b09b9def673fa1a5fd0f73aac99378aacb28"

FINDING_Y_TARGET = "/openness/processes/0/state_effects"
FINDING_Y_STATEMENT = (
    "The repost-count increment cannot be expressed in the state effect grammar "
    "because 'increment' does not support targeting arbitrary dynamically referenced "
    "entities (the only supported key is the literal 'actor')"
)

TWO_ASSUMPTIONS = [
    {"target": "  /domain/states/0  ", "statement": "  Repost counts start at zero.\n"},
    {"target": "/domain/updates", "statement": "Concern is never decremented."},
]
TWO_LINES = [
    "- /domain/states/0: Repost counts start at zero.",
    "- /domain/updates: Concern is never decremented.",
]


# --- readers ------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _section_headings(request: str) -> list[str]:
    """The request's section headings: a ``# `` line followed by a blank line."""
    lines = request.splitlines()
    return [
        line
        for index, line in enumerate(lines)
        if line.startswith("# ") and index + 1 < len(lines) and not lines[index + 1].strip()
    ]


def _task(request: str) -> str:
    return request[request.index(f"\n{TASK_HEADING}\n") :]


def _domain_2_0_text() -> str:
    return WorkflowRegistry(WORKFLOWS).get("three-layer-study", "2.0").stage("domain").intent_check


def _build(*extra: Any, **keywords: Any) -> str:
    from genesis.intent_check import assemble_intent_request

    return assemble_intent_request(*FIXED_INTENT_INPUTS, *extra, **keywords)


# --- criterion 1: the section -------------------------------------------------------


def test_the_assumptions_section_lists_each_assumption_in_order_after_the_draft() -> None:
    base = _build()
    request = _build("", TWO_ASSUMPTIONS)
    section = f"{ASSUMPTIONS_HEADING}\n\n" + "\n".join(TWO_LINES) + "\n\n"
    assert section in request, request
    assert request.count(ASSUMPTIONS_HEADING) == 1
    # Directly after the draft under review: everything before the new section is
    # the base request up to the approved layers, byte for byte.
    head = request[: request.index(ASSUMPTIONS_HEADING)]
    assert head == base[: base.index(APPROVED_HEADING)]
    # And the approved layers follow the section at once.
    assert request[len(head) + len(section) :].startswith(f"{APPROVED_HEADING}\n\n")
    headings = _section_headings(request)
    assert headings.index(ASSUMPTIONS_HEADING) == 2, headings


def test_the_assumptions_keyword_renders_the_same_section() -> None:
    request = _build(assumptions=TWO_ASSUMPTIONS)
    assert f"{ASSUMPTIONS_HEADING}\n\n" + "\n".join(TWO_LINES) + "\n\n" in request


def test_the_section_follows_the_draft_when_the_stage_has_its_own_text() -> None:
    stage_text = _domain_2_0_text()
    assert stage_text.strip()
    request = _build(stage_text, TWO_ASSUMPTIONS)
    headings = _section_headings(request)
    assert headings[0] == INTENT_HEADING
    assert headings[1].startswith(REVIEW_HEADING)
    assert headings[2] == ASSUMPTIONS_HEADING
    assert headings[3] == APPROVED_HEADING
    assert headings[-1] == TASK_HEADING
    # The stage's own section keeps its place: after the approved layers.
    assert request.index(APPROVED_HEADING) < request.index(stage_text.strip())
    assert request.index(stage_text.strip()) < request.index(f"\n{TASK_HEADING}\n")


# --- criterion 2: the task sentence -------------------------------------------------


@pytest.mark.parametrize("stage_text", ["", "domain"], ids=["no-stage-text", "domain-2-0"])
def test_the_task_tells_the_reader_a_stated_limitation_is_not_an_omission(stage_text: str) -> None:
    text = _domain_2_0_text() if stage_text else ""
    base_task = _collapsed(_task(_build(text)))
    task = _collapsed(_task(_build(text, TWO_ASSUMPTIONS)))
    assert task.count(SENTENCE) == 1, task
    position = task.index(SENTENCE)
    assert task.index(REPORT_ONLY) < position < task.index(RETURN_EXACTLY)
    # After the whole "Report ONLY these two" paragraph, not inside it.
    assert task.index("If nothing qualifies, return an empty list.") < position
    # Updated on purpose by Issue #289: the checking sentence follows the exemption,
    # and nothing else in the task changed.
    assert task.count(CHECKED_SENTENCE_289) == 1, task
    assert position < task.index(CHECKED_SENTENCE_289) < task.index(RETURN_EXACTLY)
    stripped = task.replace(SENTENCE, " ").replace(CHECKED_SENTENCE_289, " ")
    assert _collapsed(stripped) == base_task


# --- criterion 3: no assumptions, the bytes of today --------------------------------


def test_without_assumptions_the_request_keeps_its_base_digest() -> None:
    assert _sha(_build()) == BASE_INTENT_SHA256
    assert _sha(_build(_domain_2_0_text())) == BASE_DOMAIN_2_0_INTENT_SHA256


@pytest.mark.parametrize("empty", [[], ()], ids=["list", "tuple"])
def test_an_empty_assumptions_list_keeps_the_base_digest(empty: Any) -> None:
    assert _sha(_build("", empty)) == BASE_INTENT_SHA256
    assert _sha(_build(assumptions=empty)) == BASE_INTENT_SHA256


def test_an_empty_assumptions_list_keeps_the_2_0_domain_request() -> None:
    request = _build(_domain_2_0_text(), [])
    assert _sha(request) == BASE_DOMAIN_2_0_INTENT_SHA256
    assert ASSUMPTIONS_HEADING not in request
    assert _collapsed(SENTENCE) not in _collapsed(request)


# --- criterion 4: malformed entries are skipped ------------------------------------


MALFORMED = [
    pytest.param("a bare string", id="string"),
    pytest.param(None, id="none"),
    pytest.param(42, id="number"),
    pytest.param(["/domain", "a statement"], id="list"),
    pytest.param({"target": "/domain"}, id="no-statement"),
    pytest.param({"target": "/domain", "statement": ""}, id="empty-statement"),
    pytest.param({"target": "/domain", "statement": "  \n\t "}, id="blank-statement"),
    pytest.param({"target": "/domain", "statement": None}, id="null-statement"),
]


@pytest.mark.parametrize("entry", MALFORMED)
def test_a_list_of_only_malformed_entries_keeps_the_base_digest(entry: Any) -> None:
    assert _sha(_build("", [entry])) == BASE_INTENT_SHA256
    assert _sha(_build(_domain_2_0_text(), [entry, entry])) == BASE_DOMAIN_2_0_INTENT_SHA256


@pytest.mark.parametrize("entry", MALFORMED)
def test_malformed_entries_are_dropped_and_the_rest_keep_their_order(entry: Any) -> None:
    mixed = [entry, TWO_ASSUMPTIONS[0], entry, TWO_ASSUMPTIONS[1], entry]
    request = _build("", mixed)
    assert request == _build("", TWO_ASSUMPTIONS)


def test_an_entry_without_a_target_raises_nothing() -> None:
    request = _build("", [{"statement": "A statement with no target."}])
    assert request.startswith(INTENT_HEADING)


# --- the service ---------------------------------------------------------------------


class AssumingProvider(StageScriptedProvider):
    """Scripted drafting whose patch records assumptions, and a capturing reader.

    Built as ``IntentProvider`` in ``tests/test_intent_check.py`` is: drafting and
    evaluation go to ``StageScriptedProvider``; an intent request is captured and
    answered with no findings, so approval is never held up.
    """

    assumptions: dict[str, list[dict[str, Any]]] = {}
    intent_prompts: list[str] = []

    def generate(self, request: Any) -> ProviderResponse:
        prompt = request.prompt
        if INTENT_HEADING in prompt:
            type(self).intent_prompts.append(prompt)
            text = _json.dumps({"findings": []})
            return ProviderResponse(text, "scripted", "m", "req-intent")
        response = super().generate(request)
        if "Evaluate the researcher's most recent answer" in prompt:
            return response
        payload = _json.loads(response.text)
        payload["assumptions"] = list(type(self).assumptions.get(payload["stage_id"], []))
        text = _json.dumps(payload)
        return ProviderResponse(text, "scripted", "m", "req-1", parsed=_json.loads(text))


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", AssumingProvider)
    monkeypatch.setattr(AssumingProvider, "assumptions", {})
    monkeypatch.setattr(AssumingProvider, "intent_prompts", [])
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


FOUNDATION_ASSUMPTIONS = [
    {"target": "/study/title", "statement": "The working title stands in until the paper's."},
    {"target": "/study/description", "statement": "The description is a placeholder."},
]
FOUNDATION_LINES = [
    "- /study/title: The working title stands in until the paper's.",
    "- /study/description: The description is a placeholder.",
]


def _start(service: GenesisService) -> str:
    started = service.start_elicitation(
        {"specification_id": "intent-study", "model_profile_id": "assistant"}
    )
    return str(started["session_id"])


def _draft_and_preview(service: GenesisService, session_id: str) -> None:
    _answer(service, session_id)
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)


def _check(service: GenesisService, session_id: str) -> dict[str, Any]:
    return dict(service.get_elicitation(session_id)["pending_preview"]["intent_check"])


def _carries_assumptions(request: str, lines: list[str]) -> None:
    section = f"{ASSUMPTIONS_HEADING}\n\n" + "\n".join(lines) + "\n\n"
    assert section in request, request
    review = request.index(REVIEW_HEADING)
    assert review < request.index(ASSUMPTIONS_HEADING) < request.index(APPROVED_HEADING)
    task = _collapsed(_task(request))
    assert task.count(SENTENCE) == 1, task
    assert task.index(REPORT_ONLY) < task.index(SENTENCE) < task.index(RETURN_EXACTLY)
    # Issue #289: the request that shows assumptions asks for each to be checked.
    assert task.count(CHECKED_SENTENCE_289) == 1, task


# --- criterion 5 ---------------------------------------------------------------------


def test_a_preview_of_a_draft_with_assumptions_sends_them_to_the_reader(
    service: GenesisService,
) -> None:
    AssumingProvider.assumptions = {"study-foundation": FOUNDATION_ASSUMPTIONS}
    session_id = _start(service)
    _draft_and_preview(service, session_id)
    assert _check(service, session_id)["status"] == "ok"
    assert len(AssumingProvider.intent_prompts) == 1
    _carries_assumptions(AssumingProvider.intent_prompts[0], FOUNDATION_LINES)


def test_a_preview_of_a_draft_without_assumptions_keeps_the_four_sections(
    service: GenesisService,
) -> None:
    session_id = _start(service)
    _draft_and_preview(service, session_id)
    assert _check(service, session_id)["status"] == "ok"
    [request] = AssumingProvider.intent_prompts
    headings = _section_headings(request)
    assert len(headings) == len(BASE_SECTIONS), headings
    for heading, base in zip(headings, BASE_SECTIONS, strict=True):
        assert heading.startswith(base), (heading, base)
    assert ASSUMPTIONS_HEADING not in request
    assert _collapsed(SENTENCE) not in _collapsed(request)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("The title is a placeholder.", id="string"),
        pytest.param({"target": "/study/title", "statement": "A mapping."}, id="mapping"),
        pytest.param(None, id="none"),
        pytest.param(7, id="number"),
    ],
)
def test_a_non_list_assumptions_value_leaves_the_check_ok(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, value: Any
) -> None:
    """A malformed value injected between the preview and the check fails nothing."""
    real_preview = service._patch_preview.preview

    def _injecting(**kwargs: Any) -> dict[str, Any]:
        preview = real_preview(**kwargs)
        preview["assumptions"] = value
        return preview

    monkeypatch.setattr(service._patch_preview, "preview", _injecting)
    AssumingProvider.assumptions = {"study-foundation": FOUNDATION_ASSUMPTIONS}
    session_id = _start(service)
    _draft_and_preview(service, session_id)
    assert _check(service, session_id)["status"] == "ok"
    [request] = AssumingProvider.intent_prompts
    assert ASSUMPTIONS_HEADING not in request
    assert _collapsed(SENTENCE) not in _collapsed(request)


# --- criterion 6: regression, finding Y ---------------------------------------------


def test_finding_y_the_openness_limitation_reaches_the_reader(service: GenesisService) -> None:
    AssumingProvider.assumptions = {
        "openness": [{"target": FINDING_Y_TARGET, "statement": FINDING_Y_STATEMENT}]
    }
    session_id = _start(service)
    _draft_and_preview(service, session_id)
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    _draft_and_preview(service, session_id)
    assert _check(service, session_id)["status"] == "ok"
    openness = [
        prompt
        for prompt in AssumingProvider.intent_prompts
        if f"\n{REVIEW_HEADING}openness)\n" in prompt
    ]
    assert openness, AssumingProvider.intent_prompts
    request = openness[-1]
    assert FINDING_Y_STATEMENT in request
    _carries_assumptions(request, [f"- {FINDING_Y_TARGET}: {FINDING_Y_STATEMENT}"])


# --- criterion 7: the digest decides whether to read again ---------------------------


def test_a_repreview_with_the_same_assumptions_is_not_read_again(
    service: GenesisService,
) -> None:
    AssumingProvider.assumptions = {"study-foundation": FOUNDATION_ASSUMPTIONS}
    session_id = _start(service)
    _draft_and_preview(service, session_id)
    first = _check(service, session_id)["request_digest"]
    service.preview_elicitation_stage(session_id)
    assert len(AssumingProvider.intent_prompts) == 1, "the same request was read twice"
    assert _check(service, session_id)["request_digest"] == first
    _carries_assumptions(AssumingProvider.intent_prompts[0], FOUNDATION_LINES)


def test_a_draft_whose_only_change_is_an_added_assumption_is_read_again(
    service: GenesisService,
) -> None:
    AssumingProvider.assumptions = {"study-foundation": FOUNDATION_ASSUMPTIONS[:1]}
    session_id = _start(service)
    _draft_and_preview(service, session_id)
    first = _check(service, session_id)["request_digest"]
    assert len(AssumingProvider.intent_prompts) == 1
    AssumingProvider.assumptions = {"study-foundation": FOUNDATION_ASSUMPTIONS}
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    assert len(AssumingProvider.intent_prompts) == 2, "a changed request was not read"
    assert _check(service, session_id)["request_digest"] != first
    before, after = AssumingProvider.intent_prompts
    _carries_assumptions(before, FOUNDATION_LINES[:1])
    _carries_assumptions(after, FOUNDATION_LINES)


# --- criterion 8: the real producer feeds the real consumer -------------------------


def test_the_previews_own_assumptions_are_what_the_check_reads(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    import genesis.service as service_module

    produced: list[Any] = []
    real_preview = service._patch_preview.preview

    def _recording(**kwargs: Any) -> dict[str, Any]:
        preview = real_preview(**kwargs)
        produced.append(preview["assumptions"])
        return preview

    consumed: list[Any] = []
    real_assemble = service_module.assemble_intent_request

    def _spy(*args: Any, **kwargs: Any) -> str:
        consumed.append(kwargs["assumptions"] if "assumptions" in kwargs else args[5])
        return real_assemble(*args, **kwargs)

    monkeypatch.setattr(service._patch_preview, "preview", _recording)
    monkeypatch.setattr(service_module, "assemble_intent_request", _spy)
    AssumingProvider.assumptions = {"study-foundation": FOUNDATION_ASSUMPTIONS}
    session_id = _start(service)
    _draft_and_preview(service, session_id)
    assert len(produced) == 1 and len(consumed) == 1
    assert list(consumed[0]) == produced[0] == FOUNDATION_ASSUMPTIONS
    [request] = AssumingProvider.intent_prompts
    _carries_assumptions(
        request, [f"- {item['target']}: {item['statement']}" for item in produced[0]]
    )
