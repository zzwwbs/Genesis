"""The 2.0 domain draft keeps the updates the researcher stated (Issue #251).

Finding Q' of the 2026-12-05 guided recheck: the researcher said "a repost
increments the original post's repost count; concern is stored per user", and the
first domain draft declared the states but no ``updates`` entry for either. With
nothing declared, ``DOMAIN_UPDATE_UNPERFORMED`` had nothing to refuse, the compile
only warned ``STATE_NEVER_WRITTEN``, and the intent check never asked about an
update the draft left out.

The 2.0 domain stage instructions and template now tell the assistant to declare
every stated update with its process, and the 2.0 domain stage carries an
``intent_check`` text that the intent request appends as its own section, asking
the reader to compare stated updates with ``domain.updates``. 1.0 is unchanged,
and the intent request of a stage with no such text is byte-identical to before.

A *phrase line* of the template is a template line after its leading ``#``
characters and whitespace are stripped. A request *carries* a phrase when one of
its lines, stripped the same way, contains it.

Entry points: ``WorkflowRegistry`` and ``WorkflowStage`` (``genesis.elicitation``),
``assemble_intent_request`` (``genesis.intent_check``), ``GenesisService`` with its
elicitation calls and a scripted provider, and the real ``StudyCompiler``. No
provider is called.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.elicitation import WorkflowRegistry
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
PACKAGE = WORKFLOWS / WORKFLOW_ID
KEPT = PACKAGE / "versions" / "1.0"
STAGE_FILE = PACKAGE / "stages" / "30-domain.yaml"
TEMPLATE = PACKAGE / "templates" / "domain.yaml"
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"

INSTRUCTION_PHRASE = (
    "declare every update the researcher's answers state, with the process that "
    "performs it as declared_by, even when openness declares no matching state effect"
)
TEMPLATE_PHRASE = "declare every update the researcher's answers state"
COMPARE_PHRASE = "compare every update the researcher stated with domain.updates"
REPORT_PHRASE = (
    "report a stated update with no matching updates entry as contradicted, "
    "with declaration domain.updates"
)
UNPERFORMED = "DOMAIN_UPDATE_UNPERFORMED"
NEVER_WRITTEN = "STATE_NEVER_WRITTEN"
INTENT_HEADING = "# What the researcher said, in their own words"
TASK_HEADING = "# Your task"
BASE_SECTIONS = [
    INTENT_HEADING,
    "# Declarations under review",
    "# Declarations already approved in other layers",
    TASK_HEADING,
]

#: The template as a whole, and its updates example, parsed at cb1fb59.
BASE_TEMPLATE_MAPPING = {"schema_version": "1.0", "study_id": "{{study_id}}"}
BASE_UPDATES_EXAMPLE = [{"state": "reputation", "op": "put", "declared_by": "settle"}]

#: The inputs of the fixed intent request whose digest is pinned below.
FIXED_INTENT_INPUTS: tuple[Any, ...] = (
    [
        ("openness", "A repost increments the original post's repost count."),
        ("domain", "Concern is stored per user."),
        ("domain", "   "),
    ],
    "domain",
    {"domain.yaml": "states:\n- id: repost-counts\n  value_type: object\nupdates: []\n"},
    {"openness.yaml": "processes:\n- id: user-act\n  state_effects: []\n"},
)
#: sha256 of ``assemble_intent_request(*FIXED_INTENT_INPUTS)``. Computed at cb1fb59
#: and updated on purpose by Issue #261 for the paragraph added to the shared task
#: (every request carries it); without that paragraph the digest is the earlier
#: ec216d5510fb49aa3c53e005c3699ab0cc408289d6ae18e5499a9da882c943a6. Updated on
#: purpose again by Issue #271 for the paragraph it adds to the shared task (check
#: each statement made for the stage); without that paragraph the digest is the
#: 9aaa9e3 one, 2b000c1a530cdb2a7d39e0b0324c4d29c3ccb894ff019b776537ee86a8cddce0.
BASE_INTENT_SHA256 = "81c04a967ea75dcec31dea8871b514ee49ae4d4511791a2ccb559d8b0bebbc5b"


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_stated_updates_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRAMMAR = _load_test_module("test_drafting_prompts_state_the_grammar")
TLS20 = _load_test_module("test_three_layer_study_2_0_drafts_the_factor_first")
HEATWAVE = TLS20.HEATWAVE
_stripped = GRAMMAR._stripped


# --- readers ------------------------------------------------------------------------


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _registry() -> Any:
    return WorkflowRegistry(WORKFLOWS)


def _stage(version: str | None = None) -> Any:
    return _registry().get(WORKFLOW_ID, version).stage("domain")


def _carries(request: str, phrase: str) -> bool:
    return any(phrase in _stripped(line) for line in request.splitlines())


_TOP_KEY = re.compile(r"^#\s?[a-z_]+:")


def _updates_block(lines: list[str]) -> tuple[int, int]:
    """The ``[start, end)`` line range of the template's commented updates block."""
    starts = [index for index, line in enumerate(lines) if _stripped(line).startswith("updates:")]
    assert len(starts) == 1, f"expected one updates block, found {len(starts)}"
    start = starts[0]
    end = next(
        (index for index in range(start + 1, len(lines)) if _TOP_KEY.match(lines[index])),
        len(lines),
    )
    return start, end


def _phrase_line_index(lines: list[str]) -> int:
    found = [
        index
        for index, line in enumerate(lines)
        if line.strip().startswith("#") and TEMPLATE_PHRASE in _stripped(line)
    ]
    assert len(found) == 1, [_stripped(lines[index]) for index in found]
    return found[0]


def _updates_example(lines: list[str]) -> Any:
    """The commented ``- state: ...`` entry of the updates block, uncommented and parsed."""
    start, end = _updates_block(lines)
    entry = next(
        index for index in range(start, end) if _stripped(lines[index]).startswith("- state:")
    )
    body = []
    for line in lines[entry:end]:
        text = line.strip()
        uncommented = text[2:] if text.startswith("# ") else text.lstrip("#")
        if body and not uncommented.startswith(" "):
            break
        body.append(uncommented)
    return yaml.safe_load("\n".join(body))


# --- criterion 1: the 2.0 stage instructions ---------------------------------------


def test_the_domain_instructions_say_to_declare_every_stated_update() -> None:
    instructions = yaml.safe_load(STAGE_FILE.read_text())["instructions"]
    assert INSTRUCTION_PHRASE in _collapsed(instructions)
    assert INSTRUCTION_PHRASE in _collapsed(_stage().instructions)


# --- criterion 2: the template's updates comment -----------------------------------


def test_the_domain_template_says_to_declare_every_stated_update_in_the_updates_block() -> None:
    lines = TEMPLATE.read_text().splitlines()
    index = _phrase_line_index(lines)
    start, end = _updates_block(lines)
    assert start <= index < end, (index, start, end)
    statement = " ".join(_stripped(line) for line in lines[index : index + 2])
    assert UNPERFORMED in statement, statement
    assert "openness" in statement.lower(), statement
    assert "reopen" in statement.lower(), statement


# --- criterion 3: the template parses as before (pin) ------------------------------


def test_the_domain_template_parses_as_before() -> None:
    lines = TEMPLATE.read_text().splitlines()
    assert yaml.safe_load(TEMPLATE.read_text()) == BASE_TEMPLATE_MAPPING
    assert _updates_example(lines) == BASE_UPDATES_EXAMPLE


# --- criterion 4: both domain requests carry the instruction -----------------------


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


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_both_domain_requests_carry_the_update_instruction(
    service: GenesisService, kind: str
) -> None:
    request = GRAMMAR._requests(service, "domain")[kind]
    assert _carries(request, INSTRUCTION_PHRASE), f"domain {kind} request lacks the instruction"
    lines = TEMPLATE.read_text().splitlines()
    phrase_line = _stripped(lines[_phrase_line_index(lines)])
    assert _carries(request, phrase_line), f"domain {kind} request lacks {phrase_line!r}"


# --- criterion 5: the refusal the instruction relies on (pins) ---------------------


def _mini_with_stated_state(tmp_path: Path, *, declare_update: bool) -> Path:
    """clickbait_mini with a ``repost-counts`` state the researcher said is updated.

    ``update-relations`` declares no state effect on it; with ``declare_update``
    the domain says ``update-relations`` increments it.
    """
    package = tmp_path / "pkg"
    shutil.copytree(MINI, package)
    path = package / "domain.yaml"
    domain = yaml.safe_load(path.read_text())
    domain["states"].append({"id": "repost-counts", "value_type": "object", "initial": {}})
    if declare_update:
        domain["updates"].append(
            {"state": "repost-counts", "op": "increment", "declared_by": "update-relations"}
        )
    path.write_text(yaml.safe_dump(domain, sort_keys=False))
    return package


def test_a_declared_update_its_process_does_not_perform_is_refused(tmp_path: Path) -> None:
    package = _mini_with_stated_state(tmp_path, declare_update=True)
    with pytest.raises(ValidationIssue) as refused:
        StudyCompiler(package).compile(tmp_path / "build")
    unperformed = [issue for issue in refused.value.issues if issue.code == UNPERFORMED]
    assert len(unperformed) == 1, [(issue.code, issue.message) for issue in refused.value.issues]
    message = unperformed[0].message
    assert "repost-counts" in message and "update-relations" in message, message


def test_the_same_update_left_out_compiles_with_only_a_never_written_warning(
    tmp_path: Path,
) -> None:
    package = _mini_with_stated_state(tmp_path, declare_update=False)
    build = StudyCompiler(package).compile(tmp_path / "build")
    report = json.loads((build.path / "validation_report.json").read_text())
    assert report["valid"] is True, report
    assert not report["errors"], report["errors"]
    about_it = [
        warning
        for warning in report["warnings"]
        if "repost-counts" in json.dumps(warning, sort_keys=True)
    ]
    assert [warning["code"] for warning in about_it] == [NEVER_WRITTEN], about_it
    assert about_it[0]["path"] == "domain.states.repost-counts", about_it


# --- criterion 6: WorkflowStage takes an optional intent_check ---------------------


def _stage_fields() -> dict[str, Any]:
    return {
        "id": "a-stage",
        "title": "A stage",
        "opening_question": "What?",
        "instructions": "Ask.",
        "owned_paths": ("/domain",),
    }


def test_a_workflow_stage_accepts_an_intent_check_text() -> None:
    from genesis.elicitation import WorkflowStage

    stage = WorkflowStage(**_stage_fields(), intent_check="Compare this with that.")
    assert stage.intent_check == "Compare this with that."
    assert WorkflowStage(**_stage_fields()).intent_check == ""
    # A stage file without the field loads as before.
    assert _stage("1.0").intent_check == ""
    assert _registry().get(WORKFLOW_ID, "2.0").stage("openness").intent_check == ""


# --- criterion 7: only the 2.0 domain stage sets it ---------------------------------


def test_the_2_0_domain_stage_asks_the_intent_check_to_compare_updates() -> None:
    declared = yaml.safe_load(STAGE_FILE.read_text())
    assert "intent_check" in declared
    text = _collapsed(str(declared["intent_check"]))
    assert COMPARE_PHRASE in text, text
    assert REPORT_PHRASE in text, text
    loaded = _collapsed(_stage("2.0").intent_check)
    assert COMPARE_PHRASE in loaded and REPORT_PHRASE in loaded, loaded


def test_no_other_stage_file_sets_intent_check() -> None:
    """Only the 2.0 domain and experiment-design stages set ``intent_check``.

    Issue #451 added the 2.0 experiment-design text (crossed factors); every other
    2.0 stage file and every 1.0 stage file still has none.
    """
    allowed = {STAGE_FILE, PACKAGE / "stages" / "40-experiment-design.yaml"}
    setting = set()
    for path in sorted((PACKAGE / "stages").glob("*.yaml")) + sorted(
        (KEPT / "stages").glob("*.yaml")
    ):
        if "intent_check" in (yaml.safe_load(path.read_text()) or {}):
            setting.add(path)
    assert setting == allowed, sorted(str(path.relative_to(PACKAGE)) for path in setting)


# --- criteria 8 and 10: the 2.0 domain intent request ---------------------------------


def _is_intent(prompt: str, stage_id: str) -> bool:
    return prompt.startswith(INTENT_HEADING) and (
        f"\n# Declarations under review (stage: {stage_id})\n" in prompt
    )


def _section_headings(request: str) -> list[str]:
    """The request's section headings: a ``# `` line followed by a blank line."""
    lines = request.splitlines()
    return [
        line
        for index, line in enumerate(lines)
        if line.startswith("# ") and index + 1 < len(lines) and not lines[index + 1].strip()
    ]


def _domain_preview_2_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    domain_findings: list[dict[str, Any]] | None = None,
) -> Any:
    """A 2.0 heatwave session with its domain drafted and previewed."""
    session = TLS20._session_2_0(tmp_path, monkeypatch)
    provider = session.provider
    original = provider.generate

    def generate(request: Any) -> Any:
        if domain_findings is not None and _is_intent(request.prompt, "domain"):
            provider.requests.append(request.prompt)
            return provider._respond({"findings": domain_findings})
        return original(request)

    provider.generate = generate
    session.approve_until("domain")
    session.answer_and_draft()
    session.service.preview_elicitation_stage(session.session_id)
    return session


def test_the_2_0_domain_intent_request_carries_the_stage_text_in_its_own_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    stage_text = _stage("2.0").intent_check.strip()
    assert stage_text
    session = _domain_preview_2_0(tmp_path, monkeypatch)
    try:
        requests = [prompt for prompt in session.provider.requests if _is_intent(prompt, "domain")]
        assert requests, "no domain intent request was sent"
        request = requests[-1]
        assert stage_text in request
        position = request.index(stage_text)
        assert position < request.index(f"\n{TASK_HEADING}\n")
        # The text sits under a heading of its own, after the approved layers.
        headings_before = _section_headings(request[:position])
        assert headings_before, request[:position]
        own = headings_before[-1]
        assert not any(own.startswith(base) for base in BASE_SECTIONS), own
        assert TASK_HEADING not in request[:position]
    finally:
        session.close()


def test_a_2_0_stage_without_intent_check_text_keeps_the_four_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    session = _domain_preview_2_0(tmp_path, monkeypatch)
    try:
        requests = [
            prompt for prompt in session.provider.requests if _is_intent(prompt, "openness")
        ]
        assert requests, "no openness intent request was sent"
        for request in requests:
            headings = _section_headings(request)
            assert len(headings) == len(BASE_SECTIONS), headings
            for heading, base in zip(headings, BASE_SECTIONS, strict=True):
                assert heading.startswith(base), (heading, base)
            assert COMPARE_PHRASE not in request and REPORT_PHRASE not in request
    finally:
        session.close()


UPDATES_CONTRADICTION = {
    "verdict": "contradicted",
    "declaration": "domain.updates",
    "researcher_said": "a repost increments the original post's repost count",
    "draft_says": "updates declares no entry for repost-counts",
    "consequence": "the repost count never moves during the run",
}


def test_a_domain_updates_contradiction_blocks_approval_until_acknowledged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    session = _domain_preview_2_0(tmp_path, monkeypatch, [UPDATES_CONTRADICTION])
    try:
        check = session.view()["pending_preview"]["intent_check"]
        assert check["status"] == "ok", check
        findings = check["findings"]
        assert len(findings) == 1, findings
        [finding] = findings
        assert finding["verdict"] == "contradicted"
        assert finding["declaration"] == "domain.updates"
        with pytest.raises(ValueError) as refused:
            session.service.approve_elicitation_stage(session.session_id, approved_by="researcher")
        message = str(refused.value)
        assert message.startswith("INTENT_UNACKNOWLEDGED"), message
        assert finding["id"] in message, message
        assert session.view()["stages"]["domain"]["status"] != "approved"
        view = session.service.approve_elicitation_stage(
            session.session_id, approved_by="researcher", acknowledged_findings=[finding["id"]]
        )
        assert view["stages"]["domain"]["status"] == "approved", view["stages"]["domain"]
    finally:
        session.close()


# --- criterion 9: a stage without the text keeps its request bytes ------------------


def test_the_intent_request_without_stage_text_is_byte_identical_to_the_base() -> None:
    from genesis.intent_check import assemble_intent_request

    request = assemble_intent_request(*FIXED_INTENT_INPUTS)
    assert hashlib.sha256(request.encode()).hexdigest() == BASE_INTENT_SHA256


def test_a_1_0_domain_intent_request_carries_neither_phrase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
            assert COMPARE_PHRASE not in _collapsed(request)
            assert REPORT_PHRASE not in _collapsed(request)
            assert len(_section_headings(request)) == len(BASE_SECTIONS)
    finally:
        service.close()


# --- criterion 11: the 1.0 domain text is unchanged -----------------------------------


def test_the_1_0_domain_text_carries_neither_phrase() -> None:
    stage = _collapsed(
        yaml.safe_load((KEPT / "stages" / "30-domain.yaml").read_text())["instructions"]
    )
    template = _collapsed((KEPT / "templates" / "domain.yaml").read_text())
    for text in (stage, template):
        assert INSTRUCTION_PHRASE not in text
        assert TEMPLATE_PHRASE not in text
