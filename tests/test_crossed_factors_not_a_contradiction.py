"""Experiment design's intent check is told that declared factors are crossed (Issue #451).

Finding BI of the 2026-12-19 live recheck: a 2.0 protocol declared its factors and
left ``conditions: []``, as the experiment-design instructions tell the drafter to,
and the runtime crosses every factor's levels into the cells. The intent check,
told nothing of that rule, reported "no conditions are declared" as a contradiction
at every experiment-design preview.

The 2.0 experiment-design stage now carries an ``intent_check`` text that states
the rule, which ``assemble_intent_request`` appends as its own section. Nothing
else changes: the request of every other stage keeps its bytes, the kept 1.0
package keeps its hashes, and a contradiction the reader still reports blocks
approval until it is acknowledged.

Entry points: ``WorkflowRegistry`` (``genesis.elicitation``), the stage file read
with ``yaml.safe_load``, ``assemble_intent_request`` (``genesis.intent_check``),
and ``GenesisService`` driven by the scripted 2.0 heatwave session with a scripted
provider. No provider is called.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from genesis.elicitation import WorkflowRegistry

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
PACKAGE = WORKFLOWS / WORKFLOW_ID
KEPT = PACKAGE / "versions" / "1.0"
STAGE_ID = "experiment-design"
STAGE_FILE = PACKAGE / "stages" / "40-experiment-design.yaml"
SHA_FIXTURE = REPO / "tests" / "fixtures" / "three_layer_study_1_0_sha256.json"

#: The phrases criterion 1 fixes, compared collapsed by whitespace and lowercased.
PHRASES = (
    "declared factors with an empty conditions list are fully crossed",
    "every crossed level combination is a cell",
    "do not report an empty conditions list beside declared factors as contradicted or unsupported",
    "a cell the researcher stated that the crossed levels do not give is still contradicted",
)

STAGE_HEADING = "# What this stage asks the check to compare"
APPROVED_HEADING = "# Declarations already approved in other layers"
TASK_HEADING = "# Your task"
INTENT_HEADING = "# What the researcher said, in their own words"

#: The 2.0 stages whose request carries a stage section once this slice lands.
WITH_STAGE_TEXT = {("2.0", "domain"), ("2.0", STAGE_ID)}

#: The experiment-design fields and templates as they are at f96e8c3 (criterion 7).
BASE_INSTRUCTIONS_SHA256 = "6b50cd0f49ab1b129d9b81d40ba7fed1b562ebf6293d1004ca313754ce5d37ac"
BASE_OPENING_QUESTION_SHA256 = "b888217c8183933b873e9c62ec7ba42bb9541e13c7a0c1f91641fdf7655fd703"
BASE_OWNED_PATHS = ["/protocol", "/outcomes", "/models", "/schemas"]
BASE_TEMPLATES = {
    "protocol": (
        "templates/protocol.yaml",
        "b53f8011101d7b8a733e263faee3408dcc3eca56a9258ea5cd50d0d7fea84272",
    ),
    "outcomes": (
        "templates/outcomes.yaml",
        "d3392465259fee458cfd2f2b42795ab611fa85fee76baab0c27e1023c970d10c",
    ),
    "models": (
        "templates/models.yaml",
        "4f309531d960dba3b4027fa04108e71066e4154f5a8d445c5e688bb1e721e054",
    ),
}

#: A protocol under review with two factors of two levels each and no conditions.
CROSSED_PROTOCOL = (
    "schema_version: '1.0'\n"
    "study_id: crossed\n"
    "conditions: []\n"
    "factors:\n"
    "- id: warning-timing\n"
    "  levels:\n"
    "  - early\n"
    "  - late\n"
    "- id: warning-tone\n"
    "  levels:\n"
    "  - calm\n"
    "  - urgent\n"
)
CROSSED_TURNS = [
    ("study-foundation", "The factors are warning timing (early, late) and tone (calm, urgent)."),
    ("experiment-design", "Run every combination of timing and tone."),
]
CROSSED_UPSTREAM = {"study.yaml": "schema_version: '1.0'\nstudy_id: crossed\n"}

CONDITIONS_CONTRADICTION = {
    "verdict": "contradicted",
    "declaration": "/protocol/conditions",
    "researcher_said": "the warning is visible from day 1 (early) or day 3 (late)",
    "draft_says": "conditions: [] declares no conditions",
    "consequence": "the study has no cells to compare",
}


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_crossed_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TLS20 = _load_test_module("test_three_layer_study_2_0_drafts_the_factor_first")
STATED_UPDATES = _load_test_module("test_domain_keeps_stated_updates")


# --- readers ------------------------------------------------------------------------


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _missing(text: str) -> list[str]:
    folded = _collapsed(text).lower()
    return [phrase for phrase in PHRASES if phrase not in folded]


def _registry() -> Any:
    return WorkflowRegistry(WORKFLOWS)


def _stage(version: str = "2.0", stage_id: str = STAGE_ID) -> Any:
    return _registry().get(WORKFLOW_ID, version).stage(stage_id)


def _is_intent(prompt: str, stage_id: str) -> bool:
    return prompt.startswith(INTENT_HEADING) and (
        f"\n# Declarations under review (stage: {stage_id})\n" in prompt
    )


def _under_review_file(request: str, name: str) -> Any:
    """Parse one ``----- <name>`` file of the request's declarations under review."""
    start = request.index("\n# Declarations under review (stage: ")
    section = request[start : request.index(f"\n{APPROVED_HEADING}\n")]
    marker = f"\n----- {name}\n"
    assert marker in section, section
    body = section.split(marker, 1)[1].split("\n----- ", 1)[0].split("\n# ", 1)[0]
    return yaml.safe_load(body)


def _design_preview_2_0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    findings: list[dict[str, Any]] | None = None,
) -> Any:
    """A 2.0 heatwave session with experiment design drafted and previewed."""
    session = TLS20._session_2_0(tmp_path, monkeypatch)
    provider = session.provider
    original = provider.generate

    def generate(request: Any) -> Any:
        if findings is not None and _is_intent(request.prompt, STAGE_ID):
            provider.requests.append(request.prompt)
            return provider._respond({"findings": findings})
        return original(request)

    provider.generate = generate
    session.approve_until(STAGE_ID)
    session.answer_and_draft()
    session.service.preview_elicitation_stage(session.session_id)
    return session


# --- criterion 1: the stage text ----------------------------------------------------


def test_the_2_0_experiment_design_stage_file_states_the_crossing_rule() -> None:
    declared = yaml.safe_load(STAGE_FILE.read_text())
    assert "intent_check" in declared, "40-experiment-design.yaml sets no intent_check"
    text = str(declared["intent_check"])
    assert text.strip()
    assert not _missing(text), _missing(text)


def test_the_loaded_2_0_experiment_design_stage_states_the_crossing_rule() -> None:
    text = _stage().intent_check
    assert text.strip(), "the loaded experiment-design stage has no intent_check"
    assert not _missing(text), _missing(text)


# --- criterion 2: the request built from a fixed protocol ---------------------------


def test_a_crossed_protocol_request_carries_the_stage_text_in_its_own_section() -> None:
    from genesis.intent_check import assemble_intent_request

    stage_text = _stage().intent_check
    own = stage_text.strip()
    assert own, "the loaded experiment-design stage has no intent_check"
    request = assemble_intent_request(
        CROSSED_TURNS,
        STAGE_ID,
        {"protocol.yaml": CROSSED_PROTOCOL},
        CROSSED_UPSTREAM,
        stage_text,
    )
    assert f"{STAGE_HEADING}\n\n{own}\n\n{TASK_HEADING}\n" in request
    approved = request.index(f"\n{APPROVED_HEADING}\n")
    heading = request.index(f"\n{STAGE_HEADING}\n")
    task = request.index(f"\n{TASK_HEADING}\n")
    assert approved < heading < request.index(own) < task
    assert request.count(STAGE_HEADING) == 1
    assert not _missing(request[heading:task]), _missing(request[heading:task])


# --- criterion 3: the request of the scripted 2.0 session ---------------------------


def test_the_2_0_session_experiment_design_request_states_the_crossing_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    session = _design_preview_2_0(tmp_path, monkeypatch)
    try:
        requests = [prompt for prompt in session.provider.requests if _is_intent(prompt, STAGE_ID)]
        assert requests, "no experiment-design intent request was sent"
        request = requests[-1]
        protocol = _under_review_file(request, "protocol.yaml")
        assert [factor["id"] for factor in protocol["factors"]] == ["warning-timing"], protocol
        assert protocol.get("conditions") in (None, []), protocol
        assert STAGE_HEADING in request, "the request has no stage section"
        task = request.index(f"\n{TASK_HEADING}\n")
        section = request[request.index(f"\n{STAGE_HEADING}\n") : task]
        assert not _missing(section), _missing(section)
    finally:
        session.close()


# --- criterion 4: a contradiction still blocks approval (pin) ------------------------


def test_a_conditions_contradiction_still_blocks_approval_until_acknowledged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    session = _design_preview_2_0(tmp_path, monkeypatch, [CONDITIONS_CONTRADICTION])
    try:
        check = session.view()["pending_preview"]["intent_check"]
        assert check["status"] == "ok", check
        [finding] = check["findings"]
        assert finding["verdict"] == "contradicted"
        assert finding["declaration"] == "/protocol/conditions"
        with pytest.raises(ValueError) as refused:
            session.service.approve_elicitation_stage(session.session_id, approved_by="researcher")
        message = str(refused.value)
        assert message.startswith("INTENT_UNACKNOWLEDGED"), message
        assert finding["id"] in message, message
        assert session.view()["stages"][STAGE_ID]["status"] != "approved"
        view = session.service.approve_elicitation_stage(
            session.session_id, approved_by="researcher", acknowledged_findings=[finding["id"]]
        )
        assert view["stages"][STAGE_ID]["status"] == "approved", view["stages"][STAGE_ID]
    finally:
        session.close()


# --- criterion 5: every other request is unchanged (pins) ---------------------------


def test_no_other_stage_request_has_a_stage_section() -> None:
    from genesis.intent_check import assemble_intent_request

    registry = _registry()
    seen = []
    for version in ("1.0", "2.0"):
        definition = registry.get(WORKFLOW_ID, version)
        for stage in definition.stages:
            if (version, stage.id) in WITH_STAGE_TEXT:
                continue
            seen.append((version, stage.id))
            request = assemble_intent_request(
                CROSSED_TURNS,
                stage.id,
                {"protocol.yaml": CROSSED_PROTOCOL},
                CROSSED_UPSTREAM,
                stage.intent_check,
            )
            assert STAGE_HEADING not in request, (version, stage.id)
            assert _missing(request) == list(PHRASES), (version, stage.id)
    assert ("1.0", STAGE_ID) in seen and ("2.0", "openness") in seen, seen


def test_the_fixed_intent_request_keeps_its_pinned_digest() -> None:
    from genesis.intent_check import assemble_intent_request

    request = assemble_intent_request(*STATED_UPDATES.FIXED_INTENT_INPUTS)
    digest = hashlib.sha256(request.encode()).hexdigest()
    assert digest == STATED_UPDATES.BASE_INTENT_SHA256


# --- criterion 6: the kept 1.0 package (pin) ----------------------------------------


def test_the_kept_1_0_package_matches_its_sha_fixture() -> None:
    files: dict[str, str] = json.loads(SHA_FIXTURE.read_text())["files"]
    assert files and "workflow.yaml" in files
    actual = {
        str(path.relative_to(KEPT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(KEPT.rglob("*"))
        if path.is_file()
    }
    assert actual == files


# --- criterion 7: the drafting fields stay as they are (pins) -----------------------


def test_the_experiment_design_drafting_fields_are_unchanged() -> None:
    declared = yaml.safe_load(STAGE_FILE.read_text())
    digest = hashlib.sha256(str(declared["instructions"]).encode()).hexdigest()
    assert digest == BASE_INSTRUCTIONS_SHA256
    digest = hashlib.sha256(str(declared["opening_question"]).encode()).hexdigest()
    assert digest == BASE_OPENING_QUESTION_SHA256
    assert declared["owned_paths"] == BASE_OWNED_PATHS
    assert set(declared["templates"]) == set(BASE_TEMPLATES)
    for key, (relative, sha256) in BASE_TEMPLATES.items():
        assert declared["templates"][key] == relative, key
        assert hashlib.sha256((PACKAGE / relative).read_bytes()).hexdigest() == sha256, key
