"""A state name that openness writes is a state id, or the openness stage refuses it.

Issue #279 (planned slice ``state-names-agree``, finding AA of the 2026-12-07
guided tests). State ids are ``StableId``s, lowercase kebab-case
(``^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$``). On the base (``dev`` c8f6378) an openness
process whose state effect writes ``repost_counts`` passes openness: the only
error it leads to is the domain-owned ``DOMAIN_UPDATE_UNPERFORMED``, which the
openness preview defers. The slice adds ``STATE_EFFECT_NOT_STATE_ID`` beside
``ACTOR_SOURCE_NOT_STATE_ID``: an openness-owned compile error with no
``dependency_section``, whose message begins with its code and names the process,
the field and the conforming id (or states the pattern when there is none). It
also asks the 2.0 domain stage for a state for every state openness names, under
the same id.

Entry points: ``StudyCompiler(...).compile`` and ``ValidationIssue.issues``
(criteria 1 to 6). The absence of a ``dependency_section`` is read from the
issue records the openness preview reads, ``StudyAssistant().inspect_package``,
because ``ValidationRecord`` does not carry that field. ``GenesisService`` with
``preview_elicitation_stage`` and ``approve_elicitation_stage``, driven from the
scripted ``heatwave-2.0.yaml`` session as
``tests/test_actor_source_names_a_state_id.py`` drives it (criterion 7). The
domain stage YAML and ``_requests(service, "domain")`` of
``tests/test_drafting_prompts_state_the_grammar.py``, loaded as a sibling
(criterion 8). No provider is called.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
WORKFLOWS = REPO / "workflows"
DOMAIN_STAGE = WORKFLOWS / "three-layer-study" / "stages" / "30-domain.yaml"
GOLDEN_STUDIES = TESTS / "golden_studies"
CLICKBAIT_MINI = GOLDEN_STUDIES / "clickbait_mini"
GOLDEN_BUILDS = TESTS / "fixtures" / "actor_source_state_id_golden_builds.json"
HEATWAVE_2_0 = TESTS / "golden_conversations" / "heatwave-2.0.yaml"

CODE = "STATE_EFFECT_NOT_STATE_ID"
ACTOR_CODE = "ACTOR_SOURCE_NOT_STATE_ID"
PATTERN = "^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$"
EFFECT_PATH = "openness.processes.p.state_effects"
GUIDED_PROCESS = "user-act"
GUIDED_FIELD = "repost-counts"
DOMAIN_PHRASE = "declare a state for every state the approved openness names, under the same id"


def _load_test_module(name: str) -> ModuleType:
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_state_names_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRAMMAR = _load_test_module("test_drafting_prompts_state_the_grammar")
_requests = GRAMMAR._requests
_normalise = GRAMMAR._normalise
service = GRAMMAR.service  # the fixture: a GenesisService with a scripted profile


# --- compile-level helpers ----------------------------------------------------------


def _write_package(
    root: Path,
    *,
    effects: list[Any] | None = None,
    actors: dict[str, Any] | None = None,
    states: list[str] = (),  # type: ignore[assignment]
) -> Path:
    """A small package whose one process ``p`` declares ``effects`` and ``actors``."""
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "state-names-agree"}
    process: dict[str, Any] = {
        "id": "p",
        "actors": {"id_field": "id", "fan_out": True, **(actors or {"source": "population"})},
        "executor": {"mode": "deterministic"},
        "context_policy": "ctx",
        "trigger": {"phase": 0, "repeat": True},
    }
    if effects is not None:
        process["state_effects"] = effects
    every_state = ["population", *states]
    files: dict[str, dict[str, Any]] = {
        "study": {"title": "state names agree"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": [
                {"id": state, "value_type": "object", "initial": {}} for state in every_state
            ],
            "visibility": [{"id": "ctx", "allow": list(every_state)}],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": [process]},
    }
    for name, value in files.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    return source


def _compile_issues(tmp_path: Path, package: Path) -> list[Any]:
    """The compile's error records, or ``[]`` when the package compiles."""
    from genesis.compiler import StudyCompiler, ValidationIssue

    try:
        StudyCompiler(package).compile(tmp_path / "build")
    except ValidationIssue as raised:
        return list(raised.issues)
    return []


def _described(issues: list[Any]) -> list[tuple[str, str, str]]:
    return [(issue.code, issue.json_pointer, issue.message) for issue in issues]


def _one(issues: list[Any], code: str, path: str) -> Any:
    found = [issue for issue in issues if issue.code == code and issue.json_pointer == path]
    assert len(found) == 1, _described(issues)
    [issue] = found
    assert issue.severity == "error", issue
    assert issue.message.startswith(f"{code}:"), issue.message
    return issue


def _inspected(package: Path, code: str) -> list[dict[str, Any]]:
    """The records the openness preview reads, of one code."""
    from genesis.assistant import StudyAssistant

    report = StudyAssistant().inspect_package(package).as_dict()
    return [dict(item) for item in report.get("issues", []) if item.get("code") == code]


# --- Criterion 1: an underscore field is refused --------------------------------------


def test_an_underscore_effect_field_is_refused_naming_the_conforming_id(tmp_path: Path) -> None:
    """Criterion 1: at c8f6378 no error names ``repost_counts`` at openness."""
    package = _write_package(
        tmp_path,
        effects=[{"field": "repost_counts", "op": "append"}],
        states=["repost-counts"],
    )
    issue = _one(_compile_issues(tmp_path, package), CODE, EFFECT_PATH)
    for text in ("'p'", "repost_counts", "repost-counts"):
        assert text in issue.message, issue.message


def test_the_underscore_effect_refusal_carries_no_dependency_section(tmp_path: Path) -> None:
    """Criterion 1: the refusal is openness-owned, so the openness preview does not defer it."""
    package = _write_package(
        tmp_path,
        effects=[{"field": "repost_counts", "op": "append"}],
        states=["repost-counts"],
    )
    records = _inspected(package, CODE)
    assert records, "no STATE_EFFECT_NOT_STATE_ID record reaches the preview"
    for record in records:
        assert record["severity"] == "error", record
        assert "dependency_section" not in record, record


# --- Criterion 2: an upper-case field, and the bare-string boundary -------------------


def test_an_upper_case_effect_field_is_refused_naming_the_lowercased_id(tmp_path: Path) -> None:
    """Criterion 2: ``Concern`` names ``concern``."""
    package = _write_package(
        tmp_path, effects=[{"field": "Concern", "op": "put"}], states=["concern"]
    )
    issue = _one(_compile_issues(tmp_path, package), CODE, EFFECT_PATH)
    assert "Concern" in issue.message, issue.message
    assert "'concern'" in issue.message, issue.message


def test_a_bare_string_effect_is_still_refused_by_schema_validation(tmp_path: Path) -> None:
    """Criterion 2 (pin): a bare-string effect never reaches the new check."""
    from genesis.compiler import StudyCompiler

    package = _write_package(tmp_path, effects=["follower_network"], states=["follower-network"])
    with pytest.raises(ValueError) as refused:
        StudyCompiler(package).compile(tmp_path / "build")
    assert "SCHEMA_INVALID" in str(refused.value), str(refused.value)
    assert CODE not in str(refused.value), str(refused.value)


# --- Criterion 3: no conforming form ---------------------------------------------------


@pytest.mark.parametrize("field", ["_", "9lives"])
def test_an_effect_field_with_no_conforming_form_is_refused_stating_the_pattern(
    tmp_path: Path, field: str
) -> None:
    """Criterion 3: the message states the pattern rather than suggesting an id."""
    package = _write_package(tmp_path, effects=[{"field": field, "op": "append"}])
    issue = _one(_compile_issues(tmp_path, package), CODE, EFFECT_PATH)
    assert field in issue.message, issue.message
    assert PATTERN in issue.message, issue.message


# --- Criterion 4: a conforming field is not refused by the new code --------------------


@pytest.mark.parametrize("keyed", [False, True], ids=["unkeyed", "keyed"])
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "undeclared"])
def test_a_conforming_effect_field_gets_no_state_effect_refusal(
    tmp_path: Path, keyed: bool, declared: bool
) -> None:
    """Criterion 4: other refusals of these small packages are not this slice's."""
    effect: dict[str, Any] = {"field": "repost-counts", "op": "append"}
    if keyed:
        effect["key"] = "actor"
    package = _write_package(
        tmp_path, effects=[effect], states=["repost-counts"] if declared else []
    )
    issues = _compile_issues(tmp_path, package)
    assert CODE not in {issue.code for issue in issues}, _described(issues)


# --- Criterion 5: the clickbait reproduction -------------------------------------------


def test_the_clickbait_mini_copy_with_creator_memory_is_refused_at_openness(
    tmp_path: Path,
) -> None:
    """Criterion 5: at c8f6378 the only error is a domain-owned DOMAIN_UPDATE_UNPERFORMED."""
    package = tmp_path / "clickbait_mini"
    shutil.copytree(CLICKBAIT_MINI, package)
    openness_path = package / "openness.yaml"
    openness = yaml.safe_load(openness_path.read_text())
    changed = 0
    for process in openness["processes"]:
        for effect in process.get("state_effects") or []:
            if isinstance(effect, dict) and effect.get("field") == "creator-memory":
                effect["field"] = "creator_memory"
                changed += 1
    assert changed == 1, "the golden package no longer has one creator-memory effect"
    openness_path.write_text(yaml.safe_dump(openness, sort_keys=False))

    issues = _compile_issues(tmp_path, package)
    issue = _one(issues, CODE, "openness.processes.update-relations.state_effects")
    for text in ("update-relations", "creator_memory", "creator-memory"):
        assert text in issue.message, issue.message


# --- Criterion 6: the actor-source refusal (pin) ---------------------------------------


@pytest.mark.parametrize("form", ["source", "per-source"])
def test_an_underscore_actor_source_is_refused_naming_the_state_id(
    tmp_path: Path, form: str
) -> None:
    """Criterion 6 (pin): ``reading_queue`` names ``reading-queue``, with no dependency."""
    if form == "source":
        actors: dict[str, Any] = {"source": "reading_queue"}
        path = "openness.processes.p.actors.source"
    else:
        actors = {
            "source": "population.users",
            "per": {"source": "reading_queue.${actor}.items", "id_field": "id"},
        }
        path = "openness.processes.p.actors.per.source"
    package = _write_package(tmp_path, actors=actors, states=["reading-queue"])
    issue = _one(_compile_issues(tmp_path, package), ACTOR_CODE, path)
    assert "reading_queue" in issue.message, issue.message
    assert "reading-queue" in issue.message, issue.message
    for record in _inspected(package, ACTOR_CODE):
        assert "dependency_section" not in record, record


# --- Criterion 7: the guided openness stage -------------------------------------------


def _set_guided_field(fixture: dict[str, Any], old: str, new: str) -> None:
    """Rewrite the ``user-act`` effect field ``old`` as ``new`` in the openness draft."""
    [operation] = [
        operation
        for operation in fixture["stages"]["openness"]["draft"]
        if operation["path"] == "/openness/processes"
    ]
    [process] = [item for item in operation["value"] if item["id"] == GUIDED_PROCESS]
    found = [effect for effect in process["state_effects"] if effect["field"] == old]
    assert len(found) == 1, process["state_effects"]
    found[0]["field"] = new


def _session_at_openness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str) -> Any:
    """A 2.0 heatwave session drafted at openness, its ``user-act`` effect writing ``field``."""
    factor_first = _load_test_module("test_three_layer_study_2_0_drafts_the_factor_first")
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    fixture = yaml.safe_load(HEATWAVE_2_0.read_text())
    if field != GUIDED_FIELD:
        _set_guided_field(fixture, GUIDED_FIELD, field)
    session = factor_first.Session(tmp_path / "workspace", fixture)
    session.open()
    started = session.start()
    assert started["workflow_version"] == "2.0", started["workflow_version"]
    session.approve_until("openness")
    assert session.answer_and_draft() == "openness"
    return session


def _validation(preview: dict[str, Any]) -> dict[str, Any]:
    return dict(preview["pending_preview"]["validation"])


def test_the_openness_preview_blocks_on_an_underscore_effect_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 7: at c8f6378 the preview has no error naming the field."""
    session = _session_at_openness(tmp_path, monkeypatch, "repost_counts")
    try:
        validation = _validation(session.service.preview_elicitation_stage(session.session_id))
        errors = [item for item in validation["errors"] if item.get("code") == CODE]
        assert errors, validation["errors"]
        assert any(GUIDED_FIELD in str(item.get("message")) for item in errors), errors
        assert any(GUIDED_PROCESS in str(item.get("path")) for item in errors), errors
        for item in errors:
            assert "dependency_section" not in item, item
        warned = [item for item in validation["warnings"] if item.get("code") == CODE]
        assert warned == [], warned
    finally:
        session.close()


def test_the_openness_approval_is_refused_until_the_field_is_redrafted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 7: at c8f6378 openness with ``repost_counts`` approves."""
    session = _session_at_openness(tmp_path, monkeypatch, "repost_counts")
    try:
        session.service.preview_elicitation_stage(session.session_id)
        version_before = session.view()["base_specification_version"]

        with pytest.raises(ValueError) as refused:
            session.service.approve_elicitation_stage(session.session_id, approved_by="researcher")
        assert CODE in str(refused.value), str(refused.value)

        view = session.view()
        assert view["current_stage"] == "openness"
        assert view["stages"]["openness"]["status"] != "approved", view["stages"]["openness"]
        assert view["base_specification_version"] == version_before

        # One feedback message and a redraft naming the conforming id.
        _set_guided_field(session.fixture, "repost_counts", GUIDED_FIELD)
        session.service.submit_elicitation_message(
            session.session_id, "Name the state effect field repost-counts, the state id."
        )
        session.service.draft_elicitation(session.session_id)
        validation = _validation(session.service.preview_elicitation_stage(session.session_id))
        codes = [item.get("code") for item in validation["errors"] + validation["warnings"]]
        assert CODE not in codes, validation
        approved = session.service.approve_elicitation_stage(
            session.session_id, approved_by="researcher"
        )
        assert approved["stages"]["openness"]["status"] == "approved"
    finally:
        session.close()


def test_the_conforming_heatwave_conversation_completes_without_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 7 (pin): with ``repost-counts`` the conversation proceeds as the golden one."""
    session = _session_at_openness(tmp_path, monkeypatch, GUIDED_FIELD)
    try:
        validation = _validation(session.service.preview_elicitation_stage(session.session_id))
        codes = [item.get("code") for item in validation["errors"] + validation["warnings"]]
        assert CODE not in codes, validation
        session.approve_until(None)
        assert session.view()["status"] == "completed"
    finally:
        session.close()


# --- Criterion 8: the domain instructions ---------------------------------------------


def _domain_instructions() -> str:
    stage = yaml.safe_load(DOMAIN_STAGE.read_text())
    return str(stage["instructions"])


def test_the_domain_instructions_ask_for_every_state_openness_names() -> None:
    """Criterion 8: at c8f6378 the domain stage text has no such sentence."""
    assert _normalise(DOMAIN_PHRASE) in _normalise(_domain_instructions())


def test_the_domain_instructions_name_both_sources_of_state_names() -> None:
    """Criterion 8: the state-effect field and both actor-source roots are named."""
    instructions = _normalise(_domain_instructions())
    assert _normalise(DOMAIN_PHRASE) in instructions
    for name in ("state_effects", "actors.source", "actors.per.source"):
        assert _normalise(name) in instructions, name
    assert "first segment" in instructions


def test_the_domain_draft_request_carries_the_sentence(service: Any) -> None:
    """Criterion 8: the offline-built domain draft request carries the new sentence."""
    request = _requests(service, "domain")["draft"]
    assert _normalise(DOMAIN_PHRASE) in _normalise(request), "domain draft request lacks it"


# --- Criterion 9: the golden packages compile with their base build hashes (pin) ------


@pytest.mark.parametrize(
    "study", sorted(path.name for path in GOLDEN_STUDIES.iterdir() if path.is_dir())
)
def test_a_golden_study_compiles_with_its_base_build_hash(tmp_path: Path, study: str) -> None:
    """Criterion 9 (pin): no golden package is refused, and its build hash is unchanged."""
    from genesis.compiler import StudyCompiler

    recorded = json.loads(GOLDEN_BUILDS.read_text())["studies"]
    assert study in recorded, f"{study} has no recorded base build"
    build = StudyCompiler(GOLDEN_STUDIES / study).compile(tmp_path / "build")
    assert build.build_hash == recorded[study]["build_hash"]
