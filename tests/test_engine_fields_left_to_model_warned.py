"""Issue #465: an output that leaves the engine-filled fields to the model is warned about.

Finding BP of the 2026-12-21 blind-agent authoring test: none of the agent's
generative outputs declared ``actor_fields`` or ``phase_fields``, so the model,
not the engine, would have written the ids and rounds its study code joined on,
and no preview said so. Here:

- ``_advise_engine_fields_left_to_model(openness)`` gives one
  ``OUTPUT_ENGINE_FIELD_UNDECLARED`` warning per output of a ``generative`` or
  ``semantic-evaluator`` process with actors that declares no ``actor_fields``,
  and, when the trigger repeats, one per output with no ``phase_fields``
  (criteria 1 to 5);
- the agent-path openness preview lists them in ``warnings``, never in
  ``errors`` or ``compile_errors``, and the stage still approves (criteria 6
  to 8);
- ``compile_study`` returns them and writes them to ``validation_report.json``,
  with every build hash as at a6102a5 (criteria 9 and 10);
- README names the code and says the openness preview warns (criterion 11).

The agent-path sessions are driven offline through ``start_elicitation``,
``record_elicitation_statement``, ``propose_elicitation_edit``,
``preview_elicitation_stage`` and ``approve_elicitation_stage`` with the helpers
of ``tests/test_declaration_faults_reported_at_their_stage.py``. The intent check
is off and the compiler is real.

The build hashes in ``tests/fixtures/engine_fields_left_to_model_warned/base.json``
were recorded at a6102a5 by ``compile_study`` of each package below, copied
unchanged into a fresh workspace.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from genesis.specification.models import OpennessSpec
from tests.test_agent_edits_through_session import (
    PROFILE,
    RESEARCHER,
    AgentScriptedProvider,
    _start_agent,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_declaration_faults_reported_at_their_stage import STUDY, _propose
from tests.test_elicitation_approval import STAGE_PATCHES

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
BASE = REPO / "tests" / "fixtures" / "engine_fields_left_to_model_warned" / "base.json"

CODE = "OUTPUT_ENGINE_FIELD_UNDECLARED"
MODEL_MODES = ("generative", "semantic-evaluator")
ACTOR_ID = re.compile(r"actor(?:'s)? ids?\b", re.IGNORECASE)

# Every package under tests/golden_studies, tests/fixtures and demos/ that
# compiles at a6102a5 (``clickbait_mini_before_unread_keys_were_refused`` is
# refused there by design, and ``demos/pilot-base`` is not a whole package).
PACKAGES = (
    "tests/golden_studies/clickbait_mini",
    "tests/golden_studies/community_formation",
    "tests/golden_studies/platform_governance",
    "tests/fixtures/clickbait_v6_operations",
    "tests/fixtures/heatwave_feeds",
    "tests/fixtures/specification",
    "demos/full-chain-package",
    "demos/large-chain-package",
    "demos/mode-b-package",
)


def _advise(openness: OpennessSpec) -> list[dict[str, Any]]:
    from genesis.compiler import _advise_engine_fields_left_to_model

    return list(_advise_engine_fields_left_to_model(openness))


# --- the openness sections the unit tests read --------------------------------------------


USERS = {"source": "population.rows.0.users", "id_field": "id", "fan_out": True}
PAIRED = {**USERS, "per": {"source": "clicks.${actor}.opened", "id_field": "article_id"}}
NAMED_PAIR = {
    **USERS,
    "role": "reader",
    "per": {"source": "clicks.${actor}.opened", "id_field": "article_id", "role": "story"},
}
REPEATING = {"type": "phase", "phase": 1, "repeat": True}
ONCE = {"type": "phase", "phase": 1}
REPEATING_CONDITION = {
    "type": "condition",
    "predicate": {"protocol.phase": {"in": [3, 6, 9]}},
    "repeat": True,
}

EXECUTORS: dict[str, dict[str, Any]] = {
    "generative": {"mode": "generative", "model_profile": "m"},
    "semantic-evaluator": {"mode": "semantic-evaluator", "model_profile": "m"},
    "deterministic": {"mode": "deterministic"},
    "stochastic": {"mode": "stochastic"},
    "computational": {
        "mode": "computational",
        "parameters": {"entry_point": "package:rules:score"},
    },
    "operations": {"mode": "operations", "parameters": {"operations": []}},
    "rule": {"mode": "rule", "parameters": {"rules": []}},
    "state-transition": {"mode": "state-transition", "parameters": {"operations": []}},
    "extension": {"mode": "extension", "extension_ref": "ext"},
    "recorded_artifact": {"mode": "recorded_artifact"},
}
OTHER_MODES = tuple(mode for mode in EXECUTORS if mode not in MODEL_MODES)


def _output(artifact: str, **fields: Any) -> dict[str, Any]:
    return {"artifact_type": artifact, "schema_ref": f"{artifact}-schema", **fields}


def _process_value(
    process_id: str = "respond",
    mode: str = "generative",
    *,
    actors: Any = USERS,
    trigger: dict[str, Any] | None = None,
    outputs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": process_id,
        "executor": copy.deepcopy(EXECUTORS[mode]),
        "context_policy": "public",
        "trigger": copy.deepcopy(trigger if trigger is not None else ONCE),
        "outputs": copy.deepcopy(outputs if outputs is not None else [_output("response")]),
    }
    if mode in MODEL_MODES:
        process.update(
            openness_rationale="The model answers.",
            closure_rationale="The engine schedules it.",
            prompt_ref=f"{process_id}-prompt",
        )
    if actors is not None:
        process["actors"] = copy.deepcopy(actors)
    return process


def _spec(*processes: dict[str, Any]) -> OpennessSpec:
    return OpennessSpec.model_validate(
        {"schema_version": "1.0", "study_id": "s", "processes": list(processes)}
    )


def _path(process: str, artifact: str, key: str) -> str:
    return f"openness.processes.{process}.outputs.{artifact}.{key}"


def _paths(items: list[dict[str, Any]]) -> list[str]:
    return sorted(str(item["path"]) for item in items)


def _one(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
    [item] = [item for item in items if str(item["path"]).endswith(f".{key}")]
    return item


# === Criterion 1: an output with no actor_fields ===========================================


@pytest.mark.parametrize("declared", ["absent", "empty-list", "empty-mapping"])
@pytest.mark.parametrize("mode", MODEL_MODES)
def test_an_output_without_actor_fields_is_warned_about(mode: str, declared: str) -> None:
    fields: dict[str, Any] = {
        "absent": {},
        "empty-list": {"actor_fields": []},
        "empty-mapping": {"actor_fields": {}},
    }[declared]
    items = _advise(_spec(_process_value("respond", mode, outputs=[_output("reply", **fields)])))
    assert items == [
        {
            "code": CODE,
            "severity": "warning",
            "path": _path("respond", "reply", "actor_fields"),
            "message": items[0]["message"] if items else None,
        }
    ]
    message = str(items[0]["message"])
    for named in ("respond", "reply", "actor_fields"):
        assert named in message, message
    lowered = message.lower()
    assert "model" in lowered and "engine" in lowered, message
    assert ACTOR_ID.search(message), message


def test_each_output_of_each_model_process_gets_one_actor_item() -> None:
    """Criterion 1's cardinality over several processes and outputs; a declared
    output in the same process is not warned about."""
    openness = _spec(
        _process_value(
            "write",
            "generative",
            outputs=[
                _output("title"),
                _output("body"),
                _output("signed", actor_fields=["creator_id"]),
            ],
        ),
        _process_value(
            "judge",
            "semantic-evaluator",
            actors=["creator-1", "creator-2"],
            outputs=[_output("verdict")],
        ),
    )
    items = _advise(openness)
    assert _paths(items) == sorted(
        [
            _path("write", "title", "actor_fields"),
            _path("write", "body", "actor_fields"),
            _path("judge", "verdict", "actor_fields"),
        ]
    )
    for item in items:
        assert item["code"] == CODE
        assert item["severity"] == "warning"


# === Criterion 2: the form the message gives =============================================


@pytest.mark.parametrize(
    ("actors", "roles"),
    [(PAIRED, ("actor", "per")), (NAMED_PAIR, ("reader", "story"))],
    ids=["default-roles", "named-roles"],
)
def test_a_paired_process_is_told_the_mapping_and_its_roles(
    actors: dict[str, Any], roles: tuple[str, str]
) -> None:
    items = _advise(_spec(_process_value("respond", actors=actors, outputs=[_output("reply")])))
    message = str(_one(items, "actor_fields")["message"])
    assert re.search(r"actor_fields: \{[^}]*\}", message), message
    for role in roles:
        assert re.search(rf"\b{re.escape(role)}\b", message), (role, message)


@pytest.mark.parametrize("actors", [USERS, ["creator-1", "creator-2"]], ids=["selector", "id-list"])
def test_an_unpaired_process_is_told_the_list_form(actors: Any) -> None:
    items = _advise(_spec(_process_value("respond", actors=actors, outputs=[_output("reply")])))
    message = str(_one(items, "actor_fields")["message"])
    assert re.search(r"actor_fields: \[[^\]]*\]", message), message
    assert "actor_fields: {" not in message, message


# === Criterion 3: a repeating process's output with no phase_fields ======================


@pytest.mark.parametrize("trigger", [REPEATING, REPEATING_CONDITION], ids=["phase", "condition"])
@pytest.mark.parametrize("declared", ["absent", "empty"])
@pytest.mark.parametrize("mode", MODEL_MODES)
def test_a_repeating_output_without_phase_fields_is_warned_about(
    mode: str, declared: str, trigger: dict[str, Any]
) -> None:
    fields: dict[str, Any] = {"actor_fields": ["user_id"]}
    if declared == "empty":
        fields["phase_fields"] = []
    items = _advise(
        _spec(
            _process_value("respond", mode, trigger=trigger, outputs=[_output("reply", **fields)])
        )
    )
    assert len(items) == 1, items
    [item] = items
    assert item["code"] == CODE
    assert item["severity"] == "warning"
    assert item["path"] == _path("respond", "reply", "phase_fields")
    message = str(item["message"])
    for named in ("respond", "reply", "phase_fields"):
        assert named in message, message
    assert "model" in message.lower(), message
    assert "round" in message.lower(), message


def test_an_output_missing_both_keys_gets_two_items() -> None:
    items = _advise(_spec(_process_value("respond", trigger=REPEATING, outputs=[_output("reply")])))
    assert _paths(items) == sorted(
        [_path("respond", "reply", "actor_fields"), _path("respond", "reply", "phase_fields")]
    )
    assert {item["code"] for item in items} == {CODE}
    assert {item["severity"] for item in items} == {"warning"}
    assert "phase_fields" in str(_one(items, "phase_fields")["message"])
    assert "actor_fields" in str(_one(items, "actor_fields")["message"])


# === Criterion 4: what is not warned about ===============================================


@pytest.mark.parametrize(
    "actor_fields",
    [["user_id"], {"user_id": "actor"}],
    ids=["list", "mapping"],
)
def test_declared_actor_fields_are_not_warned_about(actor_fields: Any) -> None:
    output = _output("reply", actor_fields=actor_fields, phase_fields=["round"])
    assert _advise(_spec(_process_value(trigger=REPEATING, outputs=[output]))) == []


def test_a_paired_mapping_is_not_warned_about() -> None:
    output = _output("reply", actor_fields={"user_id": "actor", "article_id": "per"})
    assert _advise(_spec(_process_value(actors=PAIRED, outputs=[output]))) == []


def test_declared_phase_fields_leave_only_the_actor_item() -> None:
    items = _advise(
        _spec(_process_value(trigger=REPEATING, outputs=[_output("reply", phase_fields=["round"])]))
    )
    assert _paths(items) == [_path("respond", "reply", "actor_fields")]


def test_a_trigger_that_does_not_repeat_gets_no_phase_item() -> None:
    for trigger in (ONCE, {"type": "phase", "phase": 1, "repeat": False}, {}):
        items = _advise(_spec(_process_value(trigger=trigger, outputs=[_output("reply")])))
        assert _paths(items) == [_path("respond", "reply", "actor_fields")], trigger


@pytest.mark.parametrize("mode", MODEL_MODES)
def test_a_process_without_actors_is_not_warned_about(mode: str) -> None:
    process = _process_value(mode=mode, actors=None, trigger=REPEATING)
    assert _advise(_spec(process)) == []


@pytest.mark.parametrize("with_actors", [True, False], ids=["actors", "no-actors"])
@pytest.mark.parametrize("mode", OTHER_MODES)
def test_a_process_of_another_mode_is_not_warned_about(mode: str, with_actors: bool) -> None:
    process = _process_value(mode=mode, actors=USERS if with_actors else None, trigger=REPEATING)
    assert _advise(_spec(process)) == []


def test_a_process_with_no_outputs_is_not_warned_about() -> None:
    # A generative process must declare outputs (``OpennessSpec`` refuses one
    # without), so the model process with none is a semantic evaluator.
    process = _process_value(mode="semantic-evaluator", trigger=REPEATING, outputs=[])
    assert _advise(_spec(process)) == []


def test_only_the_applicable_processes_are_warned_about() -> None:
    """Criterion 4 within one section: the warned processes are exactly the model
    processes with actors."""
    openness = _spec(
        _process_value("warned", trigger=REPEATING, outputs=[_output("reply")]),
        _process_value("no-actors", actors=None, trigger=REPEATING, outputs=[_output("a")]),
        _process_value("rules", "deterministic", trigger=REPEATING, outputs=[_output("b")]),
        _process_value("silent", "semantic-evaluator", trigger=REPEATING, outputs=[]),
    )
    assert _paths(_advise(openness)) == sorted(
        [_path("warned", "reply", "actor_fields"), _path("warned", "reply", "phase_fields")]
    )


# === Criterion 5: the openness section alone ===============================================


def test_the_items_do_not_depend_on_a_schema_being_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    openness = _spec(_process_value(trigger=REPEATING, outputs=[_output("reply")]))
    monkeypatch.chdir(tmp_path)
    without = _advise(openness)
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "reply-schema.json").write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {"user_id": {"type": "string"}, "round": {"type": "integer"}},
            }
        )
    )
    with_schema = _advise(openness)
    assert without == with_schema
    assert len(without) == 2


# === Criteria 6 to 8: the agent-path openness preview ====================================


PROCESS = "respond-to-read"
ARTIFACT = "reader-response"


def _respond(**fields: Any) -> dict[str, Any]:
    """The reproduction's process: generative, with actors, every round."""
    return {
        "id": PROCESS,
        "executor": {"mode": "generative", "model_profile": PROFILE},
        "context_policy": "public",
        "openness_rationale": "Readers answer in their own words.",
        "closure_rationale": "The engine decides when they read.",
        "prompt_ref": "respond-prompt",
        "actors": copy.deepcopy(USERS),
        "trigger": {"type": "phase", "phase": 1, "repeat": True},
        "outputs": [{"artifact_type": ARTIFACT, "schema_ref": "response-schema", **fields}],
    }


DECLARED = {"actor_fields": ["user_id"], "phase_fields": ["round"]}
DECLARED_STUDY = "declared-study"


def _openness_operations(**fields: Any) -> list[dict[str, Any]]:
    return [
        {"op": "replace", "path": "/openness/processes", "value": [_respond(**fields)]},
        {"op": "add", "path": "/prompts/respond-prompt", "value": "Respond to {context}"},
    ]


def _preview_openness(
    service: GenesisService,  # noqa: F811
    study: str = STUDY,
    **fields: Any,
) -> tuple[str, dict[str, Any]]:
    """An agent session on ``study`` through study-foundation, then openness
    proposed and previewed."""
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    session_id = _start_agent(service, study)
    _propose(service, session_id, list(STAGE_PATCHES["study-foundation"]))
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    view = _propose(service, session_id, _openness_operations(**fields))
    assert AgentScriptedProvider.calls == []
    return session_id, view


def _validation(view: dict[str, Any]) -> dict[str, Any]:
    preview = view.get("pending_preview") or view
    return dict(preview["validation"])


def _coded(items: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [item for item in items or [] if item.get("code") == CODE]


def _ends(item: dict[str, Any], key: str) -> bool:
    return bool(re.search(rf"[./]{key}$", str(item.get("path", ""))))


def test_the_openness_preview_warns_about_both_keys(service: GenesisService) -> None:  # noqa: F811
    """Criterion 6, the reproduction: two warnings, naming each key."""
    _, view = _preview_openness(service)
    validation = _validation(view)
    warned = _coded(validation.get("warnings"))
    assert len(warned) == 2, validation.get("warnings")
    [actor] = [item for item in warned if _ends(item, "actor_fields")]
    [phase] = [item for item in warned if _ends(item, "phase_fields")]
    for item, key in ((actor, "actor_fields"), (phase, "phase_fields")):
        for named in (PROCESS, ARTIFACT, key):
            assert named in str(item["message"]), item
    assert _coded(validation.get("errors")) == []
    assert _coded(validation.get("compile_errors")) == []


def test_the_openness_stage_approves_with_the_warnings(service: GenesisService) -> None:  # noqa: F811
    """Criterion 7: approval is not refused, and the errors are those of the same
    proposal with both keys declared."""
    session_id, view = _preview_openness(service)
    undeclared = _validation(view)
    assert len(_coded(undeclared.get("warnings"))) == 2
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["current_stage"] == "theory"


def test_the_errors_match_the_declared_proposal(service: GenesisService) -> None:  # noqa: F811
    """Criterion 7: ``errors`` and ``compile_errors`` are the same whether or not
    the output declares its engine-filled fields, and both approve."""
    undeclared_id, undeclared_view = _preview_openness(service)
    declared_id, declared_view = _preview_openness(service, study=DECLARED_STUDY, **DECLARED)
    undeclared = _validation(undeclared_view)
    declared = _validation(declared_view)
    assert len(_coded(undeclared.get("warnings"))) == 2
    assert undeclared.get("errors") == declared.get("errors") == []
    assert _strip(undeclared.get("compile_errors")) == _strip(declared.get("compile_errors"))
    for session_id in (undeclared_id, declared_id):
        approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
        assert approved["current_stage"] == "theory"


def _strip(items: list[dict[str, Any]] | None) -> list[tuple[Any, ...]]:
    return [
        tuple(item.get(name) for name in ("code", "path", "message", "blocking", "clears_at"))
        for item in items or []
    ]


def test_declared_fields_preview_without_the_warning(service: GenesisService) -> None:  # noqa: F811
    """Criterion 8."""
    _, view = _preview_openness(service, **DECLARED)
    validation = _validation(view)
    for key in ("warnings", "errors", "compile_errors", "compile_warnings"):
        assert _coded(validation.get(key)) == [], key


# === Criteria 9 and 10: compile ===========================================================


def _base() -> dict[str, Any]:
    return dict(json.loads(BASE.read_text()))


def _compile(tmp_path: Path, package: str) -> tuple[dict[str, Any], dict[str, Any], str]:
    """``compile_study`` of ``package`` copied unchanged into a fresh workspace."""
    genesis = GenesisService(tmp_path / "workspace")
    try:
        shutil.copytree(REPO / package, genesis.workspace / "pkg")
        build = genesis.compile_study("pkg", "builds/pkg")
        path = Path(build["path"])
        report = json.loads((path / "validation_report.json").read_text())
        manifest = json.loads((path / "build_manifest.json").read_text())
        return build, report, str(manifest["build_hash"])
    finally:
        genesis.close()


def test_a_compile_returns_and_records_the_warnings(tmp_path: Path) -> None:
    """Criterion 9: ``heatwave_feeds``' ``browse`` is generative, has actors, repeats
    and declares neither key on ``reaction``."""
    build, report, build_hash = _compile(tmp_path, "tests/fixtures/heatwave_feeds")
    expected = sorted(
        [_path("browse", "reaction", "actor_fields"), _path("browse", "reaction", "phase_fields")]
    )
    assert _paths(_coded(build["warnings"])) == expected
    assert _paths(_coded(report["warnings"])) == expected
    assert not report.get("errors")
    assert build_hash == _base()["build_hashes"]["tests/fixtures/heatwave_feeds"]


def test_the_compiler_version_is_unchanged() -> None:
    """Criterion 9: the build hash is keyed on the compiler version."""
    from genesis.compiler import StudyCompiler

    assert StudyCompiler.compiler_version == _base()["compiler_version"]


@pytest.mark.parametrize(
    ("package", "expected"),
    [
        (
            "tests/golden_studies/clickbait_mini",
            [
                _path("form-strategy", "creator-strategy", "actor_fields"),
                _path("form-strategy", "creator-strategy", "phase_fields"),
                _path("write-article", "article-title", "actor_fields"),
                _path("write-article", "article-title", "phase_fields"),
                _path("write-article", "article-body", "actor_fields"),
                _path("write-article", "article-body", "phase_fields"),
                _path("detect-clickbait", "clickbait-detection", "actor_fields"),
                _path("detect-clickbait", "clickbait-detection", "phase_fields"),
                _path("interpret-article", "user-action", "actor_fields"),
                _path("interpret-article", "user-action", "phase_fields"),
            ],
        ),
        (
            "tests/fixtures/heatwave_feeds",
            [
                _path("browse", "reaction", "actor_fields"),
                _path("browse", "reaction", "phase_fields"),
            ],
        ),
    ],
    ids=["clickbait_mini", "heatwave_feeds"],
)
def test_the_fixtures_with_such_outputs_are_warned_and_still_compile(
    tmp_path: Path, package: str, expected: list[str]
) -> None:
    """Criterion 10."""
    build, report, build_hash = _compile(tmp_path, package)
    assert _paths(_coded(build["warnings"])) == sorted(expected)
    assert not report.get("errors")
    assert build_hash == _base()["build_hashes"][package]


@pytest.mark.parametrize("package", PACKAGES)
def test_every_package_compiles_to_its_base_build_hash(tmp_path: Path, package: str) -> None:
    """Criterion 10 and the guarantee: what compiled at a6102a5 still compiles, with no
    error, to the same build hash."""
    _, report, build_hash = _compile(tmp_path, package)
    assert not report.get("errors")
    assert build_hash == _base()["build_hashes"][package]


# === Criterion 11: README ==================================================================


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    following = re.search(r"\n#{1,6} ", text[start + len(heading) :])
    end = start + len(heading) + following.start() if following else len(text)
    return text[start:end]


def test_readme_lists_the_warning_as_a_question() -> None:
    text = README.read_text()
    section = _section(text, "Compile warnings to treat as questions")
    assert CODE in section
    entry = section[section.index(CODE) :].split("\n")[0]
    assert "Question" in entry, entry
    for key in ("actor_fields", "phase_fields"):
        assert key in entry, entry


def test_readme_engine_filled_fields_says_the_preview_warns() -> None:
    text = README.read_text()
    start = text.index("Engine-filled fields")
    bullet = text[start:].split("\n- ")[0].split("\n\n")[0]
    lowered = bullet.lower()
    assert "openness preview" in lowered, bullet
    assert "warn" in lowered, bullet
