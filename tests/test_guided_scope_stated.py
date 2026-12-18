"""The guided openness stage refuses a process whose executor needs study code.

Finding BA of the 2026-12-07 clickbait guided test: platform rules were drafted
as ``deterministic`` processes, recorded as "cannot be expressed without code",
and the openness stage was approved anyway. The guided path cannot bind study
code: it writes no module, binds no ``computational`` entry point and supplies
no executor at run time. ``inert-executor-refused`` (#273) made compile refuse
an unmarked inert process, but its advice -- mark it ``supplied_at_run_time`` or
bind ``computational`` -- passed the guided approval.

These tests drive the guided service calls (``start_elicitation``,
``draft_elicitation``, ``preview_elicitation_stage``,
``approve_elicitation_stage``) with scripted replies, as
``tests/test_elicitation_approval.py`` does, and edit the draft through
``_elicitation_store.put_pending_patch``. The agent-path checks use
``StudyAssistant.inspect_package`` and ``StudyCompiler.compile``.

Issue #275, slice ``guided-scope-stated``.
"""

from __future__ import annotations

import copy
import json as _json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.providers import ProviderResponse
from genesis.service import GenesisService

GUIDED = "GUIDED_NEEDS_STUDY_CODE"
PHRASE = "the guided path cannot build it without study code"

# --- scripted provider (after tests/test_elicitation_approval.py) ----------------

STAGE_PATCHES: dict[str, list[dict[str, Any]]] = {
    "study-foundation": [
        {"op": "replace", "path": "/study/title", "value": "Guided scope study"},
        {"op": "replace", "path": "/study/description", "value": "Approved description."},
    ],
    "openness": [
        {
            "op": "replace",
            "path": "/openness/processes",
            "value": [
                {
                    "id": "compose-message",
                    "executor": {"mode": "deterministic"},
                    "context_policy": "public",
                }
            ],
        }
    ],
    "theory": [
        {"op": "replace", "path": "/theory/theory_family", "value": "exploratory"},
    ],
    "domain": [
        {"op": "add", "path": "/domain/actors/-", "value": {"id": "member"}},
    ],
    "experiment-design": [
        {"op": "replace", "path": "/protocol/time_model/end", "value": 20},
    ],
}

STAGE_DECISIONS = {
    "study-foundation": ("focal-question", "simulation-boundary", "comparison-objective"),
    "openness": (
        "open-processes",
        "actors-and-triggers",
        "information-context",
        "outputs-and-consumers",
        "executor-bindings",
        "trace-and-retry",
    ),
    "theory": (
        "theoretical-functions",
        "process-mappings",
        "causal-relations",
        "feedback-and-delays",
        "theoretical-observables",
    ),
    "domain": (
        "actors-and-population",
        "process-state",
        "artifacts-and-lifecycle",
        "visibility-and-availability",
        "updates-and-mechanisms",
        "initialization-and-provenance",
    ),
    "experiment-design": (
        "time-and-termination",
        "conditions-and-interventions",
        "randomness-and-matching",
        "model-and-schema-freezing",
        "outcome-plan",
    ),
}


def _evaluation_stage(prompt: str) -> str:
    match = re.search(r"## Current stage\n.* — ([a-z0-9-]+)", prompt)
    return match.group(1) if match else "study-foundation"


def _pending_turn(prompt: str) -> int:
    match = re.search(r"Pending researcher turn: (\d+)", prompt)
    return int(match.group(1)) if match else 1


class _ScriptedProvider:
    provider = "scripted"

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: Any) -> ProviderResponse:
        prompt = request.prompt
        if "Evaluate the researcher's most recent answer" in prompt:
            stage_id = _evaluation_stage(prompt)
            pending_turn = _pending_turn(prompt)
            text = _json.dumps(
                {
                    "status": "ready_to_draft",
                    "summary": "Stage settled.",
                    "evidence": [{"claim": "Accepted.", "source_turns": [pending_turn]}],
                    "decision_coverage": [
                        {
                            "decision_id": decision_id,
                            "status": "covered",
                            "evidence_turns": [pending_turn],
                        }
                        for decision_id in STAGE_DECISIONS[stage_id]
                    ],
                    "ambiguities": [],
                }
            )
        else:
            base_version = 1
            base_match = re.search(r"Base specification version: (\d+)", prompt)
            if base_match:
                base_version = int(base_match.group(1))
            stage_id = "study-foundation"
            match = re.search(r"Stage: .*\((.*)\)", prompt)
            if match:
                stage_id = match.group(1)
            operations = STAGE_PATCHES.get(stage_id, [])
            text = _json.dumps(
                {
                    "stage_id": stage_id,
                    "base_specification_version": base_version,
                    "operations": operations,
                    "evidence": [
                        {"target": operation["path"], "source_turns": [1]}
                        for operation in operations
                    ],
                    "assumptions": [],
                    "unresolved_questions": [],
                    "affected_checklist_items": [],
                }
            )
        return ProviderResponse(text, self.provider, "m", "req-1", parsed=_json.loads(text))


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _ScriptedProvider)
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
    genesis.create_specification({"id": "stage-study", "title": "Start", "description": "draft"})
    try:
        yield genesis
    finally:
        genesis.close()


# --- session helpers ----------------------------------------------------------------


def _answer(service: GenesisService, session_id: str) -> None:
    service.submit_elicitation_message(session_id, "An answer.")


def _draft_and_approve(service: GenesisService, session_id: str) -> dict[str, Any]:
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    return service.approve_elicitation_stage(session_id, approved_by="researcher")


def _start(service: GenesisService) -> str:
    session = service.start_elicitation(
        {
            "specification_id": "stage-study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    return str(session["session_id"])


def _at_openness_with_draft(service: GenesisService) -> str:
    """A session whose study-foundation is approved and whose openness draft is pending."""
    sid = _start(service)
    _answer(service, sid)
    _draft_and_approve(service, sid)
    assert service.get_elicitation(sid)["current_stage"] == "openness"
    _answer(service, sid)
    service.draft_elicitation(sid)
    return sid


OUTPUT = {"artifact_type": "strategy", "schema_ref": "creator-strategy-schema"}
EFFECT = {"field": "counter", "op": "set"}

MARKED = {"mode": "deterministic", "supplied_at_run_time": True}
COMPUTATIONAL = {"mode": "computational", "parameters": {"entry_point": "study_code:distribute"}}
STOCHASTIC = {"mode": "stochastic", "parameters": {"function": "study_code:sample"}}
GENERATIVE = {"mode": "generative", "model_profile": "assistant"}


def _process(
    pid: str,
    executor: dict[str, Any],
    *,
    outputs: bool = False,
    effects: bool = False,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": pid,
        "executor": copy.deepcopy(executor),
        "context_policy": "public",
    }
    if outputs:
        process["outputs"] = [dict(OUTPUT)]
    if effects:
        process["state_effects"] = [dict(EFFECT)]
    if executor.get("mode") == "generative":
        process["prompt_ref"] = pid
        process["openness_rationale"] = "What is written cannot be fixed in advance."
        process["closure_rationale"] = "Everything else is fixed by the design."
        process.setdefault("outputs", [dict(OUTPUT)])
    return process


def _set_processes(service: GenesisService, sid: str, processes: list[dict[str, Any]]) -> dict:
    """Replace the pending openness draft's processes; return the stored patch."""
    stored = service._elicitation_engine.require_session(sid)
    patch = copy.deepcopy(stored.pending_patch)
    patch["operations"][0]["value"] = copy.deepcopy(processes)
    prompts = {
        process["id"]: "Write one message. Authorised context: {context}"
        for process in processes
        if process["executor"].get("mode") == "generative"
    }
    if prompts:
        patch["operations"].append({"op": "replace", "path": "/prompts", "value": prompts})
    service._elicitation_store.put_pending_patch(sid, patch)
    return patch


def _preview_errors(service: GenesisService, sid: str) -> list[dict[str, Any]]:
    preview = service.preview_elicitation_stage(sid)["pending_preview"]
    return list(preview["validation"]["errors"])


def _guided(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [error for error in errors if error.get("code") == GUIDED]


def _refusal(service: GenesisService, sid: str) -> str:
    with pytest.raises(ValueError) as raised:
        service.approve_elicitation_stage(sid, approved_by="researcher")
    return str(raised.value)


def _assert_guided_preview(errors: list[dict[str, Any]], pid: str) -> None:
    guided = _guided(errors)
    assert len(guided) == 1, errors
    assert pid in guided[0]["message"]
    assert PHRASE in guided[0]["message"]


# --- criterion 1: a marked deterministic process is refused -------------------------


def test_a_marked_deterministic_process_is_refused_at_openness(
    service: GenesisService,
) -> None:
    sid = _at_openness_with_draft(service)
    _set_processes(service, sid, [_process("compose-message", MARKED, outputs=True)])
    _assert_guided_preview(_preview_errors(service, sid), "compose-message")
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert "compose-message" in refusal
    assert service.get_elicitation(sid)["current_stage"] == "openness"


# --- criterion 2: code bindings are refused, with and without declared work ---------


@pytest.mark.parametrize(
    "executor",
    [COMPUTATIONAL, STOCHASTIC],
    ids=["computational", "stochastic"],
)
@pytest.mark.parametrize(
    ("outputs", "effects"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["no-work", "outputs", "effects", "outputs-and-effects"],
)
def test_a_code_bound_process_is_refused_at_openness(
    service: GenesisService, executor: dict[str, Any], outputs: bool, effects: bool
) -> None:
    sid = _at_openness_with_draft(service)
    process = _process("compose-message", executor, outputs=outputs, effects=effects)
    _set_processes(service, sid, [process])
    _assert_guided_preview(_preview_errors(service, sid), "compose-message")
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert "compose-message" in refusal
    assert PHRASE in refusal


def test_a_marked_process_with_no_declared_work_is_refused(service: GenesisService) -> None:
    """The marker says the run supplies a callable, whatever the process declares."""
    sid = _at_openness_with_draft(service)
    _set_processes(service, sid, [_process("compose-message", MARKED)])
    _assert_guided_preview(_preview_errors(service, sid), "compose-message")
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert "compose-message" in refusal


# --- criterion 3: an unmarked inert process carries both errors ---------------------


@pytest.mark.parametrize(
    "executor",
    [{"mode": "deterministic"}, {}],
    ids=["explicit-deterministic", "empty-executor"],
)
def test_an_inert_state_writer_shows_the_guided_and_compiler_errors(
    service: GenesisService, executor: dict[str, Any]
) -> None:
    sid = _at_openness_with_draft(service)
    _set_processes(service, sid, [_process("compose-message", executor, effects=True)])
    errors = _preview_errors(service, sid)
    _assert_guided_preview(errors, "compose-message")
    inert = [error for error in errors if error.get("code") == "EXECUTOR_INERT"]
    assert inert and "compose-message" in inert[0]["message"], errors
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert PHRASE in refusal


# --- criterion 4: every offending process is named ----------------------------------


def test_each_offending_process_gets_its_own_error(service: GenesisService) -> None:
    sid = _at_openness_with_draft(service)
    _set_processes(
        service,
        sid,
        [
            _process("compose-message", MARKED, outputs=True),
            _process("settle-market", COMPUTATIONAL, effects=True),
        ],
    )
    guided = _guided(_preview_errors(service, sid))
    assert len(guided) == 2, guided
    named = {
        pid for pid in ("compose-message", "settle-market") for g in guided if pid in g["message"]
    }
    assert named == {"compose-message", "settle-market"}
    for error in guided:
        assert PHRASE in error["message"]
        # One process per error.
        assert ("compose-message" in error["message"]) != ("settle-market" in error["message"])
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert "compose-message" in refusal
    assert "settle-market" in refusal


# --- criterion 5: executors the package builds are not refused ----------------------

EXEMPT = {
    "generative": GENERATIVE,
    "rule": {"mode": "rule", "parameters": {"rules": []}},
    "state-transition": {
        "mode": "state-transition",
        "parameters": {"operations": [{"op": "set", "state": "count", "value": 5}]},
    },
    "recorded_artifact": {"mode": "recorded_artifact"},
    "extension": {"mode": "extension", "extension_ref": "fixture-extension"},
    "bare-deterministic": {"mode": "deterministic"},
}


@pytest.mark.parametrize("name", sorted(EXEMPT))
def test_an_executor_the_package_builds_has_no_guided_error(
    service: GenesisService, name: str
) -> None:
    sid = _at_openness_with_draft(service)
    _set_processes(service, sid, [_process("compose-message", EXEMPT[name])])
    assert _guided(_preview_errors(service, sid)) == []


@pytest.mark.parametrize("name", ["generative", "bare-deterministic"])
def test_an_executor_the_package_builds_is_approved(service: GenesisService, name: str) -> None:
    sid = _at_openness_with_draft(service)
    _set_processes(service, sid, [_process("compose-message", EXEMPT[name])])
    service.preview_elicitation_stage(sid)
    approved = service.approve_elicitation_stage(sid, approved_by="researcher")
    assert approved["current_stage"] == "theory"
    assert approved["stages"]["openness"]["status"] == "approved"


# --- criterion 6: the agent path is unchanged ---------------------------------------


def _write_package(root: Path, process: dict[str, Any]) -> Path:
    """A minimal package around one process (after ``_write_package`` in test_engine_gaps)."""
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "agent-study"}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "agent-study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": [{"id": "counter", "value_type": "integer", "initial": 0}],
            "visibility": [{"id": "ctx", "allow": ["counter"]}],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": [process]},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    return source


@pytest.mark.parametrize(
    "executor",
    [MARKED, COMPUTATIONAL, STOCHASTIC],
    ids=["marked-deterministic", "computational", "stochastic"],
)
def test_the_agent_path_still_inspects_and_compiles_code_bound_processes(
    tmp_path: Path, executor: dict[str, Any]
) -> None:
    from genesis.assistant import StudyAssistant
    from genesis.compiler import StudyCompiler

    process = {
        "id": "settle",
        "executor": copy.deepcopy(executor),
        "context_policy": "ctx",
        "trigger": {"phase": 0, "repeat": True},
        "state_effects": [{"field": "counter", "op": "set"}],
    }
    source = _write_package(tmp_path, process)
    report = StudyAssistant().inspect_package(source).as_dict()
    text = _json.dumps(report)
    assert GUIDED not in text
    StudyCompiler(source).compile(tmp_path / "build")
    validation = (tmp_path / "build" / "validation_report.json").read_text()
    assert GUIDED not in validation


# --- criterion 8: the unchanged re-approval branch refuses too ----------------------


def test_reapproving_a_reopened_openness_stage_refuses_a_marked_process(
    service: GenesisService,
) -> None:
    sid = _start(service)
    for _stage in ("study-foundation", "openness"):
        _answer(service, sid)
        _draft_and_approve(service, sid)
    assert service.get_elicitation(sid)["current_stage"] == "theory"
    # Reopen upstream: openness becomes needs_review with no pending draft.
    service.reopen_elicitation_stage(sid, "study-foundation")
    _answer(service, sid)
    _draft_and_approve(service, sid)
    session = service.get_elicitation(sid)
    assert session["current_stage"] == "openness"
    assert session["stages"]["openness"]["status"] == "needs_review"
    assert service._elicitation_engine.require_session(sid).pending_patch is None
    # The accepted package holds a marked process, as one approved before the
    # guided refusal existed would.
    openness = service._specification_dir("stage-study") / "openness.yaml"
    document = yaml.safe_load(openness.read_text())
    document["processes"][0]["executor"] = dict(MARKED)
    openness.write_text(yaml.safe_dump(document, sort_keys=False))
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert "compose-message" in refusal
    assert service.get_elicitation(sid)["current_stage"] == "openness"


# --- criterion 9: a refusal writes nothing, and the draft can be repaired -----------


def _snapshot(service: GenesisService) -> dict[str, Any]:
    directory = service._specification_dir("stage-study")
    metadata = service.get_specification("stage-study")
    return {
        "version": metadata["version"],
        "approvals": copy.deepcopy(metadata.get("elicitation_approvals", [])),
        "files": {
            str(path.relative_to(directory)): path.read_bytes()
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        },
    }


def test_a_refused_openness_approval_writes_nothing_and_can_be_repaired(
    service: GenesisService,
) -> None:
    sid = _at_openness_with_draft(service)
    patch = _set_processes(service, sid, [_process("compose-message", MARKED, outputs=True)])
    service.preview_elicitation_stage(sid)
    before = _snapshot(service)
    _refusal(service, sid)
    after = _snapshot(service)
    assert after["version"] == before["version"]
    assert after["approvals"] == before["approvals"]
    assert after["files"] == before["files"]
    session = service.get_elicitation(sid)
    assert session["current_stage"] == "openness"
    assert session["stages"]["openness"]["status"] != "approved"
    stored = service._elicitation_engine.require_session(sid)
    assert stored.pending_patch is not None
    assert stored.pending_patch["operations"] == patch["operations"]
    # Replace the executor with one the package builds; the same session approves.
    _set_processes(
        service,
        sid,
        [_process("compose-message", {"mode": "recorded_artifact"}, outputs=True)],
    )
    assert _guided(_preview_errors(service, sid)) == []
    approved = service.approve_elicitation_stage(sid, approved_by="researcher")
    assert approved["current_stage"] == "theory"
    assert service.get_specification("stage-study")["version"] == before["version"] + 1
