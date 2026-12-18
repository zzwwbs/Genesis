"""A path one stage owns under another stage's section takes its value only from it.

Issue #177 (first part of the planned slice ``factor-before-delivery-wiring``,
finding K of the 2026-12-02 guided recheck). A workflow package may give a stage a
path lying under another stage's section, as ``/protocol/factors`` under
``/protocol``. ``SpecificationPatch.validate_owned_paths`` checks only the current
stage's prefixes, so on the base the stage owning ``/protocol`` rewrites
``/protocol/factors`` freely, and ``attribute_specification_error`` names the first
stage with any path under the section.

The fixture workflow is the shipped ``three-layer-study`` copied into ``tmp_path``
with one change: study foundation also owns ``/protocol/factors``, and its
``comparison-objective`` decision targets it. It is selected with
``GENESIS_WORKFLOWS``; ``workflows/`` is never written. Since Issue #181 the shipped
top-level package is 2.0, which already makes that change; the fixture copies the
kept 1.0 (``workflows/three-layer-study/versions/1.0``) instead, and the shipped
top-level package only while no 1.0 is kept, when it is itself 1.0.

The sessions replay the scripted heatwave conversation
(``tests/golden_conversations/heatwave.yaml``), whose experiment-design draft
declares the factor ``warning-timing`` (early, late) and whose domain draft reads
it in the ``official-context`` gate. In the fixture's sessions study foundation's
draft also adds ``/protocol/factors`` with that value, unless a test says it
approves none.

Entry points: ``GenesisService`` with ``GENESIS_WORKFLOWS`` and its elicitation
methods (``start_elicitation``, ``submit_elicitation_message`` -- a message to a
stage awaiting approval is feedback and redrafts --, ``draft_elicitation``,
``edit_elicitation_draft``, ``preview_elicitation_stage``,
``approve_elicitation_stage``), ``WorkflowRegistry`` and
``attribute_specification_error``. Assistant replies are scripted; no provider is
called.

A refused draft or feedback redraft records the assistant attempts it made, as
every refused draft does today (``last_assistant_attempts``, with the session's
``updated_at``); that record is the only part of the session store such a refusal
may change. A refused section edit
changes nothing.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SHIPPED = REPO / "workflows" / "three-layer-study"
KEPT_1_0 = SHIPPED / "versions" / "1.0"
HEATWAVE = Path(__file__).resolve().parent / "golden_conversations" / "heatwave.yaml"
WORKFLOW_ID = "three-layer-study"
SPECIFICATION_ID = "owned-factors"
PROFILE = {
    "id": "assistant",
    "provider": "openai-compatible",
    "base_url": "https://example.test/v1",
    "model": "scripted-model",
    "api_key_env": "GENESIS_FAKE_KEY",
}
PROTECTED = "/protocol/factors"
OWNER = "study-foundation"
BROAD_OWNER = "experiment-design"
FACTORS = [{"id": "warning-timing", "levels": ["early", "late"]}]
CHANGED_FACTORS = [{"id": "warning-timing", "levels": ["early", "late", "never"]}]
FACTOR_PATH = "condition.factors.warning-timing"
# The FACTOR_UNREAD message, as an approval refusal renders it.
UNREAD_MESSAGE = "factor 'warning-timing' is declared, but no trigger predicate"
STAGE_ORDER = ("study-foundation", "openness", "theory", "domain", "experiment-design")


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its scripted-reply helpers are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_owned_path_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GOLDEN = _load_test_module("test_elicitation_golden_conversations")
HEATWAVE_STAGES: dict[str, Any] = yaml.safe_load(HEATWAVE.read_text())["stages"]


# --- scripted assistant ----------------------------------------------------------


class ScriptedProvider:
    """Answers every evaluation ready-to-draft and every draft from ``drafts``."""

    provider = "scripted"
    drafts: dict[str, list[dict[str, Any]]] = {}

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: Any) -> Any:
        from genesis.providers import ProviderResponse

        prompt = request.prompt
        payload: dict[str, Any]
        if prompt.startswith("# What the researcher said"):
            payload = {"findings": []}
        elif "Evaluate the researcher's most recent answer" in prompt:
            stage_id = GOLDEN._evaluation_stage(prompt)
            turn = GOLDEN._pending_turn(prompt)
            payload = {
                "status": "ready_to_draft",
                "summary": "Stage settled by the researcher's answer.",
                "evidence": [{"claim": "The researcher answered.", "source_turns": [turn]}],
                "decision_coverage": GOLDEN._decision_coverage(stage_id, turn),
                "ambiguities": [],
            }
        else:
            match = re.search(r"Stage: .*\(([a-z0-9-]+)\)", prompt)
            if match is None:
                payload = {"findings": []}
            else:
                stage_id = match.group(1)
                base = re.search(r"Base specification version: (\d+)", prompt)
                operations = copy.deepcopy(type(self).drafts[stage_id])
                payload = {
                    "stage_id": stage_id,
                    "base_specification_version": int(base.group(1)) if base else 1,
                    "operations": operations,
                    "evidence": [
                        {"target": operation["path"], "source_turns": [1]}
                        for operation in operations
                    ],
                    "assumptions": [],
                    "unresolved_questions": [],
                    "affected_checklist_items": [],
                }
        text = json.dumps(payload)
        return ProviderResponse(text, self.provider, "scripted-model", "scripted", parsed=payload)


def _heatwave_drafts(*, factors_at_foundation: bool) -> dict[str, list[dict[str, Any]]]:
    drafts = {
        stage_id: copy.deepcopy(stage["draft"]) for stage_id, stage in HEATWAVE_STAGES.items()
    }
    if factors_at_foundation:
        drafts[OWNER].append({"op": "add", "path": PROTECTED, "value": copy.deepcopy(FACTORS)})
    return drafts


def _domain_without_read_site() -> list[dict[str, Any]]:
    """The heatwave domain draft with the factor's only read site removed."""
    operations = copy.deepcopy(HEATWAVE_STAGES["domain"]["draft"])
    for operation in operations:
        if operation["path"] == "/domain/visibility":
            for policy in operation["value"]:
                if policy["id"] == "official-context":
                    policy["allow"] = ["users"]
                    policy.pop("available_when", None)
    text = json.dumps(operations)
    assert FACTOR_PATH not in text and "condition" not in text.replace("conditions", "")
    return operations


# --- the fixture workflow and the session ----------------------------------------


def _source_1_0() -> Path:
    """The kept 1.0 package; before it is kept, the shipped package, which is 1.0."""
    return KEPT_1_0 if KEPT_1_0.is_dir() else SHIPPED


def _install_fixture_workflow(root: Path) -> Path:
    """Copy the shipped package and give study foundation ``/protocol/factors``."""
    package = root / WORKFLOW_ID
    shutil.copytree(_source_1_0(), package, ignore=shutil.ignore_patterns("versions"))
    assert yaml.safe_load((package / "workflow.yaml").read_text())["version"] == "1.0"
    stage_file = package / "stages" / "00-study-foundation.yaml"
    document = yaml.safe_load(stage_file.read_text())
    assert document["id"] == OWNER
    document["owned_paths"] = [*document["owned_paths"], PROTECTED]
    for decision in document["critical_decisions"]:
        if decision["id"] == "comparison-objective":
            decision["target_paths"] = [*decision["target_paths"], PROTECTED]
    stage_file.write_text(yaml.safe_dump(document, sort_keys=False))
    return root


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.root = _install_fixture_workflow(tmp_path / "workflows")
        self.workspace = tmp_path / "workspace"
        self.service: Any = None
        self.session_id = ""

    @property
    def specification_dir(self) -> Path:
        return self.workspace / ".genesis" / "specifications" / SPECIFICATION_ID

    def store_path(self) -> Path:
        paths = list(self.workspace.rglob("elicitation-sessions.json"))
        assert len(paths) == 1, paths
        return paths[0]

    def specification_bytes(self) -> dict[str, bytes]:
        snapshot = {
            str(path.relative_to(self.specification_dir)): path.read_bytes()
            for path in sorted(self.specification_dir.rglob("*"))
            if path.is_file() and not path.name.endswith(".lock")
        }
        assert snapshot
        return snapshot

    def snapshot(self) -> tuple[bytes, dict[str, bytes]]:
        return self.store_path().read_bytes(), self.specification_bytes()

    def accepted_protocol(self) -> dict[str, Any]:
        return yaml.safe_load((self.specification_dir / "protocol.yaml").read_text())

    def stored_session(self) -> dict[str, Any]:
        return dict(json.loads(self.store_path().read_bytes())["sessions"][self.session_id])

    def view(self) -> dict[str, Any]:
        return dict(self.service.get_elicitation(self.session_id))


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    environment = Env(tmp_path)
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(environment.root))
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", ScriptedProvider)
    ScriptedProvider.drafts = _heatwave_drafts(factors_at_foundation=True)
    return environment


def _answer(stage_id: str) -> str:
    return str(HEATWAVE_STAGES[stage_id]["answers"][0])


def _start(env: Env) -> None:
    from genesis.service import GenesisService

    env.service = GenesisService(env.workspace)
    env.service.create_model_profile(dict(PROFILE))
    env.service.create_specification(
        {"id": SPECIFICATION_ID, "title": "Owned factors", "description": "Heatwave warnings."}
    )
    view = env.service.start_elicitation(
        {
            "specification_id": SPECIFICATION_ID,
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": PROFILE["id"],
            "researcher_id": "researcher",
        }
    )
    env.session_id = str(view["session_id"])


def _approve_current_stage(env: Env) -> dict[str, Any]:
    stage_id = env.view()["current_stage"]
    env.service.submit_elicitation_message(env.session_id, _answer(stage_id))
    env.service.draft_elicitation(env.session_id)
    env.service.preview_elicitation_stage(env.session_id)
    return dict(env.service.approve_elicitation_stage(env.session_id, approved_by="researcher"))


def _session_at(env: Env, stage_id: str) -> None:
    """Start a session and approve every stage before ``stage_id``."""
    _start(env)
    for earlier in STAGE_ORDER[: STAGE_ORDER.index(stage_id)]:
        assert env.view()["current_stage"] == earlier
        _approve_current_stage(env)
    assert env.view()["current_stage"] == stage_id


def _at_experiment_design_answered(env: Env) -> None:
    """At experiment design, with the researcher's answer in and no draft yet."""
    _session_at(env, BROAD_OWNER)
    env.service.submit_elicitation_message(env.session_id, _answer(BROAD_OWNER))


def _at_experiment_design_drafted(env: Env) -> None:
    """At experiment design, with the heatwave draft pending approval."""
    _at_experiment_design_answered(env)
    env.service.draft_elicitation(env.session_id)
    env.service.preview_elicitation_stage(env.session_id)


def _protocol_section(env: Env, **changes: Any) -> dict[str, Any]:
    """The accepted protocol section with the heatwave draft's protocol values applied."""
    protocol = env.accepted_protocol()
    for operation in HEATWAVE_STAGES[BROAD_OWNER]["draft"]:
        if operation["path"].startswith("/protocol/"):
            protocol[operation["path"].removeprefix("/protocol/")] = copy.deepcopy(
                operation["value"]
            )
    protocol.update(changes)
    return protocol


def _without_factors(protocol: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in protocol.items() if key != "factors"}


def _later_time_model() -> dict[str, Any]:
    return {"type": "rounds", "start": 1, "end": 6, "step": 1}


def _message(exc: BaseException) -> str:
    return str(exc.args[0]) if exc.args else str(exc)


def _assert_refusal_names_owner(exc: BaseException) -> None:
    message = _message(exc)
    assert "PATCH_PATH_FORBIDDEN" in message, message
    assert OWNER in message, message
    assert PROTECTED in message, message


def _without_attempts(store: bytes) -> dict[str, Any]:
    document = json.loads(store)
    for session in document.get("sessions", {}).values():
        session.pop("last_assistant_attempts", None)
        session.pop("updated_at", None)
    return dict(document)


def _assert_draft_refusal_left_nothing(
    env: Env, before: tuple[bytes, dict[str, bytes]], factors: Any
) -> None:
    store, specification = env.snapshot()
    assert specification == before[1]
    assert _without_attempts(store) == _without_attempts(before[0])
    assert _canonical_equal(env.accepted_protocol().get("factors", []), factors)


def _canonical_equal(stored: list[dict[str, Any]], expected: Any) -> bool:
    """A stored factor list equals the expected one up to the canonical defaults."""
    if not isinstance(expected, list) or len(stored) != len(expected):
        return False
    return all(
        {key: value for key, value in item.items() if key in want} == want
        for item, want in zip(stored, expected, strict=True)
    )


# --- Criterion 1: a stage writes its own protected path ----------------------------


def test_study_foundation_writes_the_factors_it_owns(env: Env) -> None:
    """Criterion 1: the fixture gives study foundation the path, so its draft is accepted."""
    _start(env)
    env.service.submit_elicitation_message(env.session_id, _answer(OWNER))
    env.service.draft_elicitation(env.session_id)
    view = env.service.preview_elicitation_stage(env.session_id)
    assert view["current_stage"] == OWNER
    approved = env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    assert approved["current_stage"] == "openness"
    assert _canonical_equal(env.accepted_protocol()["factors"], FACTORS)


# --- Criterion 2: the broader owner cannot change them --------------------------------

DRAFT_OPERATIONS: dict[str, list[dict[str, Any]]] = {
    "replace-factors": [{"op": "replace", "path": PROTECTED, "value": CHANGED_FACTORS}],
    "replace-levels-under-factors": [
        {"op": "replace", "path": f"{PROTECTED}/0/levels", "value": ["early", "late", "never"]}
    ],
    "add-a-factor": [
        {"op": "add", "path": f"{PROTECTED}/-", "value": {"id": "tone", "levels": ["a", "b"]}}
    ],
    "remove-factors": [{"op": "remove", "path": PROTECTED}],
    "own-paths-and-replace-factors": [
        {"op": "replace", "path": "/protocol/time_model", "value": _later_time_model()},
        {"op": "replace", "path": PROTECTED, "value": CHANGED_FACTORS},
    ],
}


@pytest.mark.parametrize("operations", list(DRAFT_OPERATIONS.values()), ids=list(DRAFT_OPERATIONS))
def test_an_experiment_design_draft_changing_the_factors_is_refused(
    env: Env, operations: list[dict[str, Any]]
) -> None:
    """Criterion 2(a): on the base each of these drafts is accepted."""
    _at_experiment_design_answered(env)
    ScriptedProvider.drafts[BROAD_OWNER] = operations
    before = env.snapshot()
    with pytest.raises(ValueError) as refused:
        env.service.draft_elicitation(env.session_id)
    _assert_refusal_names_owner(refused.value)
    _assert_draft_refusal_left_nothing(env, before, FACTORS)
    assert env.stored_session()["pending_patch"] is None


WHOLE_SECTION: dict[str, Any] = {
    "omits-factors": lambda env: _without_factors(_protocol_section(env)),
    "changes-factors": lambda env: _protocol_section(env, factors=CHANGED_FACTORS),
    "empties-factors": lambda env: _protocol_section(env, factors=[]),
}


@pytest.mark.parametrize("section", list(WHOLE_SECTION.values()), ids=list(WHOLE_SECTION))
def test_an_experiment_design_draft_replacing_protocol_without_the_factors_is_refused(
    env: Env, section: Any
) -> None:
    """Criterion 2(b): a whole-section replace that changes or omits the factors."""
    _at_experiment_design_answered(env)
    ScriptedProvider.drafts[BROAD_OWNER] = [
        {"op": "replace", "path": "/protocol", "value": section(env)}
    ]
    before = env.snapshot()
    with pytest.raises(ValueError) as refused:
        env.service.draft_elicitation(env.session_id)
    _assert_refusal_names_owner(refused.value)
    _assert_draft_refusal_left_nothing(env, before, FACTORS)
    assert env.stored_session()["pending_patch"] is None


FEEDBACK_REDRAFTS: dict[str, Any] = {
    "replace-factors": lambda env: [{"op": "replace", "path": PROTECTED, "value": CHANGED_FACTORS}],
    "remove-factors": lambda env: [{"op": "remove", "path": PROTECTED}],
    "replace-protocol-omitting-factors": lambda env: [
        {"op": "replace", "path": "/protocol", "value": _without_factors(_protocol_section(env))}
    ],
}


@pytest.mark.parametrize("redraft", list(FEEDBACK_REDRAFTS.values()), ids=list(FEEDBACK_REDRAFTS))
def test_a_feedback_redraft_changing_the_factors_is_refused(env: Env, redraft: Any) -> None:
    """Criterion 2(c): feedback on a pending draft redrafts; that redraft is refused."""
    _at_experiment_design_drafted(env)
    pending = env.stored_session()["pending_patch"]
    assert pending is not None
    ScriptedProvider.drafts[BROAD_OWNER] = redraft(env)
    before = env.snapshot()
    with pytest.raises(ValueError) as refused:
        env.service.submit_elicitation_message(
            env.session_id, "Drop the late level; the warning only goes out early."
        )
    _assert_refusal_names_owner(refused.value)
    _assert_draft_refusal_left_nothing(env, before, FACTORS)
    assert env.stored_session()["pending_patch"] == pending


SECTION_EDITS: dict[str, Any] = {
    "changes-factors": lambda env: _protocol_section(env, factors=CHANGED_FACTORS),
    "removes-factors": lambda env: _without_factors(_protocol_section(env)),
    "empties-factors": lambda env: _protocol_section(env, factors=[]),
}


@pytest.mark.parametrize("section", list(SECTION_EDITS.values()), ids=list(SECTION_EDITS))
def test_a_section_edit_of_protocol_changing_the_factors_is_refused(env: Env, section: Any) -> None:
    """Criterion 2(d): on the base the portal's section editor overwrites the factors."""
    _at_experiment_design_drafted(env)
    content = yaml.safe_dump(section(env), sort_keys=False)
    before = env.snapshot()
    with pytest.raises(ValueError) as refused:
        env.service.edit_elicitation_draft(env.session_id, "protocol.yaml", content)
    _assert_refusal_names_owner(refused.value)
    assert env.snapshot() == before


def test_a_section_edit_with_no_pending_draft_changing_the_factors_is_refused(
    env: Env,
) -> None:
    """Criterion 2(d), from the accepted package: the edit starts from an empty patch."""
    _at_experiment_design_answered(env)
    content = yaml.safe_dump(_protocol_section(env, factors=CHANGED_FACTORS), sort_keys=False)
    before = env.snapshot()
    with pytest.raises(ValueError) as refused:
        env.service.edit_elicitation_draft(env.session_id, "protocol.yaml", content)
    _assert_refusal_names_owner(refused.value)
    assert env.snapshot() == before


# --- Criterion 3: keeping the factors is accepted ---------------------------------


def test_a_draft_keeping_the_factors_and_changing_time_model_is_approved(env: Env) -> None:
    """Criterion 3: the heatwave draft writes /protocol/factors with the approved value."""
    _at_experiment_design_answered(env)
    draft = copy.deepcopy(HEATWAVE_STAGES[BROAD_OWNER]["draft"])
    assert {"op": "replace", "path": PROTECTED, "value": FACTORS} in draft
    ScriptedProvider.drafts[BROAD_OWNER] = draft
    env.service.draft_elicitation(env.session_id)
    env.service.preview_elicitation_stage(env.session_id)
    view = env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    assert view["stages"][BROAD_OWNER]["status"] == "approved", view["stages"][BROAD_OWNER]
    protocol = env.accepted_protocol()
    assert _canonical_equal(protocol["factors"], FACTORS)
    assert protocol["time_model"]["end"] == 4


def test_a_whole_protocol_replace_carrying_the_factors_unchanged_is_accepted(env: Env) -> None:
    """Criterion 3: a whole-section replace keeping the factors previews."""
    _at_experiment_design_answered(env)
    other = [
        operation
        for operation in HEATWAVE_STAGES[BROAD_OWNER]["draft"]
        if not operation["path"].startswith("/protocol")
    ]
    ScriptedProvider.drafts[BROAD_OWNER] = [
        {"op": "replace", "path": "/protocol", "value": _protocol_section(env)},
        *copy.deepcopy(other),
    ]
    env.service.draft_elicitation(env.session_id)
    view = env.service.preview_elicitation_stage(env.session_id)
    assert env.stored_session()["pending_patch"] is not None
    view = env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    assert view["stages"][BROAD_OWNER]["status"] == "approved", view["stages"][BROAD_OWNER]
    assert _canonical_equal(env.accepted_protocol()["factors"], FACTORS)


def test_a_section_edit_keeping_the_factors_and_changing_time_model_is_approved(
    env: Env,
) -> None:
    """Criterion 3: the portal's section editor keeps working on the broader section."""
    _at_experiment_design_drafted(env)
    section = _protocol_section(
        env,
        time_model=_later_time_model(),
        termination=[{"type": "end_time", "at": 6}],
    )
    assert _canonical_equal(section["factors"], FACTORS)
    content = yaml.safe_dump(section, sort_keys=False)
    env.service.edit_elicitation_draft(env.session_id, "protocol.yaml", content)
    view = env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    assert view["stages"][BROAD_OWNER]["status"] == "approved", view["stages"][BROAD_OWNER]
    protocol = env.accepted_protocol()
    assert _canonical_equal(protocol["factors"], FACTORS)
    assert protocol["time_model"]["end"] == 6


# --- Criterion 4: a missing value is a value ---------------------------------------


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "add", "path": PROTECTED, "value": FACTORS},
        {"op": "replace", "path": PROTECTED, "value": FACTORS},
    ],
    ids=["add", "replace"],
)
def test_experiment_design_cannot_add_factors_study_foundation_did_not_approve(
    env: Env, operation: dict[str, Any]
) -> None:
    """Criterion 4: study foundation approved no factors; experiment design cannot add any."""
    ScriptedProvider.drafts = _heatwave_drafts(factors_at_foundation=False)
    _session_at(env, BROAD_OWNER)
    assert not env.accepted_protocol().get("factors")
    env.service.submit_elicitation_message(env.session_id, _answer(BROAD_OWNER))
    ScriptedProvider.drafts[BROAD_OWNER] = [copy.deepcopy(operation)]
    before = env.snapshot()
    with pytest.raises(ValueError) as refused:
        env.service.draft_elicitation(env.session_id)
    _assert_refusal_names_owner(refused.value)
    store, specification = env.snapshot()
    assert specification == before[1]
    assert _without_attempts(store) == _without_attempts(before[0])
    assert not env.accepted_protocol().get("factors")


# --- Criterion 5: attribution goes to the stage owning the whole section -------------


def _workflow(root: Path) -> Any:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    return WorkflowRegistry(root, checklist_ids=known_checklist_ids()).get(WORKFLOW_ID)


@pytest.mark.parametrize("pointer", ["/protocol/time_model", "/protocol/factors/0"])
def test_a_protocol_error_is_attributed_to_experiment_design(tmp_path: Path, pointer: str) -> None:
    """Criterion 5: on the base the fixture's protocol errors name study-foundation."""
    from genesis.elicitation import attribute_specification_error

    workflow = _workflow(_install_fixture_workflow(tmp_path / "workflows"))
    assert PROTECTED in workflow.stage(OWNER).owned_paths
    error = {
        "code": "FACTOR_UNREAD" if "factors" in pointer else "PROTOCOL_INVALID",
        "path": pointer,
        "source_file": "protocol.yaml",
        "message": "the protocol error",
    }
    from_domain = attribute_specification_error(error, workflow, workflow.stage("domain"))
    assert f"owned by the '{BROAD_OWNER}' stage" in from_domain, from_domain
    assert OWNER not in from_domain, from_domain

    from_owner = attribute_specification_error(error, workflow, workflow.stage(OWNER))
    assert f"owned by the '{BROAD_OWNER}' stage" in from_owner, from_owner

    from_broad = attribute_specification_error(error, workflow, workflow.stage(BROAD_OWNER))
    assert "owned by this stage" in from_broad, from_broad


def test_the_shipped_workflow_attributes_protocol_errors_as_before() -> None:
    """Pin: with no protected path, a protocol error goes to experiment design."""
    from genesis.elicitation import attribute_specification_error

    workflow = _workflow(REPO / "workflows")
    error = {
        "code": "FACTOR_UNREAD",
        "path": "/protocol/factors/0",
        "source_file": "protocol.yaml",
        "message": "the protocol error",
    }
    rendered = attribute_specification_error(error, workflow, workflow.stage("domain"))
    assert rendered == (
        "the protocol error [in protocol, owned by the 'experiment-design' stage] "
        "— reopen that stage to change it"
    )


# --- Criterion 6: compile-error deferral still keys on the whole section -------------


def test_an_unread_factor_does_not_refuse_domain_but_refuses_experiment_design(
    env: Env,
) -> None:
    """Criterion 6 (pin): FACTOR_UNREAD waits for the stage owning the whole /protocol."""
    ScriptedProvider.drafts["domain"] = _domain_without_read_site()
    _session_at(env, "domain")
    assert _canonical_equal(env.accepted_protocol()["factors"], FACTORS)

    view = _approve_current_stage(env)
    assert view["current_stage"] == BROAD_OWNER
    assert view["stages"]["domain"]["status"] == "approved"

    env.service.submit_elicitation_message(env.session_id, _answer(BROAD_OWNER))
    env.service.draft_elicitation(env.session_id)
    env.service.preview_elicitation_stage(env.session_id)
    with pytest.raises(ValueError) as refused:
        env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    message = _message(refused.value)
    assert UNREAD_MESSAGE in message, message
    assert env.view()["stages"][BROAD_OWNER]["status"] != "approved"


def test_the_unread_factor_refusal_at_experiment_design_names_its_own_stage(env: Env) -> None:
    """Criteria 5 and 6 through the service: the refusal is this stage's to clear.

    On the base the refusal says the error is owned by study foundation and asks for
    a reopen of it, though a read site is added at experiment design or domain.
    """
    ScriptedProvider.drafts["domain"] = _domain_without_read_site()
    _session_at(env, BROAD_OWNER)
    env.service.submit_elicitation_message(env.session_id, _answer(BROAD_OWNER))
    env.service.draft_elicitation(env.session_id)
    env.service.preview_elicitation_stage(env.session_id)
    with pytest.raises(ValueError) as refused:
        env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    message = _message(refused.value)
    assert UNREAD_MESSAGE in message, message
    assert "[in protocol, owned by this stage]" in message, message
    assert OWNER not in message, message
