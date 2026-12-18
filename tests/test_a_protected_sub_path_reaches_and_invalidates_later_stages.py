"""A protected sub-path reaches every later stage, and a change to it invalidates them.

Issue #179 (second part of the planned slice ``factor-before-delivery-wiring``,
finding K of the 2026-12-02 guided recheck). #177 let a stage own a path under
another stage's section, as study foundation owning ``/protocol/factors`` under
experiment design's ``/protocol``. On the base:

- ``_approved_upstream_projections`` reads each approved earlier stage's owned
  path as a section name, so ``/protocol/factors`` is skipped and no later stage's
  evaluation or draft request shows the factors;
- ``protocol.factors`` is not in ``CANONICAL_SECTIONS``, so a manifest naming it
  as an invalidation rule is refused with ``WORKFLOW_INVALID: undeclared
  invalidation key 'protocol.factors'``.

The fixture workflow is the #177 fixture (the shipped ``three-layer-study``
copied into ``tmp_path``, study foundation also owning ``/protocol/factors``).
The criteria on invalidation add the manifest rule
``protocol.factors: [openness, theory, domain, protocol.conditions]`` to it; the
criteria on projection use it without that rule, so they fail on the base for
the missing heading and not for the refused manifest. ``workflows/`` is never
written.

Entry points: ``GenesisService`` with ``GENESIS_WORKFLOWS`` and its elicitation
methods (``start_elicitation``, ``submit_elicitation_message``,
``draft_elicitation``, ``reopen_elicitation_stage``,
``preview_elicitation_stage``, ``approve_elicitation_stage``) and
``WorkflowRegistry``. The evaluation and draft requests are read as the scripted
assistant receives them; no provider is called.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
GOLDEN_PROJECTIONS = (
    Path(__file__).resolve().parent
    / "golden_upstream_projections"
    / "three-layer-study-experiment-design.txt"
)
RULE_KEY = "protocol.factors"
RULE_TARGETS = ("openness", "theory", "domain", "protocol.conditions")
LATER_STAGES = ("openness", "theory", "domain", "experiment-design")
HEADING = "### protocol/factors"
PROJECTIONS = "## Approved upstream projections"


def _load_test_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_sub_path_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OWNED = _load_test_module("test_a_stage_owns_a_path_under_another_stage_s_section")
GOLDEN = OWNED.GOLDEN
OWNER = OWNED.OWNER
PROTECTED = OWNED.PROTECTED
FACTORS = OWNED.FACTORS
CHANGED_FACTORS = OWNED.CHANGED_FACTORS
WORKFLOW_ID = OWNED.WORKFLOW_ID


# --- the scripted assistant, recording each request ------------------------------


class RecordingProvider(OWNED.ScriptedProvider):  # type: ignore[name-defined,misc]
    """The #177 scripted assistant, keeping every request it is sent by kind and stage."""

    requests: list[tuple[str, str, str]] = []

    def generate(self, request: Any) -> Any:
        prompt = request.prompt
        if prompt.startswith("# What the researcher said"):
            pass
        elif "Evaluate the researcher's most recent answer" in prompt:
            type(self).requests.append(("evaluation", GOLDEN._evaluation_stage(prompt), prompt))
        else:
            match = re.search(r"Stage: .*\(([a-z0-9-]+)\)", prompt)
            if match is not None:
                type(self).requests.append(("draft", match.group(1), prompt))
        return super().generate(request)


def _requests(kind: str, stage_id: str) -> list[str]:
    found = [
        prompt
        for recorded_kind, recorded_stage, prompt in RecordingProvider.requests
        if recorded_kind == kind and recorded_stage == stage_id
    ]
    assert found, f"no {kind} request was built at {stage_id}"
    return found


def _projection_region(prompt: str) -> str:
    """The text under ``## Approved upstream projections``, up to what follows it."""
    assert PROJECTIONS in prompt, prompt[:400]
    region = prompt.split(PROJECTIONS + "\n", 1)[1]
    lines: list[str] = []
    for line in region.split("\n"):
        if line.startswith("## ") or line.startswith("Schema files:"):
            break
        lines.append(line)
    return "\n".join(lines).rstrip("\n") + "\n"


def _projection_blocks(prompt: str) -> list[tuple[str, str]]:
    """Each ``### <heading>`` under the projections, with the text that follows it."""
    blocks: list[tuple[str, str]] = []
    for line in _projection_region(prompt).split("\n"):
        if line.startswith("### "):
            blocks.append((line.removeprefix("### "), ""))
        elif blocks:
            heading, text = blocks[-1]
            blocks[-1] = (heading, text + line + "\n")
    return [(heading, text.rstrip("\n") + "\n") for heading, text in blocks]


def _block(prompt: str, heading: str) -> str:
    matches = [text for name, text in _projection_blocks(prompt) if name == heading]
    assert len(matches) == 1, (heading, [name for name, _ in _projection_blocks(prompt)])
    return matches[0]


def _golden_blocks() -> dict[str, str]:
    text = GOLDEN_PROJECTIONS.read_text()
    return dict(_projection_blocks(f"{PROJECTIONS}\n{text}"))


# --- the fixture workflow and the session ----------------------------------------


def _install(root: Path, *, rule: bool) -> Path:
    OWNED._install_fixture_workflow(root)
    if rule:
        manifest_file = root / WORKFLOW_ID / "workflow.yaml"
        manifest = yaml.safe_load(manifest_file.read_text())
        manifest.setdefault("invalidation", {})[RULE_KEY] = list(RULE_TARGETS)
        manifest_file.write_text(yaml.safe_dump(manifest, sort_keys=False))
    return root


def _env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, rule: bool, factors: bool = True
) -> Any:
    environment = OWNED.Env.__new__(OWNED.Env)
    environment.root = _install(tmp_path / "workflows", rule=rule)
    environment.workspace = tmp_path / "workspace"
    environment.service = None
    environment.session_id = ""
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(environment.root))
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", RecordingProvider)
    RecordingProvider.drafts = OWNED._heatwave_drafts(factors_at_foundation=factors)
    RecordingProvider.requests = []
    return environment


def _expected_factors_yaml(env: Any) -> str:
    """The accepted factors in canonical form, dumped as the section projections are."""
    factors = env.accepted_protocol().get("factors", [])
    return yaml.safe_dump(factors, sort_keys=False)


def _draft_experiment_design(env: Any) -> None:
    env.service.submit_elicitation_message(env.session_id, OWNED._answer("experiment-design"))
    env.service.draft_elicitation(env.session_id)


# --- Criterion 1: every later stage is shown the approved factors -----------------


def test_every_later_stage_is_shown_the_approved_factors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 1: on the base no request shows ``### protocol/factors``."""
    env = _env(tmp_path, monkeypatch, rule=False)
    OWNED._session_at(env, "experiment-design")
    _draft_experiment_design(env)
    assert OWNED._canonical_equal(env.accepted_protocol()["factors"], FACTORS)
    expected = _expected_factors_yaml(env)
    study = _golden_blocks()["study"]

    for stage_id in LATER_STAGES:
        for kind in ("draft", "evaluation"):
            for prompt in _requests(kind, stage_id):
                headings = [name for name, _ in _projection_blocks(prompt)]
                assert "protocol/factors" in headings, (stage_id, kind, headings)
                assert _block(prompt, "protocol/factors") == expected, (stage_id, kind)
                assert f"{HEADING}\n{expected}" in prompt, (stage_id, kind)
                assert yaml.safe_load(_block(prompt, "protocol/factors")) == yaml.safe_load(
                    expected
                )
                assert _block(prompt, "study") == study, (stage_id, kind)
                assert headings.index("study") < headings.index("protocol/factors")


def test_a_feedback_redraft_is_shown_the_approved_factors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 1, through a feedback redraft, which builds the draft request."""
    env = _env(tmp_path, monkeypatch, rule=False)
    OWNED._session_at(env, "domain")
    env.service.submit_elicitation_message(env.session_id, OWNED._answer("domain"))
    env.service.draft_elicitation(env.session_id)
    before = len(_requests("draft", "domain"))
    env.service.submit_elicitation_message(
        env.session_id, "Keep the official context as it is, and say why in the rationale."
    )
    drafts = _requests("draft", "domain")
    assert len(drafts) > before, "the feedback did not redraft"
    expected = _expected_factors_yaml(env)
    for prompt in drafts[before:]:
        assert _block(prompt, "protocol/factors") == expected


# --- Criterion 2: an empty list is shown as [] -------------------------------------


def test_the_domain_stage_is_shown_an_empty_factor_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2: study foundation approves no factors; domain is shown ``[]``."""
    env = _env(tmp_path, monkeypatch, rule=False, factors=False)
    OWNED._session_at(env, "domain")
    assert not env.accepted_protocol().get("factors")
    env.service.submit_elicitation_message(env.session_id, OWNED._answer("domain"))
    env.service.draft_elicitation(env.session_id)
    for kind in ("evaluation", "draft"):
        for prompt in _requests(kind, "domain"):
            assert _block(prompt, "protocol/factors") == "[]\n", kind
            assert f"{HEADING}\n[]\n" in prompt, kind


# --- Criterion 3: the shipped workflow's requests are unchanged --------------------


def _root_holding_only_1_0() -> Path:
    """The kept 1.0 alone; before it is kept, the shipped root, whose package is 1.0."""
    kept = REPO / "workflows" / WORKFLOW_ID / "versions" / "1.0"
    return kept.parent if kept.is_dir() else REPO / "workflows"


def test_the_shipped_workflow_projects_experiment_design_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3 (pin): the projections recorded on the base (dev 40b5eda).

    Issue #181 made the shipped package 2.0, so this is a 1.0 session: started on
    a root holding only the kept 1.0, then continued on the full ``workflows/``
    root, as a session recorded before 2.0 existed.
    """
    from genesis.service import GenesisService

    environment = OWNED.Env.__new__(OWNED.Env)
    environment.root = REPO / "workflows"
    environment.workspace = tmp_path / "workspace"
    environment.service = None
    environment.session_id = ""
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(_root_holding_only_1_0()))
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", RecordingProvider)
    RecordingProvider.drafts = OWNED._heatwave_drafts(factors_at_foundation=False)
    RecordingProvider.requests = []
    OWNED._start(environment)
    assert environment.view()["workflow_version"] == "1.0"
    environment.service.close()
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(environment.root))
    environment.service = GenesisService(environment.workspace)
    assert environment.view()["workflow_version"] == "1.0"
    for earlier in OWNED.STAGE_ORDER[: OWNED.STAGE_ORDER.index("experiment-design")]:
        assert environment.view()["current_stage"] == earlier
        OWNED._approve_current_stage(environment)
    assert environment.view()["current_stage"] == "experiment-design"
    _draft_experiment_design(environment)
    prompts = _requests("draft", "experiment-design")
    assert len(prompts) == 1
    assert _projection_region(prompts[0]) == GOLDEN_PROJECTIONS.read_text()


# --- Criterion 4: the manifest may name protocol.factors ---------------------------


def _registry_workflow(root: Path) -> Any:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    return WorkflowRegistry(root, checklist_ids=known_checklist_ids()).get(WORKFLOW_ID)


def test_a_manifest_naming_protocol_factors_loads(tmp_path: Path) -> None:
    """Criterion 4: on the base the load is refused as an undeclared invalidation key."""
    workflow = _registry_workflow(_install(tmp_path / "workflows", rule=True))
    assert workflow.invalidation[RULE_KEY] == RULE_TARGETS


def test_the_shipped_manifest_loads_with_its_invalidation_map() -> None:
    """Criterion 4 (pin): the shipped 1.0 invalidation map is the manifest's, unchanged.

    Issue #181 made the shipped package 2.0, which adds the factor rule; the pin
    reads the kept 1.0 (the shipped top-level package before 1.0 is kept).
    """
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    workflow = WorkflowRegistry(REPO / "workflows", checklist_ids=known_checklist_ids()).get(
        WORKFLOW_ID, "1.0"
    )
    source = OWNED._source_1_0()
    manifest = yaml.safe_load((source / "workflow.yaml").read_text())
    assert manifest["version"] == "1.0"
    expected = {key: tuple(targets) for key, targets in manifest["invalidation"].items()}
    assert dict(workflow.invalidation) == expected
    assert RULE_KEY not in workflow.invalidation


# --- Criteria 5 and 6: a change to the factors marks the configured stages ---------


def _reopened_study_foundation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    env = _env(tmp_path, monkeypatch, rule=True)
    OWNED._session_at(env, "experiment-design")
    assert OWNED._canonical_equal(env.accepted_protocol()["factors"], FACTORS)
    env.service.reopen_elicitation_stage(env.session_id, OWNER)
    assert env.view()["current_stage"] == OWNER
    return env


def test_changing_the_factors_marks_the_configured_later_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 5: preview and approval agree on the four stages the rule names."""
    env = _reopened_study_foundation(tmp_path, monkeypatch)
    RecordingProvider.drafts[OWNER] = [
        {"op": "replace", "path": PROTECTED, "value": copy.deepcopy(CHANGED_FACTORS)}
    ]
    env.service.submit_elicitation_message(
        env.session_id, "Add a third level: the warning never goes out."
    )
    pending = env.stored_session()["pending_patch"]
    assert pending is not None
    assert [operation["path"] for operation in pending["operations"]] == [PROTECTED]

    env.service.preview_elicitation_stage(env.session_id)
    predicted = env.stored_session()["pending_preview"]["invalidations"]
    predicted_stages = [entry["stage"] for entry in predicted]
    assert sorted(predicted_stages) == sorted(LATER_STAGES), predicted
    for entry in predicted:
        assert RULE_KEY in entry["reason"], entry

    before = list(env.stored_session()["invalidations"])
    env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    after = env.stored_session()["invalidations"]
    assert after[: len(before)] == before
    appended = after[len(before) :]
    assert sorted(entry["stage"] for entry in appended) == sorted(LATER_STAGES), appended
    for entry in appended:
        assert entry["affected_paths"] == [RULE_KEY], entry
        assert entry["reason"] == f"{RULE_KEY} changed during {OWNER} revision", entry

    statuses = {stage_id: stage["status"] for stage_id, stage in env.view()["stages"].items()}
    for stage_id in ("openness", "theory", "domain"):
        assert statuses[stage_id] == "needs_review", statuses
    assert set(predicted_stages) == {entry["stage"] for entry in appended}
    assert OWNED._canonical_equal(env.accepted_protocol()["factors"], CHANGED_FACTORS)


def test_changing_only_the_study_adds_no_factor_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 6: a redraft leaving /protocol/factors alone fires no factor rule."""
    env = _reopened_study_foundation(tmp_path, monkeypatch)
    RecordingProvider.drafts[OWNER] = [
        {"op": "replace", "path": "/study/title", "value": "Heatwave warnings and their spread"}
    ]
    env.service.submit_elicitation_message(env.session_id, "Rename the study.")
    pending = env.stored_session()["pending_patch"]
    assert pending is not None
    assert [operation["path"] for operation in pending["operations"]] == ["/study/title"]
    env.service.preview_elicitation_stage(env.session_id)
    predicted = env.stored_session()["pending_preview"]["invalidations"]
    assert not [entry for entry in predicted if RULE_KEY in entry["reason"]], predicted
    env.service.approve_elicitation_stage(env.session_id, approved_by="researcher")
    after = env.stored_session()["invalidations"]
    assert not [entry for entry in after if entry["affected_paths"] == [RULE_KEY]], after
    assert OWNED._canonical_equal(env.accepted_protocol()["factors"], FACTORS)
