"""The shipped three-layer-study is 2.0, and it drafts the treatment factor first.

Issue #181 (last part of the planned slice ``factor-before-delivery-wiring``,
finding K of the 2026-12-02 guided recheck). On the base (``dev`` 3ff6a74) the
shipped ``three-layer-study`` is version ``1.0`` only: study foundation owns only
``/study``, so a study-foundation draft adding ``/protocol/factors`` is refused
with ``PATCH_PATH_FORBIDDEN``, the domain stage is shown no factor, and the
factor first appears at experiment design.

In 2.0 study foundation also owns ``/protocol/factors``, the manifest carries the
rule ``protocol.factors: [openness, theory, domain, protocol.conditions]``, and
1.0 is kept byte for byte under ``workflows/three-layer-study/versions/1.0/``.

Fixtures:

- ``tests/fixtures/three_layer_study_1_0_sha256.json``: the sha256 of every file
  under ``workflows/three-layer-study/`` at the base, recorded before anything
  under it changed (criterion 1).
- ``tests/fixtures/three_layer_study_1_0_definition.json``: the base definition as
  ``WorkflowRegistry`` loaded it -- stage ids, owned paths, stage text, decision
  targets, template texts and the invalidation map (criterion 2).
- ``tests/golden_conversations/heatwave-2.0.yaml``: the heatwave answers of
  ``heatwave.yaml``, with study foundation drafting ``/protocol/factors`` and
  experiment design writing nothing under it (criteria 6 to 8).
  ``heatwave.yaml`` is the 1.0 script and is not changed (criterion 3).

Stage text (criterion 5) is checked by phrase groups, normalised as
``tests/test_guided_prompts_wire_the_study.py`` does (case, backticks, asterisks
and line breaks ignored). Every phrase of a group must appear in the stage's
``instructions`` read from the loaded 2.0 definition:

Study foundation
  drafts-factors: "/protocol/factors", "each comparison", "id", "levels"
Domain
  approved-factor: "approved at study foundation", "protocol/factors"
  no-unshown-id: "factor id that is not shown"
Experiment design
  built-on-factors: "approved at study foundation", "crossed levels"
  no-factor-change: "does not declare, rename or remove a factor",
                    "reopens study foundation"
  conditions-only-without-factors: "explicit conditions only when",
                    "no factors"

A refused draft records the assistant attempts it made
(``last_assistant_attempts`` and the session's ``updated_at``), as every refused
draft does since #177; criterion 7 compares the session store without those two
fields and the specification directory byte for byte.

Entry points: ``WorkflowRegistry("workflows")`` with ``get``, ``versions_held``
and ``list``; ``GenesisService`` with ``GENESIS_WORKFLOWS`` and its elicitation
methods (``create_specification``, ``start_elicitation``,
``submit_elicitation_message``, ``draft_elicitation``,
``preview_elicitation_stage``, ``approve_elicitation_stage``,
``reopen_elicitation_stage``, ``get_elicitation``) and ``compile_study``.
Assistant replies are scripted; no provider is called.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
PACKAGE = WORKFLOWS / WORKFLOW_ID
KEPT = PACKAGE / "versions" / "1.0"
SHA_FIXTURE = TESTS / "fixtures" / "three_layer_study_1_0_sha256.json"
DEFINITION_FIXTURE = TESTS / "fixtures" / "three_layer_study_1_0_definition.json"
HEATWAVE_1_0 = TESTS / "golden_conversations" / "heatwave.yaml"
HEATWAVE_2_0 = TESTS / "golden_conversations" / "heatwave-2.0.yaml"

STAGE_ORDER = ("study-foundation", "openness", "theory", "domain", "experiment-design")
OWNER = "study-foundation"
BROAD_OWNER = "experiment-design"
PROTECTED = "/protocol/factors"
HEADING = "### protocol/factors"
RULE_KEY = "protocol.factors"
RULE_TARGETS = ("openness", "theory", "domain", "protocol.conditions")
INVALIDATED_STAGES = ("openness", "theory", "domain", "experiment-design")
FACTORS = [{"id": "warning-timing", "levels": ["early", "late"]}]
CHANGED_FACTORS = [{"id": "warning-timing", "levels": ["early", "late", "never"]}]
FORBIDDEN_2_0_CODES = {
    "FACTOR_UNREAD",
    "CONDITION_FACTOR_UNKNOWN",
    "CONDITIONS_INDISTINGUISHABLE",
    "INPUT_ARTIFACT_UNPRODUCED",
    "MODEL_PROFILE_UNRESOLVED",
}

STUDY_FOUNDATION_PHRASES: dict[str, tuple[str, ...]] = {
    "drafts-factors": ("/protocol/factors", "each comparison", "id", "levels"),
}
DOMAIN_PHRASES: dict[str, tuple[str, ...]] = {
    "approved-factor": ("approved at study foundation", "protocol/factors"),
    "no-unshown-id": ("factor id that is not shown",),
}
EXPERIMENT_PHRASES: dict[str, tuple[str, ...]] = {
    "built-on-factors": ("approved at study foundation", "crossed levels"),
    "no-factor-change": (
        "does not declare, rename or remove a factor",
        "reopens study foundation",
    ),
    "conditions-only-without-factors": ("explicit conditions only when", "no factors"),
}


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_tls20_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HEATWAVE = _load_test_module("test_heatwave_guided_session_wires")
GUIDED_PROMPTS = HEATWAVE.GUIDED_PROMPTS
PROFILE = HEATWAVE.PROFILE


# --- helpers ---------------------------------------------------------------------


def _registry(root: Path = WORKFLOWS) -> Any:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    return WorkflowRegistry(root, checklist_ids=known_checklist_ids())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


def _canonical_equal(stored: Any, expected: list[dict[str, Any]]) -> bool:
    """A stored factor list equals the expected one up to the canonical defaults."""
    if not isinstance(stored, list) or len(stored) != len(expected):
        return False
    return all(
        {key: value for key, value in item.items() if key in want} == want
        for item, want in zip(stored, expected, strict=True)
    )


def _touches(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def _without_attempts(store: bytes) -> dict[str, Any]:
    document = json.loads(store)
    for session in document.get("sessions", {}).values():
        session.pop("last_assistant_attempts", None)
        session.pop("updated_at", None)
    return dict(document)


class Session:
    """One scripted heatwave session on a ``GenesisService``, driven stage by stage."""

    def __init__(self, workspace: Path, fixture: dict[str, Any]) -> None:
        self.workspace = workspace
        self.fixture = fixture
        self.specification_id = str(fixture["specification_id"])
        self.provider = HEATWAVE.HeatwaveProvider(fixture)
        self.service: Any = None
        self.session_id = ""
        self.approved_patches: dict[str, list[dict[str, Any]]] = {}
        self.approvals: list[str] = []
        self.attempts: list[dict[str, Any]] = []

    # services and stores

    def open(self) -> Any:
        from genesis.service import GenesisService

        if self.service is not None:
            self.service.close()
        self.service = GenesisService(self.workspace)
        provider = self.provider
        self.service._elicitation_provider = (  # type: ignore[method-assign]
            lambda _profile_id, **_kwargs: provider
        )
        return self.service

    def close(self) -> None:
        if self.service is not None:
            self.service.close()
            self.service = None

    @property
    def specification_dir(self) -> Path:
        return self.workspace / ".genesis" / "specifications" / self.specification_id

    def store_path(self) -> Path:
        paths = list(self.workspace.rglob("elicitation-sessions.json"))
        assert len(paths) == 1, paths
        return paths[0]

    def stored(self) -> dict[str, Any]:
        return dict(json.loads(self.store_path().read_bytes())["sessions"][self.session_id])

    def specification_bytes(self) -> dict[str, bytes]:
        snapshot = {
            str(path.relative_to(self.specification_dir)): path.read_bytes()
            for path in sorted(self.specification_dir.rglob("*"))
            if path.is_file() and not path.name.endswith(".lock")
        }
        assert snapshot
        return snapshot

    def accepted_protocol(self) -> dict[str, Any]:
        return dict(yaml.safe_load((self.specification_dir / "protocol.yaml").read_text()) or {})

    def view(self) -> dict[str, Any]:
        return dict(self.service.get_elicitation(self.session_id))

    # the session

    def start(self) -> dict[str, Any]:
        self.service.create_model_profile(dict(PROFILE))
        self.service.create_specification(
            {
                "id": self.specification_id,
                "title": self.fixture["title"],
                "description": self.fixture["description"],
            }
        )
        view = self.service.start_elicitation(
            {
                "specification_id": self.specification_id,
                "workflow_id": WORKFLOW_ID,
                "model_profile_id": PROFILE["id"],
                "researcher_id": "researcher",
            }
        )
        self.session_id = str(view["session_id"])
        return dict(view)

    def answer_and_draft(self) -> str:
        stage_id = str(self.view()["current_stage"])
        for answer in self.fixture["stages"][stage_id]["answers"]:
            if self.view()["status"] != "awaiting_answer":
                break
            self.service.submit_elicitation_message(self.session_id, str(answer))
            self.attempts.extend(self.view()["last_assistant_attempts"])
        self.service.draft_elicitation(self.session_id)
        self.attempts.extend(self.view()["last_assistant_attempts"])
        return stage_id

    def approve_current(self) -> dict[str, Any]:
        stage_id = self.answer_and_draft()
        self.service.preview_elicitation_stage(self.session_id)
        pending = self.stored()["pending_patch"]
        assert pending is not None, stage_id
        self.approved_patches[stage_id] = copy.deepcopy(list(pending["operations"]))
        view = dict(
            self.service.approve_elicitation_stage(self.session_id, approved_by="researcher")
        )
        self.approvals.append(stage_id)
        assert view["stages"][stage_id]["status"] == "approved", view["stages"][stage_id]
        return view

    def approve_until(self, stage_id: str | None) -> None:
        """Approve every stage before ``stage_id`` (every stage when ``None``)."""
        while True:
            current = self.view()
            if current["status"] == "completed":
                assert stage_id is None, stage_id
                return
            if current["current_stage"] == stage_id:
                return
            self.approve_current()


def _session_2_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Session:
    """A new session on the shipped ``workflows/`` root, on the 2.0 script."""
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    session = Session(tmp_path / "workspace", yaml.safe_load(HEATWAVE_2_0.read_text()))
    session.open()
    view = session.start()
    assert view["workflow_version"] == "2.0", view["workflow_version"]
    return session


def _normalised_missing(text: str, phrases: tuple[str, ...]) -> list[str]:
    return list(GUIDED_PROMPTS._missing(text, phrases))


def _definition(version: str) -> Any:
    return _registry().get(WORKFLOW_ID, version)


# --- Criterion 1: the kept 1.0 package is the base package, byte for byte ---------


def test_the_kept_1_0_package_is_the_base_package_byte_for_byte() -> None:
    """Criterion 1: on the base ``versions/1.0/`` is absent."""
    recorded: dict[str, str] = json.loads(SHA_FIXTURE.read_text())["files"]
    assert recorded and "workflow.yaml" in recorded
    assert KEPT.is_dir(), f"{KEPT} is absent"
    assert _files(KEPT) == sorted(recorded), "the kept copy holds other files than the base"
    for relative, digest in recorded.items():
        assert _sha256(KEPT / relative) == digest, relative


# --- Criterion 2: the registry holds 1.0 and 2.0, and serves 2.0 by default -------


def test_the_registry_holds_1_0_and_2_0_and_lists_2_0_only() -> None:
    """Criterion 2: on the base only 1.0 is held."""
    registry = _registry()
    assert registry.versions_held(WORKFLOW_ID) == ("1.0", "2.0")
    assert registry.get(WORKFLOW_ID).version == "2.0"
    listed = [(item.id, item.version) for item in registry.list() if item.id == WORKFLOW_ID]
    assert listed == [(WORKFLOW_ID, "2.0")]


def test_the_kept_1_0_definition_is_the_base_definition() -> None:
    """Criterion 2: ``get(id, "1.0")`` has the base's stages, text and invalidation map."""
    expected = json.loads(DEFINITION_FIXTURE.read_text())
    registry = _registry()
    assert registry.versions_held(WORKFLOW_ID) == ("1.0", "2.0")
    kept = registry.get(WORKFLOW_ID, "1.0")
    assert kept.version == "1.0"
    assert [stage.id for stage in kept.stages] == [stage["id"] for stage in expected["stages"]]
    for stage, want in zip(kept.stages, expected["stages"], strict=True):
        assert stage.title == want["title"], stage.id
        assert stage.opening_question == want["opening_question"], stage.id
        assert stage.instructions == want["instructions"], stage.id
        assert list(stage.owned_paths) == want["owned_paths"], stage.id
        assert list(stage.depends_on) == want["depends_on"], stage.id
        assert [
            {"id": decision.id, "target_paths": list(decision.target_paths)}
            for decision in stage.critical_decisions
        ] == want["critical_decisions"], stage.id
        assert dict(stage.template_texts) == want["template_texts"], stage.id
    assert {key: list(targets) for key, targets in kept.invalidation.items()} == expected[
        "invalidation"
    ]


# --- Criterion 3: the 1.0 heatwave session is served the kept 1.0 ------------------


def test_the_1_0_heatwave_session_is_served_the_kept_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3: started on a root holding only 1.0, continued on ``workflows/``.

    Every assertion of ``test_guided_heatwave_session_compiles_wired`` is made on
    it. On the base ``workflows/three-layer-study/versions`` does not exist.
    """
    only_1_0 = PACKAGE / "versions"
    assert (only_1_0 / "1.0" / "workflow.yaml").is_file(), f"{only_1_0} holds no 1.0"
    before = HEATWAVE_1_0.read_text()
    fixture = yaml.safe_load(before)
    session = Session(tmp_path / "workspace", fixture)
    try:
        monkeypatch.setenv("GENESIS_WORKFLOWS", str(only_1_0))
        session.open()
        started = session.start()
        assert started["workflow_version"] == "1.0"
        session.close()

        monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
        service = session.open()
        assert session.view()["workflow_version"] == "1.0"
        session.approve_until(None)
        view = session.view()
        assert view["workflow_version"] == "1.0"
        assert session.stored()["workflow_version"] == "1.0"

        # No request of the 1.0 domain stage shows the factors.
        for kind in ("evaluation", "draft"):
            prompts = session.provider.by_stage["domain"][kind]
            assert prompts, kind
            for prompt in prompts:
                assert HEADING not in prompt, kind

        # The assertions of test_guided_heatwave_session_compiles_wired.
        assert view["status"] == "completed"
        assert all(progress["status"] == "approved" for progress in view["stages"].values())
        assert session.attempts
        assert [attempt["status"] for attempt in session.attempts] == ["valid"] * len(
            session.attempts
        ), session.attempts
        approved = HEATWAVE._approved_specification(service, fixture["specification_id"])
        HEATWAVE._assert_openness_wiring(approved, approved["domain"])
        HEATWAVE._assert_factor_gate(HEATWAVE._assert_domain_wiring(approved["domain"]))
        HEATWAVE._assert_experiment_wiring(approved, PROFILE)
        HEATWAVE._assert_recorded_requests(session.provider, PROFILE["id"])
        compiled = service.compile_study(
            None,
            f"builds/{fixture['specification_id']}",
            specification_id=fixture["specification_id"],
        )
        build_dir = HEATWAVE._build_dir(service, compiled)
        HEATWAVE._assert_compile_warnings(compiled, build_dir)
        HEATWAVE._assert_build_wiring(build_dir, PROFILE)
    finally:
        session.close()
    assert HEATWAVE_1_0.read_text() == before


# --- Criterion 4: the 2.0 definition against 1.0 -----------------------------------


def test_the_2_0_definition_moves_the_factors_to_study_foundation() -> None:
    """Criterion 4: on the base no 2.0 is held."""
    latest = _definition("2.0")
    kept = _definition("1.0")
    assert latest.version == "2.0"
    assert [stage.id for stage in latest.stages] == list(STAGE_ORDER)
    assert [stage.id for stage in latest.stages] == [stage.id for stage in kept.stages]

    foundation = latest.stage(OWNER)
    assert list(foundation.owned_paths) == ["/study", PROTECTED]
    comparison = next(
        decision
        for decision in foundation.critical_decisions
        if decision.id == "comparison-objective"
    )
    assert PROTECTED in comparison.target_paths, comparison.target_paths

    design = latest.stage(BROAD_OWNER)
    conditions = next(
        decision
        for decision in design.critical_decisions
        if decision.id == "conditions-and-interventions"
    )
    assert PROTECTED not in conditions.target_paths, conditions.target_paths

    assert latest.invalidation[RULE_KEY] == RULE_TARGETS
    others = {key: targets for key, targets in latest.invalidation.items() if key != RULE_KEY}
    assert others == dict(kept.invalidation)
    assert RULE_KEY not in kept.invalidation


def test_the_2_0_package_keeps_schemas_theory_templates_and_unchanged_stages() -> None:
    """Criterion 4: the response schemas, theory templates and theory stage are 1.0's."""
    assert _definition("2.0").version == "2.0"
    for directory in ("schemas", "theory-templates"):
        top = _files(PACKAGE / directory)
        assert top, directory
        assert top == _files(KEPT / directory), directory
        for name in top:
            assert (PACKAGE / directory / name).read_bytes() == (
                KEPT / directory / name
            ).read_bytes(), (directory, name)
    for name in ("stages/20-theory.yaml",):
        assert (PACKAGE / name).read_bytes() == (KEPT / name).read_bytes(), name


# --- Criterion 5: the 2.0 stage text ------------------------------------------------


@pytest.mark.parametrize(
    ("stage_id", "groups"),
    [
        (OWNER, STUDY_FOUNDATION_PHRASES),
        ("domain", DOMAIN_PHRASES),
        (BROAD_OWNER, EXPERIMENT_PHRASES),
    ],
    ids=["study-foundation", "domain", "experiment-design"],
)
def test_the_2_0_stage_text_says_where_the_factors_come_from(
    stage_id: str, groups: dict[str, tuple[str, ...]]
) -> None:
    """Criterion 5: phrase groups in the loaded 2.0 stage instructions."""
    stage = _definition("2.0").stage(stage_id)
    for group, phrases in groups.items():
        missing = _normalised_missing(stage.instructions, phrases)
        assert not missing, f"{stage_id} instructions lack {group}: {missing}"


# --- Criterion 6: the scripted 2.0 heatwave session --------------------------------


def test_the_2_0_heatwave_session_wires_the_factor_without_a_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 6: on the base a new session records 1.0, whose study foundation
    refuses the factor draft with ``PATCH_PATH_FORBIDDEN``.
    """
    session = _session_2_0(tmp_path, monkeypatch)
    try:
        # (a) study foundation approves the factor, without a FACTOR_UNREAD refusal.
        session.approve_current()
        assert session.approvals == [OWNER]
        assert _canonical_equal(session.accepted_protocol().get("factors"), FACTORS)
        accepted_factors = session.accepted_protocol()["factors"]
        expected_block = yaml.safe_dump(accepted_factors, sort_keys=False)

        session.approve_until(None)
        view = session.view()
        assert view["workflow_version"] == "2.0"
        assert session.stored()["workflow_version"] == "2.0"
        assert view["status"] == "completed"

        # (b) the domain requests show the approved factors.
        for kind in ("evaluation", "draft"):
            prompts = session.provider.by_stage["domain"][kind]
            assert prompts, kind
            for prompt in prompts:
                assert f"{HEADING}\n{expected_block}" in prompt, (kind, prompt[-3000:])

        # (c) the approved domain gates the warning on the factor.
        approved = HEATWAVE._approved_specification(session.service, session.specification_id)
        HEATWAVE._assert_factor_gate(HEATWAVE._assert_domain_wiring(approved["domain"]))
        HEATWAVE._assert_openness_wiring(approved, approved["domain"])
        HEATWAVE._assert_experiment_wiring(approved, PROFILE)

        # (d) experiment design approved, with nothing under /protocol/factors.
        assert view["stages"][BROAD_OWNER]["status"] == "approved"
        design_paths = [operation["path"] for operation in session.approved_patches[BROAD_OWNER]]
        assert design_paths
        assert not [path for path in design_paths if _touches(path, PROTECTED)], design_paths
        assert _canonical_equal(session.accepted_protocol()["factors"], FACTORS)

        # (e) no reopen, no review mark, and each stage approved exactly once.
        assert session.approvals == list(STAGE_ORDER)
        assert session.stored()["invalidations"] == []
        assert view["invalidations"] == []
        assert {stage_id: stage["status"] for stage_id, stage in view["stages"].items()} == {
            stage_id: "approved" for stage_id in STAGE_ORDER
        }
        assert [attempt["status"] for attempt in session.attempts] == ["valid"] * len(
            session.attempts
        ), session.attempts

        # (f) the approved package compiles with none of the wiring codes.
        compiled = session.service.compile_study(
            None,
            f"builds/{session.specification_id}",
            specification_id=session.specification_id,
        )
        build_dir = HEATWAVE._build_dir(session.service, compiled)
        report = json.loads((build_dir / "validation_report.json").read_text())
        assert report["valid"] is True, report
        assert not report.get("errors"), report.get("errors")
        for warnings in (compiled["warnings"], report["warnings"]):
            codes = {str(warning.get("code")) for warning in warnings}
            assert not codes & FORBIDDEN_2_0_CODES, warnings
        HEATWAVE._assert_build_wiring(build_dir, PROFILE)
    finally:
        session.close()


def test_the_2_0_heatwave_script_drafts_the_factor_at_study_foundation_only() -> None:
    """Criterion 6 (pin of the support file): the script itself, and 1.0's is unchanged."""
    fixture = yaml.safe_load(HEATWAVE_2_0.read_text())
    stages = fixture["stages"]
    assert list(stages) == list(STAGE_ORDER)
    foundation = [op for op in stages[OWNER]["draft"] if _touches(op["path"], PROTECTED)]
    assert [op["value"] for op in foundation] == [FACTORS]
    for stage_id in STAGE_ORDER[1:]:
        paths = [op["path"] for op in stages[stage_id]["draft"]]
        assert not [path for path in paths if _touches(path, PROTECTED)], stage_id
    original = yaml.safe_load(HEATWAVE_1_0.read_text())["stages"]
    assert [op["path"] for op in original[BROAD_OWNER]["draft"]].count(PROTECTED) == 1
    assert not [op for op in original[OWNER]["draft"] if _touches(op["path"], PROTECTED)]


# --- Criterion 7: experiment design cannot change the 2.0 factors ------------------


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "replace", "path": PROTECTED, "value": CHANGED_FACTORS},
        {"op": "add", "path": f"{PROTECTED}/-", "value": {"id": "tone", "levels": ["a", "b"]}},
        {"op": "remove", "path": PROTECTED},
    ],
    ids=["replace-factors", "add-a-factor", "remove-factors"],
)
def test_an_experiment_design_draft_changing_the_2_0_factors_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: dict[str, Any]
) -> None:
    """Criterion 7: on the base no 2.0 session can be started on the 2.0 script."""
    session = _session_2_0(tmp_path, monkeypatch)
    try:
        session.approve_until(BROAD_OWNER)
        assert _canonical_equal(session.accepted_protocol().get("factors"), FACTORS)
        session.service.submit_elicitation_message(
            session.session_id, str(session.fixture["stages"][BROAD_OWNER]["answers"][0])
        )
        draft = copy.deepcopy(session.fixture["stages"][BROAD_OWNER]["draft"])
        session.fixture["stages"][BROAD_OWNER]["draft"] = [*draft, copy.deepcopy(operation)]
        store_before = session.store_path().read_bytes()
        specification_before = session.specification_bytes()
        with pytest.raises(ValueError) as refused:
            session.service.draft_elicitation(session.session_id)
        message = str(refused.value.args[0]) if refused.value.args else str(refused.value)
        assert "PATCH_PATH_FORBIDDEN" in message, message
        assert OWNER in message, message
        assert session.specification_bytes() == specification_before
        assert _without_attempts(session.store_path().read_bytes()) == _without_attempts(
            store_before
        )
        assert session.stored()["pending_patch"] is None
        assert _canonical_equal(session.accepted_protocol()["factors"], FACTORS)
    finally:
        session.close()


# --- Criterion 8: changing the factors marks the four later stages -----------------


def test_reopening_study_foundation_to_change_the_factors_marks_the_later_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 8: preview and approval name openness, theory, domain and experiment design."""
    session = _session_2_0(tmp_path, monkeypatch)
    try:
        session.approve_until(BROAD_OWNER)
        session.service.reopen_elicitation_stage(session.session_id, OWNER)
        assert session.view()["current_stage"] == OWNER

        # The study-foundation draft, then the researcher's feedback adding a level.
        session.service.submit_elicitation_message(
            session.session_id, str(session.fixture["stages"][OWNER]["answers"][0])
        )
        if session.stored()["pending_patch"] is None:
            session.service.draft_elicitation(session.session_id)
        assert session.stored()["pending_patch"] is not None
        session.fixture["stages"][OWNER]["draft"] = [
            {"op": "replace", "path": PROTECTED, "value": copy.deepcopy(CHANGED_FACTORS)}
        ]
        drafts_before = len(session.provider.by_stage[OWNER]["draft"])
        session.service.submit_elicitation_message(
            session.session_id, "Add a third level: the warning never goes out."
        )
        assert len(session.provider.by_stage[OWNER]["draft"]) > drafts_before, "no redraft"
        pending = session.stored()["pending_patch"]
        assert pending is not None
        assert [operation["path"] for operation in pending["operations"]] == [PROTECTED]

        session.service.preview_elicitation_stage(session.session_id)
        predicted = session.stored()["pending_preview"]["invalidations"]
        predicted_stages = [entry["stage"] for entry in predicted]
        assert sorted(predicted_stages) == sorted(INVALIDATED_STAGES), predicted

        before = list(session.stored()["invalidations"])
        session.service.approve_elicitation_stage(session.session_id, approved_by="researcher")
        after = session.stored()["invalidations"]
        assert after[: len(before)] == before
        appended = after[len(before) :]
        assert sorted(entry["stage"] for entry in appended) == sorted(INVALIDATED_STAGES), appended
        for entry in appended:
            assert entry["affected_paths"] == [RULE_KEY], entry
        assert _canonical_equal(session.accepted_protocol()["factors"], CHANGED_FACTORS)
    finally:
        session.close()
