"""A protected sub-path follows its stage's other owned paths.

Issue #221: ``_approved_upstream_projections`` emits a stage's projections in
``owned_paths`` order, so a stage that lists a path under another stage's
section (``/protocol/factors`` under ``/protocol``) before its other owned paths
would show that sub-path's heading before the stage's whole sections. The
registry refuses such a definition at load, for the top-level package and for
each kept version.

The files are built under ``tmp_path``; ``workflows/`` is never written and no
provider is called.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from genesis.elicitation import (
    WorkflowRegistry,
    known_checklist_ids,
    paths_owned_within,
)

REPO = Path(__file__).resolve().parents[1]
SHIPPED = REPO / "workflows" / "three-layer-study"
STUDY_FOUNDATION = Path("stages") / "00-study-foundation.yaml"
STAGE = "study-foundation"
SUB_PATH = "/protocol/factors"
BROADER = "/protocol"
BROAD_OWNER = "experiment-design"


def _copy_shipped(tmp_path: Path) -> Path:
    package = tmp_path / "workflows" / "three-layer-study"
    shutil.copytree(SHIPPED, package)
    return package


def _set_owned_paths(package: Path, paths: list[str]) -> None:
    stage_file = package / STUDY_FOUNDATION
    document = yaml.safe_load(stage_file.read_text())
    assert document["id"] == STAGE
    document["owned_paths"] = paths
    stage_file.write_text(yaml.safe_dump(document, sort_keys=False))


def _write_minimal_package(root: Path) -> Path:
    """A valid package whose sub-path owner owns only that sub-path."""
    package = root / "sole-sub-path"
    (package / "stages").mkdir(parents=True)
    (package / "workflow.yaml").write_text(
        "id: sole-sub-path\nversion: '1.0'\ntitle: sole sub-path\n"
        "stages: [factor-owner, protocol-owner]\ninstructions: instructions.md\n"
    )
    (package / "instructions.md").write_text("instructions")
    (package / "stages" / "factor-owner.yaml").write_text(
        "id: factor-owner\ntitle: Factor Owner\nopening_question: q\ninstructions: i\n"
        "owned_paths: ['/protocol/factors']\n"
    )
    (package / "stages" / "protocol-owner.yaml").write_text(
        "id: protocol-owner\ntitle: Protocol Owner\nopening_question: q\ninstructions: i\n"
        "owned_paths: ['/protocol']\n"
    )
    return package


def _write_root_owner_package(root: Path) -> Path:
    """A package with a stage owning `/`, which protects every path beneath it."""
    package = root / "root-owner"
    (package / "stages").mkdir(parents=True)
    (package / "workflow.yaml").write_text(
        "id: root-owner\nversion: '1.0'\ntitle: root owner\n"
        "stages: [everything, protocol-owner, b]\ninstructions: instructions.md\n"
    )
    (package / "instructions.md").write_text("instructions")
    for stage_id, paths in (
        ("everything", ["/"]),
        ("protocol-owner", [BROADER]),
        ("b", [SUB_PATH, "/study"]),
    ):
        (package / "stages" / f"{stage_id}.yaml").write_text(
            f"id: {stage_id}\ntitle: {stage_id}\nopening_question: q\ninstructions: i\n"
            f"owned_paths: {paths!r}\n"
        )
    return package


def _assert_misordered_refusal(
    excinfo: pytest.ExceptionInfo[ValueError],
    *,
    stage: str,
    version: str,
) -> None:
    message = str(excinfo.value)
    assert message.startswith("WORKFLOW_STAGE_INVALID:")
    assert f"stage '{stage}'" in message
    assert f"version '{version}'" in message
    assert f"'{SUB_PATH}'" in message
    assert f"'{BROADER}'" in message
    assert f"stage '{BROAD_OWNER}'" in message
    assert "must follow the stage's other owned paths" in message


def test_a_sub_path_before_the_stage_s_other_owned_paths_is_refused(
    tmp_path: Path,
) -> None:
    package = _copy_shipped(tmp_path)
    _set_owned_paths(package, [SUB_PATH, "/study"])

    with pytest.raises(ValueError) as excinfo:
        WorkflowRegistry(package.parent, checklist_ids=known_checklist_ids())

    _assert_misordered_refusal(excinfo, stage=STAGE, version="2.0")


def test_the_shipped_order_loads(tmp_path: Path) -> None:
    package = _copy_shipped(tmp_path)

    registry = WorkflowRegistry(package.parent, checklist_ids=known_checklist_ids())

    assert registry.get("three-layer-study").version == "2.0"


def test_a_sole_protected_sub_path_owner_loads(tmp_path: Path) -> None:
    package = _write_minimal_package(tmp_path / "workflows")

    registry = WorkflowRegistry(package.parent, checklist_ids=known_checklist_ids())

    workflow = registry.get("sole-sub-path")
    assert workflow.stage("factor-owner").owned_paths == (SUB_PATH,)
    assert workflow.stage("protocol-owner").owned_paths == (BROADER,)


def test_a_root_owner_makes_every_path_protected(tmp_path: Path) -> None:
    package = _write_root_owner_package(tmp_path / "workflows")

    registry = WorkflowRegistry(package.parent, checklist_ids=known_checklist_ids())

    workflow = registry.get("root-owner")
    assert paths_owned_within(workflow, workflow.stage("everything")) == {
        BROADER: "protocol-owner",
        SUB_PATH: "b",
        "/study": "b",
    }
    assert workflow.stage("b").owned_paths == (SUB_PATH, "/study")


def test_a_misordered_kept_version_is_refused(tmp_path: Path) -> None:
    package = _copy_shipped(tmp_path)
    _set_owned_paths(package / "versions" / "1.0", [SUB_PATH, "/study"])

    with pytest.raises(ValueError) as excinfo:
        WorkflowRegistry(package.parent, checklist_ids=known_checklist_ids())

    _assert_misordered_refusal(excinfo, stage=STAGE, version="1.0")


def test_the_shipped_package_and_its_kept_version_load() -> None:
    registry = WorkflowRegistry(SHIPPED, checklist_ids=known_checklist_ids())

    assert registry.get("three-layer-study").version == "2.0"
    assert registry.get("three-layer-study", "1.0").version == "1.0"
