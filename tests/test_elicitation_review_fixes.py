"""Specification editing does what the researcher approved, and recovers from a refusal.

Four defects from the 2026-11-06 review of the elicitation path:

- A patch replacing a whole section (``/domain``) invalidated no downstream
  stage, because the touched section ``domain`` never matched rule keys such as
  ``domain.states``; a later stage stayed approved against states that changed.
- ``add`` at a list index overwrote the element there. The assistant is told
  the operations are add, replace and remove -- JSON-Patch vocabulary, in which
  ``add`` inserts -- so a drafted insert silently replaced a process.
- When the final ``approve_specification`` refused, the stage already read
  approved, the version was already written, and a retry was refused as stale:
  only reopening the stage recovered.
- The preview's diff showed a removal that approval did not apply.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.elicitation import SpecificationPatch, apply_operations
from genesis.service import GenesisService
from tests.test_elicitation_approval import _answer, _draft_and_approve, service  # noqa: F401


def _patch(path: str, op: str = "replace", value: Any = None) -> SpecificationPatch:
    operation: dict[str, Any] = {"op": op, "path": path}
    if op != "remove":
        operation["value"] = {} if value is None else value
    return SpecificationPatch(
        stage_id="domain",
        base_specification_version=1,
        operations=[operation],
        assumptions=[{"target": path, "statement": "x"}],
    )


def test_replacing_a_whole_section_invalidates_what_depends_on_its_parts(
    tmp_path: Path,
) -> None:
    genesis = GenesisService(tmp_path)
    try:
        workflow = genesis._workflow_registry.get("three-layer-study")
        part = genesis._predicted_invalidations(workflow, _patch("/domain/states"), "domain")
        whole = genesis._predicted_invalidations(workflow, _patch("/domain"), "domain")
        assert part, "the fixture's workflow has a rule on domain.states"
        assert whole == part
    finally:
        genesis.close()


def test_add_at_a_list_index_inserts_and_replace_overwrites() -> None:
    current = {"openness": {"processes": [{"id": "a"}, {"id": "b"}]}}

    class Op:
        def __init__(self, op: str, path: str, value: Any = None) -> None:
            self.op, self.path, self.value = op, path, value

    added = apply_operations(current, [Op("add", "/openness/processes/0", {"id": "new"})])
    assert [p["id"] for p in added["openness"]["processes"]] == ["new", "a", "b"]
    replaced = apply_operations(current, [Op("replace", "/openness/processes/0", {"id": "new"})])
    assert [p["id"] for p in replaced["openness"]["processes"]] == ["new", "b"]
    appended = apply_operations(current, [Op("add", "/openness/processes/2", {"id": "new"})])
    assert [p["id"] for p in appended["openness"]["processes"]] == ["a", "b", "new"]
    # A mapping key is still created or overwritten by either.
    keyed = apply_operations({"study": {"title": "t"}}, [Op("add", "/study/title", "u")])
    assert keyed["study"]["title"] == "u"


def _to_final_stage(genesis: GenesisService) -> str:
    session = genesis.start_elicitation(
        {
            "specification_id": "stage-study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    session_id = str(session["session_id"])
    for _stage in ("study-foundation", "openness", "theory", "domain"):
        _answer(genesis, session_id)
        _draft_and_approve(genesis, session_id)
    _answer(genesis, session_id)
    genesis.draft_elicitation(session_id)
    genesis.preview_elicitation_stage(session_id)
    return session_id


def test_a_refused_final_approval_leaves_nothing_half_done_and_can_be_retried(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _to_final_stage(service)
    before = service.get_specification("stage-study")
    metadata = service._specification_dir("stage-study") / "metadata.json"
    approvals_before = json.loads(metadata.read_text()).get("elicitation_approvals", [])
    original = service.approve_specification

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("SPECIFICATION_INCOMPLETE: a required checklist item is open")

    monkeypatch.setattr(service, "approve_specification", refuse)
    with pytest.raises(ValueError, match="SPECIFICATION_INCOMPLETE"):
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    after = service.get_specification("stage-study")
    assert after["version"] == before["version"]
    assert after["status"] == before["status"]
    assert json.loads(metadata.read_text()).get("elicitation_approvals", []) == approvals_before
    session = service.get_elicitation(session_id)
    assert session["status"] != "completed"
    assert session["stages"]["experiment-design"]["status"] != "approved"

    monkeypatch.setattr(service, "approve_specification", original)
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert service.get_elicitation(session_id)["status"] == "completed"
    assert service.get_specification("stage-study")["status"] == "approved"


def test_the_approved_form_matches_the_diff_the_researcher_saw(tmp_path: Path) -> None:
    genesis = GenesisService(tmp_path)
    try:
        genesis.create_specification(
            {
                "id": "st",
                "title": "t",
                "description": "d",
                "extensions": {"genesis.elicitation": {"simulation-boundary": "B"}},
            }
        )
        workflow = genesis._workflow_registry.get("three-layer-study")
        directory = genesis._specification_dir("st")
        patch = SpecificationPatch(
            stage_id="study-foundation",
            base_specification_version=1,
            operations=[{"op": "remove", "path": "/study/extensions/genesis.elicitation"}],
            assumptions=[{"target": "/study/extensions/genesis.elicitation", "statement": "x"}],
        )
        preview = genesis._patch_preview.preview(
            patch=patch,
            stage=workflow.stage("study-foundation"),
            workflow=workflow,
            current_form=genesis._current_form_payload(directory, "st"),
            source_turn_ids=set(),
            package_hash="h",
            live_directory=directory,
        )
        # The researcher is shown the extension removed ...
        assert "-    simulation-boundary: B" in preview["diffs"].get("study.yaml", "")
        # ... so the form approval writes must not keep it.
        assert "genesis.elicitation" not in (preview["candidate_form"].get("extensions") or {})
    finally:
        genesis.close()
