"""Issue #223: a hand edit keeps what the package declared.

#117 made ``_form_from_package`` keep a package's own ``domain.initialization``
and ``protocol.time_model`` instead of rebuilding them from the canonical
model, and made the form drop an ``initialization`` key the package never
declared. #167 pinned that for a generated draft. This pins the hand-edit path:
with a draft pending, the portal fills the editor from the preview's
``yaml_files``; replacing the whole section must not materialise a default. An
imported package declares a state's ``initial`` (a mapping holding a nested
list), an empty ``initialization`` or none at all, and a partial ``time_model``.
Editing each section from the preview's text, then previewing and approving,
must leave those values structurally equal to the import.

The edit text comes from the pending preview, as the portal produces it, not from
the accepted files. Each hand edit adds a value the generated draft does not
hold, and the test asserts it is absent before the edit and present after the
approval, so an edit that was ignored cannot pass. The test drives the real
edit, preview and approve service calls with a scripted provider; it never
writes the session or the specification after the import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests import test_elicitation_approval as approval
from tests.test_generated_draft_preservation import (
    INITIAL,
    MISSING,
    SPEC_ID,
    TIME_MODEL,
    _assert_untouched,
    _package,
    _service_for,
)
from tests.test_generated_draft_preservation import pinned_stages as pinned_stages

HAND_EDITED_ACTOR = {"id": "hand-edited"}
HAND_EDITED_TERMINATION = [{"type": "end_time", "at": 10}]
GENERATED_STAGES = ("study-foundation", "openness", "theory")


@pytest.fixture
def hand_edit_stages(pinned_stages: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pinned drafts, with experiment design's termination left to the edit.

    ``pinned_stages`` makes the generated experiment-design draft write the very
    termination this test's hand edit writes, which would make the edit
    indistinguishable from approving the generated draft. Setting it to ``[]``
    makes the hand edit's value the edit's own.
    """
    monkeypatch.setitem(
        approval.STAGE_PATCHES,
        "experiment-design",
        [{"op": "replace", "path": "/protocol/termination", "value": []}],
    )


def _accepted(service: GenesisService) -> tuple[dict[str, Any], dict[str, Any]]:
    files = service.get_specification(SPEC_ID)["files"]
    return yaml.safe_load(files["domain.yaml"]), yaml.safe_load(files["protocol.yaml"])


def _answer_draft_and_preview(
    service: GenesisService, session_id: str, stage_id: str
) -> dict[str, Any]:
    answered = service.submit_elicitation_message(session_id, "A complete answer.")
    assert answered["stages"][stage_id]["status"] == "draft_ready"
    service.draft_elicitation(session_id)
    previewed = service.preview_elicitation_stage(session_id)
    preview = previewed["pending_preview"]
    assert preview is not None
    return preview


def _approve(service: GenesisService, session_id: str, stage_id: str) -> None:
    try:
        approved = service.approve_elicitation_stage(session_id, approved_by="researcher")
    except ValueError as exc:
        pytest.fail(f"the {stage_id} approval was refused: {exc}")
    assert approved["stages"][stage_id]["status"] == "approved"


def _edit_preview_and_approve(
    service: GenesisService, session_id: str, filename: str, text: str, stage_id: str
) -> None:
    service.edit_elicitation_draft(session_id, filename, text)
    service.preview_elicitation_stage(session_id)
    _approve(service, session_id, stage_id)


def _run_case(tmp_path: Path, *, initialization: Any) -> None:
    source = _package(tmp_path, initialization=initialization)
    service = _service_for(tmp_path, source)
    try:
        started = service.start_elicitation(
            {
                "specification_id": SPEC_ID,
                "workflow_id": "three-layer-study",
                "model_profile_id": "assistant",
                "researcher_id": "researcher",
            }
        )
        session_id = str(started["session_id"])

        for stage_id in GENERATED_STAGES:
            _answer_draft_and_preview(service, session_id, stage_id)
            _approve(service, session_id, stage_id)
            _assert_untouched(service, initialization=initialization)

        # The domain hand edit adds an actor the generated draft does not hold.
        domain_preview = _answer_draft_and_preview(service, session_id, "domain")
        domain = yaml.safe_load(domain_preview["yaml_files"]["domain.yaml"])
        assert not any(actor.get("id") == "hand-edited" for actor in domain["actors"]), (
            "the generated draft already holds the domain hand edit's actor"
        )
        domain["actors"] = [*domain["actors"], HAND_EDITED_ACTOR]
        _edit_preview_and_approve(
            service,
            session_id,
            "domain.yaml",
            yaml.safe_dump(domain, sort_keys=False),
            "domain",
        )
        accepted_domain, accepted_protocol = _accepted(service)
        actor_ids = [actor["id"] for actor in accepted_domain["actors"]]
        assert "member" in actor_ids
        assert "hand-edited" in actor_ids
        states = {state["id"]: state for state in accepted_domain["states"]}
        assert states["tally"]["initial"] == INITIAL
        assert accepted_protocol["time_model"] == TIME_MODEL
        _assert_untouched(service, initialization=initialization)

        # The experiment-design hand edit writes a termination the draft does not.
        protocol_preview = _answer_draft_and_preview(service, session_id, "experiment-design")
        protocol = yaml.safe_load(protocol_preview["yaml_files"]["protocol.yaml"])
        assert protocol["termination"] == [], (
            "the generated draft already holds the experiment-design hand edit's termination"
        )
        protocol["termination"] = HAND_EDITED_TERMINATION
        _edit_preview_and_approve(
            service,
            session_id,
            "protocol.yaml",
            yaml.safe_dump(protocol, sort_keys=False),
            "experiment-design",
        )
        accepted_domain, accepted_protocol = _accepted(service)
        assert accepted_protocol["termination"] == HAND_EDITED_TERMINATION
        states = {state["id"]: state for state in accepted_domain["states"]}
        assert states["tally"]["initial"] == INITIAL
        assert accepted_protocol["time_model"] == TIME_MODEL
        _assert_untouched(service, initialization=initialization)

        assert service.get_elicitation(session_id)["status"] == "completed"
    finally:
        service.close()


def test_a_hand_edit_keeps_declared_initialization_and_time_model(
    tmp_path: Path, hand_edit_stages: None
) -> None:
    """An empty initialization and a partial time model stay as the package declared."""
    _run_case(tmp_path, initialization={})


def test_a_hand_edit_keeps_an_absent_initialization_absent(
    tmp_path: Path, hand_edit_stages: None
) -> None:
    """An initialization key the package never declared does not appear."""
    _run_case(tmp_path, initialization=MISSING)
