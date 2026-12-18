"""Issue #267: only a draft restored from a kept one skips the preview gate.

A fresh draft has no preview until the researcher asks for one. Approving it
before that was refused with ``STAGE_INCOMPLETE: request a draft and preview
before approving``, and it still is; the restored draft is the one state that
has no preview because the restore is what brings it back.
"""

from __future__ import annotations

import pytest

from genesis.service import GenesisService
from tests.test_elicitation_approval import _answer
from tests.test_elicitation_approval import service as service  # noqa: F401  (pytest fixture)

SESSION = {
    "specification_id": "stage-study",
    "workflow_id": "three-layer-study",
    "model_profile_id": "assistant",
    "researcher_id": "researcher",
}


def test_a_fresh_draft_is_not_approved_without_its_preview(
    service: GenesisService,  # noqa: F811
) -> None:
    """The ordinary draft keeps the guard the researcher's preview serves."""
    session_id = service.start_elicitation(dict(SESSION))["session_id"]
    _answer(service, session_id)
    drafted = service.draft_elicitation(session_id)

    assert service._elicitation_store.get(session_id).pending_patch is not None
    assert drafted["pending_preview"] is None
    assert "approve" not in drafted["allowed_actions"], drafted["allowed_actions"]
    with pytest.raises(
        ValueError, match="STAGE_INCOMPLETE: request a draft and preview before approving"
    ):
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert service.get_elicitation(session_id)["current_stage"] == "study-foundation"
