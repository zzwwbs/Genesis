"""Issue #153 follow-up: a draft request keeps its refusal on a marked stage.

The readiness decision the offered actions, the edit and the approval read is
not the draft request's gate. Drafting a ``needs_review`` stage would make a
provider call the base refused and would replace the ``needs_review`` marker
before any approval, so the draft path keeps refusing it.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from genesis.service import GenesisService
from tests.test_elicitation_dependent_after_reopen import (
    _on_never_approved_domain,
    _on_theory,
    _snapshot,
    _view,
)
from tests.test_elicitation_edit_without_draft import (  # noqa: F401
    DraftFailingProvider,
    service,
)

SCENARIOS: dict[str, Callable[[GenesisService], str]] = {
    "approved-before": _on_theory,
    "never-approved": _on_never_approved_domain,
}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_a_draft_request_on_a_marked_stage_is_refused_unchanged(
    service: GenesisService,  # noqa: F811
    scenario: str,
) -> None:
    session_id = SCENARIOS[scenario](service)
    before = _view(service, session_id)
    stored, package = _snapshot(service, session_id)
    assert before["stages"][before["current_stage"]]["status"] == "needs_review"
    DraftFailingProvider.requests.clear()

    with pytest.raises(ValueError) as refused:
        service.draft_elicitation(session_id)

    assert str(refused.value).startswith("STAGE_INCOMPLETE: the stage is not draft-ready"), str(
        refused.value
    )
    assert DraftFailingProvider.requests == []
    assert _snapshot(service, session_id) == (stored, package)
    after = _view(service, session_id)
    assert after == before
    assert after["stages"][after["current_stage"]]["status"] == "needs_review"
