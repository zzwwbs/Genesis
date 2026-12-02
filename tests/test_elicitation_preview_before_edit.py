"""Issue #153 follow-up: previewing a marked stage before an edit makes no model call.

A stage a reopen marked ``needs_review`` and that was approved before can be
previewed from its accepted sections before any edit. That preview shows
already-reviewed YAML unchanged, so it has no new draft for the intent check to
read, and reaching or previewing a marked stage must make no model call. An
edit, and the reopened stage's own empty patch, still run the check as before.

Every state here is reached by real answers, drafts, edits and approvals with
the scripted fake provider, never by setting the session by hand.
"""

from __future__ import annotations

import pytest
import yaml

from genesis.intent_check import SYSTEM as INTENT_SYSTEM
from genesis.service import GenesisService
from tests.test_elicitation_dependent_after_reopen import (
    _approve,
    _edit,
    _on_theory,
    _view,
)
from tests.test_elicitation_edit_without_draft import SPEC_ID, DraftFailingProvider
from tests.test_elicitation_edit_without_draft import service as service  # noqa: F401
from tests.test_elicitation_reopen_keeps_section import (
    _approved_through,
    _package_bytes,
    _sections,
    _stored,
)

# --- the regression: a preview before the first edit ----------------------------------


def test_a_preview_before_the_first_edit_makes_no_provider_call(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 10's scenario with a preview first: only the edits' checks call."""
    session_id = _on_theory(service, domain="ready")
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    DraftFailingProvider.requests.clear()
    before = service.get_specification(SPEC_ID)
    package_before = _package_bytes(service)

    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]

    assert previewed is not None
    assert (
        yaml.safe_load(previewed["yaml_files"]["theory.yaml"]) == _sections(before)["theory.yaml"]
    )
    check = previewed["intent_check"]
    assert check["status"] == "not_run", check
    assert check["findings"] == [], check
    # The whole point: no model call, as reaching the marked stage makes none.
    assert DraftFailingProvider.requests == [], [
        call.prompt[:80] for call in DraftFailingProvider.requests
    ]
    assert _view(service, session_id)["stages"]["theory"]["status"] == "needs_review"
    assert _package_bytes(service) == package_before
    assert _stored(service, session_id).pending_patch is None

    edits = 0
    for stage_id in ("theory", "domain"):
        assert _view(service, session_id)["current_stage"] == stage_id
        _edit(service, session_id)
        edits += 1
        result = _approve(service, session_id)
        assert result["stages"][stage_id]["status"] == "approved", stage_id

    calls = list(DraftFailingProvider.requests)
    assert all(call.system == INTENT_SYSTEM for call in calls), [call.system for call in calls]
    assert len(calls) == edits


# --- what stays the same: the reopened stage's and an edit's previews ----------------


def test_a_reopened_stage_preview_still_runs_the_intent_check(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reopened stage's empty pending patch is a draft, and keeps its check."""
    session_id = _approved_through(service, 3)
    service.reopen_elicitation_stage(session_id, "openness")
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "1")
    DraftFailingProvider.requests.clear()

    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]

    assert previewed is not None
    assert previewed["intent_check"]["status"] == "ok"
    calls = list(DraftFailingProvider.requests)
    assert [call.system for call in calls] == [INTENT_SYSTEM]
