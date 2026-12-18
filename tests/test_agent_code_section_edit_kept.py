"""Regression for the implementation review's B1: a section edit keeps code.

A pending agent patch may carry ``/code/...`` operations. The researcher's
section edit replaces one canonical section and must keep the code operations
and their evidence, not validate the whole patch as canonical sections.
"""

from __future__ import annotations

import yaml

from genesis.service import GenesisService
from tests.test_agent_code_approval_integrated import (
    CODE_OPERATIONS,
    LIVE,
    OPENNESS,
    _agent_at_openness,
    _code_ops,
    _live_code,
    _propose,
    _stored,
)
from tests.test_agent_edits_through_session import (
    _accepted_section,
    service,  # noqa: F401  (the offline service fixture)
)


def test_section_edit_keeps_the_code_operations_of_the_pending_patch(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service, LIVE)
    _propose(service, session_id, [*OPENNESS, *CODE_OPERATIONS])
    section = yaml.safe_dump(_accepted_section(service, "openness.yaml"), sort_keys=False)
    code_before = _live_code(service)

    view = service.edit_elicitation_draft(session_id, "openness.yaml", section)

    stored = _stored(service, session_id)
    for operation in CODE_OPERATIONS:
        path = operation["path"]
        (kept,) = _code_ops(stored.pending_patch, path)
        assert kept["op"] == operation["op"]
        assert kept.get("value") == operation.get("value")
        assert [item for item in stored.pending_patch["evidence"] if item["target"] == path]
    assert _live_code(service) == code_before
    assert "code/rules.py" in view["pending_preview"]["diffs"]
