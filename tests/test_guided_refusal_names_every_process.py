"""A reopened openness stage's re-approval names every process needing study code.

The unchanged re-approval of an openness stage that is ``needs_review`` with no
pending draft raised only the first live validation error, so a second process
needing study code stayed hidden until the first was repaired (finding B1 of the
milestone review #283). The fresh-draft approval already names every error.

These tests reuse the scripted ``service`` fixture and the helpers of
``tests/test_guided_scope_stated.py``, and reach the re-approval branch as its
``test_reapproving_a_reopened_openness_stage_refuses_a_marked_process`` does,
through ``approve_elicitation_stage``.

Issue #284, slice ``guided-refusal-names-every-process``.
"""

from __future__ import annotations

import copy
from typing import Any

import yaml

from genesis.service import GenesisService
from tests import test_guided_scope_stated as _guided
from tests.test_guided_scope_stated import (
    COMPUTATIONAL,
    MARKED,
    PHRASE,
    _answer,
    _draft_and_approve,
    _process,
    _refusal,
    _snapshot,
    _start,
)

# The scripted service fixture of the guided-scope tests.
service = _guided.service


def _reopened_openness_needing_review(service: GenesisService) -> str:
    """Openness is ``needs_review`` with no pending draft after study-foundation
    is reopened: the setup of
    ``test_reapproving_a_reopened_openness_stage_refuses_a_marked_process``."""
    sid = _start(service)
    for _stage in ("study-foundation", "openness"):
        _answer(service, sid)
        _draft_and_approve(service, sid)
    assert service.get_elicitation(sid)["current_stage"] == "theory"
    service.reopen_elicitation_stage(sid, "study-foundation")
    _answer(service, sid)
    _draft_and_approve(service, sid)
    session = service.get_elicitation(sid)
    assert session["current_stage"] == "openness"
    assert session["stages"]["openness"]["status"] == "needs_review"
    assert service._elicitation_engine.require_session(sid).pending_patch is None
    return sid


def _accept_processes(service: GenesisService, processes: list[dict[str, Any]]) -> None:
    """Write processes into the accepted ``openness.yaml``, as a package accepted
    before the guided refusal existed would hold them."""
    openness = service._specification_dir("stage-study") / "openness.yaml"
    document = yaml.safe_load(openness.read_text())
    document["processes"] = copy.deepcopy(processes)
    openness.write_text(yaml.safe_dump(document, sort_keys=False))


def _two_marked_processes() -> list[dict[str, Any]]:
    return [_process("first-rule", MARKED), _process("second-rule", MARKED)]


def test_reapproval_refusal_names_every_marked_process(service: GenesisService) -> None:
    sid = _reopened_openness_needing_review(service)
    _accept_processes(service, _two_marked_processes())
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert "first-rule" in refusal, refusal
    assert "second-rule" in refusal, refusal
    assert PHRASE in refusal, refusal
    session = service.get_elicitation(sid)
    assert session["current_stage"] == "openness"
    assert session["stages"]["openness"]["status"] != "approved"


def test_reapproval_refusal_names_each_code_bound_process_with_its_reason(
    service: GenesisService,
) -> None:
    sid = _reopened_openness_needing_review(service)
    _accept_processes(
        service,
        [
            _process("marked-rule", MARKED),
            _process("bound-rule", COMPUTATIONAL),
            _process("built-rule", {"mode": "deterministic"}),
        ],
    )
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    assert "marked-rule" in refusal, refusal
    assert "bound-rule" in refusal, refusal
    assert "built-rule" not in refusal, refusal
    # Each process's reason from guided_needs_study_code_issues.
    assert "marked supplied_at_run_time" in refusal, refusal
    assert "parameters.entry_point" in refusal, refusal
    assert service.get_elicitation(sid)["current_stage"] == "openness"


def test_a_refused_reapproval_naming_every_process_writes_nothing(
    service: GenesisService,
) -> None:
    sid = _reopened_openness_needing_review(service)
    _accept_processes(service, _two_marked_processes())
    before = _snapshot(service)
    _refusal(service, sid)
    after = _snapshot(service)
    assert after["version"] == before["version"]
    assert after["approvals"] == before["approvals"]
    assert after["files"] == before["files"]
    session = service.get_elicitation(sid)
    assert session["current_stage"] == "openness"
    assert session["stages"]["openness"]["status"] != "approved"


def test_a_single_error_reapproval_refusal_is_unchanged(service: GenesisService) -> None:
    sid = _reopened_openness_needing_review(service)
    _accept_processes(service, [_process("first-rule", MARKED)])
    session = service._elicitation_engine.require_session(sid)
    errors = service._inspect_current_package(session)["errors"]
    assert len(errors) == 1, errors
    workflow, stage = service._elicitation_engine.stage_for(session)
    expected = GenesisService._content_refusal(errors[0], workflow, stage)
    assert _refusal(service, sid) == expected
