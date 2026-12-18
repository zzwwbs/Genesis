"""Issue #253: a marked stage approved with no edit is judged as its preview shows.

Finding U of the 2026-12-05 guided recheck: after openness was reopened and
re-approved, theory was ``needs_review``. Its preview showed no error, yet
approving it as it stood was refused with ``STAGE_INCOMPLETE: completion rules
unresolved: canonical_schema_valid``. The preview defers an error whose
``dependency_section`` is owned by a later stage; the unchanged re-approval
counted every error of the stored package, unfiltered.

After the change both read one stage-scoped inspection: the unchanged approval
refuses on content exactly when the preview of its unchanged sections shows a
validation error, and a refusal names the error, the stage that owns it, and
what to do.

Every state is reached through answers, drafts, edits, reopens and approvals
with the scripted fake provider, or through a monkeypatched
``StudyAssistant.inspect_package``; no session field is set by hand.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from genesis.service import GenesisService
from tests.test_elicitation_api import _profile
from tests.test_elicitation_api import client as client  # noqa: F401  (pytest fixture)
from tests.test_elicitation_dependent_after_reopen import (
    STATE_REFUSALS,
    _on_approved_domain,
    _on_theory,
    _snapshot,
    _view,
)
from tests.test_elicitation_edit_without_draft import SPEC_ID
from tests.test_elicitation_edit_without_draft import service as service  # noqa: F401
from tests.test_elicitation_reopen_keeps_section import (
    _approved_through,
    _dump,
    _stored,
)

CONTENT_CODES = ("STAGE_INCOMPLETE: ", "SPECIFICATION_INVALID: ")
BARE_RULE = "STAGE_INCOMPLETE: completion rules unresolved: canonical_schema_valid"
# An actor source whose root is a state the (empty) domain does not declare.
UNKNOWN_SOURCE = "population.users"

# Injected inspection errors, each one issue as the assistant reports it.
DEFERRED = {
    "code": "INJECTED_DEFERRED",
    "severity": "error",
    "source_file": "openness.yaml",
    "json_pointer": "/openness/processes/0/actors/source",
    "dependency_section": "domain",
    "message": "an injected error the domain stage clears",
}
OWN_SECTION = {
    "code": "INJECTED_OWN",
    "severity": "error",
    "source_file": "theory.yaml",
    "json_pointer": "/theory/theory_family",
    "dependency_section": "theory",
    "message": "an injected error in the theory section",
}
UNATTRIBUTED = {
    "code": "INJECTED_UNATTRIBUTED",
    "severity": "error",
    "source_file": "theory.yaml",
    "json_pointer": "/theory/theory_family",
    "message": "an injected error with no dependency section",
}
EARLIER_SECTION = {
    "code": "INJECTED_EARLIER",
    "severity": "error",
    "source_file": "openness.yaml",
    "json_pointer": "/openness/processes/0/openness_rationale",
    "message": "an injected error in the openness section",
}


# --- helpers ------------------------------------------------------------------------


@contextmanager
def _inspection_reports(monkeypatch: pytest.MonkeyPatch, *issues: dict[str, Any]) -> Iterator[None]:
    """Every package inspection reports ``issues`` besides its own while active."""
    from genesis.assistant import AssistantResponse, StudyAssistant

    original = StudyAssistant.inspect_package

    def inspect(self: Any, source: Any) -> Any:
        report = original(self, source)
        return AssistantResponse(
            kind=report.kind,
            valid=False,
            summary=report.summary,
            issues=[*report.issues, *(dict(issue) for issue in issues)],
            guidance=report.guidance,
            suggestions=report.suggestions,
        )

    with monkeypatch.context() as patched:
        patched.setattr(StudyAssistant, "inspect_package", inspect)
        patched.setattr(StudyAssistant, "validate_package", inspect)
        yield


def _stored_issues(service: GenesisService) -> list[dict[str, Any]]:  # noqa: F811
    """The stored package's inspection, as the assistant reports it."""
    from genesis.assistant import StudyAssistant

    report = StudyAssistant().inspect_package(service._specification_dir(SPEC_ID)).as_dict()
    return list(report["issues"])


def _openness_with_unknown_source(openness: dict[str, Any]) -> dict[str, Any]:
    edited = dict(openness)
    processes = [dict(process) for process in edited["processes"]]
    processes[0]["actors"] = {"source": UNKNOWN_SOURCE}
    edited["processes"] = processes
    return edited


def _on_theory_with_deferred_error(service: GenesisService) -> str:  # noqa: F811
    """Theory ``needs_review`` after openness was reopened, edited and re-approved,
    the openness edit giving the stored package an error owned by domain."""
    session_id = _approved_through(service, 3)
    service.reopen_elicitation_stage(session_id, "openness")
    openness = yaml.safe_load(service.get_specification(SPEC_ID)["files"]["openness.yaml"])
    service.edit_elicitation_draft(
        session_id, "openness.yaml", _dump(_openness_with_unknown_source(openness))
    )
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    view = _view(service, session_id)
    assert view["current_stage"] == "theory"
    assert view["stages"]["theory"]["status"] == "needs_review"
    assert view["pending_preview"] is None
    return session_id


def _assert_deferred_error_stored(service: GenesisService) -> dict[str, Any]:  # noqa: F811
    """The precondition is real: the stored package carries the domain-owned error."""
    unknown = [
        issue
        for issue in _stored_issues(service)
        if issue.get("code") == "ACTOR_SOURCE_UNKNOWN" and issue.get("severity") == "error"
    ]
    assert unknown, _stored_issues(service)
    assert unknown[0]["dependency_section"] == "domain"
    assert UNKNOWN_SOURCE in unknown[0]["message"]
    return unknown[0]


def _assert_approved_unchanged(
    service: GenesisService,  # noqa: F811
    before: dict[str, Any],
    result: dict[str, Any],
) -> None:
    after = service.get_specification(SPEC_ID)
    assert after["version"] == before["version"] + 1
    assert after["files"] == before["files"]
    assert result["stages"]["theory"]["status"] == "approved"
    assert result["current_stage"] == "domain"


def _attributed(service: GenesisService, session_id: str, error: dict[str, Any]) -> str:  # noqa: F811
    """The error as ``attribute_specification_error`` renders it for this stage."""
    from genesis.elicitation import attribute_specification_error

    workflow, stage = service._elicitation_engine.stage_for(_stored(service, session_id))
    return attribute_specification_error(
        {
            "code": error["code"],
            "path": error["json_pointer"],
            "source_file": error["source_file"],
            "message": error["message"],
        },
        workflow,
        stage,
    )


def _refusal(call: Any) -> str | None:
    try:
        call()
    except ValueError as exc:
        return str(exc)
    return None


# --- criterion 1: the regression through real flows -----------------------------------


def test_theorys_preview_defers_the_domain_owned_error(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1(a), and the criterion-9 pin of the preview's output."""
    session_id = _on_theory_with_deferred_error(service)
    stored = _assert_deferred_error_stored(service)

    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]

    validation = previewed["validation"]
    assert validation["errors"] == []
    deferred = [
        warning for warning in validation["warnings"] if warning["code"] == "ACTOR_SOURCE_UNKNOWN"
    ]
    assert len(deferred) == 1, validation["warnings"]
    assert deferred[0]["message"] == f"{stored['message']} (deferred until the domain stage)"


def test_theory_approves_unchanged_when_its_preview_shows_no_error(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1(b): on the base, ``canonical_schema_valid`` refused it."""
    session_id = _on_theory_with_deferred_error(service)
    _assert_deferred_error_stored(service)
    before = service.get_specification(SPEC_ID)

    result = service.approve_elicitation_stage(session_id, approved_by="researcher")

    _assert_approved_unchanged(service, before, result)


def test_theory_previews_then_approves_unchanged(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1, (a) then (b) in the order the recheck took them."""
    session_id = _on_theory_with_deferred_error(service)
    _assert_deferred_error_stored(service)
    before = service.get_specification(SPEC_ID)

    previewed = service.preview_elicitation_stage(session_id)["pending_preview"]
    assert previewed["validation"]["errors"] == []
    result = service.approve_elicitation_stage(session_id, approved_by="researcher")

    _assert_approved_unchanged(service, before, result)


# --- criterion 2: through the API -----------------------------------------------------


def test_the_api_approves_theory_unchanged_with_a_deferred_error(
    client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 2: on the base the approval returned 422."""
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    _profile(client)
    started = client.post(
        "/elicitation/sessions",
        json={
            "specification_id": "api-study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        },
    )
    assert started.status_code == 201, started.text
    base = f"/elicitation/sessions/{started.json()['session_id']}"

    def post(route: str, body: dict[str, Any]) -> dict[str, Any]:
        response = client.post(f"{base}/{route}", json=body)
        assert response.status_code == 200, (route, response.text)
        return dict(response.json())

    for answer in ("A foundation answer.", "Keep messages deterministic.", "A theory answer."):
        post("messages", {"answer": answer})
        post("draft", {})
        post("preview", {})
        post("approve", {"approved_by": "researcher"})
    genesis = client.app.state.service  # type: ignore[attr-defined]

    reopened = post("reopen", {"stage_id": "openness"})
    openness = yaml.safe_load(genesis.get_specification("api-study")["files"]["openness.yaml"])
    post(
        "edit",
        {
            "filename": "openness.yaml",
            "content": _dump(_openness_with_unknown_source(openness)),
            "expected_version": reopened["base_specification_version"],
        },
    )
    post("approve", {"approved_by": "researcher"})
    on_theory = client.get(base).json()
    assert on_theory["current_stage"] == "theory"
    assert on_theory["stages"]["theory"]["status"] == "needs_review"
    before = genesis.get_specification("api-study")

    response = client.post(f"{base}/approve", json={"approved_by": "researcher"})

    assert response.status_code == 200, response.text
    approved = response.json()
    assert approved["stages"]["theory"]["status"] == "approved"
    assert approved["current_stage"] == "domain"
    after = genesis.get_specification("api-study")
    assert after["version"] == before["version"] + 1
    assert after["files"] == before["files"]


# --- criterion 3: the second content check defers too ---------------------------------


def test_an_injected_deferred_error_does_not_refuse_the_unchanged_approval(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 3: neither ``canonical_schema_valid`` nor ``SPECIFICATION_INVALID``
    refuses on an error owned by domain while theory is approved."""
    session_id = _on_theory(service)
    before = service.get_specification(SPEC_ID)

    with _inspection_reports(monkeypatch, DEFERRED):
        result = service.approve_elicitation_stage(session_id, approved_by="researcher")

    _assert_approved_unchanged(service, before, result)


# --- criterion 4: the preview and the unchanged approval agree ------------------------

AGREEMENT: dict[str, tuple[dict[str, Any], ...]] = {
    "no-error": (),
    "deferred-to-domain": (DEFERRED,),
    "no-dependency-section": (UNATTRIBUTED,),
    "own-section": (OWN_SECTION,),
    "earlier-section": (EARLIER_SECTION,),
}
REFUSED = {"no-dependency-section", "own-section", "earlier-section"}


@pytest.mark.parametrize("case", list(AGREEMENT))
def test_the_unchanged_approval_refuses_exactly_when_the_preview_shows_an_error(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Criterion 4."""
    session_id = _on_theory(service)

    with _inspection_reports(monkeypatch, *AGREEMENT[case]):
        errors = service.preview_elicitation_stage(session_id)["pending_preview"]["validation"][
            "errors"
        ]
        refusal = _refusal(
            lambda: service.approve_elicitation_stage(session_id, approved_by="researcher")
        )

    assert bool(errors) == (case in REFUSED), errors
    assert (refusal is not None) == bool(errors), refusal
    if refusal is not None:
        assert refusal.startswith(CONTENT_CODES), refusal
        assert not any(marker in refusal for marker in STATE_REFUSALS), refusal


# --- criteria 5 and 6: a refusal says what to do --------------------------------------


def test_a_refusal_for_this_stages_section_names_the_error_and_the_edit(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 5(a) and (b), the stage being approved."""
    session_id = _on_theory(service)

    with _inspection_reports(monkeypatch, OWN_SECTION):
        refusal = _refusal(
            lambda: service.approve_elicitation_stage(session_id, approved_by="researcher")
        )

    assert refusal is not None
    assert refusal.startswith(CONTENT_CODES), refusal
    assert refusal.strip() != BARE_RULE
    assert _attributed(service, session_id, OWN_SECTION) in refusal, refusal
    assert OWN_SECTION["message"] in refusal
    assert re.search(r"\bedit", refusal, re.IGNORECASE), refusal
    assert "approve" in refusal.lower(), refusal


def test_a_refusal_for_an_earlier_stages_section_names_the_stage_to_reopen(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 5(a) and (b), an earlier stage's section."""
    session_id = _on_theory(service)

    with _inspection_reports(monkeypatch, EARLIER_SECTION):
        refusal = _refusal(
            lambda: service.approve_elicitation_stage(session_id, approved_by="researcher")
        )

    assert refusal is not None
    assert refusal.startswith(CONTENT_CODES), refusal
    assert refusal.strip() != BARE_RULE
    assert _attributed(service, session_id, EARLIER_SECTION) in refusal, refusal
    assert EARLIER_SECTION["message"] in refusal
    assert "reopen" in refusal.lower(), refusal
    assert "openness" in refusal, refusal


def test_a_checklist_refusal_names_the_incomplete_item(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6."""
    session_id = _on_theory(service)
    service.update_checklist_item(SPEC_ID, "l2-theory-logic", status="unresolved")

    refusal = _refusal(
        lambda: service.approve_elicitation_stage(session_id, approved_by="researcher")
    )

    assert refusal is not None
    assert refusal.startswith("STAGE_INCOMPLETE: "), refusal
    assert "l2-theory-logic" in refusal, refusal
    assert "l2-process-relations" not in refusal, refusal


# --- criterion 7: a refused unchanged approval writes nothing -------------------------


@pytest.mark.parametrize("case", ["own-section", "earlier-section", "no-dependency-section"])
def test_a_refused_unchanged_approval_writes_nothing_and_offers_the_edit(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Criterion 7, a pin of Issue #153's criterion 8."""
    session_id = _on_theory(service)

    with _inspection_reports(monkeypatch, *AGREEMENT[case]):
        stored, package = _snapshot(service, session_id)
        with pytest.raises(ValueError):
            service.approve_elicitation_stage(session_id, approved_by="researcher")
        assert _snapshot(service, session_id) == (stored, package)
        actions = _view(service, session_id)["allowed_actions"]
        assert "edit_draft" in actions, actions


# --- criterion 8: the final stage's compile gate stays --------------------------------


def test_the_final_stage_unchanged_still_refuses_a_package_that_does_not_compile(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 8, a pin: a real compilation refusal of the stored package is
    reported through the existing probe, as ``tests/test_elicitation_approval.py``
    does."""
    session_id = _on_approved_domain(service)
    service.approve_elicitation_stage(session_id, approved_by="researcher")
    view = _view(service, session_id)
    assert view["current_stage"] == "experiment-design"
    assert view["stages"]["experiment-design"]["status"] == "needs_review"
    consulted: list[Path] = []

    def refusing(directory: Path) -> list[dict[str, object]]:
        consulted.append(directory)
        return [
            {
                "code": "THEORY_MECHANISM_UNKNOWN",
                "path": "",
                "source_file": "theory.yaml",
                "message": "relation binds a mechanism the package does not declare",
            }
        ]

    monkeypatch.setattr(service, "_compile_errors_for", refusing)
    stored, package = _snapshot(service, session_id)

    with pytest.raises(ValueError) as refused:
        service.approve_elicitation_stage(session_id, approved_by="researcher")

    assert str(refused.value).startswith("SPECIFICATION_INVALID: the package does not compile: "), (
        str(refused.value)
    )
    assert "relation binds a mechanism the package does not declare" in str(refused.value)
    assert consulted
    assert _snapshot(service, session_id) == (stored, package)
