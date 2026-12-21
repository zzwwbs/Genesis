"""Issue #390: a session's compiles check an elicited declaration's evidence.

The two compiles an elicitation session runs, the stage preview's full compile
and the final-stage re-approval check, pass the stored specification's
provenance record to the compiler when, and only when, its ``origin`` is exactly
``"elicitation"``. A bound declaration with no ``evidence_refs`` in a
session-created package is then reported as ``DECLARATION_UNSTATED`` in the
preview's ``compile_errors``, and the final-stage approval is refused, so a
session can no longer approve a package ``compile_study`` refuses.

The tests reach the slice only through the entry points the Issue names:

- ``start_elicitation`` (``mode: "agent"``), ``record_elicitation_statement``,
  ``propose_elicitation_edit``, ``preview_elicitation_stage``,
  ``reopen_elicitation_stage`` and ``approve_elicitation_stage`` (criteria 1 to
  3, 5, 6 and 8);
- ``compile_study`` and ``get_specification`` (criteria 1, 4 to 6 and 9);
- ``StudyCompiler.__init__``'s ``package_provenance`` keyword, observed through a
  spy while the session compiles run (criteria 7 and 8);
- ``GenesisService._package_content_hash`` (criterion 9);
- ``docs/GENESIS_Architecture.md`` §5, read as text (criterion 10).

Every test is offline: the intent check is off (``GENESIS_INTENT_CHECK=0``),
the provider is scripted and, where a session is driven, raises on any call.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_code_proposals_previewed import RULES, _code, _declaration
from tests.test_agent_edits_through_session import (
    AGENT,
    PROFILE,
    RESEARCHER,
    STAGE_ORDER,
    AgentScriptedProvider,
    _proposal,
    _start_agent,
    _stored,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_elicitation_approval import STAGE_PATCHES

REPO = Path(__file__).resolve().parent.parent
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"

STUDY = "evidence-study"
UNSTATED = "DECLARATION_UNSTATED"
INVALID_DECLARATION = "DECLARATION_INVALID"
REFUSAL = "SPECIFICATION_INVALID: the package does not compile:"
FINAL = STAGE_ORDER[-1]
OPENNESS_INDEX = STAGE_ORDER.index("openness")
_OMIT = object()
_KEEP = object()

BIND = {
    "op": "replace",
    "path": "/openness/processes",
    "value": [
        {
            "id": "proc-score",
            "executor": {
                "mode": "computational",
                "parameters": {"entry_point": "package:rules:score"},
            },
            "context_policy": "public",
            "trigger": {"type": "phase", "phase": 0, "repeat": True},
        }
    ],
}


def _entry(evidence_refs: Any = _OMIT) -> dict[str, Any]:
    """``_declaration("score-rule", "rules", "score")`` with its refs replaced or removed."""
    entry = _declaration("score-rule", "rules", "score")
    if evidence_refs is _OMIT:
        entry.pop("evidence_refs")
    else:
        entry["evidence_refs"] = copy.deepcopy(evidence_refs)
    return entry


VALID = ["turn-2"]


def _declarations(evidence_refs: Any = _OMIT) -> str:
    return yaml.safe_dump(
        {"schema_version": "1.0", "study_id": STUDY, "functions": [_entry(evidence_refs)]},
        sort_keys=False,
    )


def _openness(evidence_refs: Any) -> list[dict[str, Any]]:
    return [
        copy.deepcopy(BIND),
        _code("add", "rules.py", RULES),
        _code("add", "declarations.yaml", _declarations(evidence_refs)),
    ]


def _spec_dir(service: GenesisService) -> Path:  # noqa: F811
    return service._specification_dir(STUDY)


def _metadata(service: GenesisService) -> dict[str, Any]:  # noqa: F811
    loaded: dict[str, Any] = json.loads((_spec_dir(service) / "metadata.json").read_text())
    return loaded


def _write_record(service: GenesisService, record: Any) -> None:  # noqa: F811
    """Replace the stored specification's ``provenance``; ``_OMIT`` removes the key."""
    path = _spec_dir(service) / "metadata.json"
    metadata = json.loads(path.read_text())
    if record is _OMIT:
        metadata.pop("provenance", None)
    else:
        metadata["provenance"] = copy.deepcopy(record)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True))


def _write_stored_declarations(service: GenesisService, evidence_refs: Any) -> None:  # noqa: F811
    (_spec_dir(service) / "code" / "declarations.yaml").write_text(_declarations(evidence_refs))


def _unstated(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ``DECLARATION_UNSTATED`` entries naming ``score-rule`` and ``evidence_refs``."""
    return [
        error
        for error in errors or []
        if error.get("code") == UNSTATED
        and "score-rule" in str(error.get("message", ""))
        and "evidence_refs" in str(error.get("message", ""))
    ]


def _compile_errors(view: dict[str, Any]) -> list[dict[str, Any]]:
    preview = view.get("pending_preview") or view
    return list(preview["validation"].get("compile_errors") or [])


def _propose_stage(
    service: GenesisService,  # noqa: F811
    session_id: str,
    stage: str,
    evidence_refs: Any,
) -> dict[str, Any]:
    """Record the researcher's turn and propose the stage's edit, as ``_completed_with_code``."""
    assert service.get_elicitation(session_id)["current_stage"] == stage
    service.record_elicitation_statement(
        session_id, f"The researcher's account of {stage}.", recorded_by=AGENT
    )
    operations = _openness(evidence_refs) if stage == "openness" else STAGE_PATCHES[stage]
    proposal = _proposal(service, session_id, operations=copy.deepcopy(list(operations)))
    return service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)


def _session(
    service: GenesisService,  # noqa: F811
    evidence_refs: Any,
    *,
    approve_final: bool = True,
    stored_at_final: Any = _KEEP,
) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    """One offline agent session over a new specification, as ``_completed_with_code``.

    Each stage records a turn, proposes its edit and is previewed; every stage
    but the last is approved, and the last only when ``approve_final``. Unless
    ``stored_at_final`` is ``_KEEP``, the stored declaration's refs are replaced
    by it (``_OMIT`` removes them) before the last stage is proposed: since
    Issue #447 openness refuses a declaration without refs, so this is how a
    session reaches the final stage with the fault. Returns the session and each
    stage's preview ``compile_errors``.
    """
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    session_id = _start_agent(service, STUDY)
    errors: dict[str, list[dict[str, Any]]] = {}
    for stage in STAGE_ORDER:
        if stage == FINAL and stored_at_final is not _KEEP:
            _write_stored_declarations(service, stored_at_final)
        _propose_stage(service, session_id, stage, evidence_refs)
        errors[stage] = _compile_errors(service.preview_elicitation_stage(session_id))
        if stage != FINAL or approve_final:
            service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    return session_id, errors


def _keyed_compile(service: GenesisService, name: str) -> dict[str, Any]:  # noqa: F811
    return service.compile_study(None, f"builds/{name}", specification_id=STUDY)


def _identity(build: dict[str, Any], service: GenesisService) -> tuple[str, str, str]:  # noqa: F811
    path = Path(build["path"])
    if not path.is_absolute():
        path = service.resolve_path(path)
    manifest = json.loads((path / "build_manifest.json").read_text())
    return (
        str(manifest["source_hash"]),
        str(manifest["build_hash"]),
        str(manifest["package_closure_digest"]),
    )


def _declaration_issues(entries: list[Any]) -> list[tuple[str, str]]:
    """(code, message) of each ``DECLARATION_UNSTATED`` or ``DECLARATION_INVALID``
    entry about ``evidence_refs``, in order."""
    found = []
    for entry in entries:
        if isinstance(entry, dict):
            code, message = str(entry.get("code", "")), str(entry.get("message", ""))
        else:
            code, message = str(getattr(entry, "code", "")), str(getattr(entry, "message", ""))
        if code in {UNSTATED, INVALID_DECLARATION} and "evidence_refs" in message:
            found.append((code, message))
    return found


def _compile_study_issues(service: GenesisService, name: str) -> list[tuple[str, str]]:  # noqa: F811
    with pytest.raises(ValueError) as caught:
        _keyed_compile(service, name)
    issues = getattr(caught.value, "issues", None)
    assert issues is not None, str(caught.value)
    return _declaration_issues(list(issues))


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every ``package_provenance`` handed to ``StudyCompiler``; ``_OMIT`` when not passed."""
    seen: list[Any] = []
    original = StudyCompiler.__init__

    def recording(self: StudyCompiler, *args: Any, **kwargs: Any) -> None:
        record = kwargs.get("package_provenance", _OMIT)
        seen.append(record if record is _OMIT else copy.deepcopy(record))
        original(self, *args, **kwargs)

    monkeypatch.setattr(StudyCompiler, "__init__", recording)
    return seen


def _passed_records(seen: list[Any]) -> list[Any]:
    """What each compile received, ``None`` standing for "nothing passed"."""
    return [None if record is _OMIT else record for record in seen]


# --- 1 and 2. The regression, end to end ------------------------------------------


def test_an_elicited_declaration_without_refs_is_refused_at_final_approval(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 1: the session that completed at 94d4c83 is refused before approval.

    Issue #447: openness now refuses the declaration, so the fault is written to
    the stored package after a valid openness and before the final stage."""
    session_id, errors = _session(service, VALID, approve_final=False, stored_at_final=_OMIT)
    assert service.get_specification(STUDY)["provenance"]["origin"] == "elicitation"
    assert _unstated(errors[FINAL]), errors[FINAL]

    with pytest.raises(ValueError) as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    message = str(refused.value)
    assert message.startswith(REFUSAL), message
    assert "evidence_refs" in message, message

    view = service.get_elicitation(session_id)
    assert view["status"] != "completed"
    assert view["stages"][FINAL]["status"] != "approved"
    assert service.get_specification(STUDY)["status"] != "approved"
    assert AgentScriptedProvider.calls == []


def test_every_preview_from_the_declaration_on_reports_it(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 2, as Issue #447 restates it: the openness preview lists the entry
    in ``compile_errors`` and in ``validation.errors``, and the openness approval is
    refused (#390 pinned that it was approved). Every later preview of a package
    that carries the fault lists it in ``compile_errors``."""
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    session_id = _start_agent(service, STUDY)
    for stage in STAGE_ORDER[:OPENNESS_INDEX]:
        _propose_stage(service, session_id, stage, VALID)
        service.preview_elicitation_stage(session_id)
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    _propose_stage(service, session_id, "openness", _OMIT)
    view = service.preview_elicitation_stage(session_id)
    assert len(_unstated(_compile_errors(view))) == 1, _compile_errors(view)
    preview = view.get("pending_preview") or view
    assert len(_unstated(preview["validation"].get("errors") or [])) == 1, preview["validation"]
    with pytest.raises(ValueError) as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert "evidence_refs" in str(refused.value), str(refused.value)
    assert service.get_elicitation(session_id)["stages"]["openness"]["status"] != "approved"

    _propose_stage(service, session_id, "openness", VALID)
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    for stage in STAGE_ORDER[OPENNESS_INDEX + 1 :]:
        _write_stored_declarations(service, _OMIT)
        _propose_stage(service, session_id, stage, VALID)
        errors = _compile_errors(service.preview_elicitation_stage(session_id))
        assert len(_unstated(errors)) == 1, (stage, errors)
        if stage == FINAL:
            break
        # Restore the refs before approving: how a theory or domain preview shows
        # a fault openness let through is outside Issue #447.
        _write_stored_declarations(service, VALID)
        service.preview_elicitation_stage(session_id)
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == FINAL
    assert AgentScriptedProvider.calls == []


# --- 3. The re-approval branch ----------------------------------------------------


def _final_needing_review(service: GenesisService) -> str:  # noqa: F811
    """A completed elicited session whose final stage is ``needs_review`` with no
    pending patch, so its approval takes the branch that calls ``_compile_errors_for``."""
    session_id, _errors = _session(service, VALID)
    assert service.get_elicitation(session_id)["status"] == "completed"
    service.reopen_elicitation_stage(session_id, STAGE_ORDER[0])
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    for _step in range(len(STAGE_ORDER)):
        view = service.get_elicitation(session_id)
        if view["current_stage"] == FINAL:
            break
        assert _stored(service, session_id).pending_patch is None, view["current_stage"]
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == FINAL
    assert view["stages"][FINAL]["status"] == "needs_review"
    assert _stored(service, session_id).pending_patch is None
    return session_id


def test_the_reapproval_of_a_declaration_without_refs_is_refused(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3: the final stage re-approved with no pending patch is refused."""
    session_id = _final_needing_review(service)
    _write_stored_declarations(service, _OMIT)
    assert _metadata(service)["provenance"]["origin"] == "elicitation"
    with pytest.raises(ValueError) as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    message = str(refused.value)
    assert message.startswith(REFUSAL), message
    assert "evidence_refs" in message, message
    assert service.get_elicitation(session_id)["stages"][FINAL]["status"] != "approved"
    assert AgentScriptedProvider.calls == []


def test_the_reapproval_of_a_declaration_with_refs_succeeds(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 3's other side: the same branch approves valid refs."""
    session_id = _final_needing_review(service)
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"][FINAL]["status"] == "approved"


# --- 4. Blank and malformed refs agree with compile_study --------------------------

BAD_REFS = {
    "absent": _OMIT,
    "empty-list": [],
    "empty-string": [""],
    "blank-string": ["  "],
    "scalar": "turn-1",
}


@pytest.mark.parametrize("refs", list(BAD_REFS.values()), ids=list(BAD_REFS))
def test_the_preview_and_compile_study_agree_on_evidence_issues(
    service: GenesisService,  # noqa: F811
    refs: Any,
) -> None:
    """Criterion 4: over the stored package, the preview of the reopened final stage
    lists the same evidence issues, entry for entry, as ``compile_study``."""
    session_id, _errors = _session(service, VALID)
    _write_stored_declarations(service, refs)
    expected = _compile_study_issues(service, "keyed")
    assert expected, "compile_study must refuse the declaration under an elicitation record"

    service.reopen_elicitation_stage(session_id, FINAL)
    previewed = _declaration_issues(_compile_errors(service.preview_elicitation_stage(session_id)))
    assert previewed == expected
    with pytest.raises(ValueError) as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert str(refused.value).startswith(REFUSAL), str(refused.value)
    assert "evidence_refs" in str(refused.value)


# --- 5. Valid elicited declarations still approve and compile ----------------------


def test_an_elicited_declaration_with_refs_completes_and_compiles(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 5."""
    session_id, errors = _session(service, VALID)
    assert all(_unstated(found) == [] for found in errors.values()), errors
    assert service.get_elicitation(session_id)["status"] == "completed"
    specification = service.get_specification(STUDY)
    assert specification["status"] == "approved"
    assert specification["provenance"]["origin"] == "elicitation"
    build = _keyed_compile(service, "valid")
    assert not build.get("issues"), build.get("issues")
    assert AgentScriptedProvider.calls == []


# --- 6. Imported specifications keep the import exception --------------------------


@pytest.fixture
def imported(service: GenesisService) -> Iterator[GenesisService]:  # noqa: F811
    """A second workspace holding, as imported, a package whose bound declaration
    states no refs.

    The package is made by an elicited session in ``service``, its stored
    declaration's refs removed, and copied without ``metadata.json`` into the
    second workspace, which imports it.
    """
    _session(service, VALID)
    _write_stored_declarations(service, _OMIT)
    second = GenesisService(service.workspace.parent / "imported-workspace")
    try:
        second.create_model_profile(
            {
                "id": PROFILE,
                "provider": "openai-compatible",
                "base_url": "https://example.test/v1",
                "model": "m",
                "api_key_env": "GENESIS_FAKE_KEY",
            }
        )
        package = second.workspace / "packages" / STUDY
        shutil.copytree(
            _spec_dir(service),
            package,
            ignore=shutil.ignore_patterns("metadata.json", "checklist.json"),
        )
        second.import_package(package)
        assert second.get_specification(STUDY)["provenance"]["origin"] == "imported"
        yield second
    finally:
        second.close()


def test_an_imported_declaration_without_refs_previews_approves_and_compiles(
    imported: GenesisService,
) -> None:
    """Criterion 6: no preview or approval reports the missing refs, and
    ``compile_study`` compiles the approved package."""
    AgentScriptedProvider.forbid = True
    session_id = _start_agent(imported, STUDY)
    for stage in STAGE_ORDER:
        assert imported.get_elicitation(session_id)["current_stage"] == stage
        imported.record_elicitation_statement(
            session_id, f"The researcher's account of {stage}.", recorded_by=AGENT
        )
        operations = [BIND] if stage == "openness" else list(STAGE_PATCHES[stage])
        proposal = _proposal(imported, session_id, operations=copy.deepcopy(operations))
        imported.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
        errors = _compile_errors(imported.preview_elicitation_stage(session_id))
        assert _unstated(errors) == [], (stage, errors)
        imported.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert imported.get_elicitation(session_id)["status"] == "completed"
    specification = imported.get_specification(STUDY)
    assert specification["provenance"]["origin"] == "imported"
    assert specification["status"] == "approved"
    live = yaml.safe_load(
        (imported._specification_dir(STUDY) / "code" / "declarations.yaml").read_text()
    )
    assert [entry.get("id") for entry in live["functions"]] == ["score-rule"]
    assert "evidence_refs" not in live["functions"][0]
    build = imported.compile_study(None, "builds/imported", specification_id=STUDY)
    assert not build.get("issues"), build.get("issues")
    assert AgentScriptedProvider.calls == []


# --- 7. Only an exact elicitation origin is passed ---------------------------------

OTHER_RECORDS = {
    "imported": {"origin": "imported", "sessions": []},
    "unknown": {"origin": "unknown", "sessions": []},
    "capitalised": {"origin": "Elicitation", "sessions": []},
    "other-string": {"origin": "migrated", "sessions": []},
    "no-origin": {"sessions": ["s-1"]},
    "not-a-mapping": ["elicitation"],
    "string": "elicitation",
    "absent": _OMIT,
}


def _reopened_final_records(
    service: GenesisService,  # noqa: F811
    spy: list[Any],
    record: Any,
) -> tuple[list[Any], list[Any]]:
    """What the preview's compile and the re-approval check received under ``record``.

    The final stage is brought to ``needs_review`` with no pending patch; the
    re-approval compiles through ``_compile_errors_for``, and a later reopen of
    the final stage gives the preview's compile.
    """
    session_id = _final_needing_review(service)
    _write_record(service, record)
    spy.clear()
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    reapproval = _passed_records(spy)
    service.reopen_elicitation_stage(session_id, FINAL)
    spy.clear()
    service.preview_elicitation_stage(session_id)
    preview = _passed_records(spy)
    return reapproval, preview


@pytest.mark.parametrize("record", list(OTHER_RECORDS.values()), ids=list(OTHER_RECORDS))
def test_the_session_compiles_pass_no_other_record(
    service: GenesisService,  # noqa: F811
    spy: list[Any],
    record: Any,
) -> None:
    """Criterion 7: no compile a session runs receives a record not exactly elicited."""
    reapproval, preview = _reopened_final_records(service, spy, record)
    assert reapproval, "the re-approval must compile"
    assert preview, "the preview must compile"
    assert reapproval == [None] * len(reapproval), reapproval
    assert preview == [None] * len(preview), preview


def test_the_session_compiles_pass_an_elicitation_record(
    service: GenesisService,  # noqa: F811
    spy: list[Any],
) -> None:
    """Criterion 7: the record itself, for an ``origin`` of exactly ``"elicitation"``."""
    record = {"origin": "elicitation", "sessions": ["s-1", "s-2"]}
    reapproval, preview = _reopened_final_records(service, spy, record)
    assert record in reapproval, reapproval
    assert all(seen in (None, record) for seen in reapproval), reapproval
    # The approval may extend the stored record (#309); the preview receives the
    # record stored when it runs, and nothing else.
    stored = _metadata(service)["provenance"]
    assert stored["origin"] == "elicitation"
    assert stored in preview, preview
    assert all(seen in (None, stored) for seen in preview), preview


# --- 8. The record is read from the stored specification only -----------------------

RECORDED = {
    "elicitation": {"origin": "elicitation", "sessions": ["s-stored"]},
    "imported": {"origin": "imported", "sessions": []},
}
# Each decoy says the other origin from the stored record's.
DECOYS = {"elicitation": RECORDED["imported"], "imported": RECORDED["elicitation"]}


@pytest.mark.parametrize("place", ["code", "root"])
@pytest.mark.parametrize("stored", list(RECORDED))
def test_a_record_inside_the_candidate_is_not_read(
    service: GenesisService,  # noqa: F811
    spy: list[Any],
    stored: str,
    place: str,
) -> None:
    """Criterion 8: a ``metadata.json`` or ``provenance`` file in the package's
    ``code/`` or at its root, which the candidate copy carries, does not change
    what is passed; the stored ``metadata.json`` decides."""
    session_id = _final_needing_review(service)
    _write_record(service, RECORDED[stored])
    _write_stored_declarations(service, _OMIT)
    decoy = DECOYS[stored]
    target = _spec_dir(service) / "code" if place == "code" else _spec_dir(service)
    if place == "code":
        (target / "metadata.json").write_text(json.dumps({"provenance": decoy}))
    (target / "provenance.json").write_text(json.dumps(decoy))
    (target / "provenance").write_text(json.dumps(decoy))

    spy.clear()
    view = service.preview_elicitation_stage(session_id)
    passed = _passed_records(spy)
    assert decoy not in passed, passed
    if stored == "elicitation":
        assert RECORDED["elicitation"] in passed, passed
        assert _unstated(_compile_errors(view)), _compile_errors(view)
    else:
        assert passed == [None] * len(passed), passed
        assert _unstated(_compile_errors(view)) == []
    assert _metadata(service)["provenance"] == RECORDED[stored]


def test_editing_the_stored_origin_between_previews_changes_the_outcome(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 8: the stored record decides, from refused to not refused."""
    session_id, errors = _session(service, VALID, approve_final=False, stored_at_final=_OMIT)
    assert _unstated(errors[FINAL]), errors[FINAL]
    _write_record(service, {**_metadata(service)["provenance"], "origin": "imported"})
    after = _compile_errors(service.preview_elicitation_stage(session_id))
    assert _unstated(after) == [], after


def test_editing_the_stored_origin_to_elicitation_refuses_the_declaration(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 8, the other way: an imported record edited to elicitation now refuses."""
    session_id, _errors = _session(service, VALID, approve_final=False, stored_at_final=_OMIT)
    record = _metadata(service)["provenance"]
    _write_record(service, {**record, "origin": "imported"})
    assert _unstated(_compile_errors(service.preview_elicitation_stage(session_id))) == []
    _write_record(service, record)
    assert _unstated(_compile_errors(service.preview_elicitation_stage(session_id)))


# --- 9. No hash moves ---------------------------------------------------------------


def test_the_keyed_and_path_compiles_share_one_identity(
    service: GenesisService,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Criterion 9: the record enters no hash; a path compile of the same directory,
    which passes no record, gives the same identity."""
    _session(service, VALID)
    keyed = _keyed_compile(service, "keyed")
    path_build = StudyCompiler(
        _spec_dir(service),
        theory_templates=service._workflow_registry.theory_templates(),
    ).compile(tmp_path / "path-build")
    assert _identity(keyed, service) == _identity({"path": str(path_build.path)}, service)


def test_a_preview_leaves_the_package_content_hash(
    service: GenesisService,  # noqa: F811
    spy: list[Any],
) -> None:
    """Criterion 9: a preview that passes the elicitation record moves no package
    hash and writes no ``metadata.json``."""
    session_id = _final_needing_review(service)
    before = service._package_content_hash(_spec_dir(service))
    metadata_before = (_spec_dir(service) / "metadata.json").read_bytes()
    spy.clear()
    service.preview_elicitation_stage(session_id)
    passed = _passed_records(spy)
    assert any(record is not None for record in passed), passed
    assert service._package_content_hash(_spec_dir(service)) == before
    assert (_spec_dir(service) / "metadata.json").read_bytes() == metadata_before


def test_the_compiler_version_is_unchanged() -> None:
    """Criterion 9: ``StudyCompiler.compiler_version`` stays ``"1.0"``."""
    assert StudyCompiler.compiler_version == "1.0"


# --- 10. Documentation --------------------------------------------------------------


def _study_code_paragraph() -> str:
    text = read_private(ARCHITECTURE)
    start = text.index("Study-code references")
    end = text.find("\n\n", start)
    return re.sub(r"\s+", " ", text[start : end if end != -1 else None])


def test_the_architecture_page_states_the_guided_compiles_record() -> None:
    """Criterion 10: the paragraph separates path and CLI compiles from the guided
    ones, which pass an elicitation record, and keeps the imported-only rule."""
    paragraph = _study_code_paragraph()
    assert "A path, CLI or guided compile passes no record" not in paragraph
    assert "a path compile, the CLI and the guided compiles pass none" not in paragraph
    assert re.search(r"path or CLI compile passes no record", paragraph), paragraph
    lowered = paragraph.lower()
    assert "preview" in lowered and "re-approval" in lowered, paragraph
    assert re.search(r'origin[^.]*exactly[^.]*"?elicitation"?', paragraph), paragraph
    assert "evidence_refs" in paragraph
    assert (
        "undeclared package code compiles only from a specification recorded as imported"
        in paragraph
    ), paragraph
