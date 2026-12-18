"""Issue #363: an agent session's package code is proposed, edited, previewed and approved.

In an agent session, at the stage that owns ``/openness``, an agent's proposal
may carry ``/code/<module>.py`` and ``/code/declarations.yaml`` operations, and
the researcher may edit such a file with ``edit_elicitation_draft``. Agent
previews enable the code overlay of #361. The researcher's approval of the
stage is the only thing that writes the previewed code into the live
``code/``: inside the approval's package transaction, before the version is
recorded, and only over the ``code/`` the preview digested. Guided sessions
and model drafts still refuse code.

The tests reach the slice only through ``propose_elicitation_edit``,
``edit_elicitation_draft``, ``preview_elicitation_stage``,
``approve_elicitation_stage``, ``_package_transaction(..., guard=...)`` and
``_approval_code_guard``, which the Issue names. ``update_specification``,
``_record_stage_approval``, ``approve_specification`` and ``shutil.copytree``
as ``genesis.service`` uses it are wrapped only to observe order or inject a
failure. A live ``code/`` written by a test before a proposal stands in for
code an earlier approval wrote.

Every test is offline: the intent check is off (``GENESIS_INTENT_CHECK=0``) and
the provider is scripted.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests.test_agent_code_proposals_previewed import (
    RULES,
    RULES_REVISED,
    _code,
    _declaration,
    _declarations_text,
    _live_digest,
)
from tests.test_agent_edits_through_session import (
    ABSENT,
    AGENT,
    RESEARCHER,
    SPEC_ID,
    AgentScriptedProvider,
    _drive_to,
    _proposal,
    _spec_state,
    _start_agent,
    _start_guided,
    _state_and_propose,
    _store_bytes,
    _stored,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_elicitation_approval import STAGE_PATCHES

PATH_FORBIDDEN = "PATCH_PATH_FORBIDDEN"
OUTPUT_INVALID = "ASSISTANT_OUTPUT_INVALID"
EVIDENCE_INVALID = "ASSISTANT_EVIDENCE_INVALID"
STALE = "PATCH_BASE_STALE"
_OMITTED = object()

OPENNESS = list(STAGE_PATCHES["openness"])
DECLARATIONS = _declarations_text(_declaration("score-rule", "rules", "score"))
DECLARATIONS_REVISED = _declarations_text(
    _declaration("score-rule", "rules", "score"),
    _declaration("other-rule", "rules", "other"),
)
# Non-ASCII text: the approval writes the value as UTF-8 bytes.
HELPERS = '# Règle de comptage.\ndef tally(invocation):\n    return {"counter": 7}\n'
UNTOUCHED = "UNTOUCHED = 1\n"
OBSOLETE = "OBSOLETE = 1\n"
OUTSIDE = b"# rewritten outside the session\nVALUE = 1\n"

# The live code/ before the approval scenario, and the operations that change it.
LIVE = {"rules.py": RULES, "untouched.py": UNTOUCHED, "obsolete.py": OBSOLETE}
CODE_OPERATIONS = [
    _code("replace", "rules.py", RULES_REVISED),
    _code("add", "declarations.yaml", DECLARATIONS_REVISED),
    _code("add", "helpers.py", HELPERS),
    _code("remove", "obsolete.py"),
]
EXPECTED_CODE = {
    "rules.py": RULES_REVISED.encode("utf-8"),
    "declarations.yaml": DECLARATIONS_REVISED.encode("utf-8"),
    "helpers.py": HELPERS.encode("utf-8"),
    "untouched.py": UNTOUCHED.encode("utf-8"),
}


# --- helpers ------------------------------------------------------------------------


def _directory(service: GenesisService) -> Path:  # noqa: F811
    return service._specification_dir(SPEC_ID)


def _code_dir(service: GenesisService) -> Path:  # noqa: F811
    return _directory(service) / "code"


def _write_live(service: GenesisService, files: dict[str, str]) -> None:  # noqa: F811
    code_dir = _code_dir(service)
    code_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (code_dir / name).write_bytes(text.encode("utf-8"))


def _live_code(service: GenesisService) -> dict[str, bytes]:  # noqa: F811
    code_dir = _code_dir(service)
    if not code_dir.is_dir():
        return {}
    return {
        path.relative_to(code_dir).as_posix(): path.read_bytes()
        for path in sorted(code_dir.rglob("*"))
        if path.is_file()
    }


def _rewrite_outside(service: GenesisService) -> None:  # noqa: F811
    """An outside writer (a hand edit, another process) rewriting ``code/rules.py``."""
    (_code_dir(service) / "rules.py").write_bytes(OUTSIDE)


def _agent_at_openness(
    service: GenesisService,  # noqa: F811
    live: dict[str, str] | None = None,
) -> str:
    """An agent session at the openness stage with one statement recorded after it."""
    session_id = _start_agent(service)
    _drive_to(service, session_id, "openness")
    if live:
        _write_live(service, live)
    service.record_elicitation_statement(
        session_id, "The score rule sets the counter; no process binds it yet.", recorded_by=AGENT
    )
    return session_id


def _guided_at_openness(service: GenesisService) -> str:  # noqa: F811
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    service.submit_elicitation_message(session_id, "The openness stage, as I see it.")
    return session_id


def _propose(
    service: GenesisService,  # noqa: F811
    session_id: str,
    operations: list[dict[str, Any]],
    **kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    proposal = _proposal(service, session_id, operations=operations, **kwargs)
    view = service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    return proposal, view


def _openness_with_code(
    service: GenesisService,  # noqa: F811
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """The approval scenario: live code/ as ``LIVE``, a proposal carrying code operations."""
    session_id = _agent_at_openness(service, LIVE)
    proposal, view = _propose(service, session_id, [*OPENNESS, *CODE_OPERATIONS])
    return session_id, proposal, view


def _session_fields(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    stored = _stored(service, session_id)
    return {
        "current_stage": stored.current_stage,
        "status": stored.status,
        "stage_status": stored.stages[stored.current_stage].status,
        "pending_patch": stored.pending_patch,
        "base_specification_version": stored.base_specification_version,
    }


def _code_ops(patch: dict[str, Any], path: str) -> list[dict[str, Any]]:
    return [operation for operation in patch["operations"] if operation["path"] == path]


def _evidence_for(patch: dict[str, Any], target: str) -> list[dict[str, Any]]:
    return [
        {"target": item["target"], "source_turns": list(item["source_turns"])}
        for item in patch["evidence"]
        if item["target"] == target
    ]


# --- 1. An agent proposal carries code ----------------------------------------------


def test_agent_proposal_with_code_operations_is_stored_and_previewed(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service, LIVE)
    digest = _live_digest(_code_dir(service))
    proposal = _proposal(service, session_id, operations=[*OPENNESS, *CODE_OPERATIONS])
    view = service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)

    stored = _stored(service, session_id)
    assert stored.pending_patch is not None
    assert [operation["path"] for operation in stored.pending_patch["operations"]] == [
        operation["path"] for operation in proposal["operations"]
    ]
    for operation in CODE_OPERATIONS:
        (kept,) = _code_ops(stored.pending_patch, operation["path"])
        assert kept["op"] == operation["op"]
        if "value" in operation:
            assert kept["value"] == operation["value"]
    assert getattr(stored, "pending_proposed_by", ABSENT) == AGENT
    assert stored.status == "awaiting_approval"

    preview = view["pending_preview"]
    assert preview["code_digest"] == digest
    assert [item["module"] for item in preview["declarations"]] == ["rules", "rules"]
    for name in ("rules.py", "declarations.yaml", "helpers.py", "obsolete.py"):
        assert f"code/{name}" in preview["diffs"], name
    assert "code/untouched.py" not in preview["diffs"]
    assert "openness.yaml" in preview["diffs"]
    assert stored.pending_preview["code_digest"] == digest


# --- 2. Evidence covers code --------------------------------------------------------


def _uncovered_code_operation(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    proposal = _proposal(
        service, session_id, operations=[*OPENNESS, _code("add", "rules.py", RULES)]
    )
    proposal["evidence"] = [
        item for item in proposal["evidence"] if not item["target"].startswith("/code")
    ]
    return proposal


def _stray_code_evidence(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    proposal = _proposal(service, session_id, operations=list(OPENNESS))
    turn = proposal["evidence"][0]["source_turns"]
    proposal["evidence"] = [
        *proposal["evidence"],
        {"target": "/code/rules.py", "source_turns": list(turn)},
    ]
    return proposal


def _stray_code_assumption(service: GenesisService, session_id: str) -> dict[str, Any]:  # noqa: F811
    proposal = _proposal(service, session_id, operations=list(OPENNESS))
    proposal["assumptions"] = [{"target": "/code/rules.py", "statement": "No rule is needed."}]
    return proposal


@pytest.mark.parametrize(
    "build",
    [_uncovered_code_operation, _stray_code_evidence, _stray_code_assumption],
    ids=["uncovered-code-operation", "stray-code-evidence", "stray-code-assumption"],
)
def test_code_evidence_refusal_changes_nothing_and_calls_no_model(
    service: GenesisService,  # noqa: F811
    build: Callable[[GenesisService, str], dict[str, Any]],
) -> None:
    session_id = _agent_at_openness(service, {"rules.py": RULES})
    proposal = build(service, session_id)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    with pytest.raises(ValueError, match=rf"^{EVIDENCE_INVALID}"):
        service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    assert AgentScriptedProvider.calls == []
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


def test_code_operation_covered_by_an_assumption_is_accepted(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service)
    proposal = _proposal(
        service, session_id, operations=[*OPENNESS, _code("add", "rules.py", RULES)]
    )
    proposal["evidence"] = [
        item for item in proposal["evidence"] if not item["target"].startswith("/code")
    ]
    proposal["assumptions"] = [
        {"target": "/code/rules.py", "statement": "The counter rule is the simplest one."}
    ]
    view = service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    assert "code/rules.py" in view["pending_preview"]["diffs"]
    stored = _stored(service, session_id)
    assert _code_ops(stored.pending_patch, "/code/rules.py")
    assert [item["target"] for item in stored.pending_patch["assumptions"]] == ["/code/rules.py"]


# --- 3. Proposal refusals -----------------------------------------------------------


def _proposal_refusal(
    service: GenesisService,  # noqa: F811
    case: str,
) -> tuple[str, dict[str, Any], str]:
    if case == "stage-without-openness":
        session_id = _start_agent(service)
        service.record_elicitation_statement(session_id, "We study trust.", recorded_by=AGENT)
        operations = [*STAGE_PATCHES["study-foundation"], _code("add", "rules.py", RULES)]
        return session_id, _proposal(service, session_id, operations=operations), PATH_FORBIDDEN
    session_id = _agent_at_openness(service, {"rules.py": RULES})
    if case == "outside-path":
        operations = [*OPENNESS, {"op": "add", "path": "/code/outside/x.py", "value": "X = 1\n"}]
        return session_id, _proposal(service, session_id, operations=operations), PATH_FORBIDDEN
    if case == "remove-absent-file":
        operations = [*OPENNESS, _code("remove", "absent.py")]
        return session_id, _proposal(service, session_id, operations=operations), PATH_FORBIDDEN
    op, value = {
        "add-empty": ("add", ""),
        "add-omitted": ("add", _OMITTED),
        "replace-integer": ("replace", 5),
        "replace-list": ("replace", ["def f():", "    pass"]),
        "add-mapping": ("add", {"text": "x = 1"}),
    }[case]
    operations = [*OPENNESS, _code(op, "helpers.py" if op == "add" else "rules.py", value)]
    return session_id, _proposal(service, session_id, operations=operations), OUTPUT_INVALID


@pytest.mark.parametrize(
    "case",
    [
        "stage-without-openness",
        "outside-path",
        "remove-absent-file",
        "add-empty",
        "add-omitted",
        "replace-integer",
        "replace-list",
        "add-mapping",
    ],
)
def test_code_proposal_refusal_stores_nothing(
    service: GenesisService,  # noqa: F811
    case: str,
) -> None:
    session_id, proposal, code = _proposal_refusal(service, case)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    with pytest.raises(ValueError, match=rf"^{code}"):
        service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    assert AgentScriptedProvider.calls == []
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


# --- 4. Guided sessions and model drafts refuse code ----------------------------------


@pytest.mark.parametrize("filename", ["code/rules.py", "code/declarations.yaml"])
def test_guided_edit_of_a_code_file_is_refused(
    service: GenesisService,  # noqa: F811
    filename: str,
) -> None:
    session_id = _guided_at_openness(service)
    service.draft_elicitation(session_id)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    text = RULES if filename.endswith(".py") else DECLARATIONS
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        service.edit_elicitation_draft(session_id, filename, text)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


def test_guided_preview_of_a_stored_code_operation_is_refused(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _guided_at_openness(service)
    service.draft_elicitation(session_id)
    patch = dict(_stored(service, session_id).pending_patch)
    patch["operations"] = [*patch["operations"], _code("add", "rules.py", RULES)]
    patch["evidence"] = [
        *patch["evidence"],
        {"target": "/code/rules.py", "source_turns": [1]},
    ]
    service._elicitation_store.put_pending_patch(session_id, patch)
    service._elicitation_store.put_pending_preview(session_id, None)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        service.preview_elicitation_stage(session_id)
    assert _stored(service, session_id).pending_preview is None
    assert _spec_state(service) == spec_before


@pytest.mark.parametrize("mode", ["guided", "agent"])
def test_model_draft_carrying_a_code_operation_is_refused(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    if mode == "guided":
        session_id = _guided_at_openness(service)
    else:
        session_id = _agent_at_openness(service)
        _propose(service, session_id, list(OPENNESS))
    pending_before = _stored(service, session_id).pending_patch
    spec_before = _spec_state(service)
    monkeypatch.setitem(STAGE_PATCHES, "openness", [*OPENNESS, _code("add", "rules.py", RULES)])
    with pytest.raises(ValueError, match=PATH_FORBIDDEN):
        service.draft_elicitation(session_id)
    assert _stored(service, session_id).pending_patch == pending_before
    assert _spec_state(service) == spec_before
    assert _live_code(service) == {}


# --- 5. The researcher edits code in an agent session --------------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [("rules.py", RULES_REVISED), ("declarations.yaml", DECLARATIONS_REVISED)],
    ids=["module", "declarations"],
)
@pytest.mark.parametrize("live_has_it", [False, True], ids=["add", "replace"])
def test_researcher_code_edit_stores_one_whole_file_operation(
    service: GenesisService,  # noqa: F811
    name: str,
    text: str,
    live_has_it: bool,
) -> None:
    earlier = RULES if name == "rules.py" else DECLARATIONS
    live = {name: earlier} if live_has_it else {}
    session_id = _agent_at_openness(service, live)
    # The proposal touches the same path, so the edit replaces that operation.
    _propose(
        service,
        session_id,
        [*OPENNESS, _code("replace" if live_has_it else "add", name, earlier + "\n# draft\n")],
    )
    assert _stored(service, session_id).pending_proposed_by == AGENT
    code_before = _live_code(service)

    view = service.edit_elicitation_draft(session_id, f"code/{name}", text)

    stored = _stored(service, session_id)
    path = f"/code/{name}"
    (operation,) = _code_ops(stored.pending_patch, path)
    assert operation["op"] == ("replace" if live_has_it else "add")
    assert operation["value"] == text
    assert isinstance(operation["value"], str)
    # The canonical operation of the proposal is kept beside the edit.
    assert _code_ops(stored.pending_patch, OPENNESS[0]["path"])
    turn = stored.turns[-1]
    assert turn.response_mode == "edited"
    assert _evidence_for(stored.pending_patch, path) == [
        {"target": path, "source_turns": [turn.id]}
    ]
    assert getattr(stored, "pending_proposed_by", ABSENT) is None
    assert f"code/{name}" in view["pending_preview"]["diffs"]
    assert _live_code(service) == code_before


def test_researcher_code_edit_without_an_earlier_operation_adds_one(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service)
    _propose(service, session_id, list(OPENNESS))
    view = service.edit_elicitation_draft(session_id, "code/rules.py", RULES)
    stored = _stored(service, session_id)
    (operation,) = _code_ops(stored.pending_patch, "/code/rules.py")
    assert (operation["op"], operation["value"]) == ("add", RULES)
    assert "code/rules.py" in view["pending_preview"]["diffs"]
    assert _live_code(service) == {}


@pytest.mark.parametrize(
    ("filename", "content", "code"),
    [
        ("code/outside/x.py", "X = 1\n", PATH_FORBIDDEN),
        ("code/notes.txt", "notes\n", PATH_FORBIDDEN),
        ("code/declarations.yml", DECLARATIONS, PATH_FORBIDDEN),
        ("code/1bad.py", "X = 1\n", PATH_FORBIDDEN),
        ("code/rules.yaml", "x: 1\n", PATH_FORBIDDEN),
        ("code/rules.py", "", "VALIDATION_ERROR"),
        ("code/declarations.yaml", "", "VALIDATION_ERROR"),
    ],
    ids=[
        "outside",
        "text-file",
        "yml-declarations",
        "bad-module-name",
        "yaml-module",
        "empty-module",
        "empty-declarations",
    ],
)
def test_researcher_code_edit_refusal_leaves_the_store_byte_identical(
    service: GenesisService,  # noqa: F811
    filename: str,
    content: str,
    code: str,
) -> None:
    session_id = _agent_at_openness(service, {"rules.py": RULES})
    _propose(service, session_id, list(OPENNESS))
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{code}"):
        service.edit_elicitation_draft(session_id, filename, content)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


@pytest.mark.parametrize("filename", ["code/rules.py", "code/declarations.yaml"])
def test_researcher_code_edit_at_a_stage_without_openness_is_refused(
    service: GenesisService,  # noqa: F811
    filename: str,
) -> None:
    session_id = _start_agent(service)
    _state_and_propose(service, session_id)
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        service.edit_elicitation_draft(session_id, filename, RULES)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


# --- 6. Agent previews enable the overlay -------------------------------------------


def test_agent_preview_without_code_operations_has_the_code_views(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})
    _propose(service, session_id, list(OPENNESS))
    service.preview_elicitation_stage(session_id)
    preview = _stored(service, session_id).pending_preview
    assert preview["code_digest"] == _live_digest(_code_dir(service))
    assert [item["module"] for item in preview["declarations"]] == ["rules"]
    assert not any(key.startswith("code/") for key in preview["diffs"])


def test_agent_preview_at_a_stage_without_openness_has_the_code_digest(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _start_agent(service)
    _state_and_propose(service, session_id)
    service.preview_elicitation_stage(session_id)
    preview = _stored(service, session_id).pending_preview
    assert preview["code_digest"] == _live_digest(_code_dir(service))
    assert preview["declarations"] == []


def test_guided_preview_has_no_code_views(service: GenesisService) -> None:  # noqa: F811
    session_id = _guided_at_openness(service)
    _write_live(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    preview = _stored(service, session_id).pending_preview
    assert "code_digest" not in preview
    assert "declarations" not in preview
    assert not any(key.startswith("code/") for key in preview["diffs"])


# --- 7. The write ---------------------------------------------------------------------


def test_approval_writes_the_previewed_code_and_records_it_in_the_version(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id, _proposal_sent, view = _openness_with_code(service)
    yaml_files = dict(view["pending_preview"]["yaml_files"])
    versions_before = service.list_package_versions(SPEC_ID)

    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    assert approved["stages"]["openness"]["status"] == "approved"
    live = _live_code(service)
    assert live == EXPECTED_CODE
    assert not (_code_dir(service) / "obsolete.py").exists()

    versions = service.list_package_versions(SPEC_ID)
    assert len(versions) == len(versions_before) + 1
    snapshot = service.get_package_snapshot(SPEC_ID, int(versions[-1]["version"]))
    snapshot_code = {
        name[len("code/") :]: text
        for name, text in snapshot["files"].items()
        if name.startswith("code/")
    }
    assert snapshot_code == {name: data.decode("utf-8") for name, data in live.items()}

    directory = _directory(service)
    assert "openness.yaml" in yaml_files
    for name, text in yaml_files.items():
        written = directory / name
        if written.is_file():
            assert _shown_in(yaml.safe_load(text), yaml.safe_load(written.read_text())), name
        else:
            assert not yaml.safe_load(text), name


def _shown_in(shown: Any, written: Any) -> bool:
    """Whether the written value holds everything the preview showed.

    The writer fills fields the preview's text leaves unset with their
    defaults, so a mapping may carry more keys than the preview showed.
    """
    if isinstance(shown, dict):
        return isinstance(written, dict) and all(
            key in written and _shown_in(item, written[key]) for key, item in shown.items()
        )
    if isinstance(shown, list):
        return (
            isinstance(written, list)
            and len(shown) == len(written)
            and all(_shown_in(a, b) for a, b in zip(shown, written, strict=True))
        )
    return bool(shown == written)


# --- 8. Order ---------------------------------------------------------------------------


def test_code_is_written_inside_the_transaction_before_the_version_is_recorded(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id, _proposal_sent, _view = _openness_with_code(service)
    rules = _code_dir(service) / "rules.py"
    depth: list[int] = []
    at_transaction_entry: list[bytes] = []
    at_update: list[tuple[int, bytes]] = []

    original_transaction = service._package_transaction

    @contextmanager
    def transaction(*args: Any, **kwargs: Any):
        with original_transaction(*args, **kwargs):
            at_transaction_entry.append(rules.read_bytes())
            depth.append(1)
            try:
                yield
            finally:
                depth.pop()

    original_update = service.update_specification

    def update(*args: Any, **kwargs: Any) -> dict[str, Any]:
        at_update.append((len(depth), rules.read_bytes()))
        return original_update(*args, **kwargs)

    monkeypatch.setattr(service, "_package_transaction", transaction)
    monkeypatch.setattr(service, "update_specification", update)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    assert at_transaction_entry[0] == RULES.encode("utf-8")
    assert at_update, "the approval recorded no version through update_specification"
    in_transaction, seen = at_update[0]
    assert in_transaction >= 1
    assert seen == RULES_REVISED.encode("utf-8")


# --- 9. No other path writes code ------------------------------------------------------


def test_only_the_researchers_approval_writes_code(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service, LIVE)
    code_before = _live_code(service)

    _propose(service, session_id, [*OPENNESS, *CODE_OPERATIONS])
    assert _live_code(service) == code_before
    service.edit_elicitation_draft(session_id, "code/rules.py", RULES_REVISED + "\n# edited\n")
    assert _live_code(service) == code_before
    service.preview_elicitation_stage(session_id)
    assert _live_code(service) == code_before

    for not_the_researcher in (AGENT, "someone-else"):
        with pytest.raises(ValueError, match=r"^STAGE_APPROVAL_REQUIRED"):
            service.approve_elicitation_stage(session_id, approved_by=not_the_researcher)
        assert _live_code(service) == code_before

    # A refused approval: the specification moved on after the preview.
    form = service.get_specification(SPEC_ID)["form"]
    form["prompts"] = {"outside": "A change made outside the session."}
    version = int(service.get_specification(SPEC_ID)["version"])
    service.update_specification(SPEC_ID, form, version)
    code_after_outside_update = _live_code(service)
    assert code_after_outside_update == code_before
    with pytest.raises(ValueError, match=rf"^{STALE}"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _live_code(service) == code_before


# --- 10. Stale guard over the stored preview -----------------------------------------


@pytest.mark.parametrize("with_code", [True, False], ids=["code-operations", "canonical-only"])
def test_code_rewritten_after_the_preview_refuses_the_approval(
    service: GenesisService,  # noqa: F811
    with_code: bool,
) -> None:
    session_id = _agent_at_openness(service, LIVE)
    operations = [*OPENNESS, *CODE_OPERATIONS] if with_code else list(OPENNESS)
    _propose(service, session_id, operations)
    service.preview_elicitation_stage(session_id)
    _rewrite_outside(service)
    spec_before = _spec_state(service)
    fields_before = _session_fields(service, session_id)

    with pytest.raises(ValueError, match=rf"^{STALE}"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    assert (_code_dir(service) / "rules.py").read_bytes() == OUTSIDE
    assert _spec_state(service) == spec_before
    assert _session_fields(service, session_id) == fields_before


# --- 11. Concurrent outside edit, after the re-check ---------------------------------


def _approve_after_fresh_preview(service: GenesisService, session_id: str) -> None:  # noqa: F811
    service.preview_elicitation_stage(session_id)
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["openness"]["status"] == "approved"
    assert _live_code(service) == EXPECTED_CODE


def test_outside_edit_after_the_re_check_is_refused_and_kept(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id, _proposal_sent, _view = _openness_with_code(service)
    original = service.preview_elicitation_stage
    armed = [True]

    def re_check_then_rewrite(*args: Any, **kwargs: Any) -> dict[str, Any]:
        view = original(*args, **kwargs)
        if armed:
            armed.clear()
            _rewrite_outside(service)
        return view

    monkeypatch.setattr(service, "preview_elicitation_stage", re_check_then_rewrite)
    versions_before = service.list_package_versions(SPEC_ID)

    with pytest.raises(ValueError, match=rf"^{STALE}"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    assert not armed, "the approval did not re-check its preview"
    assert (_code_dir(service) / "rules.py").read_bytes() == OUTSIDE
    assert service.list_package_versions(SPEC_ID) == versions_before
    assert _stored(service, session_id).current_stage == "openness"
    _approve_after_fresh_preview(service, session_id)


def test_outside_edit_under_the_lock_before_the_guard_is_refused_and_kept(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id, _proposal_sent, _view = _openness_with_code(service)
    original = service._approval_code_guard
    under_lock: list[bool] = []

    def rewrite_then_guard(*args: Any, **kwargs: Any) -> Any:
        if not under_lock:
            under_lock.append(bool(service.persistence._lock._is_owned()))
            _rewrite_outside(service)
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_approval_code_guard", rewrite_then_guard)
    versions_before = service.list_package_versions(SPEC_ID)

    with pytest.raises(ValueError, match=rf"^{STALE}"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    assert under_lock == [True]
    assert (_code_dir(service) / "rules.py").read_bytes() == OUTSIDE
    assert service.list_package_versions(SPEC_ID) == versions_before
    assert _stored(service, session_id).current_stage == "openness"
    _approve_after_fresh_preview(service, session_id)


# --- 12. The guard precedes the backup -------------------------------------------------


def _files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _record_copytree(monkeypatch: pytest.MonkeyPatch, events: list[Any]) -> None:
    """Record each backup copy; ``shutil`` recurses through the patched name, so
    only the outermost call of a copy is recorded."""
    real = shutil.copytree
    depth: list[int] = []

    def copytree(*args: Any, **kwargs: Any) -> Any:
        if not depth:
            events.append("copytree")
        depth.append(1)
        try:
            return real(*args, **kwargs)
        finally:
            depth.pop()

    monkeypatch.setattr("genesis.service.shutil.copytree", copytree)


def test_transaction_guard_runs_once_under_the_lock_before_the_backup(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[Any] = []
    _record_copytree(monkeypatch, events)

    def guard() -> None:
        events.append(("guard", bool(service.persistence._lock._is_owned())))

    with service._package_transaction(SPEC_ID, guard=guard):
        events.append("body")
    assert events == [("guard", True), "copytree", "body"]


def test_transaction_guard_refusal_copies_writes_and_restores_nothing(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _directory(service)
    _write_live(service, {"rules.py": RULES})
    events: list[Any] = []
    _record_copytree(monkeypatch, events)
    at_guard: dict[str, dict[str, bytes]] = {}

    class Refused(Exception):
        pass

    refusal = Refused("PATCH_BASE_STALE: code/ changed")

    def guard() -> None:
        events.append("guard")
        (directory / "code" / "rules.py").write_bytes(OUTSIDE)
        (directory / "code" / "added_by_guard.py").write_bytes(b"ADDED = 1\n")
        at_guard["files"] = _files(directory)
        raise refusal

    with pytest.raises(Refused) as raised:
        with service._package_transaction(SPEC_ID, guard=guard):
            events.append("body")
    assert raised.value is refusal
    assert events == ["guard"]
    assert _files(directory) == at_guard["files"]
    assert (directory / "code" / "rules.py").read_bytes() == OUTSIDE


def test_transaction_without_a_guard_copies_yields_and_restores(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _directory(service)
    _write_live(service, {"rules.py": RULES})
    before = _files(directory)
    events: list[Any] = []
    _record_copytree(monkeypatch, events)

    with pytest.raises(RuntimeError, match="INJECTED"):
        with service._package_transaction(SPEC_ID):
            events.append("body")
            (directory / "code" / "rules.py").write_bytes(OUTSIDE)
            raise RuntimeError("INJECTED")
    assert events == ["copytree", "body"]
    assert _files(directory) == before

    with service._package_transaction(SPEC_ID):
        (directory / "code" / "rules.py").write_bytes(OUTSIDE)
    assert (directory / "code" / "rules.py").read_bytes() == OUTSIDE


# --- 13. Rollback ----------------------------------------------------------------------


@pytest.mark.parametrize("failing", ["_record_stage_approval", "update_specification"])
def test_failure_after_the_code_write_rolls_the_code_back_and_retries(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    session_id, _proposal_sent, _view = _openness_with_code(service)
    spec_before = _spec_state(service)
    code_before = _live_code(service)
    fields_before = _session_fields(service, session_id)
    original = getattr(service, failing)
    seen: list[dict[str, bytes]] = []

    def fail_once(*args: Any, **kwargs: Any) -> Any:
        if not seen:
            seen.append(_live_code(service))
            raise RuntimeError(f"INJECTED: {failing} failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(service, failing, fail_once)
    with pytest.raises(RuntimeError, match="INJECTED"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    assert seen == [EXPECTED_CODE], "the code was not written before the failure"
    assert _live_code(service) == code_before
    assert _spec_state(service) == spec_before
    assert _session_fields(service, session_id) == fields_before

    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["openness"]["status"] == "approved"
    assert _live_code(service) == EXPECTED_CODE
    assert len(service.list_package_versions(SPEC_ID)) == len(spec_before[2]) + 1


def test_failed_final_approval_preserves_code_an_earlier_stage_approved(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preservation, not rollback: the final stage writes no code of its own.

    The openness approval wrote the code; the final ``experiment-design``
    approval fails in ``approve_specification``, and the code the openness
    approval wrote is still in place, with the package as it was before the
    final approval.
    """
    session_id, _proposal_sent, _view = _openness_with_code(service)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _live_code(service) == EXPECTED_CODE
    _drive_to(service, session_id, "experiment-design")
    _state_and_propose(service, session_id)
    spec_before = _spec_state(service)
    original = service.approve_specification

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("INJECTED: the final approval failed")

    monkeypatch.setattr(service, "approve_specification", refuse)
    with pytest.raises(RuntimeError, match="INJECTED"):
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)

    assert _live_code(service) == EXPECTED_CODE
    assert _spec_state(service) == spec_before
    assert service.get_elicitation(session_id)["current_stage"] == "experiment-design"

    monkeypatch.setattr(service, "approve_specification", original)
    completed = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert completed["status"] == "completed"
    assert _live_code(service) == EXPECTED_CODE
