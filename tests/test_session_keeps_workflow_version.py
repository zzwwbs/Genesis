"""A guided session is served by the workflow version it recorded when it started.

Issue #175 (first part of the planned slice ``factor-before-delivery``, finding K of
the 2026-12-02 guided recheck). ``WorkflowRegistry`` keyed definitions by id alone,
so a session whose stored ``workflow_version`` was not the loaded one was served by
whatever version was loaded, and the draft request and the response schemas were
read from the package directory rather than from the definition the session runs.

The fixture ``tests/fixtures/workflow_versions/versioned-study`` holds one workflow
in two versions: the top-level package is version ``2`` and version ``1`` is kept
under ``versions/1/``. They differ in:

- the ``framing`` stage: its ``owned_paths`` (``/theory`` in 1, only
  ``/theory/constructs`` in 2), its opening question, its instructions, its
  ``max_turns`` (3 in 1, 5 in 2) and its template's text;
- the ``closing`` stage: its opening question and its dependency (``framing`` in 1,
  ``foundation`` in 2);
- the package's invalidation rules (1 has ``theory -> outcomes``, 2 has none);
- both response schemas: each carries a ``description`` naming its version
  (``SCHEMA-MARK-EVAL-V<n>``, ``SCHEMA-MARK-PATCH-V<n>``) and refuses a string
  carrying the other version's marker (``V2-ONLY`` in 1, ``V1-ONLY`` in 2): the
  evaluation's ``summary`` and a patch assumption's ``statement``. A neutral
  reply is valid under both. A reply is checked against the JSON Schema of the
  session's own version (draft 2020-12), as the Issue's criterion 7 requires.

A version-1 session is made the way a session started before version 2 existed
would be: the workflow root first holds version 1 as its only, top-level package,
the session is started, and then the root is replaced by the two-version package
and a new ``GenesisService`` is opened on the same workspace. A session whose
version is no longer held is made the same way, with a root that holds only
version 2.

Entry points: ``WorkflowRegistry(root).get(id)``, ``.get(id, version)`` and
``.list()``; ``GenesisService`` with ``GENESIS_WORKFLOWS`` and its elicitation
methods; ``GET /elicitation/workflows``, ``GET /elicitation/workflows/{id}`` and
``GET /elicitation/sessions``. Assistant replies are scripted; no provider is
called.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "workflow_versions" / "versioned-study"
REPO_WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
WORKFLOW_ID = "versioned-study"
PROFILE = {
    "id": "assistant",
    "provider": "openai-compatible",
    "base_url": "https://example.test/v1",
    "model": "scripted-model",
    "api_key_env": "GENESIS_FAKE_KEY",
}

V1_FRAMING_QUESTION = "VERSION-ONE framing question"
V2_FRAMING_QUESTION = "VERSION-TWO framing question"
V1_FRAMING_INSTRUCTIONS = "VERSION-ONE-INSTRUCTIONS"
V2_FRAMING_INSTRUCTIONS = "VERSION-TWO-INSTRUCTIONS"
V1_TEMPLATE = "TEMPLATE-TEXT-VERSION-ONE"
V2_TEMPLATE = "TEMPLATE-TEXT-VERSION-TWO"
V1_CLOSING_QUESTION = "VERSION-ONE closing question"
V2_CLOSING_QUESTION = "VERSION-TWO closing question"

# An operation only version 1's framing stage owns.
V1_ONLY_OPERATION = {"op": "replace", "path": "/theory/theory_family", "value": "exploratory"}
THEORY_EDIT = "theory_family: exploratory\n"
CODE = "WORKFLOW_VERSION_UNKNOWN"


# --- scripted assistant ----------------------------------------------------------


class ScriptedProvider:
    """Replies to evaluation and draft requests; records every prompt it is sent."""

    provider = "scripted"
    prompts: list[str] = []
    summary = "Stage settled."
    statement: str | None = None
    operations: dict[str, list[dict[str, Any]]] = {}

    def __init__(self, **_kwargs: Any) -> None:
        pass

    @classmethod
    def reset(cls) -> None:
        cls.prompts = []
        cls.summary = "Stage settled."
        cls.statement = None
        cls.operations = {
            "foundation": [{"op": "replace", "path": "/study/title", "value": "Versioned"}],
            "framing": [dict(V1_ONLY_OPERATION)],
            "closing": [{"op": "replace", "path": "/outcomes/datasets", "value": []}],
        }

    @classmethod
    def evaluation_prompts(cls) -> list[str]:
        return [prompt for prompt in cls.prompts if _is_evaluation(prompt)]

    @classmethod
    def draft_prompts(cls) -> list[str]:
        return [prompt for prompt in cls.prompts if _is_draft(prompt)]

    def generate(self, request: Any) -> Any:
        prompt = request.prompt
        type(self).prompts.append(prompt)
        if _is_evaluation(prompt):
            match = re.search(r"Pending researcher turn: (\d+)", prompt)
            turn = int(match.group(1)) if match else 1
            payload: dict[str, Any] = {
                "status": "ready_to_draft",
                "summary": type(self).summary,
                "evidence": [{"claim": "The researcher answered.", "source_turns": [turn]}],
                "decision_coverage": [],
                "ambiguities": [],
            }
        elif _is_draft(prompt):
            stage_match = re.search(r"## Stage: .*\(([a-z0-9-]+)\)", prompt)
            stage_id = stage_match.group(1) if stage_match else "foundation"
            base_match = re.search(r"Base specification version: (\d+)", prompt)
            base = int(base_match.group(1)) if base_match else 1
            operations = [dict(item) for item in type(self).operations.get(stage_id, [])]
            payload = {
                "stage_id": stage_id,
                "base_specification_version": base,
                "operations": operations,
                "evidence": [{"target": item["path"], "source_turns": [1]} for item in operations],
                "assumptions": (
                    [
                        {"target": item["path"], "statement": type(self).statement}
                        for item in operations
                    ]
                    if type(self).statement
                    else []
                ),
                "unresolved_questions": [],
                "affected_checklist_items": [],
            }
        else:
            payload = {}
        text = json.dumps(payload)
        return type(
            "Response",
            (),
            {"text": text, "provider": self.provider, "model": "scripted-model", "parsed": payload},
        )()


def _is_evaluation(prompt: str) -> bool:
    return "Evaluate the researcher's most recent answer" in prompt


def _is_draft(prompt: str) -> bool:
    return "Produce a field-level SpecificationPatch" in prompt


# --- workflow roots and services -------------------------------------------------


class Env:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "workflows"
        self.workspace = tmp_path / "workspace"
        self.root.mkdir()

    def install(self, held: str) -> None:
        """Make the workflow root hold ``v1`` alone, ``both`` versions, or ``v2`` alone."""
        package = self.root / WORKFLOW_ID
        if package.exists():
            shutil.rmtree(package)
        if held == "v1":
            shutil.copytree(FIXTURE / "versions" / "1", package)
        elif held == "both":
            shutil.copytree(FIXTURE, package)
        elif held == "v2":
            shutil.copytree(FIXTURE, package, ignore=shutil.ignore_patterns("versions"))
        else:  # pragma: no cover - test helper misuse
            raise AssertionError(held)

    def service(self) -> Any:
        from genesis.service import GenesisService

        return GenesisService(self.workspace)

    def store_path(self) -> Path:
        paths = list(self.workspace.rglob("elicitation-sessions.json"))
        assert len(paths) == 1, paths
        return paths[0]

    def stored_session(self, session_id: str) -> dict[str, Any]:
        return json.loads(self.store_path().read_text())["sessions"][session_id]

    def specification_bytes(self) -> dict[str, bytes]:
        """Every file of every specification directory in the workspace."""
        snapshot: dict[str, bytes] = {}
        for metadata in self.workspace.rglob("metadata.json"):
            directory = metadata.parent
            if not (directory / "study.yaml").is_file():
                continue
            for path in sorted(directory.rglob("*")):
                if path.is_file() and not path.name.endswith(".lock"):
                    snapshot[str(path.relative_to(self.workspace))] = path.read_bytes()
        assert snapshot, "no specification directory found"
        return snapshot

    def snapshot(self) -> tuple[bytes, dict[str, bytes]]:
        return self.store_path().read_bytes(), self.specification_bytes()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    environment = Env(tmp_path)
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(environment.root))
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", ScriptedProvider)
    ScriptedProvider.reset()
    return environment


def _start(service: Any, specification_id: str = "study") -> str:
    view = service.start_elicitation(
        {
            "specification_id": specification_id,
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    return str(view["session_id"])


def _v1_session(env: Env, *, then: str = "both") -> tuple[Any, str]:
    """A session started while version 1 was the only version, then the root changes."""
    env.install("v1")
    first = env.service()
    first.create_model_profile(PROFILE)
    session_id = _start(first)
    assert first.get_elicitation(session_id)["workflow_version"] == "1"
    env.install(then)
    return env.service(), session_id


def _v2_session(env: Env, specification_id: str = "study") -> tuple[Any, str]:
    env.install("both")
    service = env.service()
    service.create_model_profile(PROFILE)
    session_id = _start(service, specification_id)
    assert service.get_elicitation(session_id)["workflow_version"] == "2"
    return service, session_id


def _approve_stage(service: Any, session_id: str) -> dict[str, Any]:
    service.submit_elicitation_message(session_id, "The researcher's answer for this stage.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    return service.approve_elicitation_stage(session_id, approved_by="researcher")


def _v1_session_at_framing(env: Env) -> tuple[Any, str]:
    service, session_id = _v1_session(env)
    view = _approve_stage(service, session_id)
    assert view["current_stage"] == "framing"
    ScriptedProvider.prompts.clear()
    return service, session_id


def _v1_session_at_closing(env: Env) -> tuple[Any, str]:
    service, session_id = _v1_session_at_framing(env)
    view = _approve_stage(service, session_id)
    assert view["current_stage"] == "closing"
    ScriptedProvider.prompts.clear()
    return service, session_id


def _message(exc: BaseException) -> str:
    return str(exc.args[0]) if exc.args else str(exc)


def _registry(root: Path) -> Any:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    return WorkflowRegistry(root, checklist_ids=known_checklist_ids())


def _registry_root(tmp_path: Path) -> Path:
    root = tmp_path / "registry-root"
    shutil.copytree(FIXTURE, root / WORKFLOW_ID)
    return root


# --- Criterion 1: the registry holds every kept version ------------------------------


def test_registry_serves_a_definition_by_id_and_version(tmp_path: Path) -> None:
    registry = _registry(_registry_root(tmp_path))

    latest = registry.get(WORKFLOW_ID)
    assert latest.version == "2"
    assert latest.stage("framing").owned_paths == ("/theory/constructs",)

    kept = registry.get(WORKFLOW_ID, "1")
    assert kept.id == WORKFLOW_ID
    assert kept.version == "1"
    framing = kept.stage("framing")
    assert framing.owned_paths == ("/theory",)
    assert V1_FRAMING_QUESTION in framing.opening_question
    assert V1_FRAMING_INSTRUCTIONS in framing.instructions
    assert V1_TEMPLATE in framing.template_texts["theory"]
    assert kept.stage("closing").depends_on == ("framing",)
    assert "theory" in kept.invalidation

    top = registry.get(WORKFLOW_ID, "2")
    assert top.version == "2"
    assert V2_FRAMING_QUESTION in top.stage("framing").opening_question
    assert V2_TEMPLATE in top.stage("framing").template_texts["theory"]


@pytest.mark.parametrize(
    "schema", ["assistant-evaluation.schema.json", "specification-patch.schema.json"]
)
def test_a_kept_version_without_a_response_schema_is_refused(tmp_path: Path, schema: str) -> None:
    root = _registry_root(tmp_path)
    (root / WORKFLOW_ID / "versions" / "1" / "schemas" / schema).unlink()
    with pytest.raises(ValueError, match="WORKFLOW_INVALID"):
        _registry(root)


def test_a_kept_version_is_validated_like_the_top_level_package(tmp_path: Path) -> None:
    root = _registry_root(tmp_path)
    (root / WORKFLOW_ID / "versions" / "1" / "templates" / "theory.yaml").unlink()
    with pytest.raises(ValueError, match="missing template"):
        _registry(root)


# --- Criterion 2: a kept version must be what its directory says ---------------------


def test_a_kept_version_with_another_id_is_refused(tmp_path: Path) -> None:
    root = _registry_root(tmp_path)
    manifest = root / WORKFLOW_ID / "versions" / "1" / "workflow.yaml"
    manifest.write_text(manifest.read_text().replace("id: versioned-study", "id: other-study"))
    with pytest.raises(ValueError, match="WORKFLOW_INVALID"):
        _registry(root)


def test_a_kept_version_whose_version_is_not_its_directory_name_is_refused(
    tmp_path: Path,
) -> None:
    root = _registry_root(tmp_path)
    manifest = root / WORKFLOW_ID / "versions" / "1" / "workflow.yaml"
    manifest.write_text(manifest.read_text().replace('version: "1"', 'version: "1.5"'))
    with pytest.raises(ValueError, match="WORKFLOW_INVALID"):
        _registry(root)


def test_two_definitions_sharing_an_id_and_a_version_are_refused(tmp_path: Path) -> None:
    root = _registry_root(tmp_path)
    duplicate = root / WORKFLOW_ID / "versions" / "2"
    shutil.copytree(FIXTURE, duplicate, ignore=shutil.ignore_patterns("versions"))
    with pytest.raises(ValueError, match="WORKFLOW_INVALID"):
        _registry(root)


# --- Criterion 3: a version not held is refused by name ------------------------------


def test_a_version_not_held_is_refused_naming_the_workflow_and_versions(
    tmp_path: Path,
) -> None:
    registry = _registry(_registry_root(tmp_path))
    with pytest.raises(Exception) as caught:
        registry.get(WORKFLOW_ID, "9")
    message = _message(caught.value)
    assert message.startswith(CODE), message
    assert WORKFLOW_ID in message
    assert "9" in message
    held = message.split(WORKFLOW_ID, 1)[1]
    assert re.search(r"(?<![\w.])1(?![\w.])", held), message
    assert re.search(r"(?<![\w.])2(?![\w.])", held), message


# --- Criterion 4: listings show the latest version only ------------------------------


def test_listings_show_only_the_latest_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    root = _registry_root(tmp_path)
    listed = _registry(root).list()
    assert [(item.id, item.version) for item in listed] == [(WORKFLOW_ID, "2")]

    monkeypatch.setenv("GENESIS_WORKFLOWS", str(root))
    client = TestClient(create_app(tmp_path / "workspace"), base_url="http://127.0.0.1")
    response = client.get("/elicitation/workflows")
    assert response.status_code == 200
    body = response.json()
    items = body["items"] if isinstance(body, dict) and "items" in body else body
    assert [(item["id"], item["version"]) for item in items] == [(WORKFLOW_ID, "2")]
    single = client.get(f"/elicitation/workflows/{WORKFLOW_ID}")
    assert single.status_code == 200
    assert single.json()["version"] == "2"


# --- Criterion 5: a version-1 session is served version 1 end to end -----------------


def test_a_version_one_session_is_served_version_one_and_a_new_session_version_two(
    env: Env,
) -> None:
    service, session_id = _v1_session(env)
    view = _approve_stage(service, session_id)
    assert view["current_stage"] == "framing"
    assert V1_FRAMING_QUESTION in view["current_question"]
    assert V2_FRAMING_QUESTION not in view["current_question"]

    ScriptedProvider.prompts.clear()
    service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    service.draft_elicitation(session_id)
    (draft_request,) = ScriptedProvider.draft_prompts()
    assert V1_FRAMING_INSTRUCTIONS in draft_request
    assert V1_TEMPLATE in draft_request
    assert V2_FRAMING_INSTRUCTIONS not in draft_request
    assert V2_TEMPLATE not in draft_request

    preview = service.preview_elicitation_stage(session_id)
    assert preview["pending_preview"] is not None
    approved = service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert approved["stages"]["framing"]["status"] == "approved"
    assert approved["current_stage"] == "closing"
    assert approved["workflow_version"] == "1"

    fresh, fresh_id = service, _start(service, "fresh-study")
    assert fresh.get_elicitation(fresh_id)["workflow_version"] == "2"
    _approve_stage(fresh, fresh_id)
    fresh.submit_elicitation_message(fresh_id, "The theory family is exploratory.")
    with pytest.raises(ValueError, match="PATCH_PATH_FORBIDDEN"):
        fresh.draft_elicitation(fresh_id)


# --- Criterion 6: every action reads the session's own definition --------------------


def test_reading_the_session_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    view = service.get_elicitation(session_id)
    assert view["workflow_version"] == "1"
    assert view["clarification"]["max_turns"] == 3
    assert "theory.yaml" in view["editable_sections"]


def test_submitting_a_message_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    view = service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    (request,) = ScriptedProvider.evaluation_prompts()
    assert V1_FRAMING_INSTRUCTIONS in request
    assert V1_TEMPLATE in request
    assert V2_FRAMING_INSTRUCTIONS not in request
    assert V2_TEMPLATE not in request
    assert view["clarification"]["max_turns"] == 3


def test_drafting_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    view = service.draft_elicitation(session_id)
    (request,) = ScriptedProvider.draft_prompts()
    assert V1_FRAMING_INSTRUCTIONS in request
    assert V1_TEMPLATE in request
    assert V2_FRAMING_INSTRUCTIONS not in request
    assert V2_TEMPLATE not in request
    assert view["status"] == "awaiting_approval"
    stored = env.stored_session(session_id)
    assert [item["path"] for item in stored["pending_patch"]["operations"]] == [
        V1_ONLY_OPERATION["path"]
    ]


def test_previewing_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    service.draft_elicitation(session_id)
    view = service.preview_elicitation_stage(session_id)
    assert view["pending_preview"] is not None
    assert not view["pending_preview"].get("validation", {}).get("errors")


def test_editing_a_draft_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    view = service.edit_elicitation_draft(session_id, "theory.yaml", THEORY_EDIT)
    assert view["pending_preview"] is not None
    stored = env.stored_session(session_id)
    assert [item["path"] for item in stored["pending_patch"]["operations"]] == ["/theory"]


def test_revising_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    view = service.revise_elicitation_stage(session_id)
    assert view["stages"]["framing"]["review_mode"] is True
    assert view["clarification"]["max_turns"] == 3
    assert "theory.yaml" in view["editable_sections"]


def test_approving_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    view = service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert view["current_stage"] == "closing"
    assert V1_CLOSING_QUESTION in view["current_question"]
    assert V2_CLOSING_QUESTION not in view["current_question"]


def test_reopening_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_closing(env)
    view = service.reopen_elicitation_stage(session_id, "framing")
    assert view["current_stage"] == "framing"
    # Version 1's closing stage depends on framing; version 2's does not.
    assert [item["stage"] for item in view["invalidations"]] == ["closing"]
    assert view["stages"]["closing"]["status"] == "needs_review"
    assert "theory.yaml" in view["editable_sections"]


def test_starting_with_an_existing_session_id_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_framing(env)
    view = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
            "session_id": session_id,
        }
    )
    assert view["session_id"] == session_id
    assert view["workflow_version"] == "1"
    assert view["clarification"]["max_turns"] == 3
    assert "theory.yaml" in view["editable_sections"]


def test_upstream_projections_use_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_closing(env)
    service.submit_elicitation_message(session_id, "Record no datasets yet.")
    (request,) = ScriptedProvider.evaluation_prompts()
    projections = request.split("## Approved upstream projections", 1)[1]
    # Version 1's approved framing stage owns /theory, so its section is projected.
    assert "### theory" in projections.split("## Relevant checklist state", 1)[0]


def test_invalidating_dependants_on_approval_uses_its_version(env: Env) -> None:
    service, session_id = _v1_session_at_closing(env)
    service.reopen_elicitation_stage(session_id, "framing")
    service.edit_elicitation_draft(session_id, "theory.yaml", THEORY_EDIT)
    view = service.approve_elicitation_stage(session_id, approved_by="researcher")
    # Version 1 declares the rule ``theory -> outcomes``; version 2 declares none.
    reasons = [item["reason"] for item in view["invalidations"] if item["stage"] == "closing"]
    assert any("theory changed during framing revision" in reason for reason in reasons), view[
        "invalidations"
    ]


# --- Criterion 7: the response schemas are the session's version's -------------------


@pytest.mark.parametrize("version", ["1", "2"])
def test_requests_carry_the_schemas_of_the_session_version(env: Env, version: str) -> None:
    if version == "1":
        service, session_id = _v1_session(env)
    else:
        service, session_id = _v2_session(env)
    other = "2" if version == "1" else "1"
    service.submit_elicitation_message(session_id, "The study asks how groups form.")
    service.draft_elicitation(session_id)
    (evaluation,) = ScriptedProvider.evaluation_prompts()
    (draft,) = ScriptedProvider.draft_prompts()
    assert f"SCHEMA-MARK-EVAL-V{version}" in evaluation
    assert f"SCHEMA-MARK-EVAL-V{other}" not in evaluation
    assert f"SCHEMA-MARK-PATCH-V{version}" in draft
    assert f"SCHEMA-MARK-PATCH-V{other}" not in draft


@pytest.mark.parametrize(
    ("version", "marker", "accepted"),
    [
        ("1", "V1-ONLY", True),
        ("1", "V2-ONLY", False),
        ("2", "V2-ONLY", True),
        ("2", "V1-ONLY", False),
    ],
)
def test_an_evaluation_is_validated_against_the_session_version_schema(
    env: Env, version: str, marker: str, accepted: bool
) -> None:
    if version == "1":
        service, session_id = _v1_session(env)
    else:
        service, session_id = _v2_session(env)
    ScriptedProvider.summary = f"{marker} the stage is settled."
    if accepted:
        view = service.submit_elicitation_message(session_id, "The study asks how groups form.")
        assert view["status"] == "awaiting_approval"
    else:
        before = env.store_path().read_bytes()
        with pytest.raises(ValueError, match="ASSISTANT_OUTPUT_INVALID"):
            service.submit_elicitation_message(session_id, "The study asks how groups form.")
        stored = json.loads(env.store_path().read_text())["sessions"][session_id]
        assert stored["turns"] == json.loads(before)["sessions"][session_id]["turns"]


@pytest.mark.parametrize(
    ("version", "marker", "accepted"),
    [
        ("1", "V1-ONLY", True),
        ("1", "V2-ONLY", False),
        ("2", "V2-ONLY", True),
        ("2", "V1-ONLY", False),
    ],
)
def test_a_draft_is_validated_against_the_session_version_schema(
    env: Env, version: str, marker: str, accepted: bool
) -> None:
    if version == "1":
        service, session_id = _v1_session(env)
    else:
        service, session_id = _v2_session(env)
    service.submit_elicitation_message(session_id, "The study asks how groups form.")
    ScriptedProvider.statement = f"{marker} the title follows the researcher's answer."
    if accepted:
        view = service.draft_elicitation(session_id)
        assert view["stages"]["foundation"]["status"] == "awaiting_approval"
        assert env.stored_session(session_id)["pending_patch"] is not None
    else:
        with pytest.raises(ValueError, match="ASSISTANT_OUTPUT_INVALID"):
            service.draft_elicitation(session_id)
        assert env.stored_session(session_id)["pending_patch"] is None


# --- Criterion 8: a version not held is refused before anything is written -----------


def _gone_version_session(env: Env) -> tuple[Any, str]:
    """A version-1 session awaiting approval at framing, then version 1 is removed.

    The framing answer has been evaluated (the stage is draft-ready and not yet in
    review mode), so drafting, editing and revising would each go ahead and write.
    """
    env.install("v1")
    first = env.service()
    first.create_model_profile(PROFILE)
    session_id = _start(first)
    _approve_stage(first, session_id)
    first.submit_elicitation_message(session_id, "The theory family is exploratory.")
    stored = env.stored_session(session_id)
    assert stored["status"] == "awaiting_approval"
    assert stored["stages"]["framing"]["review_mode"] is False
    env.install("v2")
    ScriptedProvider.prompts.clear()
    return env.service(), session_id


ACTIONS: dict[str, Callable[[Any, str], Any]] = {
    "get": lambda service, sid: service.get_elicitation(sid),
    "submit-message": lambda service, sid: service.submit_elicitation_message(
        sid, "Another answer."
    ),
    "draft": lambda service, sid: service.draft_elicitation(sid),
    "preview": lambda service, sid: service.preview_elicitation_stage(sid),
    "edit-draft": lambda service, sid: service.edit_elicitation_draft(
        sid, "theory.yaml", THEORY_EDIT
    ),
    "revise": lambda service, sid: service.revise_elicitation_stage(sid),
    "approve": lambda service, sid: service.approve_elicitation_stage(
        sid, approved_by="researcher"
    ),
    "reopen": lambda service, sid: service.reopen_elicitation_stage(sid, "foundation"),
    "start-existing-id": lambda service, sid: service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
            "session_id": sid,
        }
    ),
}


@pytest.mark.parametrize("action", list(ACTIONS))
def test_every_action_refuses_a_session_whose_version_is_not_held(env: Env, action: str) -> None:
    service, session_id = _gone_version_session(env)
    before = env.snapshot()
    with pytest.raises(Exception) as caught:
        ACTIONS[action](service, session_id)
    assert CODE in _message(caught.value), _message(caught.value)
    assert env.snapshot() == before
    assert ScriptedProvider.prompts == []
    assert env.stored_session(session_id)["stages"]["framing"]["review_mode"] is False


def test_the_reproduction_on_the_bundled_workflow_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Rationale's reproduction: a three-layer-study session stored as version 0.9."""
    from genesis.service import GenesisService

    monkeypatch.setenv("GENESIS_WORKFLOWS", str(REPO_WORKFLOWS))
    workspace = tmp_path / "workspace"
    service = GenesisService(workspace)
    service.create_model_profile(PROFILE)
    session_id = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )["session_id"]
    (store,) = list(workspace.rglob("elicitation-sessions.json"))
    saved = json.loads(store.read_text())
    saved["sessions"][session_id]["workflow_version"] = "0.9"
    store.write_text(json.dumps(saved))

    reopened = GenesisService(workspace)
    before = store.read_bytes()
    with pytest.raises(Exception) as caught:
        reopened.get_elicitation(session_id)
    message = _message(caught.value)
    assert CODE in message, message
    assert "0.9" in message
    with pytest.raises(Exception) as caught:
        reopened.submit_elicitation_message(session_id, "An answer.")
    assert CODE in _message(caught.value)
    assert store.read_bytes() == before


# --- Criterion 9: a cached retry is refused once the version is gone -----------------


def _cached_revise(env: Env) -> tuple[Any, str, list[int], Callable[[Any], dict[str, Any]]]:
    service, session_id = _v1_session_at_framing(env)
    service.submit_elicitation_message(session_id, "The theory family is exploratory.")
    calls: list[int] = []

    def send(target: Any) -> dict[str, Any]:
        def mutation() -> dict[str, Any]:
            calls.append(1)
            return target.revise_elicitation_stage(session_id)

        return target.execute_elicitation_mutation(
            session_id,
            operation="revise",
            payload={},
            expected_version=None,
            idempotency_key="retry-key-175",
            mutation=mutation,
        )

    first = send(service)
    assert calls == [1]
    assert first["workflow_version"] == "1"
    return first, session_id, calls, send


def test_a_cached_retry_returns_the_cached_result_while_the_version_is_held(
    env: Env,
) -> None:
    first, _session_id, calls, send = _cached_revise(env)
    again = send(env.service())
    assert again == first
    assert calls == [1]


def test_a_cached_retry_is_refused_once_the_version_is_gone(env: Env) -> None:
    _first, _session_id, calls, send = _cached_revise(env)
    env.install("v2")
    service = env.service()
    before = env.store_path().read_bytes()
    with pytest.raises(Exception) as caught:
        send(service)
    assert CODE in _message(caught.value), _message(caught.value)
    assert calls == [1]
    assert env.store_path().read_bytes() == before


# --- Criterion 10: start_elicitation with an existing session id ---------------------


def test_starting_with_the_id_of_a_held_older_session_returns_it_unchanged(env: Env) -> None:
    service, session_id = _v1_session(env)
    before = env.store_path().read_bytes()
    view = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
            "session_id": session_id,
        }
    )
    assert view["session_id"] == session_id
    assert view["workflow_version"] == "1"
    assert view["current_stage"] == "foundation"
    assert env.store_path().read_bytes() == before


def test_starting_with_the_id_of_a_session_whose_version_is_gone_is_refused(env: Env) -> None:
    service, session_id = _v1_session(env, then="v2")
    before = env.snapshot()
    with pytest.raises(Exception) as caught:
        service.start_elicitation(
            {
                "specification_id": "study",
                "workflow_id": WORKFLOW_ID,
                "model_profile_id": "assistant",
                "researcher_id": "researcher",
                "session_id": session_id,
            }
        )
    assert CODE in _message(caught.value), _message(caught.value)
    assert env.snapshot() == before


# --- Criterion 11: cancel and the session list read no definition --------------------


def test_cancel_removes_a_session_whose_version_is_gone(env: Env) -> None:
    service, session_id = _v1_session(env, then="v2")
    result = service.cancel_elicitation(session_id)
    assert result == {"session_id": session_id, "status": "cancelled"}
    saved = json.loads(env.store_path().read_text())
    assert session_id not in saved["sessions"]


def test_the_session_list_shows_a_session_whose_version_is_gone(env: Env) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    _service, session_id = _v1_session(env, then="v2")
    client = TestClient(create_app(env.workspace), base_url="http://127.0.0.1")
    response = client.get("/elicitation/sessions")
    assert response.status_code == 200
    items = {item["session_id"]: item for item in response.json()["items"]}
    assert session_id in items
    item = items[session_id]
    assert item["specification_id"] == "study"
    assert item["current_stage"] == "foundation"
    assert item["status"] == "awaiting_answer"
    assert item["updated_at"]


# --- Criterion 12: no action changes the recorded version ----------------------------


def test_a_version_one_session_keeps_its_version_from_start_to_final_approval(
    env: Env,
) -> None:
    service, session_id = _v1_session(env)

    def recorded() -> None:
        assert env.stored_session(session_id)["workflow_version"] == "1"
        assert service.get_elicitation(session_id)["workflow_version"] == "1"

    recorded()
    for stage_id in ("foundation", "framing", "closing"):
        service.submit_elicitation_message(session_id, f"The answer for {stage_id}.")
        recorded()
        service.revise_elicitation_stage(session_id)
        recorded()
        service.draft_elicitation(session_id)
        recorded()
        service.preview_elicitation_stage(session_id)
        recorded()
        view = service.approve_elicitation_stage(session_id, approved_by="researcher")
        recorded()
        assert view["stages"][stage_id]["status"] == "approved"
    assert service.get_elicitation(session_id)["status"] == "completed"


# --- Criterion 14: the documentation says how a version is kept ----------------------


@pytest.mark.parametrize("document", ["README.md", "docs/GENESIS_Architecture.md"])
def test_the_documentation_says_how_an_earlier_version_is_kept(document: str) -> None:
    path = Path(__file__).resolve().parents[1] / document
    if not path.is_file():
        pytest.skip(f"{document} is not in this checkout")
    text = path.read_text()
    assert "versions/<version>/" in text
