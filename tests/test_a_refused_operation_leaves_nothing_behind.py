"""An operation that is refused must leave the workspace as it found it.

Found by the 2026-11-20 workflow review, each reproduced before these tests were
written:

* a refused approval left the specification marked approved, because the status
  was written before the registry refused the content hash;
* a stage patch that added or edited one prompt deleted every prompt file it did
  not list;
* after an earlier stage was reopened, a stage that had never been approved
  could be approved with no draft at all;
* once the specification changed outside a session, every later draft, preview
  and approval in that session was refused the same way, and only cancelling
  got out;
* a failed operation kept its name: a refused package import left its directory,
  a refused compile left its build path, and a replay that failed was handed
  back as the answer to the retry;
* recording a package version or a build failed at once with ``database is
  locked`` while another connection was writing, instead of waiting;
* ``tools/rename_run.py`` renamed a state key that happened to be spelled like
  the run id.

A refused ``import_run`` was also reported to leave its build directory. It does
not on this tree, so it has no test here.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml

import tools.rename_run as rename_run
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests import test_elicitation_approval as stages
from tests.test_dataset_export import STUDY
from tests.test_replay_execution import FakeProvider, _source_run

START = {
    "specification_id": "stage-study",
    "workflow_id": "three-layer-study",
    "model_profile_id": "assistant",
    "researcher_id": "researcher",
}


def _draft(tmp_path: Path) -> tuple[GenesisService, dict[str, Any]]:
    service = GenesisService(tmp_path)
    return service, service.create_specification(STUDY)


def _approved(tmp_path: Path) -> GenesisService:
    service, draft = _draft(tmp_path)
    service.approve_specification("tables", draft["version"], "researcher")
    return service


def _session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **specification: Any
) -> tuple[GenesisService, str]:
    """An elicitation session over a new draft, answered by the scripted assistant."""
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", stages.StageScriptedProvider)
    service = GenesisService(tmp_path / "workspace")
    service.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    service.create_specification(
        {"id": "stage-study", "title": "Start", "description": "draft", **specification}
    )
    return service, service.start_elicitation(START)["session_id"]


def _answer_and_approve(service: GenesisService, session_id: str, count: int = 1) -> None:
    for _ in range(count):
        stages._answer(service, session_id)
        stages._draft_and_approve(service, session_id)


# -- 1. a refused approval ----------------------------------------------------


def test_a_refused_approval_leaves_the_specification_a_draft(tmp_path: Path) -> None:
    service, draft = _draft(tmp_path)
    try:
        directory = service._specification_dir("tables")
        study = directory / "study.yaml"
        study.write_text(study.read_text().replace("title: tables", "title: edited on disk"))
        stored = (directory / "metadata.json").read_text()
        before = service.get_specification("tables")
        with pytest.raises(ValueError, match="APPROVAL_HASH_MISMATCH"):
            service.approve_specification("tables", draft["version"], "researcher")
        assert service.get_specification("tables")["status"] == "draft"
        assert service.get_specification("tables") == before
        assert (directory / "metadata.json").read_text() == stored
        with pytest.raises(ValueError, match="SPECIFICATION_NOT_APPROVED"):
            service.compile_study(None, "builds/t", specification_id="tables")
    finally:
        service.close()


# -- 2. a patch that touches one prompt ---------------------------------------


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "add", "path": "/prompts/new-c", "value": "Prompt C {context}"},
        {"op": "replace", "path": "/prompts/old-a", "value": "Prompt A, edited {context}"},
    ],
    ids=["adding-one", "editing-one"],
)
def test_a_patch_that_touches_one_prompt_leaves_the_others_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: dict[str, str]
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGE_PATCHES",
        {**stages.STAGE_PATCHES, "openness": [*stages.STAGE_PATCHES["openness"], operation]},
    )
    service, session_id = _session(
        tmp_path,
        monkeypatch,
        prompts={"old-a": "Prompt A {context}", "old-b": "Prompt B {context}"},
    )
    try:
        prompts = service._specification_dir("stage-study") / "prompts"
        _answer_and_approve(service, session_id)
        assert (prompts / "old-b.txt").read_text() == "Prompt B {context}"
        _answer_and_approve(service, session_id)
        expected = {"old-a": "Prompt A {context}", "old-b": "Prompt B {context}"}
        expected[operation["path"].rsplit("/", 1)[1]] = operation["value"]
        assert {path.stem: path.read_text() for path in prompts.glob("*.txt")} == expected
    finally:
        service.close()


# -- 3. a stage that was never approved ---------------------------------------


def _reopen_openness_and_approve_it_again(service: GenesisService, session_id: str) -> None:
    service.reopen_elicitation_stage(session_id, "openness")
    _answer_and_approve(service, session_id)
    assert service.get_elicitation(session_id)["current_stage"] == "theory"


def test_a_stage_approved_before_an_earlier_one_was_reopened_is_approved_again_as_it_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: the no-draft approval exists for a stage that had one."""
    service, session_id = _session(tmp_path, monkeypatch)
    try:
        _answer_and_approve(service, session_id, count=3)
        _reopen_openness_and_approve_it_again(service, session_id)
        approved = service.approve_elicitation_stage(session_id, approved_by="researcher")
        assert approved["stages"]["theory"]["status"] == "approved"
    finally:
        service.close()


def test_a_stage_never_approved_is_not_approved_without_a_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, session_id = _session(tmp_path, monkeypatch)
    try:
        _answer_and_approve(service, session_id, count=2)
        stages._answer(service, session_id)
        # Theory is answered but never drafted: the reopen leaves no pending
        # draft to keep, so approving it would be approving with no draft.
        _reopen_openness_and_approve_it_again(service, session_id)
        with pytest.raises(ValueError, match="STAGE_INCOMPLETE"):
            service.approve_elicitation_stage(session_id, approved_by="researcher")
        approvals = service.get_specification("stage-study")["elicitation_approvals"]
        assert "theory" not in {approval["stage"] for approval in approvals}
    finally:
        service.close()


# -- 4. the specification changes outside the session -------------------------


def test_a_session_goes_on_after_the_specification_changes_outside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Either the approval rebases, or a fresh draft and preview does.

    Which is a design choice; a session whose only exit is cancel is not.
    """
    service, session_id = _session(tmp_path, monkeypatch)
    try:
        stages._answer(service, session_id)
        service.draft_elicitation(session_id)
        service.preview_elicitation_stage(session_id)
        current = service.get_specification("stage-study")
        service.update_specification(
            "stage-study", {"description": "edited in the form tab"}, current["version"]
        )
        try:
            service.approve_elicitation_stage(session_id, approved_by="researcher")
        except ValueError as refused:
            assert "PATCH_BASE_STALE" in str(refused)
            # What the refusal tells the researcher to do, and one step more.
            service.draft_elicitation(session_id)
            service.preview_elicitation_stage(session_id)
            service.approve_elicitation_stage(session_id, approved_by="researcher")
        session = service.get_elicitation(session_id)
        assert session["stages"]["study-foundation"]["status"] == "approved"
        assert service.get_specification("stage-study")["title"] == "Stage-approval study"
    finally:
        service.close()


# -- 5. a failed operation keeps its name --------------------------------------


def test_a_refused_package_import_can_be_retried_under_the_same_id(tmp_path: Path) -> None:
    service, _draft_record = _draft(tmp_path)
    try:
        package = service.workspace / "incoming"
        shutil.copytree(service._specification_dir("tables"), package)
        (package / "schemas").mkdir(exist_ok=True)
        (package / "schemas" / "bad.json").write_text("{ not json: [")
        with pytest.raises((ValueError, yaml.YAMLError)):
            service.import_package("incoming", "copy")
        assert not service._specification_dir("copy").exists()
        (package / "schemas" / "bad.json").write_text("{}")
        assert service.import_package("incoming", "copy")["status"] == "draft"
        assert service.get_specification("copy")["version"] == 1
    finally:
        service.close()


def _build_directories(service: GenesisService) -> set[str]:
    return {str(path) for path in (service.workspace / "builds").iterdir() if path.is_dir()}


def _recorded_builds(service: GenesisService) -> set[str]:
    return {str(build["path"]) for build in service.persistence.list_study_builds("tables")}


def test_a_compile_whose_build_is_not_recorded_can_be_retried_at_the_same_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _approved(tmp_path)
    try:
        record = service.persistence.record_study_build

        def locked(_payload: dict[str, Any]) -> dict[str, Any]:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(service.persistence, "record_study_build", locked)
        with pytest.raises(sqlite3.OperationalError):
            service.compile_study(None, "builds/t", specification_id="tables")
        assert not (service.workspace / "builds" / "t").exists()
        monkeypatch.setattr(service.persistence, "record_study_build", record)
        service.compile_study(None, "builds/t", specification_id="tables")
        assert _build_directories(service) == _recorded_builds(service)
    finally:
        service.close()


def test_a_second_compile_of_the_same_package_leaves_no_build_nothing_recorded(
    tmp_path: Path,
) -> None:
    """Whether the second path is refused or recorded, it is not left unlisted."""
    service = _approved(tmp_path)
    try:
        service.compile_study(None, "builds/a", specification_id="tables")
        try:
            service.compile_study(None, "builds/b", specification_id="tables")
        except ValueError as refused:
            assert "ALREADY_EXISTS" in str(refused)
        assert _build_directories(service) == _recorded_builds(service)
    finally:
        service.close()


class _ProviderDown:
    provider = "openai-compatible"

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, _request: Any) -> Any:
        raise RuntimeError("provider down")


def _replay(service: GenesisService) -> dict[str, Any]:
    preview = service.replay_preview("source-1", mode=ReplayMode.PARTIAL, boundary="compose")
    return service.replay_run(
        "source-1",
        mode=ReplayMode.PARTIAL,
        boundary="compose",
        preview_token=preview["preview_token"],
    )


def test_a_replay_that_failed_is_run_again_when_it_is_asked_for_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The retry must execute. Whether the failed child stays listed is a design choice."""
    service = _source_run(tmp_path, monkeypatch)
    try:
        monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _ProviderDown)
        with pytest.raises(RuntimeError, match="provider down"):
            _replay(service)
        monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", FakeProvider)
        retried = _replay(service)
        assert service.get_run(retried["run_id"])["status"] == "completed"
        produced = {artifact["payload"]["process_id"] for artifact in retried["artifacts"]}
        assert produced == {"compose", "embellish", "finalize"}
    finally:
        service.close()


# -- 6. another connection is writing ------------------------------------------


@contextmanager
def _another_connection_writing(service: GenesisService, seconds: float = 0.3) -> Iterator[None]:
    """Hold the database's write lock from a second connection, then commit."""
    database = service.workspace / ".genesis" / "genesis.db"
    holding = threading.Event()

    def hold() -> None:
        other = sqlite3.connect(database, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("CREATE TABLE IF NOT EXISTS another_writer(x)")
            other.execute("INSERT INTO another_writer VALUES (1)")
            holding.set()
            time.sleep(seconds)
            other.execute("COMMIT")
        finally:
            holding.set()
            other.close()

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert holding.wait(5)
        yield
    finally:
        thread.join()


def test_an_approval_waits_for_another_writer_instead_of_failing(tmp_path: Path) -> None:
    service, draft = _draft(tmp_path)
    try:
        with _another_connection_writing(service):
            approved = service.approve_specification("tables", draft["version"], "researcher")
        assert approved["status"] == "approved"
    finally:
        service.close()


def test_a_compile_waits_for_another_writer_instead_of_failing(tmp_path: Path) -> None:
    service = _approved(tmp_path)
    try:
        with _another_connection_writing(service):
            service.compile_study(None, "builds/t", specification_id="tables")
        assert _recorded_builds(service) == {str(service.workspace / "builds" / "t")}
    finally:
        service.close()


# -- 7. renaming a run ----------------------------------------------------------

COUNTING = {
    **STUDY,
    "processes": [
        {
            **STUDY["processes"][0],
            "state_effects": [{"field": "count", "op": "set"}],
            "executor": {
                "mode": "state-transition",
                "parameters": {
                    "operations": [{"op": "set", "state": "count", "value": 5}],
                    "reads_condition": ["condition.factors.policy"],
                },
            },
        }
    ],
    "domain": {"states": [{"id": "count", "initial": 1, "value_type": "integer"}]},
    "outcomes": [{"id": "n", "source": "rounds", "aggregation": {"op": "count", "field": "count"}}],
}


def test_renaming_a_run_leaves_a_state_key_spelled_like_its_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    service = GenesisService(tmp_path)
    try:
        draft = service.create_specification(COUNTING)
        service.approve_specification("tables", draft["version"], "researcher")
        build = service.compile_study(None, "builds/t", specification_id="tables")["path"]
        service.create_run({"id": "count", "study_id": "tables", "build": build})
        assert service.execute_run("count")["status"] == "completed"
        written = [event["state_delta"] for event in service.persistence.iter_events("count")]
        assert written[0] == {"count": 5}
    finally:
        service.close()
    monkeypatch.setattr(rename_run, "WORKSPACE", tmp_path)
    monkeypatch.setattr(rename_run, "DB", tmp_path / ".genesis" / "genesis.db")
    monkeypatch.setattr(sys, "argv", ["rename_run.py", "--run", "count", "--new-id", "pilot"])
    assert rename_run.main() == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == "pilot"
    service = GenesisService(tmp_path)
    try:
        renamed = list(service.persistence.iter_events("pilot"))
        assert [event["event_id"] for event in renamed] == [
            f"pilot-tick-{phase}-attempt-1" for phase in (1, 2, 3)
        ]
        assert {event["run_id"] for event in renamed} == {"pilot"}
        assert [event["state_delta"] for event in renamed] == written
    finally:
        service.close()
