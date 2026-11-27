"""The smaller gaps the 2026-11-21 review of 4622d76 found, each verified by a probe.

* a run that reached its event cap on its last event reported the cap after a
  pause and resume, where the straight run reported none;
* factor levels whose condition ids collide compiled, and failed at the run;
* a shared stream named by an executor, as the runtime matches it, was refused;
* a trigger naming an ``event`` with no ``type`` ran every round, and
  ``{context.events...}`` passed under a policy that never delivers events;
* a failed import removed a directory another import had created;
* a failed COMMIT left the connection inside a transaction, so later writes
  were never committed;
* renaming a run renamed a process spelled like it inside an id;
* a prompt id too long for a file name crashed instead of being refused;
* a key holding a non-ASCII or blank character was stored and sent.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest

import tools.rename_run as rename_run
from genesis.compiler import StudyCompiler
from genesis.elicitation import write_candidate_prompts
from genesis.persistence import PersistenceCoordinator
from genesis.service import GenesisService
from tests.test_compiler_refuses_declarations_nothing_reads import (
    _package,
    _refused_with,
    _with_generative,
)
from tests.test_dataset_export import STUDY
from tests.test_endpoint_binding import _profile
from tests.test_interrupted_run_equals_straight_run import NONE, _controller, _Executor


def test_a_run_that_ends_on_its_cap_reports_the_same_after_a_resume(tmp_path: Path) -> None:
    processes = [{"id": "tick", "repeat": True, **NONE}]
    straight = _controller(processes, {"tick": _Executor()}, {"x": int}, {"x": 0})
    straight.run("r", phase_limit=3, max_events=3)
    db = PersistenceCoordinator(tmp_path / "p.db", tmp_path / "objects")
    try:

        def status() -> str:
            return "paused" if len(db.list_events("r")) >= 3 else "running"

        _controller(
            processes, {"tick": _Executor()}, {"x": int}, {"x": 0}, db=db, status=status
        ).run("r", phase_limit=3, max_events=3)
        resumed = _controller(processes, {"tick": _Executor()}, {"x": int}, {"x": 0}, db=db)
        resumed.run("r", phase_limit=3, max_events=3)
        assert (resumed.status, resumed.budget_exhausted) == (
            straight.status,
            straight.budget_exhausted,
        )
    finally:
        db.close()


def test_factor_levels_that_share_a_condition_id_are_refused_at_compile(tmp_path: Path) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["protocol"]["factors"] = [{"id": "f", "levels": [1, "1"]}]

    _refused_with(tmp_path, "CONDITION_ID_COLLISION", mutate)


def test_a_shared_stream_named_by_an_executor_compiles(tmp_path: Path) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["openness"]["processes"][0]["executor"] = {"parameters": {"random_stream": "noise"}}
        spec["protocol"]["matching"] = {"enabled": True, "shared_streams": ["noise"]}

    StudyCompiler(_package(tmp_path, mutate)).compile(tmp_path / "build")


def test_a_trigger_naming_an_event_without_the_event_type_is_refused(tmp_path: Path) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["openness"]["processes"][1]["trigger"] = {"event": "something"}

    _refused_with(tmp_path, "TRIGGER_EVENT_IGNORED", mutate)


def test_a_placeholder_for_events_the_policy_does_not_deliver_is_refused(tmp_path: Path) -> None:
    _refused_with(
        tmp_path,
        "PROMPT_CONTEXT_PATH_UNKNOWN",
        _with_generative,
        {
            "prompts/write-post.txt": "see {context.events.posted} and {context.board}",
            "schemas/post-schema.yaml": "type: object\n",
        },
    )


def test_a_failed_import_does_not_remove_a_directory_another_import_created(
    tmp_path: Path,
) -> None:
    """The other import finishes between this one's check and its first write."""
    service = GenesisService(tmp_path)
    try:
        service.create_specification(STUDY)
        incoming = service.workspace / "incoming"
        shutil.copytree(service._specification_dir("tables"), incoming)
        (incoming / "schemas").mkdir(exist_ok=True)
        (incoming / "schemas" / "x.json").write_text("{}")
        real = service._specification_dir
        raced = False

        class Racy(type(Path())):  # type: ignore[misc]
            def exists(self, **kwargs: Any) -> bool:
                nonlocal raced
                if raced or self.name != "copy":
                    return bool(super().exists(**kwargs))
                raced = True
                before = bool(super().exists(**kwargs))
                service.import_package("incoming", "copy")
                return before

        service._specification_dir = lambda sid: Racy(real(sid))  # type: ignore[method-assign]
        with pytest.raises((ValueError, OSError)):
            service.import_package("incoming", "copy")
        assert raced
        assert (real("copy") / "protocol.yaml").is_file()
    finally:
        service.close()


def test_a_commit_that_fails_does_not_leave_a_transaction_open(tmp_path: Path) -> None:
    db = PersistenceCoordinator(tmp_path / "p.db", tmp_path / "objects")
    real = db.connection

    class FailingCommit:
        def execute(self, sql: str, *args: Any) -> Any:
            if sql == "COMMIT":
                raise sqlite3.OperationalError("disk I/O error")
            return real.execute(sql, *args)

        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

    try:
        db.connection = FailingCommit()  # type: ignore[assignment]
        with pytest.raises(sqlite3.OperationalError, match="disk"), db._write_unit("probe"):
            pass
        db.connection = real
        assert not real.in_transaction
    finally:
        db.connection = real
        db.close()


def test_renaming_a_run_leaves_a_process_spelled_like_it_inside_an_id() -> None:
    event = {
        "run_id": "tick",
        "event_id": "tick-tick-a1-0-attempt-1",
        "invocation_id": "tick-tick-a1-0",
        "parent_events": ["tick-tick-a1-0-attempt-1"],
    }
    assert rename_run.rekey_ids(event, "tick", "pilot") == {
        "run_id": "pilot",
        "event_id": "pilot-tick-a1-0-attempt-1",
        "invocation_id": "pilot-tick-a1-0",
        "parent_events": ["pilot-tick-a1-0-attempt-1"],
    }


def test_a_prompt_id_too_long_for_a_file_name_is_refused(tmp_path: Path) -> None:
    try:
        errors = write_candidate_prompts(tmp_path / "prompts", {"a" * 300: "Use {context}"})
    except ValueError as refused:
        assert "PROMPT_ID" in str(refused)
    else:
        assert errors


@pytest.mark.parametrize(
    "character", ["\x85", "\xa0", " ", "​", " "], ids=["c1", "nbsp", "ls", "zwsp", "space"]
)
def test_a_key_that_is_not_printable_ascii_is_refused(tmp_path: Path, character: str) -> None:
    service = GenesisService(tmp_path)
    try:
        profile = {**_profile("p", "https://api.example/v1"), "api_key": f"sk-FAKE{character}key"}
        with pytest.raises(ValueError) as raised:  # noqa: PT011 - the code is the service's
            service.create_model_profile(profile)
        assert "sk-FAKE" not in str(raised.value)
    finally:
        service.close()
