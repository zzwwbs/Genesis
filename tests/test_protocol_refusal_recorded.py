"""A protocol cell refused before it starts is marked failed, with why.

Issue #86 (pilot finding 6, second bullet; planned slice
``protocol-refusal-recorded``): a protocol cell that ``execute_run`` refused in
preflight was listed under the protocol's ``failures`` but stayed ``created``
with no record of why, so ``GET /runs/{id}`` showed a run that looked as if it
had never been dispatched. Such a cell is now moved to ``failed`` and a new
execution segment carries ``failed_by`` of kind ``refused``, written by one
``fail_run`` call. ``RUN_ALREADY_EXECUTING``, ``OPERATIONS_BLOCKED`` and a cell
that was not ``created`` when dispatched leave the cell as it was, and a single
``execute_run`` refusal is unchanged.

The refusal is the ``RUN_CODE_UNPINNED`` arrangement of
``tests/test_engine_gaps.py``: a study whose code module is importable when the
study is compiled, and whose source file is then deleted. Process workers are
driven as ``tests/test_manifest_replication.py`` drives them, and the API
through the FastAPI test client. Nothing leaves the machine.
"""

from __future__ import annotations

import copy
import json
import sys
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService

TEMPLATE = "experiment"
REASON_NULLS = ("process_id", "actors", "phase", "invocation_id", "attempt", "event_id")


# -- arrangement ---------------------------------------------------------------


@pytest.fixture
def study_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Path]]:
    """A study-code module on ``sys.path`` whose source a test can delete."""
    directory = tmp_path / "code"
    directory.mkdir()
    name = f"prr_study_code_{abs(hash(tmp_path)) % 10**8}"
    path = directory / f"{name}.py"
    path.write_text("def tick(invocation):\n    return {'counter': 1}\n")
    monkeypatch.syspath_prepend(str(directory))
    yield name, path
    sys.modules.pop(name, None)


def _code_service(workspace: Path, module: str) -> GenesisService:
    """A compiled code study with a template run; the module is still present."""
    from tests.test_engine_gaps import _code_package

    workspace.mkdir(parents=True, exist_ok=True)
    service = GenesisService(workspace)
    build = service.compile_study(_code_package(workspace, module), "builds/code")["path"]
    service.create_run({"id": TEMPLATE, "study_id": "code-study", "build": build})
    return service


def _unpinned(tmp_path: Path, study_module: tuple[str, Path]) -> GenesisService:
    """The code study with its module's source deleted: every cell is refused."""
    module, path = study_module
    service = _code_service(tmp_path / "ws", module)
    path.unlink()
    sys.modules.pop(module, None)
    return service


def _executions(service: GenesisService, run_id: str) -> list[dict[str, Any]]:
    return [dict(item) for item in service.get_run(run_id).get("executions") or []]


def _no_failed_by(run: dict[str, Any]) -> None:
    for segment in run.get("executions") or []:
        assert "failed_by" not in segment, segment


def _assert_iso(value: Any) -> None:
    assert isinstance(value, str) and value, value
    datetime.fromisoformat(value)


def _assert_refused_record(run: dict[str, Any], prefix: str = "RUN_CODE_UNPINNED") -> None:
    """Criterion 1's record: failed, one segment, ``failed_by`` of kind refused."""
    assert run["status"] == "failed", run
    executions = run.get("executions") or []
    assert len(executions) == 1, executions
    segment = executions[0]
    assert "started_at" in segment, segment
    reason = segment.get("failed_by")
    assert isinstance(reason, dict), segment
    assert reason["kind"] == "refused", reason
    for key in REASON_NULLS:
        assert key in reason and reason[key] is None, (key, reason)
    error = reason["error"]
    assert isinstance(error, str) and error.startswith(prefix), error
    assert len(error) <= 300, error
    _assert_iso(reason.get("at"))


def _assert_refused_cells(service: GenesisService, result: dict[str, Any]) -> None:
    assert result["status"] == "partial", result
    assert len(result["runs"]) == 2, result
    assert set(result["failures"]) == set(result["runs"]), result
    assert sorted(result["failed_runs"]) == sorted(result["runs"]), result
    for cell in result["runs"]:
        assert result["failures"][cell].startswith("ValueError: RUN_CODE_UNPINNED"), result
        _assert_refused_record(service.get_run(cell))
        assert list(service.trace_run(cell, evidence=False)) == []


def _log(workspace: Path) -> list[dict[str, Any]]:
    path = workspace / ".genesis" / "logs" / "genesis.log"
    return [json.loads(line) for line in path.read_text().splitlines()]


def _refused_events(workspace: Path, run_id: str) -> list[dict[str, Any]]:
    return [
        record
        for record in _log(workspace)
        if record.get("event") == "run_refused" and record.get("run_id") == run_id
    ]


# -- criteria 1 to 3: each dispatch path --------------------------------------


def test_serial_protocol_marks_each_refused_cell_failed(
    tmp_path: Path, study_module: tuple[str, Path]
) -> None:
    service = _unpinned(tmp_path, study_module)
    try:
        result = service.execute_protocol(TEMPLATE, replications=2)
        _assert_refused_cells(service, result)
    finally:
        service.close()


def test_thread_pool_protocol_marks_each_refused_cell_failed(
    tmp_path: Path, study_module: tuple[str, Path]
) -> None:
    service = _unpinned(tmp_path, study_module)
    try:
        result = service.execute_protocol(
            TEMPLATE, replications=2, parallel=True, max_workers=2, worker_kind="thread"
        )
        _assert_refused_cells(service, result)
    finally:
        service.close()


def test_process_pool_protocol_marks_each_refused_cell_failed(
    tmp_path: Path, study_module: tuple[str, Path]
) -> None:
    service = _unpinned(tmp_path, study_module)
    try:
        result = service.execute_protocol(
            TEMPLATE, replications=2, parallel=True, max_workers=2, worker_kind="process"
        )
    finally:
        service.close()
    # Read back in the parent, through a fresh coordinator.
    parent = GenesisService(tmp_path / "ws")
    try:
        _assert_refused_cells(parent, result)
    finally:
        parent.close()


# -- criterion 4: the API -------------------------------------------------------


def test_protocol_route_marks_each_refused_cell_failed(
    tmp_path: Path, study_module: tuple[str, Path]
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    service = _unpinned(tmp_path, study_module)
    client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
    try:
        response = client.post(f"/runs/{TEMPLATE}/protocol", json={"replications": 2})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["status"] == "partial", result
        assert len(result["runs"]) == 2 and set(result["failures"]) == set(result["runs"])
        for cell in result["runs"]:
            assert result["failures"][cell].startswith("ValueError: RUN_CODE_UNPINNED")
            got = client.get(f"/runs/{cell}")
            assert got.status_code == 200, got.text
            run = got.json()
            assert run["status"] == "failed", run
            _assert_refused_record(run)
            assert run["executions"][-1]["failed_by"]["kind"] == "refused"
    finally:
        service.close()


# -- criterion 5: a PROVIDER_ refusal in GENESIS's words ------------------------


def test_a_credential_removed_before_a_cells_preflight_is_recorded_in_own_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_failure_recorded import KEY_ENV, RUN, _schema_service

    secret = "prr-credential-value-9c4f2a"
    monkeypatch.setenv(KEY_ENV, secret)
    service = _schema_service(tmp_path / "ws", mode="generative")
    original = service.execute_run

    def execute_run(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # The protocol's own credential check has passed; the credential is
        # gone by the time the cell's preflight looks for it.
        monkeypatch.delenv(KEY_ENV, raising=False)
        return original(run_id, *args, **kwargs)

    monkeypatch.setattr(service, "execute_run", execute_run)
    try:
        result = service.execute_protocol(RUN)
        assert result["status"] == "partial", result
        assert len(result["runs"]) == 1, result
        cell = result["runs"][0]
        assert "PROVIDER_CREDENTIAL" in result["failures"][cell], result
        run = service.get_run(cell)
        _assert_refused_record(run, prefix="PROVIDER_CREDENTIAL")
        error = run["executions"][-1]["failed_by"]["error"]
        assert secret not in error, error
        assert secret not in json.dumps(run), run
    finally:
        service.close()


# -- criterion 6: a write that does not succeed ---------------------------------


def _write_outcome_case(
    tmp_path: Path,
    study_module: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    monkeypatch.setenv("GENESIS_LOG", "1")
    service = _unpinned(tmp_path, study_module)
    persistence = service.persistence
    original_fail = persistence.fail_run
    original_transition = persistence.transition_run
    target: dict[str, Any] = {}
    plain_failed: list[str] = []

    def fail_run(
        run_id: str, expected_version: int, failed_by: Any, *, append_segment: bool
    ) -> dict[str, Any]:
        if not target:
            target["id"] = run_id
            target["before"] = copy.deepcopy(service.get_run(run_id))
            if how == "rejected":
                # A real rejection: the version the caller holds is stale.
                return original_fail(
                    run_id, expected_version + 1, failed_by, append_segment=append_segment
                )
            raise RuntimeError("simulated failure writing the refusal")
        return original_fail(run_id, expected_version, failed_by, append_segment=append_segment)

    def transition_run(run_id: str, status: str, expected_version: int) -> dict[str, Any]:
        if status == "failed":
            plain_failed.append(run_id)
        return original_transition(run_id, status, expected_version)

    monkeypatch.setattr(persistence, "fail_run", fail_run)
    monkeypatch.setattr(persistence, "transition_run", transition_run)
    try:
        result = service.execute_protocol(TEMPLATE, replications=2)
        assert target, "fail_run was never called for a refused cell"
        failed_cell = target["id"]
        assert failed_cell in result["runs"], result
        other = next(cell for cell in result["runs"] if cell != failed_cell)
        after = service.get_run(failed_cell)
        assert after == target["before"], (after, target["before"])
        assert after["status"] == "created"
        _no_failed_by(after)
        assert plain_failed == [], plain_failed
        assert result["failures"][failed_cell].startswith("ValueError: RUN_CODE_UNPINNED"), result
        assert result["failures"][other].startswith("ValueError: RUN_CODE_UNPINNED"), result
        # The other cell's write went through.
        _assert_refused_record(service.get_run(other))
    finally:
        service.close()
    workspace = tmp_path / "ws"
    not_written = _refused_events(workspace, failed_cell)
    assert len(not_written) == 1, not_written
    assert not_written[0].get("cell_failed") is False, not_written
    written = _refused_events(workspace, other)
    assert len(written) == 1, written
    assert written[0].get("cell_failed") is True, written


def test_a_rejected_refusal_write_leaves_the_cell_as_it_was(
    tmp_path: Path, study_module: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_outcome_case(tmp_path, study_module, monkeypatch, "rejected")


def test_a_refusal_write_that_raises_leaves_the_cell_as_it_was(
    tmp_path: Path, study_module: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_outcome_case(tmp_path, study_module, monkeypatch, "raises")


# -- criterion 7: refusals that leave the cell alone (pins) ---------------------


def test_a_cell_held_by_another_execution_is_left_as_it_was(
    tmp_path: Path, study_module: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _unpinned(tmp_path, study_module)
    original = service.execute_run
    before: dict[str, dict[str, Any]] = {}

    def execute_run(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        service.persistence.acquire_run_lease(run_id, "elsewhere:99:zz", 60)
        before[run_id] = copy.deepcopy(service.get_run(run_id))
        return original(run_id, *args, **kwargs)

    monkeypatch.setattr(service, "execute_run", execute_run)
    try:
        result = service.execute_protocol(TEMPLATE, replications=2)
        assert set(before) == set(result["runs"]) and len(before) == 2
        for cell in result["runs"]:
            assert "RUN_ALREADY_EXECUTING" in result["failures"][cell], result
            after = service.get_run(cell)
            assert after == before[cell]
            assert after["status"] == "created"
            _no_failed_by(after)
    finally:
        service.close()


def test_a_cell_refused_for_low_disk_is_left_as_it_was(
    tmp_path: Path, study_module: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from collections import namedtuple

    service = _unpinned(tmp_path, study_module)
    original = service.execute_run
    before: dict[str, dict[str, Any]] = {}
    usage = namedtuple("usage", "total used free")

    def execute_run(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        before[run_id] = copy.deepcopy(service.get_run(run_id))
        return original(run_id, *args, **kwargs)

    monkeypatch.setattr(service, "execute_run", execute_run)
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: usage(10**12, 10**12 - 1024, 1024))
    try:
        result = service.execute_protocol(TEMPLATE, replications=2)
        assert len(before) == 2
        for cell in result["runs"]:
            assert "OPERATIONS_BLOCKED" in result["failures"][cell], result
            after = service.get_run(cell)
            assert after == before[cell]
            assert after["status"] == "created"
            _no_failed_by(after)
    finally:
        service.close()


# -- criterion 8: a protocol extended over cells that exist (pins) --------------


def test_extending_over_completed_and_failed_cells_leaves_them_as_they_were(
    tmp_path: Path, study_module: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    module, path = study_module
    service = _code_service(tmp_path / "ws", module)
    original = service.execute_run
    held: list[str] = []

    def execute_run(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # The first protocol dispatches only its first cell; the second is left
        # created and then ended failed directly, as an earlier failure would.
        if run_id.endswith("-2"):
            held.append(run_id)
            raise RuntimeError("not dispatched in this arrangement")
        return original(run_id, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(service, "execute_run", execute_run)
            first = service.execute_protocol(TEMPLATE, replications=2)
        assert len(held) == 1, held
        broken = held[0]
        done = next(cell for cell in first["runs"] if cell != broken)
        assert service.get_run(done)["status"] == "completed"
        record = service.get_run(broken)
        assert record["status"] == "created"
        service.persistence.transition_run(broken, "failed", record["version"])
        before = {cell: copy.deepcopy(service.get_run(cell)) for cell in first["runs"]}
        path.unlink()
        sys.modules.pop(module, None)
        again = service.execute_protocol(TEMPLATE, replications=2)
        assert done not in again["failures"], again
        assert "RUN_TRANSITION" in again["failures"][broken], again
        for cell in first["runs"]:
            after = service.get_run(cell)
            assert after["status"] == before[cell]["status"]
            assert after["version"] == before[cell]["version"]
            assert after.get("executions") == before[cell].get("executions")
    finally:
        service.close()


def _paused_tables(tmp_path: Path) -> tuple[GenesisService, list[str]]:
    """A serial protocol of two cells (two conditions) over the tables study, both paused."""
    from tests.test_failure_recorded import CREDIT, RUN, _raising, _tables

    service = _tables(tmp_path / "ws")
    result = service.execute_protocol(
        RUN, executor_overrides={"tick": _raising(2, lambda: ValueError(CREDIT))}
    )
    assert len(result["paused_runs"]) == 2, result
    for cell in result["runs"]:
        assert service.get_run(cell)["status"] == "paused"
    return service, list(result["runs"])


def test_a_paused_cell_refused_in_preflight_stays_paused(tmp_path: Path) -> None:
    from tests.test_failure_recorded import RUN

    service, cells = _paused_tables(tmp_path)
    try:
        before = {cell: copy.deepcopy(service.get_run(cell)) for cell in cells}
        manifest_path = service.resolve_path(before[cells[0]]["build"]) / "build_manifest.json"
        build_manifest = json.loads(manifest_path.read_text())
        build_manifest["build_hash"] = "0" * 64
        manifest_path.write_text(json.dumps(build_manifest))
        result = service.execute_protocol(RUN, executor_overrides={"tick": lambda _invocation: {}})
        for cell in cells:
            assert "RUN_BUILD_CHANGED" in result["failures"][cell], result
            after = service.get_run(cell)
            assert after["status"] == "paused"
            assert after["version"] == before[cell]["version"]
            assert after.get("executions") == before[cell].get("executions")
            _no_failed_by(after)
    finally:
        service.close()


def test_a_paused_cell_whose_preflight_passes_resumes(tmp_path: Path) -> None:
    from tests.test_failure_recorded import RUN

    service, cells = _paused_tables(tmp_path)
    try:
        before = {cell: copy.deepcopy(service.get_run(cell)) for cell in cells}
        result = service.execute_protocol(RUN, executor_overrides={"tick": lambda _invocation: {}})
        assert result["status"] == "completed", result
        for cell in cells:
            after = service.get_run(cell)
            assert after["status"] == "completed"
            assert len(after["executions"]) == len(before[cell]["executions"]) + 1
            assert after["executions"][-1].get("resumed_from_status") == "paused"
            _no_failed_by(after)
    finally:
        service.close()


# -- criterion 9: a single execute_run refusal is unchanged (pins) --------------


def test_a_single_run_with_retired_settings_is_refused_and_left_as_it_was(
    tmp_path: Path,
) -> None:
    from tests.test_failure_recorded import RUN, _tables

    service = _tables(tmp_path / "ws")
    try:
        before = service.get_run(RUN)
        protocol_path = service.resolve_path(before["build"]) / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        protocol["replications"] = 3
        protocol_path.chmod(0o644)
        protocol_path.write_text(json.dumps(protocol))
        with pytest.raises(ValueError, match="RUN_PROTOCOL"):
            service.execute_run(RUN, executor_overrides={"tick": lambda _invocation: {}})
        after = service.get_run(RUN)
        assert after == before
        _no_failed_by(after)
    finally:
        service.close()


def test_the_execute_route_leaves_an_unpinned_run_created(
    tmp_path: Path, study_module: tuple[str, Path]
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    service = _unpinned(tmp_path, study_module)
    client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
    try:
        before = service.get_run(TEMPLATE)
        response = client.post(f"/runs/{TEMPLATE}/execute", json={})
        assert response.status_code >= 400, response.text
        assert "RUN_CODE_UNPINNED" in response.text
        after = client.get(f"/runs/{TEMPLATE}").json()
        assert after["status"] == "created"
        assert after["version"] == before["version"]
        assert not after.get("executions")
    finally:
        service.close()


# -- criterion 10: a cell that starts and fails is not "refused" (pin) ----------


def test_a_protocol_cell_that_starts_and_fails_records_process_failed(tmp_path: Path) -> None:
    from tests.test_failure_recorded import RUN, _raising, _tables

    service = _tables(tmp_path / "ws")
    try:
        result = service.execute_protocol(
            RUN, executor_overrides={"tick": _raising(2, lambda: RuntimeError("cell boom"))}
        )
        assert result["status"] == "partial", result
        for cell in result["runs"]:
            run = service.get_run(cell)
            assert run["status"] == "failed"
            reason = run["executions"][-1]["failed_by"]
            assert reason["kind"] in {"process_failed", "run_error"}, reason
            assert reason["kind"] != "refused"
            for segment in run["executions"]:
                assert (segment.get("failed_by") or {}).get("kind") != "refused"
    finally:
        service.close()
