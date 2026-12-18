"""A workspace opts into the fast durability mode through its settings file (d19, d25).

Issue #48 (milestone performance-2, slice ``fast-durability-workspace``, the
second part of ``fast-durability-mode``). ``.genesis/settings.json`` is a JSON
object whose ``"durability"`` is ``"durable"`` or ``"fast"``; a missing file or
key means durable, and anything else refuses the open with
``DURABILITY_MODE_INVALID``. Every ``GenesisService`` on the workspace, process
pool workers included, builds its coordinator in that mode, ``doctor()``
reports it as ``checks.durability``, and the recorded bytes do not depend on it.

The entry points are those the Issue names: ``GenesisService(workspace)``, its
``persistence`` (``durability``, ``connection``, ``object_store``),
``doctor()``, ``execute_protocol(..., worker_kind="process")``, the ``genesis
doctor`` CLI, ``_INLINE_OBJECT_LIMIT``, and the clickbait-mini and replication
setups of ``tests/test_clickbait_end_to_end.py`` and
``tests/test_manifest_replication.py``.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import stat
import subprocess
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService

_ABSENT = object()

_CONDITION = {
    "id": "governance-disclosed-peer-visibility-high",
    "factors": {"governance": "disclosed", "peer-visibility": "high"},
}
_OTHER_CONDITION = {
    "id": "governance-opaque-peer-visibility-low",
    "factors": {"governance": "opaque", "peer-visibility": "low"},
}


# ---- helpers --------------------------------------------------------------------


def _settings_path(workspace: Path) -> Path:
    return workspace / ".genesis" / "settings.json"


def _write_settings(workspace: Path, content: Any) -> Path:
    """Write the settings file: a ``str`` as raw text, anything else as JSON."""
    path = _settings_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is _ABSENT:
        if path.exists():
            path.unlink()
        return path
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def _synchronous(service: GenesisService) -> int:
    return int(service.persistence.connection.execute("PRAGMA synchronous").fetchone()[0])


def _assert_mode(service: GenesisService, mode: str) -> None:
    assert service.persistence.durability == mode
    assert _synchronous(service) == (2 if mode == "durable" else 0)


def _limit() -> int:
    from genesis.persistence import _INLINE_OBJECT_LIMIT

    return _INLINE_OBJECT_LIMIT


def _spec_payload(spec_id: str, *, description: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": spec_id,
        "title": "durability probe study",
        "processes": [
            {
                "id": "tick",
                "executor": {"mode": "deterministic", "supplied_at_run_time": True},
                "context_policy": "public",
                "state_effects": [{"field": "counter", "op": "set"}],
            }
        ],
        "theory": {"theory_family": "exploratory"},
        "domain": {"states": [{"id": "counter", "value_type": "integer", "initial": 0}]},
        "protocol": {"time_model": {"type": "rounds", "end": 2}, "conditions": [{"id": "base"}]},
        "outcomes": [],
        "models": [],
    }
    if description is not None:
        payload["description"] = description
    return payload


def _replication_workspace(
    tmp_path: Path, settings: Any = _ABSENT, *, process_workers: bool = False
) -> Path:
    """``tests/test_manifest_replication.py``'s setup, with the settings file first.

    Its ``tick`` is marked ``supplied_at_run_time``, so a run supplies it with
    ``TICK_SUPPLIED`` (issue #293); a process-pool protocol, which cannot carry
    overrides, takes the setup's unmarked ``process_workers`` variant.
    """
    from tests.test_manifest_replication import _setup

    if settings is not _ABSENT:
        _write_settings(tmp_path / "workspace", settings)
    return _setup(tmp_path, process_workers=process_workers)


def _tick_supplied() -> dict[str, Any]:
    from tests.test_manifest_replication import TICK_SUPPLIED

    return dict(TICK_SUPPLIED)


def _tree(workspace: Path, *, skip: Path) -> dict[str, Any]:
    """Every file (its bytes) and directory under the workspace, but ``skip``."""
    tree: dict[str, Any] = {}
    for path in sorted(workspace.rglob("*")):
        if path == skip:
            continue
        relative = path.relative_to(workspace).as_posix()
        tree[relative] = path.read_bytes() if path.is_file() else "<dir>"
    return tree


def _fsync_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[bool, int, int]]:
    """Log each ``os.fsync`` as (is a directory, device, inode)."""
    log: list[tuple[bool, int, int]] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        info = os.fstat(fd)
        log.append((stat.S_ISDIR(info.st_mode), info.st_dev, info.st_ino))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    return log


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "genesis", *args],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )


# ---- criterion 1: no file, or no key, is durable ----------------------------------


@pytest.mark.parametrize(
    "content",
    [_ABSENT, {}, {"theme": "dark", "other": {"durability": "fast"}}],
    ids=["no-file", "empty-object", "other-keys"],
)
def test_without_a_durability_key_the_workspace_is_durable(tmp_path, content):
    workspace = tmp_path / "workspace"
    path = _write_settings(workspace, content)
    before = path.read_bytes() if path.exists() else None
    service = GenesisService(workspace)
    try:
        _assert_mode(service, "durable")
    finally:
        service.close()
    if content is _ABSENT:
        assert not path.exists(), "opening the workspace must not create the settings file"
    else:
        assert path.read_bytes() == before, "opening the workspace changed the settings file"


def test_a_fresh_workspace_gets_no_settings_file(tmp_path):
    workspace = tmp_path / "fresh"
    service = GenesisService(workspace)
    try:
        service.initialize()
        _assert_mode(service, "durable")
    finally:
        service.close()
    assert not _settings_path(workspace).exists()


# ---- criterion 2: "durable" and "fast" ---------------------------------------------


@pytest.mark.parametrize("mode", ["durable", "fast"])
def test_the_file_selects_the_mode(tmp_path, mode):
    workspace = tmp_path / "workspace"
    _write_settings(workspace, {"durability": mode})
    service = GenesisService(workspace)
    try:
        _assert_mode(service, mode)
        assert service.persistence.object_store.sync is (mode == "durable")
    finally:
        service.close()


def _snapshot_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> tuple[list[tuple[bool, int, int]], Path]:
    workspace = tmp_path / mode
    _write_settings(workspace, {"durability": mode})
    service = GenesisService(workspace)
    try:
        description = "a package large enough to be stored as a file " * (_limit() // 40 + 64)
        log = _fsync_spy(monkeypatch)
        metadata = service.create_specification(_spec_payload("big-spec", description=description))
        monkeypatch.undo()
        digest = str(metadata["snapshot_digest"])
        path = service.persistence.object_store.root / digest[:2] / digest[2:]
        assert path.is_file()
        assert path.stat().st_size >= _limit(), "the snapshot is below the inline limit"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    finally:
        service.close()
    return log, path


def test_a_fast_workspace_commits_a_package_snapshot_with_no_object_fsync(tmp_path, monkeypatch):
    log, path = _snapshot_commit(tmp_path, monkeypatch, "fast")
    info = path.stat()
    parent = path.parent.stat()
    objects = path.parent.parent.stat()
    assert (False, info.st_dev, info.st_ino) not in log, "fast mode fsynced the object file"
    assert (True, parent.st_dev, parent.st_ino) not in log, "fast mode fsynced its directory"
    assert (True, objects.st_dev, objects.st_ino) not in log


def test_a_durable_workspace_fsyncs_the_package_snapshot(tmp_path, monkeypatch):
    from genesis import persistence

    log, path = _snapshot_commit(tmp_path, monkeypatch, "durable")
    info = path.stat()
    parent = path.parent.stat()
    assert log.count((False, info.st_dev, info.st_ino)) == 1, log
    if not persistence._is_native_windows():
        assert (True, parent.st_dev, parent.st_ino) in log, log


# ---- criterion 3: an invalid file is refused ----------------------------------------


_INVALID: list[tuple[str, str, str | None]] = [
    ("Fast", '{"durability": "Fast"}', "Fast"),
    ("power", '{"durability": "power"}', "power"),
    ("null", '{"durability": null}', None),
    ("true", '{"durability": true}', None),
    ("one", '{"durability": 1}', "1"),
    ("array", '["fast"]', None),
    ("string", '"fast"', None),
    ("number", "3", None),
    ("not-json", '{"durability": "fast",', None),
    ("empty", "", None),
]

# For null and true, the value may be named in its JSON or its Python form.
_VALUE_FORMS = {"null": ("null", "None"), "true": ("true", "True")}


def _assert_refusal(excinfo: pytest.ExceptionInfo[ValueError], path: Path) -> str:
    message = str(excinfo.value)
    assert message.startswith("DURABILITY_MODE_INVALID:"), message
    assert str(path) in message, f"the message does not name {path}: {message}"
    assert "durable" in message and "fast" in message, message
    return message


@pytest.mark.parametrize(
    ("content", "value"),
    [(content, value) for _id, content, value in _INVALID],
    ids=[case_id for case_id, _content, _value in _INVALID],
)
def test_an_invalid_settings_file_refuses_the_open(tmp_path, content, value):
    workspace = (tmp_path / "workspace").resolve()
    path = _write_settings(workspace, content)
    with pytest.raises(ValueError) as excinfo:
        GenesisService(workspace).close()
    message = _assert_refusal(excinfo, path)
    if value is not None:
        assert value in message, message
    for case_id, forms in _VALUE_FORMS.items():
        if content == f'{{"durability": {forms[0]}}}':
            assert any(form in message for form in forms), (case_id, message)


def test_a_directory_at_the_settings_path_refuses_the_open(tmp_path):
    workspace = (tmp_path / "workspace").resolve()
    path = _settings_path(workspace)
    path.mkdir(parents=True)
    with pytest.raises(ValueError) as excinfo:
        GenesisService(workspace).close()
    _assert_refusal(excinfo, path)


# ---- criterion 4: a refused open changes nothing -----------------------------------


def test_a_refused_open_creates_no_database(tmp_path):
    workspace = (tmp_path / "workspace").resolve()
    _write_settings(workspace, {"durability": "power"})
    with pytest.raises(ValueError, match="^DURABILITY_MODE_INVALID:"):
        GenesisService(workspace).close()
    internal = workspace / ".genesis"
    assert not (internal / "genesis.db").exists(), "a refused open created genesis.db"
    assert not (internal / "genesis.db-wal").exists()
    assert not (internal / "genesis.db-shm").exists()
    assert [entry.name for entry in internal.iterdir() if entry.is_file()] == ["settings.json"]


def test_a_refused_open_leaves_an_existing_workspace_unchanged(tmp_path):
    workspace = _replication_workspace(tmp_path)
    service = GenesisService(workspace)
    try:
        service.create_specification(
            _spec_payload("big-spec", description="large package " * (_limit() // 10))
        )
        service.execute_run("experiment-1", executor_overrides=_tick_supplied())
        expected_events = service.trace_run("experiment-1")
        expected_state = service.persistence.latest_json_state("experiment-1")
        expected_artifacts = [
            dict(row) for row in service.persistence.list_artifacts("experiment-1")
        ]
        assert expected_events
    finally:
        service.close()
    path = _write_settings(workspace, "{not json")
    before = _tree(workspace, skip=path)
    assert any(name.startswith(".genesis/objects/") for name in before), "no object file"

    with pytest.raises(ValueError, match="^DURABILITY_MODE_INVALID:"):
        GenesisService(workspace).close()
    assert _tree(workspace, skip=path) == before, "a refused open changed the workspace"

    _write_settings(workspace, {"durability": "fast"})
    reopened = GenesisService(workspace)
    try:
        _assert_mode(reopened, "fast")
        assert reopened.get_run("experiment-1")["status"] == "completed"
        assert reopened.trace_run("experiment-1") == expected_events
        assert reopened.persistence.latest_json_state("experiment-1") == expected_state
        assert [
            dict(row) for row in reopened.persistence.list_artifacts("experiment-1")
        ] == expected_artifacts
    finally:
        reopened.close()


# ---- criterion 5: genesis doctor on a refused file ----------------------------------


def test_genesis_doctor_on_a_refused_file_exits_non_zero_and_names_it(tmp_path):
    workspace = (tmp_path / "workspace").resolve()
    path = _write_settings(workspace, {"durability": "Fast"})
    result = _cli("doctor", str(workspace))
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "DURABILITY_MODE_INVALID" in output, output
    assert str(path) in output, output


# ---- criterion 6: every service on the workspace ------------------------------------


def test_services_opened_in_turn_and_together_are_all_fast(tmp_path):
    workspace = tmp_path / "workspace"
    _write_settings(workspace, {"durability": "fast"})
    first = GenesisService(workspace)
    try:
        _assert_mode(first, "fast")
    finally:
        first.close()
    second = GenesisService(workspace)
    try:
        alongside = GenesisService(workspace)
        try:
            _assert_mode(second, "fast")
            _assert_mode(alongside, "fast")
        finally:
            alongside.close()
    finally:
        second.close()


def test_a_process_pool_worker_opens_the_workspace_fast(tmp_path):
    from tests.executor_functions import open_workspace_durability

    workspace = tmp_path / "workspace"
    _write_settings(workspace, {"durability": "fast"})
    GenesisService(workspace).close()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        results = list(pool.map(open_workspace_durability, [str(workspace)] * 2))
    assert results == [("fast", 0), ("fast", 0)]


def test_a_process_pool_protocol_completes_on_a_fast_workspace(tmp_path):
    workspace = _replication_workspace(tmp_path, {"durability": "fast"}, process_workers=True)
    service = GenesisService(workspace)
    try:
        _assert_mode(service, "fast")
        service.create_run(
            {
                "id": "experiment-fast",
                "study_id": "rep-study",
                "build": service.get_run("experiment-1")["build"],
            }
        )
        result = service.execute_protocol(
            "experiment-fast", parallel=True, max_workers=2, worker_kind="process", replications=2
        )
        assert result["status"] == "completed", result
        assert len(result["runs"]) == 4
        for trial_id in result["runs"]:
            assert service.get_run(trial_id)["status"] == "completed"
            assert service.trace_run(trial_id)
    finally:
        service.close()


# ---- criterion 7: switching the file and reopening ----------------------------------


@pytest.mark.parametrize(
    ("first", "then"),
    [("fast", "durable"), ("durable", "fast")],
    ids=["fast-to-absent", "absent-to-fast"],
)
def test_switching_the_file_and_reopening_changes_the_mode(tmp_path, first, then):
    settings = {"durability": "fast"} if first == "fast" else _ABSENT
    workspace = _replication_workspace(tmp_path, settings)
    service = GenesisService(workspace)
    try:
        _assert_mode(service, first)
        service.execute_run("experiment-1", executor_overrides=_tick_supplied())
        service.create_run(
            {
                "id": "experiment-2",
                "study_id": "rep-study",
                "build": service.get_run("experiment-1")["build"],
            }
        )
        service.execute_run("experiment-2", executor_overrides=_tick_supplied())
        expected = {
            run_id: (service.trace_run(run_id), service.persistence.latest_json_state(run_id))
            for run_id in ("experiment-1", "experiment-2")
        }
    finally:
        service.close()

    _write_settings(workspace, {"durability": "fast"} if then == "fast" else _ABSENT)
    reopened = GenesisService(workspace)
    try:
        _assert_mode(reopened, then)
        for run_id, (events, state) in expected.items():
            assert reopened.get_run(run_id)["status"] == "completed"
            assert reopened.trace_run(run_id) == events
            assert reopened.persistence.latest_json_state(run_id) == state
    finally:
        reopened.close()


# ---- criterion 8: doctor reports the mode -------------------------------------------


@pytest.mark.parametrize("mode", ["durable", "fast"])
def test_doctor_reports_the_durability(tmp_path, mode):
    settings = {"durability": "fast"} if mode == "fast" else _ABSENT
    workspace = _replication_workspace(tmp_path, settings)
    service = GenesisService(workspace)
    try:
        service.execute_run("experiment-1", executor_overrides=_tick_supplied())
        report = service.doctor()
    finally:
        service.close()
    assert report["checks"].get("durability") == mode, report["checks"]
    assert report["status"] == "ok", report["checks"]


@pytest.mark.parametrize("mode", ["durable", "fast"])
def test_genesis_doctor_prints_the_durability(tmp_path, mode):
    workspace = (tmp_path / "workspace").resolve()
    if mode == "fast":
        _write_settings(workspace, {"durability": "fast"})
    GenesisService(workspace).close()
    result = _cli("doctor", str(workspace))
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["checks"].get("durability") == mode, report["checks"]
    assert report["status"] == "ok", report["checks"]


# ---- criterion 9: the same bytes in either mode -------------------------------------

# Fields left out of the comparison because they also differ between two durable
# runs of the same study: wall-clock times and the workspace's absolute path.
_RUN_FIELDS_LEFT_OUT = (
    ("executions", "started_at"),  # wall-clock start of each execution
    ("manifest", "generated_at"),  # wall-clock time the manifest was frozen
    ("build",),  # absolute path to the build, which names the workspace
)


def _comparable_run(run: dict[str, Any], workspace: Path) -> dict[str, Any]:
    run = json.loads(json.dumps(run, default=str))
    for execution in run.get("executions") or []:
        execution.pop("started_at", None)
    if isinstance(run.get("manifest"), dict):
        run["manifest"].pop("generated_at", None)
    build = run.pop("build", None)
    if build is not None:
        run["build_relative"] = Path(build).resolve().relative_to(workspace).as_posix()
    return run


def _scripted_study(root: Path) -> dict[str, Any]:
    from tests.test_clickbait_end_to_end import _overrides, _service

    service, build = _service(root)
    try:
        workspace = service.workspace
        service.create_specification(
            _spec_payload("snapshot-study", description="recorded as a file " * (_limit() // 15))
        )
        recorded: dict[str, Any] = {"durability": service.persistence.durability, "runs": {}}
        for run_id, condition in (("same-high", _CONDITION), ("same-low", _OTHER_CONDITION)):
            service.create_run(
                {
                    "id": run_id,
                    "study_id": "clickbait-mini",
                    "build": build,
                    "condition_id": condition["id"],
                    "condition": condition,
                    "replication": 1,
                }
            )
            result = service.execute_run(run_id, executor_overrides=_overrides())
            assert result["status"] == "completed"
            tables, dictionary = service.run_datasets(run_id)
            recorded["runs"][run_id] = {
                "state": service.persistence.latest_json_state(run_id),
                "artifacts": [dict(row) for row in service.persistence.list_artifacts(run_id)],
                "outcomes": service.evaluate_outcomes(run_id),
                "datasets": json.loads(json.dumps([tables, dictionary], default=str)),
                "run": _comparable_run(service.get_run(run_id), workspace),
            }
        connection = service.persistence.connection
        recorded["events"] = connection.execute(
            "SELECT event_id, kind, event_hash, commit_hash FROM events ORDER BY rowid"
        ).fetchall()
        recorded["objects"] = connection.execute(
            "SELECT digest, size, content FROM objects ORDER BY digest"
        ).fetchall()
        objects = service.persistence.object_store.root
        recorded["files"] = {
            path.relative_to(objects).as_posix(): path.read_bytes()
            for path in sorted(objects.rglob("*"))
            if path.is_file()
        }
    finally:
        service.close()
    return recorded


def test_a_scripted_study_records_the_same_bytes_in_either_mode(tmp_path):
    durable_root = tmp_path / "durable"
    fast_root = tmp_path / "fast"
    _write_settings(fast_root / "workspace", {"durability": "fast"})

    durable = _scripted_study(durable_root)
    fast = _scripted_study(fast_root)

    assert durable.pop("durability") == "durable"
    assert fast.pop("durability") == "fast"
    assert durable["events"], "the study recorded no events"
    assert durable["files"], "the study stored no object as a file"
    assert durable["events"] == fast["events"]
    assert durable["objects"] == fast["objects"]
    assert durable["files"] == fast["files"]
    for run_id, record in durable["runs"].items():
        for key, value in record.items():
            assert value == fast["runs"][run_id][key], (run_id, key)

    # Each workspace opens and reads back in the other mode.
    for root, other in ((durable_root, "fast"), (fast_root, "durable")):
        workspace = root / "workspace"
        _write_settings(workspace, {"durability": other} if other == "fast" else _ABSENT)
        reopened = GenesisService(workspace)
        try:
            _assert_mode(reopened, other)
            for run_id, record in durable["runs"].items():
                assert reopened.persistence.latest_json_state(run_id) == record["state"]
                assert [dict(row) for row in reopened.persistence.list_artifacts(run_id)] == record[
                    "artifacts"
                ]
                assert reopened.trace_run(run_id)
        finally:
            reopened.close()


# ---- criterion 10: a killed fast service keeps every committed object --------------


_CHILD = textwrap.dedent(
    """
    import json, os, signal, sys
    from pathlib import Path

    sys.path[:0] = [sys.argv[2], os.path.join(sys.argv[2], "src")]
    from tests.test_clickbait_end_to_end import _overrides, _service

    conditions = json.loads(sys.argv[3])
    service, build = _service(Path(sys.argv[1]))
    print(json.dumps({"durability": service.persistence.durability}), flush=True)
    for index, condition in enumerate(conditions):
        run_id = f"crash-{index}"
        service.create_run(
            {
                "id": run_id,
                "study_id": "clickbait-mini",
                "build": build,
                "condition_id": condition["id"],
                "condition": condition,
                "replication": 1,
            }
        )
        result = service.execute_run(run_id, executor_overrides=_overrides())
        if result["status"] == "completed":
            print(json.dumps({"completed": run_id}), flush=True)
    if hasattr(signal, "SIGKILL"):
        os.kill(os.getpid(), signal.SIGKILL)
    os._exit(17)
    """
)


def test_a_killed_fast_service_loses_no_committed_object(tmp_path):
    root = tmp_path / "crash"
    workspace = root / "workspace"
    _write_settings(workspace, {"durability": "fast"})
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    repository = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            str(root),
            str(repository),
            json.dumps([_CONDITION, _OTHER_CONDITION]),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    killed = -signal.SIGKILL if hasattr(signal, "SIGKILL") else 17
    assert result.returncode == killed, (result.returncode, result.stdout, result.stderr)
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert lines[0] == {"durability": "fast"}, "the child did not open the workspace fast"
    completed = [line["completed"] for line in lines if "completed" in line]
    assert completed == ["crash-0", "crash-1"], result.stdout

    service = GenesisService(workspace)
    try:
        for run_id in completed:
            assert service.get_run(run_id)["status"] == "completed"
            events = service.trace_run(run_id)
            assert any(event["kind"] == "process_completed" for event in events)
            assert service.persistence.latest_json_state(run_id) is not None
            assert list(service.persistence.list_artifacts(run_id))
        report = service.doctor()
        assert report["checks"]["object_integrity_failures"] == 0, report["checks"]
        assert report["checks"]["database_integrity"] == "ok", report["checks"]
        assert report["checks"].get("durability") == "fast", report["checks"]

        connection = service.persistence.connection
        objects = {
            str(digest): (int(size), content)
            for digest, size, content in connection.execute(
                "SELECT digest, size, content FROM objects"
            )
        }
        refs = {
            str(row[0])
            for table in ("events", "states", "artifacts")
            for row in connection.execute(f"SELECT payload_ref FROM {table}")
        }
        assert refs
        root_dir = service.persistence.object_store.root
        for ref in refs:
            assert ref in objects, f"a committed row names object {ref}, which has no row"
            size, content = objects[ref]
            if content is None:
                path = root_dir / ref[:2] / ref[2:]
                assert path.is_file(), f"committed object {ref} has no file"
                data = path.read_bytes()
            else:
                data = bytes(content)
            assert len(data) == size, f"committed object {ref} is partial"
            assert hashlib.sha256(data).hexdigest() == ref
    finally:
        service.close()
    shutil.rmtree(root, ignore_errors=True)


# ---- criterion 11: doctor's docstring names the check -------------------------------


def test_doctor_docstring_names_the_durability_check():
    doc = GenesisService.doctor.__doc__ or ""
    assert "durability" in doc.lower(), doc
