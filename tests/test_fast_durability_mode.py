"""A fast durability mode on the persistence layer, durable by default (d19).

Issue #46 (milestone performance-2, slice ``fast-durability-mode``, part 1).
``ObjectStore`` gains a sync switch that, when off, skips both fsyncs in
``put`` (and the directory open) while keeping the temporary write and the
atomic rename. ``PersistenceCoordinator`` gains a durability argument that sets
that switch on its ``object_store`` and, on a writable connection, sets
``PRAGMA synchronous``: FULL, explicitly, in the durable mode (the default), OFF
in the fast mode. Without the argument, both classes sync exactly as today.

The Issue leaves the final parameter names to the Developer ("for example
``durability="durable" | "fast"``" and "for example ``sync=True``"), so the
tests find each as the one keyword parameter the constructor gains
(``_new_parameter``), and choose its values from its default: a string default
is the durable mode and ``"fast"`` the fast one; a boolean default is the
durable mode and its negation the fast one.

The entry points are those the Issue names: the ``ObjectStore`` and
``PersistenceCoordinator`` constructors, ``ObjectStore.put`` / ``get``,
``PersistenceCoordinator.commit_process_result`` and its readers,
``retention_purge`` (the retention export's ``put``), the coordinator's
``connection`` and ``object_store``, ``_INLINE_OBJECT_LIMIT`` and the platform
hook ``_is_native_windows``. Platforms are simulated through that hook, as
``tests/test_object_sync_portable.py`` does.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from genesis.persistence import ObjectStore, PersistenceCoordinator

Commit = tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]

_COORDINATOR_KNOWN = frozenset({"self", "database", "objects", "read_only"})
_STORE_KNOWN = frozenset({"self", "root"})


# ---- the new parameters ---------------------------------------------------------


def _new_parameter(cls: type, known: frozenset[str]) -> inspect.Parameter:
    parameters = [
        parameter
        for name, parameter in inspect.signature(cls.__init__).parameters.items()
        if name not in known
        and parameter.kind
        in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert len(parameters) == 1, (
        f"{cls.__name__}.__init__ must gain one keyword parameter for the durability mode; "
        f"new parameters found: {[parameter.name for parameter in parameters]}"
    )
    parameter = parameters[0]
    assert parameter.default is not inspect.Parameter.empty, (
        f"{cls.__name__}.{parameter.name} must default to the durable mode"
    )
    return parameter


def _mode_value(parameter: inspect.Parameter, mode: str) -> Any:
    default = parameter.default
    if isinstance(default, bool):
        return default if mode == "durable" else not default
    return mode


def _coordinator_mode(mode: str) -> dict[str, Any]:
    parameter = _new_parameter(PersistenceCoordinator, _COORDINATOR_KNOWN)
    return {parameter.name: _mode_value(parameter, mode)}


def _store_mode(mode: str) -> dict[str, Any]:
    parameter = _new_parameter(ObjectStore, _STORE_KNOWN)
    return {parameter.name: _mode_value(parameter, mode)}


def _coordinator(
    root: Path, mode: str | None = None, *, read_only: bool = False
) -> PersistenceCoordinator:
    extra = {} if mode is None else _coordinator_mode(mode)
    return PersistenceCoordinator(
        root / "genesis.db", root / "objects", read_only=read_only, **extra
    )


# ---- helpers ------------------------------------------------------------------


def _set_platform(monkeypatch: pytest.MonkeyPatch, *, windows: bool) -> None:
    from genesis import persistence

    assert callable(getattr(persistence, "_is_native_windows", None))
    monkeypatch.setattr(persistence, "_is_native_windows", lambda: windows)


def _limit() -> int:
    from genesis.persistence import _INLINE_OBJECT_LIMIT

    return _INLINE_OBJECT_LIMIT


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Log ``os.fsync`` (kind, inode), ``os.replace`` and directory opens, in order."""
    log: list[tuple[str, Any]] = []
    real_fsync = os.fsync
    real_replace = os.replace
    real_open = os.open

    def fsync(fd: int) -> None:
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            kind = "dir"
        elif stat.S_ISREG(info.st_mode):
            kind = "file"
        else:
            kind = "other"
        log.append(("fsync", (kind, info.st_ino)))
        real_fsync(fd)

    def replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        log.append(("replace", (os.fspath(src), os.fspath(dst))))
        real_replace(src, dst, *args, **kwargs)

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if os.path.isdir(path):
            log.append(("open-dir", os.fspath(path)))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "open", open_)
    return log


def _trace(store: PersistenceCoordinator, log: list[tuple[str, Any]]) -> None:
    store.connection.set_trace_callback(lambda sql: log.append(("sql", sql.strip())))


def _trace_connections(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every statement run on any SQLite connection opened from now on."""
    statements: list[str] = []
    real_connect = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = real_connect(*args, **kwargs)
        connection.set_trace_callback(lambda sql: statements.append(sql.strip()))
        return connection

    monkeypatch.setattr(sqlite3, "connect", connect)
    return statements


def _digest_path(root: Path, payload: bytes) -> Path:
    digest = hashlib.sha256(payload).hexdigest()
    return root / digest[:2] / digest[2:]


def _commit(run_id: str, version: int, *, large: str | None = None, raw: bool = False) -> Commit:
    """One process result; ``large`` names the part made at or above the limit."""
    size = _limit() + 64
    event: dict[str, Any] = {
        "event_id": f"{run_id}-event-{version}",
        "run_id": run_id,
        "kind": "process_completed",
        "process_id": "compose",
        "phase": version,
    }
    if large == "event":
        event["blob"] = "e" * size
    state = {
        "run": run_id,
        "round": version,
        "population": {f"agent-{index}": index * version for index in range(4)},
        "filler": "s" * size if large == "state" else "",
    }
    artifact: dict[str, Any] = {
        "process_id": "compose",
        "round": version,
        "run": run_id,
        "text": f"answer {version}",
    }
    if large == "artifact":
        artifact["blob"] = "a" * size
    if raw:
        artifact["raw_response"] = f"provider body {version}"
    return (
        event,
        {
            "run_id": run_id,
            "state_version": version,
            "payload": json.dumps(state, sort_keys=True).encode(),
        },
        [
            {
                "artifact_id": f"{run_id}-artifact-{version}",
                "run_id": run_id,
                "payload": json.dumps(artifact, sort_keys=True).encode(),
            }
        ],
    )


def _mixed(run_id: str) -> list[Commit]:
    return [
        _commit(run_id, 1, raw=True),
        _commit(run_id, 2, large="artifact"),
        _commit(run_id, 3),
        _commit(run_id, 4, large="state", raw=True),
        _commit(run_id, 5, large="event"),
        _commit(run_id, 6),
    ]


def _apply(store: PersistenceCoordinator, commits: list[Commit]) -> None:
    for event, state, artifacts in commits:
        store.commit_process_result(event, state, artifacts)


def _read_run(store: PersistenceCoordinator, run_id: str) -> dict[str, Any]:
    return {
        "events": list(store.iter_events(run_id)),
        "states": list(store.iter_state_history(run_id)),
        "artifacts": list(store.iter_artifacts(run_id)),
        "latest": store.latest_state(run_id),
    }


def _rows(store: PersistenceCoordinator) -> dict[str, list[tuple[Any, ...]]]:
    return {
        "events": store.connection.execute(
            "SELECT event_id, event_hash, commit_hash, payload_ref, form FROM events ORDER BY rowid"
        ).fetchall(),
        "states": store.connection.execute(
            "SELECT run_id, state_version, payload_ref, form FROM states "
            "ORDER BY run_id, state_version"
        ).fetchall(),
        "artifacts": store.connection.execute(
            "SELECT artifact_id, payload_ref FROM artifacts ORDER BY artifact_id"
        ).fetchall(),
        "objects": store.connection.execute(
            "SELECT digest, media_type, size, content FROM objects ORDER BY digest"
        ).fetchall(),
    }


def _object_files(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for path in (root / "objects").glob("??/*"):
        if path.is_file() and not path.name.startswith(".") and path.suffix != ".tmp":
            files[path.parent.name + path.name] = path.read_bytes()
    return files


def _temporaries(root: Path) -> list[Path]:
    return [
        path
        for path in (root / "objects").rglob("*")
        if path.is_file() and (path.name.startswith(".object-") or path.suffix == ".tmp")
    ]


def _synchronous(store: PersistenceCoordinator) -> int:
    return int(store.connection.execute("PRAGMA synchronous").fetchone()[0])


def _is_commit(entry: tuple[str, Any]) -> bool:
    return entry[0] == "sql" and str(entry[1]).upper().startswith("COMMIT")


# ---- criterion 1: the coordinator's default stays durable ----------------------


def _check_durable_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None):
    for windows in (False, True):
        root = tmp_path / f"{mode}-{'windows' if windows else 'posix'}"
        store = _coordinator(root, mode)
        try:
            assert _synchronous(store) == 2, "a writable durable connection must run at FULL"
            _set_platform(monkeypatch, windows=windows)
            log = _spy(monkeypatch)
            _trace(store, log)
            commit = _commit("run-durable", 1, large="artifact")
            store.commit_process_result(*commit)
            store.connection.set_trace_callback(None)
            monkeypatch.undo()

            payload = commit[2][0]["payload"]
            assert len(payload) >= _limit()
            path = _digest_path(root / "objects", payload)
            assert path.is_file() and path.read_bytes() == payload
            fsyncs = [index for index, entry in enumerate(log) if entry[0] == "fsync"]
            replaces = [
                index
                for index, entry in enumerate(log)
                if entry[0] == "replace" and entry[1][1] == os.fspath(path)
            ]
            commits = [index for index, entry in enumerate(log) if _is_commit(entry)]
            dir_opens = [entry for entry in log if entry[0] == "open-dir"]
            assert len(replaces) == 1, log
            assert commits, "no COMMIT was traced"
            file_syncs = [
                index for index in fsyncs if log[index][1] == ("file", path.stat().st_ino)
            ]
            assert len(file_syncs) == 1 and file_syncs[0] < replaces[0], log
            dir_syncs = [index for index in fsyncs if log[index][1][0] == "dir"]
            if windows:
                assert dir_syncs == [] and dir_opens == [], log
            else:
                assert len(dir_syncs) == 1, log
                assert log[dir_syncs[0]][1][1] == path.parent.stat().st_ino
                assert dir_opens == [("open-dir", os.fspath(path.parent))], log
                assert replaces[0] < dir_syncs[0] < commits[-1], log
            assert [entry[1] for entry in log if entry[0] == "fsync"] == [
                log[index][1] for index in file_syncs + dir_syncs
            ], "the durable commit made an fsync beyond the file and its directory"
            assert _synchronous(store) == 2
            artifacts = list(store.iter_artifacts("run-durable"))
            assert [row["payload"] for row in artifacts] == [payload]
        finally:
            store.close()


def test_coordinator_without_the_argument_syncs_as_now_on_each_platform(tmp_path, monkeypatch):
    _check_durable_commit(tmp_path, monkeypatch, None)


def test_coordinator_in_the_durable_mode_syncs_as_now_on_each_platform(tmp_path, monkeypatch):
    _check_durable_commit(tmp_path, monkeypatch, "durable")


@pytest.mark.parametrize("mode", [None, "durable"], ids=["default", "durable"])
def test_writable_durable_connection_sets_synchronous_full_after_wal(tmp_path, monkeypatch, mode):
    if mode is not None:
        _coordinator_mode(mode)  # the parameter must exist before tracing starts
    statements = _trace_connections(monkeypatch)
    store = _coordinator(tmp_path, mode)
    try:
        monkeypatch.undo()
        upper = [statement.upper().replace(" ", "") for statement in statements]
        wal = [index for index, sql in enumerate(upper) if sql.startswith("PRAGMAJOURNAL_MODE=WAL")]
        sync = [
            index
            for index, sql in enumerate(upper)
            if sql.startswith("PRAGMASYNCHRONOUS=") or sql.startswith("PRAGMAMAIN.SYNCHRONOUS=")
        ]
        assert wal, statements
        assert sync, "the coordinator must set PRAGMA synchronous=FULL explicitly"
        assert sync[-1] > wal[-1], "synchronous must be set after journal_mode=WAL"
        assert upper[sync[-1]].split("=", 1)[1].strip("'\";") in {"FULL", "2"}, statements
        assert _synchronous(store) == 2
    finally:
        store.close()


# ---- criterion 2: the object store's default stays durable ---------------------


def _check_durable_put(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None) -> None:
    extra = {} if mode is None else _store_mode(mode)
    for windows in (False, True):
        root = tmp_path / f"{mode}-{'windows' if windows else 'posix'}" / "objects"
        store = ObjectStore(root, **extra)
        payload = f"durable put {windows} ".encode() * 512
        _set_platform(monkeypatch, windows=windows)
        log = _spy(monkeypatch)
        ref = store.put(payload)
        monkeypatch.undo()

        path = _digest_path(root, payload)
        assert store.get(ref) == payload
        fsyncs = [entry for entry in log if entry[0] == "fsync"]
        replace = next(index for index, entry in enumerate(log) if entry[0] == "replace")
        assert log[replace][1][1] == os.fspath(path)
        if windows:
            assert fsyncs == [("fsync", ("file", path.stat().st_ino))], log
            assert not [entry for entry in log if entry[0] == "open-dir"], log
        else:
            assert fsyncs == [
                ("fsync", ("file", path.stat().st_ino)),
                ("fsync", ("dir", path.parent.stat().st_ino)),
            ], log
            assert log.index(fsyncs[0]) < replace < log.index(fsyncs[1]), log
        assert log.index(fsyncs[0]) < replace


def test_object_store_without_the_argument_syncs_as_now_on_each_platform(tmp_path, monkeypatch):
    _check_durable_put(tmp_path, monkeypatch, None)


def test_object_store_with_the_switch_on_syncs_as_now_on_each_platform(tmp_path, monkeypatch):
    _check_durable_put(tmp_path, monkeypatch, "durable")


# ---- criterion 3: fast mode makes no sync -------------------------------------


@pytest.mark.parametrize("windows", [False, True], ids=["posix", "windows"])
def test_fast_coordinator_commits_and_purges_without_any_sync(tmp_path, monkeypatch, windows):
    store = _coordinator(tmp_path, "fast")
    try:
        assert _synchronous(store) == 0, "a writable fast connection must run at OFF"
        commits = _mixed("run-fast")
        _set_platform(monkeypatch, windows=windows)
        log = _spy(monkeypatch)
        _apply(store, commits)
        assert store.retention_purge("run-fast", {"compose"}) == 2
        monkeypatch.undo()

        assert [entry for entry in log if entry[0] == "fsync"] == [], log
        assert [entry for entry in log if entry[0] == "open-dir"] == [], log
        assert [entry for entry in log if entry[0] == "replace"], "no object file was written"
        assert _synchronous(store) == 0
        run = _read_run(store, "run-fast")
        assert len(run["events"]) == len(commits)
        assert len(run["artifacts"]) == len(commits)
        purged = [json.loads(row["payload"]) for row in run["artifacts"]]
        assert [row.get("raw_response") for row in purged if "raw_response" in row] == [
            "<purged-by-retention>",
            "<purged-by-retention>",
        ]
    finally:
        store.close()


@pytest.mark.parametrize("windows", [False, True], ids=["posix", "windows"])
def test_fast_coordinator_object_store_put_makes_no_sync(tmp_path, monkeypatch, windows):
    store = _coordinator(tmp_path, "fast")
    try:
        _set_platform(monkeypatch, windows=windows)
        log = _spy(monkeypatch)
        payload = b"through the coordinator's object store " * 64
        ref = store.object_store.put(payload)
        monkeypatch.undo()
        assert [entry for entry in log if entry[0] in ("fsync", "open-dir")] == [], log
        assert store.object_store.get(ref) == payload
    finally:
        store.close()


@pytest.mark.parametrize("windows", [False, True], ids=["posix", "windows"])
def test_object_store_with_the_switch_off_makes_no_sync_in_put(tmp_path, monkeypatch, windows):
    store = ObjectStore(tmp_path / "objects", **_store_mode("fast"))
    payload = b"fast put " * 512
    _set_platform(monkeypatch, windows=windows)
    log = _spy(monkeypatch)
    ref = store.put(payload)
    monkeypatch.undo()
    assert [entry for entry in log if entry[0] in ("fsync", "open-dir")] == [], log
    assert store.get(ref) == payload


# ---- criterion 4: fast mode keeps the temporary write and the rename -----------


def test_fast_put_writes_a_temporary_in_the_objects_directory_and_renames_it(tmp_path, monkeypatch):
    root = tmp_path / "objects"
    store = ObjectStore(root, **_store_mode("fast"))
    payload = b"renamed into place " * 256
    path = _digest_path(root, payload)
    log = _spy(monkeypatch)
    ref = store.put(payload)
    monkeypatch.undo()

    replaces = [entry[1] for entry in log if entry[0] == "replace"]
    assert len(replaces) == 1, log
    source, target = replaces[0]
    assert target == os.fspath(path)
    assert Path(source).parent == path.parent, "the temporary was not in the object's directory"
    assert Path(source) != path
    assert path.read_bytes() == payload
    assert store.get(ref) == payload
    assert _temporaries(tmp_path) == [], "a temporary file remained after put"


def test_fast_coordinator_commit_renames_each_large_object_into_place(tmp_path, monkeypatch):
    store = _coordinator(tmp_path, "fast")
    try:
        commit = _commit("run-rename", 1, large="artifact")
        payload = commit[2][0]["payload"]
        path = _digest_path(tmp_path / "objects", payload)
        log = _spy(monkeypatch)
        store.commit_process_result(*commit)
        monkeypatch.undo()
        targets = [entry[1] for entry in log if entry[0] == "replace"]
        assert [target for _, target in targets] == [os.fspath(path)], log
        assert Path(targets[0][0]).parent == path.parent
        assert path.read_bytes() == payload
        assert _temporaries(tmp_path) == []
    finally:
        store.close()


# ---- criterion 5: a read-only coordinator is untouched -------------------------


@pytest.mark.parametrize("mode", ["durable", "fast"])
def test_read_only_coordinator_sets_no_synchronous_and_writes_nothing(tmp_path, monkeypatch, mode):
    writer = _coordinator(tmp_path)
    try:
        _apply(writer, _mixed("run-ro"))
        writer.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        writer.close()

    def snapshot() -> dict[str, tuple[int, bytes]]:
        # SQLite's own WAL sidecars (-wal, -shm), which it creates to read a WAL
        # database read-only, are left out: the database file and the objects
        # are what the coordinator could write.
        return {
            os.fspath(path.relative_to(tmp_path)): (path.stat().st_mtime_ns, path.read_bytes())
            for path in sorted(tmp_path.rglob("*"))
            if path.is_file() and not path.name.endswith(("-wal", "-shm"))
        }

    before = snapshot()
    _coordinator_mode(mode)  # the parameter must exist before tracing starts
    statements = _trace_connections(monkeypatch)
    reader = _coordinator(tmp_path, mode, read_only=True)
    try:
        log = _spy(monkeypatch)
        run = _read_run(reader, "run-ro")
        assert len(run["events"]) == 6
        assert [entry for entry in log if entry[0] in ("fsync", "replace")] == []
    finally:
        reader.close()
        monkeypatch.undo()
    assert not [sql for sql in statements if "SYNCHRONOUS" in sql.upper()], statements
    assert snapshot() == before, "a read-only coordinator changed the workspace"


def test_read_only_coordinator_without_the_argument_sets_no_synchronous(tmp_path, monkeypatch):
    writer = _coordinator(tmp_path)
    writer.close()
    statements = _trace_connections(monkeypatch)
    reader = _coordinator(tmp_path, read_only=True)
    reader.close()
    monkeypatch.undo()
    assert not [sql for sql in statements if "SYNCHRONOUS" in sql.upper()], statements


# ---- criterion 6: the same bytes in both modes --------------------------------


def test_durable_and_fast_record_the_same_bytes_and_read_each_other(tmp_path):
    commits = _mixed("run-same")
    recorded: dict[str, dict[str, Any]] = {}
    runs: dict[str, dict[str, Any]] = {}
    for mode in ("durable", "fast"):
        store = _coordinator(tmp_path / mode, mode)
        try:
            _apply(store, commits)
            recorded[mode] = _rows(store)
            runs[mode] = _read_run(store, "run-same")
        finally:
            store.close()

    durable, fast = recorded["durable"], recorded["fast"]
    assert [row[2] for row in durable["events"]] == [row[2] for row in fast["events"]], (
        "the commit hashes differ between the modes"
    )
    assert durable == fast
    assert any(row[3] is None for row in durable["objects"]), "no payload was a file"
    assert any(row[3] is not None for row in durable["objects"]), "no payload was inline"
    files = _object_files(tmp_path / "durable")
    assert files, "no object file was written"
    assert files == _object_files(tmp_path / "fast")
    assert runs["durable"] == runs["fast"]

    for written, other in (("durable", "fast"), ("fast", "durable")):
        reopened = _coordinator(tmp_path / written, other)
        try:
            assert _read_run(reopened, "run-same") == runs[written]
            reopened.commit_process_result(*_commit("run-same", 7))
            assert len(list(reopened.iter_events("run-same"))) == 7
        finally:
            reopened.close()


# ---- criterion 7: a process crash in fast mode loses no committed object --------


_CHILD = textwrap.dedent(
    """
    import inspect, json, os, signal, sys
    from pathlib import Path

    sys.path.insert(0, sys.argv[2])
    import test_fast_durability_mode as helpers

    root = Path(sys.argv[1])
    store = helpers._coordinator(root, "fast")
    assert int(store.connection.execute("PRAGMA synchronous").fetchone()[0]) == 0
    commits = helpers._mixed("run-crash") + [
        helpers._commit("run-crash", 7, large="artifact"),
        helpers._commit("run-crash", 8),
    ]
    helpers._apply(store, commits)
    print(json.dumps({"committed": len(commits)}), flush=True)
    if hasattr(signal, "SIGKILL"):
        os.kill(os.getpid(), signal.SIGKILL)
    os._exit(17)
    """
)


def test_fast_store_killed_mid_life_keeps_every_committed_object(tmp_path):
    root = tmp_path / "store"
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    tests_dir = Path(__file__).resolve().parent
    result = subprocess.run(
        [sys.executable, str(script), str(root), str(tests_dir)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    killed = -signal.SIGKILL if hasattr(signal, "SIGKILL") else 17
    assert result.returncode == killed, (result.returncode, result.stdout, result.stderr)
    reported = json.loads(result.stdout.strip().splitlines()[-1])
    committed = reported["committed"]
    assert committed == 8

    store = _coordinator(root)
    try:
        assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        run = _read_run(store, "run-crash")
        assert len(run["events"]) == committed
        assert [version for version, _ in run["states"]] == list(range(1, committed + 1))
        assert len(run["artifacts"]) == committed
        assert run["latest"] is not None and run["latest"][0] == committed

        digests = {
            str(row[0]): row
            for row in store.connection.execute(
                "SELECT digest, media_type, size, content FROM objects"
            )
        }
        refs = {
            str(row[0])
            for table in ("events", "states", "artifacts")
            for row in store.connection.execute(f"SELECT payload_ref FROM {table}")
        }
        file_backed = 0
        for ref in refs:
            assert ref in digests, f"a committed row names object {ref}, which has no row"
            data = store._read_object(ref)
            assert hashlib.sha256(data).hexdigest() == ref
            if digests[ref][3] is None:
                file_backed += 1
                path = root / "objects" / ref[:2] / ref[2:]
                assert path.is_file(), f"committed object {ref} has no file"
                assert hashlib.sha256(path.read_bytes()).hexdigest() == ref
        assert file_backed >= 4, "the crash run stored too few payloads as files"
    finally:
        store.close()


# ---- criterion 8: the docstrings name the argument ------------------------------


@pytest.mark.parametrize(
    ("cls", "known"),
    [(ObjectStore, _STORE_KNOWN), (PersistenceCoordinator, _COORDINATOR_KNOWN)],
    ids=["ObjectStore", "PersistenceCoordinator"],
)
def test_docstrings_name_the_new_argument_and_what_fast_mode_skips(cls, known):
    parameter = _new_parameter(cls, known)
    text = " ".join(filter(None, [inspect.getdoc(cls), inspect.getdoc(cls.__init__)]))
    assert parameter.name in text, f"{cls.__name__}'s docstring does not name {parameter.name}"
    assert "fsync" in text.lower() or "sync" in text.lower()
    if cls is PersistenceCoordinator:
        assert "synchronous" in text.lower(), "the coordinator's docstring does not name the PRAGMA"
