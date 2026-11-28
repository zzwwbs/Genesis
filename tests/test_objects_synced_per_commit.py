"""Small payloads live in ``objects.content``; large ones stay synced files (d23).

Issue #42 (milestone performance-2, slice ``objects-synced-per-commit``). A
process-result commit stores each event, state and artifact payload under a
size limit inline, in the transaction that names it, so it costs no file or
directory fsync. Payloads at or above the limit stay content-addressed files,
fsynced (file, then directory) before that transaction's ``COMMIT``. Nothing
recorded changes: hashes, digests and bytes are the same either way.

The limit is "one named constant in ``persistence.py``" whose name the Issue
leaves to the Developer, so the tests find it as the one integer constant the
module gains (``_limit_name``) and force it with ``monkeypatch``.

Everything goes through the entry points the Issue names:
``PersistenceCoordinator.commit_process_result`` and its readers
(``iter_events``, ``iter_state_history``, ``iter_artifacts``, ``latest_state``,
``_read_object``), ``ObjectStore.cleanup_orphans``, ``unreferenced_objects``,
``backup_to``, ``GenesisService.doctor`` and ``tools/export_evidence.objs``.
The new module names are looked up inside each test, so the file collects on a
base that has none of them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from genesis.persistence import PersistenceCoordinator
from genesis.state_encoding import canonical_bytes

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "schema11_workspace"

# The integer constants genesis.persistence held at schema 11. The size limit is
# the one it gains.
_BASE_INT_CONSTANTS = frozenset({"_CHAIN_CACHE_LIMIT", "_SCHEMA_VERSION"})

Commit = tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]


# ---- helpers ------------------------------------------------------------------


def _limit_name() -> str:
    from genesis import persistence, state_encoding

    candidates = sorted(
        name
        for name, value in vars(persistence).items()
        if isinstance(value, int)
        and not isinstance(value, bool)
        and name.isupper()
        and name not in _BASE_INT_CONSTANTS
        and not hasattr(state_encoding, name)
    )
    if len(candidates) > 1:
        named = [name for name in candidates if "INLINE" in name]
        if len(named) == 1:
            candidates = named
    assert len(candidates) == 1, (
        "criterion 4: genesis.persistence must hold one named integer constant for the "
        f"inline size limit; new integer constants found: {candidates}"
    )
    return candidates[0]


def _limit() -> int:
    from genesis import persistence

    value = getattr(persistence, _limit_name())
    assert isinstance(value, int)
    return value


def _force_limit(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    from genesis import persistence

    monkeypatch.setattr(persistence, _limit_name(), value)


def _store(root: Path, *, read_only: bool = False) -> PersistenceCoordinator:
    return PersistenceCoordinator(root / "genesis.db", root / "objects", read_only=read_only)


def _object_files(root: Path) -> dict[str, bytes]:
    """Every stored object file under a workspace's object root, by digest."""
    files: dict[str, bytes] = {}
    objects = root / "objects"
    if not objects.is_dir():
        return files
    for path in objects.glob("??/*"):
        if path.is_file() and not path.name.startswith(".") and path.suffix != ".tmp":
            files[path.parent.name + path.name] = path.read_bytes()
    return files


def _temporaries(root: Path) -> list[Path]:
    return [path for path in (root / "objects").rglob(".object-*") if path.is_file()]


def _inline_digests(store: PersistenceCoordinator) -> set[str]:
    return {
        str(row[0])
        for row in store.connection.execute("SELECT digest FROM objects WHERE content IS NOT NULL")
    }


def _file_backed_digests(store: PersistenceCoordinator) -> set[str]:
    return {
        str(row[0])
        for row in store.connection.execute("SELECT digest FROM objects WHERE content IS NULL")
    }


def _payload_refs(store: PersistenceCoordinator) -> set[str]:
    refs: set[str] = set()
    for table in ("events", "states", "artifacts"):
        refs.update(
            str(row[0]) for row in store.connection.execute(f"SELECT payload_ref FROM {table}")
        )
    return refs


def _object_digests(store: PersistenceCoordinator) -> set[str]:
    return {str(row[0]) for row in store.connection.execute("SELECT digest FROM objects")}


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
            "SELECT digest, media_type, size FROM objects ORDER BY digest"
        ).fetchall(),
    }


def _read_run(store: PersistenceCoordinator, run_id: str) -> dict[str, Any]:
    """A run as its readers return it, every object read and verified."""
    latest = store.latest_state(run_id)
    return {
        "events": list(store.iter_events(run_id)),
        "states": list(store.iter_state_history(run_id)),
        "artifacts": list(store.iter_artifacts(run_id)),
        "latest": latest,
    }


def _run_ids(store: PersistenceCoordinator) -> list[str]:
    return sorted(
        {
            str(row[0])
            for table in ("events", "states", "artifacts")
            for row in store.connection.execute(f"SELECT run_id FROM {table}")
        }
    )


def _assert_every_committed_ref_reads(store: PersistenceCoordinator) -> None:
    """Every payload_ref of every committed row names an object that verifies."""
    digests = _object_digests(store)
    for ref in _payload_refs(store):
        assert ref in digests, f"a committed row names object {ref}, which has no objects row"
        data = store._read_object(ref)
        assert hashlib.sha256(data).hexdigest() == ref
    for run_id in _run_ids(store):
        _read_run(store, run_id)


def _state_payload(run_id: str, version: int, *, filler: str = "", agents: int = 4) -> bytes:
    return canonical_bytes(
        {
            "run": run_id,
            "round": version,
            "population": {
                f"agent-{index}": {"score": index * version, "note": f"r{version}"}
                for index in range(agents)
            },
            "filler": filler,
        }
    )


def _commit(
    run_id: str,
    version: int,
    *,
    tag: str = "",
    large: str | None = None,
    size: int = 0,
) -> Commit:
    """One process result. ``large`` names the part made ``size`` bytes or more."""
    event: dict[str, Any] = {
        "event_id": f"{run_id}-event-{version}{tag}",
        "run_id": run_id,
        "kind": "process_completed",
        "process_id": "react",
        "phase": version,
    }
    if large == "event":
        event["blob"] = "e" * size
    state_filler = "s" * size if large == "state" else ""
    artifact_payload = json.dumps(
        {"round": version, "run": run_id, "tag": tag, "text": f"answer {version}"},
        sort_keys=True,
    ).encode()
    if large == "artifact":
        artifact_payload = json.dumps(
            {"round": version, "run": run_id, "tag": tag, "blob": "a" * size}, sort_keys=True
        ).encode()
    return (
        event,
        {
            "run_id": run_id,
            "state_version": version,
            "payload": _state_payload(run_id, version, filler=state_filler),
        },
        [
            {
                "artifact_id": f"{run_id}-artifact-{version}{tag}",
                "run_id": run_id,
                "payload": artifact_payload,
            }
        ],
    )


def _sequence(run_id: str, count: int) -> list[Commit]:
    return [_commit(run_id, version) for version in range(1, count + 1)]


def _mixed_sequence(run_id: str, limit: int) -> list[Commit]:
    """Small commits, with one large artifact, one large state and one large event."""
    big = max(limit, 1) + 64
    return [
        _commit(run_id, 1),
        _commit(run_id, 2, large="artifact", size=big),
        _commit(run_id, 3),
        _commit(run_id, 4, large="state", size=big),
        _commit(run_id, 5),
        _commit(run_id, 6, large="event", size=big),
        _commit(run_id, 7),
    ]


def _apply(store: PersistenceCoordinator, commits: list[Commit]) -> None:
    for event, state, artifacts in commits:
        store.commit_process_result(event, state, artifacts)


@contextmanager
def _recorder(store: PersistenceCoordinator) -> Iterator[list[tuple[str, Any, Any]]]:
    """Record os.fsync calls and the SQL statements of ``store``, in one order.

    An fsync is logged as ("fsync", "file" | "dir" | "other", (st_dev, st_ino));
    a statement as ("sql", text, None).
    """
    log: list[tuple[str, Any, Any]] = []
    real_fsync = os.fsync

    def spy(fd: int) -> None:
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            kind = "dir"
        elif stat.S_ISREG(info.st_mode):
            kind = "file"
        else:
            kind = "other"
        log.append(("fsync", kind, (info.st_dev, info.st_ino)))
        real_fsync(fd)

    def trace(statement: str) -> None:
        log.append(("sql", statement.strip(), None))

    os.fsync = spy  # type: ignore[assignment]
    store.connection.set_trace_callback(trace)
    try:
        yield log
    finally:
        store.connection.set_trace_callback(None)
        os.fsync = real_fsync


def _is_commit(entry: tuple[str, Any, Any]) -> bool:
    return entry[0] == "sql" and str(entry[1]).upper().startswith("COMMIT")


def _identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def _object_path(root: Path, digest: str) -> Path:
    return root / "objects" / digest[:2] / digest[2:]


# ---- criterion 1: schema 12 and the migration of a schema-11 workspace ----------


def test_fresh_workspace_opens_at_schema_12_with_a_nullable_content_column(tmp_path):
    store = _store(tmp_path)
    try:
        assert store.connection.execute("PRAGMA user_version").fetchone() == (12,)
        assert store.schema_version() == 12
        assert store.current_schema_version == 12
        columns = {
            row[1]: (str(row[2]).upper(), row[3])
            for row in store.connection.execute("PRAGMA table_info(objects)")
        }
        assert "content" in columns, "objects has no content column"
        assert columns["content"] == ("BLOB", 0), "objects.content must be a nullable BLOB"
    finally:
        store.close()


def test_schema_11_workspace_migrates_in_place_and_reads_every_object_from_its_file(tmp_path):
    """A workspace the schema-11 code wrote (the fixture) opens, migrates and reads."""
    expected = json.loads((FIXTURE / "expected.json").read_text())
    root = tmp_path / "workspace"
    root.mkdir()
    # The fixture's database is kept as the SQL dump of the file the schema-11
    # code wrote (a .db file is never committed); rebuilt, it is that database.
    raw = sqlite3.connect(root / "genesis.db")
    raw.executescript((FIXTURE / "genesis.sql").read_text())
    assert raw.execute("PRAGMA user_version").fetchone() == (11,)
    raw.close()
    shutil.copytree(FIXTURE / "objects", root / "objects")
    before = _object_files(root)

    store = _store(root)
    try:
        assert store.connection.execute("PRAGMA user_version").fetchone() == (12,)
        run_id = expected["run_id"]
        rows = _rows(store)
        assert [list(row) for row in rows["events"]] == expected["rows"]["events"]
        assert [list(row[1:]) for row in rows["states"]] == expected["rows"]["states"]
        assert [list(row) for row in rows["artifacts"]] == expected["rows"]["artifacts"]
        # Migration adds the column only: every existing object stays a file.
        assert _inline_digests(store) == set()
        assert list(store.iter_events(run_id)) == expected["events"]
        assert [
            [version, state] for version, state in store.iter_state_history(run_id)
        ] == expected["state_history"]
        latest = store.latest_state(run_id)
        assert latest is not None
        assert [latest[0], latest[1].hex(), latest[2]] == expected["latest_state"]
        assert [
            {
                "artifact_id": row["artifact_id"],
                "payload": row["payload"].hex(),
                "media_type": row["media_type"],
                "size": row["size"],
            }
            for row in store.iter_artifacts(run_id)
        ] == expected["artifacts"]
    finally:
        store.close()
    assert _object_files(root) == before, "the migration added, removed or changed object files"

    reopened = _store(root)
    try:
        assert reopened.schema_version() == 12
        assert list(reopened.iter_events(expected["run_id"])) == expected["events"]
    finally:
        reopened.close()


# ---- criteria 2 and 3: where a payload is stored, and that it reads the same ----


def test_small_payloads_are_stored_inline_and_write_no_object_file(tmp_path, monkeypatch):
    limit = _limit()
    commits = _sequence("run-small", 5)
    for event, state, artifacts in commits:
        assert len(PersistenceCoordinator._event_bytes(event)) < limit
        assert len(state["payload"]) < limit
        assert all(len(artifact["payload"]) < limit for artifact in artifacts)

    inline_root = tmp_path / "inline"
    inline = _store(inline_root)
    try:
        for event, state, artifacts in commits:
            files_before = _object_files(inline_root)
            objects_before = _object_digests(inline)
            inline.commit_process_result(event, state, artifacts)
            new_objects = _object_digests(inline) - objects_before
            assert new_objects, "the commit recorded no new object"
            assert new_objects <= _inline_digests(inline), (
                "a new object under the limit was not stored in objects.content"
            )
            assert _object_files(inline_root) == files_before, (
                "a commit of payloads under the limit wrote a file under the object root"
            )
        inline_view = _read_run(inline, "run-small")
    finally:
        inline.close()

    _force_limit(monkeypatch, 0)
    file_root = tmp_path / "files"
    files = _store(file_root)
    try:
        _apply(files, commits)
        assert _inline_digests(files) == set()
        assert set(_object_files(file_root)) == _object_digests(files)
        file_view = _read_run(files, "run-small")
    finally:
        files.close()

    assert inline_view == file_view


def test_read_only_coordinator_reads_inline_objects_without_writing(tmp_path):
    root = tmp_path / "workspace"
    writer = _store(root)
    try:
        _apply(writer, _sequence("run-ro", 3))
        assert _inline_digests(writer), "no object was stored inline"
        expected = _read_run(writer, "run-ro")
    finally:
        writer.close()
    database = root / "genesis.db"
    before = (database.read_bytes(), _object_files(root))

    reader = _store(root, read_only=True)
    try:
        assert _read_run(reader, "run-ro") == expected
        wal = root / "genesis.db-wal"
        # SQLite may create the WAL file for a reader; no frame is ever written to it.
        assert not wal.exists() or wal.stat().st_size == 0
    finally:
        reader.close()
    assert (database.read_bytes(), _object_files(root)) == before


@pytest.mark.parametrize("offset", [0, 1], ids=["at-limit", "above-limit"])
def test_artifact_at_or_above_the_limit_is_a_file_with_content_null(tmp_path, offset):
    limit = _limit()
    assert limit > 0
    big = b"A" * (limit + offset)
    under = b"u" * (limit - 1)
    store = _store(tmp_path)
    try:
        store.commit_process_result(
            {"event_id": "event-1", "run_id": "run-1", "kind": "completed"},
            {"run_id": "run-1", "state_version": 1, "payload": _state_payload("run-1", 1)},
            [
                {"artifact_id": "artifact-big", "run_id": "run-1", "payload": big},
                {"artifact_id": "artifact-under", "run_id": "run-1", "payload": under},
            ],
        )
        big_digest = hashlib.sha256(big).hexdigest()
        under_digest = hashlib.sha256(under).hexdigest()
        assert big_digest in _file_backed_digests(store)
        assert big_digest not in _inline_digests(store)
        assert _object_path(tmp_path, big_digest).read_bytes() == big
        assert under_digest in _inline_digests(store)
        assert not _object_path(tmp_path, under_digest).exists()
        payloads = {row["artifact_id"]: row["payload"] for row in store.iter_artifacts("run-1")}
        assert payloads == {"artifact-big": big, "artifact-under": under}
    finally:
        store.close()


@pytest.mark.parametrize("part", ["state", "event"])
def test_state_or_event_at_or_above_the_limit_is_a_file_and_reads_back(tmp_path, part):
    limit = _limit()
    event, state, artifacts = _commit("run-big", 1, large=part, size=limit)
    store = _store(tmp_path)
    try:
        store.commit_process_result(event, state, artifacts)
        column = "states" if part == "state" else "events"
        (digest,) = store.connection.execute(f"SELECT payload_ref FROM {column}").fetchone()
        assert digest in _file_backed_digests(store)
        assert _object_path(tmp_path, digest).is_file()
        latest = store.latest_state("run-big")
        assert latest is not None and latest[1] == state["payload"]
        assert list(store.iter_events("run-big")) == [event]
        (artifact_digest,) = store.connection.execute(
            "SELECT payload_ref FROM artifacts"
        ).fetchone()
        assert artifact_digest in _inline_digests(store)
    finally:
        store.close()


# ---- criterion 4: one named limit ------------------------------------------------


def test_the_size_limit_is_one_named_positive_integer_constant():
    limit = _limit()
    assert limit > 0
    # Ordinary payloads of a commit fall under it.
    event, state, artifacts = _commit("run-ordinary", 3)
    assert len(PersistenceCoordinator._event_bytes(event)) < limit
    assert len(state["payload"]) < limit
    assert all(len(artifact["payload"]) < limit for artifact in artifacts)


# ---- criterion 5: an inline object is verified like a file -------------------------


@pytest.mark.parametrize(
    ("part", "corruption"),
    [
        ("artifact", "bytes"),
        ("artifact", "size"),
        ("state", "bytes"),
        ("event", "bytes"),
    ],
)
def test_corrupted_inline_object_fails_the_integrity_check(tmp_path, part, corruption):
    store = _store(tmp_path)
    _apply(store, _sequence("run-c", 1))
    table = {"artifact": "artifacts", "state": "states", "event": "events"}[part]
    (digest,) = store.connection.execute(f"SELECT payload_ref FROM {table}").fetchone()
    assert digest in _inline_digests(store), f"the {part} object was not stored inline"
    (content,) = store.connection.execute(
        "SELECT content FROM objects WHERE digest = ?", (digest,)
    ).fetchone()
    content = bytes(content)
    if corruption == "bytes":
        damaged = bytes([content[0] ^ 0x01]) + content[1:]
    else:
        damaged = content[:-1]
    store.close()
    raw = sqlite3.connect(tmp_path / "genesis.db")
    raw.execute("UPDATE objects SET content = ? WHERE digest = ?", (damaged, digest))
    raw.commit()
    raw.close()

    reopened = _store(tmp_path)
    try:
        with pytest.raises(ValueError, match=f"integrity check failed for object {digest}"):
            if part == "artifact":
                reopened.list_artifacts("run-c")
            elif part == "state":
                reopened.latest_state("run-c")
            else:
                reopened.list_events("run-c")
        with pytest.raises(ValueError, match=f"integrity check failed for object {digest}"):
            reopened._read_object(digest)
    finally:
        reopened.close()


# ---- criterion 5a: doctor() and export_evidence.objs() ------------------------------


def test_doctor_inspects_and_verifies_inline_objects(tmp_path):
    from genesis.service import GenesisService

    service = GenesisService(tmp_path / "workspace")
    try:
        store = service.persistence
        _apply(store, _sequence("run-doctor", 2))
        limit = _limit()
        _apply(store, [_commit("run-doctor", 3, large="artifact", size=limit + 10)])
        inline = _inline_digests(store)
        assert inline, "no object was stored inline"
        files = _object_files(store.object_store.root.parent)
        assert files, "the large artifact was not stored as a file"
        assert not inline & set(files)

        report = service.doctor()
        assert report["checks"]["objects_inspected"] == len(files) + len(inline)
        assert report["checks"]["object_integrity_failures"] == 0

        victim = sorted(inline)[0]
        (content,) = store.connection.execute(
            "SELECT content FROM objects WHERE digest = ?", (victim,)
        ).fetchone()
        content = bytes(content)
        store.connection.execute(
            "UPDATE objects SET content = ? WHERE digest = ?",
            (bytes([content[0] ^ 0x01]) + content[1:], victim),
        )
        damaged = service.doctor()
        assert damaged["checks"]["objects_inspected"] == len(files) + len(inline)
        assert damaged["checks"]["object_integrity_failures"] == 1
        assert damaged["status"] == "degraded"
    finally:
        service.close()


def _export_evidence_module(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / "export_evidence.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_evidence_objs_reads_an_inline_object_as_it_reads_a_file(tmp_path, monkeypatch):
    value = {"artifact": "chosen headline", "score": 3, "tags": ["a", "b"]}
    payload = json.dumps(value, sort_keys=True).encode()
    digest = hashlib.sha256(payload).hexdigest()
    commit = (
        {"event_id": "event-1", "run_id": "run-1", "kind": "completed"},
        {"run_id": "run-1", "state_version": 1, "payload": _state_payload("run-1", 1)},
        [{"artifact_id": "artifact-1", "run_id": "run-1", "payload": payload}],
    )

    inline_workspace = tmp_path / "inline"
    store = _store(inline_workspace / ".genesis")
    _apply(store, [commit])
    assert digest in _inline_digests(store)
    store.close()

    monkeypatch.setattr(sys, "path", list(sys.path))
    module = _export_evidence_module("export_evidence_under_test")
    monkeypatch.setattr(module, "WORKSPACE", inline_workspace)
    from_inline = module.objs(digest)

    _force_limit(monkeypatch, 0)
    file_workspace = tmp_path / "files"
    store = _store(file_workspace / ".genesis")
    _apply(store, [commit])
    assert digest in _file_backed_digests(store)
    store.close()
    monkeypatch.setattr(module, "WORKSPACE", file_workspace)
    from_file = module.objs(digest)

    assert from_file == value
    assert from_inline == from_file


# ---- criterion 6: no fsync for payloads under the limit ----------------------------


def test_commit_of_payloads_under_the_limit_makes_no_fsync(tmp_path):
    store = _store(tmp_path)
    try:
        _apply(store, _sequence("run-sync", 1))
        objects_before = _object_digests(store)
        with _recorder(store) as log:
            _apply(store, [_commit("run-sync", 2)])
        assert len(_object_digests(store) - objects_before) == 3
        fsyncs = [entry for entry in log if entry[0] == "fsync"]
        assert fsyncs == [], f"{len(fsyncs)} fsync calls for a commit of small payloads"
    finally:
        store.close()


def test_commit_with_the_limit_forced_to_zero_makes_two_fsyncs_per_new_object(
    tmp_path, monkeypatch
):
    _force_limit(monkeypatch, 0)
    store = _store(tmp_path)
    try:
        _apply(store, _sequence("run-sync", 1))
        objects_before = _object_digests(store)
        with _recorder(store) as log:
            _apply(store, [_commit("run-sync", 2)])
        new_objects = _object_digests(store) - objects_before
        assert len(new_objects) == 3
        kinds = [entry[1] for entry in log if entry[0] == "fsync"]
        assert kinds.count("file") == 3
        assert kinds.count("dir") == 3
        assert len(kinds) == 6
    finally:
        store.close()


# ---- criterion 7: a large object is synced before the COMMIT that names it ---------


@pytest.mark.parametrize("part", ["artifact", "state", "event"])
def test_large_object_file_and_directory_fsync_precede_the_commit(tmp_path, part):
    limit = _limit()
    store = _store(tmp_path)
    try:
        _apply(store, _sequence("run-order", 1))
        with _recorder(store) as log:
            _apply(store, [_commit("run-order", 2, large=part, size=limit + 32)])
        table = {"artifact": "artifacts", "state": "states", "event": "events"}[part]
        key = {"artifact": "artifact_id", "state": "state_version", "event": "event_id"}[part]
        (digest,) = store.connection.execute(
            f"SELECT payload_ref FROM {table} ORDER BY {key} DESC LIMIT 1"
        ).fetchone()
        assert digest in _file_backed_digests(store)
        path = _object_path(tmp_path, digest)

        commits = [index for index, entry in enumerate(log) if _is_commit(entry)]
        assert commits, "the commit ran no COMMIT statement"
        commit_at = commits[-1]
        fsyncs = [(index, entry) for index, entry in enumerate(log) if entry[0] == "fsync"]
        assert len(fsyncs) == 2, (
            f"expected the large object's file and directory fsync only, got {len(fsyncs)}"
        )
        (file_at, file_entry), (dir_at, dir_entry) = fsyncs
        assert file_entry[1] == "file" and file_entry[2] == _identity(path)
        assert dir_entry[1] == "dir" and dir_entry[2] == _identity(path.parent)
        assert file_at < dir_at < commit_at
    finally:
        store.close()


# ---- criterion 8: a hard stop at each point of a commit -----------------------------

_STOPPED = 17


# The child: open the workspace, arm the stop for one point, run the commit. It
# is a fresh interpreter, so the stop skips every cleanup the way a crash does.
_CHILD = """
import json, os, stat, sys
from pathlib import Path
from genesis.persistence import PersistenceCoordinator

root, point, spec = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
event = spec["event"]
state = {**spec["state"], "payload": bytes.fromhex(spec["state"]["payload"])}
artifacts = [{**item, "payload": bytes.fromhex(item["payload"])} for item in spec["artifacts"]]
store = PersistenceCoordinator(root / "genesis.db", root / "objects")
if point.startswith("a-"):
    real_fsync = os.fsync

    def stop_at_file_fsync(fd):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            os._exit(STOPPED)
        real_fsync(fd)

    os.fsync = stop_at_file_fsync
elif point.startswith(("b-", "c-")):
    word = "BEGIN" if point.startswith("b-") else "COMMIT"

    def stop_at(statement):
        if statement.strip().upper().startswith(word):
            os._exit(STOPPED)

    store.connection.set_trace_callback(stop_at)
store.commit_process_result(event, state, artifacts)
if point.startswith("d-"):
    os._exit(STOPPED)
os._exit(3)
"""


def _run_in_child(root: Path, point: str, commit: Commit, scratch: Path) -> None:
    """Run ``commit`` in a child process that stops hard at ``point``."""
    event, state, artifacts = commit
    spec = scratch / "commit.json"
    spec.write_text(
        json.dumps(
            {
                "event": event,
                "state": {**state, "payload": state["payload"].hex()},
                "artifacts": [{**item, "payload": item["payload"].hex()} for item in artifacts],
            }
        )
    )
    script = scratch / "child.py"
    script.write_text(_CHILD.replace("STOPPED", str(_STOPPED)))
    result = subprocess.run(
        [sys.executable, str(script), str(root), point, str(spec)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == _STOPPED, (
        f"the commit never reached point {point} (exit {result.returncode}):\n{result.stderr}"
    )


def _interrupted_commits(limit: int) -> tuple[Commit, Commit]:
    """A first commit, and a second with inline event/state and a file artifact."""
    return _commit("run-crash", 1), _commit("run-crash", 2, large="artifact", size=limit + 128)


def _assert_second_commit_stored(store: PersistenceCoordinator, root: Path, second: Commit):
    event, state, artifacts = second
    (event_ref,) = store.connection.execute(
        "SELECT payload_ref FROM events WHERE event_id = ?", (event["event_id"],)
    ).fetchone()
    (state_ref,) = store.connection.execute(
        "SELECT payload_ref FROM states WHERE run_id = ? AND state_version = ?",
        (state["run_id"], state["state_version"]),
    ).fetchone()
    (artifact_ref,) = store.connection.execute(
        "SELECT payload_ref FROM artifacts WHERE artifact_id = ?",
        (artifacts[0]["artifact_id"],),
    ).fetchone()
    inline = _inline_digests(store)
    assert event_ref in inline and state_ref in inline
    assert artifact_ref in _file_backed_digests(store)
    assert _object_path(root, artifact_ref).read_bytes() == artifacts[0]["payload"]
    assert store.latest_state("run-crash") == (2, state["payload"], "application/octet-stream")
    assert list(store.iter_events("run-crash"))[-1] == event
    payloads = {row["artifact_id"]: row["payload"] for row in store.iter_artifacts("run-crash")}
    assert payloads[artifacts[0]["artifact_id"]] == artifacts[0]["payload"]


@pytest.mark.parametrize(
    "point",
    ["a-before-file-fsync", "b-before-begin", "c-before-commit", "d-after-commit"],
)
def test_hard_stop_during_a_commit_never_leaves_a_row_naming_a_missing_object(tmp_path, point):
    limit = _limit()
    first, second = _interrupted_commits(limit)
    large = second[2][0]["payload"]
    large_digest = hashlib.sha256(large).hexdigest()

    reference_root = tmp_path / "reference"
    reference = _store(reference_root)
    _apply(reference, [first, second])
    expected_rows = _rows(reference)
    reference.close()

    root = tmp_path / "workspace"
    store = _store(root)
    _apply(store, [first])
    objects_before = sorted(
        store.connection.execute("SELECT digest, content IS NOT NULL FROM objects").fetchall()
    )
    rows_before = _rows(store)
    store.close()

    _run_in_child(root, point, second, tmp_path)

    store = _store(root)
    try:
        _assert_every_committed_ref_reads(store)
        if point.startswith("d-"):
            assert _rows(store) == expected_rows
            _assert_second_commit_stored(store, root, second)
            return
        # Nothing of the interrupted commit is recorded, inline objects included.
        assert _rows(store) == rows_before
        assert (
            sorted(
                store.connection.execute(
                    "SELECT digest, content IS NOT NULL FROM objects"
                ).fetchall()
            )
            == objects_before
        )
        assert store.state_versions("run-crash") == [1]
        assert large_digest not in _payload_refs(store)
        if point.startswith("a-"):
            assert _temporaries(root), "no temporary file was left at the stop"
            assert store.object_store.cleanup_orphans() >= 1
            assert _temporaries(root) == []
            assert not _object_path(root, large_digest).exists()
        if point.startswith("b-"):
            assert _object_path(root, large_digest).read_bytes() == large
            orphans = {digest for digest, _size in store.unreferenced_objects(grace_seconds=0)}
            assert large_digest in orphans

        # Retrying the same commit succeeds and records what an uninterrupted one does.
        store.commit_process_result(*second)
        assert _rows(store) == expected_rows
        _assert_second_commit_stored(store, root, second)
        _assert_every_committed_ref_reads(store)
    finally:
        store.close()


# ---- criterion 9: a power loss loses only what was not synced ----------------------


def test_power_loss_after_each_commit_keeps_every_committed_object(tmp_path):
    limit = _limit()
    root = tmp_path / "workspace"
    store = _store(root)
    commits = _mixed_sequence("run-power", limit)
    named_by: dict[str, int] = {}
    commit_positions: list[int] = []
    with _recorder(store) as log:
        for index, (event, state, artifacts) in enumerate(commits):
            refs_before = _payload_refs(store)
            store.commit_process_result(event, state, artifacts)
            commit_positions.append(max(i for i, entry in enumerate(log) if _is_commit(entry)))
            for digest in _payload_refs(store) - refs_before:
                named_by.setdefault(digest, index)
    inline = _inline_digests(store)
    assert inline, "no payload of the sequence was stored inline"
    assert _file_backed_digests(store), "no payload of the sequence was stored as a file"
    expected = _read_run(store, "run-power")
    store.close()

    file_syncs = [(i, entry[2]) for i, entry in enumerate(log) if entry[:2] == ("fsync", "file")]
    dir_syncs = [(i, entry[2]) for i, entry in enumerate(log) if entry[:2] == ("fsync", "dir")]
    lost = []
    for path in (root / "objects").rglob("*"):
        if not path.is_file():
            continue
        digest = path.parent.name + path.name
        deadline = commit_positions[named_by[digest]] if digest in named_by else len(log)
        synced = [i for i, identity in file_syncs if identity == _identity(path) and i < deadline]
        durable = bool(synced) and any(
            synced[0] < i < deadline and identity == _identity(path.parent)
            for i, identity in dir_syncs
        )
        if not durable:
            lost.append(path)
    for path in lost:
        path.unlink()

    reopened = _store(root)
    try:
        _assert_every_committed_ref_reads(reopened)
        assert _read_run(reopened, "run-power") == expected
    finally:
        reopened.close()


# ---- criteria 10 and 11: the same record either way, and a backup that carries it ---


def test_default_and_zero_limit_workspaces_record_identical_rows_and_bytes(tmp_path, monkeypatch):
    limit = _limit()
    commits = [
        *_mixed_sequence("run-a", limit),
        *_sequence("run-b", 4),
        *[_commit("run-a", version) for version in range(8, 12)],
    ]

    default_store = _store(tmp_path / "default")
    _apply(default_store, commits)
    assert _inline_digests(default_store), "the default limit stored nothing inline"

    _force_limit(monkeypatch, 0)
    zero_store = _store(tmp_path / "zero")
    _apply(zero_store, commits)
    assert _inline_digests(zero_store) == set()
    try:
        rows = _rows(default_store)
        assert rows == _rows(zero_store)
        # The sequence exercises the patch form, whose digests name patch bytes.
        assert "patch" in {row[4] for row in rows["events"]} | {row[3] for row in rows["states"]}
        for digest, _media, _size in _rows(default_store)["objects"]:
            assert default_store._read_object(digest) == zero_store._read_object(digest)
        for run_id in ("run-a", "run-b"):
            assert _read_run(default_store, run_id) == _read_run(zero_store, run_id)
    finally:
        default_store.close()
        zero_store.close()


def test_backup_of_a_workspace_with_inline_objects_restores_every_byte(tmp_path):
    limit = _limit()
    source_root = tmp_path / "source"
    store = _store(source_root)
    try:
        _apply(store, _mixed_sequence("run-backup", limit))
        assert _inline_digests(store), "nothing was stored inline"
        expected = _read_run(store, "run-backup")
        expected_rows = _rows(store)
        target = store.backup_to(tmp_path / "backup" / "genesis.db")
        objects_backup = PersistenceCoordinator.objects_backup_path(target)
    finally:
        store.close()

    restored = tmp_path / "restored" / ".genesis"
    restored.mkdir(parents=True)
    shutil.copy2(target, restored / "genesis.db")
    shutil.copytree(objects_backup, restored / "objects")
    reopened = _store(restored)
    try:
        assert _rows(reopened) == expected_rows
        assert _read_run(reopened, "run-backup") == expected
        _assert_every_committed_ref_reads(reopened)
    finally:
        reopened.close()
