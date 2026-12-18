"""Embedded SQLite persistence and content-addressed object storage."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any, Literal, cast
from urllib.parse import quote

from genesis.errors import NotFoundError
from genesis.state_encoding import (
    EVENT_BASE_COST_RATIO,
    FORM_BASE,
    FORM_PATCH,
    apply_patch,
    canonical_bytes,
    copy_value,
    encode_patch,
    should_write_base,
)

_SCHEMA_VERSION = 12


def _is_native_windows() -> bool:
    """Whether this interpreter runs on native Windows.

    One module-level name read by ``ObjectStore.put`` each time it runs, so a
    test can replace it without changing ``os.name`` for the whole interpreter.
    """
    return os.name == "nt"


# Runs whose tail records the chain cache keeps decoded (two tables each).
_CHAIN_CACHE_LIMIT = 16
# Payloads shorter than this are stored in ``objects.content``, inside the
# transaction that names them, so a commit costs no file or directory fsync for
# them. At or above it a payload stays a content-addressed file, synced before
# that transaction commits. 64 KiB keeps ordinary event and state snapshots --
# some kilobytes in a clickbait_mini run -- well inside the limit while leaving
# bulk artifacts as files, which is where the speed is (plan decision d23).
_INLINE_OBJECT_LIMIT = 64 * 1024
_RUN_STATUSES = {"created", "running", "paused", "completed", "failed", "cancelled"}
# A SHA-256 object digest as it appears inside stored JSON records.
_DIGEST_PATTERN = re.compile(r"\b[0-9a-f]{64}\b")
# Fields that carry raw provider responses (AW-20), as export redaction treats them.
_RAW_RESPONSE_KEYS = frozenset({"raw_response", "parsed_response"})
_PURGED = "<purged-by-retention>"
# Retention values that purge raw provider bodies, and those that keep them.
RETENTION_PURGE = frozenset({"purge", "purge-raw-responses", "purge-raw-after-run"})
RETENTION_KEEP = frozenset({"full", "retain", "keep"})


def _redact_raw_responses(value: Any) -> tuple[Any, bool]:
    """Replace the provider bodies of a record with a purge marker.

    Only the places the engine writes a provider body are touched: a record's
    own ``raw_response`` / ``parsed_response``, each ``provider_attempts`` entry,
    and the same inside its ``metadata`` (an event) or ``payload`` (an exported
    artifact row). Matching those keys at any depth -- and ``response`` with
    them -- overwrote a study's declared output whose field happened to be
    named ``response``. Lists are redacted element by element.
    """
    if isinstance(value, list):
        results = [_redact_raw_responses(item) for item in value]
        return [item for item, _ in results], any(flag for _, flag in results)
    if not isinstance(value, dict):
        return value, False
    redacted = dict(value)
    changed = False
    for key in _RAW_RESPONSE_KEYS:
        if key in redacted and redacted[key] not in (None, "", _PURGED):
            redacted[key] = _PURGED
            changed = True
    attempts = redacted.get("provider_attempts")
    if isinstance(attempts, list):
        cleaned = []
        for attempt in attempts:
            if isinstance(attempt, dict):
                attempt = dict(attempt)
                for key in _RAW_RESPONSE_KEYS:
                    if key in attempt and attempt[key] not in (None, "", _PURGED):
                        attempt[key] = _PURGED
                        changed = True
            cleaned.append(attempt)
        redacted["provider_attempts"] = cleaned
    for nested in ("metadata", "payload"):
        if isinstance(redacted.get(nested), dict):
            redacted[nested], nested_changed = _redact_raw_responses(redacted[nested])
            changed = changed or nested_changed
    return redacted, changed


def retention_purges(retention: Any) -> bool:
    """Whether a trace policy's retention value purges raw provider bodies."""
    return isinstance(retention, str) and retention in RETENTION_PURGE


_RUN_TRANSITIONS = {
    "created": {"running", "failed", "cancelled"},
    "running": {"paused", "completed", "failed", "cancelled"},
    "paused": {"running", "failed", "cancelled"},
    "completed": set(),
    "failed": set(),
    "cancelled": set(),
}


@dataclass(frozen=True)
class ObjectRef:
    digest: str
    media_type: str
    size: int
    path: Path | None = None


class ObjectStore:
    """Content-addressed object files under ``root``.

    ``sync`` (default ``True``) keeps the durable behaviour: ``put`` fsyncs a
    new object's file before its atomic rename and, off native Windows, opens
    and fsyncs the object's directory afterwards. ``sync=False`` is the fast
    durability mode: it skips both fsyncs and the directory open, but still
    writes through a temporary file in the object's directory and renames it
    into place, so a process crash never leaves a partial object at its digest
    path.
    """

    def __init__(self, root: str | Path, *, sync: bool = True):
        self.root = Path(root)
        self.sync = sync
        self.root.mkdir(parents=True, exist_ok=True)
        self._metadata: dict[str, tuple[str, int]] = {}

    def put(
        self,
        payload: bytes,
        media_type: str = "application/octet-stream",
        size: int | None = None,
    ) -> ObjectRef:
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        if size is not None and size != len(payload):
            raise ValueError("payload size does not match size")
        if not media_type or "/" not in media_type:
            raise ValueError("invalid media type")
        digest = hashlib.sha256(payload).hexdigest()
        path = self.root / digest[:2] / digest[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if (
                path.stat().st_size != len(payload)
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f"integrity check failed for existing object {digest}")
        else:
            fd, temporary = tempfile.mkstemp(prefix=".object-", dir=path.parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    # The fast durability mode skips the file sync and the
                    # directory open and sync below. The write and the atomic
                    # rename stay: the rename is what keeps a process crash from
                    # leaving a partial object at its digest path.
                    if self.sync:
                        os.fsync(stream.fileno())
                os.replace(temporary, path)
                # Native Windows refuses to open a directory with ``os.open``,
                # so the directory sync is skipped there alone. The file fsync
                # above and the rename stay on every platform; the rename's
                # durability on Windows rests on NTFS's metadata journal.
                # Elsewhere the directory is opened and synced, and an error
                # still propagates rather than being swallowed.
                if self.sync and not _is_native_windows():
                    directory = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        existing = self._metadata.get(digest)
        if existing and existing != (media_type, len(payload)):
            raise ValueError("object metadata conflicts with existing digest")
        self._metadata[digest] = (media_type, len(payload))
        return ObjectRef(digest, media_type, len(payload), path)

    def cleanup_orphans(self, older_than: float | None = None) -> int:
        """Remove leftover temporary files from interrupted writes.

        ``older_than`` (seconds) spares files a writer in another process may
        still be about to move into place.
        """
        import time as _time

        cutoff = None if older_than is None else _time.time() - older_than
        removed = 0
        for pattern in ("*.tmp", ".object-*"):
            for path in self.root.rglob(pattern):
                if not path.is_file():
                    continue
                if cutoff is not None and path.stat().st_mtime > cutoff:
                    continue
                path.unlink()
                removed += 1
        return removed

    def collect_garbage(self, referenced: set[str]) -> int:
        removed = 0
        for path in self.root.glob("??/*"):
            # Only a stored object is a candidate. A writer's temporary file
            # lives beside the objects until it is moved into place, and deleting
            # it broke that write; interrupted temporaries are cleanup_orphans'.
            if path.name.startswith(".") or path.suffix == ".tmp":
                continue
            digest = path.parent.name + path.name
            if digest not in referenced and path.is_file():
                path.unlink()
                self._metadata.pop(digest, None)
                removed += 1
        return removed

    def get(self, ref: ObjectRef) -> bytes:
        """Read an object, verifying it against its digest.

        The bytes are read once and checked in memory. Reading twice — once to
        verify, once to return — doubled the cost of every reconstruction, which
        walks a chain of objects per commit.
        """
        path = ref.path or self.root / ref.digest[:2] / ref.digest[2:]
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"integrity check failed for object {ref.digest}") from exc
        if len(data) != ref.size or hashlib.sha256(data).hexdigest() != ref.digest:
            raise ValueError(f"integrity check failed for object {ref.digest}")
        return data

    def verify(self, ref: ObjectRef) -> None:
        path = ref.path or self.root / ref.digest[:2] / ref.digest[2:]
        if (
            not path.is_file()
            or path.stat().st_size != ref.size
            or hashlib.sha256(path.read_bytes()).hexdigest() != ref.digest
        ):
            raise ValueError(f"integrity check failed for object {ref.digest}")


class PersistenceCoordinator:
    def __init__(
        self,
        database: str | Path,
        objects: str | Path,
        *,
        read_only: bool = False,
        durability: Literal["durable", "fast"] = "durable",
    ):
        """Open a workspace's database and object store.

        ``read_only`` opens the database with SQLite's own read-only flag and skips
        migration and the journal-mode write, for a reader that must not change
        what it inspects -- the evidence tools, which document themselves as
        reading only. The schema is still checked, so a workspace that would need
        migrating is reported rather than opened and silently rewritten.

        ``durability`` selects the persistence mode, fixed when the coordinator
        is constructed. ``"durable"`` (the default) fsyncs each new object's
        file before its atomic rename and, off native Windows, fsyncs the
        object's directory, and runs a writable connection at ``PRAGMA
        synchronous=FULL``. ``"fast"`` skips those object fsyncs (and the
        directory open) and runs it at ``PRAGMA synchronous=OFF``: a process
        crash keeps every committed row and object, but an operating-system
        crash or a power loss may lose or corrupt them. A read-only coordinator
        sets no ``synchronous`` PRAGMA, whatever the mode.
        """
        if durability not in {"durable", "fast"}:
            raise ValueError(f"durability must be 'durable' or 'fast', not {durability!r}")
        self.durability = durability
        self._lock = RLock()
        # Last reconstructed predecessor per (table, run). Choosing a storage
        # form needs the value the new record follows; rebuilding it from the
        # nearest base on every commit walks the whole chain, which made
        # committing quadratic in run length. The entry is only used when it
        # still matches the row actually at the end of the chain, so a
        # concurrent writer or a reopened database falls back to reconstruction.
        # The decoded tail record per (table, run), so the next commit patches
        # against it without re-reading. Bounded: it held a full state snapshot
        # for every run the coordinator ever touched, for the life of the
        # process, so a protocol with many cells kept one per cell. A miss only
        # costs a re-read, so the least recently used entries are dropped.
        self._chain_cache: OrderedDict[tuple[str, str], tuple[tuple[int, str], dict[str, Any]]] = (
            OrderedDict()
        )
        self.object_store = ObjectStore(objects, sync=durability == "durable")
        if read_only:
            # SQLite's own read-only flag: a missing database is refused rather
            # than created, and no statement can write. The path is percent-encoded:
            # a directory named ``x%20y`` was decoded as ``x y`` and opened a sibling.
            resolved = Path(database).resolve().as_posix()
            uri = "file:" + quote(resolved, safe="/:") + "?mode=ro"
            self.connection = sqlite3.connect(
                uri, uri=True, isolation_level=None, check_same_thread=False
            )
        else:
            self.connection = sqlite3.connect(
                database, isolation_level=None, check_same_thread=False
            )
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA busy_timeout=5000")
        if not read_only:
            self._migrate_database()
        self._validate_schema()
        if not read_only:
            self.connection.execute("PRAGMA journal_mode=WAL")
            # Set explicitly rather than relying on the SQLite build's default,
            # and after WAL as SQLite requires of a synchronous-mode change. A
            # read-only connection writes nothing and is left untouched.
            self.connection.execute(
                "PRAGMA synchronous=FULL" if durability == "durable" else "PRAGMA synchronous=OFF"
            )
        for digest, media_type, size in self.connection.execute(
            "SELECT digest, media_type, size FROM objects"
        ):
            self.object_store._metadata[digest] = (media_type, size)

    def _migrate_database(self) -> None:
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        if version > _SCHEMA_VERSION:
            raise ValueError(
                f"SCHEMA_VERSION: database version {version} is newer than supported "
                f"version {_SCHEMA_VERSION}"
            )
        tables = self._user_tables()
        if version == 0 and tables:
            v0_layout = self._validate_v0_schema(tables)
            if v0_layout == "immediate":
                self.connection.execute("BEGIN IMMEDIATE")
                # The version and layout above were read before this lock. A
                # second process opening the same legacy workspace validated the
                # v0 layout, then waited here while the first migrated it, and
                # rebuilt the finished schema: columns dropped, user_version left
                # at 2, and a workspace nothing could open. Re-read under the lock
                # and leave an already-migrated database to the loop below.
                current = int(self.connection.execute("PRAGMA user_version").fetchone()[0])
                if current > 0:
                    self.connection.execute("COMMIT")
                    version = current
                    v0_layout = "migrated"
                    self._validate_schema_version(version)
            if v0_layout == "immediate":
                try:
                    self._validate_v0_schema(set(self._user_tables()))
                    self._rebuild_v0_tables(immediate=True)
                    self._validate_schema_version(2)
                    self.connection.execute("PRAGMA user_version = 2")
                    self.connection.execute("COMMIT")
                except Exception:
                    if self.connection.in_transaction:
                        self.connection.execute("ROLLBACK")
                    raise
                version = 2
        elif version > 0:
            # The version was read before any lock, so a concurrent migrator could
            # commit between that read and this validation and leave a healthy
            # workspace failing to open. Re-read inside a transaction and validate
            # what is there now. A deferred BEGIN is enough: this transaction only
            # reads, and BEGIN IMMEDIATE took the write lock, so a normal open
            # waited out every writer and then failed.
            self.connection.execute("BEGIN")
            try:
                current = int(self.connection.execute("PRAGMA user_version").fetchone()[0])
                self._validate_schema_version(current)
                self.connection.execute("COMMIT")
            except Exception:
                self._rollback()
                raise
            version = current
        while version < _SCHEMA_VERSION:
            target = version + 1
            self.connection.execute("BEGIN IMMEDIATE")
            # The version read above was taken outside this lock. Two processes
            # opening a new workspace together can both read 0; the second then
            # waits here while the first migrates, and ran _migration_1 against
            # the finished schema -- which it took for a v0 layout and rebuilt,
            # dropping events.commit_hash, events.form and states.form, rewinding
            # user_version to 1 and leaving a workspace nothing could open again.
            # Re-read under the lock and skip what another process has applied.
            current = int(self.connection.execute("PRAGMA user_version").fetchone()[0])
            if current >= target:
                self.connection.execute("COMMIT")
                version = current
                continue
            try:
                if target == 1:
                    self._migration_1()
                elif target == 2:
                    self._migration_2()
                elif target == 3:
                    self._migration_3()
                elif target == 4:
                    self._migration_4()
                elif target == 5:
                    self._migration_5()
                elif target == 6:
                    self._migration_6()
                elif target == 7:
                    self._migration_7()
                elif target == 8:
                    self._migration_8()
                elif target == 9:
                    self._migration_9()
                elif target == 10:
                    self._migration_10()
                elif target == 11:
                    self._migration_11()
                elif target == 12:
                    self._migration_12()
                self._validate_schema_version(target)
                self.connection.execute(f"PRAGMA user_version = {target}")
                self.connection.execute("COMMIT")
            except Exception:
                self._rollback()
                raise
            version = target

    def _validate_v0_schema(self, tables: set[str]) -> str:
        early_tables = {"objects", "events", "states", "artifacts", "checkpoints"}
        immediate_tables = early_tables | {"studies", "runs"}
        if tables == early_tables:
            self._validate_schema_version(0)
            return "early"
        if tables == immediate_tables:
            self._validate_schema_version(0, immediate_v0=True)
            return "immediate"
        unexpected = sorted(tables - immediate_tables)
        missing = sorted(early_tables - tables)
        raise ValueError(
            f"SCHEMA_SHAPE: unsupported v0 table layout; missing={missing}, unexpected={unexpected}"
        )

    def _user_tables(self) -> set[str]:
        return {
            row[0]
            for row in self.connection.execute(
                """SELECT name FROM sqlite_master
                   WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"""
            )
        }

    def _migration_1(self) -> None:
        tables = self._user_tables()
        if tables:
            # Rebuild only a layout this migration recognises as v0. A truthiness
            # test took any non-empty schema for v0 -- including a fully migrated
            # one -- and rebuilt it, discarding every column it did not list.
            self._validate_v0_schema(set(tables))
            self._rebuild_v0_tables()
            return
        self._create_v1_tables()

    def _create_v1_tables(self) -> None:
        statements = (
            """CREATE TABLE IF NOT EXISTS objects (
                digest TEXT PRIMARY KEY NOT NULL, media_type TEXT NOT NULL,
                size INTEGER NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL, kind TEXT NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest), event_hash TEXT NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS states (
                run_id TEXT NOT NULL, state_version INTEGER NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest),
                PRIMARY KEY(run_id, state_version)
            )""",
            """CREATE TABLE IF NOT EXISTS artifacts (
                artifact_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest)
            )""",
            # Checkpoints are not implemented: the table is only migrated, never written.
            """CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest), integrity_hash TEXT NOT NULL
            )""",
        )
        for statement in statements:
            self.connection.execute(statement)

    def _rebuild_v0_tables(self, immediate: bool = False) -> None:
        self.connection.execute("ALTER TABLE objects RENAME TO objects_v0")
        self.connection.execute(
            """CREATE TABLE objects (
                digest TEXT PRIMARY KEY NOT NULL, media_type TEXT NOT NULL,
                size INTEGER NOT NULL
            )"""
        )
        self.connection.execute(
            """INSERT INTO objects(digest, media_type, size)
               SELECT digest, media_type, size FROM objects_v0"""
        )
        event_commit_column = ", commit_hash TEXT" if immediate else ""
        event_columns = (
            "event_id, run_id, kind, payload_ref, event_hash, commit_hash"
            if immediate
            else "event_id, run_id, kind, payload_ref, event_hash"
        )
        table_rebuilds = [
            (
                "events",
                f"""CREATE TABLE events (
                    event_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL, kind TEXT NOT NULL,
                    payload_ref TEXT NOT NULL REFERENCES objects(digest), event_hash TEXT NOT NULL
                    {event_commit_column}
                )""",
                event_columns,
            ),
            (
                "states",
                """CREATE TABLE states (
                    run_id TEXT NOT NULL, state_version INTEGER NOT NULL,
                    payload_ref TEXT NOT NULL REFERENCES objects(digest),
                    PRIMARY KEY(run_id, state_version)
                )""",
                "run_id, state_version, payload_ref",
            ),
            (
                "artifacts",
                """CREATE TABLE artifacts (
                    artifact_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL,
                    payload_ref TEXT NOT NULL REFERENCES objects(digest)
                )""",
                "artifact_id, run_id, payload_ref",
            ),
            (
                "checkpoints",
                """CREATE TABLE checkpoints (
                    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                    payload_ref TEXT NOT NULL REFERENCES objects(digest),
                    integrity_hash TEXT NOT NULL
                )""",
                "checkpoint_id, run_id, payload_ref, integrity_hash",
            ),
        ]
        if immediate:
            table_rebuilds.extend(
                [
                    (
                        "studies",
                        """CREATE TABLE studies (
                            study_id TEXT PRIMARY KEY NOT NULL, payload_json TEXT NOT NULL
                        )""",
                        "study_id, payload_json",
                    ),
                    (
                        "runs",
                        """CREATE TABLE runs (
                            run_id TEXT PRIMARY KEY NOT NULL, status TEXT NOT NULL,
                            version INTEGER NOT NULL, payload_json TEXT NOT NULL
                        )""",
                        "run_id, status, version, payload_json",
                    ),
                ]
            )
        for table, create_statement, columns in table_rebuilds:
            legacy_table = f"{table}_v0"
            self.connection.execute(f"ALTER TABLE {table} RENAME TO {legacy_table}")
            self.connection.execute(create_statement)
            self.connection.execute(
                f"INSERT INTO {table}({columns}) SELECT {columns} FROM {legacy_table}"
            )
            self.connection.execute(f"DROP TABLE {legacy_table}")
        self.connection.execute("DROP TABLE objects_v0")

    def _migration_2(self) -> None:
        event_columns = self._table_columns("events")
        if "commit_hash" not in event_columns:
            self.connection.execute("ALTER TABLE events ADD COLUMN commit_hash TEXT")
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS studies (
                study_id TEXT PRIMARY KEY NOT NULL, payload_json TEXT NOT NULL
            )"""
        )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY NOT NULL, status TEXT NOT NULL, version INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )"""
        )

    def _migration_3(self) -> None:
        """AW-15: study lifecycle entities — package versions, experiments, instances."""
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS package_versions (
                study_id TEXT NOT NULL, version INTEGER NOT NULL,
                content_hash TEXT NOT NULL, parent_version INTEGER,
                status TEXT NOT NULL, payload_json TEXT NOT NULL,
                PRIMARY KEY(study_id, version)
            )"""
        )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY NOT NULL, study_id TEXT NOT NULL,
                build_ref TEXT NOT NULL, protocol_hash TEXT NOT NULL,
                created_at TEXT NOT NULL, payload_json TEXT NOT NULL
            )"""
        )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS process_instances (
                instance_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL,
                process_id TEXT NOT NULL, phase INTEGER NOT NULL,
                attempt INTEGER NOT NULL, status TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )"""
        )

    def _migration_4(self) -> None:
        """Build records, idempotency, and lifecycle foreign keys."""
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS study_builds (
                build_hash TEXT PRIMARY KEY NOT NULL,
                study_id TEXT NOT NULL REFERENCES studies(study_id),
                package_version INTEGER NOT NULL,
                package_content_hash TEXT NOT NULL,
                compiler_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (study_id, package_version)
                    REFERENCES package_versions(study_id, version)
            )"""
        )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS idempotency (
                idempotency_key TEXT PRIMARY KEY NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        # Runs gain an optional relational experiment reference.
        if "experiment_id" not in self._table_columns("runs"):
            self.connection.execute("ALTER TABLE runs ADD COLUMN experiment_id TEXT")

    def _migration_5(self) -> None:
        """Experiments gain a relational build reference."""
        if "build_hash" not in self._table_columns("experiments"):
            self.connection.execute(
                """ALTER TABLE experiments ADD COLUMN build_hash TEXT
                   REFERENCES study_builds(build_hash)"""
            )

    def _migration_6(self) -> None:
        """Rebuild runs and process_instances with lifecycle foreign keys.

        The migration runner wraps this call in one transaction.
        """
        self.connection.execute(
            """CREATE TABLE runs_v6 (
                run_id TEXT PRIMARY KEY NOT NULL,
                status TEXT NOT NULL,
                version INTEGER NOT NULL,
                experiment_id TEXT,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
            )"""
        )
        self.connection.execute(
            """INSERT INTO runs_v6(run_id, status, version, experiment_id, payload_json)
               SELECT run_id, status, version, experiment_id, payload_json FROM runs"""
        )
        self.connection.execute("DROP TABLE runs")
        self.connection.execute("ALTER TABLE runs_v6 RENAME TO runs")
        self.connection.execute(
            """CREATE TABLE process_instances_v6 (
                instance_id TEXT PRIMARY KEY NOT NULL,
                run_id TEXT NOT NULL,
                process_id TEXT NOT NULL,
                phase INTEGER NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            )"""
        )
        self.connection.execute(
            """INSERT INTO process_instances_v6(
                   instance_id, run_id, process_id, phase, attempt, status, payload_json
               ) SELECT instance_id, run_id, process_id, phase, attempt, status, payload_json
                 FROM process_instances"""
        )
        self.connection.execute("DROP TABLE process_instances")
        self.connection.execute("ALTER TABLE process_instances_v6 RENAME TO process_instances")

    def _migration_7(self) -> None:
        """Review P1: package versions retain immutable content-addressed snapshots."""
        if "snapshot_digest" not in self._table_columns("package_versions"):
            self.connection.execute("ALTER TABLE package_versions ADD COLUMN snapshot_digest TEXT")

    def _migration_8(self) -> None:
        """STH-005/STH-008: state rows record their storage form.

        Additive and idempotent. Existing rows keep a NULL form and are read as
        bases, so a workspace may hold runs in both formats and a run resumed
        across the change may contain both.
        """
        if "form" not in self._table_columns("states"):
            self.connection.execute("ALTER TABLE states ADD COLUMN form TEXT")

    def _migration_9(self) -> None:
        """STH-009/STH-010: event rows record their storage form.

        Additive and idempotent, on the same terms as ``_migration_8``: existing
        event rows keep a NULL form and are read as whole payloads, so a run may
        contain both formats.
        """
        if "form" not in self._table_columns("events"):
            self.connection.execute("ALTER TABLE events ADD COLUMN form TEXT")

    def _migration_10(self) -> None:
        """Index events and artifacts by run.

        Neither table had an index on ``run_id``, so every per-run read -- the
        commit path's predecessor lookup among them -- scanned every row of every
        run, and a workspace's commits grew quadratic in its history. Additive and
        idempotent.
        """
        self.connection.execute("CREATE INDEX IF NOT EXISTS events_by_run ON events(run_id)")
        self.connection.execute("CREATE INDEX IF NOT EXISTS artifacts_by_run ON artifacts(run_id)")

    def _migration_11(self) -> None:
        """Run execution leases, so two processes never execute one run at once.

        The guard against concurrent execution lived in each process's memory,
        so a script resuming a run that a server was still executing ran it
        twice into the same record. Additive and idempotent.
        """
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS run_leases (
                run_id TEXT PRIMARY KEY NOT NULL,
                owner TEXT NOT NULL,
                acquired_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )"""
        )

    def _migration_12(self) -> None:
        """Objects may hold their payload inline in SQLite (d23).

        Additive and idempotent: the column is nullable, so every existing row
        keeps a NULL content and is read from its file exactly as before, and no
        object file is moved or converted.
        """
        if "content" not in self._table_columns("objects"):
            self.connection.execute("ALTER TABLE objects ADD COLUMN content BLOB")

    def _validate_schema(self) -> None:
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        if version != _SCHEMA_VERSION:
            raise ValueError(
                f"SCHEMA_VERSION: expected {_SCHEMA_VERSION} after migration, found {version}"
            )
        self._validate_schema_version(version)

    def _validate_schema_version(self, version: int, immediate_v0: bool = False) -> None:
        primary_key_not_null = 0 if version == 0 else 1
        specs: dict[str, dict[str, tuple[str, int, int]]] = {
            "objects": {
                "digest": ("TEXT", primary_key_not_null, 1),
                "media_type": ("TEXT", 1, 0),
                "size": ("INTEGER", 1, 0),
                **({"content": ("BLOB", 0, 0)} if version >= 12 else {}),
            },
            "events": {
                "event_id": ("TEXT", primary_key_not_null, 1),
                "run_id": ("TEXT", 1, 0),
                "kind": ("TEXT", 1, 0),
                "payload_ref": ("TEXT", 1, 0),
                "event_hash": ("TEXT", 1, 0),
                **({"form": ("TEXT", 0, 0)} if version >= 9 else {}),
            },
            "states": {
                "run_id": ("TEXT", 1, 1),
                "state_version": ("INTEGER", 1, 2),
                "payload_ref": ("TEXT", 1, 0),
                **({"form": ("TEXT", 0, 0)} if version >= 8 else {}),
            },
            "artifacts": {
                "artifact_id": ("TEXT", primary_key_not_null, 1),
                "run_id": ("TEXT", 1, 0),
                "payload_ref": ("TEXT", 1, 0),
            },
            "checkpoints": {
                "checkpoint_id": ("INTEGER", 0, 1),
                "run_id": ("TEXT", 1, 0),
                "payload_ref": ("TEXT", 1, 0),
                "integrity_hash": ("TEXT", 1, 0),
            },
        }
        if version >= 4:
            specs["study_builds"] = {
                "build_hash": ("TEXT", primary_key_not_null, 1),
                "study_id": ("TEXT", 1, 0),
                "package_version": ("INTEGER", 1, 0),
                "package_content_hash": ("TEXT", 1, 0),
                "compiler_version": ("TEXT", 1, 0),
                "created_at": ("TEXT", 1, 0),
                "payload_json": ("TEXT", 1, 0),
            }
            specs["idempotency"] = {
                "idempotency_key": ("TEXT", primary_key_not_null, 1),
                "response_json": ("TEXT", 1, 0),
                "created_at": ("TEXT", 1, 0),
            }
        if version >= 11:
            specs["run_leases"] = {
                "run_id": ("TEXT", primary_key_not_null, 1),
                "owner": ("TEXT", 1, 0),
                "acquired_at": ("TEXT", 1, 0),
                "expires_at": ("TEXT", 1, 0),
            }
        if version >= 3:
            specs["package_versions"] = {
                "study_id": ("TEXT", 1, 1),
                "version": ("INTEGER", 1, 2),
                "content_hash": ("TEXT", 1, 0),
                "parent_version": ("INTEGER", 0, 0),
                "status": ("TEXT", 1, 0),
                "payload_json": ("TEXT", 1, 0),
            }
            specs["experiments"] = {
                "experiment_id": ("TEXT", primary_key_not_null, 1),
                "study_id": ("TEXT", 1, 0),
                "build_ref": ("TEXT", 1, 0),
                "protocol_hash": ("TEXT", 1, 0),
                "created_at": ("TEXT", 1, 0),
                "payload_json": ("TEXT", 1, 0),
            }
            specs["process_instances"] = {
                "instance_id": ("TEXT", primary_key_not_null, 1),
                "run_id": ("TEXT", 1, 0),
                "process_id": ("TEXT", 1, 0),
                "phase": ("INTEGER", 1, 0),
                "attempt": ("INTEGER", 1, 0),
                "status": ("TEXT", 1, 0),
                "payload_json": ("TEXT", 1, 0),
            }
        if version >= 5:
            specs["experiments"]["build_hash"] = ("TEXT", 0, 0)
        if version >= 6:
            self._validate_relationship("runs", "experiment_id", "experiments")
            self._validate_relationship("process_instances", "run_id", "runs")
        if version >= 7:
            specs["package_versions"]["snapshot_digest"] = ("TEXT", 0, 0)
        if version >= 2 or immediate_v0:
            specs["events"]["commit_hash"] = ("TEXT", 0, 0)
            specs["studies"] = {
                "study_id": ("TEXT", primary_key_not_null, 1),
                "payload_json": ("TEXT", 1, 0),
            }
            specs["runs"] = {
                "run_id": ("TEXT", primary_key_not_null, 1),
                "status": ("TEXT", 1, 0),
                "version": ("INTEGER", 1, 0),
                "payload_json": ("TEXT", 1, 0),
            }
        if version >= 4:
            specs["runs"]["experiment_id"] = ("TEXT", 0, 0)
        for table, expected_columns in specs.items():
            actual = {
                row[1]: (str(row[2]).upper(), row[3], row[5])
                for row in self.connection.execute(f"PRAGMA table_info({table})")
            }
            missing = sorted(set(expected_columns) - set(actual))
            if missing:
                raise ValueError(f"SCHEMA_SHAPE: table {table} is missing columns {missing}")
            unexpected = sorted(set(actual) - set(expected_columns))
            if unexpected:
                raise ValueError(f"SCHEMA_SHAPE: table {table} has unexpected columns {unexpected}")
            for column, expected_shape in expected_columns.items():
                if actual[column] != expected_shape:
                    raise ValueError(
                        f"SCHEMA_SHAPE: {table}.{column} has shape {actual[column]}, "
                        f"expected {expected_shape}"
                    )

        for table in ("events", "states", "artifacts", "checkpoints"):
            self._validate_payload_foreign_key(table)
        for table, columns in {
            "objects": ("digest",),
            "events": ("event_id",),
            "states": ("run_id", "state_version"),
            "artifacts": ("artifact_id",),
            **(
                {
                    "studies": ("study_id",),
                    "runs": ("run_id",),
                    "package_versions": ("study_id", "version"),
                    "experiments": ("experiment_id",),
                    "process_instances": ("instance_id",),
                    "study_builds": ("build_hash",),
                    "idempotency": ("idempotency_key",),
                }
                if version >= 4
                else (
                    {
                        "studies": ("study_id",),
                        "runs": ("run_id",),
                        "package_versions": ("study_id", "version"),
                        "experiments": ("experiment_id",),
                        "process_instances": ("instance_id",),
                    }
                    if version >= 3
                    else (
                        {"studies": ("study_id",), "runs": ("run_id",)}
                        if version >= 2 or immediate_v0
                        else {}
                    )
                )
            ),
        }.items():
            self._validate_unique_index(table, columns)

    def _validate_payload_foreign_key(self, table: str) -> None:
        foreign_keys = self.connection.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        if not any(
            row[2] == "objects" and row[3] == "payload_ref" and row[4] == "digest"
            for row in foreign_keys
        ):
            raise ValueError(f"SCHEMA_SHAPE: {table}.payload_ref must reference objects.digest")

    def _validate_relationship(self, table: str, column: str, reference: str) -> None:
        foreign_keys = self.connection.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        valid = any(row[3] == column and row[2] == reference for row in foreign_keys)
        if not valid:
            raise ValueError(f"SCHEMA_SHAPE: {table}.{column} must reference {reference}")

    def _validate_unique_index(self, table: str, columns: tuple[str, ...]) -> None:
        for index in self.connection.execute(f"PRAGMA index_list({table})").fetchall():
            if not index[2]:
                continue
            indexed_columns = tuple(
                row[2]
                for row in self.connection.execute(f"PRAGMA index_info({index[1]})").fetchall()
            )
            if indexed_columns == columns:
                return
        raise ValueError(f"SCHEMA_SHAPE: table {table} lacks unique index on {columns}")

    def _table_columns(self, table: str) -> set[str]:
        return {row[1] for row in self.connection.execute(f"PRAGMA table_info({table})")}

    def commit_process_result(
        self,
        event: dict[str, Any],
        state: dict[str, Any],
        artifacts: list[dict[str, Any]],
        fail_after: str | None = None,
        expected_state_version: int | None = None,
    ) -> None:
        with self._lock:
            self._commit_process_result(event, state, artifacts, fail_after, expected_state_version)

    def _commit_process_result(
        self,
        event: dict[str, Any],
        state: dict[str, Any],
        artifacts: list[dict[str, Any]],
        fail_after: str | None = None,
        expected_state_version: int | None = None,
    ) -> None:
        if event["run_id"] != state["run_id"]:
            raise ValueError("RUN_ID: event and state run IDs must match")
        if any(artifact["run_id"] != event["run_id"] for artifact in artifacts):
            raise ValueError("RUN_ID: artifact run IDs must match event and state run ID")
        event_bytes = self._event_bytes(event)
        commit_hash = self._commit_hash(event, state, artifacts)
        # A payload at or above the limit is a file, written and synced before
        # the transaction that names it. A smaller one is written inside that
        # transaction, into objects.content, so SQLite's one commit sync covers
        # it and it costs no fsync of its own (d23). The row lookup happens
        # before BEGIN here only to keep a large artifact's file ahead of it.
        artifact_objects = [
            (a["artifact_id"], a["run_id"], *self._prepare_object(a["payload"])) for a in artifacts
        ]
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            current = self.connection.execute(
                "SELECT coalesce(max(state_version), 0) FROM states WHERE run_id = ?",
                (state["run_id"],),
            ).fetchone()[0]
            existing = self.connection.execute(
                "SELECT event_hash, commit_hash FROM events WHERE event_id = ?",
                (event["event_id"],),
            ).fetchone()
            event_hash = hashlib.sha256(event_bytes).hexdigest()
            if existing:
                if existing[1] is None:
                    event_count = self.connection.execute(
                        "SELECT count(*) FROM events WHERE run_id = ?", (event["run_id"],)
                    ).fetchone()[0]
                    state_count = self.connection.execute(
                        "SELECT count(*) FROM states WHERE run_id = ?", (event["run_id"],)
                    ).fetchone()[0]
                    if event_count != 1 or state_count != 1:
                        self.connection.execute("ROLLBACK")
                        raise ValueError(
                            "IDEMPOTENCY: ambiguous legacy commit association cannot be proven"
                        )
                    if existing[0] != event_hash or not self._legacy_commit_matches(
                        event, event_bytes, state, artifacts
                    ):
                        self.connection.execute("ROLLBACK")
                        raise ValueError("IDEMPOTENCY: legacy process-result commit differs")
                    self.connection.execute(
                        "UPDATE events SET commit_hash = ? WHERE event_id = ?",
                        (commit_hash, event["event_id"]),
                    )
                    self.connection.execute("COMMIT")
                    return
                self.connection.execute("ROLLBACK")
                if existing[0] != event_hash or existing[1] != commit_hash:
                    raise ValueError("IDEMPOTENCY: process-result commit differs")
                return
            if expected_state_version is not None and current != expected_state_version:
                raise ValueError(
                    f"STATE_VERSION: expected {expected_state_version}, found {current}"
                )
            if state["state_version"] != current + 1:
                raise ValueError("STATE_VERSION: state versions must progress sequentially")
            # STH-005: choose the storage form INSIDE the transaction, against
            # the version this commit actually follows, so a patch can never
            # reference a base that is absent or a different predecessor.
            state_form, state_payload = self._encode_state_for_storage(
                str(state["run_id"]), int(current), state["payload"]
            )
            state_object, state_content = self._prepare_object(state_payload)
            # STH-010: the same reasoning applies to the event ledger — the
            # predecessor must be the event this commit actually follows.
            event_form, event_payload = self._encode_event_for_storage(
                str(event["run_id"]), event_bytes
            )
            event_object, event_content = self._prepare_object(event_payload, "application/json")
            for ref, content in [
                *((ref, content) for _id, _run, ref, content in artifact_objects),
                (state_object, state_content),
                (event_object, event_content),
            ]:
                self._record_object(ref, content)
            inserted_event = self.connection.execute(
                """INSERT INTO events(
                       event_id, run_id, kind, payload_ref, event_hash, commit_hash, form
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    event["event_id"],
                    event["run_id"],
                    event["kind"],
                    event_object.digest,
                    event_hash,
                    commit_hash,
                    event_form,
                ),
            )
            if fail_after == "event":
                raise RuntimeError("injected failure")
            self.connection.execute(
                "INSERT INTO states(run_id, state_version, payload_ref, form) VALUES (?, ?, ?, ?)",
                (state["run_id"], state["state_version"], state_object.digest, state_form),
            )
            if fail_after == "state":
                raise RuntimeError("injected failure")
            self.connection.executemany(
                """INSERT INTO artifacts(artifact_id, run_id, payload_ref)
                   VALUES (?, ?, ?)""",
                [
                    (artifact_id, run_id, ref.digest)
                    for artifact_id, run_id, ref, _content in artifact_objects
                ],
            )
            self.connection.execute("COMMIT")
            # The rows this commit wrote, known inside its own transaction. Read
            # back after COMMIT, the tail could already be another writer's row,
            # and the cache then held this writer's value under that row's key --
            # the next commit patched against the wrong base, durably.
            self._remember_committed(
                str(event["run_id"]),
                event_bytes,
                state["payload"],
                {
                    "events": (int(inserted_event.lastrowid or 0), event_object.digest),
                    "states": (int(state["state_version"]), state_object.digest),
                },
            )
        except Exception:
            self._rollback()
            raise

    def _rollback(self) -> None:
        """Unwind the open transaction, if one is still open.

        A failing ``COMMIT`` can end the transaction itself. Rolling back
        unconditionally then raises "cannot rollback - no transaction is
        active" from the handler, which replaces the real cause -- a disk or
        locking failure -- with a misleading one at exactly the moment the
        original error matters most.
        """
        if self.connection.in_transaction:
            self.connection.execute("ROLLBACK")

    def _prepare_object(
        self, payload: bytes, media_type: str = "application/octet-stream"
    ) -> tuple[ObjectRef, bytes | None]:
        """Where a payload is stored, and its inline bytes when it goes inline.

        An object already addressed by the payload's digest keeps the storage it
        was recorded with and is added again as nothing; only a digest with no
        row is written. A payload shorter than ``_INLINE_OBJECT_LIMIT`` is
        returned with its bytes, for the caller to insert into
        ``objects.content`` inside the commit's transaction. A longer one is
        written as a file now -- its file and directory are fsynced by
        ``ObjectStore.put`` -- and returned with no content, so it is durable
        before the transaction that names it.
        """
        if not isinstance(payload, bytes):
            raise ValueError("payload must be bytes")
        digest = hashlib.sha256(payload).hexdigest()
        existing = self.connection.execute(
            "SELECT media_type, size FROM objects WHERE digest = ?", (digest,)
        ).fetchone()
        if existing is not None:
            if (existing[0], int(existing[1])) != (media_type, len(payload)):
                raise ValueError(f"object metadata conflicts with existing digest {digest}")
            return ObjectRef(digest, media_type, len(payload)), None
        if len(payload) < _INLINE_OBJECT_LIMIT:
            return ObjectRef(digest, media_type, len(payload)), payload
        return self.object_store.put(payload, media_type), None

    def _record_object(self, ref: ObjectRef, content: bytes | None = None) -> None:
        existing = self.connection.execute(
            "SELECT media_type, size FROM objects WHERE digest = ?", (ref.digest,)
        ).fetchone()
        if existing is None:
            if content is None:
                self.connection.execute(
                    "INSERT INTO objects(digest, media_type, size) VALUES (?, ?, ?)",
                    (ref.digest, ref.media_type, ref.size),
                )
            else:
                self.connection.execute(
                    "INSERT INTO objects(digest, media_type, size, content) VALUES (?, ?, ?, ?)",
                    (ref.digest, ref.media_type, ref.size, content),
                )
        elif existing != (ref.media_type, ref.size):
            raise ValueError(f"object metadata conflicts with existing digest {ref.digest}")

    @staticmethod
    def _commit_hash(
        event: dict[str, Any], state: dict[str, Any], artifacts: list[dict[str, Any]]
    ) -> str:
        """Return the identity of every logical value in an atomic process commit."""

        def with_payload_digest(value: dict[str, Any]) -> dict[str, Any]:
            payload = value.get("payload")
            if not isinstance(payload, bytes):
                raise ValueError("payload must be bytes")
            normalized = {key: item for key, item in value.items() if key != "payload"}
            normalized["payload_sha256"] = hashlib.sha256(payload).hexdigest()
            return normalized

        identity = {
            "event": event,
            "state": with_payload_digest(state),
            "artifacts": sorted(
                (with_payload_digest(artifact) for artifact in artifacts),
                key=lambda artifact: (
                    str(artifact.get("artifact_id", "")),
                    str(artifact.get("run_id", "")),
                    str(artifact["payload_sha256"]),
                ),
            ),
        }
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _legacy_commit_matches(
        self,
        event: dict[str, Any],
        event_bytes: bytes,
        state: dict[str, Any],
        artifacts: list[dict[str, Any]],
    ) -> bool:
        """Verify a pre-commit-hash row before upgrading its idempotency identity.

        Legacy artifacts did not record an event association.  Therefore a safe
        backfill is possible only when the submitted artifact set is the complete
        artifact set currently recorded for the run; ambiguous legacy histories
        are rejected rather than incorrectly declared idempotent.
        """

        event_row = self.connection.execute(
            "SELECT payload_ref FROM events WHERE event_id = ?", (event["event_id"],)
        ).fetchone()
        if set(state) != {"run_id", "state_version", "payload"} or any(
            set(artifact) != {"artifact_id", "run_id", "payload"} for artifact in artifacts
        ):
            return False
        state_row = self.connection.execute(
            "SELECT payload_ref FROM states WHERE run_id = ? AND state_version = ?",
            (state["run_id"], state["state_version"]),
        ).fetchone()
        if event_row is None or state_row is None:
            return False
        # Compared against the stored bytes directly, unlike state below. The
        # caller reaches here only when the run holds exactly one event, and a
        # run's first event is always written whole (there is no predecessor to
        # patch against), so this row can never be a patch.
        if self._read_object(event_row[0]) != event_bytes:
            return False
        # A patch row stores only the change, so the comparison is against the
        # reconstructed state, not the stored bytes (STH-007).
        stored_state = self._read_object(state_row[0])
        if stored_state != state["payload"]:
            try:
                version = int(state["state_version"])
                if (
                    canonical_bytes(self._reconstruct_state(str(state["run_id"]), version))
                    != state["payload"]
                ):
                    return False
            except (ValueError, KeyError, TypeError):
                return False

        stored_artifacts = self.connection.execute(
            "SELECT artifact_id, run_id, payload_ref FROM artifacts WHERE run_id = ?",
            (event["run_id"],),
        ).fetchall()
        submitted_artifacts = sorted(
            (
                artifact["artifact_id"],
                artifact["run_id"],
                hashlib.sha256(artifact["payload"]).hexdigest(),
            )
            for artifact in artifacts
        )
        stored_identities = sorted(
            (artifact_id, run_id, payload_ref)
            for artifact_id, run_id, payload_ref in stored_artifacts
        )
        if submitted_artifacts != stored_identities:
            return False
        return all(
            self._read_object(payload_ref) == artifact["payload"]
            for artifact, (_, _, payload_ref) in zip(
                sorted(artifacts, key=lambda item: (item["artifact_id"], item["run_id"])),
                stored_identities,
                strict=True,
            )
        )

    def _read_object(self, digest: str) -> bytes:
        """An object's bytes, from ``objects.content`` or from its file.

        Both forms are verified against the digest and size the row records, so
        a damaged inline object fails exactly as a damaged file does. A row with
        a NULL content is a file object, written by this version or by an older
        one.
        """
        metadata = self.connection.execute(
            "SELECT media_type, size, content FROM objects WHERE digest = ?", (digest,)
        ).fetchone()
        if metadata is None:
            raise ValueError(f"IDEMPOTENCY: referenced object {digest} is missing")
        media_type, size, content = metadata
        if content is not None:
            data = bytes(content)
            if len(data) != int(size) or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"integrity check failed for object {digest}")
            return data
        return self.object_store.get(ObjectRef(digest, media_type, int(size)))

    def create_study(self, study: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._create_study(study)

    def _create_study(self, study: dict[str, Any]) -> dict[str, Any]:
        record = deepcopy(study)
        study_id = record.get("id")
        if not isinstance(study_id, str) or not study_id:
            raise ValueError("STUDY_ID: study id must be a non-empty string")
        record.setdefault("status", "draft")
        record.setdefault("version", 0)
        if record["version"] != 0:
            raise ValueError("STUDY_VERSION: a new study must have version 0")
        encoded = self._encode_record(record)
        try:
            self.connection.execute(
                "INSERT INTO studies(study_id, payload_json) VALUES (?, ?)",
                (study_id, encoded),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"ALREADY_EXISTS: study '{study_id}' already exists") from exc
        return deepcopy(record)

    def get_study(self, study_id: str) -> dict[str, Any]:
        with self._lock:
            return self._get_study(study_id)

    def _get_study(self, study_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT payload_json FROM studies WHERE study_id = ?", (study_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(study_id)
        return cast(dict[str, Any], json.loads(row[0]))

    def list_studies(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._list_studies()

    def _list_studies(self) -> list[dict[str, Any]]:
        return [
            json.loads(row[0])
            for row in self.connection.execute(
                "SELECT payload_json FROM studies ORDER BY study_id"
            ).fetchall()
        ]

    def create_run(self, run: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self._create_run(run)

    def _create_run(self, run: dict[str, Any]) -> dict[str, Any]:
        record = deepcopy(run)
        if "id" in record and "run_id" in record and record["id"] != record["run_id"]:
            raise ValueError("RUN_ID: id and run_id must match when both are provided")
        run_id = record.get("id", record.get("run_id"))
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("RUN_ID: run id must be a non-empty string")
        record.pop("run_id", None)
        record["id"] = run_id
        record.setdefault("status", "created")
        record.setdefault("version", 0)
        if record["status"] != "created":
            raise ValueError("RUN_STATUS: a new run must start in created status")
        if record["version"] != 0:
            raise ValueError("RUN_VERSION: a new run must have version 0")
        encoded = self._encode_record(record)
        experiment_id = record.get("experiment_id")
        if experiment_id is not None:
            self._require_experiment(str(experiment_id))
        try:
            self.connection.execute(
                "INSERT INTO runs(run_id, status, version, experiment_id, payload_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (run_id, record["status"], record["version"], experiment_id, encoded),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"ALREADY_EXISTS: run '{run_id}' already exists") from exc
        return deepcopy(record)

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            return self._get_run(run_id)

    def _get_run(self, run_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(run_id)
        return cast(dict[str, Any], json.loads(row[0]))

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._list_runs()

    def _list_runs(self) -> list[dict[str, Any]]:
        return [
            json.loads(row[0])
            for row in self.connection.execute(
                "SELECT payload_json FROM runs ORDER BY run_id"
            ).fetchall()
        ]

    # ---- event storage form (STH-009..STH-013) -------------------------------

    @staticmethod
    def _event_bytes(event: Mapping[str, Any]) -> bytes:
        """The serialization the commit path writes for an event.

        ``event_hash`` digests exactly these bytes, so a reconstructed event must
        reproduce them rather than an equivalent encoding (STH-011). Note the
        compact separators: this is *not* the state canonicalization.
        """
        return json.dumps(dict(event), sort_keys=True, separators=(",", ":")).encode()

    def _event_rows(self, run_id: str) -> list[tuple[int, str, str | None]]:
        """(rowid, payload_ref, form) for a run's events, in commit order."""
        return [
            (int(rowid), str(ref), form)
            for rowid, ref, form in self.connection.execute(
                "SELECT rowid, payload_ref, form FROM events WHERE run_id = ? ORDER BY rowid",
                (run_id,),
            ).fetchall()
        ]

    def _event_rows_since_base(self, run_id: str) -> list[tuple[int, str, str | None]]:
        """(rowid, payload_ref, form) from the run's last event base to its tail.

        The rows are walked newest first and the walk stops at the first row
        that is not a patch, so neither SQLite nor Python visits the run's
        earlier rows. A row with no recorded form predates the encoding and is
        a base (STH-008), which is why the form is tested in Python rather than
        as ``form != 'patch'`` in SQL. If the run has no base at all the whole
        list is returned, so an incomplete history is stored whole as before.
        """
        rows: list[tuple[int, str, str | None]] = []
        cursor = self.connection.execute(
            "SELECT rowid, payload_ref, form FROM events WHERE run_id = ? ORDER BY rowid DESC",
            (run_id,),
        )
        for rowid, ref, form in cursor:
            rows.append((int(rowid), str(ref), form))
            if form != FORM_PATCH:
                rows.reverse()
                return rows
        if not rows:
            return rows
        return self._event_rows(run_id)

    def _encode_event_for_storage(self, run_id: str, payload: bytes) -> tuple[str, bytes]:
        """Store this event whole or as a patch against its predecessor.

        A patch is used only when it is *strictly smaller* than the whole payload
        (STH-009) and the chain since the last base has not grown expensive. An
        unrelated predecessor therefore costs nothing rather than causing a
        regression: measured on real evidence, patching events unconditionally
        would have inflated artifacts 1.48 -> 1.76 MB, which this rule prevents.
        """
        rows = self._event_rows_since_base(run_id)
        if not rows:
            return FORM_BASE, payload
        # STH-012: only a payload that round-trips byte-for-byte may be patched,
        # because event identity compares bytes.
        try:
            current = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return FORM_BASE, payload
        if not isinstance(current, dict) or self._event_bytes(current) != payload:
            return FORM_BASE, payload
        cached = self._cached_predecessor("events", run_id, (rows[-1][0], rows[-1][1]))
        if cached is not None:
            previous = cached
        else:
            try:
                previous = self._reconstruct_event(run_id, len(rows) - 1, rows)
            except ValueError:
                return FORM_BASE, payload
        patch_bytes = json.dumps(
            encode_patch(previous, current), sort_keys=True, separators=(",", ":")
        ).encode()
        if len(patch_bytes) >= len(payload):
            return FORM_BASE, payload
        base_size, since_base = self._base_cost(rows)
        if should_write_base(since_base + len(patch_bytes), base_size, EVENT_BASE_COST_RATIO):
            return FORM_BASE, payload
        return FORM_PATCH, patch_bytes

    def _reconstruct_event(
        self, run_id: str, index: int, rows: list[tuple[int, str, str | None]]
    ) -> dict[str, Any]:
        """The event at ``index`` in commit order, rebuilt from its nearest base."""
        if not 0 <= index < len(rows):
            raise ValueError(f"EVENT_INDEX_MISSING: run '{run_id}' has no event at {index}")
        start = index
        while start >= 0 and rows[start][2] == FORM_PATCH:
            start -= 1
        if start < 0:
            raise ValueError(
                f"EVENT_BASE_MISSING: event {rows[index][0]} of run '{run_id}' has no base "
                "to reconstruct from; the history is incomplete"
            )
        event = self._decode_event_object(rows[start][1], run_id, rows[start][0])
        for step in range(start + 1, index + 1):
            patch = self._decode_event_object(rows[step][1], run_id, rows[step][0])
            event = apply_patch(event, patch)
        return event

    def _decode_event_object(self, digest: str, run_id: str, rowid: int) -> dict[str, Any]:
        try:
            decoded = json.loads(self._read_object(digest))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"EVENT_OBJECT_UNREADABLE: event {rowid} of run '{run_id}' could not be decoded"
            ) from exc
        if not isinstance(decoded, dict):
            raise ValueError(
                f"EVENT_OBJECT_UNREADABLE: event {rowid} of run '{run_id}' is not an object"
            )
        return decoded

    def iter_events(
        self, run_id: str, *, exclude_fields: tuple[str, ...] = ()
    ) -> Iterator[dict[str, Any]]:
        """A run's events, oldest first, reconstructed in a single forward pass.

        ``exclude_fields`` is applied to the *yielded copy* only. The running
        predecessor keeps every field, because dropping one before reconstruction
        would corrupt every later event in the chain (STH-013).
        """
        with self._lock:
            rows = self._event_rows(run_id)
        excluded = set(exclude_fields)
        event: dict[str, Any] = {}
        for rowid, payload_ref, form in rows:
            with self._lock:
                decoded = self._decode_event_object(payload_ref, run_id, rowid)
            if form == FORM_PATCH:
                event = apply_patch(event, decoded)
            else:
                event = decoded
            # Deep-copied for the same reason as ``iter_state_history``: a patch
            # shares unchanged nested values with its predecessor. Excluded
            # fields are skipped before copying, so they are never duplicated.
            yield {key: copy_value(value) for key, value in event.items() if key not in excluded}

    def event_marker(self, run_id: str) -> tuple[int, int]:
        """How many events a run holds, and its newest row id.

        Changes whenever a commit lands, which a run's version does not while it
        is running, so a cache over a run's evidence can tell it is stale.
        """
        with self._lock:
            row = self.connection.execute(
                "SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return int(row[0]), int(row[1])

    def list_events(
        self, run_id: str, *, exclude_fields: tuple[str, ...] = ()
    ) -> list[dict[str, Any]]:
        """A run's committed events, oldest first.

        ``exclude_fields`` drops named fields as each event is decoded, so an
        excluded value is never retained. Projecting after the fact would not
        help: the full list and the projected copy are both alive at peak.
        """
        return list(self.iter_events(run_id, exclude_fields=exclude_fields))

    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        return list(self.iter_artifacts(run_id))

    def iter_artifacts(self, run_id: str) -> Iterator[dict[str, Any]]:
        """A run's retained artifacts, oldest first, one at a time.

        The payload bytes were previously read into a list in one go, and the
        caller then built a second list of the parsed values, so both were
        resident at peak. For a study whose executors return large outputs that
        is the whole of outcome memory.

        The row index is resolved once, under the lock, so iteration is a stable
        view of the artifacts present when the call was made.
        """
        with self._lock:
            index = self.connection.execute(
                """SELECT artifacts.artifact_id, artifacts.payload_ref,
                          objects.media_type, objects.size
                   FROM artifacts JOIN objects ON objects.digest = artifacts.payload_ref
                   WHERE run_id = ? ORDER BY artifact_id""",
                (run_id,),
            ).fetchall()
        for artifact_id, payload_ref, media_type, size in index:
            with self._lock:
                try:
                    payload = self._read_object(payload_ref)
                except ValueError:
                    # The list form read every payload under one lock hold, so a
                    # purge could not land mid-read. Streaming releases the lock
                    # between rows, and artifacts are the one record type
                    # retention deletes. Distinguish that from a corrupt store
                    # by asking whether the row is still there, and say plainly
                    # that the view is no longer the one this call started with
                    # rather than reporting a missing object.
                    current = self.connection.execute(
                        "SELECT payload_ref FROM artifacts WHERE artifact_id = ? AND run_id = ?",
                        (artifact_id, run_id),
                    ).fetchone()
                    # Retention now redacts in place, replacing the payload object,
                    # so a changed reference is the same concurrent purge as a
                    # removed row.
                    if current is None or current[0] != payload_ref:
                        raise ValueError(
                            f"ARTIFACT_PURGED_DURING_READ: artifact '{artifact_id}' of run "
                            f"'{run_id}' was purged while its artifacts were being read; "
                            "retry the read"
                        ) from None
                    raise
            yield {
                "artifact_id": artifact_id,
                "payload": payload,
                "media_type": media_type,
                "size": size,
            }

    # ---- state storage form (STH-005..STH-008) -------------------------------

    def _state_rows(self, run_id: str) -> list[tuple[int, str, str | None]]:
        """(version, payload_ref, form) for a run, oldest first."""
        return [
            (int(version), str(ref), form)
            for version, ref, form in self.connection.execute(
                """SELECT state_version, payload_ref, form FROM states
                   WHERE run_id = ? ORDER BY state_version""",
                (run_id,),
            ).fetchall()
        ]

    def _state_rows_since_base(self, run_id: str) -> list[tuple[int, str, str | None]]:
        """(version, payload_ref, form) from the run's last state base to its tail.

        The versions are walked newest first and the walk stops at the first row
        that is not a patch, so neither SQLite nor Python visits the run's
        earlier rows. A row with no recorded form predates the encoding and is
        a base (STH-008), which is why the form is tested in Python rather than
        as ``form != 'patch'`` in SQL. If the run has no base at all the whole
        list is returned, so a cold ``_reconstruct_state`` raises
        ``STATE_BASE_MISSING`` exactly as it did before.
        """
        rows: list[tuple[int, str, str | None]] = []
        cursor = self.connection.execute(
            """SELECT state_version, payload_ref, form FROM states
               WHERE run_id = ? ORDER BY state_version DESC""",
            (run_id,),
        )
        for version, ref, form in cursor:
            rows.append((int(version), str(ref), form))
            if form != FORM_PATCH:
                rows.reverse()
                return rows
        if not rows:
            return rows
        return self._state_rows(run_id)

    def _encode_state_for_storage(
        self, run_id: str, previous_version: int, payload: bytes
    ) -> tuple[str, bytes]:
        """Store this commit whole or as a patch against its predecessor.

        A base is rewritten once the patches since the last base have cost more
        than a fraction of it, so reconstruction stays bounded while the stored
        bytes stay linear in what actually changed.
        """
        if previous_version <= 0:
            return FORM_BASE, payload
        rows = self._state_rows_since_base(run_id)
        if not rows or rows[-1][0] != previous_version:
            # No usable predecessor in this run: store whole rather than guess.
            return FORM_BASE, payload
        try:
            current = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return FORM_BASE, payload
        if not isinstance(current, dict):
            return FORM_BASE, payload
        cached = self._cached_predecessor("states", run_id, (rows[-1][0], rows[-1][1]))
        if cached is None:
            cached = self._reconstruct_state(run_id, previous_version, rows)
        previous = cached
        patch = encode_patch(previous, current)
        patch_bytes = json.dumps(patch, sort_keys=True, separators=(",", ":")).encode()
        base_size, since_base = self._base_cost(rows)
        if should_write_base(since_base + len(patch_bytes), base_size):
            return FORM_BASE, payload
        return FORM_PATCH, patch_bytes

    def _base_cost(self, rows: list[tuple[int, str, str | None]]) -> tuple[int, int]:
        """(size of the last base, bytes of patches committed since it).

        Scanned backwards to the most recent base rather than forwards over the
        whole run: this runs once per commit, so a forward scan cost one query
        per row already written and made committing quadratic in run length.
        """
        since = 0
        for index in range(len(rows) - 1, -1, -1):
            _key, ref, form = rows[index]
            if form != FORM_PATCH:
                return self._object_size(ref), since
            since += self._object_size(ref)
        return 0, since

    def _remember_committed(
        self,
        run_id: str,
        event_bytes: bytes,
        state_payload: Any,
        tails: Mapping[str, tuple[int, str]],
    ) -> None:
        """Cache what this commit wrote as the predecessor of the next commit."""
        for table, payload in (("events", event_bytes), ("states", state_payload)):
            try:
                decoded = json.loads(payload)
            except (TypeError, UnicodeDecodeError, json.JSONDecodeError):
                self._chain_cache.pop((table, run_id), None)
                continue
            if not isinstance(decoded, dict):
                self._chain_cache.pop((table, run_id), None)
                continue
            self._remember_predecessor(table, run_id, decoded, tails[table])

    def _cached_predecessor(
        self, table: str, run_id: str, tail: tuple[int, str]
    ) -> dict[str, Any] | None:
        """The cached predecessor, but only if it is still the row at the tail."""
        entry = self._chain_cache.get((table, run_id))
        if entry is None or entry[0] != tail:
            return None
        self._chain_cache.move_to_end((table, run_id))
        return entry[1]

    def _remember_predecessor(
        self, table: str, run_id: str, value: dict[str, Any], tail: tuple[int, str]
    ) -> None:
        """Record a just-committed record as the predecessor of the next one.

        Called only after the transaction commits, so a rolled-back write never
        becomes the base of a later patch. Keyed by the row this commit inserted,
        which the caller took from inside the transaction.
        """
        self._chain_cache[(table, run_id)] = (tail, value)
        self._chain_cache.move_to_end((table, run_id))
        while len(self._chain_cache) > _CHAIN_CACHE_LIMIT:
            self._chain_cache.popitem(last=False)

    def _object_size(self, digest: str) -> int:
        row = self.connection.execute(
            "SELECT size FROM objects WHERE digest = ?", (digest,)
        ).fetchone()
        return int(row[0]) if row else 0

    def _reconstruct_state(
        self, run_id: str, version: int, rows: list[tuple[int, str, str | None]] | None = None
    ) -> dict[str, Any]:
        """The committed state at ``version``, rebuilt from its nearest base.

        A row with no recorded form predates this encoding and is a base
        (STH-008).
        """
        rows = self._state_rows(run_id) if rows is None else rows
        index = next((i for i, row in enumerate(rows) if row[0] == version), None)
        if index is None:
            raise ValueError(f"STATE_VERSION_MISSING: run '{run_id}' has no version {version}")
        start = index
        while start >= 0 and rows[start][2] == FORM_PATCH:
            start -= 1
        if start < 0:
            raise ValueError(
                f"STATE_BASE_MISSING: version {version} of run '{run_id}' has no base to "
                "reconstruct from; the history is incomplete"
            )
        state = self._decode_state_object(rows[start][1], run_id, rows[start][0])
        for step in range(start + 1, index + 1):
            patch = self._decode_state_object(rows[step][1], run_id, rows[step][0])
            state = apply_patch(state, patch)
        return state

    def _decode_state_object(self, digest: str, run_id: str, version: int) -> dict[str, Any]:
        try:
            decoded = json.loads(self._read_object(digest))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"STATE_OBJECT_UNREADABLE: version {version} of run '{run_id}' could not be decoded"
            ) from exc
        if not isinstance(decoded, dict):
            raise ValueError(
                f"STATE_OBJECT_UNREADABLE: version {version} of run '{run_id}' is not an object"
            )
        return decoded

    def iter_state_history(self, run_id: str) -> Iterator[tuple[int, dict[str, Any]]]:
        """Committed state snapshots for a run, oldest first, one at a time.

        Each payload is read only when its version is yielded, so a consumer
        that does not retain them holds one snapshot at a time rather than the
        whole history. State accumulates across rounds, so materialising every
        version at once costs memory quadratic in population x horizon —
        prohibitive at study scale (STH-001).

        The version list is resolved once, under the lock, so iteration is a
        stable view of the versions present when the call was made; a concurrent
        writer's later commits are not observed. Each yielded snapshot is an
        independent object, so a consumer may mutate one without affecting
        another or the store.
        """
        with self._lock:
            rows = self._state_rows(run_id)
        state: dict[str, Any] = {}
        # Whether the state the next patch would apply to was actually read.
        base_readable = False
        for version, payload_ref, form in rows:
            with self._lock:
                # A missing or corrupt object raises, as it always did. Reading
                # it as an empty state would make that state the base of every
                # later patch, silently rebuilding the run on nothing.
                payload = self._read_object(payload_ref)
            decoded: Any
            try:
                decoded = json.loads(payload)
            except (UnicodeDecodeError, json.JSONDecodeError):
                decoded = None
            if form == FORM_PATCH:
                if not base_readable or not isinstance(decoded, dict):
                    raise ValueError(
                        f"STATE_BASE_UNREADABLE: version {version} of run '{run_id}' is a "
                        "patch against a state that could not be read; the history cannot "
                        "be rebuilt"
                    )
                # Applied against the version just yielded, so a whole run is
                # reconstructed in one forward pass rather than per version.
                state = apply_patch(state, decoded)
            elif isinstance(decoded, dict):
                state = decoded
                base_readable = True
            elif decoded is None:
                # An undecodable whole payload reads as empty, as it always has;
                # nothing may be patched on top of it.
                state = {}
                base_readable = False
            else:
                # Valid JSON that is not an object was never part of the history.
                base_readable = False
                continue
            # A shallow copy is not enough: a patch leaves unchanged fields as
            # the *same* nested objects as the previous version, so a consumer
            # mutating one would corrupt the running state and every later
            # snapshot. Only whole-payload rows were ever safe.
            yield version, copy_value(state)

    def state_versions(self, run_id: str) -> list[int]:
        """The committed state versions for a run, without reading any payload.

        A caller that only needs to know which versions exist should not pay to
        decode and copy every snapshot to find out.
        """
        with self._lock:
            return [version for version, _ref, _form in self._state_rows(run_id)]

    def list_state_history(self, run_id: str) -> list[tuple[int, dict[str, Any]]]:
        """Every committed state snapshot for a run, oldest first (AW-09).

        Retained for compatibility; it materialises the whole history, so
        prefer ``iter_state_history`` or one of the service's per-round access
        contracts for anything that scales with the run.
        """
        return list(self.iter_state_history(run_id))

    def latest_state(self, run_id: str) -> tuple[int, bytes, str] | None:
        """The most recent committed state, as the bytes the run committed.

        A patch row stores only the change, so the state is reconstructed and
        re-serialized canonically — reproducing the committed bytes exactly,
        which a commit's identity depends on (STH-007).
        """
        with self._lock:
            row = self.connection.execute(
                """SELECT states.state_version, states.payload_ref, objects.media_type,
                          states.form
                   FROM states JOIN objects ON objects.digest = states.payload_ref
                   WHERE run_id = ? ORDER BY state_version DESC LIMIT 1""",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            if row[3] != FORM_PATCH:
                return row[0], self._read_object(row[1]), row[2]
            return row[0], canonical_bytes(self._reconstruct_state(run_id, int(row[0]))), row[2]

    def latest_json_state(self, run_id: str) -> tuple[int, dict[str, Any]] | None:
        latest = self.latest_state(run_id)
        if latest is None:
            return None
        version, payload, _media_type = latest
        try:
            decoded = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("STATE_FORMAT: latest runtime state is not JSON") from exc
        if not isinstance(decoded, dict):
            raise ValueError("STATE_FORMAT: latest runtime state must be a JSON object")
        return version, decoded

    def transition_run(self, run_id: str, target: str, expected_version: int) -> dict[str, Any]:
        with self._lock:
            return self._transition_run(run_id, target, expected_version)

    def complete_run_with_result(
        self,
        run_id: str,
        expected_version: int,
        compute_result: Callable[[], Mapping[str, Any]],
        *,
        mismatch_reason: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Move a run to ``completed`` and write a computed result in one transaction.

        ``compute_result`` runs after the status write but before the commit,
        on this same connection: its reads see the run ``completed`` -- the
        state its readers must see, e.g. so a final round counts -- while no
        other reader sees either the status or the result until both are
        committed together. A process that dies before the commit leaves the
        run ``running`` with no result, and a later resume computes it again
        (Issue #333, criterion 14).

        When ``mismatch_reason`` is given and the computed result's ``status``
        is ``mismatched``, the same transaction settles the run ``failed``
        instead: ``mismatch_reason`` builds the ``failed_by`` from the result,
        it is written on the latest execution segment (or a new segment when
        the run recorded none), and the status and the result stay invisible to
        other readers until the one commit (Issue #339).
        """
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                row = self.connection.execute(
                    "SELECT status, version, payload_json FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    raise NotFoundError(run_id)
                status, version, payload_json = row
                if version != expected_version:
                    raise ValueError(
                        f"EXPECTED_VERSION: expected {expected_version}, found {version}"
                    )
                if "completed" not in _RUN_TRANSITIONS[status]:
                    raise ValueError(
                        f"RUN_TRANSITION: cannot transition from {status} to completed"
                    )
                record: dict[str, Any] = json.loads(payload_json)
                record["status"] = "completed"
                record["version"] = version + 1
                cursor = self.connection.execute(
                    """UPDATE runs SET status = ?, version = ?, payload_json = ?
                       WHERE run_id = ? AND version = ?""",
                    ("completed", version + 1, self._encode_record(record), run_id, version),
                )
                if cursor.rowcount != 1:
                    raise ValueError("EXPECTED_VERSION: run was modified concurrently")
                # Uncommitted: readers on this connection see the completed
                # record, which is the view the comparison is defined over.
                result = deepcopy(dict(compute_result()))
                record["replay_result"] = result
                if mismatch_reason is not None and result.get("status") == "mismatched":
                    reason = deepcopy(dict(mismatch_reason(result)))
                    executions = record.get("executions")
                    if executions is None:
                        executions = []
                    elif not isinstance(executions, list):
                        raise ValueError("RUN_EXECUTIONS: executions must be a list")
                    if executions:
                        executions[-1]["failed_by"] = reason
                    else:
                        executions.append(
                            {
                                "started_at": str(
                                    reason.get("at") or datetime.now(UTC).isoformat()
                                ),
                                "failed_by": reason,
                            }
                        )
                    record["executions"] = executions
                    record["status"] = "failed"
                cursor = self.connection.execute(
                    """UPDATE runs SET status = ?, payload_json = ?
                       WHERE run_id = ? AND version = ?""",
                    (record["status"], self._encode_record(record), run_id, version + 1),
                )
                if cursor.rowcount != 1:
                    raise ValueError("EXPECTED_VERSION: run was modified concurrently")
                self.connection.execute("COMMIT")
                return deepcopy(record)
            except BaseException:
                self.connection.execute("ROLLBACK")
                raise

    def attach_run_manifest(self, run_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
        """Attach the frozen run manifest to a run record.

        The manifest is written once, before the first execution; re-attaching
        with equal content is a no-op, and a different manifest is rejected.
        """
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                record = self._get_run(run_id)
                existing = record.get("manifest")
                if existing is not None:
                    self.connection.execute("ROLLBACK")
                    if existing != manifest:
                        raise ValueError(
                            "RUN_MANIFEST: run manifest already frozen with different content"
                        )
                    return deepcopy(record)
                record["manifest"] = deepcopy(manifest)
                record["version"] += 1
                self.connection.execute(
                    """UPDATE runs SET version = ?, payload_json = ? WHERE run_id = ?""",
                    (record["version"], self._encode_record(record), run_id),
                )
                self.connection.execute("COMMIT")
                return deepcopy(record)
            except Exception:
                self._rollback()
                raise

    def record_run_execution(self, run_id: str, execution: dict[str, Any]) -> dict[str, Any]:
        """Append one execution segment's operational settings to a run (CON-003).

        Kept beside the frozen manifest rather than inside it: the manifest pins
        what the run *is*, while settings such as concurrency may differ between
        the first execution and a resume without changing the experiment.
        """
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                record = self._get_run(run_id)
                executions = record.setdefault("executions", [])
                if not isinstance(executions, list):
                    raise ValueError("RUN_EXECUTIONS: executions must be a list")
                executions.append(deepcopy(execution))
                record["version"] += 1
                self.connection.execute(
                    """UPDATE runs SET version = ?, payload_json = ? WHERE run_id = ?""",
                    (record["version"], self._encode_record(record), run_id),
                )
                self.connection.execute("COMMIT")
                return deepcopy(execution)
            except Exception:
                self._rollback()
                raise

    def update_latest_run_execution(self, run_id: str, updates: dict[str, Any]) -> None:
        """Merge what an execution segment did into its record (CON-015)."""
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                record = self._get_run(run_id)
                executions = record.get("executions")
                if not isinstance(executions, list) or not executions:
                    self.connection.execute("ROLLBACK")
                    return
                executions[-1].update(deepcopy(updates))
                record["version"] += 1
                self.connection.execute(
                    """UPDATE runs SET version = ?, payload_json = ? WHERE run_id = ?""",
                    (record["version"], self._encode_record(record), run_id),
                )
                self.connection.execute("COMMIT")
            except Exception:
                self._rollback()
                raise

    def append_run_collection(
        self, run_id: str, field: str, item: dict[str, Any]
    ) -> dict[str, Any]:
        if field not in {"events", "artifacts", "outcomes"}:
            raise ValueError("RUN_COLLECTION: unsupported run collection")
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                record = self._get_run(run_id)
                values = record.setdefault(field, [])
                if not isinstance(values, list):
                    raise ValueError(f"RUN_COLLECTION: {field} must be a list")
                values.append(deepcopy(item))
                record["version"] += 1
                self.connection.execute(
                    """UPDATE runs SET version = ?, payload_json = ? WHERE run_id = ?""",
                    (record["version"], self._encode_record(record), run_id),
                )
                self.connection.execute("COMMIT")
                return deepcopy(item)
            except Exception:
                self._rollback()
                raise

    def pause_run(
        self,
        run_id: str,
        expected_version: int,
        paused_by: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Move a running run to ``paused`` and record why, in one transaction.

        The reason belongs on the latest execution segment. When the run has no
        segment -- a study with no model profiles records none before it pauses
        -- one is appended holding the reason, so a paused run always says why.

        The version check is the same one ``transition_run`` and ``fail_run``
        make: a writer that changed the run since the caller read it wins, and
        nothing here is written or retried.
        """
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                row = self.connection.execute(
                    "SELECT status, version, payload_json FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    raise NotFoundError(run_id)
                status, version, payload_json = row
                if version != expected_version:
                    raise ValueError(
                        f"EXPECTED_VERSION: expected {expected_version}, found {version}"
                    )
                if "paused" not in _RUN_TRANSITIONS[status]:
                    raise ValueError(f"RUN_TRANSITION: cannot transition from {status} to paused")
                record: dict[str, Any] = json.loads(payload_json)
                executions = record.get("executions")
                if executions is None:
                    executions = []
                elif not isinstance(executions, list):
                    raise ValueError("RUN_EXECUTIONS: executions must be a list")
                reason = deepcopy(dict(paused_by))
                if executions:
                    executions[-1]["paused_by"] = reason
                else:
                    executions.append(
                        {
                            "started_at": str(reason.get("at") or datetime.now(UTC).isoformat()),
                            "paused_by": reason,
                        }
                    )
                record["executions"] = executions
                record["status"] = "paused"
                record["version"] = version + 1
                cursor = self.connection.execute(
                    """UPDATE runs SET status = ?, version = ?, payload_json = ?
                       WHERE run_id = ? AND version = ?""",
                    ("paused", version + 1, self._encode_record(record), run_id, version),
                )
                if cursor.rowcount != 1:
                    raise ValueError("EXPECTED_VERSION: run was modified concurrently")
                self.connection.execute("COMMIT")
                return deepcopy(record)
            except Exception:
                self._rollback()
                raise

    def fail_run(
        self,
        run_id: str,
        expected_version: int,
        failed_by: Mapping[str, Any],
        *,
        append_segment: bool,
    ) -> dict[str, Any]:
        """Move a started run to ``failed`` and record why, in one transaction.

        The reason belongs on the execution segment of the attempt that failed.
        When that attempt recorded no segment -- a study with no model profiles,
        or a failure before the segment is appended -- a new one is appended
        holding the reason. A segment written by an earlier attempt is never
        changed.

        The version check is the same one ``transition_run`` makes: a writer
        that changed the run since the handler read it wins, and nothing here is
        written or retried.
        """
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                row = self.connection.execute(
                    "SELECT status, version, payload_json FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    raise NotFoundError(run_id)
                status, version, payload_json = row
                if version != expected_version:
                    raise ValueError(
                        f"EXPECTED_VERSION: expected {expected_version}, found {version}"
                    )
                if "failed" not in _RUN_TRANSITIONS[status]:
                    raise ValueError(f"RUN_TRANSITION: cannot transition from {status} to failed")
                record: dict[str, Any] = json.loads(payload_json)
                executions = record.get("executions")
                if executions is None:
                    executions = []
                elif not isinstance(executions, list):
                    raise ValueError("RUN_EXECUTIONS: executions must be a list")
                reason = deepcopy(dict(failed_by))
                if append_segment or not executions:
                    executions.append(
                        {
                            "started_at": str(reason.get("at") or datetime.now(UTC).isoformat()),
                            "failed_by": reason,
                        }
                    )
                else:
                    executions[-1]["failed_by"] = reason
                record["executions"] = executions
                record["status"] = "failed"
                record["version"] = version + 1
                cursor = self.connection.execute(
                    """UPDATE runs SET status = ?, version = ?, payload_json = ?
                       WHERE run_id = ? AND version = ?""",
                    ("failed", version + 1, self._encode_record(record), run_id, version),
                )
                if cursor.rowcount != 1:
                    raise ValueError("EXPECTED_VERSION: run was modified concurrently")
                self.connection.execute("COMMIT")
                return deepcopy(record)
            except Exception:
                self._rollback()
                raise

    def _transition_run(self, run_id: str, target: str, expected_version: int) -> dict[str, Any]:
        if target not in _RUN_STATUSES:
            raise ValueError(f"RUN_TRANSITION: unknown target status '{target}'")
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            row = self.connection.execute(
                "SELECT status, version, payload_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(run_id)
            status, version, payload_json = row
            if version != expected_version:
                raise ValueError(f"EXPECTED_VERSION: expected {expected_version}, found {version}")
            if target not in _RUN_TRANSITIONS[status]:
                raise ValueError(f"RUN_TRANSITION: cannot transition from {status} to {target}")
            record: dict[str, Any] = json.loads(payload_json)
            record["status"] = target
            record["version"] = version + 1
            cursor = self.connection.execute(
                """UPDATE runs SET status = ?, version = ?, payload_json = ?
                   WHERE run_id = ? AND version = ?""",
                (target, version + 1, self._encode_record(record), run_id, version),
            )
            if cursor.rowcount != 1:
                raise ValueError("EXPECTED_VERSION: run was modified concurrently")
            self.connection.execute("COMMIT")
            return record
        except Exception:
            self._rollback()
            raise

    @staticmethod
    def _encode_record(record: dict[str, Any]) -> str:
        try:
            return json.dumps(record, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("RECORD_JSON: record must contain JSON-compatible values") from exc

    def count(self, table: str) -> int:
        with self._lock:
            return self._count(table)

    def _count(self, table: str) -> int:
        if table not in {"events", "states", "artifacts", "checkpoints", "studies", "runs"}:
            raise ValueError("unknown table")
        return int(self.connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0])

    @contextmanager
    def _write_unit(self, name: str) -> Iterator[None]:
        """One all-or-nothing write. A savepoint inside a caller's transaction.

        Outside one it is BEGIN IMMEDIATE: a deferred transaction upgraded to a
        write while another connection holds the lock fails at once with
        ``database is locked`` instead of waiting out the busy timeout.
        """
        outer = self.connection.in_transaction
        self.connection.execute(f"SAVEPOINT {name}" if outer else "BEGIN IMMEDIATE")
        try:
            yield
            # Inside the try: a failed COMMIT must roll back, or the connection
            # stays in a transaction and every later unit is only a savepoint.
            self.connection.execute(f"RELEASE SAVEPOINT {name}" if outer else "COMMIT")
        except BaseException:
            self.connection.execute(f"ROLLBACK TO SAVEPOINT {name}" if outer else "ROLLBACK")
            if outer:
                self.connection.execute(f"RELEASE SAVEPOINT {name}")
            raise

    def record_package_version(
        self,
        study_id: str,
        version: int,
        content_hash: str,
        parent_version: int | None,
        status: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Append one immutable StudyPackageVersion row (LIFE-001/002).

        One savepoint around the implied study and the version: the connection
        autocommits, so a study created here survived a version that was then
        refused -- a phantom study with no package, the class record_study_build
        was already fixed for.
        """
        with self._lock:
            with self._write_unit("record_package_version"):
                return self._record_package_version(
                    study_id, version, content_hash, parent_version, status, payload
                )

    def _record_package_version(
        self,
        study_id: str,
        version: int,
        content_hash: str,
        parent_version: int | None,
        status: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        self._ensure_study(study_id, str(payload.get("title", study_id)))
        existing = self.connection.execute(
            """SELECT status, content_hash FROM package_versions
               WHERE study_id = ? AND version = ?""",
            (study_id, version),
        ).fetchone()
        if existing is not None:
            if status == "approved" and existing[0] == "draft":
                # Approval transitions the version row; content is never rewritten.
                # The approval-time digest must equal the recorded draft digest.
                if existing[1] != content_hash:
                    raise ValueError(
                        "APPROVAL_HASH_MISMATCH: approved content hash "
                        f"{content_hash[:12]} differs from the recorded draft hash "
                        f"{existing[1][:12]} of version {version}"
                    )
                self.connection.execute(
                    """UPDATE package_versions SET status = ?, payload_json = ?
                       WHERE study_id = ? AND version = ?""",
                    (status, self._encode_record(payload), study_id, version),
                )
            elif existing[1] != content_hash:
                raise ValueError(
                    f"PACKAGE_VERSION_EXISTS: version {version} of '{study_id}' is immutable"
                )
            return {
                "study_id": study_id,
                "version": version,
                "content_hash": content_hash,
                "parent_version": parent_version,
                "status": status,
            }
        row = (
            study_id,
            version,
            content_hash,
            parent_version,
            status,
            self._encode_record(payload),
            str(payload.get("snapshot_digest", "")),
        )
        try:
            self.connection.execute(
                """INSERT INTO package_versions(
                       study_id, version, content_hash, parent_version, status,
                       payload_json, snapshot_digest
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                row,
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                f"PACKAGE_VERSION_EXISTS: version {version} of '{study_id}' is immutable"
            ) from exc
        return {
            "study_id": study_id,
            "version": version,
            "content_hash": content_hash,
            "parent_version": parent_version,
            "status": status,
        }

    def list_package_versions(self, study_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "study_id": study_id,
                    "version": version,
                    "content_hash": content_hash,
                    "parent_version": parent_version,
                    "status": status,
                    "snapshot_digest": snapshot_digest,
                }
                for (
                    _study_id,
                    version,
                    content_hash,
                    parent_version,
                    status,
                    snapshot_digest,
                ) in (
                    self.connection.execute(
                        """SELECT study_id, version, content_hash, parent_version, status,
                               snapshot_digest
                           FROM package_versions WHERE study_id = ? ORDER BY version""",
                        (study_id,),
                    )
                )
            ]

    def create_experiment(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist one Experiment record referencing a build and protocol (LIFE-003)."""
        with self._lock:
            record = deepcopy(payload)
            experiment_id = record.get("id", record.get("experiment_id"))
            if not isinstance(experiment_id, str) or not experiment_id:
                raise ValueError("EXPERIMENT_ID: experiment id must be a non-empty string")
            self._require_study(str(record["study_id"]))
            build_hash = self._require_build(str(record["build_ref"]))
            try:
                self.connection.execute(
                    """INSERT INTO experiments(
                           experiment_id, study_id, build_ref, build_hash, protocol_hash,
                           created_at, payload_json
                       ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        experiment_id,
                        str(record["study_id"]),
                        str(record["build_ref"]),
                        build_hash,
                        str(record["protocol_hash"]),
                        str(record.get("created_at", "")),
                        self._encode_record(record),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"ALREADY_EXISTS: experiment '{experiment_id}' already exists"
                ) from exc
            return deepcopy(record)

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        with self._lock:
            row = self.connection.execute(
                "SELECT payload_json FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(experiment_id)
            return cast(dict[str, Any], json.loads(row[0]))

    def list_experiments(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                json.loads(row[0])
                for row in self.connection.execute(
                    "SELECT payload_json FROM experiments ORDER BY experiment_id"
                ).fetchall()
            ]

    def record_process_instances(self, run_id: str, rows: list[dict[str, Any]]) -> int:
        """Bulk-record ProcessInstance rows for one run (AW-15)."""
        with self._lock:
            self._require_run(run_id)
            for row in rows:
                self.connection.execute(
                    """INSERT OR REPLACE INTO process_instances(
                           instance_id, run_id, process_id, phase, attempt, status, payload_json
                       ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(row["id"]),
                        run_id,
                        str(row["process_id"]),
                        int(row["phase"]),
                        int(row["attempt"]),
                        str(row["status"]),
                        self._encode_record(row),
                    ),
                )
            return len(rows)

    def list_process_instances(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                json.loads(row[0])
                for row in self.connection.execute(
                    """SELECT payload_json FROM process_instances
                       WHERE run_id = ? ORDER BY instance_id""",
                    (run_id,),
                ).fetchall()
            ]

    def record_study_build(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist one StudyBuild lifecycle record (LIFE-002/003)."""
        with self._lock:
            record = deepcopy(payload)
            build_hash = str(record["build_hash"])
            study_id = str(record["study_id"])
            # One unit: the implied study and its version-0 placeholder were
            # committed before the build row, so a refused build left a study
            # behind that nothing had recorded. A savepoint, because a caller may
            # already hold a transaction.
            with self._write_unit("record_study_build"):
                self._record_study_build(record, build_hash, study_id)
            return deepcopy(record)

    def _record_study_build(self, record: dict[str, Any], build_hash: str, study_id: str) -> None:
        self._ensure_study(study_id, study_id)
        package_version = int(record["package_version"])
        if package_version == 0:
            # Unversioned packages (direct source compiles) get a version-0
            # lifecycle placeholder so the composite FK stays satisfiable.
            existing = self.connection.execute(
                "SELECT 1 FROM package_versions WHERE study_id = ? AND version = 0",
                (study_id,),
            ).fetchone()
            if existing is None:
                self.connection.execute(
                    """INSERT INTO package_versions(
                           study_id, version, content_hash, parent_version, status,
                           payload_json
                       ) VALUES (?, ?, ?, NULL, 'draft', ?)""",
                    (
                        study_id,
                        0,
                        str(record.get("package_content_hash", "")),
                        '{"title": "' + study_id + '"}',
                    ),
                )
        try:
            self.connection.execute(
                """INSERT INTO study_builds(
                       build_hash, study_id, package_version, package_content_hash,
                       compiler_version, created_at, payload_json
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    build_hash,
                    str(record["study_id"]),
                    int(record["package_version"]),
                    str(record.get("package_content_hash", "")),
                    str(record["compiler_version"]),
                    str(record["created_at"]),
                    self._encode_record(record),
                ),
            )
        except sqlite3.IntegrityError as exc:
            if "FOREIGN KEY" in str(exc):
                raise ValueError(
                    f"FK_VIOLATION: build references unknown study {record['study_id']}"
                ) from exc
            raise ValueError(f"ALREADY_EXISTS: build '{build_hash}' already recorded") from exc

    def list_study_builds(self, study_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if study_id is not None:
                rows = self.connection.execute(
                    """SELECT payload_json FROM study_builds
                       WHERE study_id = ? ORDER BY created_at""",
                    (study_id,),
                ).fetchall()
            else:
                rows = self.connection.execute(
                    "SELECT payload_json FROM study_builds ORDER BY created_at"
                ).fetchall()
            return [json.loads(row[0]) for row in rows]

    # How many idempotency records are kept; the oldest beyond it are evicted.
    IDEMPOTENCY_LIMIT = 10_000
    _IDEMPOTENCY_ENVELOPE = "genesis.idempotency/1"

    def acquire_run_lease(self, run_id: str, owner: str, ttl_seconds: float) -> None:
        """Claim the right to execute a run, across processes, for ``ttl_seconds``.

        Refused while another owner holds an unexpired lease. An expired lease --
        its holder stopped renewing, having crashed or been suspended -- is taken
        over. Taken in one immediate transaction so two claimants cannot both win.
        """
        now = datetime.now(UTC)
        expires = (now + timedelta(seconds=ttl_seconds)).isoformat()
        with self._lock:
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                row = self.connection.execute(
                    "SELECT owner, expires_at FROM run_leases WHERE run_id = ?", (run_id,)
                ).fetchone()
                if row is not None and row[0] != owner and datetime.fromisoformat(row[1]) > now:
                    raise ValueError(
                        f"RUN_ALREADY_EXECUTING: run '{run_id}' is being executed by another "
                        f"process ({row[0]}); its lease expires at {row[1]}. If that process has "
                        "stopped, resume the run after then."
                    )
                self.connection.execute(
                    """INSERT INTO run_leases(run_id, owner, acquired_at, expires_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(run_id) DO UPDATE SET
                           owner = excluded.owner,
                           acquired_at = excluded.acquired_at,
                           expires_at = excluded.expires_at""",
                    (run_id, owner, now.isoformat(), expires),
                )
                self.connection.execute("COMMIT")
            except Exception:
                self._rollback()
                raise

    def renew_run_lease(self, run_id: str, owner: str, ttl_seconds: float) -> bool:
        """Extend a lease this owner still holds; False once another owner has it."""
        expires = (datetime.now(UTC) + timedelta(seconds=ttl_seconds)).isoformat()
        with self._lock:
            updated = self.connection.execute(
                "UPDATE run_leases SET expires_at = ? WHERE run_id = ? AND owner = ?",
                (expires, run_id, owner),
            ).rowcount
        return bool(updated)

    def release_run_lease(self, run_id: str, owner: str) -> None:
        with self._lock:
            self.connection.execute(
                "DELETE FROM run_leases WHERE run_id = ? AND owner = ?", (run_id, owner)
            )

    def record_idempotency(
        self, key: str, response: dict[str, Any], payload_hash: str | None = None
    ) -> None:
        """Remember a request's result under its key, bound to what was requested.

        Only the response was stored, so a key reused with a different body
        returned the first result and never made the second; and every key was
        kept forever. The request digest is stored with it, and the table is
        bounded to the most recent ``IDEMPOTENCY_LIMIT`` keys.
        """
        record = {
            "envelope": self._IDEMPOTENCY_ENVELOPE,
            "payload_hash": payload_hash,
            "response": response,
        }
        with self._lock:
            self.connection.execute(
                """INSERT OR REPLACE INTO idempotency(
                       idempotency_key, response_json, created_at
                   ) VALUES (?, ?, ?)""",
                (key, json.dumps(record, sort_keys=True), datetime.now(UTC).isoformat()),
            )
            self.connection.execute(
                """DELETE FROM idempotency WHERE idempotency_key NOT IN (
                       SELECT idempotency_key FROM idempotency
                       ORDER BY created_at DESC LIMIT ?
                   )""",
                (self.IDEMPOTENCY_LIMIT,),
            )

    def get_idempotency(self, key: str, payload_hash: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT response_json FROM idempotency WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            stored = json.loads(row[0])
            if not (
                isinstance(stored, dict) and stored.get("envelope") == self._IDEMPOTENCY_ENVELOPE
            ):
                return cast(dict[str, Any], stored)  # recorded before requests were bound
            if payload_hash is not None and stored.get("payload_hash") not in (None, payload_hash):
                raise ValueError(
                    "IDEMPOTENCY_CONFLICT: the key was already used with a different payload"
                )
            return cast(dict[str, Any], stored["response"])

    def _require_study(self, study_id: str) -> None:
        row = self.connection.execute(
            "SELECT 1 FROM studies WHERE study_id = ?", (study_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"FK_VIOLATION: unknown study '{study_id}'")

    def _ensure_study(self, study_id: str, fallback_title: str) -> None:
        """Create the implied Study record when the study is not yet registered."""
        row = self.connection.execute(
            "SELECT 1 FROM studies WHERE study_id = ?", (study_id,)
        ).fetchone()
        if row is not None:
            return
        self.connection.execute(
            """INSERT INTO studies(study_id, payload_json) VALUES (?, ?)""",
            (
                study_id,
                self._encode_record(
                    {
                        "id": study_id,
                        "title": fallback_title,
                        "status": "draft",
                        "version": 0,
                    }
                ),
            ),
        )

    def _require_build(self, build_ref: str) -> str:
        """Resolve a build reference to its recorded StudyBuild hash.

        A build reference resolves by hash name or by recorded path; the
        resolved hash backs the ``experiments.build_hash`` column FK.
        """
        build_hash = Path(build_ref).name
        row = self.connection.execute(
            "SELECT 1 FROM study_builds WHERE build_hash = ?", (build_hash,)
        ).fetchone()
        if row is not None:
            return build_hash
        for row in self.connection.execute(
            "SELECT build_hash, payload_json FROM study_builds"
        ).fetchall():
            record = cast(dict[str, Any], json.loads(row[1]))
            if str(record.get("path", "")) == str(build_ref):
                return str(row[0])
        raise ValueError(f"FK_VIOLATION: unknown build '{build_hash}'")

    def _require_run(self, run_id: str) -> None:
        row = self.connection.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"FK_VIOLATION: unknown run '{run_id}'")

    def _require_experiment(self, experiment_id: str) -> None:
        row = self.connection.execute(
            "SELECT 1 FROM experiments WHERE experiment_id = ?", (experiment_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"FK_VIOLATION: unknown experiment '{experiment_id}'")

    def schema_version(self) -> int:
        return int(self.connection.execute("PRAGMA user_version").fetchone()[0])

    @property
    def current_schema_version(self) -> int:
        return _SCHEMA_VERSION

    def retention_purge(self, run_id: str, process_ids: Collection[str] | None = None) -> int:
        """Redact raw provider responses from a run's artifact payloads (AW-20).

        Only artifacts produced by ``process_ids`` -- the processes whose retention
        declares a purge; every process when ``None`` -- are touched, and in them
        only the raw-response fields are replaced. Outputs, lineage and declared
        artifacts remain, so outcomes and replay still read them. Matching the
        bytes ``"response"`` anywhere in a payload, as this once did, deleted any
        artifact that merely contained that word. The immutable event ledger is
        untouched. Returns the number of artifact payloads rewritten.
        """
        wanted = None if process_ids is None else {str(item) for item in process_ids}
        with self._lock:
            rows = self.connection.execute(
                "SELECT artifact_id, payload_ref FROM artifacts WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            rewritten = 0
            replaced: list[str] = []
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                for artifact_id, payload_ref in rows:
                    try:
                        payload = json.loads(self._read_object(payload_ref))
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if not isinstance(payload, dict):
                        continue
                    producer = payload.get("process_id") or payload.get("producer_process")
                    if wanted is not None and str(producer) not in wanted:
                        continue
                    redacted, changed = _redact_raw_responses(payload)
                    if not changed:
                        continue
                    ref = self.object_store.put(json.dumps(redacted, sort_keys=True).encode())
                    self._record_object(ref)
                    self.connection.execute(
                        "UPDATE artifacts SET payload_ref = ? WHERE artifact_id = ? AND run_id = ?",
                        (ref.digest, artifact_id, run_id),
                    )
                    rewritten += 1
                    replaced.append(payload_ref)
                # Reference-aware collection of the payloads just replaced, by the
                # one rule the file pass below also uses: checking four tables
                # here and every reference there dropped the metadata row of an
                # object a package snapshot still named, while keeping its file.
                referenced = self._referenced_digests() if replaced else set()
                for digest in replaced:
                    if digest not in referenced:
                        self.connection.execute("DELETE FROM objects WHERE digest = ?", (digest,))
                self.connection.execute("COMMIT")
            except Exception:
                self._rollback()
                raise
            for digest in replaced:
                if digest in referenced:
                    continue
                self.object_store._metadata.pop(digest, None)
                object_path = self.object_store.root / digest[:2] / digest[2:]
                if object_path.is_file():
                    object_path.unlink()
            return rewritten

    def _referenced_digests(self) -> set[str]:
        """Every object digest a stored record refers to (M6).

        Payload references from the run tables, package snapshots, and -- to be
        safe -- any digest quoted inside a stored JSON record.
        """
        referenced: set[str] = set()
        for table in ("events", "states", "artifacts", "checkpoints"):
            referenced.update(
                str(row[0]) for row in self.connection.execute(f"SELECT payload_ref FROM {table}")
            )
        if "snapshot_digest" in self._table_columns("package_versions"):
            referenced.update(
                str(row[0])
                for row in self.connection.execute(
                    "SELECT snapshot_digest FROM package_versions WHERE snapshot_digest IS NOT NULL"
                )
            )
        for table in ("runs", "studies", "package_versions", "study_builds", "experiments"):
            if "payload_json" not in self._table_columns(table):
                continue
            for (text,) in self.connection.execute(f"SELECT payload_json FROM {table}"):
                referenced.update(_DIGEST_PATTERN.findall(str(text or "")))
        return referenced

    def unreferenced_objects(self, *, grace_seconds: float = 3600.0) -> list[tuple[str, int]]:
        """Object files no stored record references, older than ``grace_seconds``.

        Files are written before the transaction that records them commits, so a
        young unreferenced file may belong to a commit still in flight.
        """
        import time as _time

        cutoff = _time.time() - max(0.0, float(grace_seconds))
        with self._lock:
            referenced = self._referenced_digests()
            orphans: list[tuple[str, int]] = []
            for path in sorted(self.object_store.root.glob("??/*")):
                if not path.is_file() or path.name.startswith("."):
                    continue
                digest = path.parent.name + path.name
                if digest in referenced:
                    continue
                stat_result = path.stat()
                if stat_result.st_mtime > cutoff:
                    continue
                orphans.append((digest, int(stat_result.st_size)))
            return orphans

    def collect_unreferenced_objects(
        self, *, apply: bool = False, grace_seconds: float = 3600.0
    ) -> dict[str, Any]:
        """Report, and with ``apply`` remove, unreferenced object files (M6).

        A failed commit leaves the object files it wrote behind, and nothing
        reclaimed them. Removal re-checks references under the lock, so a record
        committed since the scan keeps its object.
        """
        with self._lock:
            orphans = self.unreferenced_objects(grace_seconds=grace_seconds)
            removed = 0
            if apply:
                referenced = self._referenced_digests()
                for digest, _size in orphans:
                    if digest in referenced:
                        continue
                    self.connection.execute("DELETE FROM objects WHERE digest = ?", (digest,))
                    self.object_store._metadata.pop(digest, None)
                    object_path = self.object_store.root / digest[:2] / digest[2:]
                    if object_path.is_file():
                        object_path.unlink()
                        removed += 1
            return {
                "unreferenced_objects": len(orphans),
                "unreferenced_bytes": sum(size for _digest, size in orphans),
                "removed_objects": removed,
                "applied": bool(apply),
                "grace_seconds": float(grace_seconds),
            }

    def backup_to(self, destination: str | Path) -> Path:
        """Back up the database and the object store it refers to (M5).

        The database is copied with SQLite's safe backup API, so a payload kept
        inline in ``objects.content`` travels in it. The payloads recorded as
        files are copied beside it into ``<destination>.objects``. A database
        backup alone restores records whose evidence is missing. Restore by
        placing the two at ``.genesis/genesis.db`` and ``.genesis/objects``.
        """
        import shutil as _shutil

        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup = sqlite3.connect(str(target), isolation_level=None, check_same_thread=False)
        try:
            with self._lock:
                self.connection.backup(backup)
                referenced = self._referenced_digests()
        finally:
            backup.close()
        objects_target = self.objects_backup_path(target)
        for digest in sorted(referenced):
            source = self.object_store.root / digest[:2] / digest[2:]
            if not source.is_file():
                continue
            copy = objects_target / digest[:2] / digest[2:]
            if copy.is_file() and copy.stat().st_size == source.stat().st_size:
                continue
            copy.parent.mkdir(parents=True, exist_ok=True)
            _shutil.copy2(source, copy)
        objects_target.mkdir(parents=True, exist_ok=True)
        return target

    @staticmethod
    def objects_backup_path(target: str | Path) -> Path:
        """Where ``backup_to`` places the object files for a database backup."""
        target = Path(target)
        return target.with_name(f"{target.name}.objects")

    def close(self) -> None:
        with self._lock:
            self._chain_cache.clear()
            self.connection.close()
