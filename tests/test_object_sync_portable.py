"""``ObjectStore.put`` on native Windows skips only the directory sync (d23, d24).

Issue #44 (milestone performance-2, slice ``object-sync-portable``). On native
Windows, ``os.open`` on a directory raises ``PermissionError``, so ``put`` failed
after the object was already renamed into place. The fix skips the directory
open and fsync there, decided by the platform alone, and keeps the file fsync
and the rename. Every other platform keeps both fsyncs (file, then directory,
after the rename) and still raises on a directory error.

No native Windows machine is available, so Windows is simulated: the platform
hook the researcher named, ``genesis.persistence._is_native_windows()``, is
replaced through ``monkeypatch``, and ``os.open`` is made to refuse
directories, as it does on Windows.

The entry points are those the Issue names: ``ObjectStore.put`` and
``ObjectStore.get``, ``PersistenceCoordinator.commit_process_result`` and its
readers (``iter_events``, ``iter_artifacts``, ``latest_state``), and the
module-level ``_is_native_windows`` hook. The hook is looked up inside each
test, so the file collects on a base that does not have it.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from genesis.persistence import ObjectStore, PersistenceCoordinator

# ---- helpers ------------------------------------------------------------------


def _set_platform(monkeypatch: pytest.MonkeyPatch, *, windows: bool) -> None:
    """Make ``persistence`` read the platform as native Windows, or as not."""
    from genesis import persistence

    assert callable(getattr(persistence, "_is_native_windows", None)), (
        "genesis.persistence must define the module-level platform hook _is_native_windows()"
    )
    monkeypatch.setattr(persistence, "_is_native_windows", lambda: windows)


def _refuse_directory_open(
    monkeypatch: pytest.MonkeyPatch, log: list[tuple[str, Any]] | None = None
) -> list[str]:
    """``os.open`` raises ``PermissionError`` on a directory, as on Windows.

    Returns the list of directories something tried to open.
    """
    attempts: list[str] = []
    real_open = os.open

    def fake_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if os.path.isdir(path):
            attempts.append(os.fspath(path))
            if log is not None:
                log.append(("open-dir", os.fspath(path)))
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fake_open)
    return attempts


def _spy_syncs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Log ``os.fsync`` (kind and inode), ``os.replace`` and directory opens, in order."""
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


def _digest_path(root: Path, payload: bytes) -> Path:
    digest = hashlib.sha256(payload).hexdigest()
    return root / digest[:2] / digest[2:]


def _store(root: Path) -> PersistenceCoordinator:
    return PersistenceCoordinator(root / "genesis.db", root / "objects")


def _large_commit(run_id: str) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """One process result whose artifact is at or above the inline limit."""
    from genesis.persistence import _INLINE_OBJECT_LIMIT

    blob = "a" * (_INLINE_OBJECT_LIMIT + 64)
    artifact = json.dumps({"run": run_id, "blob": blob}, sort_keys=True).encode()
    assert len(artifact) >= _INLINE_OBJECT_LIMIT
    return (
        {
            "event_id": f"{run_id}-event-1",
            "run_id": run_id,
            "kind": "process_completed",
            "process_id": "react",
            "phase": 1,
        },
        {
            "run_id": run_id,
            "state_version": 1,
            "payload": json.dumps({"run": run_id, "round": 1}, sort_keys=True).encode(),
        },
        [{"artifact_id": f"{run_id}-artifact-1", "run_id": run_id, "payload": artifact}],
    )


def _read_back(store: PersistenceCoordinator, run_id: str) -> dict[str, Any]:
    latest = store.latest_state(run_id)
    return {
        "events": list(store.iter_events(run_id)),
        "artifacts": [
            {
                "artifact_id": row["artifact_id"],
                "payload": row["payload"],
                "media_type": row["media_type"],
                "size": row["size"],
            }
            for row in store.iter_artifacts(run_id)
        ],
        "latest": latest,
    }


# ---- the platform hook ----------------------------------------------------------


def test_platform_hook_reads_native_windows_from_os_name():
    from genesis import persistence

    hook = getattr(persistence, "_is_native_windows", None)
    assert callable(hook), "genesis.persistence must define _is_native_windows()"
    assert hook() is (os.name == "nt")


# ---- criterion 1: put works on native Windows (regression) ---------------------


def test_put_on_native_windows_stores_and_reads_back_a_new_object(tmp_path, monkeypatch):
    _set_platform(monkeypatch, windows=True)
    attempts = _refuse_directory_open(monkeypatch)
    store = ObjectStore(tmp_path / "objects")
    payload = b"windows payload " * 512

    ref = store.put(payload, "application/octet-stream")

    path = _digest_path(tmp_path / "objects", payload)
    assert ref.digest == hashlib.sha256(payload).hexdigest()
    assert ref.size == len(payload)
    assert path.is_file()
    assert path.read_bytes() == payload
    assert store.get(ref) == payload
    assert attempts == [], f"put opened a directory on native Windows: {attempts}"
    assert not list((tmp_path / "objects").rglob(".object-*")), "a temporary was left behind"


# ---- criterion 2: one file fsync, before the rename, and no directory opened -----


def test_put_on_native_windows_fsyncs_the_file_once_before_the_rename(tmp_path, monkeypatch):
    _set_platform(monkeypatch, windows=True)
    log = _spy_syncs(monkeypatch)
    # Installed over the spy: a directory open is logged, then refused.
    attempts = _refuse_directory_open(monkeypatch, log)
    store = ObjectStore(tmp_path / "objects")
    payload = b"one file sync " * 256

    store.put(payload)

    path = _digest_path(tmp_path / "objects", payload)
    fsyncs = [entry for entry in log if entry[0] == "fsync"]
    assert fsyncs == [("fsync", ("file", path.stat().st_ino))], fsyncs
    replaces = [index for index, entry in enumerate(log) if entry[0] == "replace"]
    assert len(replaces) == 1, log
    assert log[replaces[0]][1][1] == os.fspath(path)
    assert log.index(fsyncs[0]) < replaces[0], "the file was not fsynced before the rename"
    assert attempts == [], f"put opened a directory on native Windows: {attempts}"
    assert not [entry for entry in log if entry[0] == "open-dir"], log


# ---- criterion 3: a large process-result commit on Windows reads back the same ---


def test_large_commit_on_native_windows_reads_back_as_without_the_simulation(tmp_path, monkeypatch):
    run_id = "run-portable"
    plain_root = tmp_path / "plain"
    plain = _store(plain_root)
    try:
        plain.commit_process_result(*_large_commit(run_id))
        expected = _read_back(plain, run_id)
    finally:
        plain.close()

    windows_root = tmp_path / "windows"
    windows = _store(windows_root)
    try:
        _set_platform(monkeypatch, windows=True)
        attempts = _refuse_directory_open(monkeypatch)
        windows.commit_process_result(*_large_commit(run_id))
        assert attempts == [], f"the commit opened a directory on native Windows: {attempts}"
        monkeypatch.undo()
        assert _read_back(windows, run_id) == expected
    finally:
        windows.close()

    reopened = _store(windows_root)
    try:
        assert _read_back(reopened, run_id) == expected
    finally:
        reopened.close()


# ---- criterion 4: other platforms fsync the file, then the directory -----------


def test_put_off_windows_fsyncs_file_then_directory_after_the_rename(tmp_path, monkeypatch):
    _set_platform(monkeypatch, windows=False)
    log = _spy_syncs(monkeypatch)
    store = ObjectStore(tmp_path / "objects")
    payload = b"two syncs " * 256

    store.put(payload)

    path = _digest_path(tmp_path / "objects", payload)
    fsyncs = [entry for entry in log if entry[0] == "fsync"]
    assert fsyncs == [
        ("fsync", ("file", path.stat().st_ino)),
        ("fsync", ("dir", path.parent.stat().st_ino)),
    ], fsyncs
    replace = next(index for index, entry in enumerate(log) if entry[0] == "replace")
    assert log.index(fsyncs[0]) < replace < log.index(fsyncs[1]), log


# ---- criterion 5: other platforms still raise on a directory error -------------


def test_put_off_windows_raises_when_the_directory_cannot_be_opened(tmp_path, monkeypatch):
    _set_platform(monkeypatch, windows=False)
    _refuse_directory_open(monkeypatch)
    store = ObjectStore(tmp_path / "objects")

    with pytest.raises(PermissionError):
        store.put(b"directory refused " * 64)


def test_put_off_windows_raises_when_the_directory_fsync_fails(tmp_path, monkeypatch):
    _set_platform(monkeypatch, windows=False)
    real_fsync = os.fsync

    def failing_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(5, "Input/output error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", failing_fsync)
    store = ObjectStore(tmp_path / "objects")

    with pytest.raises(OSError, match="Input/output error"):
        store.put(b"directory sync fails " * 64)
