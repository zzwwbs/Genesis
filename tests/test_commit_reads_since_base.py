"""A commit reads only its run's rows from the last base on (performance, slice 1).

Committing an event and its state chooses each record's storage form against
its predecessor, and that choice needs only the rows of the run from its last
base to its tail. These tests pin two things through ``commit_process_result``
and the store's readers:

* bounded reads (criteria 1 and 2): the ``events`` and ``states`` rows a commit
  receives from the database are counted by wrapping the store's connection, so
  any query form is counted, and must not exceed the rows from the last base
  (a row whose ``form`` is not ``patch``, NULL included) to the tail, plus one;
* unchanged bytes (criteria 3 to 6): the ``(form, payload_ref)`` of every row,
  every ``event_hash`` and ``commit_hash``, and what the readers return, are the
  values recorded on dev before the change.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

# ---- counting the rows a commit receives -----------------------------------

# The commit path's own probes, outside the encode functions and outside this
# slice: the state-version check (an aggregate, one row) and the idempotency
# lookup by event id. They are not reads of the run's history.
_PROBES = {
    "select coalesce(max(state_version), 0) from states where run_id = ?",
    "select event_hash, commit_hash from events where event_id = ?",
}


def _normalize(sql: str) -> str:
    return " ".join(sql.split()).lower()


class _RowCounter:
    """Rows of ``events`` / ``states`` of one run returned to Python."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.counts = {"events": 0, "states": 0}

    def tables(self, sql: str, params: Any) -> list[str]:
        text = _normalize(sql)
        if text in _PROBES:
            return []
        try:
            values = list(params.values()) if isinstance(params, dict) else list(params)
        except TypeError:
            values = []
        if self.run_id not in values and repr(self.run_id) not in text:
            return []
        return [table for table in ("events", "states") if re.search(rf"\b{table}\b", text)]

    def add(self, tables: list[str], rows: int) -> None:
        for table in tables:
            self.counts[table] += rows


class _CountingCursor:
    def __init__(self, cursor: Any, counter: _RowCounter, tables: list[str]) -> None:
        self._cursor = cursor
        self._counter = counter
        self._tables = tables

    def execute(self, sql: str, params: Any = ()) -> _CountingCursor:
        self._cursor.execute(sql, params)
        self._tables = self._counter.tables(sql, params)
        return self

    def fetchone(self) -> Any:
        row = self._cursor.fetchone()
        if row is not None:
            self._counter.add(self._tables, 1)
        return row

    def fetchall(self) -> list[Any]:
        rows = self._cursor.fetchall()
        self._counter.add(self._tables, len(rows))
        return rows

    def fetchmany(self, *args: Any) -> list[Any]:
        rows = self._cursor.fetchmany(*args)
        self._counter.add(self._tables, len(rows))
        return rows

    def __iter__(self) -> _CountingCursor:
        return self

    def __next__(self) -> Any:
        row = next(self._cursor)
        self._counter.add(self._tables, 1)
        return row

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class _CountingConnection:
    """Stands in for ``store.connection`` and counts what each query returns."""

    def __init__(self, connection: Any, counter: _RowCounter) -> None:
        self._connection = connection
        self._counter = counter

    def execute(self, sql: str, params: Any = ()) -> _CountingCursor:
        cursor = self._connection.execute(sql, params)
        return _CountingCursor(cursor, self._counter, self._counter.tables(sql, params))

    def cursor(self, *args: Any) -> _CountingCursor:
        return _CountingCursor(self._connection.cursor(*args), self._counter, [])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def _since_base(store: Any, table: str, run_id: str) -> tuple[int, int]:
    """(rows from the last base to the tail, all rows) of a run, read directly.

    A base is any row whose form is not ``patch``; NULL predates the encoding
    and is a base (STH-008). With no base at all, every row counts.
    """
    order = "rowid" if table == "events" else "state_version"
    forms = [
        form
        for (form,) in store.connection.execute(
            f"SELECT form FROM {table} WHERE run_id = ? ORDER BY {order}", (run_id,)
        ).fetchall()
    ]
    last_base = max((i for i, form in enumerate(forms) if form != "patch"), default=0)
    return len(forms) - last_base, len(forms)


def _counted_commit(store: Any, run_id: str, event: dict, state: dict) -> dict[str, int]:
    counter = _RowCounter(run_id)
    real = store.connection
    store.connection = _CountingConnection(real, counter)
    try:
        store.commit_process_result(event, state, [])
    finally:
        store.connection = real
    return counter.counts


# ---- histories ---------------------------------------------------------------


def _open(path: Path) -> Any:
    from genesis.persistence import PersistenceCoordinator

    return PersistenceCoordinator(path / "db.sqlite", path / "objects")


def _state_bytes(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True).encode()


def _event(run_id: str, n: int, context: dict) -> dict[str, Any]:
    return {
        "event_id": f"{run_id}-e{n}",
        "invocation_id": f"{run_id}-i{n}",
        "run_id": run_id,
        "kind": "process_completed",
        "phase": n,
        "state_version": n,
        "context": context,
    }


def _recent(n: int) -> list[dict[str, Any]]:
    return [{"i": n - j, "t": f"note-{n - j}-" + "x" * 20} for j in range(3)]


def _context(run_id: str, n: int) -> dict[str, Any]:
    return {"doc": ("d" + run_id) * 750, "recent": _recent(n)}


def _state(run_id: str, n: int) -> dict[str, Any]:
    return {"blob": ("s" + run_id) * 750, "n": n, "recent": _recent(n)}


def _commit(store: Any, run_id: str, n: int, context: dict | None = None, state=None) -> dict:
    event = _event(run_id, n, context if context is not None else _context(run_id, n))
    payload = state if state is not None else _state(run_id, n)
    store.commit_process_result(
        event, {"run_id": run_id, "state_version": n, "payload": _state_bytes(payload)}, []
    )
    return event


def _unrelated_context(n: int) -> dict[str, Any]:
    # Wholly different from its neighbours: no patch can be smaller than it.
    return {f"other-{n}": [f"q{n}-{k}" for k in range(300)]}


def _non_round_trip_context() -> dict[str, Any]:
    # Two distinct NaN keys serialize to the same JSON key, so the bytes do not
    # survive a decode and re-encode (STH-012); the event must be stored whole.
    return {"doc": "d" * 1500, "odd": {float("nan"): 1, float("nan"): 2}}


def _build_interleaved(path: Path) -> Any:
    """Criterion 3's history: two interleaved runs, specials, a reopen partway."""
    store = _open(path)
    for run_id in ("a", "b"):
        store.create_run({"id": run_id, "study_id": "s"})
    for n in range(1, 101):
        for run_id in ("a", "b"):
            context = None
            if run_id == "a" and n == 40:
                context = _unrelated_context(n)
            if run_id == "b" and n == 55:
                context = _non_round_trip_context()
            _commit(store, run_id, n, context)
        if n in (50, 77):
            # Reopened partway: the next commits find a cold predecessor cache.
            store.close()
            store = _open(path)
    return store


def _build_legacy(path: Path, last: int = 60) -> tuple[Any, list[dict]]:
    """Criterion 4's history: rows predating the encoding, then new commits.

    Versions 1 to 15 are stored whole and then given a NULL form, as rows written
    before the encoding carry none. Each is unrelated to its neighbour, so each
    is stored whole without reaching into the store; version 15 is the shape the
    new commits continue, so they patch against a legacy row.
    """
    store = _open(path)
    store.create_run({"id": "r", "study_id": "s"})
    snapshots: list[dict] = []
    for n in range(1, 16):
        if n < 15:
            state: dict = {f"legacy-{n}": [f"v{n}-{k}" for k in range(200)], "n": n}
            context = _unrelated_context(n)
        else:
            state, context = _state("r", n), _context("r", n)
        snapshots.append(state)
        _commit(store, "r", n, context, state)
    for table in ("states", "events"):
        store.connection.execute(f"UPDATE {table} SET form = NULL WHERE run_id = 'r'")
    store.close()
    store = _open(path)
    for n in range(16, last + 1):
        state = _state("r", n)
        snapshots.append(state)
        _commit(store, "r", n, None, state)
        if n == 30:
            store.close()
            store = _open(path)
    return store, snapshots


# ---- what a history recorded ---------------------------------------------------


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _recorded(store: Any) -> dict[str, Any]:
    events = store.connection.execute(
        "SELECT run_id, event_id, form, payload_ref, event_hash, commit_hash "
        "FROM events ORDER BY rowid"
    ).fetchall()
    states = store.connection.execute(
        "SELECT run_id, state_version, form, payload_ref FROM states ORDER BY run_id, state_version"
    ).fetchall()
    forms: dict[str, str] = {}
    for run_id, _event_id, form, *_rest in events:
        forms[f"events:{run_id}"] = forms.get(f"events:{run_id}", "") + _letter(form)
    for run_id, _version, form, _ref in states:
        forms[f"states:{run_id}"] = forms.get(f"states:{run_id}", "") + _letter(form)
    return {
        "forms": forms,
        "events": _digest([list(row) for row in events]),
        "states": _digest([list(row) for row in states]),
    }


def _letter(form: str | None) -> str:
    return {"base": "B", "patch": "p", None: "N"}[form]


def _reads(store: Any, run_id: str) -> dict[str, str]:
    latest = store.latest_state(run_id)
    return {
        "iter_events": _digest(list(store.iter_events(run_id))),
        "list_events": _digest(store.list_events(run_id)),
        "list_events_excluding": _digest(store.list_events(run_id, exclude_fields=("context",))),
        "iter_state_history": _digest([list(item) for item in store.iter_state_history(run_id)]),
        "state_versions": _digest(store.state_versions(run_id)),
        "latest_state": _digest([latest[0], hashlib.sha256(latest[1]).hexdigest(), latest[2]]),
    }


# ---- golden values, recorded on dev before the change --------------------------

GOLDEN_INTERLEAVED: dict[str, Any] = {
    "forms": {
        "events:a": (
            "BpppppppppppppppppBpppppppppppppppppBppBBppppppppp"
            "ppppppppBpppppppppppppppppBpppppppppppppppppBppppp"
        ),
        "events:b": (
            "BpppppppppppppppppBpppppppppppppppppBppppppppppppp"
            "ppppBBpppppppppppppppppBpppppppppppppppppBpppppppp"
        ),
        "states:a": (
            "BppppBppppBpppBpppBpppBpppBpppBpppBpppBpppBpppBppp"
            "BpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBp"
        ),
        "states:b": (
            "BppppBppppBpppBpppBpppBpppBpppBpppBpppBpppBpppBppp"
            "BpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBp"
        ),
    },
    "events": "c8ffa43cc7697cd4f2e854cd3d8cda5b8301f6ccb62d7a9ab735ba6917124f9a",
    "states": "c17bdbf69d04fde4808f8dd69f9035607ca2fd0fad6864cadf5854986ac8a688",
}
GOLDEN_INTERLEAVED_READS: dict[str, dict[str, str]] = {
    "a": {
        "iter_events": "a6d7c2efecf854ff929fba9f6882d8b35f50cdb058196626a313cbf16daa5591",
        "list_events": "a6d7c2efecf854ff929fba9f6882d8b35f50cdb058196626a313cbf16daa5591",
        "list_events_excluding": "eeb9eb5e447857b3f0dd806ecb62e11f56b8a05b5ed5a08c5f0221a48bec39e7",
        "iter_state_history": "fa12e6bbdd8361b214870ddb0a82e5bee74166b60287cbce44f234207e199da2",
        "state_versions": "488d25a3061a9e5bc9589857964e6403421cd3de9970c575694c27ed60608e12",
        "latest_state": "04deabd8972bf4518d4d4177c16c3f820cac66a3ad4840c9e0dc9ecb4a8d6e17",
    },
    "b": {
        "iter_events": "1a899298d7240790eb872202e0377a2ef24fb9e580d5b72bfd9aeae745f427fc",
        "list_events": "1a899298d7240790eb872202e0377a2ef24fb9e580d5b72bfd9aeae745f427fc",
        "list_events_excluding": "a0dfb2f4aee6f762a5e9351f57d2575ff84acd9fde1dcbffd7c86f497aba56d2",
        "iter_state_history": "fb2598361457c6f7980292e2ac55310584de19d210a67f6788092cba5393812a",
        "state_versions": "488d25a3061a9e5bc9589857964e6403421cd3de9970c575694c27ed60608e12",
        "latest_state": "b09625275d6f9afd77b3a2819359f76ca24799db0c1af1575a6e614b544ada86",
    },
}
GOLDEN_LEGACY: dict[str, Any] = {
    "forms": {
        "events:r": "NNNNNNNNNNNNNNNpppppppppppppppppBpppppppppppppppppBppppppppp",
        "states:r": "NNNNNNNNNNNNNNNpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBpppBp",
    },
    "events": "32082d9b6d6c56d08caa167e637902030215cd0e4fec68cdc126919635d9c099",
    "states": "c9084fa8c93a380c8c6bd52bea67f09bf295ce377c53b00308bc9698340c1c9f",
}
GOLDEN_LEGACY_READS: dict[str, str] = {
    "iter_events": "a54c022014cf7d579840a1b2fc187c1486794c7a5fa3fd8c59b934b1a4518dac",
    "list_events": "a54c022014cf7d579840a1b2fc187c1486794c7a5fa3fd8c59b934b1a4518dac",
    "list_events_excluding": "34d549f610c9d380e03b01c1cb98f35c2bae48c582f1966e513a9b3f41a1a8be",
    "iter_state_history": "ee64817e1f23de3ddc46f96174bec21854e66cdbba962ba265d8327eed09fbe9",
    "state_versions": "ef8b4a50ac6367629e1bc8cc38426635df3700337003765567a0351043815d96",
    "latest_state": "60f68d67bffc96bb242eeeb8713b3521e2c5aa81499dc2c93259e67f4159b06d",
}


# ---- criterion 1: bounded reads ----------------------------------------------


def test_a_late_commit_reads_only_the_rows_since_the_last_base(tmp_path: Path) -> None:
    """Criterion 1: at several late commits of a long run, the rows read are bounded."""
    store = _open(tmp_path)
    try:
        store.create_run({"id": "r", "study_id": "s"})
        for n in range(1, 201):
            _commit(store, "r", n)
        for table in ("events", "states"):
            letters = "".join(
                _letter(form)
                for (form,) in store.connection.execute(
                    f"SELECT form FROM {table} WHERE run_id = 'r'"
                )
            )
            assert letters.count("B") >= 3, f"{table}: bases must recur ({letters})"
        checked = 0
        for n in range(201, 241):
            bounds = {table: _since_base(store, table, "r") for table in ("events", "states")}
            counts = _counted_commit(
                store,
                "r",
                _event("r", n, _context("r", n)),
                {"run_id": "r", "state_version": n, "payload": _state_bytes(_state("r", n))},
            )
            if n % 8:
                continue
            checked += 1
            for table, (since_base, total) in bounds.items():
                assert since_base + 1 < total, f"{table}: the run is too short to tell"
                assert counts[table] <= since_base + 1, (
                    f"commit {n} read {counts[table]} {table} rows of a run of {total}; "
                    f"only {since_base} are from the last base on"
                )
        assert checked >= 4
    finally:
        store.close()


# ---- criterion 2: the same bound with a cold cache ------------------------------


def test_a_commit_after_reopening_reads_only_the_rows_since_the_last_base(
    tmp_path: Path,
) -> None:
    """Criterion 2: a reopened store rebuilds the predecessor from the bounded rows."""
    store = _open(tmp_path)
    try:
        store.create_run({"id": "r", "study_id": "s"})
        for n in range(1, 201):
            _commit(store, "r", n)
        checked = 0
        for n in range(201, 241, 7):
            # Each measured commit follows a reopen: the predecessor cache is cold.
            store.close()
            store = _open(tmp_path)
            bounds = {table: _since_base(store, table, "r") for table in ("events", "states")}
            counts = _counted_commit(
                store,
                "r",
                _event("r", n, _context("r", n)),
                {"run_id": "r", "state_version": n, "payload": _state_bytes(_state("r", n))},
            )
            checked += 1
            for table, (since_base, total) in bounds.items():
                assert since_base + 1 < total, f"{table}: the run is too short to tell"
                assert counts[table] <= since_base + 1, (
                    f"reopened commit {n} read {counts[table]} {table} rows of {total}; "
                    f"only {since_base} are from the last base on"
                )
            # Fill in the versions skipped between measured commits.
            for m in range(n + 1, min(n + 7, 241)):
                _commit(store, "r", m)
        assert checked >= 4
    finally:
        store.close()


def test_a_legacy_null_base_bounds_the_reads_after_reopening(tmp_path: Path) -> None:
    """Criteria 2 and 4: a NULL-form row is the base the bounded read stops at.

    A query written ``form != 'patch'`` would skip it (NULL compares as NULL in
    SQL), find no base, and fall back to reading the whole run.
    """
    store, _snapshots = _build_legacy(tmp_path, last=18)
    try:
        store.close()
        store = _open(tmp_path)
        # The last base of each table is the legacy row at version 15.
        for table, order in (("events", "rowid"), ("states", "state_version")):
            letters = "".join(
                _letter(form)
                for (form,) in store.connection.execute(
                    f"SELECT form FROM {table} WHERE run_id = 'r' ORDER BY {order}"
                )
            )
            assert letters == "N" * 15 + "ppp", (table, letters)
        n = 19
        bounds = {table: _since_base(store, table, "r") for table in ("events", "states")}
        for table, (since_base, total) in bounds.items():
            assert since_base + 1 < total, f"{table}: the history is too short to tell"
        counts = _counted_commit(
            store,
            "r",
            _event("r", n, _context("r", n)),
            {"run_id": "r", "state_version": n, "payload": _state_bytes(_state("r", n))},
        )
        for table, (since_base, total) in bounds.items():
            assert counts[table] <= since_base + 1, (
                f"read {counts[table]} {table} rows of {total}; "
                f"only {since_base} are from the last base on"
            )
    finally:
        store.close()


# ---- criterion 3: the same stored bytes -----------------------------------------


def test_an_interleaved_history_records_the_bytes_dev_records(tmp_path: Path) -> None:
    """Criterion 3: every row's form and payload_ref, and every hash, as on dev."""
    store = _build_interleaved(tmp_path)
    try:
        recorded = _recorded(store)
    finally:
        store.close()
    for key in ("events:a", "events:b", "states:a", "states:b"):
        # The history crosses several base rewrites of each table.
        assert recorded["forms"][key].count("pB") >= 2, (key, recorded["forms"][key])
    assert recorded["forms"]["events:a"][39] == "B", "an unrelated event is stored whole"
    assert recorded["forms"]["events:b"][54] == "B", "a non-round-trip event is stored whole"
    assert recorded == GOLDEN_INTERLEAVED


# ---- criterion 4: legacy rows ----------------------------------------------------


def test_a_history_with_legacy_rows_records_and_reads_as_on_dev(tmp_path: Path) -> None:
    """Criterion 4: NULL-form rows stay bases; forms, bytes and reads are unchanged."""
    store, snapshots = _build_legacy(tmp_path)
    try:
        recorded = _recorded(store)
        assert recorded["forms"]["states:r"].startswith("N" * 15)
        assert "p" in recorded["forms"]["states:r"][15:]
        assert recorded == GOLDEN_LEGACY
        assert [state for _version, state in store.iter_state_history("r")] == snapshots
        latest = store.latest_state("r")
        assert latest is not None
        assert latest[0] == len(snapshots)
        assert json.loads(latest[1]) == snapshots[-1]
    finally:
        store.close()


# ---- criterion 5: a history with no base ------------------------------------------


def test_a_state_commit_with_no_base_raises_with_a_cold_cache(tmp_path: Path) -> None:
    """Criterion 5: rows but no state base -> STATE_BASE_MISSING, nothing written."""
    store = _open(tmp_path)
    try:
        store.create_run({"id": "r", "study_id": "s"})
        for n in range(1, 21):
            _commit(store, "r", n)
        store.connection.execute("UPDATE states SET form = 'patch' WHERE run_id = 'r'")
        store.close()
        store = _open(tmp_path)
        with pytest.raises(ValueError, match="STATE_BASE_MISSING"):
            _commit(store, "r", 21)
        assert store.state_versions("r") == list(range(1, 21))
        assert store.event_marker("r")[0] == 20
    finally:
        store.close()


def test_an_event_with_no_base_before_it_is_stored_whole(tmp_path: Path) -> None:
    """Criterion 5: rows but no event base -> the event is stored whole."""
    store = _open(tmp_path)
    try:
        store.create_run({"id": "r", "study_id": "s"})
        for n in range(1, 21):
            _commit(store, "r", n)
        store.connection.execute("UPDATE events SET form = 'patch' WHERE run_id = 'r'")
        store.close()
        store = _open(tmp_path)
        event = _commit(store, "r", 21)
        form, ref, event_hash = store.connection.execute(
            "SELECT form, payload_ref, event_hash FROM events WHERE event_id = ?",
            (event["event_id"],),
        ).fetchone()
        whole = store._event_bytes(event)
        assert form == "base"
        assert ref == hashlib.sha256(whole).hexdigest()
        assert event_hash == hashlib.sha256(whole).hexdigest()
    finally:
        store.close()


# ---- criterion 6: the other callers ----------------------------------------------


@pytest.mark.parametrize("run_id", ["a", "b"])
def test_the_readers_return_what_dev_returns_for_the_interleaved_history(
    tmp_path: Path, run_id: str
) -> None:
    """Criterion 6: iter/list events, state history, versions and latest state."""
    store = _build_interleaved(tmp_path)
    try:
        assert _reads(store, run_id) == GOLDEN_INTERLEAVED_READS[run_id]
    finally:
        store.close()


def test_the_readers_return_what_dev_returns_for_the_legacy_history(tmp_path: Path) -> None:
    """Criterion 6: the same readers over criterion 4's history."""
    store, _snapshots = _build_legacy(tmp_path)
    try:
        assert _reads(store, "r") == GOLDEN_LEGACY_READS
    finally:
        store.close()
