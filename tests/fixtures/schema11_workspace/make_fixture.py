"""Write the schema-11 workspace fixture with the code of the time.

Run once, from the repository root, at schema version 11 (commit f97c916):

    .venv/bin/python tests/fixtures/schema11_workspace/make_fixture.py

It writes ``objects/`` and ``genesis.sql`` beside this file -- the database as an
SQL dump ending in its ``user_version``, since a ``.db`` file is never committed
here -- and ``expected.json`` with what that code read back: every event, every
state version, the latest state's bytes and every artifact's bytes. Every object
of this workspace is a file, as every object was at schema 11. The tests do not
rerun it: what it wrote is the record of a workspace an older build left on disk.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

from genesis.persistence import PersistenceCoordinator
from genesis.state_encoding import canonical_bytes

HERE = Path(__file__).resolve().parent
RUN_ID = "schema11-run"


def _commits() -> list[tuple[dict, dict, list[dict]]]:
    commits = []
    population = {f"agent-{index}": {"score": index, "seen": []} for index in range(30)}
    for round_index in range(1, 6):
        population[f"agent-{round_index % 6}"]["score"] += round_index
        population[f"agent-{round_index % 6}"]["seen"].append(f"item-{round_index}")
        state = {"round": round_index, "population": population}
        event = {
            "event_id": f"schema11-event-{round_index}",
            "run_id": RUN_ID,
            "kind": "process_completed",
            "process_id": "react",
            "phase": round_index,
            "output": {"note": "x" * (40 + round_index), "round": round_index},
            "context": {"history": ["z" * 60 for _ in range(8)]},
        }
        artifacts = [
            {
                "artifact_id": f"schema11-artifact-{round_index}",
                "run_id": RUN_ID,
                "payload": json.dumps(
                    {"round": round_index, "text": "y" * (round_index * 900)}, sort_keys=True
                ).encode(),
            }
        ]
        commits.append(
            (
                event,
                {
                    "run_id": RUN_ID,
                    "state_version": round_index,
                    "payload": canonical_bytes(json.loads(json.dumps(state))),
                },
                artifacts,
            )
        )
    return commits


def main() -> None:
    database = HERE / "genesis.db"
    objects = HERE / "objects"
    for path in (database, HERE / "genesis.db-wal", HERE / "genesis.db-shm"):
        path.unlink(missing_ok=True)
    shutil.rmtree(objects, ignore_errors=True)
    store = PersistenceCoordinator(database, objects)
    assert store.schema_version() == 11
    for event, state, artifacts in _commits():
        store.commit_process_result(event, state, artifacts)
    store.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    store.connection.execute("PRAGMA journal_mode=DELETE")
    latest = store.latest_state(RUN_ID)
    assert latest is not None
    expected = {
        "run_id": RUN_ID,
        "schema_version": 11,
        "events": list(store.iter_events(RUN_ID)),
        "state_history": [[version, state] for version, state in store.iter_state_history(RUN_ID)],
        "latest_state": [latest[0], latest[1].hex(), latest[2]],
        "artifacts": [
            {
                "artifact_id": row["artifact_id"],
                "payload": row["payload"].hex(),
                "media_type": row["media_type"],
                "size": row["size"],
            }
            for row in store.iter_artifacts(RUN_ID)
        ],
        "rows": {
            "events": store.connection.execute(
                "SELECT event_id, event_hash, commit_hash, payload_ref, form FROM events "
                "ORDER BY rowid"
            ).fetchall(),
            "states": store.connection.execute(
                "SELECT state_version, payload_ref, form FROM states ORDER BY state_version"
            ).fetchall(),
            "artifacts": store.connection.execute(
                "SELECT artifact_id, payload_ref FROM artifacts ORDER BY artifact_id"
            ).fetchall(),
        },
    }
    store.close()
    raw = sqlite3.connect(database)
    version = raw.execute("PRAGMA user_version").fetchone()[0]
    dump = "\n".join(raw.iterdump())
    raw.close()
    (HERE / "genesis.sql").write_text(f"{dump}\nPRAGMA user_version = {version};\n")
    database.unlink()
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
