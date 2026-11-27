"""Re-keyed run copy: duplicate a run under a new id (all associated names).

For presentation/illustration: the run row, every event payload, artifact
payload, input reference and parent link are rewritten so the old run id no
longer appears in the evidence; the original run is untouched.

    python tools/rename_run.py --run pilot-large-gate-3 --new-id baseline-realization-1

The manifest is the one exception. The run id is the seed identity, so the
copy keeps the ORIGINAL identity in ``randomness_inputs`` (and records it as
``renamed_from``) and re-derives its seeds from it. A manifest whose seeds do
not follow from the identity it states cannot reconstruct the run it names,
and ``import_run`` now rejects one.

The copy is an exploration-grade duplicate (same evidence, new label);
replay-grade provenance belongs to the original run row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORKSPACE = ROOT / "genesis-workspace"
DB = WORKSPACE / ".genesis" / "genesis.db"

# The fields that carry an id (an event or artifact id embeds its run's id, and an
# artifact instance id embeds it after the declared artifact id). Everything else,
# dictionary keys and free text included, is data and is never rewritten.
ID_FIELDS = frozenset(
    {
        "run_id",
        "event_id",
        "invocation_id",
        "artifact_id",
        "artifact_instance_id",
        "producer_event",
        "parent_events",
        "lineage",
        "input_refs",
        "experiment_id",
    }
)


def rekey_ids(value: object, old: str, new: str, key: str | None = None) -> object:
    """``value`` with the whole-token run id ``old`` replaced inside id fields only."""
    if isinstance(value, dict):
        return {k: rekey_ids(v, old, new, k) for k, v in value.items()}
    if isinstance(value, list):
        return [rekey_ids(v, old, new, key) for v in value]
    if isinstance(value, str) and key in ID_FIELDS:
        # Once: the run id is the first token of the ids that embed it (after the
        # declared artifact id, for an instance), so a process or artifact spelled
        # like the run, later in the same id, is not the run.
        return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _m: new, value, count=1)
    return value


def id_text(*values: object) -> str:
    """Every id-field string in ``values``, joined: where the old id may still show."""
    found: list[str] = []

    def walk(value: object, key: str | None) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)
        elif isinstance(value, str) and key in ID_FIELDS:
            found.append(value)

    walk(list(values), None)
    return "\n".join(found)


def without_ids(value: object, key: str | None = None) -> object:
    """``value`` with every id field dropped: what a rename must leave unchanged."""
    if isinstance(value, dict):
        return {k: without_ids(v, k) for k, v in value.items() if k not in ID_FIELDS}
    if isinstance(value, list):
        return [without_ids(v, key) for v in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--new-id", required=True)
    args = parser.parse_args()

    con = sqlite3.connect(DB)
    try:
        row = con.execute("SELECT payload_json FROM runs WHERE run_id=?", (args.run,)).fetchone()
        if not row:
            print(f"run {args.run} not found")
            return 1
        run_payload = json.loads(row[0])
        manifest = run_payload.get("manifest") or {}
    finally:
        con.close()

    # Reconstructed. A patch-form event's payload_ref is the delta, not the
    # event, so decoding it raw failed every run written since events were stored
    # as patches.
    from genesis.persistence import PersistenceCoordinator

    store = PersistenceCoordinator(DB, WORKSPACE / ".genesis" / "objects", read_only=True)
    try:
        events = list(store.iter_events(args.run))
        artifacts = []
        for row in store.iter_artifacts(args.run):
            payload = row["payload"]
            try:
                decoded = json.loads(payload)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
                decoded = None
            artifacts.append(
                {
                    "artifact_id": row["artifact_id"],
                    "payload": decoded,
                    "media_type": row.get("media_type"),
                }
            )
    finally:
        store.close()

    old, new = args.run, args.new_id

    def rekey(value: object) -> object:
        return rekey_ids(value, old, new)

    before = [events, artifacts, manifest]
    events = rekey(events)
    artifacts = rekey(artifacts)
    manifest = rekey(manifest)
    # Self-check: only id fields may have changed.
    if without_ids(before) != without_ids([events, artifacts, manifest]):
        print("rename changed data outside the id fields; nothing imported")
        return 1
    manifest["run_id"] = new
    source_build = run_payload.get("build") or run_payload.get("build_path") or ""
    if source_build:
        manifest["build"] = source_build

    # The run id is the seed identity. Rewriting it by string replacement
    # leaves the recorded seeds derivable only from the OLD id, producing a
    # manifest that cannot reconstruct the run it names. Keep the original
    # identity as the randomness contract (the copy is the same realization
    # under a new label) and re-derive the seeds from it so the manifest stays
    # self-consistent and passes import verification.
    from genesis.service import GenesisService as _Service

    randomness = manifest.get("randomness_inputs")
    if not isinstance(randomness, dict):
        randomness = {
            "run_id": old,
            "experiment_id": str(run_payload.get("experiment_id", "") or ""),
            "condition_id": str(run_payload.get("condition_id", "base") or "base"),
            "replication": int(run_payload.get("replication", 1) or 1),
        }
    else:
        # rekey() rewrote the frozen identity too; restore the real one.
        randomness = {**randomness, "run_id": old}
    manifest["randomness_inputs"] = randomness
    manifest["seeds"] = _Service.derive_manifest_seeds(
        randomness, manifest.get("random_streams"), manifest.get("matching")
    )
    manifest["renamed_from"] = old

    run_payload["manifest"] = manifest
    run_payload["id"] = new

    # write a bundle for service.import_run
    bundle = WORKSPACE / "imports" / f"renamed-{new}"
    if bundle.is_dir():
        import shutil

        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    (bundle / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (bundle / "events.json").write_text(json.dumps(events, default=str))
    (bundle / "artifacts.json").write_text(json.dumps(artifacts, default=str))
    files = sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "integrity.json")
    integrity = {
        p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    (bundle / "integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True))

    from genesis.service import GenesisService

    service = GenesisService(WORKSPACE)
    try:
        result = service.import_run(bundle, run_id=new)
        # The manifest deliberately retains the original identity in
        # randomness_inputs/renamed_from, so only events and artifacts are
        # checked for leftover references to the old id.
        # An id still carrying the old token and no new one was missed; a later
        # token spelled like the old id is a process or artifact, not the run.
        token = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)")
        new_token = re.compile(rf"(?<!\w){re.escape(new)}(?!\w)")
        leftovers = sum(
            1
            for line in id_text(events, artifacts).splitlines()
            if token.search(line) and not new_token.search(line)
        )
        result["old_id_occurrences_remaining"] = leftovers
        result["randomness_identity"] = old
        print(json.dumps(result, default=str))
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
