"""Every event of a ``mode: operations`` process records which operation produced what (Issue #413).

The design note ``docs/plans/2026-12-15-core-operations-design.md``, T8 and T5:
the committed event's ``metadata`` holds ``mode: "operations"``,
``operation_count`` and an ordered ``operations`` list with one
``{id, op, result_sha256}`` entry per operation, where the digest is the SHA-256
of ``canonical_json`` of the value the operation produced. The other evidence of
T8 (no executor code, no code label, ``core executor`` in the methods summary,
no random draw) and T5's replay and resume are pinned here too.

The entry points are the ones the Issue names: a ``GenesisService`` run of a
compiled package (its events, artifacts, state history and run record),
``OperationsExecutor(...).execute(invocation)``, ``executor_code_reference``
and ``canonical_json`` of ``genesis.execution_manifest``,
``genesis.methods_summary.submodels`` and ``odd_summary``,
``GenesisService.replay_run(source, mode=ReplayMode.FULL)``, ``resume_run`` /
``execute_run``, ``StateTransitionExecutor`` and ``STATE_TRANSITION_OPS``.

Every ``genesis`` name is imported inside the test that uses it, so the file
collects on the base.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDY_ID = "traceable-study"
PROCESS = "select"
HEX64 = re.compile(r"^[0-9a-f]{64}$")

ITEMS = [
    {"id": "a", "group": "x", "score": 1},
    {"id": "b", "group": "y", "score": 3},
    {"id": "c", "group": "x", "score": 2},
]
# Keyed by item: u1 sees a and b, u2 sees a and c, u3 sees nothing.
LINKS = {"a": ["u1", "u2"], "b": ["u1"], "c": ["u2"]}

STATES: list[dict[str, Any]] = [
    {"id": "items", "value_type": "array", "initial": ITEMS},
    {"id": "links", "value_type": "object", "initial": LINKS},
    {"id": "totals", "value_type": "array", "initial": []},
    {"id": "chosen", "value_type": "object", "initial": {}},
    {"id": "counter", "value_type": "integer", "initial": 0},
]
VISIBILITY = [{"id": "ctx", "allow": ["state.items", "state.links", "state.counter"]}]

ROUTE = {
    "id": "routed",
    "op": "route",
    "from": "state.items",
    "item_key": "id",
    "relation": {"from": "state.links", "keyed_by": "item"},
    "writes": [{"output": "selected"}],
}
AGGREGATE = {
    "op": "aggregate",
    "from": "result:routed",
    "group_by": "group",
    "aggregates": [
        {"name": "n", "op": "count"},
        {"name": "total", "op": "sum", "field": "score"},
    ],
    "writes": [{"state": "totals", "op": "set"}],
}
RANK = {
    "id": "top",
    "op": "rank",
    "from": "result:routed",
    "order_by": [{"field": "score", "direction": "desc"}],
    "k": 1,
}
OPERATIONS = [ROUTE, AGGREGATE, RANK]


# --- helpers ----------------------------------------------------------------------


def _thaw(value: Any) -> Any:
    """A plain copy of a (possibly frozen) runtime value."""
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _digest(value: Any) -> str:
    from genesis.execution_manifest import canonical_json

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _routed(actor: str) -> list[dict[str, Any]]:
    return [item for item in ITEMS if actor in LINKS.get(str(item["id"]), [])]


def _aggregated(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[Any, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["group"], []).append(record)
    return [
        {"key": key, "n": len(group), "total": sum(r["score"] for r in group)}
        for key, group in groups.items()
    ]


def _ranked(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(records, key=lambda r: r["score"], reverse=True)[:1]


def _select_process(
    operations: list[dict[str, Any]] | None = None,
    *,
    actors: tuple[str, ...] = ("u1", "u2"),
    state_effects: tuple[dict[str, Any], ...] = ({"field": "totals", "op": "set"},),
    **extra: Any,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": PROCESS,
        "executor": {
            "mode": "operations",
            "parameters": {"operations": copy.deepcopy(operations or OPERATIONS)},
        },
        "context_policy": "ctx",
        "trigger": {"phase": 0, "repeat": True},
        "actors": list(actors),
        "information_timing": {"mode": "sequential"},
        "outputs": [{"artifact_type": "selected", "schema_ref": "selected-schema"}],
        "state_effects": [dict(effect) for effect in state_effects],
    }
    process.update(extra)
    return process


TICK = {
    "id": "tick",
    "executor": {
        "mode": "state-transition",
        "parameters": {"operations": [{"op": "increment", "state": "counter", "value": 1}]},
    },
    "context_policy": "ctx",
    "trigger": {"phase": 0, "repeat": True},
    "dependencies": {"after": [PROCESS]},
    "state_effects": [{"field": "counter", "op": "increment"}],
}


def _package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    end: int = 1,
    code: tuple[str, list[dict[str, Any]]] | None = None,
) -> Path:
    source = root / "pkg"
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "traceable operations study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": copy.deepcopy(STATES),
            "artifacts": [{"id": "selected"}],
            "visibility": copy.deepcopy(VISIBILITY),
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": end}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": copy.deepcopy(processes)},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    (source / "schemas").mkdir()
    (source / "schemas" / "selected-schema.yaml").write_text("type: array\n")
    if code is not None:
        rules, entries = code
        (source / "code").mkdir()
        (source / "code" / "rules.py").write_text(rules)
        (source / "code" / "declarations.yaml").write_text(
            yaml.safe_dump(
                {"schema_version": "1.0", "study_id": STUDY_ID, "functions": entries},
                sort_keys=False,
            )
        )
    return source


class _Workspace:
    """A workspace with one compiled package, run offline with no executor override."""

    def __init__(self, tmp_path: Path, processes: list[dict[str, Any]], **package: Any):
        from genesis.service import GenesisService

        workspace = tmp_path / "ws"
        workspace.mkdir()
        source = _package(workspace, processes, **package)
        self.service = GenesisService(workspace)
        self.build = self.service.compile_study(source, "builds/traceable")

    def create(self, run_id: str) -> None:
        self.service.create_run({"id": run_id, "study_id": STUDY_ID, "build": self.build["path"]})

    def run(self, run_id: str, **kwargs: Any) -> dict[str, Any]:
        self.create(run_id)
        result = self.service.execute_run(run_id, **kwargs)
        return result

    def events(self, run_id: str) -> list[dict[str, Any]]:
        return self.service.persistence.list_events(run_id)

    def completed(self, run_id: str, process: str = PROCESS) -> list[dict[str, Any]]:
        return [
            event
            for event in self.events(run_id)
            if event.get("kind") == "process_completed" and event.get("process_id") == process
        ]

    def state(self, run_id: str) -> dict[str, Any]:
        history = self.service.persistence.list_state_history(run_id)
        return history[-1][1] if history else {}

    def state_at(self, run_id: str, version: int) -> dict[str, Any]:
        for found, state in self.service.persistence.list_state_history(run_id):
            if found == version:
                return state
        raise AssertionError(f"no state version {version} in run {run_id}")

    def output_of(self, run_id: str, event: Mapping[str, Any], artifact: str) -> Any:
        """The value the event committed for ``artifact``, read from its stored instance."""
        found = []
        for row in self.service.persistence.list_artifacts(run_id):
            payload = json.loads(row["payload"])
            if (
                payload.get("declared_artifact_id") == artifact
                and payload.get("producer_event") == event["event_id"]
            ):
                found.append(payload)
        assert len(found) == 1, (event["event_id"], found)
        return found[0]["value"]

    def close(self) -> None:
        self.service.close()


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[_Workspace]:
    opened = _Workspace(tmp_path, [_select_process()])
    try:
        yield opened
    finally:
        opened.close()


def _operations(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    metadata = _thaw(event.get("metadata") or {})
    assert "operations" in metadata, f"the event records no operations list: {metadata}"
    operations = metadata["operations"]
    assert isinstance(operations, list), metadata
    return operations


def _trace(events: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """The ordered (phase, actors, operations) of a run's operations events."""
    return [
        (event.get("phase"), tuple(event.get("actors") or ()), _operations(event))
        for event in events
    ]


# === criterion 1: the per-operation metadata =======================================


def test_each_event_records_its_operations_in_declaration_order(
    workspace: _Workspace,
) -> None:
    assert workspace.run("r")["status"] == "completed"
    events = workspace.completed("r")
    assert len(events) == 4, events  # two actors, two rounds
    for event in events:
        metadata = _thaw(event["metadata"])
        assert metadata["mode"] == "operations", metadata
        assert metadata["operation_count"] == 3, metadata
        operations = _operations(event)
        assert len(operations) == 3, operations
        assert [(entry.get("id"), entry.get("op")) for entry in operations] == [
            ("routed", "route"),
            (None, "aggregate"),
            ("top", "rank"),
        ]
        for entry in operations:
            assert set(entry) == {"id", "op", "result_sha256"}, entry
            assert "id" in entry and entry["id"] in ("routed", None, "top")
            digest = entry["result_sha256"]
            assert isinstance(digest, str) and HEX64.match(digest), entry


# === criterion 2: the digest matches what was written ==============================


def test_the_route_digest_is_the_digest_of_the_committed_output(
    workspace: _Workspace,
) -> None:
    assert workspace.run("r")["status"] == "completed"
    events = workspace.completed("r")
    assert events
    for event in events:
        value = workspace.output_of("r", event, "selected")
        route = _operations(event)[0]
        assert route["result_sha256"] == _digest(value), (event["event_id"], value)


def test_the_aggregate_digest_is_the_digest_of_the_committed_state(
    workspace: _Workspace,
) -> None:
    assert workspace.run("r")["status"] == "completed"
    events = workspace.completed("r")
    assert events
    for event in events:
        committed = workspace.state_at("r", int(event["state_version"]))["totals"]
        aggregate = _operations(event)[1]
        assert aggregate["result_sha256"] == _digest(committed), (event["event_id"], committed)


def test_the_unwritten_rank_digest_is_the_digest_of_its_result(
    workspace: _Workspace,
) -> None:
    assert workspace.run("r")["status"] == "completed"
    events = workspace.completed("r")
    assert events
    for event in events:
        (actor,) = event["actors"]
        rank = _operations(event)[2]
        assert rank["result_sha256"] == _digest(_ranked(_routed(actor))), event["event_id"]


def _invocation(state: Mapping[str, Any], actor: str) -> Any:
    from genesis.runtime import ContextEngine, ProcessInvocation

    base = ProcessInvocation("select-1", "run-1", PROCESS, actor_ids=(actor,), inputs={})
    envelope = ContextEngine({"ctx": {"allow": ["state.items", "state.links"]}}).build(
        "ctx", base, state
    )
    return dataclasses.replace(base, context=envelope)


def _executor() -> Any:
    from genesis.runtime import OperationsExecutor

    process = _select_process()
    return OperationsExecutor(process["executor"]["parameters"], process)


@pytest.mark.parametrize("actor", ["u1", "u2"])
def test_the_executor_gives_each_operation_the_digest_of_its_value(actor: str) -> None:
    state = {"items": ITEMS, "links": LINKS}
    result = _executor().execute(_invocation(state, actor))
    routed = _routed(actor)
    expected = [
        {"id": "routed", "op": "route", "result_sha256": _digest(routed)},
        {"id": None, "op": "aggregate", "result_sha256": _digest(_aggregated(routed))},
        {"id": "top", "op": "rank", "result_sha256": _digest(_ranked(routed))},
    ]
    metadata = _thaw(result.metadata)
    assert metadata.get("operations") == expected, metadata
    assert metadata["mode"] == "operations"
    assert metadata["operation_count"] == 3
    # The written values are the ones the digests name.
    assert _thaw(result.outputs)["selected"] == routed
    assert _thaw(result.state_effects) == [
        {"field": "totals", "op": "set", "value": _aggregated(routed)}
    ]


def test_an_empty_result_gets_the_digest_of_an_empty_list() -> None:
    state = {"items": ITEMS, "links": LINKS}
    result = _executor().execute(_invocation(state, "u3"))
    empty = hashlib.sha256(b"[]").hexdigest()
    assert _digest([]) == empty
    metadata = _thaw(result.metadata)
    assert metadata.get("operations") == [
        {"id": "routed", "op": "route", "result_sha256": empty},
        {"id": None, "op": "aggregate", "result_sha256": empty},
        {"id": "top", "op": "rank", "result_sha256": empty},
    ], metadata


# === criterion 3: a per-actor process records per invocation =======================

PUT_ROUTE = {
    "id": "routed",
    "op": "route",
    "from": "state.items",
    "item_key": "id",
    "relation": {"from": "state.links", "keyed_by": "item"},
    "writes": [{"state": "chosen", "op": "put", "key": "actor"}],
}


def test_a_per_actor_put_records_each_invocations_own_digest(tmp_path: Path) -> None:
    process = _select_process(
        [PUT_ROUTE],
        actors=("u1", "u2", "u3"),
        state_effects=({"field": "chosen", "op": "put", "key": "actor"},),
    )
    process["outputs"] = []
    runner = _Workspace(tmp_path, [process], end=0)
    try:
        assert runner.run("r")["status"] == "completed"
        events = runner.completed("r")
        assert sorted(tuple(event["actors"]) for event in events) == [("u1",), ("u2",), ("u3",)]
        digests = set()
        for event in events:
            (actor,) = event["actors"]
            committed = runner.state_at("r", int(event["state_version"]))["chosen"][actor]
            assert committed == _routed(actor)
            operations = _operations(event)
            assert len(operations) == 1, operations
            assert operations[0]["id"] == "routed"
            assert operations[0]["op"] == "route"
            assert operations[0]["result_sha256"] == _digest(committed), (actor, committed)
            digests.add(operations[0]["result_sha256"])
        assert len(digests) == 3, "each actor's invocation records its own value's digest"
    finally:
        runner.close()


# === criterion 4: no code identity =================================================


def test_an_operations_process_has_no_executor_code_reference(
    workspace: _Workspace,
) -> None:
    from genesis.execution_manifest import executor_code_reference

    build = Path(workspace.build["path"])
    processes = json.loads((build / "processes.json").read_text())
    (process,) = [p for p in processes if p.get("id") == PROCESS]
    assert process["executor"]["mode"] == "operations"
    assert executor_code_reference(process) is None


def test_the_run_manifest_names_no_code_for_an_operations_process(
    workspace: _Workspace,
) -> None:
    assert workspace.run("r")["status"] == "completed"
    manifest = workspace.service.get_run("r")["manifest"]
    for key in ("executor_code", "code_labels"):
        value = manifest.get(key)
        if value is None:
            continue
        assert isinstance(value, Mapping), (key, value)
        assert PROCESS not in value, (key, value)
    assert manifest["build_hash"] == workspace.build["build_hash"]


# === criterion 5: core executor, no random draw ====================================

RULES = """\
import random


def draw(invocation, rng):
    assert isinstance(rng, random.Random)
    return {"counter": rng.randint(0, 5)}
"""
DRAW_ENTRY = {
    "id": "rules-draw",
    "module": "rules",
    "function": "draw",
    "assumption": "The draw rule sets the counter at random.",
    "draws_random": True,
    "rationale": "No core executor draws a random value.",
    "reads": {"states": ["counter"]},
    "writes": {"states": ["counter"]},
}
DRAW = {
    "id": "draw",
    "executor": {"mode": "stochastic", "parameters": {"function": "package:rules:draw"}},
    "context_policy": "ctx",
    "trigger": {"phase": 0, "repeat": True},
    "dependencies": {"after": [PROCESS]},
    "state_effects": [{"field": "counter", "op": "set"}],
}


@pytest.fixture
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules":
            sys.modules.pop(name, None)


@pytest.mark.usefixtures("_forget_loaded_package_modules")
def test_the_methods_summary_shows_a_core_executor_that_draws_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from genesis.methods_summary import odd_summary, submodels

    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    runner = _Workspace(tmp_path, [_select_process(), DRAW], code=(RULES, [DRAW_ENTRY]))
    try:
        assert runner.run("r")["status"] == "completed"
        run = runner.service.get_run("r")
        build = Path(runner.build["path"])

        entries = {str(e["process_id"]): e for e in submodels(run, build)["processes"]}
        assert entries[PROCESS]["layer"] == "core executor", entries[PROCESS]
        assert entries[PROCESS]["annotations"] == [], entries[PROCESS]

        (design,) = odd_summary(run, build)["design_concepts"]
        listed = [entry["process_id"] for entry in design["stochasticity"]["processes"]]
        assert "draw" in listed, listed
        assert PROCESS not in listed, listed
    finally:
        runner.close()


# === criterion 6: a full replay matches ============================================


def test_a_full_replay_matches_and_records_the_same_operations(
    workspace: _Workspace,
) -> None:
    from genesis.replay import ReplayMode

    assert workspace.run("source")["status"] == "completed"
    replay = workspace.service.replay_run("source", mode=ReplayMode.FULL)
    child = str(replay["run_id"])
    record = workspace.service.get_run(child)
    assert record["status"] == "completed", record["status"]
    result = replay["lineage"]["replay_result"]
    assert result["status"] == "matched", result
    assert "events" in result["surfaces_compared"], result
    assert "state" in result["surfaces_compared"], result
    assert result["differences"] == [], result

    source_trace = _trace(workspace.completed("source"))
    assert len(source_trace) == 4
    assert _trace(workspace.completed(child)) == source_trace


# === criterion 7: a resumed run equals the straight run ============================


class _PausingExecutor:
    """Run ``base`` and pause the run on its first call, after the operations committed."""

    def __init__(self, base: Any, service: Any, run_id: str) -> None:
        self.base = base
        self.service = service
        self.run_id = run_id
        self.calls = 0

    def execute(self, invocation: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            run = self.service.get_run(self.run_id)
            self.service.transition_run(self.run_id, "paused", run["version"])
        return self.base.execute(invocation)


def _occurrences(events: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (event["process_id"], event.get("phase"), tuple(event.get("actors") or ()))
        for event in events
    ]


def _outputs(runner: _Workspace, run_id: str) -> list[Any]:
    return [runner.output_of(run_id, event, "selected") for event in runner.completed(run_id)]


@pytest.mark.parametrize("resume", ["execute_run", "resume_run"])
def test_a_paused_and_resumed_run_equals_the_straight_run(tmp_path: Path, resume: str) -> None:
    from genesis.runtime import StateTransitionExecutor

    runner = _Workspace(tmp_path, [_select_process(), TICK], end=2)
    try:
        assert runner.run("straight")["status"] == "completed"
        straight_trace = _trace(runner.completed("straight"))
        assert len(straight_trace) == 6  # two actors, three rounds
        straight_state = runner.state("straight")
        assert straight_state["counter"] == 3

        pausing = _PausingExecutor(
            StateTransitionExecutor(TICK["executor"]["parameters"]), runner.service, "paused"
        )
        paused = runner.run("paused", executor_overrides={"tick": pausing})
        assert paused["status"] == "paused", paused["status"]
        committed = runner.completed("paused")
        assert [event["phase"] for event in committed] == [0, 0], _occurrences(committed)
        assert len(runner.completed("paused", "tick")) == 1

        if resume == "execute_run":
            resumed = runner.service.execute_run("paused")
        else:
            resumed = runner.service.resume_run("paused")
        assert resumed["status"] == "completed", resumed["status"]

        events = runner.completed("paused")
        occurrences = _occurrences(events)
        assert len(occurrences) == len(set(occurrences)), occurrences
        assert _trace(events) == straight_trace
        assert _outputs(runner, "paused") == _outputs(runner, "straight")
        assert runner.state("paused") == straight_state
    finally:
        runner.close()


# === criterion 8: determinism ======================================================


def test_two_straight_runs_record_the_same_operations(workspace: _Workspace) -> None:
    assert workspace.run("first")["status"] == "completed"
    assert workspace.run("second")["status"] == "completed"
    first = _trace(workspace.completed("first"))
    assert len(first) == 4
    assert _trace(workspace.completed("second")) == first


# === criterion 9: nothing else moves ===============================================


def test_the_state_transition_executor_metadata_is_unchanged() -> None:
    from genesis.runtime import ProcessInvocation, StateTransitionExecutor

    executor = StateTransitionExecutor(
        {
            "operations": [
                {"op": "increment", "state": "counter", "value": 1},
                {"op": "set", "state": "flag", "value": True},
            ]
        }
    )
    invocation = ProcessInvocation("tick-1", "run-1", "tick", context={"counter": 1, "flag": False})
    result = executor.execute(invocation)
    assert _thaw(result.metadata) == {"mode": "state-transition", "operation_count": 2}


def test_state_transition_ops_are_unchanged() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS

    assert STATE_TRANSITION_OPS == ("set", "increment", "append", "add-relation", "remove-relation")


# === criterion 10: README ==========================================================


def _operations_bullet() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    bullets = re.findall(r"^- `operations` —.*$", text, re.MULTILINE)
    assert len(bullets) == 1, bullets
    return bullets[0]


def test_the_readme_operations_bullet_states_the_recorded_trace() -> None:
    bullet = _operations_bullet()
    core = "The core operations are `route | aggregate | rank`."
    assert core in bullet
    after = bullet.split(core, 1)[1].strip()
    assert after, "no sentence follows the core-operations sentence"
    assert re.search(r"\bid\b", after), after
    assert re.search(r"\bop\b", after), after
    for term in ("SHA-256", "canonical JSON", "order"):
        assert term in after, (term, after)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "The operations are `set | increment | append | add-relation | remove-relation`" in text
