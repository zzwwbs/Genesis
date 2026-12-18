"""A completed full replay records whether it matched its source (Issue #333).

Slice ``replay-result-compared`` of milestone ``one-package-one-record``, note
rule T6 and plan decision d124. ``GenesisService.replay_run`` created a full
replay child, executed it and returned it, and nothing said whether the child
reproduced the source: the tests that check it did so compared state digests
themselves. A full replay child that reaches ``completed`` now carries a
``replay_result`` on its run record, repeated in the ``lineage`` that
``replay_run`` returns: ``matched``, ``mismatched`` with named ``differences``,
or ``not_comparable`` with a ``reason``. Since Issue #339 a ``mismatched``
child is settled ``failed`` with a ``replay_result_mismatch`` reason in the
same write; a ``matched`` or ``not_comparable`` one is ``completed``.

The source runs are built in ``tmp_path`` from a small package whose two
computational processes are outside functions in
``tests/replay_compare_executors.py``: ``make-input`` writes ``counter`` and the
declared artifact ``input``; ``make-report`` consumes ``input`` and writes
``ticks`` and the declared artifact ``report``. No provider is called.

The entry points are the ones the Issue names: ``replay_run``, ``replay_preview``,
``get_run``, ``resume_run``, ``export_run`` (reproducibility mode),
``import_run``, and the readers the comparison is defined over,
``persistence.latest_state``, ``evaluate_outcomes``, ``run_datasets`` and
``persistence.event_marker``. Where a criterion needs a surface to differ in a
way a real run cannot produce, the test wraps that reader on the service, so
the comparison is still driven through ``replay_run``.

The result's own keys are the Issue's: ``status``, ``differences`` (entries
with ``surface``), ``reason``, ``source_imported``, ``surfaces_compared``,
``unsupplied_processes``, ``source_status``, ``surface``, ``side`` and
``error``. An entry "names" an outcome, dataset, process or state version when
that value appears among the entry's values; the other keys of an entry are
the implementation's to choose.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.evidence import ExportMode
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests import replay_compare_executors as executors

STUDY_ID = "replay-compare"
SRC = "src"
ROOT = Path(__file__).resolve().parents[1]
MODULE = "tests.replay_compare_executors"
SURFACES = ("state", "outcomes", "datasets", "events")


@pytest.fixture(autouse=True)
def _reset_counters() -> Iterator[None]:
    before = set(sys.modules)
    executors.reset()
    yield
    executors.reset()
    # A replay of an imported run loads its outside code from the restored
    # build under ``genesis_outside_...``; leaving that module in place would
    # leak it into the next test in this worker.
    for name in set(sys.modules) - before:
        if name.startswith("genesis_outside_"):
            sys.modules.pop(name, None)


# -- the package ------------------------------------------------------------------


def _computational(
    process_id: str,
    function: str,
    output: str,
    effect: str,
    *,
    after: tuple[str, ...] = (),
    inputs: tuple[str, ...] = (),
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": process_id,
        "executor": {
            "mode": "computational",
            "parameters": {"entry_point": f"{MODULE}:{function}"},
        },
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "outputs": [{"artifact_type": output, "schema_ref": output}],
        "state_effects": [{"field": effect, "op": "set"}],
    }
    if after:
        process["dependencies"] = {"after": list(after)}
    if inputs:
        process["inputs"] = list(inputs)
    return process


def _package(
    workspace: Path,
    *,
    input_fn: str = "make_input",
    report_fn: str = "make_report",
    report_dataset: bool = False,
    marked: bool = False,
    schema_violation: bool = False,
) -> Path:
    """The study package, under ``workspace/pkg``.

    ``rounds`` is a state dataset (one row per completed round) and
    ``per-round`` an outcome over it grouped by phase, so every run has two
    outcome rows and a non-empty dataset whose rows carry no artifact.
    ``report_dataset`` adds ``reports``, a dataset whose source kind is
    ``artifacts`` over the declared artifact ``report``: its rows keep the
    catalog-id-first ``artifact_id`` and a ``lineage`` naming the consumed
    ``input`` instance.
    """
    source = workspace / "pkg"
    source.mkdir(parents=True)
    processes = [
        _computational("make-input", input_fn, "input", "counter"),
        _computational(
            "make-report",
            report_fn,
            "report",
            "ticks",
            after=("make-input",),
            inputs=("input",),
        ),
    ]
    states = [
        {"id": "counter", "value_type": "integer", "initial": 0},
        {"id": "ticks", "value_type": "integer", "initial": 0},
    ]
    allow = ["counter", "ticks", "inputs"]
    if marked:
        processes.append(
            {
                "id": "mark",
                "executor": {"mode": "deterministic", "supplied_at_run_time": True},
                "context_policy": "v",
                "trigger": {"type": "phase", "phase": 0, "repeat": True},
                "state_effects": [{"field": "marks", "op": "set"}],
            }
        )
        states.append({"id": "marks", "value_type": "integer", "initial": 0})
        allow.append("marks")
    datasets: list[dict[str, Any]] = [
        {"id": "rounds", "source": {"kind": "state", "snapshot": "each_completed_round"}}
    ]
    if report_dataset:
        datasets.append(
            {"id": "reports", "source": {"kind": "artifacts", "artifact_type": "report"}}
        )
    outcome: dict[str, Any] = {
        "id": "per-round",
        "source": "rounds",
        "grouping": ["phase"],
        "aggregation": {"op": "sum", "field": "counter"},
    }
    if schema_violation:
        outcome["output_schema"] = "outcome-schema"
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 1}},
        "outcomes": {"datasets": datasets, "outcomes": [outcome]},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": allow}],
            "states": states,
            "artifacts": [
                {"id": "input", "artifact_type": "object", "schema_ref": "input"},
                {"id": "report", "artifact_type": "object", "schema_ref": "report"},
            ],
        },
        "openness": {"processes": processes},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    schemas = source / "schemas"
    schemas.mkdir()
    for name in ("input", "report"):
        (schemas / f"{name}.yaml").write_text("type: object\nadditionalProperties: true\n")
    if schema_violation:
        # Valid at compile time; every evaluated row breaks it, as `oc-run-2`'s does.
        (schemas / "outcome-schema.yaml").write_text(
            "type: object\nrequired: [never_produced_field]\n"
        )
    return source


def _service(tmp_path: Path, name: str = "ws", **package: Any) -> tuple[GenesisService, str]:
    workspace = tmp_path / name
    service = GenesisService(workspace)
    _package(workspace, **package)
    build = service.compile_study("pkg", "builds/pkg")["path"]
    return service, str(build)


def _run(
    service: GenesisService,
    build: str,
    run_id: str = SRC,
    *,
    overrides: dict[str, Any] | None = None,
    expected: str = "completed",
) -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": build})
    result = service.execute_run(run_id, executor_overrides=overrides)
    assert result["status"] == expected, result.get("status")


def _source(tmp_path: Path, **package: Any) -> GenesisService:
    """A service holding the completed local source ``SRC``."""
    service, build = _service(tmp_path, **package)
    _run(service, build)
    assert service.persistence.latest_state(SRC) is not None
    return service


def _full(service: GenesisService, source: str = SRC) -> tuple[str, dict[str, Any]]:
    replay = service.replay_run(source, mode=ReplayMode.FULL)
    return str(replay["run_id"]), replay


def _result(service: GenesisService, child: str, replay: dict[str, Any]) -> dict[str, Any]:
    """The child's recorded result; the returned lineage carries the same one."""
    record = service.get_run(child)
    assert "replay_result" in record, "the completed full replay child records no replay_result"
    assert "replay_result" in replay["lineage"], "replay_run's lineage carries no replay_result"
    assert replay["lineage"]["replay_result"] == record["replay_result"]
    result = record["replay_result"]
    assert isinstance(result, dict), result
    return result


def _values(value: Any) -> list[Any]:
    """Every scalar inside ``value``, at any depth."""
    if isinstance(value, dict):
        return [item for nested in value.values() for item in _values(nested)]
    if isinstance(value, list | tuple):
        return [item for nested in value for item in _values(nested)]
    return [value]


def _entries(result: dict[str, Any], surface: str) -> list[dict[str, Any]]:
    differences = result.get("differences")
    assert isinstance(differences, list), result
    return [entry for entry in differences if entry.get("surface") == surface]


def _names(entries: list[dict[str, Any]], *values: Any) -> bool:
    """Some one entry names every value given."""
    return any(all(value in _values(entry) for value in values) for entry in entries)


def _assert_matched(result: dict[str, Any]) -> None:
    assert result["status"] == "matched", result
    assert result["differences"] == [], result


def _assert_mismatched_on(result: dict[str, Any], surface: str, *names: Any) -> None:
    assert result["status"] == "mismatched", result
    entries = _entries(result, surface)
    assert entries, f"no {surface} entry in {result['differences']}"
    assert _names(entries, *names), (names, entries)


def _assert_not_comparable(result: dict[str, Any], reason: str) -> None:
    assert result["status"] == "not_comparable", result
    assert result["reason"] == reason, result


def _completed(service: GenesisService, child: str) -> None:
    assert service.get_run(child)["status"] == "completed"


def _failed_by_mismatch(service: GenesisService, child: str) -> None:
    """Issue #339: a mismatched full replay child is failed with its reason."""
    record = service.get_run(child)
    assert record["status"] == "failed", (
        f"a mismatched full replay child is {record['status']}, not failed"
    )
    executions = record.get("executions") or []
    assert executions, record
    reason = executions[-1].get("failed_by") or {}
    assert reason.get("kind") == "replay_result_mismatch", reason
    assert str(reason.get("error") or "").startswith("REPLAY_RESULT_MISMATCH:"), reason
    for field in ("process_id", "actors", "phase", "invocation_id", "attempt", "event_id"):
        assert reason.get(field) is None, (field, reason)


def _is_child(run_id: str) -> bool:
    return run_id != SRC and run_id.startswith(f"{SRC}-replay-")


def _armed_in_the_childs_last_turn(hook: str = "make_report") -> dict[str, bool]:
    """A flag set in the child's phase-1 turn of ``hook``, after its last state read.

    The runtime reads the child's state through ``persistence.latest_state``
    when it starts; a wrapper armed by this flag changes only the reads that
    follow the child's last turn, which are the comparison's.
    """
    armed = {"on": False}

    def arm(invocation: Any) -> None:
        if _is_child(str(invocation.run_id)) and int(invocation.phase) == 1:
            armed["on"] = True

    executors.HOOKS[hook] = arm
    return armed


def _wrap(
    service: GenesisService,
    monkeypatch: pytest.MonkeyPatch,
    target: Any,
    name: str,
    change: Callable[[str, Any], Any],
    armed: dict[str, bool] | None = None,
) -> None:
    """Wrap ``target.name(run_id, ...)``; ``change(run_id, value)`` rewrites its answer.

    With ``armed``, only once ``armed["on"]`` is set.
    """
    original = getattr(target, name)

    def wrapped(run_id: str, *args: Any, **kwargs: Any) -> Any:
        if armed is not None and not armed["on"]:
            return original(run_id, *args, **kwargs)
        value = original(run_id, *args, **kwargs)
        if kwargs.get("datasets_out") is not None:
            # run_datasets fills its tables through evaluate_outcomes: leave that call alone.
            return value
        return change(str(run_id), value)

    monkeypatch.setattr(target, name, wrapped)


def _outcomes_of(service: GenesisService, change: Callable[[str, Any], Any], mp: Any) -> None:
    _wrap(service, mp, service, "evaluate_outcomes", change)


def _datasets_of(service: GenesisService, change: Callable[[str, Any], Any], mp: Any) -> None:
    _wrap(service, mp, service, "run_datasets", change)


def _state_of(service: GenesisService, change: Callable[[str, Any], Any], mp: Any) -> None:
    _wrap(
        service, mp, service.persistence, "latest_state", change, _armed_in_the_childs_last_turn()
    )


def _rows(rows: list[dict[str, Any]], outcome_id: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("outcome_id") == outcome_id]


# -- criterion 1: a faithful full replay matches (the reproduction) ------------------


def test_a_completed_full_replay_records_a_matched_result(tmp_path: Path) -> None:
    """The reproduction of "How the gap shows": at 3a34682 neither has the key."""
    service = _source(tmp_path)
    try:
        child, replay = _full(service)
        _completed(service, child)
        result = _result(service, child, replay)
        _assert_matched(result)
    finally:
        service.close()


# -- criterion 2: a different final state --------------------------------------------


def test_a_child_whose_final_state_differs_is_mismatched_and_failed(
    tmp_path: Path,
) -> None:
    """The counter-driven ``drift_state`` writes 1 in the source and 3 in the child."""
    service = _source(tmp_path, input_fn="drift_state")
    try:
        source_version = service.persistence.latest_state(SRC)[0]  # type: ignore[index]
        child, replay = _full(service)
        _failed_by_mismatch(service, child)
        child_latest = service.persistence.latest_state(child)
        assert child_latest is not None
        assert child_latest[1] != service.persistence.latest_state(SRC)[1]  # type: ignore[index]
        result = _result(service, child, replay)
        _assert_mismatched_on(result, "state", source_version)
        assert _names(_entries(result, "state"), source_version, child_latest[0])
    finally:
        service.close()


@pytest.mark.parametrize("differs", ["version", "bytes"])
def test_a_state_read_with_another_version_or_other_bytes_is_a_state_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, differs: str
) -> None:
    """What ``persistence.latest_state`` returns decides: version or bytes."""
    service = _source(tmp_path)
    try:
        source_version = service.persistence.latest_state(SRC)[0]  # type: ignore[index]

        def change(run_id: str, latest: Any) -> Any:
            if not _is_child(run_id) or latest is None:
                return latest
            version, payload, media_type = latest
            if differs == "version":
                return version + 1, payload, media_type
            return version, payload + b" ", media_type

        _state_of(service, change, monkeypatch)
        child, replay = _full(service)
        result = _result(service, child, replay)
        _assert_mismatched_on(result, "state", source_version)
        _failed_by_mismatch(service, child)
        if differs == "version":
            assert _names(_entries(result, "state"), source_version, source_version + 1)
    finally:
        service.close()


# -- criterion 3: outcome relations ---------------------------------------------------


def _drop_first(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    first = next(index for index, row in enumerate(rows) if row.get("outcome_id") == "per-round")
    return rows[:first] + rows[first + 1 :]


def _change_first(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    changed = [dict(row) for row in rows]
    first = next(row for row in changed if row.get("outcome_id") == "per-round")
    first["counter_sum"] = 999
    return changed


def _reverse(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    own = _rows(rows, "per-round")
    assert len(own) >= 2, "the outcome must hold two rows to be reordered"
    return [row for row in rows if row.get("outcome_id") != "per-round"] + own[::-1]


OUTCOME_CHANGES: dict[str, tuple[Callable[[list[dict[str, Any]]], Any], str]] = {
    "emptied": (lambda rows: [r for r in rows if r.get("outcome_id") != "per-round"], "per-round"),
    "missing-row": (_drop_first, "per-round"),
    "extra-row": (lambda rows: [*rows, dict(_rows(rows, "per-round")[0])], "per-round"),
    "changed-row": (_change_first, "per-round"),
    "reordered": (_reverse, "per-round"),
    "undeclared-id": (lambda rows: [*rows, {"outcome_id": "ghost", "n": 1}], "ghost"),
}


@pytest.mark.parametrize("case", sorted(OUTCOME_CHANGES))
def test_an_outcome_relation_that_differs_names_its_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    change_rows, named = OUTCOME_CHANGES[case]
    service = _source(tmp_path)
    try:
        assert len(_rows(service.evaluate_outcomes(SRC), "per-round")) == 2

        def change(run_id: str, rows: Any) -> Any:
            return change_rows(list(rows)) if _is_child(run_id) else rows

        _outcomes_of(service, change, monkeypatch)
        child, replay = _full(service)
        _failed_by_mismatch(service, child)
        result = _result(service, child, replay)
        _assert_mismatched_on(result, "outcomes", named)
    finally:
        service.close()


def test_an_outcome_with_rows_on_the_source_only_names_it_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other direction of "one side has rows and the other's is empty"."""
    service = _source(tmp_path)
    try:

        def change(run_id: str, rows: Any) -> Any:
            if _is_child(run_id):
                return rows
            return [row for row in rows if row.get("outcome_id") != "per-round"]

        _outcomes_of(service, change, monkeypatch)
        child, replay = _full(service)
        result = _result(service, child, replay)
        _assert_mismatched_on(result, "outcomes", "per-round")
        _failed_by_mismatch(service, child)
    finally:
        service.close()


def test_two_empty_relations_of_a_declared_outcome_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    try:

        def change(_run_id: str, rows: Any) -> Any:
            return [row for row in rows if row.get("outcome_id") != "per-round"]

        _outcomes_of(service, change, monkeypatch)
        child, replay = _full(service)
        _completed(service, child)
        _assert_matched(_result(service, child, replay))
    finally:
        service.close()


# -- criterion 4: datasets ------------------------------------------------------------


def _tables_change(
    change_tables: Callable[[dict[str, Any], dict[str, Any]], None],
) -> Callable[[str, Any], Any]:
    def change(run_id: str, value: Any) -> Any:
        if not _is_child(run_id):
            return value
        tables, dictionary = value
        tables = {key: [dict(row) for row in rows] for key, rows in tables.items()}
        dictionary = json.loads(json.dumps(dictionary, default=str))
        change_tables(tables, dictionary)
        return tables, dictionary

    return change


def _drop_rounds(tables: dict[str, Any], dictionary: dict[str, Any]) -> None:
    tables.pop("rounds")
    dictionary.pop("rounds", None)


def _add_empty(tables: dict[str, Any], dictionary: dict[str, Any]) -> None:
    tables["ghost"] = []
    dictionary["ghost"] = {"rows": 0, "columns": {}}


def _dictionary_differs(tables: dict[str, Any], dictionary: dict[str, Any]) -> None:
    entry = dictionary["rounds"]
    column = next(iter(entry["columns"]))
    entry["columns"][column]["observed_types"] = ["bytes"]


def _row_missing(tables: dict[str, Any], dictionary: dict[str, Any]) -> None:
    tables["rounds"] = tables["rounds"][1:]


def _row_extra(tables: dict[str, Any], dictionary: dict[str, Any]) -> None:
    tables["rounds"] = [*tables["rounds"], dict(tables["rounds"][0])]


def _row_changed(tables: dict[str, Any], dictionary: dict[str, Any]) -> None:
    tables["rounds"][0]["counter"] = 999


def _rows_reordered(tables: dict[str, Any], dictionary: dict[str, Any]) -> None:
    assert len(tables["rounds"]) >= 2
    tables["rounds"] = tables["rounds"][::-1]


DATASET_CHANGES: dict[str, tuple[Callable[[dict[str, Any], dict[str, Any]], None], str]] = {
    "dataset-missing": (_drop_rounds, "rounds"),
    "empty-dataset-extra": (_add_empty, "ghost"),
    "dictionary-differs": (_dictionary_differs, "rounds"),
    "row-missing": (_row_missing, "rounds"),
    "row-extra": (_row_extra, "rounds"),
    "row-changed": (_row_changed, "rounds"),
    "rows-reordered": (_rows_reordered, "rounds"),
}


@pytest.mark.parametrize("case", sorted(DATASET_CHANGES))
def test_a_dataset_that_differs_names_its_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    change_tables, named = DATASET_CHANGES[case]
    service = _source(tmp_path)
    try:
        tables, _dictionary = service.run_datasets(SRC)
        assert len(tables["rounds"]) == 2
        _datasets_of(service, _tables_change(change_tables), monkeypatch)
        child, replay = _full(service)
        _failed_by_mismatch(service, child)
        result = _result(service, child, replay)
        _assert_mismatched_on(result, "datasets", named)
    finally:
        service.close()


def _export(service: GenesisService, run_id: str, name: str) -> Path:
    service.export_run(run_id, f"exports/{name}", mode=ExportMode.REPRODUCIBILITY)
    return service.workspace / "exports" / name


def _imported(tmp_path: Path, **package: Any) -> GenesisService:
    """``SRC`` exported in reproducibility mode and imported elsewhere as ``imp-root``."""
    import shutil

    source = _source(tmp_path, report_dataset=True, **package)
    try:
        tables, _dictionary = source.run_datasets(SRC)
        assert tables["reports"], "the source's artifact dataset is empty"
        assert all(
            str(row["artifact_id"]).startswith(f"report-{SRC}-") for row in tables["reports"]
        ), tables["reports"]
        bundle = _export(source, SRC, "root")
    finally:
        source.close()
    workspace = tmp_path / "ws2"
    (workspace / "imports").mkdir(parents=True)
    shutil.copytree(bundle, workspace / "imports" / "root")
    receiver = GenesisService(workspace)
    assert receiver.import_run("imports/root", run_id="imp-root")["status"] == "imported"
    origin = (receiver.get_run("imp-root").get("manifest") or {}).get("origin") or {}
    assert origin.get("source_run_id") == SRC
    return receiver


def test_a_full_replay_of_an_imported_source_is_not_comparable_for_missing_state(
    tmp_path: Path,
) -> None:
    """Criteria 4 and 6(d), plan decision d124."""
    receiver = _imported(tmp_path)
    try:
        assert receiver.persistence.latest_state("imp-root") is None
        source_record = receiver.get_run("imp-root")
        replay = receiver.replay_run("imp-root", mode=ReplayMode.FULL)
        child = str(replay["run_id"])
        _completed(receiver, child)
        result = _result(receiver, child, replay)
        _assert_not_comparable(result, "source_state_missing")
        assert result["source_imported"] is True, result
        assert result["surfaces_compared"] == ["outcomes", "datasets", "events"], result
        assert result["differences"] == [], result
        # No state is carried or reconstructed for the imported source.
        assert receiver.persistence.latest_state("imp-root") is None
        assert receiver.get_run("imp-root") == source_record
    finally:
        receiver.close()


def test_a_local_completed_source_without_state_is_not_comparable_and_not_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The general rule of criterion 4: ``latest_state(source)`` is None."""
    service = _source(tmp_path)
    try:
        _state_of(service, lambda run_id, latest: None if run_id == SRC else latest, monkeypatch)
        child, replay = _full(service)
        _completed(service, child)
        result = _result(service, child, replay)
        _assert_not_comparable(result, "source_state_missing")
        assert not result.get("source_imported"), result
    finally:
        service.close()


# -- criterion 5: event projections and outputs --------------------------------------


def test_an_artifact_only_output_difference_is_an_events_mismatch(tmp_path: Path) -> None:
    """``drift_artifact`` changes only the ``report`` value; no dataset or outcome reads it."""
    service = _source(tmp_path, report_fn="drift_artifact")
    try:
        child, replay = _full(service)
        _failed_by_mismatch(service, child)
        source_state = service.persistence.latest_state(SRC)
        assert service.persistence.latest_state(child) == source_state
        result = _result(service, child, replay)
        _assert_mismatched_on(result, "events", "make-report")
        assert _entries(result, "state") == [], result
        assert _entries(result, "outcomes") == [], result
        assert _entries(result, "datasets") == [], result
        assert _names(_entries(result, "events"), "make-report", 0) or _names(
            _entries(result, "events"), "make-report", 1
        )
    finally:
        service.close()


def _delete_attempt_artifact(service: GenesisService, event_id: str) -> None:
    connection = service.persistence.connection
    connection.execute("DELETE FROM artifacts WHERE artifact_id = ?", (event_id,))
    connection.commit()


def test_a_missing_attempt_artifact_is_an_unreadable_events_surface(tmp_path: Path) -> None:
    """A completed event with no attempt artifact is never read as an empty output."""
    service = _source(tmp_path)
    try:
        completed = [
            event
            for event in service.trace_run(SRC, evidence=False)
            if event["kind"] == "process_completed" and event["process_id"] == "make-report"
        ]
        event_id = str(completed[-1]["event_id"])
        _delete_attempt_artifact(service, event_id)
        assert event_id not in {
            str(row["artifact_id"]) for row in service.persistence.list_artifacts(SRC)
        }
        child, replay = _full(service)
        _completed(service, child)
        result = _result(service, child, replay)
        _assert_not_comparable(result, "surface_unreadable")
        assert result["surface"] == "events", result
        assert result["side"] == "source", result
        assert result.get("error"), result
    finally:
        service.close()


# -- criterion 6: identity fields -----------------------------------------------------


def test_a_faithful_replay_with_an_artifact_dataset_and_cross_catalog_lineage_matches(
    tmp_path: Path,
) -> None:
    """6(a) and 6(e): rows differ only in identity fields, lineage names ``input``."""
    service = _source(tmp_path, report_dataset=True)
    try:
        source_rows = service.run_datasets(SRC)[0]["reports"]
        assert source_rows
        for row in source_rows:
            assert row["declared_artifact_id"] == "report"
            assert str(row["artifact_id"]).startswith(f"report-{SRC}-")
            lineage = row["lineage"]
            lineage = json.loads(lineage) if isinstance(lineage, str) else lineage
            assert lineage and all(str(item).startswith(f"input-{SRC}-") for item in lineage)
        child, replay = _full(service)
        _completed(service, child)
        assert service.run_datasets(child)[0]["reports"][0]["run_id"] == child
        _assert_matched(_result(service, child, replay))
    finally:
        service.close()


def _crafted_row(identity: str, **study: Any) -> dict[str, Any]:
    """An artifact dataset row in the engine's three id formats, for side ``identity``."""
    invocation = f"{identity}-make-report-0"
    return {
        "run_id": identity,
        "artifact_id": f"report-{invocation}-attempt-1",
        "declared_artifact_id": "report",
        "invocation_id": invocation,
        "producer_event": f"{invocation}-attempt-1",
        "lineage": json.dumps([f"input-{identity}-make-input-0-attempt-1"]),
        "experiment_id": None,
        "condition_id": "base",
        "replication": 1,
        "phase": 0,
        "score": 7,
        **study,
    }


def _crafted_datasets(
    service: GenesisService,
    monkeypatch: pytest.MonkeyPatch,
    row: Callable[[str, bool], dict[str, Any]],
) -> None:
    """Both sides' ``run_datasets`` give one ``crafted`` table of one row."""

    def change(run_id: str, value: Any) -> Any:
        tables, dictionary = value
        tables = dict(tables)
        dictionary = json.loads(json.dumps(dictionary, default=str))
        tables["crafted"] = [row(run_id, _is_child(run_id))]
        dictionary["crafted"] = {"rows": 1, "columns": {}}
        return tables, dictionary

    _datasets_of(service, change, monkeypatch)


def test_the_three_id_formats_reduce_to_the_same_value_on_each_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6(a) unit: run-id-first, event (attempt) and catalog-id-first ids, plus ``run_id``.

    The row's own ``artifact_id`` reduces through its ``declared_artifact_id``
    ``report``; its ``lineage`` element through the catalog id ``input`` it
    begins with (6(e)), not the row's ``report``.
    """
    service = _source(tmp_path)
    try:
        _crafted_datasets(service, monkeypatch, lambda run_id, _child: _crafted_row(run_id))
        child, replay = _full(service)
        _completed(service, child)
        _assert_matched(_result(service, child, replay))
    finally:
        service.close()


def test_experiment_id_is_not_compared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _source(tmp_path)
    try:
        _crafted_datasets(
            service,
            monkeypatch,
            lambda run_id, child: _crafted_row(
                run_id, experiment_id="child-exp" if child else "source-exp"
            ),
        )
        child, replay = _full(service)
        _assert_matched(_result(service, child, replay))
    finally:
        service.close()


CRAFTED_DIFFERENCES: dict[str, Callable[[str, bool], dict[str, Any]]] = {
    # 6(c): a study field holding each side's own id plus "-result".
    "study-field-run-id-literal": lambda run_id, _child: _crafted_row(
        run_id, label=f"{run_id}-result"
    ),
    # A study field whose value equals each side's run id is still study data.
    "study-field-equal-to-run-id": lambda run_id, _child: _crafted_row(run_id, owner_ref=run_id),
    # The rest of _ROW_ENVELOPE is compared exactly.
    "condition-id": lambda run_id, child: _crafted_row(
        run_id, condition_id="other" if child else "base"
    ),
    "replication": lambda run_id, child: _crafted_row(run_id, replication=2 if child else 1),
    # A lineage element whose catalog id is not in the build's catalog is not reduced.
    "lineage-outside-catalog": lambda run_id, _child: _crafted_row(
        run_id, lineage=json.dumps([f"nowhere-{run_id}-make-input-0-attempt-1"])
    ),
}


@pytest.mark.parametrize("case", sorted(CRAFTED_DIFFERENCES))
def test_a_value_outside_the_identity_rule_is_compared_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    service = _source(tmp_path)
    try:
        _crafted_datasets(service, monkeypatch, CRAFTED_DIFFERENCES[case])
        child, replay = _full(service)
        _failed_by_mismatch(service, child)
        _assert_mismatched_on(_result(service, child, replay), "datasets", "crafted")
    finally:
        service.close()


def test_an_output_literal_naming_each_sides_run_id_is_an_events_mismatch(tmp_path: Path) -> None:
    """6(b): ``run_id_literal`` returns ``<run id>-result``; no dataset reads ``report``."""
    service = _source(tmp_path, report_fn="run_id_literal")
    try:
        child, replay = _full(service)
        _failed_by_mismatch(service, child)
        assert executors.CALLS["run_id_literal"] == 4
        result = _result(service, child, replay)
        _assert_mismatched_on(result, "events", "make-report")
        assert _entries(result, "datasets") == [], result
    finally:
        service.close()


def test_an_output_literal_in_an_artifact_dataset_field_is_a_datasets_mismatch(
    tmp_path: Path,
) -> None:
    """6(c) through ``replay_run``: ``label`` is study data in the ``reports`` rows."""
    service = _source(tmp_path, report_fn="run_id_literal", report_dataset=True)
    try:
        assert service.run_datasets(SRC)[0]["reports"][0]["label"] == f"{SRC}-result"
        child, replay = _full(service)
        _failed_by_mismatch(service, child)
        _assert_mismatched_on(_result(service, child, replay), "datasets", "reports")
    finally:
        service.close()


# -- criterion 7: unsupplied processes -------------------------------------------------


def _reader_spies(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[tuple[str, str]], dict[str, bool]]:
    """Record each comparison reader call made after the child's last turn."""
    armed = _armed_in_the_childs_last_turn()
    calls: list[tuple[str, str]] = []
    for target, name in (
        (service.persistence, "latest_state"),
        (service, "evaluate_outcomes"),
        (service, "run_datasets"),
    ):

        def change(run_id: str, value: Any, _name: str = name) -> Any:
            calls.append((_name, run_id))
            return value

        _wrap(service, monkeypatch, target, name, change, armed)
    return calls, armed


def test_a_replay_with_unsupplied_processes_is_not_comparable_and_reads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, build = _service(tmp_path, marked=True)
    try:
        _run(service, build, overrides={"mark": lambda _invocation: {"marks": 1}})
        calls, armed = _reader_spies(service, monkeypatch)
        replay = service.replay_run(SRC, mode=ReplayMode.FULL)
        child = str(replay["run_id"])
        record = service.get_run(child)
        assert record["replay_unsupplied_processes"] == ["mark"]
        assert record["status"] == "completed"
        result = _result(service, child, replay)
        _assert_not_comparable(result, "unsupplied_processes")
        assert result["unsupplied_processes"] == sorted(record["replay_unsupplied_processes"])
        assert "differences" not in result, result
        assert armed["on"], "the child's last turn never ran"
        assert calls == [], calls
    finally:
        service.close()


# -- criterion 8: a source that is not completed ----------------------------------------


def test_a_child_of_a_paused_source_completes_and_records_source_not_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, build = _service(tmp_path)
    try:

        def pause_source(invocation: Any) -> None:
            if invocation.run_id == SRC and int(invocation.phase) == 0:
                run = service.get_run(SRC)
                service.transition_run(SRC, "paused", run["version"])

        executors.HOOKS["make_report"] = pause_source
        _run(service, build, expected="paused")
        executors.HOOKS.clear()
        calls, armed = _reader_spies(service, monkeypatch)
        replay = service.replay_run(SRC, mode=ReplayMode.FULL)
        child = str(replay["run_id"])
        _completed(service, child)
        assert service.get_run(SRC)["status"] == "paused"
        result = _result(service, child, replay)
        _assert_not_comparable(result, "source_not_completed")
        assert result["source_status"] == "paused", result
        assert armed["on"], "the child's last turn never ran"
        assert calls == [], calls
    finally:
        service.close()


# -- criterion 9: an unreadable surface ------------------------------------------------


def test_a_source_whose_outcomes_raise_gives_a_completed_child_with_surface_unreadable(
    tmp_path: Path,
) -> None:
    """The source executes; its ``evaluate_outcomes`` raises ``OUTPUT_SCHEMA_VIOLATION``."""
    service = _source(tmp_path, schema_violation=True)
    try:
        with pytest.raises(ValueError, match="OUTPUT_SCHEMA_VIOLATION"):
            service.evaluate_outcomes(SRC)
        child, replay = _full(service)
        _completed(service, child)
        result = _result(service, child, replay)
        _assert_not_comparable(result, "surface_unreadable")
        assert result["surface"] == "outcomes", result
        assert result["side"] in {"source", "child"}, result
        assert "OUTPUT_SCHEMA_VIOLATION" in str(result["error"]), result
    finally:
        service.close()


READERS = {
    "state": ("persistence", "latest_state"),
    "outcomes": ("service", "evaluate_outcomes"),
    "datasets": ("service", "run_datasets"),
}


@pytest.mark.parametrize("side", ["source", "child"])
@pytest.mark.parametrize("surface", sorted(READERS))
def test_a_reader_that_raises_on_either_side_is_recorded_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surface: str, side: str
) -> None:
    service = _source(tmp_path)
    try:
        owner, name = READERS[surface]
        target = service.persistence if owner == "persistence" else service
        message = f"injected {surface} read failure"

        def change(run_id: str, value: Any) -> Any:
            if (side == "child") == _is_child(run_id) and (run_id == SRC or _is_child(run_id)):
                raise RuntimeError(message)
            return value

        _wrap(service, monkeypatch, target, name, change, _armed_in_the_childs_last_turn())
        child, replay = _full(service)
        _completed(service, child)
        result = _result(service, child, replay)
        _assert_not_comparable(result, "surface_unreadable")
        assert result["surface"] == surface, result
        assert result["side"] == side, result
        assert message in str(result["error"]), result
    finally:
        service.close()


# -- criterion 10: the source changed while it was read ---------------------------------


@pytest.mark.parametrize("changed", ["event_marker", "version"])
def test_a_source_that_changes_between_the_two_reads_is_not_comparable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """The injected hook is armed in the child's last turn, after every source read
    the child's own execution makes; each later read of the source then differs."""
    service = _source(tmp_path)
    try:
        armed = {"on": False, "reads": 0}

        def arm(invocation: Any) -> None:
            if _is_child(str(invocation.run_id)) and int(invocation.phase) == 1:
                armed["on"] = True

        executors.HOOKS["make_report"] = arm
        if changed == "event_marker":
            original_marker = service.persistence.event_marker

            def marker(run_id: str) -> tuple[int, int]:
                count, rowid = original_marker(run_id)
                if armed["on"] and run_id == SRC:
                    armed["reads"] += 1
                    return count + armed["reads"], rowid + armed["reads"]
                return count, rowid

            monkeypatch.setattr(service.persistence, "event_marker", marker)
        else:
            for target in (service, service.persistence):
                original = target.get_run

                def get_run(run_id: str, _original: Any = original) -> dict[str, Any]:
                    record = _original(run_id)
                    if armed["on"] and run_id == SRC:
                        armed["reads"] += 1
                        record = {**record, "version": int(record["version"]) + armed["reads"]}
                    return record

                monkeypatch.setattr(target, "get_run", get_run)
        child, replay = _full(service)
        _completed(service, child)
        assert armed["reads"] >= 2, "the source was not read before and after"
        _assert_not_comparable(_result(service, child, replay), "source_changed")
    finally:
        service.close()


# -- criterion 11: the repeated request ---------------------------------------------------


def test_a_repeated_full_request_returns_the_stored_result_without_comparing_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source(tmp_path)
    try:
        child, first = _full(service)
        stored = _result(service, child, first)
        _assert_matched(stored)

        def refuse(_run_id: str, _value: Any) -> Any:
            raise AssertionError("the repeated request compared again")

        for owner, name in READERS.values():
            _wrap(
                service,
                monkeypatch,
                service.persistence if owner == "persistence" else service,
                name,
                refuse,
            )
        again = service.replay_run(SRC, mode=ReplayMode.FULL)
        assert again["run_id"] == child
        assert again["lineage"]["replay_result"] == stored
        assert service.get_run(child)["replay_result"] == stored
    finally:
        service.close()


# -- criterion 12: other replay modes -----------------------------------------------------


def test_a_partial_replay_carries_no_replay_result(tmp_path: Path) -> None:
    service = _source(tmp_path)
    try:
        preview = service.replay_preview(SRC, mode=ReplayMode.PARTIAL, boundary="phase:1")
        replay = service.replay_run(
            SRC,
            mode=ReplayMode.PARTIAL,
            boundary="phase:1",
            preview_token=preview["preview_token"],
        )
        child = str(replay["run_id"])
        _completed(service, child)
        assert "replay_result" not in replay["lineage"]
        assert "replay_result" not in replay
        assert "replay_result" not in service.get_run(child)
        assert replay["lineage"]["mode"] == "partial"
        assert replay["lineage"]["boundary"] == "phase:1"
    finally:
        service.close()


def test_an_artifact_replay_carries_no_replay_result(tmp_path: Path) -> None:
    service = _source(tmp_path)
    try:
        before = {str(run["id"]) for run in service.list_runs()}
        artifact_id = f"report-{SRC}-make-report-0-attempt-1"
        replay = service.replay_run(SRC, mode=ReplayMode.ARTIFACT, artifact_ids=(artifact_id,))
        assert replay["lineage"] == {"source_run_id": SRC, "mode": "artifact", "retrieval": True}
        assert "replay_result" not in replay
        assert {str(run["id"]) for run in service.list_runs()} == before
    finally:
        service.close()


# -- criterion 13: the source is only read --------------------------------------------------


def _source_snapshot(service: GenesisService) -> tuple[Any, ...]:
    connection = service.persistence.connection
    return (
        json.dumps(service.get_run(SRC), sort_keys=True, default=str),
        [dict(event) for event in service.trace_run(SRC, evidence=False)],
        service.persistence.event_marker(SRC),
        service.persistence.latest_state(SRC),
        connection.execute(
            "SELECT * FROM states WHERE run_id = ? ORDER BY state_version", (SRC,)
        ).fetchall(),
        sorted(
            json.dumps(row, sort_keys=True, default=str)
            for row in service.persistence.list_artifacts(SRC)
        ),
    )


@pytest.mark.parametrize("package", ["faithful", "state-drift"])
def test_the_source_is_unchanged_by_the_replay_and_its_comparison(
    tmp_path: Path, package: str
) -> None:
    options = {"input_fn": "drift_state"} if package == "state-drift" else {}
    service = _source(tmp_path, **options)
    try:
        before = _source_snapshot(service)
        child, replay = _full(service)
        _result(service, child, replay)
        if package == "state-drift":
            _failed_by_mismatch(service, child)
        else:
            _completed(service, child)
        assert _source_snapshot(service) == before
    finally:
        service.close()


# -- criterion 14: written with the transition to completed --------------------------------


class _ProcessDied(BaseException):
    """The process died: no ``except Exception`` handler records anything."""


class _DiesAtCompletion:
    """A connection whose first write of a replay child's ``completed`` status dies."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self.died = 0

    def _completes_child(self, sql: str, parameters: Any) -> bool:
        """An ``UPDATE runs`` that writes ``completed`` for a replay child.

        The status and the run id may be columns or inside the record's JSON.
        """
        if not sql.lstrip().upper().startswith("UPDATE RUNS"):
            return False
        values = list(parameters) if isinstance(parameters, list | tuple) else []
        texts = [value for value in values if isinstance(value, str)]
        completes = "completed" in texts or any('"status":"completed"' in t for t in texts)
        names_child = any(_is_child(t) or f'"id":"{SRC}-replay-' in t for t in texts)
        return completes and names_child

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        if not self.died and self._completes_child(sql, parameters):
            self.died += 1
            raise _ProcessDied("killed at the completing transaction")
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def test_a_child_that_dies_before_its_completing_transaction_is_resumed_with_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """14(a): running with no result after the death; resume completes and records it."""
    service = _source(tmp_path)
    workspace = service.workspace
    try:
        proxy = _DiesAtCompletion(service.persistence.connection)
        monkeypatch.setattr(service.persistence, "connection", proxy)
        with pytest.raises(_ProcessDied):
            service.replay_run(SRC, mode=ReplayMode.FULL)
        assert proxy.died == 1
        monkeypatch.setattr(service.persistence, "connection", proxy._connection)
        if service.persistence.connection.in_transaction:
            service.persistence.connection.rollback()
        (child,) = [str(run["id"]) for run in service.list_runs() if _is_child(str(run["id"]))]
        record = service.get_run(child)
        assert record["status"] == "running"
        assert "replay_result" not in record
    finally:
        service.close()
    resumed = GenesisService(workspace)
    try:
        # The dead process's lease would expire on its own; resume after "then".
        connection = resumed.persistence.connection
        connection.execute(
            "UPDATE run_leases SET expires_at = ? WHERE run_id = ?",
            ("2000-01-01T00:00:00+00:00", child),
        )
        connection.commit()
        resumed.resume_run(child)
        record = resumed.get_run(child)
        assert record["status"] == "completed"
        assert "replay_result" in record, "the resumed child completed without a replay_result"
        _assert_matched(record["replay_result"])
    finally:
        resumed.close()


def test_a_child_whose_lease_is_lost_after_its_work_is_done_completes_with_a_result(
    tmp_path: Path,
) -> None:
    """14: the ``lease_lost`` settlement path of ``_execute_claimed_run_body``."""
    service = _source(tmp_path)
    try:
        lost: list[str] = []

        def lose_lease(invocation: Any) -> None:
            run_id = str(invocation.run_id)
            if _is_child(run_id) and int(invocation.phase) == 1:
                service._leases[run_id].lost.set()
                lost.append(run_id)

        executors.HOOKS["make_report"] = lose_lease
        child, replay = _full(service)
        assert lost == [child]
        _completed(service, child)
        result = service.get_run(child).get("replay_result")
        assert result is not None, "the lease-lost completion recorded no replay_result"
        _assert_matched(result)
    finally:
        service.close()


# -- criterion 15: children completed before this change ------------------------------------


def _strip_replay_result(service: GenesisService, run_id: str) -> None:
    """Rewrite the child's stored record as one written before this slice."""
    connection = service.persistence.connection
    (payload,) = connection.execute(
        "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    record = json.loads(payload)
    record.pop("replay_result", None)
    connection.execute(
        "UPDATE runs SET payload_json = ? WHERE run_id = ?",
        (json.dumps(record, sort_keys=True, separators=(",", ":")), run_id),
    )
    connection.commit()


def test_a_child_completed_before_this_change_is_read_exported_and_replayed_as_today(
    tmp_path: Path,
) -> None:
    service = _source(tmp_path)
    try:
        child, _replay = _full(service)
        _strip_replay_result(service, child)
        assert "replay_result" not in service.get_run(child)
        again = service.replay_run(SRC, mode=ReplayMode.FULL)
        assert again["run_id"] == child
        _export(service, child, "legacy")
        grandchild = service.replay_run(child, mode=ReplayMode.FULL)
        assert service.get_run(str(grandchild["run_id"]))["status"] == "completed"
        record = service.get_run(child)
        assert record["status"] == "completed"
        assert "replay_result" not in record
    finally:
        service.close()


# -- criterion 16: the architecture page ---------------------------------------------------


def test_the_architecture_full_bullet_states_the_replay_result() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    section = page.read_text(encoding="utf-8").split("### 5.5", 1)[1].split("\n### ", 1)[0]
    full = next(line for line in section.splitlines() if line.startswith("- **FULL**"))
    for word in (
        "replay_result",
        "matched",
        "mismatched",
        "not_comparable",
        "unsupplied_processes",
        "source_not_completed",
        "source_state_missing",
        "surface_unreadable",
        "source_changed",
    ):
        assert word in full, word
    for surface in ("state", "outcome", "dataset", "event"):
        assert surface in full, surface
    # Issue #339: a mismatch fails the child, and the bullet names the reason.
    assert "REPLAY_RESULT_MISMATCH" in full
    assert "replay_result_mismatch" in full
    assert "never fails the child" not in full
