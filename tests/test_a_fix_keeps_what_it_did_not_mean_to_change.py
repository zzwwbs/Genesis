"""The fixes in 4622d76 must not cost what they did not mean to change.

Found by the 2026-11-21 review of that commit (docs/findings) and verified
against the code:

* loading a stored package dropped the keys the compiler refuses, and every
  path that saved the package afterwards wrote it back without them, so an edit
  to the title erased a declared delay and the refusal that named it;
* a stored specification compiled by id and was refused by path;
* a Parquet export aborted on a column the old code had left out, when its
  values were of more than one type;
* ``tools/rename_run.py`` left ``lineage`` pointing at the old run;
* an occurrence that drew no actors was recorded only by a later event of the
  same phase, so a resume in a later phase ran it;
* a profile saved with a malformed port could not be given a correct URL;
* a filter on a column named ``field`` was read as the ``where`` grammar;
* creating or updating a specification still failed at once with ``database is
  locked``;
* a dataset field with no operator compiled and then failed after the run, and
  a conditional's operator was not checked at all;
* a replay refused before it ran was handed back as the answer to the retry;
* a CSV cell holding a plain number as text gained an apostrophe, and a header
  that starts like a formula did not;
* the server bound to every interface answers this machine's names only, and
  the warning still asked the researcher to confirm an exposure.
"""

from __future__ import annotations

import csv
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
import yaml
from fastapi.testclient import TestClient

import tools.rename_run as rename_run
from genesis import cli
from genesis.analysis import AnalysisExporter, OutcomePlan, _Accumulator
from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.outcome_plan import _apply_fields
from genesis.runtime import ProcessResult
from genesis.service import GenesisService
from tests.test_a_refused_operation_leaves_nothing_behind import (
    FakeProvider,
    _another_connection_writing,
    _replay,
    _source_run,
)
from tests.test_compiler_refuses_declarations_nothing_reads import _refused_with
from tests.test_dataset_export import STUDY
from tests.test_endpoint_binding import _profile
from tests.test_interrupted_run_equals_straight_run import (
    NONE,
    _assert_every_pause_point_matches,
    _Executor,
)

PHASES = [{"id": "warm-up", "start": 0, "end": 1}]


def _stored(service: GenesisService, monkeypatch: pytest.MonkeyPatch, **extra: Any) -> Path:
    """A draft whose files hold keys an old version accepted, as it left them."""
    write = service._write_specification_files
    protocol = extra.get("protocol", {"phases": [], "model_freezing": True})
    rounds = extra.get("rounds", 0)

    def write_old(directory: Path, payload: dict[str, Any]) -> None:
        write(directory, payload)
        for name, more in (
            ("protocol", protocol),
            ("theory", {"delays": [{"process": "tick", "rounds": rounds}]}),
        ):
            path = directory / f"{name}.yaml"
            document = yaml.safe_load(path.read_text())
            path.write_text(yaml.safe_dump({**document, **more}, sort_keys=False))

    with monkeypatch.context() as patch:
        patch.setattr(service, "_write_specification_files", write_old)
        service.create_specification(STUDY)
    return service._specification_dir("tables")


def _declared(directory: Path) -> tuple[Any, Any]:
    protocol = yaml.safe_load((directory / "protocol.yaml").read_text())
    theory = yaml.safe_load((directory / "theory.yaml").read_text())
    return protocol.get("phases"), [delay.get("rounds") for delay in theory.get("delays", [])]


# -- 1. an edit keeps what the researcher declared -------------------------------


def test_an_edit_keeps_the_declarations_the_compiler_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _stored(service, monkeypatch, protocol={"phases": PHASES}, rounds=3)
        assert _declared(directory) == (PHASES, [3])
        service.update_specification("tables", {**STUDY, "title": "Renamed"}, 1)
        assert _declared(directory) == (PHASES, [3])
        with pytest.raises(ValidationIssue) as raised:
            StudyCompiler(directory, stored=True).compile(tmp_path / "build")
        codes = {issue.code for issue in raised.value.issues}
        assert {"PROTOCOL_KEY_UNREAD", "THEORY_DELAY_ROUNDS_UNREAD"} <= codes
    finally:
        service.close()


def test_an_import_keeps_the_declarations_the_compiler_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _stored(service, monkeypatch, protocol={"phases": PHASES}, rounds=3)
        source = tmp_path / "source"
        source.mkdir()
        for member in directory.glob("*.yaml"):
            shutil.copy(member, source / member.name)
        service.import_package(source, "copy")
        assert _declared(service._specification_dir("copy")) == (PHASES, [3])
    finally:
        service.close()


# -- 2. one package, one answer ---------------------------------------------------


def test_a_stored_specification_compiles_by_path_as_it_does_by_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _stored(service, monkeypatch)
        StudyCompiler(directory).compile(tmp_path / "direct")
        service.compile_study(directory, "builds/by-path")
        assert cli.main(["validate", str(directory)]) is None
    finally:
        service.close()


# -- 3. exports -------------------------------------------------------------------


def test_a_column_of_mixed_types_is_exported_as_text(tmp_path: Path) -> None:
    rows = [{"a": 1}, {"a": 2, "b": "x"}, {"a": 3, "b": 2}]
    table = pq.read_table(AnalysisExporter.rows_to_parquet(rows, tmp_path / "t.parquet"))
    assert table.column("a").to_pylist() == [1, 2, 3]
    assert table.column("b").to_pylist() == [None, "x", "2"]


def test_csv_guards_formulas_and_leaves_numbers_alone(tmp_path: Path) -> None:
    rows = [{"n": "-1", "m": "+2.5", "f": "=1+1", "g": "-cmd", "=h": "plain"}]
    with AnalysisExporter().export_csv(rows, tmp_path / "t.csv").open(newline="") as stream:
        header, cells = list(csv.reader(stream))
    written = dict(zip(header, cells, strict=True))
    assert written == {"n": "-1", "m": "+2.5", "f": "'=1+1", "g": "'-cmd", "'=h": "plain"}


# -- 4. renaming a run ------------------------------------------------------------


def test_renaming_a_run_moves_its_lineage_with_it() -> None:
    event = {"lineage": ["count-tick-1-attempt-1-note"], "note": "count"}
    assert rename_run.rekey_ids(event, "count", "pilot") == {
        "lineage": ["pilot-tick-1-attempt-1-note"],
        "note": "count",
    }
    assert "count" in rename_run.id_text(event)


# -- 5. an empty draw, resumed in a later phase -----------------------------------


def test_an_occurrence_that_drew_no_actors_stays_finished_when_the_next_event_is_a_phase_later(
    tmp_path: Path,
) -> None:
    def executors() -> dict[str, Any]:
        return {
            "aa-enrol": _Executor(),
            "grow": _Executor(lambda _i: ProcessResult(state_effects={"roster": ["a"]})),
            "zz-tail": _Executor(),
        }

    _assert_every_pause_point_matches(
        tmp_path,
        [
            {"id": "aa-enrol", "actors": {"source": "roster"}, **NONE},
            {"id": "grow", "trigger": {"phase": 1}, "state_effects": ["roster"], **NONE},
            {"id": "zz-tail", "trigger": {"phase": 2}, **NONE},
        ],
        executors,
        {"roster": list},
        {"roster": []},
        phases=3,
    )


# -- 6. a profile with a malformed port -------------------------------------------


@pytest.mark.parametrize("port", ["abc", "99999"])
def test_a_profile_saved_with_a_malformed_port_can_be_corrected(tmp_path: Path, port: str) -> None:
    service = GenesisService(tmp_path)
    try:
        try:
            service.create_model_profile(_profile("p", f"https://api.example:{port}/v1"))
        except ValueError:
            return  # refusing the URL when it is saved leaves nothing to correct
        corrected = service.update_model_profile("p", {"base_url": "https://api.example/v1"}, 1)
        assert corrected["base_url"] == "https://api.example/v1"
    finally:
        service.close()


# -- 7. a filter on a column named `field` ----------------------------------------


def test_a_filter_on_a_column_named_field_is_still_a_column_filter() -> None:
    accumulator = _Accumulator(
        OutcomePlan("o", "rows", "value", "count", filters=[{"field": "kept"}])
    )
    assert accumulator._admits({"field": "kept", "value": 1})
    assert not accumulator._admits({"field": "dropped", "value": 1})


# -- 8. another connection is writing ----------------------------------------------


def test_a_package_edit_takes_the_write_lock_before_it_reads(tmp_path: Path) -> None:
    """A deferred transaction that reads first cannot wait for a writer: it fails at once."""
    service = GenesisService(tmp_path)
    other = sqlite3.connect(tmp_path / ".genesis" / "genesis.db", timeout=0, isolation_level=None)
    try:
        with service._package_transaction("tables"):
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
    finally:
        other.close()
        service.close()


def test_creating_and_updating_a_specification_wait_for_another_writer(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        with _another_connection_writing(service):
            draft = service.create_specification(STUDY)
        with _another_connection_writing(service):
            updated = service.update_specification(
                "tables", {**STUDY, "title": "Renamed"}, draft["version"]
            )
        assert updated["version"] == draft["version"] + 1
    finally:
        service.close()


# -- 9. dataset fields --------------------------------------------------------------


@pytest.mark.parametrize(("op", "expected"), [("arithmetic", 3), ("comparison", False)])
def test_a_field_with_no_operator_uses_the_default_the_compiler_checked(
    op: str, expected: Any
) -> None:
    step = {"name": "x", "op": op, "field": "score", "value": 1, "operator": None}
    assert _apply_fields({"score": 2}, [step])["x"] == expected


def test_a_conditional_with_an_unknown_operator_is_refused_at_compile(tmp_path: Path) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["outcomes"]["datasets"] = [
            {
                "id": "d",
                "source": {"kind": "artifacts", "artifact_type": "note"},
                "fields": [
                    {
                        "name": "high",
                        "op": "conditional",
                        "condition": {"field": "score", "op": "at-least", "value": 7},
                        "value": 1,
                        "else_value": 0,
                    }
                ],
            }
        ]

    _refused_with(tmp_path, "DATASET_OPERATOR_UNKNOWN", mutate)


# -- 10. a replay refused before it ran ----------------------------------------------


def test_a_replay_refused_before_it_ran_is_run_when_it_is_asked_for_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _source_run(tmp_path, monkeypatch)
    try:
        with monkeypatch.context() as patch:

            def refuse(*_args: Any, **_kwargs: Any) -> Any:
                raise ValueError("PREFLIGHT: no credential for the endpoint")

            patch.setattr(service, "execute_run", refuse)
            with pytest.raises(ValueError, match="PREFLIGHT"):
                _replay(service)
        monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", FakeProvider)
        retried = _replay(service)
        assert service.get_run(retried["run_id"])["status"] == "completed"
        assert retried["artifacts"]
    finally:
        service.close()


# -- 11. serving on every interface ---------------------------------------------------


def _served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str) -> Any:
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: served.update(app=app, **kwargs))
    cli.main(["serve", "--host", host, "--workspace", str(tmp_path / "workspace")])
    assert served["host"] == host
    return served["app"]


def _status(app: Any, host: str) -> int:
    with TestClient(app, base_url=f"http://{host}:8000") as client:
        return client.get("/health").status_code


def test_serving_on_every_interface_answers_this_machine_s_names_only_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    app = _served(monkeypatch, tmp_path, "0.0.0.0")
    warning = capsys.readouterr().err
    assert (_status(app, "127.0.0.1"), _status(app, "192.168.1.5")) == (200, 421)
    # The warning says what the server will do, and how to serve another machine.
    assert "confirm this exposure" not in warning
    assert "localhost" in warning and "--host" in warning


def test_serving_on_a_named_address_answers_that_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _served(monkeypatch, tmp_path, "192.168.1.5")
    assert (_status(app, "192.168.1.5"), _status(app, "attacker.example")) == (200, 421)
