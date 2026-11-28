"""A package written before unread declarations were refused keeps a tested route.

The clickbait_mini golden study once declared named protocol phases, a
``model_freezing`` switch and a theory delay's ``rounds``. Nothing read any of
them, and the compiler now refuses each declaration rather than compiling a
package whose author believes it means something. A researcher holding such a
package must still be able to import it, be told what to remove, shed the
declarations, approve it and run it to the same result as today's golden study.

The fixture is a frozen copy of the earlier package; the test never writes to
it. The service stores a legacy default silently, so an imported copy is
refused for two declarations where the same files compiled from a source
directory are refused for three.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from genesis.compiler import (
    THEORY_DELAY_ROUNDS_MESSAGE,
    UNREAD_KEYS,
    StudyCompiler,
    ValidationIssue,
)
from genesis.service import GenesisService
from tests.test_clickbait_end_to_end import _overrides, _service
from tests.test_golden_baselines import _results

FIXTURE = Path(__file__).parent / "fixtures" / "clickbait_mini_before_unread_keys_were_refused"
GOLDEN = Path(__file__).parent / "golden_studies" / "clickbait_mini"
CONDITION = {
    "id": "governance-disclosed-peer-visibility-high",
    "factors": {"governance": "disclosed", "peer-visibility": "high"},
}
PHASES = [
    {"id": "baseline", "start": 1, "end": 3},
    {"id": "treatment", "start": 4, "end": 6},
]
SOURCE_REFUSALS = {
    ("PROTOCOL_KEY_UNREAD", "/protocol/phases"): UNREAD_KEYS["protocol"]["phases"],
    ("PROTOCOL_KEY_UNREAD", "/protocol/model_freezing"): UNREAD_KEYS["protocol"]["model_freezing"],
    ("THEORY_DELAY_ROUNDS_UNREAD", "/theory/delays/0/rounds"): THEORY_DELAY_ROUNDS_MESSAGE,
}
STORED_REFUSALS = {
    ("PROTOCOL_KEY_UNREAD", "/protocol/phases"),
    ("THEORY_DELAY_ROUNDS_UNREAD", "/theory/delays/0/rounds"),
}


def _files(root: Path) -> set[Path]:
    return {path.relative_to(root) for path in root.rglob("*") if path.is_file()}


def _imported(service: GenesisService) -> dict:
    """Import the frozen package under the id today's golden study uses."""
    source = service.workspace / "imports" / "clickbait-mini"
    source.parent.mkdir(parents=True)
    shutil.copytree(FIXTURE, source)
    return service.import_package(source, "clickbait-mini")


def _shed_approved_and_compiled(service: GenesisService) -> dict:
    draft = service.get_specification("clickbait-mini")
    service.drop_unread_declarations("clickbait-mini", draft["version"])
    service.approve_specification("clickbait-mini", draft["version"] + 1, "researcher")
    return service.compile_study(None, "builds/clickbait-mini", specification_id="clickbait-mini")


def _run(service: GenesisService, build: dict, run_id: str) -> dict:
    service.create_run(
        {
            "id": run_id,
            "study_id": "clickbait-mini",
            "build": build["path"],
            "condition_id": CONDITION["id"],
            "condition": CONDITION,
            "replication": 1,
        }
    )
    result = service.execute_run(run_id, executor_overrides=_overrides())
    assert result["status"] == "completed"
    trace = [
        (event["kind"], event.get("process_id"), event.get("phase"))
        for event in service.trace_run(run_id)
    ]
    return {"trace": trace, "results": _results(service, run_id)}


def test_the_fixture_is_the_earlier_package_and_only_the_three_declarations_moved() -> None:
    fixture_files = _files(FIXTURE)
    golden_files = _files(GOLDEN)
    assert fixture_files == golden_files
    assert not (FIXTURE / "metadata.json").exists()
    for relative in fixture_files - {Path("protocol.yaml"), Path("theory.yaml")}:
        assert (FIXTURE / relative).read_bytes() == (GOLDEN / relative).read_bytes(), relative

    fixture_protocol = yaml.safe_load((FIXTURE / "protocol.yaml").read_text())
    golden_protocol = yaml.safe_load((GOLDEN / "protocol.yaml").read_text())
    assert fixture_protocol.pop("phases") == PHASES
    assert fixture_protocol.pop("model_freezing") is True
    assert fixture_protocol == golden_protocol

    fixture_theory = yaml.safe_load((FIXTURE / "theory.yaml").read_text())
    golden_theory = yaml.safe_load((GOLDEN / "theory.yaml").read_text())
    delayed_rounds = [
        delay.pop("rounds") for delay in fixture_theory["delays"] if "rounds" in delay
    ]
    assert delayed_rounds == [1]
    assert [delay["process"] for delay in fixture_theory["delays"] if "process" in delay] == [
        "form-strategy"
    ]
    assert fixture_theory == golden_theory


def test_a_source_directory_is_refused_for_exactly_its_unread_declarations(
    tmp_path: Path,
) -> None:
    copy = tmp_path / "source"
    shutil.copytree(FIXTURE, copy)
    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(copy).compile(tmp_path / "build")
    issues = {(issue.code, issue.json_pointer): issue for issue in raised.value.issues}
    assert set(issues) == set(SOURCE_REFUSALS)
    for key, message in SOURCE_REFUSALS.items():
        assert issues[key].message == message
        assert "genesis drop-unread" in message


def test_an_imported_copy_loads_as_a_draft_that_cannot_be_approved(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        imported = _imported(service)
        assert (imported["version"], imported["status"]) == (1, "draft")
        directory = service._specification_dir("clickbait-mini")
        with pytest.raises(ValidationIssue) as raised:
            StudyCompiler(directory).compile(tmp_path / "build")
        assert {(issue.code, issue.json_pointer) for issue in raised.value.issues} == (
            STORED_REFUSALS
        )
        with pytest.raises(ValueError, match="SPECIFICATION_INVALID"):
            service.approve_specification("clickbait-mini", 1, "researcher")
    finally:
        service.close()


def test_dropping_them_saves_a_draft_that_approves_and_compiles(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        _imported(service)
        shed = service.drop_unread_declarations("clickbait-mini", 1)
        assert (shed["version"], shed["status"]) == (2, "draft")
        assert shed["removed"] == [
            {"path": "/protocol/phases", "value": PHASES},
            {"path": "/theory/delays/0/rounds", "value": 1},
        ]
        directory = service._specification_dir("clickbait-mini")
        protocol = yaml.safe_load((directory / "protocol.yaml").read_text())
        theory = yaml.safe_load((directory / "theory.yaml").read_text())
        assert not {"phases", "model_freezing"} & set(protocol)
        assert [delay["process"] for delay in theory["delays"]] == ["form-strategy"]
        assert all("rounds" not in delay for delay in theory["delays"])
        approved = service.approve_specification("clickbait-mini", 2, "researcher")
        assert approved["status"] == "approved"
        build = service.compile_study(
            None, "builds/clickbait-mini", specification_id="clickbait-mini"
        )
        assert Path(build["path"]).is_dir()
    finally:
        service.close()


def test_the_shed_package_compiles_to_the_same_build_as_todays_golden_study(
    tmp_path: Path,
) -> None:
    golden, golden_build = _service(tmp_path / "golden")
    try:
        service = GenesisService(tmp_path / "earlier")
        try:
            _imported(service)
            build = _shed_approved_and_compiled(service)
            for name in ("processes.json", "protocol.json"):
                assert json.loads((Path(build["path"]) / name).read_text()) == json.loads(
                    (Path(golden_build) / name).read_text()
                ), name
        finally:
            service.close()
    finally:
        golden.close()


def test_the_shed_package_runs_offline_as_todays_golden_study(tmp_path: Path) -> None:
    golden, golden_build = _service(tmp_path / "golden")
    try:
        from_golden = _run(golden, {"path": golden_build}, "golden-run")
    finally:
        golden.close()

    service = GenesisService(tmp_path / "earlier")
    try:
        _imported(service)
        build = _shed_approved_and_compiled(service)
        from_earlier = _run(service, build, "earlier-run")
    finally:
        service.close()

    assert from_earlier["trace"] == from_golden["trace"]
    assert from_earlier["results"] == from_golden["results"]
