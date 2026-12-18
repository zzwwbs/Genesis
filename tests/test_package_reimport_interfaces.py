"""``POST /imports`` and ``genesis import`` reach the package re-import (Issue #131).

Finding 8 of the 2026-11-30 heatwave end-to-end test: an agent editing a
package's files could not bring an edit back into its specification and
imported under ``heatwave-agent``, ``heatwave-agent-2``, ``-3``. #129 gave
``GenesisService.import_package`` the ``into_existing`` and ``expected_version``
options; this slice carries them through the API body and the CLI flags
``--into-existing`` and ``--expected-version``. Every case goes through
``TestClient(create_app(...))`` or ``genesis.cli.main`` and calls no provider.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from genesis.app import create_app
from genesis.cli import main
from genesis.service import GenesisService

SPEC_ID = "reimport-study"

STUDY: dict[str, Any] = {
    "id": SPEC_ID,
    "title": "reimport study",
    "processes": [
        {
            "id": "tick",
            "executor": {"mode": "deterministic", "supplied_at_run_time": True},
            "context_policy": "public",
            "state_effects": [{"field": "counter", "op": "set"}],
        }
    ],
    "theory": {"theory_family": "exploratory"},
    "domain": {
        "states": [{"id": "counter", "value_type": "integer", "initial": 0}],
        "artifacts": [{"id": "note", "artifact_type": "text"}],
    },
    "protocol": {"time_model": {"type": "rounds", "end": 3}},
    "outcomes": [
        {
            "id": "note-count",
            "source": "events",
            "filters": [],
            "grouping": [],
            "aggregation": {"type": "count", "field": "phase"},
        }
    ],
    "models": [],
}


# ---------------------------------------------------------------- helpers


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace holding the draft specification ``SPEC_ID`` at version 1."""
    root = tmp_path / "workspace"
    service = GenesisService(root)
    try:
        created = service.create_specification(copy.deepcopy(STUDY))
        assert created["version"] == 1
    finally:
        service.close()
    return root.resolve()


@pytest.fixture
def client(workspace: Path) -> Iterator[TestClient]:
    with TestClient(create_app(workspace), base_url="http://127.0.0.1") as test_client:
        yield test_client


def _spec_dir(workspace: Path, spec_id: str = SPEC_ID) -> Path:
    return workspace / ".genesis" / "specifications" / spec_id


def _copy_out(workspace: Path, name: str, spec_id: str = SPEC_ID) -> Path:
    """Copy the specification's directory to a package directory in the workspace."""
    package = workspace / "edits" / name
    shutil.copytree(_spec_dir(workspace, spec_id), package)
    return package


def _set_rounds(package: Path, end: int, was: int = 3) -> None:
    path = package / "protocol.yaml"
    text = path.read_text()
    assert f"end: {was}" in text, text
    path.write_text(text.replace(f"end: {was}", f"end: {end}"))


def _edited_package(workspace: Path, name: str = "pkg", end: int = 5) -> Path:
    package = _copy_out(workspace, name)
    _set_rounds(package, end)
    return package


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _state(workspace: Path, spec_id: str = SPEC_ID) -> dict[str, Any]:
    """The specification as stored: its directory, metadata and version rows."""
    directory = _spec_dir(workspace, spec_id)
    service = GenesisService(workspace)
    try:
        return {
            "tree": _tree(directory),
            "metadata": json.loads((directory / "metadata.json").read_text()),
            "specification": service.get_specification(spec_id),
            "versions": copy.deepcopy(service.list_package_versions(spec_id)),
        }
    finally:
        service.close()


def _specification_ids(workspace: Path) -> list[str]:
    service = GenesisService(workspace)
    try:
        return sorted(str(item["id"]) for item in service.list_specifications())
    finally:
        service.close()


def _error(response: Any) -> dict[str, Any]:
    body = response.json()
    assert "error" in body, body
    return body["error"]


def _cli_refused(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    with pytest.raises(SystemExit) as exited:
        main(list(argv))
    captured = capsys.readouterr()
    return int(exited.value.code or 0), captured.out, captured.err


def _cli_printed(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    main(list(argv))
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1, out
    return json.loads(out[0])


class _Spy:
    """Records the keyword arguments every ``import_package`` call receives."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict[str, Any]] = []
        original = GenesisService.import_package
        spy = self

        def recording(self_: GenesisService, *args: Any, **kwargs: Any) -> Any:
            spy.calls.append({"args": args, "kwargs": dict(kwargs)})
            return original(self_, *args, **kwargs)

        monkeypatch.setattr(GenesisService, "import_package", recording)


# ---------------------------------------------------------------- criterion 1


@pytest.mark.parametrize("extra", [{}, {"into_existing": False}], ids=["absent", "false"])
def test_api_refuses_an_existing_id_without_into_existing(
    workspace: Path, client: TestClient, extra: dict[str, Any]
) -> None:
    package = _edited_package(workspace)
    before = _state(workspace)

    response = client.post(
        "/imports", json={"source": str(package), "specification_id": SPEC_ID, **extra}
    )

    assert response.status_code == 409, response.text
    error = _error(response)
    assert error["code"] == "ALREADY_EXISTS"
    assert "into_existing" in error["message"]
    assert _state(workspace) == before


# ---------------------------------------------------------------- criterion 2


def test_cli_refusal_for_an_existing_id_names_the_flag(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _edited_package(workspace)
    before = _state(workspace)

    code, _out, err = _cli_refused(
        capsys, "import", str(workspace), "-o", str(package), "--run-id", SPEC_ID
    )

    assert code == 1
    lines = [line for line in err.splitlines() if line.strip()]
    refusals = [line for line in lines if line.startswith("ALREADY_EXISTS:")]
    assert len(refusals) == 1, err
    assert "--into-existing" in refusals[0]
    assert _state(workspace) == before


# ---------------------------------------------------------------- criterion 3


def test_api_reimport_records_the_next_draft_version(workspace: Path, client: TestClient) -> None:
    package = _edited_package(workspace)

    response = client.post(
        "/imports",
        json={"source": str(package), "specification_id": SPEC_ID, "into_existing": True},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["version"] == 2
    assert body["status"] == "draft"
    shown = client.get(f"/specifications/{SPEC_ID}")
    assert shown.status_code == 200, shown.text
    specification = shown.json()
    assert specification["version"] == 2
    assert "end: 5" in specification["files"]["protocol.yaml"]
    assert specification["form"]["protocol"]["time_model"]["end"] == 5


def test_api_reimport_with_the_current_expected_version_succeeds(
    workspace: Path, client: TestClient
) -> None:
    package = _edited_package(workspace)

    response = client.post(
        "/imports",
        json={
            "source": str(package),
            "specification_id": SPEC_ID,
            "into_existing": True,
            "expected_version": 1,
        },
    )

    assert response.status_code == 201, response.text
    assert response.json()["version"] == 2


@pytest.mark.parametrize("stale", [0, 2], ids=["behind", "ahead"])
def test_api_reimport_with_a_stale_expected_version_is_refused(
    workspace: Path, client: TestClient, stale: int
) -> None:
    package = _edited_package(workspace)
    before = _state(workspace)

    response = client.post(
        "/imports",
        json={
            "source": str(package),
            "specification_id": SPEC_ID,
            "into_existing": True,
            "expected_version": stale,
        },
    )

    assert response.status_code == 409, response.text
    assert _error(response)["code"] == "EXPECTED_VERSION"
    assert _state(workspace) == before


# ---------------------------------------------------------------- criterion 4


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("into_existing", "true"),
        ("into_existing", "false"),
        ("into_existing", 1),
        ("expected_version", True),
        ("expected_version", 1.5),
        ("expected_version", "abc"),
    ],
    ids=[
        "into_existing-string-true",
        "into_existing-string-false",
        "into_existing-one",
        "expected_version-boolean",
        "expected_version-float",
        "expected_version-word",
    ],
)
def test_api_refuses_a_mistyped_option(
    workspace: Path, client: TestClient, field: str, value: Any
) -> None:
    package = _edited_package(workspace)
    before = _state(workspace)
    ids_before = _specification_ids(workspace)
    body: dict[str, Any] = {"source": str(package), "specification_id": SPEC_ID}
    if field == "expected_version":
        body["into_existing"] = True
    body[field] = value

    response = client.post("/imports", json=body)

    assert response.status_code == 422, response.text
    error = _error(response)
    assert error["code"] == "VALIDATION_ERROR"
    assert field in error["message"]
    assert _state(workspace) == before
    assert _specification_ids(workspace) == ids_before


@pytest.mark.parametrize("value", ["true", "false", 1], ids=["string-true", "string-false", "one"])
def test_api_mistyped_into_existing_for_a_new_id_creates_nothing(
    workspace: Path, client: TestClient, value: Any
) -> None:
    package = _edited_package(workspace)
    ids_before = _specification_ids(workspace)

    response = client.post(
        "/imports",
        json={"source": str(package), "specification_id": "brand-new", "into_existing": value},
    )

    assert response.status_code == 422, response.text
    error = _error(response)
    assert error["code"] == "VALIDATION_ERROR"
    assert "into_existing" in error["message"]
    assert not _spec_dir(workspace, "brand-new").exists()
    assert _specification_ids(workspace) == ids_before


def test_api_null_into_existing_is_read_as_absent(
    workspace: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _edited_package(workspace)
    before = _state(workspace)
    spy = _Spy(monkeypatch)

    response = client.post(
        "/imports",
        json={"source": str(package), "specification_id": SPEC_ID, "into_existing": None},
    )

    assert response.status_code == 409, response.text
    assert _error(response)["code"] == "ALREADY_EXISTS"
    assert _state(workspace) == before
    assert len(spy.calls) == 1
    assert spy.calls[0]["kwargs"].get("into_existing", False) is False


def test_api_into_existing_for_a_missing_specification_is_not_found(
    workspace: Path, client: TestClient
) -> None:
    package = _edited_package(workspace)
    ids_before = _specification_ids(workspace)

    response = client.post(
        "/imports",
        json={"source": str(package), "specification_id": "never-created", "into_existing": True},
    )

    assert response.status_code == 404, response.text
    assert not _spec_dir(workspace, "never-created").exists()
    assert _specification_ids(workspace) == ids_before


# ---------------------------------------------------------------- criterion 5


def test_cli_reimport_prints_the_next_version(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _edited_package(workspace)

    result = _cli_printed(
        capsys,
        "import",
        str(workspace),
        "-o",
        str(package),
        "--run-id",
        SPEC_ID,
        "--into-existing",
    )

    assert result["version"] == 2
    assert result["status"] == "imported"
    assert "end: 5" in _state(workspace)["specification"]["files"]["protocol.yaml"]


def test_cli_reimport_with_the_current_expected_version_succeeds(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _edited_package(workspace)

    result = _cli_printed(
        capsys,
        "import",
        str(workspace),
        "-o",
        str(package),
        "--run-id",
        SPEC_ID,
        "--into-existing",
        "--expected-version",
        "1",
    )

    assert result["version"] == 2
    assert result["status"] == "imported"


def test_cli_reimport_with_a_stale_expected_version_is_refused(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _edited_package(workspace)
    before = _state(workspace)

    code, _out, err = _cli_refused(
        capsys,
        "import",
        str(workspace),
        "-o",
        str(package),
        "--run-id",
        SPEC_ID,
        "--into-existing",
        "--expected-version",
        "4",
    )

    assert code == 1
    lines = [line for line in err.splitlines() if line.strip()]
    assert len([line for line in lines if line.startswith("EXPECTED_VERSION:")]) == 1, err
    assert _state(workspace) == before


@pytest.mark.parametrize("value", ["abc", "1.5"], ids=["word", "float"])
def test_cli_non_integer_expected_version_is_refused_by_the_parser(
    workspace: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    package = _edited_package(workspace)
    before = _state(workspace)

    code, _out, err = _cli_refused(
        capsys,
        "import",
        str(workspace),
        "-o",
        str(package),
        "--run-id",
        SPEC_ID,
        "--into-existing",
        "--expected-version",
        value,
    )

    assert code == 2
    assert "--expected-version" in err
    assert _state(workspace) == before


# ---------------------------------------------------------------- criterion 6


def _import_help(capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as exited:
        main(["import", "--help"])
    assert exited.value.code == 0
    return " ".join(capsys.readouterr().out.split())


def test_cli_import_help_describes_into_existing(capsys: pytest.CaptureFixture[str]) -> None:
    text = _import_help(capsys)
    assert "--into-existing" in text
    after = text.split("--into-existing", 1)[1].lower()
    # The help line says the package becomes the existing specification's
    # next draft version.
    for word in ("existing", "draft", "version"):
        assert word in after, text


def test_cli_import_help_describes_expected_version(capsys: pytest.CaptureFixture[str]) -> None:
    text = _import_help(capsys)
    assert "--expected-version" in text
    after = text.split("--expected-version", 1)[1].lower()
    # The help line says the import is refused unless the specification is at
    # that version.
    assert "version" in after, text
    assert any(word in after for word in ("refuse", "unless", "only if", "fails")), text


# ---------------------------------------------------------------- criterion 7


def test_agent_round_trip_through_the_cli_keeps_one_specification(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _copy_out(workspace, "agent-edit")
    _set_rounds(package, 8)

    result = _cli_printed(
        capsys,
        "import",
        str(workspace),
        "-o",
        str(package),
        "--run-id",
        SPEC_ID,
        "--into-existing",
    )
    assert result["version"] == 2
    assert result["id"] == SPEC_ID

    service = GenesisService(workspace)
    try:
        approved = service.approve_specification(SPEC_ID, 2, "researcher")
        assert approved["status"] == "approved"
        compiled = service.compile_study(None, "builds/agent", specification_id=SPEC_ID)
        closure = Path(compiled["path"]) / "closure" / "protocol.yaml"
        assert "end: 8" in closure.read_text()
        assert sorted(str(item["id"]) for item in service.list_specifications()) == [SPEC_ID]
    finally:
        service.close()


# ---------------------------------------------------------------- criterion 8


def test_api_import_of_a_new_id_is_unchanged_and_passes_into_existing_false(
    workspace: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _edited_package(workspace)
    spy = _Spy(monkeypatch)

    response = client.post(
        "/imports", json={"source": str(package), "specification_id": "fresh-id"}
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["id"] == "fresh-id"
    assert body["version"] == 1
    assert body["status"] == "draft"
    assert len(spy.calls) == 1
    assert spy.calls[0]["kwargs"].get("into_existing", False) is False


def test_cli_import_of_a_new_id_is_unchanged_and_passes_into_existing_false(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _edited_package(workspace)
    spy = _Spy(monkeypatch)

    result = _cli_printed(
        capsys, "import", str(workspace), "-o", str(package), "--run-id", "fresh-id"
    )

    assert result["id"] == "fresh-id"
    assert result["version"] == 1
    assert result["status"] == "imported"
    assert len(spy.calls) == 1
    assert spy.calls[0]["kwargs"].get("into_existing", False) is False


def test_api_passes_true_into_existing_to_the_service(
    workspace: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _edited_package(workspace)
    spy = _Spy(monkeypatch)

    response = client.post(
        "/imports",
        json={
            "source": str(package),
            "specification_id": SPEC_ID,
            "into_existing": True,
            "expected_version": "1",
        },
    )

    assert response.status_code == 201, response.text
    assert len(spy.calls) == 1
    assert spy.calls[0]["kwargs"].get("into_existing") is True
    assert spy.calls[0]["kwargs"].get("expected_version") == 1


def test_cli_passes_the_flags_to_the_service(
    workspace: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _edited_package(workspace)
    spy = _Spy(monkeypatch)

    _cli_printed(
        capsys,
        "import",
        str(workspace),
        "-o",
        str(package),
        "--run-id",
        SPEC_ID,
        "--into-existing",
        "--expected-version",
        "1",
    )

    assert len(spy.calls) == 1
    assert spy.calls[0]["kwargs"].get("into_existing") is True
    assert spy.calls[0]["kwargs"].get("expected_version") == 1
