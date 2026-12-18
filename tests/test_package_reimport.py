"""A package directory can be re-imported into its specification (Issue #129).

Finding 8 of the 2026-11-30 heatwave end-to-end test: an agent that edited a
package's files could not bring the edit back into its specification.
``import_package`` on an existing id refused with ``ALREADY_EXISTS`` and no hint,
so the agent imported under a new id each time and the history of one study was
spread over several specifications. ``import_package(..., into_existing=True)``
makes the package the specification's next draft version; without the option the
refusal stays and names it. Every case calls the service directly and uses no
provider.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from genesis.errors import NotFoundError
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

# Files a specification directory holds that are not part of a package's content.
_BOOKKEEPING = {"metadata.json", "checklist.json", "integrity.json"}
_ASSET_DIRS = ("prompts", "schemas", "data", "extensions")


@pytest.fixture
def service(tmp_path: Path):
    svc = GenesisService(tmp_path / "workspace")
    try:
        yield svc
    finally:
        svc.close()


def _spec_dir(service: GenesisService, spec_id: str = SPEC_ID) -> Path:
    return service.workspace / ".genesis" / "specifications" / spec_id


def _copy_out(service: GenesisService, name: str, spec_id: str = SPEC_ID) -> Path:
    """Copy the specification's directory to a package directory in the workspace."""
    package = (service.workspace / "edits" / name).resolve()
    shutil.copytree(_spec_dir(service, spec_id), package)
    return package


def _set_rounds(package: Path, end: int) -> None:
    path = package / "protocol.yaml"
    text = path.read_text()
    assert "end: 3" in text, text
    path.write_text(text.replace("end: 3", f"end: {end}"))


def _write(package: Path, relative: str, content: str) -> None:
    path = package / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _content(directory: Path) -> dict[str, bytes]:
    """The package content of a directory: section files and asset directories."""
    return {
        relative: data
        for relative, data in _tree(directory).items()
        if relative not in _BOOKKEEPING
        and (
            relative.endswith(".yaml")
            and "/" not in relative
            or relative.split("/")[0] in _ASSET_DIRS
        )
    }


def _state(service: GenesisService, spec_id: str = SPEC_ID) -> dict[str, Any]:
    directory = _spec_dir(service, spec_id)
    return {
        "tree": _tree(directory),
        "metadata": json.loads((directory / "metadata.json").read_text()),
        "specification": service.get_specification(spec_id),
        "versions": copy.deepcopy(service.list_package_versions(spec_id)),
    }


def _draft(service: GenesisService) -> dict[str, Any]:
    return service.create_specification(copy.deepcopy(STUDY))


def _code(exc: BaseException) -> str:
    message = exc.args[0] if exc.args else str(exc)
    return str(message).split(":", 1)[0]


# ---------------------------------------------------------------- criterion 1


def test_refusal_without_the_option_names_into_existing(service: GenesisService) -> None:
    _draft(service)
    package = _copy_out(service, "pkg")
    _set_rounds(package, 5)
    before = _state(service)
    with pytest.raises(ValueError, match="ALREADY_EXISTS") as refused:
        service.import_package(package, specification_id=SPEC_ID)
    assert "into_existing" in str(refused.value)
    assert _state(service) == before


# ---------------------------------------------------------------- criterion 2


def test_reimport_into_a_draft_records_the_next_draft_version(service: GenesisService) -> None:
    created = _draft(service)
    assert created["version"] == 1
    first_rows = copy.deepcopy(service.list_package_versions(SPEC_ID))
    package = _copy_out(service, "pkg")
    _set_rounds(package, 5)

    imported = service.import_package(package, specification_id=SPEC_ID, into_existing=True)

    assert imported["version"] == 2
    assert imported["status"] == "draft"
    current = service.get_specification(SPEC_ID)
    assert current["version"] == 2
    assert current["status"] == "draft"
    for name, text in current["files"].items():
        assert text == (package / name).read_text(), name
    assert "end: 5" in current["files"]["protocol.yaml"]
    rows = service.list_package_versions(SPEC_ID)
    by_version = {int(row["version"]): row for row in rows}
    assert set(by_version) == {1, 2}
    assert [row for row in rows if int(row["version"]) == 1] == first_rows
    assert by_version[2]["status"] == "draft"


def test_two_reimports_keep_every_earlier_row(service: GenesisService) -> None:
    _draft(service)
    first = _copy_out(service, "first")
    _set_rounds(first, 4)
    service.import_package(first, specification_id=SPEC_ID, into_existing=True)
    rows_after_two = copy.deepcopy(service.list_package_versions(SPEC_ID))
    second = _copy_out(service, "second")
    second_protocol = second / "protocol.yaml"
    second_protocol.write_text(second_protocol.read_text().replace("end: 4", "end: 6"))

    imported = service.import_package(second, specification_id=SPEC_ID, into_existing=True)

    assert imported["version"] == 3
    rows = service.list_package_versions(SPEC_ID)
    assert [row for row in rows if int(row["version"]) in (1, 2)] == rows_after_two
    assert {int(row["version"]) for row in rows} == {1, 2, 3}


# ---------------------------------------------------------------- criterion 3


def test_reimport_replaces_the_content_with_the_package(service: GenesisService) -> None:
    _draft(service)
    seeded = _copy_out(service, "seeded")
    _write(seeded, "prompts/keep.txt", "keep v1")
    _write(seeded, "prompts/drop.txt", "dropped later")
    _write(seeded, "data/table.csv", "a,b\n1,2\n")
    _write(seeded, "extensions/notes.txt", "extension v1")
    service.import_package(seeded, specification_id=SPEC_ID, into_existing=True)
    directory = _spec_dir(service)
    assert (directory / "prompts" / "drop.txt").is_file()
    assert (directory / "data" / "table.csv").is_file()

    edited = _copy_out(service, "edited")
    _set_rounds(edited, 7)
    _write(edited, "prompts/keep.txt", "keep v2")
    (edited / "prompts" / "drop.txt").unlink()
    _write(edited, "prompts/new.txt", "a new prompt")
    shutil.rmtree(edited / "data")
    _write(edited, "extensions/notes.txt", "extension v2")
    package_content = _content(edited)

    imported = service.import_package(edited, specification_id=SPEC_ID, into_existing=True)

    assert imported["version"] == 3
    assert _content(directory) == package_content
    assert (directory / "prompts" / "keep.txt").read_text() == "keep v2"
    assert (directory / "prompts" / "new.txt").read_text() == "a new prompt"
    assert not (directory / "prompts" / "drop.txt").exists()
    assert not (directory / "data" / "table.csv").exists()
    assert (directory / "extensions" / "notes.txt").read_text() == "extension v2"
    form = service.get_specification(SPEC_ID)["form"]
    assert form["protocol"]["time_model"]["end"] == 7


def test_the_package_directory_is_only_read(service: GenesisService) -> None:
    _draft(service)
    package = _copy_out(service, "pkg")
    _set_rounds(package, 5)
    _write(package, "prompts/p.txt", "prompt")
    before = _tree(package)

    service.import_package(package, specification_id=SPEC_ID, into_existing=True)

    assert _tree(package) == before


# ---------------------------------------------------------------- criterion 4


def test_reimport_into_an_approved_version_gives_a_draft_whose_parent_is_it(
    service: GenesisService,
) -> None:
    _draft(service)
    approved = service.approve_specification(SPEC_ID, 1, "researcher")
    assert approved["status"] == "approved"
    snapshot_before = service.get_package_snapshot(SPEC_ID, 1)
    approved_row = copy.deepcopy(
        [row for row in service.list_package_versions(SPEC_ID) if int(row["version"]) == 1]
    )
    package = _copy_out(service, "pkg")
    _set_rounds(package, 9)

    imported = service.import_package(package, specification_id=SPEC_ID, into_existing=True)

    assert imported["version"] == 2
    assert imported["status"] == "draft"
    assert "approved_version" not in imported
    assert "approved_by" not in imported
    current = service.get_specification(SPEC_ID)
    assert current["status"] == "draft"
    assert "approved_version" not in current
    assert "approved_by" not in current
    rows = service.list_package_versions(SPEC_ID)
    new_row = next(row for row in rows if int(row["version"]) == 2)
    assert new_row["parent_version"] == 1
    assert [row for row in rows if int(row["version"]) == 1] == approved_row
    assert service.get_package_snapshot(SPEC_ID, 1) == snapshot_before

    reapproved = service.approve_specification(SPEC_ID, 2, "researcher")
    assert reapproved["status"] == "approved"
    compiled = service.compile_study(None, "builds/reimported", specification_id=SPEC_ID)
    assert "end: 9" in (Path(compiled["path"]) / "closure" / "protocol.yaml").read_text()


# ---------------------------------------------------------------- criterion 5


def test_into_existing_for_a_missing_specification_is_not_found(
    service: GenesisService,
) -> None:
    _draft(service)
    package = _copy_out(service, "pkg")
    listed_before = service.list_specifications()

    with pytest.raises(NotFoundError):
        service.import_package(package, specification_id="never-created", into_existing=True)

    assert not _spec_dir(service, "never-created").exists()
    assert service.list_specifications() == listed_before
    with pytest.raises(KeyError):
        service.get_specification("never-created")


# ---------------------------------------------------------------- criterion 6


def test_expected_version_equal_to_the_current_version_succeeds(
    service: GenesisService,
) -> None:
    _draft(service)
    package = _copy_out(service, "pkg")
    _set_rounds(package, 5)

    imported = service.import_package(
        package, specification_id=SPEC_ID, into_existing=True, expected_version=1
    )

    assert imported["version"] == 2


@pytest.mark.parametrize("stale", [0, 2, 5])
def test_expected_version_mismatch_is_refused_and_changes_nothing(
    service: GenesisService, stale: int
) -> None:
    _draft(service)
    package = _copy_out(service, "pkg")
    _set_rounds(package, 5)
    before = _state(service)

    with pytest.raises(ValueError, match="EXPECTED_VERSION"):
        service.import_package(
            package, specification_id=SPEC_ID, into_existing=True, expected_version=stale
        )

    assert _state(service) == before


# ---------------------------------------------------------------- criterion 7


def _break_yaml(package: Path) -> dict[str, Any]:
    (package / "protocol.yaml").write_text("time_model: [unclosed\n  : : :\n")
    return {}


def _break_link(package: Path) -> dict[str, Any]:
    outside = package.parent.parent / "outside-secret.txt"
    outside.write_text("OUTSIDE")
    (package / "prompts").mkdir(exist_ok=True)
    (package / "prompts" / "leak.txt").symlink_to(outside)
    return {}


def _break_integrity(package: Path) -> dict[str, Any]:
    digest = hashlib.sha256((package / "study.yaml").read_bytes()).hexdigest()
    (package / "integrity.json").write_text(json.dumps({"study.yaml": digest}))
    study = package / "study.yaml"
    study.write_text(study.read_text() + "\n# tampered after the manifest\n")
    return {}


def _break_size(package: Path) -> dict[str, Any]:
    _write(package, "data/blob.bin", "x" * 4096)
    return {"size_limit_bytes": 1024}


@pytest.mark.parametrize(
    "breaker",
    [_break_yaml, _break_link, _break_integrity, _break_size],
    ids=["invalid-yaml", "symbolic-link", "integrity-digest", "size-limit"],
)
def test_a_package_failing_a_first_import_check_is_refused_and_changes_nothing(
    service: GenesisService, breaker: Any
) -> None:
    _draft(service)
    package = _copy_out(service, "pkg")
    _set_rounds(package, 5)
    extra = breaker(package)

    # The code a first import of the same package gives.
    with pytest.raises(ValueError) as first:
        service.import_package(package, specification_id="fresh-id", **extra)
    assert not _spec_dir(service, "fresh-id").exists()
    before = _state(service)

    with pytest.raises(ValueError) as refused:
        service.import_package(package, specification_id=SPEC_ID, into_existing=True, **extra)

    assert _code(refused.value) == _code(first.value)
    assert _state(service) == before


# ---------------------------------------------------------------- criterion 8


def _record_fails(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("record_package_version failed")

    monkeypatch.setattr(service.persistence, "record_package_version", boom)


def _snapshot_fails(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("_snapshot_package failed")

    monkeypatch.setattr(service, "_snapshot_package", boom)


@pytest.mark.parametrize(
    "fail", [_record_fails, _snapshot_fails], ids=["record_package_version", "_snapshot_package"]
)
def test_a_failure_after_the_first_write_restores_the_specification(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, fail: Any
) -> None:
    _draft(service)
    seeded = _copy_out(service, "seeded")
    _write(seeded, "prompts/old.txt", "old prompt")
    service.import_package(seeded, specification_id=SPEC_ID, into_existing=True)
    package = _copy_out(service, "pkg")
    _set_rounds(package, 8)
    (package / "prompts" / "old.txt").unlink()
    _write(package, "prompts/new.txt", "new prompt")
    before = _state(service)
    fail(service, monkeypatch)

    with pytest.raises(RuntimeError, match="failed"):
        service.import_package(package, specification_id=SPEC_ID, into_existing=True)

    monkeypatch.undo()
    assert _state(service) == before


# ---------------------------------------------------------------- criterion 9


def test_into_existing_defaults_to_false() -> None:
    parameters = inspect.signature(GenesisService.import_package).parameters
    assert "into_existing" in parameters
    assert parameters["into_existing"].default is False
    assert parameters["into_existing"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "expected_version" in parameters
    assert parameters["expected_version"].default is None


def test_a_first_import_without_the_option_gives_version_one(service: GenesisService) -> None:
    _draft(service)
    package = _copy_out(service, "pkg")

    imported = service.import_package(package, specification_id="first-import")

    assert imported["version"] == 1
    assert imported["status"] == "draft"
    rows = service.list_package_versions("first-import")
    assert [int(row["version"]) for row in rows] == [1]
    assert rows[0]["parent_version"] is None
    assert _content(_spec_dir(service, "first-import")) == _content(package)
