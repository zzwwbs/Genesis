"""A specification records how its package was authored (Issue #309).

Design note T8 ("Labels for imported and opaque code"): the provenance of a
package is data written when the fact it states becomes true, and a label that
cannot be established is ``unknown``. The record lives in the specification's
``metadata.json`` as ``provenance``:

- ``import_package`` (new and ``into_existing``) writes
  ``{"origin": "imported", "imported_at": <UTC>, "sessions": []}``;
- a session that creates the specification writes
  ``{"origin": "elicitation", "sessions": [<session id>]}``;
- every stage approval adds the session's id to ``sessions`` once, keeping
  ``origin``; a specification without a record gets ``origin: unknown``;
- every other write carries the record unchanged.

``metadata.json`` is outside the package content hash, the snapshot and the
build closure, so none of those digests changes.

Elicitation cases use the scripted provider of the existing approval tests; no
real provider is called.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.test_elicitation_approval import StageScriptedProvider
from tests.test_package_reimport import STUDY

SOURCE_ID = "provenance-source"
IMPORTED_ID = "provenance-imported"


# ---------------------------------------------------------------- helpers


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", StageScriptedProvider)
    monkeypatch.setenv("GENESIS_FAKE_KEY", "not-a-real-key")
    svc = GenesisService(tmp_path / "workspace")
    svc.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    try:
        yield svc
    finally:
        svc.close()


def _spec_dir(service: GenesisService, spec_id: str) -> Path:
    return service.workspace / ".genesis" / "specifications" / spec_id


def _metadata(service: GenesisService, spec_id: str) -> dict[str, Any]:
    return json.loads((_spec_dir(service, spec_id) / "metadata.json").read_text())


def _write_metadata(service: GenesisService, spec_id: str, metadata: dict[str, Any]) -> None:
    (_spec_dir(service, spec_id) / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )


def _set_provenance(service: GenesisService, spec_id: str, record: dict[str, Any] | None) -> None:
    """Arrange a stored record (or its absence, as the base commit leaves it)."""
    metadata = _metadata(service, spec_id)
    if record is None:
        metadata.pop("provenance", None)
    else:
        metadata["provenance"] = copy.deepcopy(record)
    _write_metadata(service, spec_id, metadata)


def _package(service: GenesisService, name: str = "pkg") -> Path:
    """A valid package directory: the files of a form-created specification."""
    if not _spec_dir(service, SOURCE_ID).exists():
        study = copy.deepcopy(STUDY)
        study["id"] = SOURCE_ID
        service.create_specification(study)
    target = (service.workspace / "packages" / name).resolve()
    target.mkdir(parents=True)
    for path in _spec_dir(service, SOURCE_ID).iterdir():
        if path.name in {"metadata.json", "checklist.json"}:
            continue
        if path.is_dir():
            shutil.copytree(path, target / path.name)
        else:
            shutil.copy(path, target / path.name)
    return target


def _import(service: GenesisService, spec_id: str = IMPORTED_ID) -> dict[str, Any]:
    return service.import_package(_package(service, f"pkg-{spec_id}"), specification_id=spec_id)


def _start(service: GenesisService, spec_id: str) -> str:
    started = service.start_elicitation(
        {
            "specification_id": spec_id,
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    return str(started["session_id"])


def _approve_stage(service: GenesisService, session_id: str) -> dict[str, Any]:
    service.submit_elicitation_message(session_id, "An answer.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    return service.approve_elicitation_stage(session_id, approved_by="researcher")


def _assert_utc_timestamp(value: Any, earliest: datetime, latest: datetime) -> None:
    assert isinstance(value, str), value
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert parsed.tzinfo is not None, value
    assert parsed.utcoffset() == UTC.utcoffset(parsed), value
    assert earliest <= parsed <= latest, (earliest, value, latest)


def _imported_record(record: Any, earliest: datetime, latest: datetime) -> None:
    assert isinstance(record, dict), record
    assert set(record) == {"origin", "imported_at", "sessions"}, record
    assert record["origin"] == "imported"
    assert record["sessions"] == []
    _assert_utc_timestamp(record["imported_at"], earliest, latest)


def _now() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------- criterion 1


def test_import_records_imported_provenance(service: GenesisService) -> None:
    package = _package(service)
    before = _now()
    returned = service.import_package(package, specification_id=IMPORTED_ID)
    after = _now()

    _imported_record(returned.get("provenance"), before, after)
    stored = _metadata(service, IMPORTED_ID)
    assert stored.get("provenance") == returned["provenance"]
    assert service.get_specification(IMPORTED_ID)["provenance"] == returned["provenance"]


# ---------------------------------------------------------------- criterion 2


def test_reimport_replaces_the_record_with_a_fresh_imported_one(
    service: GenesisService,
) -> None:
    _import(service)
    _set_provenance(service, IMPORTED_ID, {"origin": "elicitation", "sessions": ["s1"]})
    package = _package(service, "again")

    before = _now()
    returned = service.import_package(package, specification_id=IMPORTED_ID, into_existing=True)
    after = _now()

    assert returned["version"] == 2
    _imported_record(returned.get("provenance"), before, after)
    assert _metadata(service, IMPORTED_ID).get("provenance") == returned["provenance"]


def test_reimport_gives_a_new_imported_at(service: GenesisService) -> None:
    first = _import(service)
    _imported_record(first.get("provenance"), datetime.min.replace(tzinfo=UTC), _now())
    package = _package(service, "again")
    between = _now()
    second = service.import_package(package, specification_id=IMPORTED_ID, into_existing=True)
    _imported_record(second.get("provenance"), between, _now())
    assert second["provenance"]["imported_at"] != first["provenance"]["imported_at"]


# ---------------------------------------------------------------- criterion 3


def test_start_elicitation_creating_a_specification_names_the_session(
    service: GenesisService,
) -> None:
    session_id = _start(service, "elicited-study")
    assert _metadata(service, "elicited-study").get("provenance") == {
        "origin": "elicitation",
        "sessions": [session_id],
    }


def test_start_elicitation_on_an_existing_specification_writes_no_record(
    service: GenesisService,
) -> None:
    service.create_specification({"id": "form-study", "title": "Form", "description": "d"})
    before = (_spec_dir(service, "form-study") / "metadata.json").read_bytes()
    _start(service, "form-study")
    assert (_spec_dir(service, "form-study") / "metadata.json").read_bytes() == before


def test_first_stage_approval_of_an_elicited_specification_keeps_one_session(
    service: GenesisService,
) -> None:
    session_id = _start(service, "elicited-study")
    _approve_stage(service, session_id)
    assert _metadata(service, "elicited-study").get("provenance") == {
        "origin": "elicitation",
        "sessions": [session_id],
    }


# ---------------------------------------------------------------- criterion 4


def test_approvals_by_one_session_record_its_id_once(service: GenesisService) -> None:
    _import(service)
    imported = _metadata(service, IMPORTED_ID)["provenance"]
    session_id = _start(service, IMPORTED_ID)

    first = _approve_stage(service, session_id)
    assert first["current_stage"] == "openness"
    second = _approve_stage(service, session_id)
    assert second["current_stage"] == "theory"

    record = _metadata(service, IMPORTED_ID)["provenance"]
    assert record == {**imported, "sessions": [session_id]}
    assert len(_metadata(service, IMPORTED_ID)["elicitation_approvals"]) == 2


def test_a_second_session_is_appended_after_the_first(service: GenesisService) -> None:
    first_session = _start(service, "elicited-study")
    _approve_stage(service, first_session)
    second_session = _start(service, "elicited-study")
    assert second_session != first_session
    _approve_stage(service, second_session)
    _approve_stage(service, first_session)

    assert _metadata(service, "elicited-study")["provenance"] == {
        "origin": "elicitation",
        "sessions": [first_session, second_session],
    }


def test_an_approval_keeps_the_imported_origin_and_timestamp(service: GenesisService) -> None:
    _import(service)
    imported = copy.deepcopy(_metadata(service, IMPORTED_ID)["provenance"])
    assert imported["origin"] == "imported"
    session_id = _start(service, IMPORTED_ID)
    _approve_stage(service, session_id)

    record = _metadata(service, IMPORTED_ID)["provenance"]
    assert record["origin"] == "imported"
    assert record["imported_at"] == imported["imported_at"]
    assert record["sessions"] == [session_id]


def test_an_approval_without_a_record_writes_origin_unknown(service: GenesisService) -> None:
    service.create_specification({"id": "form-study", "title": "Form", "description": "d"})
    assert "provenance" not in _metadata(service, "form-study")
    session_id = _start(service, "form-study")
    _approve_stage(service, session_id)
    assert _metadata(service, "form-study")["provenance"] == {
        "origin": "unknown",
        "sessions": [session_id],
    }


def test_the_session_id_is_written_with_the_approval_entry(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observed at the atomic metadata replacement ``_record_stage_approval`` uses."""
    _import(service)
    session_id = _start(service, IMPORTED_ID)
    metadata_path = _spec_dir(service, IMPORTED_ID) / "metadata.json"
    replaced: list[dict[str, Any]] = []
    real_replace = os.replace

    def observing_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if Path(dst) == metadata_path:
            replaced.append(json.loads(Path(src).read_text()))
        real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr("genesis.service.os.replace", observing_replace)
    _approve_stage(service, session_id)

    with_entry = [item for item in replaced if item.get("elicitation_approvals")]
    assert with_entry, "the approval entry was not written by a metadata replacement"
    assert with_entry[0]["provenance"]["sessions"] == [session_id]
    assert _metadata(service, IMPORTED_ID)["provenance"]["sessions"] == [session_id]


# ---------------------------------------------------------------- criterion 5


def test_a_form_created_specification_has_no_record(service: GenesisService) -> None:
    created = service.create_specification(
        {"id": "form-study", "title": "Form", "description": "d"}
    )
    assert "provenance" not in created
    assert "provenance" not in _metadata(service, "form-study")


def test_update_specification_carries_the_imported_record(service: GenesisService) -> None:
    _import(service)
    record = copy.deepcopy(_metadata(service, IMPORTED_ID)["provenance"])
    assert record["origin"] == "imported"
    updated = service.update_specification(IMPORTED_ID, {"description": "edited"}, 1)
    assert updated["version"] == 2
    assert _metadata(service, IMPORTED_ID)["provenance"] == record


@pytest.mark.parametrize(
    "record",
    [
        {"origin": "elicitation", "sessions": ["s1", "s2"]},
        {"origin": "unknown", "sessions": ["s1"]},
        None,
    ],
    ids=["elicitation", "unknown", "absent"],
)
def test_update_specification_leaves_any_record_as_it_was(
    service: GenesisService, record: dict[str, Any] | None
) -> None:
    service.create_specification({"id": "form-study", "title": "Form", "description": "d"})
    _set_provenance(service, "form-study", record)
    service.update_specification("form-study", {"description": "edited"}, 1)
    assert _metadata(service, "form-study").get("provenance") == record


def test_drop_unread_declarations_carries_the_imported_record(service: GenesisService) -> None:
    _import(service)
    record = copy.deepcopy(_metadata(service, IMPORTED_ID)["provenance"])
    assert record["origin"] == "imported"
    service.drop_unread_declarations(IMPORTED_ID, 1)
    assert _metadata(service, IMPORTED_ID)["provenance"] == record


# ---------------------------------------------------------------- criterion 6


@pytest.mark.parametrize("where", ["persist_checklist", "_snapshot_package", "record_package"])
def test_a_failed_new_import_leaves_nothing_and_a_retry_records_afresh(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Injected after ``metadata.json`` is written: in ``persist_checklist``,
    ``_snapshot_package`` or the registry's ``record_package_version``."""
    package = _package(service)
    target = _spec_dir(service, IMPORTED_ID)
    seen: list[Any] = []

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        seen.append(json.loads((target / "metadata.json").read_text()).get("provenance"))
        raise RuntimeError("injected failure")

    with monkeypatch.context() as injected:
        if where == "persist_checklist":
            injected.setattr("genesis.service.persist_checklist", fail)
        elif where == "_snapshot_package":
            injected.setattr(service, "_snapshot_package", fail)
        else:
            injected.setattr(service.persistence, "record_package_version", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            service.import_package(package, specification_id=IMPORTED_ID)
    assert seen and isinstance(seen[0], dict) and seen[0].get("origin") == "imported"
    assert not target.exists()

    before = _now()
    retried = service.import_package(package, specification_id=IMPORTED_ID)
    _imported_record(retried.get("provenance"), before, _now())
    assert _metadata(service, IMPORTED_ID)["provenance"] == retried["provenance"]


def test_a_failed_reimport_restores_the_earlier_record(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Injected in ``persist_checklist``, after the re-import's metadata write,
    inside ``_package_transaction``."""
    _import(service)
    _set_provenance(service, IMPORTED_ID, {"origin": "elicitation", "sessions": ["s1"]})
    metadata_path = _spec_dir(service, IMPORTED_ID) / "metadata.json"
    before = metadata_path.read_bytes()
    package = _package(service, "again")
    seen: list[Any] = []

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        seen.append(json.loads(metadata_path.read_text()).get("provenance"))
        raise RuntimeError("injected failure")

    monkeypatch.setattr("genesis.service.persist_checklist", fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        service.import_package(package, specification_id=IMPORTED_ID, into_existing=True)

    assert seen and seen[0].get("origin") == "imported" and seen[0].get("sessions") == []
    assert metadata_path.read_bytes() == before


def test_a_stale_reimport_leaves_the_record_unchanged(service: GenesisService) -> None:
    _import(service)
    _set_provenance(service, IMPORTED_ID, {"origin": "elicitation", "sessions": ["s1"]})
    metadata_path = _spec_dir(service, IMPORTED_ID) / "metadata.json"
    before = metadata_path.read_bytes()
    with pytest.raises(ValueError, match="EXPECTED_VERSION"):
        service.import_package(
            _package(service, "again"),
            specification_id=IMPORTED_ID,
            into_existing=True,
            expected_version=7,
        )
    assert metadata_path.read_bytes() == before


def test_a_failed_stage_approval_restores_the_record_and_approvals(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Injected after ``_record_stage_approval`` returns, still inside the
    approval's ``_package_transaction``."""
    _import(service)
    session_id = _start(service, IMPORTED_ID)
    metadata_path = _spec_dir(service, IMPORTED_ID) / "metadata.json"
    before_metadata = json.loads(metadata_path.read_text())
    seen: list[Any] = []
    real_record = service._record_stage_approval

    def record_then_fail(*args: Any, **kwargs: Any) -> None:
        real_record(*args, **kwargs)
        seen.append(json.loads(metadata_path.read_text()))
        raise RuntimeError("injected failure")

    monkeypatch.setattr(service, "_record_stage_approval", record_then_fail)
    service.submit_elicitation_message(session_id, "An answer.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    with pytest.raises(RuntimeError, match="injected failure"):
        service.approve_elicitation_stage(session_id, approved_by="researcher")

    assert seen and seen[0]["provenance"]["sessions"] == [session_id]
    after = json.loads(metadata_path.read_text())
    assert after.get("provenance") == before_metadata.get("provenance")
    assert after.get("elicitation_approvals") == before_metadata.get("elicitation_approvals")
    assert after == before_metadata


def test_a_refused_stage_approval_leaves_the_record_unchanged(service: GenesisService) -> None:
    _import(service)
    session_id = _start(service, IMPORTED_ID)
    metadata_path = _spec_dir(service, IMPORTED_ID) / "metadata.json"
    before = metadata_path.read_bytes()
    with pytest.raises(ValueError, match="STAGE_INCOMPLETE"):
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    assert metadata_path.read_bytes() == before


# ---------------------------------------------------------------- criterion 7


def _path_compile(root: Path, directory: Path, name: str) -> dict[str, Any]:
    """Compile a copy of ``directory`` by path in its own workspace.

    One workspace holds one build record per build hash, so each content state
    is compiled in a workspace of its own.
    """
    fresh = GenesisService(root / f"compile-{name}")
    try:
        source = fresh.workspace / "source"
        shutil.copytree(directory, source)
        built = fresh.compile_study(source, "builds/out")
        manifest = built["manifest"]
        return {
            "build_hash": built["build_hash"],
            "source_hash": manifest["source_hash"],
            "package_closure_digest": manifest["package_closure_digest"],
        }
    finally:
        fresh.close()


def _identity(service: GenesisService, tmp_path: Path, name: str) -> dict[str, Any]:
    directory = _spec_dir(service, IMPORTED_ID)
    stripped = tmp_path / f"stripped-{name}"
    shutil.copytree(directory, stripped)
    (stripped / "metadata.json").unlink()
    version = int(_metadata(service, IMPORTED_ID)["version"])
    rows = [
        row for row in service.list_package_versions(IMPORTED_ID) if int(row["version"]) == version
    ]
    return {
        "content_hash": GenesisService._package_content_hash(directory),
        "content_hash_without_metadata": GenesisService._package_content_hash(stripped),
        "row_content_hashes": {row["content_hash"] for row in rows},
        "row_snapshot_digests": {row.get("snapshot_digest") for row in rows},
        "snapshot_without_metadata": service._snapshot_package(stripped),
        "compiled": _path_compile(tmp_path, directory, name),
        "compiled_without_metadata": _path_compile(tmp_path, stripped, f"{name}-stripped"),
    }


def _assert_record_changes_no_digest(identity: dict[str, Any]) -> None:
    assert identity["content_hash"] == identity["content_hash_without_metadata"]
    assert identity["row_content_hashes"] == {identity["content_hash"]}
    assert identity["row_snapshot_digests"] == {identity["snapshot_without_metadata"]}
    assert identity["compiled"] == identity["compiled_without_metadata"]


def test_the_record_changes_no_package_snapshot_or_build_digest(
    service: GenesisService, tmp_path: Path
) -> None:
    package = _package(service)
    package_hash = GenesisService._package_content_hash(package)
    package_compiled = _path_compile(tmp_path, package, "package")

    service.import_package(package, specification_id=IMPORTED_ID)
    imported = _identity(service, tmp_path, "imported")
    _assert_record_changes_no_digest(imported)
    assert imported["content_hash"] == package_hash
    assert imported["compiled"] == package_compiled

    service.approve_specification(IMPORTED_ID, 1, "researcher")
    approved = _identity(service, tmp_path, "approved")
    _assert_record_changes_no_digest(approved)
    assert approved["content_hash"] == imported["content_hash"]
    assert approved["row_snapshot_digests"] == imported["row_snapshot_digests"]
    assert approved["compiled"] == imported["compiled"]

    session_id = _start(service, IMPORTED_ID)
    _approve_stage(service, session_id)
    after_session = _identity(service, tmp_path, "session")
    _assert_record_changes_no_digest(after_session)
    assert _metadata(service, IMPORTED_ID).get("provenance", {}).get("sessions") == [session_id]


# ---------------------------------------------------------------- criterion 8


@pytest.fixture
def legacy(service: GenesisService) -> GenesisService:
    """An imported specification whose metadata has no record, as the base leaves it."""
    _import(service)
    _set_provenance(service, IMPORTED_ID, None)
    return service


def test_a_legacy_specification_is_approved_and_compiled_without_a_record(
    legacy: GenesisService,
) -> None:
    approved = legacy.approve_specification(IMPORTED_ID, 1, "researcher")
    assert approved["status"] == "approved"
    assert "provenance" not in _metadata(legacy, IMPORTED_ID)
    compiled = legacy.compile_study(None, "builds/legacy", specification_id=IMPORTED_ID)
    assert compiled["build_hash"]
    assert "provenance" not in _metadata(legacy, IMPORTED_ID)


def test_a_legacy_specification_is_edited_without_a_record(legacy: GenesisService) -> None:
    updated = legacy.update_specification(IMPORTED_ID, {"description": "edited"}, 1)
    assert updated["version"] == 2
    assert "provenance" not in _metadata(legacy, IMPORTED_ID)
    legacy.drop_unread_declarations(IMPORTED_ID, 2)
    assert "provenance" not in _metadata(legacy, IMPORTED_ID)


def test_a_legacy_specification_reimported_gets_the_imported_record(
    legacy: GenesisService,
) -> None:
    before = _now()
    returned = legacy.import_package(
        _package(legacy, "again"), specification_id=IMPORTED_ID, into_existing=True
    )
    assert returned["version"] == 2
    _imported_record(_metadata(legacy, IMPORTED_ID).get("provenance"), before, _now())


def test_a_legacy_specification_used_by_a_session_gets_origin_unknown(
    legacy: GenesisService,
) -> None:
    session_id = _start(legacy, IMPORTED_ID)
    assert "provenance" not in _metadata(legacy, IMPORTED_ID)
    approved = _approve_stage(legacy, session_id)
    assert approved["current_stage"] == "openness"
    assert _metadata(legacy, IMPORTED_ID)["provenance"] == {
        "origin": "unknown",
        "sessions": [session_id],
    }
