"""A build compiled from a specification carries its provenance record (Issue #311).

Design note T8, provenance row: the label of how a package was authored is
attached to the package's provenance record as data, and is shown in the build
manifest. Issue #309 wrote that record in a specification's ``metadata.json``
as ``provenance``. This slice copies it, exactly, into the build:

- ``compile_study(..., specification_id=...)`` of a specification whose
  ``provenance`` is a mapping writes ``package_provenance`` into the build's
  ``build_manifest.json`` (under the integrity recomputation) and into the
  StudyBuild record;
- a path compile, and a specification without a mapping record, add nothing,
  and every compile keeps today's ``package_snapshot`` behaviour;
- no build hash, source hash or closure digest moves.

Elicitation cases use the scripted provider of the existing approval tests; no
real provider is called. Every package is built in a workspace of its own and
copied in, so the study id of the package is the specification id and no other
specification of the test workspace shares it.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from genesis.compiler import StudyCompiler
from genesis.service import GenesisService
from tests.test_elicitation_approval import StageScriptedProvider
from tests.test_package_reimport import STUDY

STUDY_ID = "frozen-study"
KEY = "package_provenance"
STAGES = ("study-foundation", "openness", "theory", "domain", "experiment-design")


# ---------------------------------------------------------------- helpers


def _open(root: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", StageScriptedProvider)
    monkeypatch.setenv("GENESIS_FAKE_KEY", "not-a-real-key")
    svc = GenesisService(root)
    svc.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    return svc


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    svc = _open(tmp_path / "workspace", monkeypatch)
    try:
        yield svc
    finally:
        svc.close()


def _package_files(tmp_path: Path, study_id: str) -> Path:
    """A valid package for ``study_id``, written by a form-created specification
    in a workspace of its own and returned as a directory outside every
    test workspace."""
    out = tmp_path / "packages" / study_id
    if out.exists():
        return out
    factory = GenesisService(tmp_path / f"factory-{study_id}")
    try:
        study = copy.deepcopy(STUDY)
        study["id"] = study_id
        factory.create_specification(study)
        directory = factory.workspace / ".genesis" / "specifications" / study_id
        out.mkdir(parents=True)
        for path in directory.iterdir():
            if path.name in {"metadata.json", "checklist.json"}:
                continue
            if path.is_dir():
                shutil.copytree(path, out / path.name)
            else:
                shutil.copy(path, out / path.name)
    finally:
        factory.close()
    return out


def _package(service: GenesisService, tmp_path: Path, study_id: str, name: str) -> Path:
    """The package for ``study_id`` copied into ``service``'s workspace as ``name``."""
    target = (service.workspace / "packages" / name).resolve()
    shutil.copytree(_package_files(tmp_path, study_id), target)
    return target


def _spec_dir(service: GenesisService, spec_id: str) -> Path:
    return service.workspace / ".genesis" / "specifications" / spec_id


def _metadata(service: GenesisService, spec_id: str) -> dict[str, Any]:
    return json.loads((_spec_dir(service, spec_id) / "metadata.json").read_text())


def _write_provenance(service: GenesisService, spec_id: str, record: Any) -> None:
    path = _spec_dir(service, spec_id) / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["provenance"] = copy.deepcopy(record)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True))


def _import_and_approve(
    service: GenesisService, tmp_path: Path, spec_id: str = STUDY_ID, study_id: str | None = None
) -> dict[str, Any]:
    package = _package(service, tmp_path, study_id or spec_id, f"pkg-{spec_id}")
    service.import_package(package, specification_id=spec_id)
    version = int(service.get_specification(spec_id)["version"])
    return service.approve_specification(spec_id, version, "researcher")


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


def _build_manifest(compiled: dict[str, Any]) -> dict[str, Any]:
    return json.loads((Path(compiled["path"]) / "build_manifest.json").read_text())


def _build_record(service: GenesisService, build_hash: str) -> dict[str, Any]:
    rows = [
        row for row in service.persistence.list_study_builds() if row["build_hash"] == build_hash
    ]
    assert len(rows) == 1, rows
    return rows[0]


def _snapshot_digest(service: GenesisService, study_id: str) -> str:
    versions = service.persistence.list_package_versions(study_id)
    return str(versions[-1].get("snapshot_digest") or "")


def _compiler_keys(tmp_path: Path, study_id: str, name: str) -> set[str]:
    """The keys the compiler writes into ``build_manifest.json`` for this package."""
    build = StudyCompiler(_package_files(tmp_path, study_id)).compile(tmp_path / f"direct-{name}")
    return set(json.loads((Path(build.path) / "build_manifest.json").read_text()))


def _verifies(path: Path) -> bool:
    """``verify_build`` as a yes/no: it may refuse with ``BUILD_INTEGRITY``."""
    try:
        return bool(StudyCompiler.verify_build(path))
    except ValueError:
        return False


def _assert_frozen_copy(
    service: GenesisService, compiled: dict[str, Any], record: dict[str, Any]
) -> None:
    manifest = _build_manifest(compiled)
    assert manifest.get(KEY) == record, manifest
    assert _build_record(service, compiled["build_hash"]).get(KEY) == record
    assert StudyCompiler.verify_build(compiled["path"])


# ---------------------------------------------------------------- criteria 1 and 8


def test_an_imported_specification_compiles_to_a_build_with_its_record(
    service: GenesisService, tmp_path: Path
) -> None:
    """Criterion 1, and the regression of criterion 8: at the base the build has
    no ``package_provenance`` in either place."""
    _import_and_approve(service, tmp_path)
    record = copy.deepcopy(_metadata(service, STUDY_ID)["provenance"])
    assert record["origin"] == "imported" and record["sessions"] == []
    assert isinstance(record["imported_at"], str)
    snapshot = _snapshot_digest(service, STUDY_ID)
    assert snapshot

    compiled = service.compile_study(None, "builds/imported", specification_id=STUDY_ID)

    _assert_frozen_copy(service, compiled, record)
    manifest = _build_manifest(compiled)
    assert manifest.get("package_snapshot") == snapshot
    assert set(manifest) == _compiler_keys(tmp_path, STUDY_ID, "imported") | {
        "package_snapshot",
        KEY,
    }


@pytest.mark.parametrize("arrangement", ["legacy-version-row", "study-id-has-no-version"])
def test_a_record_is_copied_when_no_snapshot_is_stamped(
    service: GenesisService, tmp_path: Path, arrangement: str
) -> None:
    """Criterion 1, the rewrite that adds ``package_provenance`` alone.

    ``legacy-version-row``: the recorded version has an empty snapshot digest, as
    ``record_package_version`` writes for a payload without one (arranged by
    clearing the column; a NULL would be read as the string ``"None"`` today).
    ``study-id-has-no-version``: the package's study id is not the specification
    id, so no recorded version is found for the build's study id.
    """
    if arrangement == "legacy-version-row":
        _import_and_approve(service, tmp_path)
        service.persistence.connection.execute(
            "UPDATE package_versions SET snapshot_digest = '' WHERE study_id = ?",
            (STUDY_ID,),
        )
        study_id = STUDY_ID
    else:
        study_id = "other-study-id"
        _import_and_approve(service, tmp_path, spec_id=STUDY_ID, study_id=study_id)
        assert service.persistence.list_package_versions(study_id) == []
    record = copy.deepcopy(_metadata(service, STUDY_ID)["provenance"])
    assert record["origin"] == "imported"

    compiled = service.compile_study(None, "builds/no-snapshot", specification_id=STUDY_ID)

    assert compiled["study_id"] == study_id
    _assert_frozen_copy(service, compiled, record)
    manifest = _build_manifest(compiled)
    assert "package_snapshot" not in manifest
    assert set(manifest) == _compiler_keys(tmp_path, study_id, "no-snapshot") | {KEY}


# ---------------------------------------------------------------- criterion 2


def test_an_elicited_specification_compiles_to_a_build_with_its_session(
    service: GenesisService,
) -> None:
    session_id = _start(service, "elicited-study")
    for _stage in STAGES:
        _approve_stage(service, session_id)
    specification = service.get_specification("elicited-study")
    assert specification["status"] == "approved"
    record = copy.deepcopy(_metadata(service, "elicited-study")["provenance"])
    assert record == {"origin": "elicitation", "sessions": [session_id]}

    compiled = service.compile_study(None, "builds/elicited", specification_id="elicited-study")

    _assert_frozen_copy(service, compiled, record)
    assert "package_snapshot" in _build_manifest(compiled)


def test_an_unknown_origin_record_is_copied_as_it_is(
    service: GenesisService, tmp_path: Path
) -> None:
    """The record is arranged in ``metadata.json``, as one a session writes for a
    specification that had none, with an extra field to show nothing is derived."""
    _import_and_approve(service, tmp_path)
    record = {"origin": "unknown", "sessions": ["s-1", "s-2"], "note": "kept as written"}
    _write_provenance(service, STUDY_ID, record)
    assert service.get_specification(STUDY_ID).get("provenance") == record

    compiled = service.compile_study(None, "builds/unknown", specification_id=STUDY_ID)

    _assert_frozen_copy(service, compiled, record)


# ---------------------------------------------------------------- criterion 3


def test_a_path_compile_in_a_fresh_workspace_is_the_compiler_output(
    service: GenesisService, tmp_path: Path
) -> None:
    """(a) No recorded version of the study id: the manifest is the compiler's bytes."""
    package = _package(service, tmp_path, STUDY_ID, "pkg-path")
    compiled = service.compile_study(package, "builds/path")

    direct = StudyCompiler(_package_files(tmp_path, STUDY_ID)).compile(tmp_path / "direct-fresh")
    path_bytes = (Path(compiled["path"]) / "build_manifest.json").read_bytes()
    assert path_bytes == (Path(direct.path) / "build_manifest.json").read_bytes()
    manifest = json.loads(path_bytes)
    assert KEY not in manifest
    assert "package_snapshot" not in manifest
    assert KEY not in _build_record(service, compiled["build_hash"])
    assert StudyCompiler.verify_build(compiled["path"])


def test_a_path_compile_beside_a_snapshot_bearing_version_gets_no_record(
    service: GenesisService, tmp_path: Path
) -> None:
    """(b) The workspace holds an imported, approved version of the same study id
    with a record; the path compile gets ``package_snapshot`` as at the base and no
    ``package_provenance``."""
    _import_and_approve(service, tmp_path)
    assert isinstance(_metadata(service, STUDY_ID).get("provenance"), dict)
    snapshot = _snapshot_digest(service, STUDY_ID)
    assert snapshot

    package = _package(service, tmp_path, STUDY_ID, "pkg-path")
    compiled = service.compile_study(package, "builds/path")

    manifest = _build_manifest(compiled)
    assert manifest.get("package_snapshot") == snapshot
    assert KEY not in manifest
    assert set(manifest) == _compiler_keys(tmp_path, STUDY_ID, "path") | {"package_snapshot"}
    assert KEY not in _build_record(service, compiled["build_hash"])
    assert StudyCompiler.verify_build(compiled["path"])


@pytest.mark.parametrize("record", ["absent", "a string"], ids=["absent", "not-a-mapping"])
def test_a_specification_without_a_mapping_record_gets_no_record(
    service: GenesisService, tmp_path: Path, record: str
) -> None:
    """(c) A form-created specification has no record; the other has a string
    written into its ``metadata.json``."""
    study = copy.deepcopy(STUDY)
    study["id"] = STUDY_ID
    service.create_specification(study)
    assert "provenance" not in _metadata(service, STUDY_ID)
    if record != "absent":
        _write_provenance(service, STUDY_ID, record)
    service.approve_specification(STUDY_ID, 1, "researcher")
    assert _metadata(service, STUDY_ID).get("provenance") == (
        None if record == "absent" else record
    )

    compiled = service.compile_study(None, "builds/no-record", specification_id=STUDY_ID)

    manifest = _build_manifest(compiled)
    assert KEY not in manifest
    assert set(manifest) == _compiler_keys(tmp_path, STUDY_ID, "no-record") | {"package_snapshot"}
    assert manifest["package_snapshot"] == _snapshot_digest(service, STUDY_ID)
    assert KEY not in _build_record(service, compiled["build_hash"])
    assert StudyCompiler.verify_build(compiled["path"])


# ---------------------------------------------------------------- criterion 4


def _saved(service: GenesisService, compiled: dict[str, Any]) -> dict[str, Any]:
    path = Path(compiled["path"])
    return {
        "build_manifest": (path / "build_manifest.json").read_bytes(),
        "integrity_manifest": (path / "integrity_manifest.json").read_bytes(),
        "record": _build_record(service, compiled["build_hash"]),
    }


def test_later_writes_to_the_record_leave_the_build_frozen(
    service: GenesisService, tmp_path: Path
) -> None:
    _import_and_approve(service, tmp_path)
    record = copy.deepcopy(_metadata(service, STUDY_ID)["provenance"])
    compiled = service.compile_study(None, "builds/frozen", specification_id=STUDY_ID)
    _assert_frozen_copy(service, compiled, record)
    saved = _saved(service, compiled)

    # A later stage approval adds a session to the specification's record.
    session_id = _start(service, STUDY_ID)
    _approve_stage(service, session_id)
    after_session = _metadata(service, STUDY_ID)["provenance"]
    assert after_session != record
    assert after_session["sessions"] == [session_id]
    assert _saved(service, compiled) == saved

    # An into_existing re-import replaces it.
    package = _package(service, tmp_path, STUDY_ID, "pkg-again")
    service.import_package(package, specification_id=STUDY_ID, into_existing=True)
    after_reimport = _metadata(service, STUDY_ID)["provenance"]
    assert after_reimport["origin"] == "imported"
    assert after_reimport != record and after_reimport != after_session
    assert _saved(service, compiled) == saved
    assert _build_manifest(compiled)[KEY] == record
    assert StudyCompiler.verify_build(compiled["path"])


# ---------------------------------------------------------------- criterion 5


@pytest.mark.parametrize("where", ["_recompute_build_integrity", "record_study_build"])
def test_a_failed_compile_leaves_nothing_and_a_retry_carries_the_record(
    service: GenesisService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Injected (a) in ``_recompute_build_integrity`` or (b) in
    ``persistence.record_study_build``. At either point the rewritten manifest
    already holds the record."""
    _import_and_approve(service, tmp_path)
    record = copy.deepcopy(_metadata(service, STUDY_ID)["provenance"])
    output = service.workspace / "builds" / "interrupted"
    assert not output.exists()
    seen: list[Any] = []
    stale: list[bool] = []

    def fail(*args: Any, **_kwargs: Any) -> Any:
        manifest = json.loads((output / "build_manifest.json").read_text())
        seen.append(manifest.get(KEY))
        if where == "_recompute_build_integrity":
            # A process that died here: the rewritten manifest is not yet
            # covered by the integrity manifest.
            copied = tmp_path / "interrupted-copy"
            shutil.copytree(output, copied)
            stale.append(_verifies(copied))
        raise RuntimeError("injected failure")

    with monkeypatch.context() as injected:
        if where == "_recompute_build_integrity":
            injected.setattr(service, "_recompute_build_integrity", fail)
        else:
            injected.setattr(service.persistence, "record_study_build", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            service.compile_study(None, "builds/interrupted", specification_id=STUDY_ID)

    assert seen == [record]
    if where == "_recompute_build_integrity":
        assert stale == [False]
    assert service.persistence.list_study_builds() == []
    assert not output.exists()

    retried = service.compile_study(None, "builds/interrupted", specification_id=STUDY_ID)
    _assert_frozen_copy(service, retried, record)


# ---------------------------------------------------------------- criterion 6


def test_the_record_moves_no_build_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_record = _open(tmp_path / "with-record", monkeypatch)
    by_path = _open(tmp_path / "by-path", monkeypatch)
    try:
        _import_and_approve(with_record, tmp_path)
        record = copy.deepcopy(_metadata(with_record, STUDY_ID)["provenance"])
        from_spec = with_record.compile_study(None, "builds/spec", specification_id=STUDY_ID)
        package = _package(by_path, tmp_path, STUDY_ID, "pkg-path")
        from_path = by_path.compile_study(package, "builds/path")

        spec_manifest = _build_manifest(from_spec)
        path_manifest = _build_manifest(from_path)
        assert spec_manifest.get(KEY) == record
        assert KEY not in path_manifest
        assert from_spec["build_hash"] == from_path["build_hash"]
        for key in ("build_hash", "source_hash", "package_closure_digest"):
            assert spec_manifest[key] == path_manifest[key], key
        ignored = {"package_snapshot", KEY}
        assert {k: v for k, v in spec_manifest.items() if k not in ignored} == {
            k: v for k, v in path_manifest.items() if k not in ignored
        }
        assert StudyCompiler.verify_build(from_spec["path"])
        assert StudyCompiler.verify_build(from_path["path"])
    finally:
        with_record.close()
        by_path.close()
