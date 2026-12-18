"""Every run manifest states the package provenance of its build (Issue #313).

Design note T8, provenance row: the label "imported without an elicitation
record" is shown in the run manifest, attached as data and never guessed.
Issue #311 froze a specification's ``provenance`` record into the build's
``build_manifest.json`` as ``package_provenance``. This slice copies it into
every newly built run manifest as the top-level ``package_provenance``, with
``imported_without_elicitation_record`` derived from the record's ``origin``:

- ``"imported"`` gives ``true``, ``"elicitation"`` gives ``false``, any other
  origin gives ``"unknown"``; the derived key replaces one the record carried;
- a run with no build, or whose build manifest holds no mapping record, gets
  exactly ``{"imported_without_elicitation_record": "unknown"}``;
- the value is read only from the build's ``build_manifest.json``, never from
  the specification, and is never put inside ``execution``.

The entry points are ``import_package``, ``approve_specification``,
``compile_study``, ``create_run``, ``execute_run``, ``replay_preview`` /
``replay_run``, ``export_run`` (reproducibility mode), ``import_run``,
``get_run`` and ``_build_run_manifest`` / ``_attach_run_manifest`` (the one
place a run manifest is built). Elicitation uses the scripted provider of the
existing approval tests and every executor is a test override: no real
provider is called.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis.compiler import StudyCompiler
from genesis.evidence import ExportMode
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.test_package_provenance_frozen import (
    STAGES,
    _approve_stage,
    _metadata,
    _open,
    _start,
    _write_provenance,
)
from tests.test_package_reimport import STUDY as REIMPORT_STUDY

STUDY_ID = "provenance-run-study"
KEY = "package_provenance"
LABEL = "imported_without_elicitation_record"
UNKNOWN_ONLY = {LABEL: "unknown"}

# The re-import study with a branchable ``policy`` factor its one process reads,
# so a BRANCH replay has an effective factor change to make.
STUDY: dict[str, Any] = {
    **copy.deepcopy(REIMPORT_STUDY),
    "processes": [
        {
            **copy.deepcopy(REIMPORT_STUDY["processes"][0]),
            "executor": {
                "mode": "deterministic",
                "supplied_at_run_time": True,
                "parameters": {"reads_condition": ["condition.factors.policy"]},
            },
        }
    ],
    "protocol": {
        "time_model": {"type": "rounds", "start": 1, "end": 3},
        "factors": [{"id": "policy", "levels": ["strict", "lenient"], "branchable": True}],
    },
}
CONDITION = {"id": "policy-strict", "factors": {"policy": "strict"}}
BRANCH = {"overrides": {"policy": "lenient"}, "justification": "branch under the lenient policy"}


# ---------------------------------------------------------------- helpers


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GenesisService]:
    svc = _open(tmp_path / "workspace", monkeypatch)
    try:
        yield svc
    finally:
        svc.close()


def _study(study_id: str = STUDY_ID) -> dict[str, Any]:
    study = copy.deepcopy(STUDY)
    study["id"] = study_id
    return study


def _package_files(tmp_path: Path, study_id: str = STUDY_ID) -> Path:
    """A valid package for ``study_id``, written by a form-created specification
    in a workspace of its own, outside every test workspace."""
    out = tmp_path / "packages" / study_id
    if out.exists():
        return out
    factory = GenesisService(tmp_path / f"factory-{study_id}")
    try:
        factory.create_specification(_study(study_id))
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


def _package(service: GenesisService, tmp_path: Path, name: str) -> Path:
    target = (service.workspace / "packages" / name).resolve()
    shutil.copytree(_package_files(tmp_path), target)
    return target


def _import_and_approve(service: GenesisService, tmp_path: Path) -> None:
    package = _package(service, tmp_path, "pkg-imported")
    service.import_package(package, specification_id=STUDY_ID)
    version = int(service.get_specification(STUDY_ID)["version"])
    service.approve_specification(STUDY_ID, version, "researcher")


def _imported_build(service: GenesisService, tmp_path: Path, name: str = "imported") -> str:
    """A build compiled from an imported, approved specification; its path."""
    _import_and_approve(service, tmp_path)
    compiled = service.compile_study(None, f"builds/{name}", specification_id=STUDY_ID)
    return str(compiled["path"])


def _path_build(service: GenesisService, tmp_path: Path, name: str = "path") -> str:
    package = _package(service, tmp_path, f"pkg-{name}")
    return str(service.compile_study(package, f"builds/{name}")["path"])


def _build_manifest(build: str | Path) -> dict[str, Any]:
    return json.loads((Path(build) / "build_manifest.json").read_text())


def _rewrite_build_record(build: str | Path, record: Any, *, remove: bool = False) -> None:
    """Set (or remove) ``package_provenance`` in a build manifest and recompute
    its integrity, as a build compiled with another record (or at the base
    form) would hold it."""
    path = Path(build) / "build_manifest.json"
    manifest = json.loads(path.read_text())
    if remove:
        manifest.pop(KEY, None)
    else:
        manifest[KEY] = copy.deepcopy(record)
    path.chmod(0o644)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    GenesisService._recompute_build_integrity(Path(build))
    assert StudyCompiler.verify_build(build)


def _overrides(build: str | Path) -> dict[str, Any]:
    """A trivial override for every process the build declares."""
    processes = json.loads((Path(build) / "processes.json").read_text())
    return {str(process["id"]): (lambda _invocation: {}) for process in processes}


def _run(service: GenesisService, run_id: str, build: str | Path) -> dict[str, Any]:
    """Create and execute a run of ``build`` in its base condition; its manifest."""
    service.create_run({"id": run_id, "build": str(build)})
    result = service.execute_run(run_id, executor_overrides=_overrides(build))
    assert result["status"] == "completed", result.get("status")
    manifest = service.get_run(run_id)["manifest"]
    assert isinstance(manifest, dict)
    return manifest


def _create_and_run(service: GenesisService, run_id: str, build: str | Path) -> dict[str, Any]:
    service.create_run(
        {
            "id": run_id,
            "build": str(build),
            "condition_id": CONDITION["id"],
            "condition": copy.deepcopy(CONDITION),
        }
    )
    result = service.execute_run(run_id, executor_overrides=_overrides(build))
    assert result["status"] == "completed", result.get("status")
    manifest = service.get_run(run_id)["manifest"]
    assert isinstance(manifest, dict)
    return manifest


def _labelled(record: dict[str, Any], label: Any) -> dict[str, Any]:
    return {**copy.deepcopy(record), LABEL: label}


def _dir_digest(path: str | Path) -> dict[str, str]:
    root = Path(path)
    return {
        str(item.relative_to(root)): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in sorted(root.rglob("*"))
        if item.is_file()
    }


def _build_row(service: GenesisService, build: str | Path) -> dict[str, Any]:
    build_hash = _build_manifest(build)["build_hash"]
    rows = [r for r in service.persistence.list_study_builds() if r["build_hash"] == build_hash]
    assert len(rows) == 1, rows
    return rows[0]


def _stored_manifest_bytes(service: GenesisService, run_id: str) -> bytes:
    manifest = service.get_run(run_id).get("manifest")
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def _replay_child(
    service: GenesisService, source: str, mode: ReplayMode, boundary: str | None = None
) -> dict[str, Any]:
    kwargs: dict[str, Any] = BRANCH if mode == ReplayMode.BRANCH else {}
    if mode == ReplayMode.FULL:
        replay = service.replay_run(source, mode=mode)
    else:
        preview = service.replay_preview(source, mode=mode, boundary=boundary, **kwargs)
        replay = service.replay_run(
            source, mode=mode, boundary=boundary, preview_token=preview["preview_token"], **kwargs
        )
    child = service.get_run(str(replay["run_id"]))
    assert child["status"] == "completed", child["status"]
    assert child.get("replay_of") == source
    return dict(child["manifest"])


# ---------------------------------------------------------------- criteria 1 and 11


def test_a_run_of_an_imported_build_states_its_record_and_true(
    service: GenesisService, tmp_path: Path
) -> None:
    """Criterion 1, and the regression of criterion 11: at the base the run's
    manifest has no ``package_provenance`` although its build manifest has one."""
    build = _imported_build(service, tmp_path)
    record = _build_manifest(build)[KEY]
    assert record["origin"] == "imported" and record["sessions"] == []
    assert isinstance(record["imported_at"], str)

    manifest = _create_and_run(service, "run", build)

    assert manifest.get(KEY) == {
        "origin": "imported",
        "imported_at": record["imported_at"],
        "sessions": [],
        LABEL: True,
    }
    assert {k: v for k, v in manifest[KEY].items() if k != LABEL} == record
    assert KEY not in manifest["execution"]
    assert KEY not in json.dumps(manifest["execution"])


# ---------------------------------------------------------------- criterion 2


def test_a_run_of_an_elicited_build_states_its_record_and_false(
    service: GenesisService,
) -> None:
    session_id = _start(service, "elicited-study")
    for _stage in STAGES:
        _approve_stage(service, session_id)
    assert service.get_specification("elicited-study")["status"] == "approved"
    build = service.compile_study(None, "builds/elicited", specification_id="elicited-study")[
        "path"
    ]
    record = _build_manifest(build)[KEY]
    assert record == {"origin": "elicitation", "sessions": [session_id]}

    manifest = _run(service, "run", build)

    assert manifest.get(KEY) == _labelled(record, False)


def test_a_run_of_an_unknown_origin_build_states_its_record_and_unknown(
    service: GenesisService, tmp_path: Path
) -> None:
    _import_and_approve(service, tmp_path)
    written = {"origin": "unknown", "sessions": ["s-1", "s-2"], "note": "kept as written"}
    _write_provenance(service, STUDY_ID, written)
    build = service.compile_study(None, "builds/unknown", specification_id=STUDY_ID)["path"]
    assert _build_manifest(build)[KEY] == written

    manifest = _create_and_run(service, "run", build)

    assert manifest.get(KEY) == _labelled(written, "unknown")


@pytest.mark.parametrize(
    ("origin", "claimed", "derived"),
    [
        ("imported", False, True),
        ("elicitation", True, False),
        ("unknown", True, "unknown"),
        ("something-else", False, "unknown"),
    ],
    ids=["imported-claims-false", "elicitation-claims-true", "unknown-claims-true", "other"],
)
def test_the_label_is_derived_from_origin_not_from_a_claimed_key(
    service: GenesisService, tmp_path: Path, origin: str, claimed: Any, derived: Any
) -> None:
    """The build manifest's record carries a disagreeing ``LABEL``, written into
    it with integrity recomputed; the run states the value derived from origin."""
    build = _imported_build(service, tmp_path)
    record = {"origin": origin, "sessions": ["s-1"], LABEL: claimed}
    _rewrite_build_record(build, record)

    manifest = _create_and_run(service, "run", build)

    assert manifest.get(KEY) == {"origin": origin, "sessions": ["s-1"], LABEL: derived}


# ---------------------------------------------------------------- criterion 3


def test_a_run_of_a_path_build_in_a_fresh_workspace_states_unknown(
    service: GenesisService, tmp_path: Path
) -> None:
    """(a)"""
    build = _path_build(service, tmp_path)
    assert KEY not in _build_manifest(build)

    manifest = _create_and_run(service, "run", build)

    assert manifest.get(KEY) == UNKNOWN_ONLY


def test_a_run_of_a_specification_without_a_record_states_unknown(
    service: GenesisService,
) -> None:
    """(b) A form-created specification has no ``provenance`` record."""
    service.create_specification(_study())
    assert "provenance" not in _metadata(service, STUDY_ID)
    service.approve_specification(STUDY_ID, 1, "researcher")
    build = service.compile_study(None, "builds/no-record", specification_id=STUDY_ID)["path"]
    assert KEY not in _build_manifest(build)

    manifest = _create_and_run(service, "run", build)

    assert manifest.get(KEY) == UNKNOWN_ONLY


@pytest.mark.parametrize("form", ["key-removed", "not-a-mapping"])
def test_a_run_of_a_build_without_a_mapping_record_states_unknown(
    service: GenesisService, tmp_path: Path, form: str
) -> None:
    """(c) A build compiled at the base form (the key removed, integrity
    recomputed), and a build manifest whose record is not a mapping."""
    build = _imported_build(service, tmp_path)
    if form == "key-removed":
        _rewrite_build_record(build, None, remove=True)
        assert KEY not in _build_manifest(build)
    else:
        _rewrite_build_record(build, "imported")

    manifest = _create_and_run(service, "run", build)

    assert manifest.get(KEY) == UNKNOWN_ONLY


def test_a_run_with_no_build_states_unknown(service: GenesisService) -> None:
    """(d) The one manifest builder, through ``_attach_run_manifest``."""
    created = service.create_run({"id": "no-build", "study_id": STUDY_ID})
    assert not created.get("build")

    attached = service._attach_run_manifest(service.get_run("no-build"))

    manifest = attached["manifest"]
    assert manifest.get("legacy_unverified") is True
    assert manifest.get(KEY) == UNKNOWN_ONLY
    assert service.get_run("no-build")["manifest"] == manifest


# ---------------------------------------------------------------- criterion 4


def test_a_run_states_the_frozen_build_record_not_the_specification_s(
    service: GenesisService, tmp_path: Path
) -> None:
    build = _imported_build(service, tmp_path)
    record = copy.deepcopy(_build_manifest(build)[KEY])

    # A stage approval adds a session to the specification's record.
    session_id = _start(service, STUDY_ID)
    _approve_stage(service, session_id)
    assert _metadata(service, STUDY_ID)["provenance"]["sessions"] == [session_id]
    # An into_existing re-import replaces it again.
    package = _package(service, tmp_path, "pkg-again")
    service.import_package(package, specification_id=STUDY_ID, into_existing=True)
    live = _metadata(service, STUDY_ID)["provenance"]
    assert live != record

    files_before = _dir_digest(build)
    row_before = _build_row(service, build)

    manifest = _create_and_run(service, "run", build)

    assert manifest.get(KEY) == _labelled(record, True)
    assert manifest[KEY] != _labelled(live, True)
    assert _dir_digest(build) == files_before
    assert _build_row(service, build) == row_before
    assert StudyCompiler.verify_build(build)


# ---------------------------------------------------------------- criterion 5


@pytest.mark.parametrize(
    ("mode", "boundary"),
    [(ReplayMode.FULL, None), (ReplayMode.PARTIAL, "phase:1"), (ReplayMode.BRANCH, "phase:1")],
    ids=["full", "partial", "branch"],
)
def test_a_replay_child_states_its_keyed_source_s_record(
    service: GenesisService, tmp_path: Path, mode: ReplayMode, boundary: str | None
) -> None:
    build = _imported_build(service, tmp_path)
    source = _create_and_run(service, "source", build)
    expected = _labelled(_build_manifest(build)[KEY], True)
    assert source.get(KEY) == expected
    source_bytes = _stored_manifest_bytes(service, "source")

    child = _replay_child(service, "source", mode, boundary)

    assert child.get(KEY) == source[KEY]
    assert _stored_manifest_bytes(service, "source") == source_bytes


# ---------------------------------------------------------------- criterion 6


@pytest.mark.parametrize(
    ("mode", "boundary"),
    [(ReplayMode.FULL, None), (ReplayMode.PARTIAL, "phase:1")],
    ids=["full", "partial"],
)
def test_a_legacy_source_s_child_states_its_build_s_value(
    service: GenesisService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: ReplayMode,
    boundary: str | None,
) -> None:
    """The source's manifest is frozen as code before this slice wrote it (the
    key removed while it is built), over a build without the key."""
    build = _path_build(service, tmp_path)
    assert KEY not in _build_manifest(build)
    real = service._build_run_manifest

    def at_the_base(run: dict[str, Any]) -> dict[str, Any]:
        manifest = dict(real(run))
        manifest.pop(KEY, None)
        return manifest

    with monkeypatch.context() as patch:
        patch.setattr(service, "_build_run_manifest", at_the_base)
        source = _create_and_run(service, "legacy", build)
    assert KEY not in source
    source_bytes = _stored_manifest_bytes(service, "legacy")

    child = _replay_child(service, "legacy", mode, boundary)

    assert child.get(KEY) == UNKNOWN_ONLY
    assert _stored_manifest_bytes(service, "legacy") == source_bytes
    assert KEY not in service.get_run("legacy")["manifest"]


# ---------------------------------------------------------------- criterion 7


def test_the_record_survives_a_bundle_round_trip_and_a_replay_of_the_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _open(tmp_path / "ws", monkeypatch)
    try:
        build = _imported_build(source, tmp_path)
        record = copy.deepcopy(_build_manifest(build)[KEY])
        exported = _create_and_run(source, "run", build)
        assert exported.get(KEY) == _labelled(record, True)
        source.export_run("run", "exports/bundle", mode=ExportMode.REPRODUCIBILITY)
        bundle = source.workspace / "exports" / "bundle"
    finally:
        source.close()

    workspace = tmp_path / "ws2"
    (workspace / "imports").mkdir(parents=True)
    shutil.copytree(bundle, workspace / "imports" / "bundle")
    receiver = GenesisService(workspace)
    try:
        assert receiver.import_run("imports/bundle", run_id="imp")["status"] == "imported"
        imported = receiver.get_run("imp")
        rebuilt = receiver.resolve_path(imported["build"])
        assert _build_manifest(rebuilt).get(KEY) == record
        assert StudyCompiler.verify_build(rebuilt)

        assert imported["manifest"].get(KEY) == exported[KEY]

        child = _replay_child(receiver, "imp", ReplayMode.FULL)
        assert child.get(KEY) == exported[KEY]
    finally:
        receiver.close()


# ---------------------------------------------------------------- criterion 8


def test_the_label_is_in_the_one_attached_manifest(
    service: GenesisService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = _imported_build(service, tmp_path)
    expected = _labelled(_build_manifest(build)[KEY], True)
    attached: list[dict[str, Any]] = []
    real = service.persistence.attach_run_manifest

    def spy(run_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
        attached.append(copy.deepcopy(manifest))
        return real(run_id, manifest)

    monkeypatch.setattr(service.persistence, "attach_run_manifest", spy)
    manifest = _create_and_run(service, "run", build)

    assert len(attached) == 1
    assert attached[0].get(KEY) == expected
    assert attached[0] == manifest


def test_a_failed_attachment_fails_the_run_and_a_new_run_gets_the_label(
    service: GenesisService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(a) An ordinary exception in ``attach_run_manifest`` during ``execute_run``."""
    build = _imported_build(service, tmp_path)
    expected = _labelled(_build_manifest(build)[KEY], True)
    service.create_run(
        {"id": "first", "build": build, "condition_id": "policy-strict", "condition": CONDITION}
    )

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected failure")

    with monkeypatch.context() as injected:
        injected.setattr(service.persistence, "attach_run_manifest", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            service.execute_run("first", executor_overrides=_overrides(build))

    failed = service.get_run("first")
    assert failed["status"] == "failed"
    assert failed.get("manifest") is None
    with pytest.raises(ValueError, match="RUN_TRANSITION"):
        service.execute_run("first", executor_overrides=_overrides(build))

    manifest = _create_and_run(service, "second", build)
    assert manifest.get(KEY) == expected


def test_a_run_resumed_after_a_crash_before_attachment_gets_the_label(
    service: GenesisService, tmp_path: Path
) -> None:
    """(b) A process that died between the transition to running and the
    attachment: the resume attaches the manifest, with the label."""
    build = _imported_build(service, tmp_path)
    expected = _labelled(_build_manifest(build)[KEY], True)
    created = service.create_run(
        {"id": "crashed", "build": build, "condition_id": "policy-strict", "condition": CONDITION}
    )
    service.persistence.transition_run("crashed", "running", created["version"])
    assert service.get_run("crashed").get("manifest") is None

    result = service.execute_run("crashed", executor_overrides=_overrides(build))

    assert result["status"] == "completed"
    assert service.get_run("crashed")["manifest"].get(KEY) == expected


# ---------------------------------------------------------------- criterion 9


def test_the_label_moves_no_run_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with_record = _open(tmp_path / "with-record", monkeypatch)
    by_path = _open(tmp_path / "by-path", monkeypatch)
    try:
        spec_build = _imported_build(with_record, tmp_path)
        path_build = _path_build(by_path, tmp_path)
        keyed = _create_and_run(with_record, "run", spec_build)
        plain = _create_and_run(by_path, "run", path_build)

        assert keyed.get(KEY) == _labelled(_build_manifest(spec_build)[KEY], True)
        assert plain.get(KEY) == UNKNOWN_ONLY
        assert keyed["execution"] == plain["execution"]
        assert keyed.get("executor_code") == plain.get("executor_code")
        assert keyed["scientific_config_digest"] == plain["scientific_config_digest"]
        assert keyed["seeds"] == plain["seeds"]
        assert keyed["randomness_inputs"] == plain["randomness_inputs"]
        for manifest in (keyed, plain):
            assert KEY not in manifest["execution"]
            assert LABEL not in json.dumps(manifest["execution"])
    finally:
        with_record.close()
        by_path.close()
