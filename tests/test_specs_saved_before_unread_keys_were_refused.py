"""A specification the service saved earlier must keep working.

The service used to dump model defaults into every stored protocol and theory:
``phases: []``, ``model_freezing: true`` and a delay's ``rounds: 0``. The
researcher never wrote them, and they declare nothing, so refusing them would
stop every existing workspace from approving or compiling its specifications.
Any other value there is a declaration, and is still refused.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.service import GenesisService
from tests.test_dataset_export import STUDY


def _stored(service: GenesisService, monkeypatch: pytest.MonkeyPatch, **protocol: Any) -> Path:
    """A draft whose files hold what an old version left behind, plus ``protocol``.

    The old defaults are added inside the service's own writer, before the draft
    is hashed and recorded, as an old version would have left them.
    """
    write = service._write_specification_files

    def write_with_old_defaults(directory: Path, payload: dict[str, Any]) -> None:
        write(directory, payload)
        for name, extra in (
            ("protocol", {"phases": [], "model_freezing": True, **protocol}),
            ("theory", {"delays": [{"process": "tick", "rounds": 0}]}),
        ):
            path = directory / f"{name}.yaml"
            document = yaml.safe_load(path.read_text())
            path.write_text(yaml.safe_dump({**document, **extra}, sort_keys=False))

    monkeypatch.setattr(service, "_write_specification_files", write_with_old_defaults)
    service.create_specification(STUDY)
    return service._specification_dir("tables")


def test_a_legacy_draft_is_approved_and_compiles_with_its_approval_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _stored(service, monkeypatch)
        before = (directory / "protocol.yaml").read_text()
        approved = service.approve_specification("tables", 1, "researcher")
        assert approved["status"] == "approved"
        service.compile_study(None, "builds/t", specification_id="tables")
        assert (directory / "protocol.yaml").read_text() == before
    finally:
        service.close()


def test_the_same_files_from_a_source_directory_are_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = GenesisService(tmp_path / "ws")
    try:
        directory = _stored(service, monkeypatch)
        source = tmp_path / "source"
        shutil.copytree(directory, source)
        # The service's own record is what marks a directory as one it stored.
        (source / "metadata.json").unlink()
    finally:
        service.close()
    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(source).compile(tmp_path / "build")
    codes = {issue.code for issue in raised.value.issues}
    assert {"PROTOCOL_KEY_UNREAD", "THEORY_DELAY_ROUNDS_UNREAD"} <= codes


@pytest.mark.parametrize(
    "declared",
    [{"model_freezing": False}, {"phases": [{"id": "warm-up", "start": 0, "end": 1}]}],
    ids=["model-freezing-false", "phases"],
)
def test_a_stored_value_that_declares_something_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: dict[str, Any]
) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _stored(service, monkeypatch, **declared)
        with pytest.raises(ValidationIssue) as raised:
            StudyCompiler(directory, stored=True).compile(tmp_path / "build")
        assert "PROTOCOL_KEY_UNREAD" in {issue.code for issue in raised.value.issues}
        with pytest.raises(ValueError, match="SPECIFICATION_INVALID"):
            service.approve_specification("tables", 1, "researcher")
    finally:
        service.close()


def test_a_stored_nonzero_delay_rounds_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _stored(service, monkeypatch)
        path = directory / "theory.yaml"
        document = yaml.safe_load(path.read_text())
        document["delays"][0]["rounds"] = 2
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        with pytest.raises(ValidationIssue) as raised:
            StudyCompiler(directory, stored=True).compile(tmp_path / "build")
        assert "THEORY_DELAY_ROUNDS_UNREAD" in {issue.code for issue in raised.value.issues}
    finally:
        service.close()


def test_a_form_payload_with_the_old_defaults_is_accepted(tmp_path: Path) -> None:
    protocol = {"time_model": {"type": "rounds", "end": 2}, "phases": [], "model_freezing": True}
    canonical = GenesisService._canonical_specification({**STUDY, "protocol": protocol})
    assert not {"phases", "model_freezing"} & set(canonical["protocol"])
    with pytest.raises(ValueError, match="INVALID_FIELD"):
        GenesisService._canonical_specification(
            {**STUDY, "protocol": {**protocol, "model_freezing": False}}
        )


@pytest.mark.parametrize("status", ["running", "paused", "created", "garbage", 7])
def test_an_import_whose_status_is_not_final_is_refused_before_anything_is_written(
    tmp_path: Path, status: Any
) -> None:
    import json

    from tests.test_run_interruption import _service

    source = _service(tmp_path / "source", end=3)
    target = GenesisService(tmp_path / "target")
    try:
        source.execute_run("run", executor_overrides={"tick": lambda _inv: {}})
        source.export_run("run", "exports/bundle")
        bundle = target.workspace / "imports/bundle"
        shutil.copytree(source.workspace / "exports/bundle", bundle)
        manifest = json.loads((bundle / "run_manifest.json").read_text())
        manifest["status"] = status
        (bundle / "run_manifest.json").write_text(json.dumps(manifest))
        _refresh_digests(bundle)
        with pytest.raises(ValueError, match="IMPORT_RUN"):
            target.import_run("imports/bundle", run_id="imported")
        with pytest.raises(KeyError):
            target.persistence.get_run("imported")
    finally:
        source.close()
        target.close()


def _refresh_digests(bundle: Path) -> None:
    """Re-record run_manifest.json's digest and size so only its status is in question."""
    import hashlib
    import json

    manifest_path = bundle / "bundle_manifest.json"
    document = json.loads(manifest_path.read_text())
    content = (bundle / "run_manifest.json").read_bytes()
    for member in document["members"]:
        if member["path"] == "run_manifest.json":
            member["digest"] = hashlib.sha256(content).hexdigest()
            member["size"] = len(content)
    manifest_path.write_text(json.dumps(document))
