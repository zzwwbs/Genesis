"""An imported replay child keeps the replay lineage its bundle records.

Issue #205 (``replay-boundaries`` slice 5, ``imported-child-replay``, part 1):
``_import_run`` ignored the bundle's ``replay_lineage.json``, so an imported
replay child looked like a root and nothing in the receiving workspace named
the run that earned its attempt allowance. The import now stores the bundle's
lineage under ``manifest.origin.replay_lineage`` (without setting
``replay_of``), and a re-export writes it back into ``replay_lineage.json``.

The source runs are built as ``tests/test_partial_replay_attempt_grants.py``
builds them: ``RUN`` (``exhausted-run``) over two rounds, phase 0 paused after
two ``BAD`` replies and resumed with ``GOOD``. The scripted provider behind a
faked ``providers._OPENER.open`` makes no real call. The entry points are
``GenesisService.export_run`` (reproducibility mode), ``import_run``,
``get_run``, ``list_runs``, ``replay_run``, ``trace_run``,
``persistence.latest_state`` and ``genesis.cli.main`` (``import-run``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from genesis.evidence import ExportMode
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.test_exhausted_actor_pauses import RUN, _opener, _Script
from tests.test_partial_replay_attempt_grants import (
    PAUSED_ONCE,
    _attempts,
    _final_state_digest,
    _replay,
    _rounds_paused_in_round_1,
    _rounds_service,
)

LINEAGE_FILE = "replay_lineage.json"


# -- helpers --------------------------------------------------------------------


def _paused_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[GenesisService, _Script]:
    """The paused source ``RUN``, completed after a resume, in the first workspace."""
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws")
    _rounds_paused_in_round_1(service, script)
    return service, script


def _export(service: GenesisService, run_id: str, name: str) -> Path:
    """A reproducibility bundle of ``run_id`` under the workspace's ``exports/``."""
    service.export_run(run_id, f"exports/{name}", mode=ExportMode.REPRODUCIBILITY)
    bundle = service.workspace / "exports" / name
    assert (bundle / LINEAGE_FILE).is_file()
    return bundle


def _copy_in(bundle: Path, workspace: Path, name: str) -> str:
    """Copy a bundle into ``workspace/imports/<name>``; the workspace-relative path."""
    (workspace / "imports").mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle, workspace / "imports" / name)
    return f"imports/{name}"


def _import(bundle: Path, workspace: Path, run_id: str, name: str = "bundle") -> GenesisService:
    """Import ``bundle`` into ``workspace`` as ``run_id``; the receiving service."""
    relative = _copy_in(bundle, workspace, name)
    receiver = GenesisService(workspace)
    result = receiver.import_run(relative, run_id=run_id)
    assert result["status"] == "imported"
    return receiver


def _bundle_lineage(bundle: Path) -> Any:
    return json.loads((bundle / LINEAGE_FILE).read_text())


def _origin(service: GenesisService, run_id: str) -> dict[str, Any]:
    manifest = service.get_run(run_id).get("manifest") or {}
    return dict(manifest.get("origin") or {})


def _replay_child(
    service: GenesisService, source: str, mode: ReplayMode, boundary: str | None
) -> str:
    replay = _replay(service, source, mode, boundary)  # type: ignore[arg-type]
    child = str(replay["run_id"])
    assert service.get_run(child)["status"] == "completed"
    return child


def _assert_not_a_local_child(service: GenesisService, run_id: str) -> None:
    """An imported run is not linked to any local run as a replay child."""
    run = service.get_run(run_id)
    assert not run.get("replay_of"), run.get("replay_of")
    assert not run.get("replay_mode"), run.get("replay_mode")
    assert all(not row.get("replay_of") for row in service.list_runs())


def _redigest(bundle: Path, member: str, content: str) -> None:
    """Rewrite one bundle member and its digest/size so the integrity checks pass."""
    path = bundle / member
    path.write_text(content)
    data = path.read_bytes()
    manifest_path = bundle / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    found = False
    for entry in manifest["members"]:
        if entry["path"] == member:
            entry["digest"] = hashlib.sha256(data).hexdigest()
            entry["size"] = len(data)
            found = True
    assert found, f"{member} is not a listed bundle member"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


# -- criterion 1: the import keeps a full child's lineage -----------------------


def test_importing_a_full_replay_child_keeps_its_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _script = _paused_source(tmp_path, monkeypatch)
    try:
        child = _replay_child(source, RUN, ReplayMode.FULL, None)
        bundle = _export(source, child, "child")
    finally:
        source.close()
    lineage = _bundle_lineage(bundle)
    assert lineage["source_run_id"] == RUN
    assert lineage["root_source_run_id"] == RUN
    assert lineage["mode"] == "full"
    assert "boundary" in lineage

    receiver = _import(bundle, tmp_path / "ws2", "imp-child")
    try:
        origin = _origin(receiver, "imp-child")
        assert origin.get("source_run_id") == child
        assert origin.get("replay_lineage") == lineage
        _assert_not_a_local_child(receiver, "imp-child")
    finally:
        receiver.close()


# -- criterion 2: the CLI, and a partial child ----------------------------------


def test_import_run_on_the_cli_keeps_a_full_childs_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from genesis.cli import main

    source, _script = _paused_source(tmp_path, monkeypatch)
    try:
        child = _replay_child(source, RUN, ReplayMode.FULL, None)
        bundle = _export(source, child, "child")
    finally:
        source.close()
    lineage = _bundle_lineage(bundle)
    assert lineage["mode"] == "full"

    workspace = tmp_path / "ws2"
    GenesisService(workspace).close()
    relative = _copy_in(bundle, workspace, "child")
    capsys.readouterr()
    main(["import-run", str(workspace), "--bundle", relative, "--run-id", "imp-child"])
    assert json.loads(capsys.readouterr().out)["status"] == "imported"

    receiver = GenesisService(workspace)
    try:
        assert _origin(receiver, "imp-child").get("replay_lineage") == lineage
        _assert_not_a_local_child(receiver, "imp-child")
    finally:
        receiver.close()


def test_importing_a_partial_replay_child_keeps_its_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _script = _paused_source(tmp_path, monkeypatch)
    try:
        child = _replay_child(source, RUN, ReplayMode.PARTIAL, "phase:1")
        bundle = _export(source, child, "partial")
    finally:
        source.close()
    lineage = _bundle_lineage(bundle)
    assert lineage["source_run_id"] == RUN
    assert lineage["root_source_run_id"] == RUN
    assert lineage["mode"] == "partial"
    assert lineage["boundary"] == "phase:1"

    receiver = _import(bundle, tmp_path / "ws2", "imp-partial")
    try:
        assert _origin(receiver, "imp-partial").get("replay_lineage") == lineage
        _assert_not_a_local_child(receiver, "imp-partial")
    finally:
        receiver.close()


# -- criterion 3: a run that is not a replay child; a malformed lineage ---------


def test_importing_a_run_that_is_not_a_replay_child_stores_no_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _script = _paused_source(tmp_path, monkeypatch)
    try:
        bundle = _export(source, RUN, "root")
    finally:
        source.close()
    assert _bundle_lineage(bundle) == {}

    receiver = _import(bundle, tmp_path / "ws2", "imp-root")
    try:
        assert _origin(receiver, "imp-root") == {"source_run_id": RUN}
        _assert_not_a_local_child(receiver, "imp-root")
    finally:
        receiver.close()


def test_an_empty_lineage_file_drops_a_lineage_the_run_manifest_carries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bundle file is the one source: ``{}`` leaves no ``replay_lineage``."""
    source, _script = _paused_source(tmp_path, monkeypatch)
    try:
        bundle = _export(source, RUN, "root")
    finally:
        source.close()
    assert _bundle_lineage(bundle) == {}
    run_manifest = json.loads((bundle / "run_manifest.json").read_text())
    run_manifest.setdefault("origin", {})["replay_lineage"] = {
        "source_run_id": "elsewhere",
        "root_source_run_id": "elsewhere",
        "mode": "full",
        "boundary": "full",
    }
    _redigest(bundle, "run_manifest.json", json.dumps(run_manifest, indent=2, sort_keys=True))

    receiver = _import(bundle, tmp_path / "ws2", "imp-root")
    try:
        assert "replay_lineage" not in _origin(receiver, "imp-root")
        _assert_not_a_local_child(receiver, "imp-root")
    finally:
        receiver.close()


@pytest.mark.parametrize(
    "content",
    ['["exhausted-run"]', '"exhausted-run"', "null", "3"],
    ids=["list", "string", "null", "number"],
)
def test_a_lineage_file_that_is_not_an_object_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    source, _script = _paused_source(tmp_path, monkeypatch)
    try:
        child = _replay_child(source, RUN, ReplayMode.FULL, None)
        bundle = _export(source, child, "child")
    finally:
        source.close()
    _redigest(bundle, LINEAGE_FILE, content + "\n")

    workspace = tmp_path / "ws2"
    relative = _copy_in(bundle, workspace, "child")
    receiver = GenesisService(workspace)
    try:
        with pytest.raises(ValueError) as refused:
            receiver.import_run(relative, run_id="imp-child")
        assert str(refused.value).startswith("IMPORT_RUN"), str(refused.value)
        assert receiver.list_runs() == []
        with pytest.raises(KeyError):
            receiver.get_run("imp-child")
    finally:
        receiver.close()


# -- criterion 4: a re-export writes the lineage back ---------------------------


def test_a_reexport_writes_the_lineage_back_and_a_third_import_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _script = _paused_source(tmp_path, monkeypatch)
    try:
        child = _replay_child(source, RUN, ReplayMode.FULL, None)
        bundle = _export(source, child, "child")
    finally:
        source.close()
    lineage = _bundle_lineage(bundle)
    assert lineage["source_run_id"] == RUN

    second = _import(bundle, tmp_path / "ws2", "imp-child")
    try:
        again = _export(second, "imp-child", "again")
    finally:
        second.close()
    assert _bundle_lineage(again) == lineage

    third = _import(again, tmp_path / "ws3", "imp-again")
    try:
        assert _origin(third, "imp-again").get("replay_lineage") == lineage
        _assert_not_a_local_child(third, "imp-again")
    finally:
        third.close()


# -- criterion 5 (pin): a full replay of the imported paused source -------------


def test_a_full_replay_of_the_imported_paused_source_completes_without_a_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, script = _paused_source(tmp_path, monkeypatch)
    try:
        digest = _final_state_digest(source, RUN)
        bundle = _export(source, RUN, "root")
    finally:
        source.close()

    receiver = _import(bundle, tmp_path / "ws2", "imp-root")
    try:
        assert receiver.persistence.latest_state("imp-root") is None
        script.prompts.clear()
        child = _replay_child(receiver, "imp-root", ReplayMode.FULL, None)
        assert script.prompts == [], "a full replay of an imported run must not call the provider"
        assert _attempts(receiver, child, phase=0) == PAUSED_ONCE
        assert _attempts(receiver, child, phase=1) == [(1, "process_completed")]
        assert _final_state_digest(receiver, child) == digest
    finally:
        receiver.close()
