"""Importing a reproducibility bundle restores its carried outside code (Issue #349).

Slice ``bundle-outside-code-replayed``, the first of three parts, of milestone
``one-package-one-record``; design note rule T11, decision d113.

``import_run`` restores each verified ``code/outside/<process-id>/`` copy of a
reproducibility bundle into the restored build under
``outside_code/<process-id>/``, and writes ``outside_code.json``: an object keyed
by process id whose entries hold ``reference``, ``source_sha256`` and the sorted
build-relative ``paths`` written. The regenerated ``integrity_manifest.json``
lists the record and none of the copies, and ``StudyCompiler.verify_build``
accepts it. Issue #351 makes a replay of the imported run load that copy; its
tests are in ``tests/test_restored_outside_code_loaded.py``.

At 75734d7 the restored build has no ``outside_code/`` and no
``outside_code.json``, and its integrity manifest does not list the record; the
tests of criteria 1-5 and 9 fail there on that behaviour. The tests of criteria
6-8 pin compatibility and pass there.

The entry points are the ones the Issue names: ``export_run`` with
``ExportMode.REPRODUCIBILITY``, ``import_run``, ``replay_run`` with
``ReplayMode.FULL``, ``StudyCompiler.verify_build`` and the restored build's
files. The outside code and bundles come from the helpers of
``tests/test_bundle_carries_study_code.py``. No provider is called: every case
refuses a network connection.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.compiler import StudyCompiler
from genesis.evidence import ExportMode
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests import bundle_code_executors as sentinel
from tests import conformance_executors as log
from tests.test_bundle_carries_study_code import (
    SOURCE,
    Outside,
    _completed,
    _dotted,
    _export,
    _forget_modules,
    _module,
    _outside_build,
    _outside_package,
    _outside_run,
    _place,
    _refuse_network,
    _remove,
    _reseal,
    _service,
    _write_manifest,
)
from tests.test_declared_functions_conform import _build, _repeatable_package

ROOT = Path(__file__).resolve().parents[1]
RECORD = "outside_code.json"


# -- fixtures -----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    before = set(sys.modules)
    log.reset()
    sentinel.reset()
    yield
    log.reset()
    sentinel.reset()
    _forget_modules(before)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    tried: list[str] = []
    monkeypatch.setattr(providers._OPENER, "open", _refuse_network(tried))
    yield
    assert tried == [], "a provider network connection was attempted"


# -- helpers ------------------------------------------------------------------------


def _receiver(tmp_path: Path) -> GenesisService:
    return GenesisService(tmp_path / "receiver")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bundle_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> tuple[Path, Outside, str, dict[str, Any]]:
    """A source run of outside code of ``kind``, exported; the code then removed."""
    source = _service(tmp_path, "src-ws")
    maker = {"module": _module, "package": _outside_package, "dotted": _dotted}[kind]
    code = maker(tmp_path, monkeypatch)
    process_id = "pkgproc" if kind == "package" else "outside"
    executor_code = _outside_run(source, code, process_id=process_id)
    bundle = _export(source, mode=ExportMode.REPRODUCIBILITY)
    _remove(code)
    return bundle, code, process_id, executor_code


def _import(tmp_path: Path, bundle: Path, name: str = "bundle") -> tuple[GenesisService, Path]:
    """Import a copy of ``bundle`` into the receiving workspace; return its restored build."""
    receiver = _receiver(tmp_path)
    receiver.import_run(_place(receiver, bundle, name))
    build = str(receiver.get_run(SOURCE)["build"])
    assert build, "the import restored no build"
    return receiver, receiver.workspace / build


def _integrity(build: Path) -> dict[str, str]:
    return dict(json.loads((build / "integrity_manifest.json").read_text()))


def _restored_files(build: Path) -> list[str]:
    root = build / "outside_code"
    assert root.is_dir(), f"the restored build has no outside_code/: {sorted(_names(build))}"
    return sorted(p.relative_to(build).as_posix() for p in root.rglob("*") if p.is_file())


def _names(build: Path) -> list[str]:
    return [p.name for p in build.iterdir()]


def _record(build: Path) -> dict[str, Any]:
    path = build / RECORD
    assert path.is_file(), f"the restored build has no {RECORD}: {sorted(_names(build))}"
    return dict(json.loads(path.read_text()))


def _outside_code_dirs(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("outside_code") if p.is_dir())


# -- criterion 1: a module copy is restored and recorded ------------------------------


def test_a_module_copy_is_restored_recorded_and_its_record_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")

    _receiver_service, build = _import(tmp_path, bundle)

    restored = f"outside_code/outside/{code.name}.py"
    assert _restored_files(build) == [restored]
    member = bundle / "code" / "outside" / "outside" / f"{code.name}.py"
    assert (build / restored).read_bytes() == member.read_bytes()
    assert _record(build) == {
        "outside": {
            "reference": code.reference,
            "source_sha256": executor_code["outside"]["source_sha256"],
            "paths": [restored],
        }
    }
    integrity = _integrity(build)
    assert RECORD in integrity, sorted(integrity)
    assert integrity[RECORD] == _sha(build / RECORD)
    assert not [name for name in integrity if name.startswith("outside_code/")], sorted(integrity)
    assert StudyCompiler.verify_build(build) is True
    assert (build / "build_manifest.json").read_bytes() == (
        bundle / "build_manifest.json"
    ).read_bytes()


# -- criterion 2: package and dotted copies keep their layout -------------------------


@pytest.mark.parametrize("kind", ["package", "dotted"])
def test_a_package_or_dotted_copy_is_restored_at_its_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, code, process_id, executor_code = _bundle_of(tmp_path, monkeypatch, kind)

    _receiver_service, build = _import(tmp_path, bundle)

    tails = ("__init__.py", "impl.py", "inner/deep.py") if kind == "package" else ("sub.py",)
    expected = sorted(f"outside_code/{process_id}/{code.name}/{tail}" for tail in tails)
    assert _restored_files(build) == expected
    for relative in expected:
        under = relative.removeprefix("outside_code/")
        assert (build / relative).read_bytes() == (
            bundle / "code" / "outside" / under
        ).read_bytes(), relative
    assert _record(build) == {
        process_id: {
            "reference": code.reference,
            "source_sha256": executor_code[process_id]["source_sha256"],
            "paths": expected,
        }
    }
    assert StudyCompiler.verify_build(build) is True


# -- criterion 3: nothing is restored for what was not carried ------------------------


def test_a_package_only_bundle_restores_no_outside_code(tmp_path: Path) -> None:
    source = _service(tmp_path, "src-ws")
    processes, entries = _repeatable_package()
    _completed(source, _build(source, processes, entries))
    bundle = _export(source, mode=ExportMode.REPRODUCIBILITY)

    _receiver_service, build = _import(tmp_path, bundle)

    assert not (build / "outside_code").exists()
    assert not (build / RECORD).exists()
    assert RECORD not in _integrity(build)


def test_a_not_located_bundle_restores_no_outside_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _service(tmp_path, "src-ws")
    code = _module(tmp_path, monkeypatch)
    _outside_run(source, code)
    _remove(code)
    bundle = _export(source, mode=ExportMode.REPRODUCIBILITY)

    _receiver_service, build = _import(tmp_path, bundle)

    assert not (build / "outside_code").exists()
    assert not (build / RECORD).exists()
    assert RECORD not in _integrity(build)


def test_only_the_carried_process_of_a_mixed_bundle_is_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _service(tmp_path, "src-ws")
    kept = _module(tmp_path, monkeypatch, label="kept")
    gone = _module(tmp_path, monkeypatch, label="gone")
    build_id = _outside_build(
        source,
        [("outside", kept.reference, "marks"), ("second", f"{gone.name}:second", "ticks")],
    )
    executor_code = _completed(source, build_id)
    _remove(gone)
    bundle = _export(source, mode=ExportMode.REPRODUCIBILITY)
    _remove(kept)

    _receiver_service, build = _import(tmp_path, bundle)

    restored = f"outside_code/outside/{kept.name}.py"
    assert _restored_files(build) == [restored]
    assert _record(build) == {
        "outside": {
            "reference": kept.reference,
            "source_sha256": executor_code["outside"]["source_sha256"],
            "paths": [restored],
        }
    }
    assert not (build / "outside_code" / "second").exists()


# -- criterion 4: the record is integrity-protected -----------------------------------


def _delete_record(build: Path) -> None:
    (build / RECORD).unlink()


def _drop_entry(build: Path) -> None:
    record = json.loads((build / RECORD).read_text())
    record.pop("outside")
    (build / RECORD).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


TAMPERS = {"record-deleted": _delete_record, "entry-removed": _drop_entry}


@pytest.mark.parametrize("case", list(TAMPERS), ids=list(TAMPERS))
def test_a_tampered_record_is_refused_as_build_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    bundle, _code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, build = _import(tmp_path, bundle)
    assert "outside" in _record(build)
    assert StudyCompiler.verify_build(build) is True

    TAMPERS[case](build)

    with pytest.raises(ValueError) as verified:
        StudyCompiler.verify_build(build)
    assert str(verified.value).startswith("BUILD_INTEGRITY"), str(verified.value)
    with pytest.raises(ValueError) as replayed:
        receiver.replay_run(SOURCE, mode=ReplayMode.FULL)
    assert str(replayed.value).startswith("BUILD_INTEGRITY"), str(replayed.value)


# -- criterion 5: nothing is imported or executed by the restore ----------------------


@pytest.mark.parametrize("kind", ["module", "package"])
def test_the_restore_imports_and_executes_no_study_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, code, process_id, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    sentinel.reset()
    before = set(sys.modules)
    real_import_module = importlib.import_module
    refused: list[str] = []

    def guarded(name: str, package: str | None = None) -> Any:
        if name == code.name or name.startswith((f"{code.name}.", "genesis_outside_")):
            refused.append(name)
            raise AssertionError(f"the import imported {name}")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", guarded)

    _receiver_service, build = _import(tmp_path, bundle)

    assert _restored_files(build), "the copy was not restored"
    assert process_id in _record(build)
    assert refused == []
    assert sentinel.EXECUTED == []
    new = {
        key
        for key in set(sys.modules) - before
        if key == code.name or key.startswith((f"{code.name}.", "genesis_outside_"))
    }
    assert new == set(), new


# -- criterion 6: a refused import leaves nothing (pin) -------------------------------


def _package_file_removed(bundle: Path, code: Outside) -> None:
    target = bundle / "code" / "outside" / "pkgproc" / code.name / "inner" / "deep.py"
    assert target.is_file()
    target.unlink()


def _closure_asset_removed(bundle: Path, _code: Outside) -> None:
    # A non-code closure member, so part one's executor-code check passes and
    # the refusal comes from the build reconstruction.
    target = bundle / "package" / "theory.yaml"
    assert target.is_file()
    target.unlink()


REFUSALS = {
    "code-mismatch": ("package", _package_file_removed, "IMPORT_CODE_MISMATCH"),
    "closure-asset-removed": ("module", _closure_asset_removed, "IMPORT_BUILD"),
}


@pytest.mark.parametrize("case", list(REFUSALS), ids=list(REFUSALS))
def test_a_refused_import_leaves_no_build_copy_run_or_registry_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    kind, mutate, code_prefix = REFUSALS[case]
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver = _receiver(tmp_path)
    tampered = _place(receiver, bundle, "tampered")
    untouched = _place(receiver, bundle, "untouched")
    mutate(tampered, code)
    _reseal(tampered)
    builds = receiver.workspace / "builds"
    builds_before = sorted(p.name for p in builds.iterdir()) if builds.is_dir() else []
    rows_before = receiver.list_builds()

    with pytest.raises(ValueError) as refused:
        receiver.import_run(tampered)

    assert str(refused.value).startswith(f"{code_prefix}:"), str(refused.value)
    builds_after = sorted(p.name for p in builds.iterdir()) if builds.is_dir() else []
    assert builds_after == builds_before
    assert _outside_code_dirs(receiver.workspace) == []
    assert SOURCE not in {str(run["id"]) for run in receiver.list_runs()}
    assert receiver.list_builds() == rows_before

    receiver.import_run(untouched)

    assert SOURCE in {str(run["id"]) for run in receiver.list_runs()}


# -- criterion 7: readers of outside code are unchanged (pin) -------------------------


def test_a_replay_of_the_imported_run_loads_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #351 (restored-outside-code-loaded) reverses this part's pin: the
    # replay now loads the restored copy, never the plain name from sys.path.
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, _build_dir = _import(tmp_path, bundle)
    assert code.name not in sys.modules

    replay = receiver.replay_run(SOURCE, mode=ReplayMode.FULL)

    assert receiver.get_run(str(replay["run_id"]))["status"] == "completed"
    assert f"{code.name}:outside" in sentinel.EXECUTED, sentinel.EXECUTED
    assert code.name not in sys.modules
    for key in [k for k in sys.modules if k.startswith("genesis_outside_")]:
        sys.modules.pop(key, None)


# -- criterion 8: compiled builds and older bundles (pin) ------------------------------


# The compiled build of ``_outside_build`` with ``FIXED_REFERENCE`` at 75734d7.
FIXED_REFERENCE = "bcsr_fixed_mod:outside"
COMPILED_BUILD_HASH = "343e03b7507a52e36f225b2cec43fddc1817d76c4c9094976bee09a6d5aecffb"
COMPILED_INTEGRITY_SHA256 = "06c78e6cf11c496512913484e0a62ed3855af5ceddbf80691d494f1b3f9f594d"


def test_a_compiled_build_with_outside_code_is_as_before(tmp_path: Path) -> None:
    service = _service(tmp_path)
    build_dir = Path(_outside_build(service, [("outside", FIXED_REFERENCE, "marks")]))

    assert not (build_dir / RECORD).exists()
    integrity = _integrity(build_dir)
    assert RECORD not in integrity
    (row,) = service.list_builds()
    assert row["build_hash"] == COMPILED_BUILD_HASH
    assert _sha(build_dir / "integrity_manifest.json") == COMPILED_INTEGRITY_SHA256


def test_a_bundle_without_the_executor_code_record_restores_no_outside_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, _code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    older = tmp_path / "older"
    shutil.copytree(bundle, older)
    manifest = json.loads((older / "bundle_manifest.json").read_text())
    manifest.pop("executor_code")
    _write_manifest(older, manifest)
    _reseal(older)

    receiver, build = _import(tmp_path, older)

    assert receiver.get_run(SOURCE)["manifest"]["executor_code"] == executor_code
    assert not (build / RECORD).exists()
    assert RECORD not in _integrity(build)


# -- criterion 9: the architecture page -----------------------------------------------


def _import_bullet() -> str:
    pages = ROOT / "docs"
    if not pages.is_dir():
        pytest.skip("docs/ is not in this checkout")
    text = (pages / "GENESIS_Architecture.md").read_text()
    matches = re.findall(r"^- \*\*Import:\*\*.*$", text, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one **Import:** bullet, found {len(matches)}"
    return str(matches[0])


def _sentences(bullet: str) -> list[str]:
    # A period followed by whitespace ends a sentence; ``outside_code.json`` does not.
    return re.split(r"\.\s+", bullet)


def test_the_import_bullet_states_where_outside_copies_are_restored() -> None:
    bullet = _import_bullet()

    assert "outside_code/<process-id>/" in bullet, bullet
    assert RECORD in bullet, bullet


def test_the_import_bullet_states_the_integrity_manifest_lists_the_record_not_the_copies() -> None:
    sentences = _sentences(_import_bullet())

    protecting = [
        s
        for s in sentences
        if "integrity" in s and RECORD in s and re.search(r"\bnot\b", s) and "cop" in s
    ]
    assert protecting, "no sentence says the integrity manifest lists the record, not the copies"


def test_the_import_bullet_no_longer_states_a_replay_does_not_yet_load_the_copy() -> None:
    # Issue #351 replaces the sentence; tests/test_restored_outside_code_loaded.py
    # pins what the bullet now states.
    sentences = _sentences(_import_bullet())

    stating = [
        s
        for s in sentences
        if "replay" in s
        and "outside" in s
        and "cop" in s
        and re.search(r"\bnot yet\b|\bstill reads\b", s)
    ]
    assert stating == [], stating
