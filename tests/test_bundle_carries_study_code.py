"""A reproducibility bundle carries the run's study code or names it missing (Issue #347).

Slice ``bundle-carries-study-code``, part 1, of milestone
``one-package-one-record``; design note rule T11, decision d113.

A reproducibility export states, in ``bundle_manifest.json``'s ``executor_code``
record, whether the bundle carries each entry of the run's ``executor_code``.
Package code is carried through the closure; outside code is copied under
``code/outside/<process-id>/`` only when the copy's digest equals the run's
recorded ``source_sha256``; code that is not carried is named in ``omissions``
and in the ``reexecute`` capability's ``missing`` list. ``import_run`` refuses
a bundle whose carried copy or record does not match the run with
``IMPORT_CODE_MISMATCH``.

Part one let a carried outside entry withhold ``reexecute`` with a bare
``executor_code`` token, because no recipient could yet load the copy. Issue
#353 (``restored-outside-code-reexported``) reverses that: carried outside code
counts as carried, only a ``missing`` entry withholds ``reexecute`` (as
``executor_code:<process-id>``), and the bare token no longer appears in a
reproducibility bundle. Criteria 5 and 9 below state that behaviour.

At b87c0cb the bundle manifest has no ``executor_code`` key, no
``code/outside/`` member exists, ``reexecute`` lists the bare token
``executor_code`` for package-only code, ``omissions`` names no study code, an
import accepts a mismatching copy, and the pages say nothing of the record. The
tests of criteria 1-9, 14 and 16 fail there on that behaviour. The tests of
criteria 10-13 and 15 pin compatibility and may pass there.

The entry points are the ones the Issue names: ``compile_study``,
``create_run``, ``execute_run``, ``get_run``, ``export_run`` with
``ExportMode.REPRODUCIBILITY`` (and ``EXPLORATION``), ``import_run``,
``verify_bundle_manifest``, the stored run record through the persistence layer,
and the published bundle's files. The packages reuse the helpers of
``tests/test_declared_functions_conform.py`` and
``tests/test_undeclared_effects_refused.py``. Each outside module is written
under ``tmp_path`` with a module name unique to the test, put on ``sys.path``
with ``syspath_prepend`` and dropped from ``sys.modules`` afterwards. No
provider is called: every case refuses a network connection.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis import providers
from genesis.evidence import ExportMode, verify_bundle_manifest
from genesis.service import GenesisService
from tests import bundle_code_executors as sentinel
from tests import conformance_executors as log
from tests.test_declared_functions_conform import (
    _build,
    _declared,
    _repeatable_package,
    _run,
)
from tests.test_undeclared_effects_refused import _entry

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "code-source"
PREFIX = "bcsc_"
EXISTING_OMISSIONS = [
    "raw cumulative state snapshots",
    "provider response bodies when retention purges them",
]
MISSING_REASONS = ("not_recorded", "not_located", "digest_differs", "unsafe_path")


# -- fixtures -----------------------------------------------------------------------


def _forget_modules(before: set[str]) -> None:
    for name in set(sys.modules) - before:
        if name.startswith((PREFIX, "genesis_package_")) or name == "rules":
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    before = set(sys.modules)
    log.reset()
    sentinel.reset()
    yield
    log.reset()
    sentinel.reset()
    _forget_modules(before)


def _refuse_network(tried: list[str]) -> Callable[..., Any]:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        tried.append("open")
        raise AssertionError("a provider network connection was opened")

    return refuse


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    tried: list[str] = []
    monkeypatch.setattr(providers._OPENER, "open", _refuse_network(tried))
    yield
    assert tried == [], "a provider network connection was attempted"


# -- outside code -------------------------------------------------------------------


MODULE_SOURCE = """\
from tests import bundle_code_executors as _sentinel

_sentinel.EXECUTED.append("{name}:top")


def outside(invocation):
    _sentinel.EXECUTED.append("{name}:outside")
    return {{"marks": 1}}


def second(invocation):
    _sentinel.EXECUTED.append("{name}:second")
    return {{"ticks": 1}}
"""

PACKAGE_INIT = """\
from tests import bundle_code_executors as _sentinel

_sentinel.EXECUTED.append("{name}:top")

from .impl import f  # noqa: E402,F401
"""

PACKAGE_IMPL = """\
from tests import bundle_code_executors as _sentinel


def f(invocation):
    _sentinel.EXECUTED.append("{name}:f")
    return {{"marks": 1}}
"""

PACKAGE_DEEP = '"""A module under the package that the digest covers."""\n\nDEPTH = 2\n'

DOTTED_INIT = """\
from tests import bundle_code_executors as _sentinel

_sentinel.EXECUTED.append("{name}:top")
"""


@dataclass
class Outside:
    """Outside code written under ``root``, which is on ``sys.path``."""

    name: str  # the top-level module or package name
    root: Path
    reference: str
    # paths relative to ``root`` -> bytes
    files: dict[str, bytes] = field(default_factory=dict)

    def path(self, relative: str) -> Path:
        return self.root / relative


def _unique(suffix: str) -> str:
    return f"{PREFIX}{uuid.uuid4().hex[:10]}_{suffix}"


def _write(root: Path, files: dict[str, str]) -> dict[str, bytes]:
    written: dict[str, bytes] = {}
    for relative, text in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        written[relative] = target.read_bytes()
    return written


def _module(base: Path, monkeypatch: pytest.MonkeyPatch, label: str = "mod") -> Outside:
    """``<unique>_mod.py``, named by ``<unique>_mod:outside``."""
    name = _unique("mod")
    root = base / f"outside-{label}"
    files = _write(root, {f"{name}.py": MODULE_SOURCE.format(name=name)})
    monkeypatch.syspath_prepend(str(root))
    return Outside(name, root, f"{name}:outside", files)


def _outside_package(base: Path, monkeypatch: pytest.MonkeyPatch, label: str = "pkg") -> Outside:
    """``<unique>_pkg/`` with ``__init__.py``, ``impl.py`` and ``inner/deep.py``."""
    name = _unique("pkg")
    root = base / f"outside-{label}"
    files = _write(
        root,
        {
            f"{name}/__init__.py": PACKAGE_INIT.format(name=name),
            f"{name}/impl.py": PACKAGE_IMPL.format(name=name),
            f"{name}/inner/deep.py": PACKAGE_DEEP,
        },
    )
    monkeypatch.syspath_prepend(str(root))
    return Outside(name, root, f"{name}:f", files)


def _dotted(base: Path, monkeypatch: pytest.MonkeyPatch, label: str = "dotted") -> Outside:
    """``<unique>_pkg/sub.py``, named by ``<unique>_pkg.sub:f``."""
    name = _unique("pkg")
    root = base / f"outside-{label}"
    files = _write(
        root,
        {
            f"{name}/__init__.py": DOTTED_INIT.format(name=name),
            f"{name}/sub.py": PACKAGE_IMPL.format(name=name),
        },
    )
    monkeypatch.syspath_prepend(str(root))
    return Outside(name, root, f"{name}.sub:f", files)


def _remove(code: Outside) -> None:
    """Take outside code off ``sys.path`` and off disk, and forget its modules."""
    while str(code.root) in sys.path:
        sys.path.remove(str(code.root))
    shutil.rmtree(code.root)
    _forget(code.name)
    importlib.invalidate_caches()


def _forget(name: str) -> None:
    for key in list(sys.modules):
        if key == name or key.startswith(f"{name}."):
            sys.modules.pop(key, None)


# -- builds, runs and bundles --------------------------------------------------------


def _service(tmp_path: Path, name: str = "ws") -> GenesisService:
    return GenesisService(tmp_path / name)


def _outside_build(
    service: GenesisService,
    bindings: list[tuple[str, str, str]],
    name: str = "build",
) -> str:
    """``calc`` (package code), then each ``(process id, reference, state)`` in order."""
    processes = [_declared("calc")]
    previous = "calc"
    for process_id, reference, state in bindings:
        process = _declared(process_id, process_id=process_id, effects=(state,), after=(previous,))
        process["executor"]["parameters"]["entry_point"] = reference
        processes.append(process)
        previous = process_id
    return _build(service, processes, [_entry("calc", {"states": ["counter"]})], name=name)


def _completed(
    service: GenesisService,
    build: str,
    run_id: str = SOURCE,
    *,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    status = _run(service, build, run_id, overrides=overrides)
    assert status == "completed", status
    return dict(service.get_run(run_id)["manifest"]["executor_code"])


def _outside_run(
    service: GenesisService, code: Outside, process_id: str = "outside", run_id: str = SOURCE
) -> dict[str, Any]:
    build = _outside_build(service, [(process_id, code.reference, "marks")], name=f"b-{run_id}")
    executor_code = _completed(service, build, run_id)
    assert executor_code[process_id]["source_sha256"], executor_code
    return executor_code


def _export(
    service: GenesisService,
    run_id: str = SOURCE,
    name: str = "repro",
    mode: str = ExportMode.REPRODUCIBILITY,
) -> Path:
    service.export_run(run_id, f"exports/{name}", mode=mode)
    return service.workspace / "exports" / name


def _manifest(bundle: Path) -> dict[str, Any]:
    return dict(json.loads((bundle / "bundle_manifest.json").read_text()))


def _record(manifest: dict[str, Any]) -> dict[str, Any]:
    assert "executor_code" in manifest, (
        "the bundle manifest has no executor_code record: " + ", ".join(sorted(manifest))
    )
    record = manifest["executor_code"]
    assert isinstance(record, dict), record
    return record


def _reexecute(manifest: dict[str, Any]) -> dict[str, Any]:
    (capability,) = [c for c in manifest["capabilities"] if c["capability"] == "reexecute"]
    return dict(capability)


def _members(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(member["path"]): member for member in manifest["members"]}


def _outside_members(bundle: Path) -> list[str]:
    return sorted(
        path.relative_to(bundle).as_posix()
        for path in (bundle / "code" / "outside").rglob("*")
        if path.is_file()
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(target: Path) -> str:
    """The digest ``_module_source_digest`` computes over a package directory."""
    digest = hashlib.sha256()
    for path in sorted(p for p in target.rglob("*.py") if p.is_file()):
        digest.update(str(path.relative_to(target)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _omission(process_id: str, reference: str, reason: str) -> str:
    return f"study code for process '{process_id}' ({reference}) is not carried: {reason}"


def _assert_named_missing(
    manifest: dict[str, Any], process_id: str, reference: str, reason: str
) -> None:
    entry = _record(manifest)[process_id]
    assert entry["location"] == "outside", entry
    assert entry["status"] == "missing", entry
    assert entry["reason"] == reason, entry
    assert "paths" not in entry, entry
    assert entry["reference"] == reference, entry
    assert _omission(process_id, reference, reason) in manifest["omissions"], manifest["omissions"]
    reexecute = _reexecute(manifest)
    assert reexecute["available"] is False, reexecute
    assert f"executor_code:{process_id}" in reexecute["missing"], reexecute


# -- criterion 1: package code is carried, and reexecute is available ----------------


def test_package_code_is_recorded_as_carried_and_reexecute_is_available(tmp_path: Path) -> None:
    service = _service(tmp_path)
    processes, entries = _repeatable_package()
    executor_code = _completed(service, _build(service, processes, entries))

    bundle = _export(service)

    manifest = _manifest(bundle)
    record = _record(manifest)
    assert set(record) == {"calc", "explicit", "draw"}, sorted(record)
    copy_digest = _sha(bundle / "package" / "code" / "rules.py")
    for process_id, entry in record.items():
        assert entry["location"] == "package", entry
        assert entry["status"] == "carried", entry
        assert entry["paths"] == ["package/code/rules.py"], entry
        assert entry["reference"] == executor_code[process_id]["reference"], entry
        assert entry["source_sha256"] == executor_code[process_id]["source_sha256"], entry
        assert copy_digest == entry["source_sha256"], process_id
        assert "reason" not in entry, entry
    reexecute = _reexecute(manifest)
    assert reexecute["available"] is True, reexecute
    assert reexecute["missing"] == [], reexecute
    assert manifest["omissions"] == EXISTING_OMISSIONS


# -- criterion 2: package code is never taken from the editable package ---------------


def test_package_code_comes_from_the_closure_not_the_editable_package(tmp_path: Path) -> None:
    service = _service(tmp_path)
    processes, entries = _repeatable_package()
    executor_code = _completed(service, _build(service, processes, entries))
    editable = service.workspace / "build" / "code" / "rules.py"
    assert editable.read_text() == log.RULES
    editable.write_text(log.RULES + "\n\ndef edited_after_the_run(invocation):\n    return {}\n")

    bundle = _export(service)

    assert (bundle / "package" / "code" / "rules.py").read_text() == log.RULES
    record = _record(_manifest(bundle))
    for process_id in ("calc", "explicit", "draw"):
        assert record[process_id]["status"] == "carried", record[process_id]
        assert record[process_id]["source_sha256"] == executor_code[process_id]["source_sha256"]


# -- criterion 3: a module reference is copied and verified ---------------------------


def test_an_outside_module_is_copied_under_its_process_and_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    executor_code = _outside_run(service, code)

    bundle = _export(service)

    member = f"code/outside/outside/{code.name}.py"
    assert (bundle / member).is_file(), _outside_members(bundle)
    assert (bundle / member).read_bytes() == code.files[f"{code.name}.py"]
    assert _outside_members(bundle) == [member]
    manifest = _manifest(bundle)
    entry = _record(manifest)["outside"]
    assert entry["location"] == "outside", entry
    assert entry["status"] == "carried", entry
    assert entry["paths"] == [member], entry
    assert entry["reference"] == code.reference, entry
    assert entry["source_sha256"] == executor_code["outside"]["source_sha256"], entry
    assert _sha(bundle / member) == executor_code["outside"]["source_sha256"]
    listed = _members(manifest)[member]
    assert listed["digest"] == _sha(bundle / member), listed
    assert listed["size"] == (bundle / member).stat().st_size, listed
    verify_bundle_manifest(bundle)


def test_a_dotted_module_reference_is_copied_at_its_module_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _dotted(tmp_path, monkeypatch)
    executor_code = _outside_run(service, code)

    bundle = _export(service)

    member = f"code/outside/outside/{code.name}/sub.py"
    assert _outside_members(bundle) == [member]
    assert (bundle / member).read_bytes() == code.files[f"{code.name}/sub.py"]
    manifest = _manifest(bundle)
    entry = _record(manifest)["outside"]
    assert entry["location"] == "outside", entry
    assert entry["status"] == "carried", entry
    assert entry["paths"] == [member], entry
    assert _sha(bundle / member) == executor_code["outside"]["source_sha256"]
    assert member in _members(manifest)
    verify_bundle_manifest(bundle)


# -- criterion 4: a package reference copies every file the digest covers -------------


def test_an_outside_package_copies_every_file_the_digest_covers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _outside_package(tmp_path, monkeypatch)
    executor_code = _outside_run(service, code, process_id="pkgproc")

    bundle = _export(service)

    copy_root = f"code/outside/pkgproc/{code.name}"
    expected = sorted(f"{copy_root}/{rel}" for rel in ("__init__.py", "impl.py", "inner/deep.py"))
    assert _outside_members(bundle) == expected
    for relative, content in code.files.items():
        assert (bundle / "code" / "outside" / "pkgproc" / relative).read_bytes() == content
    manifest = _manifest(bundle)
    entry = _record(manifest)["pkgproc"]
    assert entry["location"] == "outside", entry
    assert entry["status"] == "carried", entry
    assert entry["paths"] == expected, entry
    assert entry["source_sha256"] == executor_code["pkgproc"]["source_sha256"], entry
    assert _tree_digest(bundle / copy_root) == executor_code["pkgproc"]["source_sha256"]
    assert set(expected) <= set(_members(manifest))
    verify_bundle_manifest(bundle)


# -- criterion 5: carried outside code counts as carried (Issue #353) -----------------


def test_carried_outside_code_makes_reexecute_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #353 reverses this part's criterion 5: a carried outside entry no
    # longer adds the bare ``executor_code`` token, since a replay in a fresh
    # workspace loads the restored copy (Issue #351).
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    _outside_run(service, code)

    bundle = _export(service)

    manifest = _manifest(bundle)
    record = _record(manifest)
    assert record["outside"]["status"] == "carried", record["outside"]
    assert record["calc"]["status"] == "carried", record["calc"]
    reexecute = _reexecute(manifest)
    assert reexecute["available"] is True, reexecute
    assert reexecute["missing"] == [], reexecute
    assert manifest["omissions"] == EXISTING_OMISSIONS


# -- criterion 6: not_located ---------------------------------------------------------


def test_outside_code_that_is_gone_is_named_not_located(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    _outside_run(service, code)
    _remove(code)

    bundle = _export(service)

    assert _outside_members(bundle) == []
    manifest = _manifest(bundle)
    _assert_named_missing(manifest, "outside", code.reference, "not_located")
    assert manifest["omissions"] == [
        *EXISTING_OMISSIONS,
        _omission("outside", code.reference, "not_located"),
    ]
    reexecute = _reexecute(manifest)
    assert "executor_code" not in reexecute["missing"], reexecute


# -- criterion 7: digest_differs ------------------------------------------------------


def test_outside_code_edited_after_the_run_is_named_digest_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    _outside_run(service, code)
    marker = b"EDITED_AFTER_THE_RUN_7f3a"
    module_file = code.path(f"{code.name}.py")
    module_file.write_bytes(module_file.read_bytes() + b"\n# " + marker + b"\n")

    bundle = _export(service)

    assert _outside_members(bundle) == []
    manifest = _manifest(bundle)
    _assert_named_missing(manifest, "outside", code.reference, "digest_differs")
    assert manifest["omissions"] == [
        *EXISTING_OMISSIONS,
        _omission("outside", code.reference, "digest_differs"),
    ]
    carrying = [
        path.relative_to(bundle).as_posix()
        for path in bundle.rglob("*")
        if path.is_file() and marker in path.read_bytes()
    ]
    assert carrying == [], carrying


# -- criterion 8: not_recorded and unsafe_path ----------------------------------------


def test_outside_code_with_no_recorded_digest_is_named_not_recorded(tmp_path: Path) -> None:
    service = _service(tmp_path)
    reference = f"{_unique('absent')}:outside"
    build = _outside_build(service, [("outside", reference, "marks")])
    executor_code = _completed(
        service, build, overrides={"outside": lambda _invocation: {"marks": 1}}
    )
    assert executor_code["outside"]["source_sha256"] is None, executor_code

    bundle = _export(service)

    assert _outside_members(bundle) == []
    manifest = _manifest(bundle)
    _assert_named_missing(manifest, "outside", reference, "not_recorded")
    assert manifest["omissions"] == [
        *EXISTING_OMISSIONS,
        _omission("outside", reference, "not_recorded"),
    ]


def _rekey_stored_executor_code(service: GenesisService, run_id: str, key: str) -> None:
    """Rewrite the stored run's manifest so its ``outside`` entry is keyed by ``key``."""
    connection = service.persistence.connection
    (payload,) = connection.execute(
        "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    record = json.loads(payload)
    executor_code = record["manifest"]["executor_code"]
    executor_code[key] = executor_code.pop("outside")
    connection.execute(
        "UPDATE runs SET payload_json = ? WHERE run_id = ?",
        (json.dumps(record, sort_keys=True, separators=(",", ":")), run_id),
    )
    connection.commit()
    assert key in service.get_run(run_id)["manifest"]["executor_code"]


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


UNSAFE_KEYS = {
    "dotdot-escape": "../escape",
    "slash": "a/b",
    "dot": ".",
    "dotdot": "..",
    "empty": "",
    "backslash": "a\\b",
}


@pytest.mark.parametrize("key", list(UNSAFE_KEYS.values()), ids=list(UNSAFE_KEYS))
def test_a_process_id_that_is_not_one_clean_segment_is_named_unsafe_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    _outside_run(service, code)
    _rekey_stored_executor_code(service, SOURCE, key)
    module_tree = _snapshot_tree(code.root)

    bundle = _export(service, name="case/bundle")

    assert sorted(p.name for p in bundle.parent.iterdir()) == ["bundle"]
    assert not (bundle / "code" / "outside").exists() or _outside_members(bundle) == []
    assert not any(
        str(member["path"]).startswith("code/") for member in _manifest(bundle)["members"]
    ), [m["path"] for m in _manifest(bundle)["members"]]
    manifest = _manifest(bundle)
    _assert_named_missing(manifest, key, code.reference, "unsafe_path")
    assert manifest["omissions"] == [
        *EXISTING_OMISSIONS,
        _omission(key, code.reference, "unsafe_path"),
    ]
    assert _snapshot_tree(code.root) == module_tree
    assert sorted(p.name for p in (service.workspace / "exports").iterdir()) == ["case"]


@pytest.mark.parametrize("key", ["outside", "a-1"])
def test_a_process_id_matching_the_stable_id_pattern_is_carried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    executor_code = _outside_run(service, code)
    if key != "outside":
        _rekey_stored_executor_code(service, SOURCE, key)

    bundle = _export(service)

    member = f"code/outside/{key}/{code.name}.py"
    assert _outside_members(bundle) == [member]
    entry = _record(_manifest(bundle))[key]
    assert entry["status"] == "carried", entry
    assert entry["paths"] == [member], entry
    assert _sha(bundle / member) == executor_code["outside"]["source_sha256"]


# -- criterion 9: two outside processes, the record complete --------------------------


def test_each_missing_process_is_named_once_and_the_record_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    kept = _module(tmp_path, monkeypatch, label="kept")
    gone = _module(tmp_path, monkeypatch, label="gone")
    build = _outside_build(
        service,
        [
            ("outside", kept.reference, "marks"),
            ("second", f"{gone.name}:second", "ticks"),
        ],
    )
    executor_code = _completed(service, build)
    _remove(gone)

    bundle = _export(service)

    manifest = _manifest(bundle)
    record = _record(manifest)
    assert set(record) == set(executor_code), (sorted(record), sorted(executor_code))
    assert record["outside"]["status"] == "carried", record["outside"]
    assert record["calc"]["status"] == "carried", record["calc"]
    _assert_named_missing(manifest, "second", f"{gone.name}:second", "not_located")
    assert manifest["omissions"] == [
        *EXISTING_OMISSIONS,
        _omission("second", f"{gone.name}:second", "not_located"),
    ]
    reexecute = _reexecute(manifest)
    code_tokens = sorted(t for t in reexecute["missing"] if t.startswith("executor_code"))
    # Issue #353: only the missing entry withholds reexecute, by name.
    assert code_tokens == ["executor_code:second"], reexecute
    assert _outside_members(bundle) == [f"code/outside/outside/{kept.name}.py"]


# -- criterion 10: runs without study code (pin) --------------------------------------


FIXTURE_CAPABILITIES = [
    {
        "available": True,
        "capability": "inspect",
        "missing": [],
        "reason": "events and artifacts are retained for inspection",
    },
    {
        "available": False,
        "capability": "read_outcome_snapshot",
        "missing": ["outcomes"],
        "reason": "no stored outcome snapshot was retained",
    },
    {
        "available": False,
        "capability": "recompute_outcomes",
        "missing": ["outcomes"],
        "reason": "the build (outcome plan) or stored outcomes are missing",
    },
    {
        "available": True,
        "capability": "reexecute",
        "missing": [],
        "reason": "a compatible local runtime could reconstruct supported execution inputs",
    },
    {
        "available": False,
        "capability": "replay_recorded",
        "missing": ["recorded_outputs"],
        "reason": "recorded outputs or build are missing",
    },
    {
        "available": False,
        "capability": "branch_at_checkpoint",
        "missing": ["checkpoint_evidence"],
        "reason": (
            "no bundle carries checkpoint payloads, so branching from one is "
            "not offered by any export"
        ),
    },
]


def test_a_run_without_study_code_keeps_its_bundle_shape(tmp_path: Path) -> None:
    service = _service(tmp_path)
    fixture = ROOT / "tests" / "fixtures" / "specification"
    shutil.copytree(fixture, service.workspace / "spec", ignore=shutil.ignore_patterns("invalid"))
    compiled = service.compile_study(service.workspace / "spec", "builds/fixture")
    study_id = yaml.safe_load((fixture / "study.yaml").read_text())["study_id"]
    service.create_run({"id": "fixture-run", "study_id": study_id, "build": compiled["path"]})
    service.execute_run("fixture-run")
    assert service.get_run("fixture-run")["status"] == "completed"
    assert not service.get_run("fixture-run")["manifest"].get("executor_code")

    bundle = _export(service, run_id="fixture-run")

    manifest = _manifest(bundle)
    assert "executor_code" not in manifest, sorted(manifest)
    assert not (bundle / "code" / "outside").exists()
    assert manifest["capabilities"] == FIXTURE_CAPABILITIES
    assert manifest["omissions"] == EXISTING_OMISSIONS


# -- criterion 11: the exploration export (pin) ---------------------------------------


def test_an_exploration_export_carries_no_code_and_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    _outside_run(service, code)

    bundle = _export(service, name="explore", mode=ExportMode.EXPLORATION)

    manifest = _manifest(bundle)
    assert "executor_code" not in manifest, sorted(manifest)
    assert not (bundle / "code" / "outside").exists()
    assert not any(str(m["path"]).startswith("code/outside/") for m in manifest["members"])


# -- criterion 12: nothing is imported, executed or written (pin) ---------------------


@pytest.mark.parametrize("kind", ["module", "package"])
def test_the_export_imports_and_executes_no_study_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    service = _service(tmp_path)
    code = (_module if kind == "module" else _outside_package)(tmp_path, monkeypatch)
    _outside_run(service, code)
    assert sentinel.EXECUTED, "the outside code did not run in the source run"
    _forget(code.name)
    sentinel.reset()
    before_modules = set(sys.modules)
    before_record = {key: service.get_run(SOURCE).get(key) for key in ("manifest", "status")}
    real_import_module = importlib.import_module
    refused: list[str] = []

    def guarded(name: str, package: str | None = None) -> Any:
        if name == code.name or name.startswith(f"{code.name}."):
            refused.append(name)
            raise AssertionError(f"the export imported {name}")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", guarded)

    _export(service)

    assert refused == []
    assert sentinel.EXECUTED == []
    new = {
        key
        for key in set(sys.modules) - before_modules
        if key == code.name or key.startswith(f"{code.name}.")
    }
    assert new == set(), new
    assert {key: service.get_run(SOURCE).get(key) for key in ("manifest", "status")} == (
        before_record
    )


# -- the import side: bundles exported once per module ---------------------------------


@dataclass
class Sources:
    module: Outside
    package: Outside
    module_bundle: Path
    package_bundle: Path
    executor_code: dict[str, dict[str, Any]]  # run id -> run manifest executor_code


MODULE_RUN = "mod-run"
PACKAGE_RUN = "pkg-run"


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Sources]:
    """The bundles of criteria 3 and 4, exported once for the import cases."""
    before = set(sys.modules)
    tried: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(providers._OPENER, "open", _refuse_network(tried))
        base = tmp_path_factory.mktemp("sources")
        service = GenesisService(base / "ws")
        try:
            module = _module(base, patch)
            package = _outside_package(base, patch)
            executor_code = {
                MODULE_RUN: _outside_run(service, module, run_id=MODULE_RUN),
                PACKAGE_RUN: _outside_run(service, package, "pkgproc", run_id=PACKAGE_RUN),
            }
            module_bundle = _export(service, MODULE_RUN, name="module")
            package_bundle = _export(service, PACKAGE_RUN, name="package")
            yield Sources(module, package, module_bundle, package_bundle, executor_code)
        finally:
            service.close()
            log.reset()
            sentinel.reset()
            _forget_modules(before)
    assert tried == []


def _receiver(tmp_path: Path) -> GenesisService:
    return GenesisService(tmp_path / "receiver")


def _place(receiver: GenesisService, bundle: Path, name: str) -> Path:
    target = receiver.workspace / "incoming" / name
    shutil.copytree(bundle, target)
    return target


def _builds(receiver: GenesisService) -> list[str]:
    builds = receiver.workspace / "builds"
    return sorted(p.name for p in builds.iterdir()) if builds.is_dir() else []


def _has_run(receiver: GenesisService, run_id: str) -> bool:
    return run_id in {str(run["id"]) for run in receiver.list_runs()}


def _reseal(bundle: Path) -> None:
    """Rewrite the member table so ``verify_bundle_manifest`` passes."""
    manifest = _manifest(bundle)
    media = {str(m["path"]): m.get("media_type") for m in manifest.get("members", [])}
    members = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "bundle_manifest.json":
            continue
        relative = path.relative_to(bundle).as_posix()
        members.append(
            {
                "path": relative,
                "digest": _sha(path),
                "size": path.stat().st_size,
                "media_type": media.get(relative) or "application/octet-stream",
            }
        )
    manifest["members"] = members
    _write_manifest(bundle, manifest)


def _write_manifest(bundle: Path, manifest: dict[str, Any]) -> None:
    (bundle / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


# -- criterion 13: a matching bundle imports (pin) ------------------------------------


def _package_only_bundle(tmp_path: Path, _monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    service = _service(tmp_path, "src-ws")
    processes, entries = _repeatable_package()
    _completed(service, _build(service, processes, entries))
    return _export(service), SOURCE


def _module_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    service = _service(tmp_path, "src-ws")
    _outside_run(service, _module(tmp_path, monkeypatch))
    return _export(service), SOURCE


def _package_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    service = _service(tmp_path, "src-ws")
    _outside_run(service, _outside_package(tmp_path, monkeypatch), process_id="pkgproc")
    return _export(service), SOURCE


def _not_located_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    service = _service(tmp_path, "src-ws")
    code = _module(tmp_path, monkeypatch)
    _outside_run(service, code)
    _remove(code)
    return _export(service), SOURCE


MATCHING = {
    "package-code": _package_only_bundle,
    "outside-module": _module_bundle,
    "outside-package": _package_bundle,
    "not-located": _not_located_bundle,
}


@pytest.mark.parametrize("case", list(MATCHING), ids=list(MATCHING))
def test_a_matching_bundle_imports_with_its_executor_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    bundle, run_id = MATCHING[case](tmp_path, monkeypatch)
    source_code = json.loads((bundle / "run_manifest.json").read_text())["executor_code"]
    receiver = _receiver(tmp_path)
    placed = _place(receiver, bundle, "bundle")

    receiver.import_run(placed)

    assert receiver.get_run(run_id)["manifest"]["executor_code"] == source_code


# -- criterion 14: a copy that does not match is refused, and nothing is left --------


def _module_file(s: Sources) -> str:
    return f"code/outside/outside/{s.module.name}.py"


def _package_dir(s: Sources) -> str:
    return f"code/outside/pkgproc/{s.package.name}"


def _edit_record(bundle: Path, change: Callable[[dict[str, Any]], None]) -> None:
    manifest = _manifest(bundle)
    change(_record(manifest))
    _write_manifest(bundle, manifest)


def _move(bundle: Path, old: str, new: str) -> None:
    assert (bundle / old).is_file(), _outside_members(bundle)
    (bundle / new).parent.mkdir(parents=True, exist_ok=True)
    (bundle / old).rename(bundle / new)


def _copy_changed(bundle: Path, s: Sources) -> None:
    target = bundle / _module_file(s)
    assert target.is_file(), _outside_members(bundle)
    target.write_bytes(target.read_bytes() + b"\n# changed in transit\n")


def _package_file_removed(bundle: Path, s: Sources) -> None:
    target = bundle / _package_dir(s) / "inner" / "deep.py"
    assert target.is_file(), _outside_members(bundle)
    target.unlink()


def _package_file_added(bundle: Path, s: Sources) -> None:
    assert (bundle / _package_dir(s)).is_dir(), _outside_members(bundle)
    (bundle / _package_dir(s) / "extra.py").write_text("EXTRA = 1\n")


def _record_digest_differs(bundle: Path, _s: Sources) -> None:
    _edit_record(bundle, lambda r: r["outside"].__setitem__("source_sha256", "0" * 64))


def _record_reference_differs(bundle: Path, s: Sources) -> None:
    _edit_record(bundle, lambda r: r["outside"].__setitem__("reference", f"{s.module.name}:other"))


def _path_outside_its_process(bundle: Path, s: Sources) -> None:
    moved = f"code/outside/elsewhere/{s.module.name}.py"
    _move(bundle, _module_file(s), moved)
    _edit_record(bundle, lambda r: r["outside"].__setitem__("paths", [moved]))


def _unknown_process(bundle: Path, s: Sources) -> None:
    def change(record: dict[str, Any]) -> None:
        record["ghost"] = {
            "reference": s.module.reference,
            "source_sha256": record["outside"]["source_sha256"],
            "location": "outside",
            "status": "missing",
            "reason": "not_located",
        }

    _edit_record(bundle, change)


def _unnamed_file(bundle: Path, _s: Sources) -> None:
    _record(_manifest(bundle))
    target = bundle / "code" / "outside" / "stray" / "stray.py"
    target.parent.mkdir(parents=True)
    target.write_text("STRAY = 1\n")


def _package_code_differs(bundle: Path, _s: Sources) -> None:
    _record(_manifest(bundle))
    target = bundle / "package" / "code" / "rules.py"
    target.write_bytes(target.read_bytes() + b"\n# changed in transit\n")


def _incomplete_record(bundle: Path, _s: Sources) -> None:
    _edit_record(bundle, lambda r: r.pop("outside"))


def _record_not_mapping(bundle: Path, _s: Sources) -> None:
    manifest = _manifest(bundle)
    manifest["executor_code"] = [_record(manifest)["outside"]]
    _write_manifest(bundle, manifest)


def _entry_not_mapping(bundle: Path, _s: Sources) -> None:
    _edit_record(bundle, lambda r: r.__setitem__("outside", "carried"))


def _set(process_id: str, key: str, value: Any) -> Callable[[Path, Sources], None]:
    def mutate(bundle: Path, _s: Sources) -> None:
        _edit_record(bundle, lambda r: r[process_id].__setitem__(key, value))

    return mutate


def _drop(key: str) -> Callable[[Path, Sources], None]:
    def mutate(bundle: Path, _s: Sources) -> None:
        _edit_record(bundle, lambda r: r["outside"].pop(key))

    return mutate


def _module_layout_broken(bundle: Path, s: Sources) -> None:
    moved = "code/outside/outside/renamed.py"
    _move(bundle, _module_file(s), moved)
    _edit_record(bundle, lambda r: r["outside"].__setitem__("paths", [moved]))


def _package_layout_broken(bundle: Path, s: Sources) -> None:
    old = f"{_package_dir(s)}/impl.py"
    new = "code/outside/pkgproc/elsewhere/impl.py"
    _move(bundle, old, new)

    def change(record: dict[str, Any]) -> None:
        paths = [new if p == old else p for p in record["pkgproc"]["paths"]]
        record["pkgproc"]["paths"] = sorted(paths)

    _edit_record(bundle, change)


def _carried_without_paths(bundle: Path, _s: Sources) -> None:
    _edit_record(bundle, lambda r: r["outside"].pop("paths"))


def _missing_with_paths(bundle: Path, _s: Sources) -> None:
    def change(record: dict[str, Any]) -> None:
        record["outside"]["status"] = "missing"
        record["outside"]["reason"] = "not_located"

    _edit_record(bundle, change)


# case id -> (bundle, mutation, names one of which the refusal carries)
MISMATCHES: dict[str, tuple[str, Callable[[Path, Sources], None], tuple[str, ...]]] = {
    "copy-bytes-changed": ("module", _copy_changed, ("outside",)),
    "package-file-removed": ("package", _package_file_removed, ("pkgproc",)),
    "package-file-added": ("package", _package_file_added, ("pkgproc",)),
    "record-digest-differs": ("module", _record_digest_differs, ("outside",)),
    "record-reference-differs": ("module", _record_reference_differs, ("outside",)),
    "path-outside-its-process": ("module", _path_outside_its_process, ("outside",)),
    "unknown-process": ("module", _unknown_process, ("ghost",)),
    "unnamed-file": ("module", _unnamed_file, ("stray",)),
    "package-code-differs": ("module", _package_code_differs, ("calc", "package/code/rules.py")),
    "incomplete-record": ("module", _incomplete_record, ("outside",)),
    "record-not-mapping": ("module", _record_not_mapping, ("executor_code",)),
    "entry-not-mapping": ("module", _entry_not_mapping, ("outside",)),
    "unknown-status": ("module", _set("outside", "status", "lost"), ("outside",)),
    "unknown-location": ("module", _set("outside", "location", "elsewhere"), ("outside",)),
    "lacks-reference": ("module", _drop("reference"), ("outside",)),
    "lacks-source-sha256": ("module", _drop("source_sha256"), ("outside",)),
    "lacks-location": ("module", _drop("location"), ("outside",)),
    "lacks-status": ("module", _drop("status"), ("outside",)),
    "outside-labelled-package": ("module", _set("outside", "location", "package"), ("outside",)),
    "package-labelled-outside": ("module", _set("calc", "location", "outside"), ("calc",)),
    "module-layout-broken": ("module", _module_layout_broken, ("outside",)),
    "package-layout-broken": ("package", _package_layout_broken, ("pkgproc",)),
    "carried-without-paths": ("module", _carried_without_paths, ("outside",)),
    "missing-with-paths": ("module", _missing_with_paths, ("outside",)),
}


@pytest.mark.parametrize("case", list(MISMATCHES), ids=list(MISMATCHES))
def test_a_bundle_whose_code_does_not_match_is_refused_and_leaves_nothing(
    tmp_path: Path, sources: Sources, case: str
) -> None:
    which, mutate, names = MISMATCHES[case]
    original = sources.module_bundle if which == "module" else sources.package_bundle
    run_id = MODULE_RUN if which == "module" else PACKAGE_RUN
    receiver = _receiver(tmp_path)
    tampered = _place(receiver, original, "tampered")
    untouched = _place(receiver, original, "untouched")
    mutate(tampered, sources)
    _reseal(tampered)
    verify_bundle_manifest(tampered)
    builds_before = _builds(receiver)

    with pytest.raises(ValueError) as refused:
        receiver.import_run(tampered)

    message = str(refused.value)
    assert message.startswith("IMPORT_CODE_MISMATCH:"), message
    # A carried path names its process directory too; the process must be named
    # beyond the fixed ``code/outside/`` prefix.
    named = message.replace("code/outside/", "<carried>/")
    assert any(name in named for name in names), (names, message)
    assert not _has_run(receiver, run_id)
    assert _builds(receiver) == builds_before

    receiver.import_run(untouched)

    assert _has_run(receiver, run_id)
    assert receiver.get_run(run_id)["manifest"]["executor_code"] == sources.executor_code[run_id]


# -- criterion 15: a bundle without the record imports as today (pin) -----------------


def _without_record(bundle: Path) -> None:
    manifest = _manifest(bundle)
    manifest.pop("executor_code", None)
    _write_manifest(bundle, manifest)
    _reseal(bundle)


def _integrity_only(bundle: Path) -> None:
    (bundle / "bundle_manifest.json").unlink()


OLDER = {"no-executor-code-key": _without_record, "integrity-only": _integrity_only}


@pytest.mark.parametrize("case", list(OLDER), ids=list(OLDER))
def test_an_older_bundle_without_the_record_imports_as_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    bundle, run_id = _module_bundle(tmp_path, monkeypatch)
    source_code = json.loads((bundle / "run_manifest.json").read_text())["executor_code"]
    receiver = _receiver(tmp_path)
    placed = _place(receiver, bundle, "older")
    if case == "integrity-only":
        # The legacy importer reads integrity.json only; files it does not
        # list are refused as uncovered, so keep the bundle to what it lists.
        listed = set(json.loads((placed / "integrity.json").read_text()))
        for path in sorted(placed.rglob("*"), reverse=True):
            relative = path.relative_to(placed).as_posix()
            keep = listed | {"integrity.json", "bundle_manifest.json"}
            if path.is_file() and relative not in keep:
                path.unlink()
    OLDER[case](placed)

    receiver.import_run(placed)

    assert receiver.get_run(run_id)["manifest"]["executor_code"] == source_code


# -- criterion 16: the pages ----------------------------------------------------------


def _bullet(text: str, label: str) -> str:
    """The one ``- **<label>:**`` bullet of the page.

    The Issue calls its section §5.5; at b87c0cb the Export and Import bullets
    sit under "5.6 Analysis, export, import", so the bullet is found by its
    label, which is unique on the page, rather than by the section number.
    """
    matches = re.findall(rf"^- \*\*{label}:\*\*.*$", text, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one **{label}:** bullet, found {len(matches)}"
    return str(matches[0])


def _architecture() -> str:
    pages = ROOT / "docs"
    if not pages.is_dir():
        pytest.skip("docs/ is not in this checkout")
    return (pages / "GENESIS_Architecture.md").read_text()


def test_the_architecture_export_bullet_states_the_code_record() -> None:
    export = _bullet(_architecture(), "Export")

    for term in ("executor_code", "location", "status", "paths", "reason", "source_sha256"):
        assert term in export, term
    assert "code/outside/<process-id>/" in export, export
    for reason in MISSING_REASONS:
        assert reason in export, reason
    assert "omissions" in export
    assert "reexecute" in export
    assert "unavailable" in export
    assert re.search(r"modules[^.]*imports|transitive", export), "the non-transitive copy"


def test_the_architecture_import_bullet_states_the_code_check() -> None:
    assert "IMPORT_CODE_MISMATCH" in _bullet(_architecture(), "Import")


def test_the_readme_provenance_bullet_says_bundles_carry_or_name_study_code() -> None:
    readme = (ROOT / "README.md").read_text()
    match = re.search(r"^- \*\*Immutability and provenance\.\*\*.*$", readme, flags=re.MULTILINE)
    assert match, "no Immutability and provenance bullet"
    bullet = match.group(0)
    assert "study code" in bullet, bullet
    assert "missing" in bullet, bullet
