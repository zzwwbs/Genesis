"""A replay of an imported run loads the restored copy of outside code (Issue #351).

Slice ``restored-outside-code-loaded``, the second of three parts of
``bundle-outside-code-replayed``, milestone ``one-package-one-record``; design
note rule T11, decision d113.

For a process the restored build's ``outside_code.json`` lists, with an outside
``module:attribute`` reference, the code identity and the code that executes
both come only from ``<build>/outside_code/<process-id>/``, and the code is
loaded under ``genesis_outside_<digest16>_<module>``. An absent or changed copy
is refused, never replaced from ``sys.path``. A build without the record, and a
process it does not list, behave as at 365dbb4.

This part left a re-export of the imported run reading ``sys.path`` (pinned
here as criterion 9). Issue #353 (``restored-outside-code-reexported``) makes
the re-export carry the restored copy again; criterion 9's test now states that,
and ``tests/test_restored_outside_code_reexported.py`` covers it.

At 365dbb4 a replay of the imported run digests and imports outside code from
``sys.path`` only: the tests of criteria 1-7, the mixed-bundle case of 8 and
criterion 11 fail there. The compiled-build and package-code cases of 8, and
criteria 9 and 10's suites, pin compatibility.

The entry points are the ones the Issue names: ``export_run`` in reproducibility
mode, ``import_run``, ``replay_run`` with ``ReplayMode.FULL``,
``StudyCompiler.verify_build``, ``genesis.service._executor_code_identity``,
``GenesisService._check_executor_code_pinned`` and
``genesis.service._resolve_executor_callable`` with its ``process_id`` keyword.
The outside code and bundles come from the helpers of
``tests/test_bundle_carries_study_code.py`` and
``tests/test_bundle_outside_code_restored.py``. No provider is called.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from collections.abc import Callable, Iterator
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
    PREFIX,
    SOURCE,
    Outside,
    _completed,
    _export,
    _manifest,
    _module,
    _outside_build,
    _outside_run,
    _place,
    _reexecute,
    _refuse_network,
    _remove,
    _service,
    _unique,
    _write,
)
from tests.test_bundle_outside_code_restored import _bundle_of, _import
from tests.test_declared_functions_conform import _build, _repeatable_package

ROOT = Path(__file__).resolve().parents[1]
RECORD = "outside_code.json"
OUTSIDE = "genesis_outside_"
KINDS = ["module", "package", "dotted"]


# -- fixtures -----------------------------------------------------------------------


def _forget_all(before: set[str]) -> None:
    for name in set(sys.modules) - before:
        if name.startswith((PREFIX, "genesis_package_", OUTSIDE)) or name == "rules":
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    before = set(sys.modules)
    log.reset()
    sentinel.reset()
    yield
    log.reset()
    sentinel.reset()
    _forget_all(before)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    tried: list[str] = []
    monkeypatch.setattr(providers._OPENER, "open", _refuse_network(tried))
    yield
    assert tried == [], "a provider network connection was attempted"


# -- helpers ------------------------------------------------------------------------


IMPOSTOR_SOURCE = """\
from tests import bundle_code_executors as _sentinel

_sentinel.EXECUTED.append("{name}:impostor-top")


def outside(invocation):
    _sentinel.EXECUTED.append("{name}:impostor")
    return {{"marks": 1}}
"""

LABELLED_SOURCE = """\
from tests import bundle_code_executors as _sentinel

_sentinel.EXECUTED.append("{name}:top-{label}")


def outside(invocation):
    _sentinel.EXECUTED.append("{name}:{label}")
    return {{"marks": 1}}
"""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _module_path(reference: str) -> str:
    return reference.partition(":")[0]


def _generated(reference: str, digest: str) -> str:
    """``genesis_outside_<digest16>_<module>`` for a reference and its digest."""
    return f"{OUTSIDE}{digest[:16]}_{_module_path(reference).replace('.', '_')}"


def _plain_keys(name: str) -> list[str]:
    return sorted(k for k in sys.modules if k == name or k.startswith(f"{name}."))


def _outside_keys() -> list[str]:
    return sorted(k for k in sys.modules if k.startswith(OUTSIDE))


def _copy_root(build: Path, process_id: str) -> Path:
    return build / "outside_code" / process_id


def _under(path: str | None, root: Path) -> bool:
    assert path, "the module has no __file__"
    return Path(path).resolve().is_relative_to(root.resolve())


def _impostor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: Outside) -> Path:
    """A different ``<name>.py`` on ``sys.path``, under the module run's name."""
    root = tmp_path / "impostor"
    _write(root, {f"{code.name}.py": IMPOSTOR_SOURCE.format(name=code.name)})
    monkeypatch.syspath_prepend(str(root))
    return root


def _original_back(monkeypatch: pytest.MonkeyPatch, code: Outside) -> None:
    """Put the original bytes of ``code`` back on disk and on ``sys.path``."""
    for relative, data in code.files.items():
        target = code.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    monkeypatch.syspath_prepend(str(code.root))


def _processes(build: Path) -> list[Any]:
    return list(json.loads((build / "processes.json").read_text()))


def _snapshot(build: Path) -> dict[str, bytes]:
    files = {RECORD: (build / RECORD).read_bytes()}
    for path in sorted((build / "outside_code").rglob("*.py")):
        files[path.relative_to(build).as_posix()] = path.read_bytes()
    return files


def _run_ids(service: GenesisService) -> set[str]:
    return {str(run["id"]) for run in service.list_runs()}


def _flip_one_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    # The last byte of each copy is a newline; a space keeps the file loadable.
    assert data[-1:] == b"\n", path
    data[-1:] = b" "
    path.write_bytes(bytes(data))


def _full_replay(service: GenesisService, run_id: str = SOURCE) -> dict[str, Any]:
    replay = service.replay_run(run_id, mode=ReplayMode.FULL)
    child = service.get_run(str(replay["run_id"]))
    assert child["status"] == "completed", child["status"]
    return dict(child)


def _guard_fallbacks(monkeypatch: pytest.MonkeyPatch, code: Outside) -> list[str]:
    """Make the ``sys.path`` fallbacks fail the test if reached for ``code``."""
    import genesis.service as service_module

    reached: list[str] = []
    real_digest = service_module._module_source_digest
    real_resolve = service_module._resolve_callable

    def listed(module_name: str) -> bool:
        return module_name == code.name or module_name.startswith(f"{code.name}.")

    def digest(module_name: str) -> str | None:
        if listed(module_name):
            reached.append(f"_module_source_digest({module_name})")
            raise AssertionError(f"_module_source_digest reached for {module_name}")
        return real_digest(module_name)

    def resolve(reference: str | None) -> Any:
        if reference and listed(_module_path(reference)):
            reached.append(f"_resolve_callable({reference})")
            raise AssertionError(f"_resolve_callable reached for {reference}")
        return real_resolve(reference)

    monkeypatch.setattr(service_module, "_module_source_digest", digest)
    monkeypatch.setattr(service_module, "_resolve_callable", resolve)
    return reached


MARKERS = {
    "module": ("{name}:top", "{name}:outside"),
    "package": ("{name}:top", "{name}:f"),
    "dotted": ("{name}:f",),
}


# -- criterion 1: a full replay in a fresh workspace runs the carried code ------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_full_replay_in_a_fresh_workspace_runs_the_carried_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, code, process_id, executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, _build_dir = _import(tmp_path, bundle)
    assert _plain_keys(code.name) == []
    sentinel.reset()

    child = _full_replay(receiver)

    assert child["replay_result"]["status"] != "mismatched", child["replay_result"]
    for marker in MARKERS[kind]:
        assert marker.format(name=code.name) in sentinel.EXECUTED, sentinel.EXECUTED
    recorded = child["manifest"]["executor_code"][process_id]
    assert recorded["reference"] == executor_code[process_id]["reference"] == code.reference
    assert recorded["source_sha256"] == executor_code[process_id]["source_sha256"]


# -- criterion 2: the loaded name is package-unique ----------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_copy_is_loaded_under_its_generated_name_and_nothing_plain_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, code, process_id, executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, build = _import(tmp_path, bundle)
    digest = str(executor_code[process_id]["source_sha256"])

    _full_replay(receiver)

    name = _generated(code.reference, digest)
    assert name in sys.modules, _outside_keys()
    copy = _copy_root(build, process_id)
    assert _under(getattr(sys.modules[name], "__file__", None), copy)
    if kind == "package":
        sub = f"{name}.impl"
        assert sub in sys.modules, sorted(k for k in sys.modules if k.startswith(name))
        assert _under(getattr(sys.modules[sub], "__file__", None), copy)
    assert _plain_keys(code.name) == []


# -- criterion 3: sys.path is not read for a listed process ---------------------------


def test_an_impostor_on_sys_path_is_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, _build_dir = _import(tmp_path, bundle)
    _impostor(tmp_path, monkeypatch, code)
    sentinel.reset()

    _full_replay(receiver)

    assert f"{code.name}:outside" in sentinel.EXECUTED, sentinel.EXECUTED
    assert f"{code.name}:impostor-top" not in sentinel.EXECUTED, sentinel.EXECUTED
    assert f"{code.name}:impostor" not in sentinel.EXECUTED, sentinel.EXECUTED
    assert _plain_keys(code.name) == []


def test_a_deleted_copy_is_not_replaced_by_the_original_on_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, build = _import(tmp_path, bundle)
    (_copy_root(build, "outside") / f"{code.name}.py").unlink()
    _original_back(monkeypatch, code)
    sentinel.reset()

    with pytest.raises(ValueError) as refused:
        receiver.replay_run(SOURCE, mode=ReplayMode.FULL)

    message = str(refused.value)
    assert message.startswith("REPLAY_CODE_CHANGED"), message
    assert "outside" in message, message
    assert sentinel.EXECUTED == []
    assert _plain_keys(code.name) == []


# -- criterion 4: a changed copy is refused --------------------------------------------


def _module_byte(build: Path, code: Outside) -> None:
    _flip_one_byte(_copy_root(build, "outside") / f"{code.name}.py")


def _deep_byte(build: Path, code: Outside) -> None:
    _flip_one_byte(_copy_root(build, "pkgproc") / code.name / "inner" / "deep.py")


def _extra_file(build: Path, code: Outside) -> None:
    (_copy_root(build, "pkgproc") / code.name / "extra.py").write_text("EXTRA = 1\n")


CHANGES: dict[str, tuple[str, Callable[[Path, Outside], None]]] = {
    "module-byte": ("module", _module_byte),
    "package-deep-byte": ("package", _deep_byte),
    "package-extra-file": ("package", _extra_file),
}


@pytest.mark.parametrize("case", list(CHANGES))
def test_a_changed_copy_is_refused_before_any_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    kind, change = CHANGES[case]
    bundle, code, process_id, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, build = _import(tmp_path, bundle)
    change(build, code)
    # The faithful original is installed too: whatever sys.path holds, a listed
    # process's changed copy is refused, never replaced.
    _original_back(monkeypatch, code)
    runs_before = _run_ids(receiver)
    sentinel.reset()

    with pytest.raises(ValueError) as refused:
        receiver.replay_run(SOURCE, mode=ReplayMode.FULL)

    message = str(refused.value)
    assert message.startswith("REPLAY_CODE_CHANGED"), message
    assert process_id in message, message
    assert _run_ids(receiver) == runs_before
    assert sentinel.EXECUTED == []


# -- criterion 5: the identity reads the copy ------------------------------------------


@pytest.mark.parametrize("state", ["faithful", "deleted", "changed"])
def test_the_code_identity_reads_the_copy_not_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    from genesis.service import _executor_code_identity

    bundle, code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    _receiver_service, build = _import(tmp_path, bundle)
    _impostor(tmp_path, monkeypatch, code)
    copy = _copy_root(build, "outside") / f"{code.name}.py"
    if state == "deleted":
        copy.unlink()
    elif state == "changed":
        _flip_one_byte(copy)
    reached = _guard_fallbacks(monkeypatch, code)

    identity = _executor_code_identity(_processes(build), build)

    expected = {
        "faithful": executor_code["outside"]["source_sha256"],
        "deleted": None,
        "changed": _sha(copy.read_bytes()) if copy.exists() else None,
    }[state]
    assert identity["outside"]["reference"] == code.reference
    assert identity["outside"]["source_sha256"] == expected, identity["outside"]
    assert reached == []


def test_the_run_start_pin_check_reads_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    _receiver_service, build = _import(tmp_path, bundle)
    _impostor(tmp_path, monkeypatch, code)
    (_copy_root(build, "outside") / f"{code.name}.py").unlink()
    reached = _guard_fallbacks(monkeypatch, code)

    with pytest.raises(ValueError) as refused:
        GenesisService._check_executor_code_pinned(
            {"id": "pin-check"}, _processes(build), None, build
        )

    message = str(refused.value)
    assert message.startswith("RUN_CODE_UNPINNED"), message
    assert "outside" in message, message
    assert reached == []


# -- criterion 6: the loader refuses what it cannot verify -----------------------------


def _loader_absent(build: Path, code: Outside) -> None:
    (_copy_root(build, "outside") / f"{code.name}.py").unlink()


def _loader_changed(build: Path, code: Outside) -> None:
    _flip_one_byte(_copy_root(build, "outside") / f"{code.name}.py")


def _loader_reference_edited(build: Path, code: Outside) -> None:
    record = json.loads((build / RECORD).read_text())
    record["outside"]["reference"] = f"{code.name}:second"
    (build / RECORD).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


def _loader_record_a_list(build: Path, _code: Outside) -> None:
    (build / RECORD).write_text("[]\n")


UNVERIFIABLE: dict[str, Callable[[Path, Outside], None]] = {
    "absent": _loader_absent,
    "changed": _loader_changed,
    "reference-edited": _loader_reference_edited,
    "record-a-list": _loader_record_a_list,
}


@pytest.mark.parametrize("case", list(UNVERIFIABLE))
def test_the_loader_refuses_a_copy_it_cannot_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from genesis.service import _resolve_executor_callable

    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    _receiver_service, build = _import(tmp_path, bundle)
    UNVERIFIABLE[case](build, code)
    _impostor(tmp_path, monkeypatch, code)
    reached = _guard_fallbacks(monkeypatch, code)
    sentinel.reset()

    with pytest.raises(ValueError) as refused:
        _resolve_executor_callable(code.reference, build, process_id="outside")

    message = str(refused.value)
    assert message.startswith("EXECUTOR_UNAVAILABLE"), message
    assert "outside_code/outside" in message, message
    assert sentinel.EXECUTED == []
    assert _plain_keys(code.name) == []
    assert reached == []


def test_the_loader_loads_a_faithful_copy_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from genesis.service import _resolve_executor_callable

    bundle, code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    _receiver_service, build = _import(tmp_path, bundle)
    _impostor(tmp_path, monkeypatch, code)
    reached = _guard_fallbacks(monkeypatch, code)
    sentinel.reset()

    first = _resolve_executor_callable(code.reference, build, process_id="outside")
    second = _resolve_executor_callable(code.reference, build, process_id="outside")

    name = _generated(code.reference, str(executor_code["outside"]["source_sha256"]))
    assert callable(first)
    assert first.__module__ == name
    assert second is first
    assert sentinel.EXECUTED.count(f"{code.name}:top") == 1, sentinel.EXECUTED
    assert f"{code.name}:impostor-top" not in sentinel.EXECUTED
    assert _plain_keys(code.name) == []
    assert reached == []


def test_two_threads_loading_a_faithful_copy_run_its_top_level_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from genesis.service import _resolve_executor_callable

    bundle, code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    _receiver_service, build = _import(tmp_path, bundle)
    _impostor(tmp_path, monkeypatch, code)
    reached = _guard_fallbacks(monkeypatch, code)
    name = _generated(code.reference, str(executor_code["outside"]["source_sha256"]))
    assert name not in sys.modules
    sentinel.reset()
    barrier = threading.Barrier(2)
    results: list[Any] = [None, None]
    errors: list[BaseException] = []

    def load(index: int) -> None:
        try:
            barrier.wait(timeout=10)
            results[index] = _resolve_executor_callable(code.reference, build, process_id="outside")
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=load, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == [], errors
    assert results[0] is not None and results[0] is results[1]
    assert results[0].__module__ == name
    assert sentinel.EXECUTED.count(f"{code.name}:top") == 1, sentinel.EXECUTED
    assert _plain_keys(code.name) == []
    assert reached == []


# -- criterion 7: two studies' same-named modules do not collide ----------------------


def test_two_studies_with_one_module_name_each_run_their_own_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = _unique("mod")
    bundles: dict[str, Path] = {}
    for label in ("A", "B"):
        root = tmp_path / f"outside-{label}"
        files = _write(root, {f"{name}.py": LABELLED_SOURCE.format(name=name, label=label)})
        monkeypatch.syspath_prepend(str(root))
        code = Outside(name, root, f"{name}:outside", files)
        source = _service(tmp_path, f"src-{label}")
        # The process ids differ so the two builds differ: identical builds
        # share one build hash, and a workspace records a build hash once.
        process_id = "outside" if label == "A" else "other"
        _outside_run(source, code, process_id=process_id, run_id=f"run-{label.lower()}")
        bundles[label] = _export(source, run_id=f"run-{label.lower()}")
        _remove(code)
    receiver = GenesisService(tmp_path / "receiver")
    for label, bundle in bundles.items():
        receiver.import_run(_place(receiver, bundle, f"bundle-{label}"))
    sentinel.reset()

    _full_replay(receiver, "run-a")
    after_first = list(sentinel.EXECUTED)
    _full_replay(receiver, "run-b")

    assert f"{name}:A" in after_first, after_first
    assert f"{name}:B" not in after_first, after_first
    assert f"{name}:B" in sentinel.EXECUTED[len(after_first) :], sentinel.EXECUTED
    generated = [k for k in _outside_keys() if k.endswith(f"_{name}")]
    assert len(generated) == 2, _outside_keys()
    assert _plain_keys(name) == []


# -- criterion 8: builds without the record and unlisted processes ---------------------


def test_a_compiled_build_loads_outside_code_from_sys_path_under_its_plain_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _service(tmp_path, "src-ws")
    code = _module(tmp_path, monkeypatch)

    _outside_run(source, code)

    assert code.name in sys.modules
    assert _under(getattr(sys.modules[code.name], "__file__", None), code.root)
    assert _outside_keys() == []


def test_package_code_in_a_restored_build_still_loads_from_the_closure(
    tmp_path: Path,
) -> None:
    source = _service(tmp_path, "src-ws")
    processes, entries = _repeatable_package()
    _completed(source, _build(source, processes, entries))
    bundle = _export(source, mode=ExportMode.REPRODUCIBILITY)
    receiver, build = _import(tmp_path, bundle)
    # The source run cached its closure module under the same digest-derived
    # name; dropping it makes the replay load the restored build's own copy.
    for key in [k for k in sys.modules if k.startswith("genesis_package_")]:
        sys.modules.pop(key, None)
    before = set(sys.modules)

    _full_replay(receiver)

    loaded = sorted(k for k in set(sys.modules) - before if k.startswith("genesis_package_"))
    assert loaded, "no package module was loaded by the replay"
    for key in loaded:
        assert _under(getattr(sys.modules[key], "__file__", None), build / "closure" / "code")
    assert _outside_keys() == []


def test_a_mixed_bundle_loads_only_its_listed_process_from_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from genesis.service import _executor_code_identity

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
    receiver, build = _import(tmp_path, bundle)
    _original_back(monkeypatch, gone)
    sentinel.reset()

    _full_replay(receiver)

    identity = _executor_code_identity(_processes(build), build)
    assert identity["second"]["source_sha256"] == _sha(gone.files[f"{gone.name}.py"])
    assert identity["outside"]["source_sha256"] == executor_code["outside"]["source_sha256"]
    assert gone.name in sys.modules
    assert _under(getattr(sys.modules[gone.name], "__file__", None), gone.root)
    assert not [k for k in _outside_keys() if k.endswith(f"_{gone.name}")], _outside_keys()
    name = _generated(kept.reference, str(executor_code["outside"]["source_sha256"]))
    assert name in sys.modules, _outside_keys()
    assert _under(getattr(sys.modules[name], "__file__", None), _copy_root(build, "outside"))
    assert _plain_keys(kept.name) == []
    assert f"{kept.name}:outside" in sentinel.EXECUTED, sentinel.EXECUTED
    assert f"{gone.name}:second" in sentinel.EXECUTED, sentinel.EXECUTED


# -- criterion 9: a re-export carries the restored copy (Issue #353) -------------------


def test_a_reexport_of_the_imported_run_carries_the_restored_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #353 reverses this part's pin: a re-export reads the restored copy,
    # never sys.path; tests/test_restored_outside_code_reexported.py covers it.
    bundle, code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, build = _import(tmp_path, bundle)
    assert _plain_keys(code.name) == []

    reexported = _export(receiver, name="re-export")

    entry = _manifest(reexported)["executor_code"]["outside"]
    assert entry["status"] == "carried", entry
    assert entry["source_sha256"] == executor_code["outside"]["source_sha256"], entry
    member = f"code/outside/outside/{code.name}.py"
    assert entry["paths"] == [member], entry
    assert (reexported / member).read_bytes() == (
        _copy_root(build, "outside") / f"{code.name}.py"
    ).read_bytes()
    reexecute = _reexecute(_manifest(reexported))
    assert reexecute["available"] is True, reexecute
    assert reexecute["missing"] == [], reexecute


# -- criterion 10: a replay writes nothing to the record or the copy -------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_replay_leaves_the_record_and_the_copy_as_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, _code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, build = _import(tmp_path, bundle)
    imported = _snapshot(build)

    _full_replay(receiver)

    assert _snapshot(build) == imported
    assert StudyCompiler.verify_build(build) is True


# -- criterion 11: the architecture page -----------------------------------------------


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


def test_the_import_bullet_no_longer_says_a_replay_reads_sys_path() -> None:
    bullet = _import_bullet()

    assert "A replay does not yet load the restored copy" not in bullet, bullet
    assert "it still reads outside code from `sys.path`" not in bullet, bullet


def test_the_import_bullet_states_a_listed_process_reads_its_copy_never_sys_path() -> None:
    sentences = _sentences(_import_bullet())

    stating = [
        s
        for s in sentences
        if RECORD in s
        and "outside_code/<process-id>/" in s
        and "sys.path" in s
        and re.search(r"\bnever\b|\bnot\b", s)
        and "identity" in s
        and "load" in s
    ]
    assert stating, "no sentence says the identity and loader read the copy, never sys.path"


def test_the_import_bullet_states_the_generated_module_name() -> None:
    assert "genesis_outside_<digest16>_<module>" in _import_bullet()


def test_the_import_bullet_states_an_absent_or_changed_copy_is_refused() -> None:
    sentences = _sentences(_import_bullet())

    stating = [
        s
        for s in sentences
        if "absent" in s
        and "changed" in s
        and "REPLAY_CODE_CHANGED" in s
        and "EXECUTOR_UNAVAILABLE" in s
    ]
    assert stating, "no sentence says an absent or changed copy is refused"
