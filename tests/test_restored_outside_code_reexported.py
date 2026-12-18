"""A re-export of an imported run carries the restored outside code again (Issue #353).

Slice ``restored-outside-code-reexported``, the last of three parts of
``bundle-outside-code-replayed``, milestone ``one-package-one-record``; design
note rule T11, decision d113, and the approved refusal d133.

For a process the restored build's ``outside_code.json`` lists, a
reproducibility re-export reads the code only from
``<build>/outside_code/<process-id>/``: it is ``carried`` again under
``code/outside/<process-id>/`` when the copy's digest equals the run's recorded
``source_sha256``, and otherwise named ``missing`` (``not_located`` for an
absent copy, ``digest_differs`` for a changed one). ``sys.path`` is never read
for it, and nothing is imported. An unreadable record refuses the export with
``EXECUTOR_UNAVAILABLE``. The ``reexecute`` capability of a reproducibility
bundle counts carried outside code as carried: only ``missing`` entries
withhold it, each as ``executor_code:<process-id>``, and the bare
``executor_code`` token no longer appears in a reproducibility bundle.

At cb45a7d a re-export walks ``sys.path`` only and a carried outside entry adds
the bare token, so the tests of criteria 1, 2, 3, 4, 6, 7, 8 and 12 fail there
on the assertion that states the new behaviour. The tests of criteria 5, 9 and
10, and the unchanged-gap checks of 12, pin behaviour the base already has.

The entry points are the ones the Issue names: ``export_run`` with
``ExportMode.REPRODUCIBILITY`` (and ``EXPLORATION``), ``import_run``,
``replay_run`` with ``ReplayMode.FULL``, ``verify_bundle_manifest``,
``evaluate_capabilities``, the published bundle's files and the restored
build's files. ``genesis.service._locate_module_source`` is patched to fail a
test that reaches it for a listed process's module. The outside code and
bundles come from the helpers of ``tests/test_bundle_carries_study_code.py``,
``tests/test_bundle_outside_code_restored.py`` and
``tests/test_restored_outside_code_loaded.py``. No provider is called.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.evidence import ExportMode, evaluate_capabilities, verify_bundle_manifest
from genesis.service import GenesisService
from tests import bundle_code_executors as sentinel
from tests import conformance_executors as log
from tests.test_bundle_carries_study_code import (
    EXISTING_OMISSIONS,
    PREFIX,
    SOURCE,
    Outside,
    _assert_named_missing,
    _completed,
    _export,
    _manifest,
    _module,
    _omission,
    _outside_build,
    _outside_members,
    _outside_run,
    _place,
    _record,
    _reexecute,
    _refuse_network,
    _remove,
    _service,
)
from tests.test_bundle_outside_code_restored import _bundle_of, _import
from tests.test_restored_outside_code_loaded import (
    CHANGES,
    KINDS,
    OUTSIDE,
    RECORD,
    _copy_root,
    _full_replay,
    _impostor,
    _original_back,
    _outside_keys,
    _plain_keys,
    _snapshot,
)

ROOT = Path(__file__).resolve().parents[1]
REEXPORT = "re-export"
DESIGN_NOTE = Path("docs") / "plans" / "2026-12-10-one-package-one-record-design.md"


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


def _reexport(receiver: GenesisService, name: str = REEXPORT) -> Path:
    """``receiver.export_run(SOURCE, <new destination>, mode=REPRODUCIBILITY)``."""
    return _export(receiver, name=name, mode=ExportMode.REPRODUCIBILITY)


def _guard_locate(monkeypatch: pytest.MonkeyPatch, code: Outside) -> list[str]:
    """Make ``_locate_module_source`` fail the test if reached for ``code``'s module."""
    import genesis.service as service_module

    reached: list[str] = []
    real = service_module._locate_module_source

    def locate(module_name: str) -> Any:
        if module_name == code.name or module_name.startswith(f"{code.name}."):
            reached.append(module_name)
            raise AssertionError(f"_locate_module_source reached for {module_name}")
        return real(module_name)

    monkeypatch.setattr(service_module, "_locate_module_source", locate)
    return reached


def _no_bare_token(manifest: dict[str, Any]) -> None:
    """No capability of a reproducibility bundle lists the bare ``executor_code`` token."""
    for capability in manifest["capabilities"]:
        assert "executor_code" not in capability["missing"], capability


def _code_tokens(manifest: dict[str, Any]) -> list[str]:
    return sorted(t for t in _reexecute(manifest)["missing"] if t.startswith("executor_code"))


def _no_study_code_omission(manifest: dict[str, Any]) -> None:
    named = [o for o in manifest["omissions"] if o.startswith("study code for process")]
    assert named == [], manifest["omissions"]


def _expected_members(kind: str, code: Outside, process_id: str) -> list[str]:
    tails = {
        "module": [f"{code.name}.py"],
        "package": [f"{code.name}/{t}" for t in ("__init__.py", "impl.py", "inner/deep.py")],
        "dotted": [f"{code.name}/sub.py"],
    }[kind]
    return sorted(f"code/outside/{process_id}/{tail}" for tail in tails)


def _mixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Outside, Outside, dict[str, Any]]:
    """The mixed run: ``outside`` carried, ``second`` ``not_located``; both then removed."""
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
    return bundle, kept, gone, executor_code


def _no_staging_beside(destination: Path) -> None:
    left = sorted(p.name for p in destination.parent.iterdir() if p.name.startswith("."))
    assert not [n for n in left if n.startswith(f".{destination.name}.")], left


# -- criterion 1: the copy is carried again -------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_reexport_carries_the_restored_copy_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, code, process_id, executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, build = _import(tmp_path, bundle)
    assert _plain_keys(code.name) == []

    reexported = _reexport(receiver)

    manifest = _manifest(reexported)
    entry = _record(manifest)[process_id]
    assert entry["status"] == "carried", entry
    assert entry["location"] == "outside", entry
    assert entry["reference"] == executor_code[process_id]["reference"] == code.reference
    assert entry["source_sha256"] == executor_code[process_id]["source_sha256"], entry
    expected = _expected_members(kind, code, process_id)
    assert entry["paths"] == expected, entry
    assert _outside_members(reexported) == expected
    for member in expected:
        restored = _copy_root(build, process_id) / member.removeprefix(
            f"code/outside/{process_id}/"
        )
        assert (reexported / member).read_bytes() == restored.read_bytes(), member
        assert (reexported / member).read_bytes() == (bundle / member).read_bytes(), member
    assert entry == _record(_manifest(bundle))[process_id]
    verify_bundle_manifest(reexported)
    _no_study_code_omission(manifest)


# -- criterion 2: sys.path is not read for a listed process ---------------------------


def test_an_impostor_on_sys_path_is_not_carried_by_the_reexport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, build = _import(tmp_path, bundle)
    impostor = _impostor(tmp_path, monkeypatch, code) / f"{code.name}.py"
    reached = _guard_locate(monkeypatch, code)

    reexported = _reexport(receiver)

    entry = _record(_manifest(reexported))["outside"]
    assert entry["status"] == "carried", entry
    member = f"code/outside/outside/{code.name}.py"
    assert entry["paths"] == [member], entry
    assert entry["source_sha256"] == executor_code["outside"]["source_sha256"]
    copy = _copy_root(build, "outside") / f"{code.name}.py"
    assert (reexported / member).read_bytes() == copy.read_bytes()
    impostor_bytes = impostor.read_bytes()
    holding = [
        p.relative_to(reexported).as_posix()
        for p in reexported.rglob("*")
        if p.is_file() and p.read_bytes() == impostor_bytes
    ]
    assert holding == [], holding
    assert reached == []


def _copy_deleted(build: Path, code: Outside) -> None:
    (_copy_root(build, "outside") / f"{code.name}.py").unlink()


def _reference_edited(build: Path, code: Outside) -> None:
    record = json.loads((build / RECORD).read_text())
    record["outside"]["reference"] = f"{code.name}:second"
    (build / RECORD).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


ABSENT = {"copy-deleted": _copy_deleted, "reference-edited": _reference_edited}


@pytest.mark.parametrize("case", list(ABSENT))
def test_an_absent_copy_is_named_not_located_not_taken_from_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, build = _import(tmp_path, bundle)
    ABSENT[case](build, code)
    _original_back(monkeypatch, code)
    reached = _guard_locate(monkeypatch, code)

    reexported = _reexport(receiver)

    manifest = _manifest(reexported)
    _assert_named_missing(manifest, "outside", code.reference, "not_located")
    assert not (reexported / "code" / "outside" / "outside").exists(), _outside_members(reexported)
    assert _omission("outside", code.reference, "not_located") in manifest["omissions"]
    assert "executor_code:outside" in _reexecute(manifest)["missing"]
    _no_bare_token(manifest)
    assert reached == []


# -- criterion 3: a changed copy is named, not carried --------------------------------


@pytest.mark.parametrize("case", list(CHANGES))
def test_a_changed_copy_is_named_digest_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    kind, change = CHANGES[case]
    bundle, code, process_id, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, build = _import(tmp_path, bundle)
    change(build, code)
    # The faithful original is on sys.path too: a changed copy is never replaced.
    _original_back(monkeypatch, code)
    reached = _guard_locate(monkeypatch, code)

    reexported = _reexport(receiver)

    manifest = _manifest(reexported)
    _assert_named_missing(manifest, process_id, code.reference, "digest_differs")
    assert not (reexported / "code" / "outside" / process_id).exists(), _outside_members(reexported)
    assert f"executor_code:{process_id}" in _reexecute(manifest)["missing"]
    _no_bare_token(manifest)
    assert reached == []


# -- criterion 4: an unreadable record refuses the export ------------------------------


def _record_a_list(build: Path, _code: Outside) -> None:
    (build / RECORD).write_text("[]\n")


def _entry_a_string(build: Path, _code: Outside) -> None:
    record = json.loads((build / RECORD).read_text())
    record["outside"] = "not an entry"
    (build / RECORD).write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


UNREADABLE = {"record-a-list": _record_a_list, "entry-a-string": _entry_a_string}


@pytest.mark.parametrize("case", list(UNREADABLE))
def test_an_unreadable_record_refuses_the_reexport_and_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, build = _import(tmp_path, bundle)
    UNREADABLE[case](build, code)
    _original_back(monkeypatch, code)
    destination = receiver.workspace / "exports" / REEXPORT

    with pytest.raises(ValueError) as refused:
        receiver.export_run(SOURCE, f"exports/{REEXPORT}", mode=ExportMode.REPRODUCIBILITY)

    message = str(refused.value)
    assert message.startswith("EXECUTOR_UNAVAILABLE"), message
    assert not destination.exists()
    if destination.parent.is_dir():
        _no_staging_beside(destination)


# -- criterion 5: the re-export imports nothing and writes nothing (pin) ---------------


@pytest.mark.parametrize("kind", ["module", "package"])
def test_the_reexport_imports_nothing_and_leaves_the_build_as_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, code, _process, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, build = _import(tmp_path, bundle)
    imported = _snapshot(build)
    sentinel.reset()
    before = set(sys.modules)
    real_import_module = importlib.import_module
    refused: list[str] = []

    def guarded(name: str, package: str | None = None) -> Any:
        if name == code.name or name.startswith((f"{code.name}.", OUTSIDE)):
            refused.append(name)
            raise AssertionError(f"the re-export imported {name}")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", guarded)

    _reexport(receiver)

    assert refused == []
    assert sentinel.EXECUTED == []
    new = {
        key
        for key in set(sys.modules) - before
        if key == code.name or key.startswith((f"{code.name}.", OUTSIDE))
    }
    assert new == set(), new
    assert _snapshot(build) == imported


# -- criterion 6: a carried outside entry no longer withholds reexecute ----------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_first_export_with_carried_outside_code_offers_reexecute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, _code, process_id, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)

    manifest = _manifest(bundle)

    assert _record(manifest)[process_id]["status"] == "carried"
    reexecute = _reexecute(manifest)
    assert reexecute["available"] is True, reexecute
    assert reexecute["missing"] == [], reexecute
    _no_bare_token(manifest)


@pytest.mark.parametrize("kind", KINDS)
def test_a_reexport_with_carried_outside_code_offers_reexecute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    bundle, _code, process_id, _executor_code = _bundle_of(tmp_path, monkeypatch, kind)
    receiver, _build = _import(tmp_path, bundle)

    manifest = _manifest(_reexport(receiver))

    assert _record(manifest)[process_id]["status"] == "carried"
    reexecute = _reexecute(manifest)
    assert reexecute["available"] is True, reexecute
    assert reexecute["missing"] == [], reexecute
    _no_bare_token(manifest)


# -- criterion 7: only missing entries withhold reexecute, by name ---------------------


def test_the_mixed_first_export_names_only_the_missing_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, _kept, gone, _executor_code = _mixed(tmp_path, monkeypatch)

    manifest = _manifest(bundle)

    assert _record(manifest)["outside"]["status"] == "carried"
    _assert_named_missing(manifest, "second", f"{gone.name}:second", "not_located")
    assert _code_tokens(manifest) == ["executor_code:second"], _reexecute(manifest)
    _no_bare_token(manifest)


def test_the_reexport_of_a_mixed_bundle_carries_outside_and_names_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, kept, gone, executor_code = _mixed(tmp_path, monkeypatch)
    receiver, build = _import(tmp_path, bundle)
    reached = _guard_locate(monkeypatch, kept)

    reexported = _reexport(receiver)

    manifest = _manifest(reexported)
    entry = _record(manifest)["outside"]
    assert entry["status"] == "carried", entry
    member = f"code/outside/outside/{kept.name}.py"
    assert entry["paths"] == [member], entry
    assert entry["source_sha256"] == executor_code["outside"]["source_sha256"]
    assert (reexported / member).read_bytes() == (
        _copy_root(build, "outside") / f"{kept.name}.py"
    ).read_bytes()
    _assert_named_missing(manifest, "second", f"{gone.name}:second", "not_located")
    assert _outside_members(reexported) == [member]
    assert _code_tokens(manifest) == ["executor_code:second"], _reexecute(manifest)
    _no_bare_token(manifest)
    assert reached == []


# -- criterion 8: the carried re-export is usable --------------------------------------


def test_a_third_workspace_imports_and_replays_the_reexport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, code, _process, executor_code = _bundle_of(tmp_path, monkeypatch, "module")
    receiver, _build = _import(tmp_path, bundle)
    reexported = _reexport(receiver)
    third = GenesisService(tmp_path / "third")

    third.import_run(_place(third, reexported, "from-receiver"))

    build = third.workspace / str(third.get_run(SOURCE)["build"])
    restored = f"outside_code/outside/{code.name}.py"
    assert (build / restored).is_file(), sorted(p.name for p in build.iterdir())
    assert (build / restored).read_bytes() == code.files[f"{code.name}.py"]
    assert json.loads((build / RECORD).read_text()) == {
        "outside": {
            "reference": code.reference,
            "source_sha256": executor_code["outside"]["source_sha256"],
            "paths": [restored],
        }
    }
    assert _plain_keys(code.name) == []
    for key in _outside_keys():
        sys.modules.pop(key, None)
    sentinel.reset()

    _full_replay(third)

    assert f"{code.name}:outside" in sentinel.EXECUTED, sentinel.EXECUTED


# -- criterion 9: unlisted processes and compiled builds (pin) -------------------------


def test_a_compiled_build_export_still_carries_outside_code_from_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    executor_code = _outside_run(service, code)

    bundle = _export(service)

    member = f"code/outside/outside/{code.name}.py"
    assert _record(_manifest(bundle))["outside"] == {
        "location": "outside",
        "paths": [member],
        "reference": code.reference,
        "source_sha256": executor_code["outside"]["source_sha256"],
        "status": "carried",
    }
    assert (bundle / member).read_bytes() == code.files[f"{code.name}.py"]
    assert _outside_members(bundle) == [member]


def test_an_unlisted_process_of_a_restored_build_is_still_located_on_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle, _kept, gone, executor_code = _mixed(tmp_path, monkeypatch)
    receiver, _build = _import(tmp_path, bundle)
    _original_back(monkeypatch, gone)

    reexported = _reexport(receiver)

    member = f"code/outside/second/{gone.name}.py"
    entry = _record(_manifest(reexported))["second"]
    assert entry == {
        "location": "outside",
        "paths": [member],
        "reference": f"{gone.name}:second",
        "source_sha256": executor_code["second"]["source_sha256"],
        "status": "carried",
    }
    assert (reexported / member).read_bytes() == gone.files[f"{gone.name}.py"]


# -- criterion 10: exploration bundles are unchanged (pin) -----------------------------


# The exploration capabilities of the module run at cb45a7d.
EXPLORATION_CAPABILITIES = [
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
        "missing": ["build", "outcomes"],
        "reason": "the build (outcome plan) or stored outcomes are missing",
    },
    {
        "available": False,
        "capability": "reexecute",
        "missing": ["build", "executor_code"],
        "reason": "executable build, package closure, or the study code the run ran is missing",
    },
    {
        "available": False,
        "capability": "replay_recorded",
        "missing": ["build"],
        "reason": "recorded outputs or build are missing",
    },
    {
        "available": False,
        "capability": "branch_at_checkpoint",
        "missing": ["build", "checkpoint_evidence"],
        "reason": (
            "no bundle carries checkpoint payloads, so branching from one is "
            "not offered by any export"
        ),
    },
]


def test_an_exploration_export_keeps_its_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    code = _module(tmp_path, monkeypatch)
    _outside_run(service, code)

    bundle = _export(service, name="explore", mode=ExportMode.EXPLORATION)

    manifest = _manifest(bundle)
    assert manifest["capabilities"] == EXPLORATION_CAPABILITIES
    assert "executor_code" not in manifest, sorted(manifest)
    assert manifest["omissions"] == EXISTING_OMISSIONS


def test_evaluate_capabilities_still_withholds_reexecute_for_the_bare_token() -> None:
    found = evaluate_capabilities(
        has_build=True,
        has_closure=True,
        has_recorded_outputs=True,
        has_checkpoint_evidence=False,
        has_outcomes=True,
        has_executor_code=False,
    )

    reexecute = next(c for c in found if c["capability"] == "reexecute")
    assert reexecute["available"] is False, reexecute
    assert "executor_code" in reexecute["missing"], reexecute


# -- criterion 12: the pages -----------------------------------------------------------


def _docs() -> Path:
    pages = ROOT / "docs"
    if not pages.is_dir():
        pytest.skip("docs/ is not in this checkout")
    return pages


def _export_bullet() -> str:
    text = (_docs() / "GENESIS_Architecture.md").read_text()
    matches = re.findall(r"^- \*\*Export:\*\*.*$", text, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one **Export:** bullet, found {len(matches)}"
    return str(matches[0])


def _sentences(text: str) -> list[str]:
    # A period followed by whitespace ends a sentence; ``outside_code.json`` does not.
    return re.split(r"\.\s+", text)


def test_the_export_bullet_no_longer_states_the_bare_token_rule() -> None:
    bullet = _export_bullet()

    assert "stays unavailable while the run has outside code" not in bullet, bullet
    assert "bare `executor_code` token" not in bullet, bullet
    assert "cannot yet load" not in bullet, bullet


def test_the_export_bullet_states_a_listed_process_is_read_from_its_copy() -> None:
    stating = [
        s
        for s in _sentences(_export_bullet())
        if RECORD in s
        and "outside_code/<process-id>/" in s
        and "sys.path" in s
        and re.search(r"\bnever\b|\bnot\b", s)
    ]
    assert stating, "no sentence says a listed process is read from its copy, never sys.path"


def test_the_export_bullet_names_an_absent_or_changed_copy() -> None:
    stating = [
        s
        for s in _sentences(_export_bullet())
        if "absent" in s and "not_located" in s and "changed" in s and "digest_differs" in s
    ]
    assert stating, "no sentence names an absent copy not_located and a changed one digest_differs"


def test_the_export_bullet_states_only_missing_entries_withhold_reexecute() -> None:
    stating = [
        s
        for s in _sentences(_export_bullet())
        if "reexecute" in s
        and re.search(r"\bonly\b", s)
        and "missing" in s
        and "executor_code:<process-id>" in s
    ]
    assert stating, "no sentence says reexecute is withheld only by missing entries, by name"


def test_the_readme_provenance_bullet_says_carried_code_travels_on() -> None:
    readme = (ROOT / "README.md").read_text()
    match = re.search(r"^- \*\*Immutability and provenance\.\*\*.*$", readme, flags=re.MULTILINE)
    assert match, "no Immutability and provenance bullet"
    bullet = match.group(0)
    stating = [
        s
        for s in _sentences(bullet)
        if "restored" in s
        and "import" in s
        and "replay" in s
        and "fresh workspace" in s
        and "re-export" in s
    ]
    assert stating, bullet


def _note() -> str:
    return (_docs() / DESIGN_NOTE.relative_to("docs")).read_text()


def _section(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin + len(start))]


def _t11() -> str:
    return _section(_note(), "## T11.", "## T12.")


def test_t11_no_longer_says_the_bundle_does_not_do_this() -> None:
    assert "Today the bundle does not do this." not in _t11()


def test_t11_states_what_the_code_does_now() -> None:
    paragraphs = [p for p in _t11().split("\n\n") if not p.startswith("**The known gap")]
    stating = [
        p
        for p in paragraphs
        if "export" in p
        and re.search(r"\bcarr", p)
        and "missing" in p
        and "import" in p
        and "verif" in p
        and "restor" in p
        and "replay" in p
        and "re-export" in p
        and "reexecute" in p
        and re.search(r"\bonly\b", p)
    ]
    assert stating, "no T11 paragraph states the export, import, replay, re-export and reexecute"


def test_the_layout_unknown_is_replaced_by_the_settled_layout() -> None:
    note = _note()

    assert "The exact bundle member layout for carried outside code" not in note
    stating = [
        p
        for p in re.split(r"\n\s*\n|\n- ", note)
        if "settled" in p
        and "code/outside/<process-id>/" in p
        and "outside_code/<process-id>/" in p
        and RECORD in p
    ]
    assert stating, "no paragraph states the settled layout"


def _known_gap(number: int) -> str:
    gaps = _section(_note(), "## Known gaps", "## README Objectives")
    matches = re.findall(rf"^{number}\. .*$", gaps, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one known gap {number}, found {len(matches)}"
    return str(matches[0])


def test_known_gap_5_is_closed_naming_its_slices() -> None:
    gap = _known_gap(5)

    assert "**Closed**" in gap, gap
    assert "**Open**" not in gap, gap
    for issue in ("#347", "#349", "#351", "#353"):
        assert issue in gap, issue


def test_known_gap_1_and_the_t11_known_gap_stay_open() -> None:
    gap = _known_gap(1)
    assert gap.startswith(
        "1. **The source hash does not cover modules that the named module imports.**"
    ), gap
    assert "**Open**" in gap, gap
    assert "**Closed**" not in gap, gap
    assert (
        "**The known gap, stated:** the recorded hash covers the named module file, or the "
        "files of the named package, and not the modules they import. A declaration lists its "
        "imports (T4), but neither the hash nor the bundle is transitive today. The gap stays "
        "open until later work hashes the import closure or verifies the declared imports; this "
        "note does not claim otherwise, and the bundle's copy is a copy of the named file or "
        "package, not of its imports."
    ) in _t11()
