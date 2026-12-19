"""A new run's manifest names only the extensions its build binds (Issue #355).

Design note T7, known gap 2: ``_build_run_manifest`` wrote
``manifest["extensions"]`` from every extension registered in the workspace,
so a reader of the record could not tell which extension ran. A new manifest
now records exactly the extensions bound by the build's ``processes.json``
(``executor.mode == "extension"`` and ``executor.extension_ref``), each as
``{id: {"version": ..., "integrity_hash": ...}}``, and no ``extensions`` key at
all when the build binds none. The reproducibility bundle copies that record.

Execution identity, stored manifests, resume and replay do not move.

Entry points: ``GenesisService.register_extension``, ``create_specification``,
``approve_specification``, ``compile_study``, ``create_run``, ``execute_run``,
``resume_run``, ``replay_run``, ``get_run`` and ``export_run``. The legacy pin
of criterion 6 stores a whole-registry record through
``persistence.attach_run_manifest``, the one way to hold a manifest frozen
before this change. The extensions are module-backed
(``tests/used_extension_executors.py``), so each carries a real code hash.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.private_documents import read_private

ROOT = Path(__file__).resolve().parents[1]
DESIGN_NOTE = ROOT / "docs" / "plans" / "2026-12-10-one-package-one-record-design.md"
ARCHITECTURE = ROOT / "docs" / "GENESIS_Architecture.md"

MODULE = "tests.used_extension_executors"
ALPHA = "ext-alpha"
BETA = "ext-beta"
GAMMA = "ext-gamma"
VERSIONS = {ALPHA: "1.2.0", BETA: "3.4.5", GAMMA: "0.9.1"}
ATTRS = {ALPHA: "alpha", BETA: "beta", GAMMA: "gamma"}


# -- helpers --------------------------------------------------------------------


def _register(service: GenesisService, extension_id: str) -> dict[str, Any]:
    from tests import used_extension_executors

    attr = ATTRS[extension_id]
    return service.register_extension(
        extension_id,
        getattr(used_extension_executors, attr),
        version=VERSIONS[extension_id],
        entry_point=f"{MODULE}:{attr}",
    )


def _process(process_id: str, extension_ref: str | None) -> dict[str, Any]:
    if extension_ref is None:
        return {
            "id": process_id,
            "executor": {"mode": "deterministic"},
            "context_policy": "public",
        }
    return {
        "id": process_id,
        "executor": {"mode": "extension", "extension_ref": extension_ref},
        "context_policy": "public",
    }


def _build(
    service: GenesisService, study_id: str, processes: list[dict[str, Any]]
) -> dict[str, Any]:
    payload = {
        "id": study_id,
        "title": "used extensions",
        "processes": processes,
        "theory": {"theory_family": "exploratory"},
        "domain": {},
        "protocol": {"time_model": {"type": "rounds", "end": 2}},
        "outcomes": [],
        "models": [],
    }
    draft = service.create_specification(payload)
    service.approve_specification(study_id, draft["version"], "researcher")
    return service.compile_study(None, f"builds/{study_id}", specification_id=study_id)


def _run(
    service: GenesisService, run_id: str, study_id: str, compiled: dict[str, Any]
) -> dict[str, Any]:
    service.create_run({"id": run_id, "study_id": study_id, "build": compiled["path"]})
    result = service.execute_run(run_id)
    assert result["status"] == "completed", result
    return service.get_run(run_id)


def _entry(registered: dict[str, Any]) -> dict[str, Any]:
    return {"version": registered["version"], "integrity_hash": registered["integrity_hash"]}


@pytest.fixture
def service(tmp_path: Path):
    svc = GenesisService(tmp_path / "workspace")
    try:
        yield svc
    finally:
        svc.close()


def _alpha_run(service: GenesisService) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    registered = {ext: _register(service, ext) for ext in (ALPHA, BETA)}
    compiled = _build(service, "alpha-study", [_process("probe", ALPHA)])
    run = _run(service, "alpha-run", "alpha-study", compiled)
    return run, registered


def _extension_records(value: Any) -> list[Any]:
    """Every value held under an ``extensions`` key, at any depth."""
    found: list[Any] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "extensions":
                found.append(item)
            found.extend(_extension_records(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_extension_records(item))
    return found


# -- the record -------------------------------------------------------------------


def test_only_the_bound_extension_is_recorded(service: GenesisService) -> None:
    """Criterion 1: an unused registered extension stays out of the manifest."""
    run, registered = _alpha_run(service)

    assert registered[ALPHA]["integrity_hash"] != registered[BETA]["integrity_hash"]
    assert run["manifest"]["extensions"] == {ALPHA: _entry(registered[ALPHA])}


def test_no_extensions_key_when_no_extension_is_bound(service: GenesisService) -> None:
    """Criterion 2: a build binding no extension records no ``extensions`` key."""
    for ext in (ALPHA, BETA):
        _register(service, ext)
    compiled = _build(service, "plain-study", [_process("step", None)])
    run = _run(service, "plain-run", "plain-study", compiled)

    assert "extensions" not in run["manifest"], run["manifest"].get("extensions")


def test_reproducibility_bundle_names_only_the_bound_extension(
    service: GenesisService,
) -> None:
    """Criterion 3: the exported run manifest names neither ``b``'s id nor its hash."""
    _, registered = _alpha_run(service)
    beta_hash = registered[BETA]["integrity_hash"]

    paths = service.export_run("alpha-run", "exports/alpha-bundle", mode="reproducibility")

    # A run manifest's record is a mapping of extension ids. protocol.json
    # holds its own ``extensions`` entries (a list and an empty mapping),
    # which are not run records; they must still name no unused extension.
    records: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        if path.suffix != ".json" or not path.is_file():
            continue
        text = path.read_text()
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            continue
        found = [item for item in _extension_records(document) if isinstance(item, dict)]
        if found:
            assert beta_hash not in text, f"{path.name} names the unused extension's hash"
            records[path.name] = found

    expected = {ALPHA: _entry(registered[ALPHA])}
    assert records.get("run_manifest.json") == [expected], records.get("run_manifest.json")
    # Wherever else a mapping record appears, it names no extension but ``a``.
    for name, found in records.items():
        for record in found:
            assert BETA not in record, (name, record)
            assert set(record) <= {ALPHA}, (name, record)


def test_two_bound_extensions_are_both_recorded(service: GenesisService) -> None:
    """Criterion 4: every bound extension is recorded, and only those."""
    registered = {ext: _register(service, ext) for ext in (ALPHA, BETA, GAMMA)}
    compiled = _build(
        service,
        "pair-study",
        [_process("first", ALPHA), _process("second", GAMMA)],
    )
    run = _run(service, "pair-run", "pair-study", compiled)

    assert run["manifest"]["extensions"] == {
        ALPHA: _entry(registered[ALPHA]),
        GAMMA: _entry(registered[GAMMA]),
    }


# -- nothing else moves -----------------------------------------------------------


def test_execution_identity_ignores_unused_extensions(tmp_path: Path) -> None:
    """Criterion 5 (pin): an unused registered extension moves no execution digest."""
    manifests = []
    for name, extensions in (("with-beta", (ALPHA, BETA)), ("without-beta", (ALPHA,))):
        svc = GenesisService(tmp_path / name)
        try:
            for ext in extensions:
                _register(svc, ext)
            compiled = _build(svc, "alpha-study", [_process("probe", ALPHA)])
            manifests.append(_run(svc, "alpha-run", "alpha-study", compiled)["manifest"])
        finally:
            svc.close()

    with_beta, without_beta = manifests
    assert with_beta["execution"] == without_beta["execution"]
    assert with_beta.get("executor_code_digest") == without_beta.get("executor_code_digest")


def test_stored_whole_registry_record_is_untouched(service: GenesisService) -> None:
    """Criterion 6 (pin): a manifest frozen before the change keeps its record."""
    registered = {ext: _register(service, ext) for ext in (ALPHA, BETA)}
    compiled = _build(service, "alpha-study", [_process("probe", ALPHA)])
    service.create_run({"id": "legacy", "study_id": "alpha-study", "build": compiled["path"]})

    # The manifest as a run frozen before #355 holds it: the whole registry.
    legacy = service._build_run_manifest(service.get_run("legacy"))
    legacy["extensions"] = {ext: _entry(registered[ext]) for ext in (ALPHA, BETA)}
    service.persistence.attach_run_manifest("legacy", copy.deepcopy(legacy))
    stored = copy.deepcopy(service.get_run("legacy")["manifest"])
    assert stored["extensions"] == legacy["extensions"]

    run = service.get_run("legacy")
    service.transition_run("legacy", "paused", run["version"])
    assert service.get_run("legacy")["manifest"] == stored

    result = service.execute_run("legacy")
    assert result["status"] == "completed", result
    assert service.get_run("legacy")["manifest"] == stored

    replay = service.replay_run("legacy", mode=ReplayMode.FULL)
    assert replay["run_id"] != "legacy"
    assert service.get_run("legacy")["manifest"] == stored


def test_stored_whole_registry_record_survives_resume_run(service: GenesisService) -> None:
    """Criterion 6 (pin): ``resume_run`` of a paused legacy run keeps its record."""
    registered = {ext: _register(service, ext) for ext in (ALPHA, BETA)}
    compiled = _build(service, "alpha-study", [_process("probe", ALPHA)])
    service.create_run({"id": "legacy", "study_id": "alpha-study", "build": compiled["path"]})

    legacy = service._build_run_manifest(service.get_run("legacy"))
    legacy["extensions"] = {ext: _entry(registered[ext]) for ext in (ALPHA, BETA)}
    service.persistence.attach_run_manifest("legacy", copy.deepcopy(legacy))
    stored = copy.deepcopy(service.get_run("legacy")["manifest"])

    run = service.get_run("legacy")
    service.transition_run("legacy", "paused", run["version"])
    result = service.resume_run("legacy")
    assert result["status"] == "completed", result
    assert service.get_run("legacy")["manifest"] == stored


# -- documentation ------------------------------------------------------------------


def _section(text: str, heading_fragment: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.lstrip().startswith("#") and heading_fragment in line:
            level = len(line) - len(line.lstrip("#"))
            body = []
            for following in lines[index + 1 :]:
                stripped = following.lstrip()
                if stripped.startswith("#"):
                    depth = len(stripped) - len(stripped.lstrip("#"))
                    if depth <= level:
                        break
                body.append(following)
            return "\n".join(body)
    raise AssertionError(f"no heading containing {heading_fragment!r}")


def _numbered_items(section: str) -> dict[int, str]:
    import re

    items: dict[int, str] = {}
    current: int | None = None
    for line in section.splitlines():
        match = re.match(r"^(\d+)\.\s", line)
        if match:
            current = int(match.group(1))
            items[current] = line
        elif current is not None and line.strip() and line.startswith((" ", "\t")):
            items[current] += "\n" + line
        elif current is not None and not line.strip():
            continue
        elif current is not None:
            current = None
    return items


def test_design_note_closes_gap_two_only() -> None:
    """Criterion 7: known gap 2 is closed by #355; gap 3 is closed by #357, not #355."""
    text = read_private(DESIGN_NOTE)
    gaps = _numbered_items(_section(text, "Known gaps"))

    assert sorted(gaps)[:6] == [1, 2, 3, 4, 5, 6], sorted(gaps)
    assert "**Closed**" in gaps[2] and "#355" in gaps[2], gaps[2]
    assert "**Closed**" in gaps[3] and "#357" in gaps[3], gaps[3]
    assert "**Open**" not in gaps[3], gaps[3]


def test_design_note_t7_first_gap_is_closed() -> None:
    """Criterion 7: T7's first known-gap bullet is stated as closed by #355."""
    text = read_private(DESIGN_NOTE)
    t7 = _section(text, "T7")
    marker = t7.find("Known gaps in this rule")
    assert marker != -1, "T7 has no 'Known gaps in this rule' list"
    bullets = [
        line for line in t7[marker:].splitlines()[1:] if line.lstrip().startswith(("- ", "* "))
    ]
    assert bullets, "T7's known-gap list is empty"
    assert "#355" in bullets[0] and "losed" in bullets[0], bullets[0]


def test_architecture_run_row_names_used_extensions() -> None:
    """Criterion 8: the Run provenance row records used extensions only."""
    text = read_private(ARCHITECTURE)
    rows = [line for line in text.splitlines() if line.lstrip().startswith("| Run")]
    assert rows, "no Run row in the architecture page"
    assert any("used extension versions + code integrity hashes" in row for row in rows), rows
