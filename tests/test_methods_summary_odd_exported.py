"""Every exported bundle's ``methods.json`` carries the ODD summary and the
package's provenance (Issue #379).

Slice `methods-summary-odd-exported`, part three of `methods-summary-odd`;
design note T9. The entry point is ``GenesisService.export_run(run_id, output,
mode=...)`` in both ``exploration`` and ``reproducibility`` modes, and the
bundle's ``methods.json`` is read back from disk. ``methods.json`` gains:

- ``odd``: ``odd_summary(run, build_path)`` for the exported run, compared here
  with the real producer's output passed through ``json.loads(json.dumps(...))``;
- ``package_provenance``: the run manifest's frozen label, key for key (or
  ``{"imported_without_elicitation_record": "unknown"}`` when the manifest holds
  no mapping), plus ``approved_stages`` read from the workspace's elicitation
  session store, with ``"unknown"`` for what cannot be read.

Every key ``methods.json`` had before keeps its value, and no export that
succeeds on the base is refused.

``genesis.methods_summary`` is imported inside each test body. No test opens a
network connection or calls a provider: elicitation uses the scripted provider
of the existing approval tests, every executor is a test override or a scripted
provider, and ``GENESIS_INTENT_CHECK`` is ``0``.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis.analysis import AnalysisExporter
from genesis.evidence import ExportMode, verify_bundle_manifest
from genesis.service import GenesisService
from tests.test_methods_summary_odd import (
    ENDPOINT_SENTINEL,
    KEY_VARIABLE_SENTINEL,
    PACKAGE_STUDY,
    PROMPT_SENTINEL,
    RAISING_RULES,
    _code_process,
    _compile,
    _core,
    _entry,
    _mixed,
    _package,
)
from tests.test_methods_summary_odd_elements import CLICKBAIT, CLICKBAIT_CAP, CLICKBAIT_CONDITION
from tests.test_package_provenance_frozen import (
    STAGES,
    _approve_stage,
    _open,
    _start,
    _write_provenance,
)
from tests.test_package_provenance_run_manifests import (
    STUDY_ID,
    _create_and_run,
    _imported_build,
    _path_build,
    _rewrite_build_record,
    _run,
)

KEY = "package_provenance"
LABEL = "imported_without_elicitation_record"
NEW_KEYS = {"odd", KEY}
LEGACY_KEYS = {
    "run_id",
    "engine",
    "study_id",
    "build_hash",
    "genesis_version",
    "condition",
    "replication",
    "seeds",
    "models",
    "processes",
    "stopped_by",
    "pauses",
}
UNKNOWN_PROVENANCE = {LABEL: "unknown", "approved_stages": "unknown"}
MODES = [ExportMode.EXPLORATION, ExportMode.REPRODUCIBILITY]
ELICITED_SPEC = "elicited-study"
PURPOSE = "Purpose"
SUBMODELS = "Submodels"


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules":
            sys.modules.pop(name, None)


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GenesisService]:
    svc = _open(tmp_path / "workspace", monkeypatch)
    try:
        yield svc
    finally:
        svc.close()


def _odd(run: dict[str, Any], build_path: Path | None) -> dict[str, Any]:
    """The real producer's output, as JSON would carry it."""
    from genesis.methods_summary import odd_summary

    return json.loads(json.dumps(odd_summary(run, build_path)))


_EXPORTS = {"count": 0}


def _export(service: GenesisService, run_id: str, mode: str) -> Path:
    _EXPORTS["count"] += 1
    bundle = service.workspace / "exports" / f"{run_id}-{mode}-{_EXPORTS['count']}"
    service.export_run(run_id, bundle, mode=mode)
    return bundle


def _methods(bundle: Path) -> dict[str, Any]:
    return json.loads((bundle / "methods.json").read_text())


def _build_of(service: GenesisService, run: dict[str, Any]) -> Path | None:
    ref = run.get("build") or run.get("build_path")
    return service.resolve_path(ref) if ref else None


def _store_path(service: GenesisService) -> Path:
    return service.workspace / ".genesis" / "elicitation-sessions.json"


def _stored_sessions(service: GenesisService) -> dict[str, Any]:
    return dict(json.loads(_store_path(service).read_text())["sessions"])


def _approved(service: GenesisService, session_id: str) -> list[dict[str, Any]]:
    """The approved stages of ``session_id`` as the store file holds them, in order."""
    stages = _stored_sessions(service)[session_id]["stages"]
    return [
        {"stage": stage_id, "accepted_revision": progress.get("accepted_revision")}
        for stage_id, progress in stages.items()
        if progress.get("status") == "approved"
    ]


def _rewrite_stored_manifest(service: GenesisService, run_id: str, mutate: Any) -> None:
    """Rewrite the run's stored manifest, as a record frozen another way would be."""
    connection = service.persistence.connection
    (payload,) = connection.execute(
        "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    record = json.loads(payload)
    mutate(record["manifest"])
    connection.execute(
        "UPDATE runs SET payload_json = ? WHERE run_id = ?",
        (json.dumps(record, sort_keys=True, separators=(",", ":")), run_id),
    )
    connection.commit()


def _writable(path: Path) -> None:
    for item in [path, *path.rglob("*")]:
        item.chmod(item.stat().st_mode | 0o200)


def _elicited_run(service: GenesisService, run_id: str = "elicited-run") -> tuple[str, str]:
    """A completed run of a package built through a session approving every stage."""
    session_id = _start(service, ELICITED_SPEC)
    for _stage in STAGES:
        _approve_stage(service, session_id)
    assert service.get_specification(ELICITED_SPEC)["status"] == "approved"
    build = service.compile_study(None, "builds/elicited", specification_id=ELICITED_SPEC)["path"]
    _run(service, run_id, build)
    return session_id, str(build)


def _no_build_run(service: GenesisService, run_id: str = "no-build") -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID})
    service._attach_run_manifest(service.get_run(run_id))


def _dicts(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _dicts(item)


def _receiver(tmp_path: Path, bundle: Path, name: str) -> GenesisService:
    workspace = tmp_path / name
    (workspace / "imports").mkdir(parents=True)
    shutil.copytree(bundle, workspace / "imports" / "bundle")
    return GenesisService(workspace)


# --- the clickbait_mini run, shared by the module -------------------------------


@pytest.fixture(scope="module")
def clickbait_workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.test_clickbait_end_to_end import _overrides

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GENESIS_INTENT_CHECK", "0")
        workspace = tmp_path_factory.mktemp("clickbait") / "workspace"
        source = workspace / "studies" / "clickbait-mini"
        source.parent.mkdir(parents=True)
        shutil.copytree(CLICKBAIT, source)
        svc = GenesisService(workspace)
        try:
            build = svc.compile_study("studies/clickbait-mini", "builds/clickbait-mini")["path"]
            svc.create_run(
                {
                    "id": "clickbait-run",
                    "study_id": "clickbait-mini",
                    "build": build,
                    "condition_id": CLICKBAIT_CONDITION["id"],
                    "condition": copy.deepcopy(CLICKBAIT_CONDITION),
                    "replication": 1,
                    "max_events": CLICKBAIT_CAP,
                }
            )
            result = svc.execute_run("clickbait-run", executor_overrides=_overrides())
            assert result["status"] == "completed"
        finally:
            svc.close()
    return workspace


@pytest.fixture
def clickbait(clickbait_workspace: Path) -> Iterator[GenesisService]:
    svc = GenesisService(clickbait_workspace)
    try:
        yield svc
    finally:
        svc.close()


# --- Criteria 1 and 2: both keys, in both modes ----------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_both_modes_carry_odd_and_package_provenance(clickbait: GenesisService, mode: str) -> None:
    methods = _methods(_export(clickbait, "clickbait-run", mode))

    assert NEW_KEYS <= set(methods), sorted(methods)


@pytest.mark.parametrize("mode", MODES)
def test_odd_equals_the_real_producer_s_summary(clickbait: GenesisService, mode: str) -> None:
    run = clickbait.get_run("clickbait-run")
    build = _build_of(clickbait, run)
    assert build is not None

    methods = _methods(_export(clickbait, "clickbait-run", mode))

    assert methods.get("odd") == _odd(run, build)


def test_a_path_build_of_clickbait_states_unknown_provenance(clickbait: GenesisService) -> None:
    methods = _methods(_export(clickbait, "clickbait-run", ExportMode.EXPLORATION))

    assert methods.get(KEY) == UNKNOWN_PROVENANCE


# --- Criterion 3: every existing key keeps its value -----------------------------


@pytest.mark.parametrize("mode", MODES)
def test_every_existing_key_keeps_its_value(clickbait: GenesisService, mode: str) -> None:
    run = clickbait.get_run("clickbait-run")
    manifest = run["manifest"]
    baseline = {
        key: value for key, value in clickbait._methods_report(run).items() if key not in NEW_KEYS
    }
    baseline = json.loads(json.dumps(baseline))

    methods = _methods(_export(clickbait, "clickbait-run", mode))

    assert NEW_KEYS <= set(methods)
    legacy = {key: value for key, value in methods.items() if key not in NEW_KEYS}
    assert set(legacy) == LEGACY_KEYS
    assert legacy == baseline
    # Explicit values, read from the run and its manifest, not from the new file.
    assert legacy["run_id"] == "clickbait-run"
    assert legacy["engine"] == "genesis-local"
    assert legacy["study_id"] == "clickbait-mini"
    assert legacy["build_hash"] == manifest["build_hash"]
    assert legacy["genesis_version"] == manifest["genesis_version"]
    assert legacy["condition"] == CLICKBAIT_CONDITION
    assert legacy["replication"] == 1
    assert legacy["seeds"] == manifest["seeds"]
    assert legacy["pauses"] == []


# --- Criterion 3a: each bundle verifies, with the same members -------------------


def _shape(bundle: Path) -> dict[str, Any]:
    manifest = json.loads((bundle / "bundle_manifest.json").read_text())
    return {
        "members": sorted(str(member["path"]) for member in manifest["members"]),
        "capabilities": manifest.get("capabilities"),
        "omissions": manifest.get("omissions"),
    }


@pytest.mark.parametrize("mode", MODES)
def test_each_bundle_verifies_and_lists_the_same_members(
    clickbait: GenesisService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    bundle = _export(clickbait, "clickbait-run", mode)
    real = clickbait._methods_report

    def without_new_keys(run: Any) -> dict[str, Any]:
        return {key: value for key, value in real(run).items() if key not in NEW_KEYS}

    with monkeypatch.context() as patch:
        patch.setattr(clickbait, "_methods_report", without_new_keys)
        plain = _export(clickbait, "clickbait-run", mode)
    assert not NEW_KEYS & set(_methods(plain))

    assert NEW_KEYS <= set(_methods(bundle))
    verify_bundle_manifest(bundle)
    assert AnalysisExporter.verify_bundle(bundle)
    assert _shape(bundle) == _shape(plain)
    integrity = json.loads((bundle / "integrity.json").read_text())
    assert set(integrity) == set(json.loads((plain / "integrity.json").read_text()))

    receiver = _receiver(tmp_path, bundle, f"fresh-{mode}")
    try:
        assert receiver.import_run("imports/bundle", run_id="imp")["status"] == "imported"
    finally:
        receiver.close()


# --- Criterion 4: an elicited package -------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_an_elicited_package_states_its_session_and_approved_stages(
    service: GenesisService, mode: str
) -> None:
    session_id, build = _elicited_run(service)
    run = service.get_run("elicited-run")
    label = run["manifest"][KEY]
    assert label == {"origin": "elicitation", "sessions": [session_id], LABEL: False}
    stages = _approved(service, session_id)
    assert [entry["stage"] for entry in stages] == list(STAGES)
    assert all(isinstance(entry["accepted_revision"], int) for entry in stages)

    methods = _methods(_export(service, "elicited-run", mode))

    assert methods.get(KEY) == {**label, "approved_stages": {session_id: stages}}
    assert methods.get("odd") == _odd(run, Path(build))


# --- Criterion 5: an imported package -------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_an_imported_package_states_imported_and_no_approved_stages(
    service: GenesisService, tmp_path: Path, mode: str
) -> None:
    build = _imported_build(service, tmp_path)
    manifest = _create_and_run(service, "imported-run", build)
    label = manifest[KEY]
    assert label["origin"] == "imported" and label["sessions"] == []

    methods = _methods(_export(service, "imported-run", mode))

    provenance = methods.get(KEY)
    assert provenance == {**label, "approved_stages": {}}
    assert provenance["origin"] == "imported"
    assert provenance["imported_at"] == label["imported_at"]
    assert provenance[LABEL] is True
    assert provenance["sessions"] == []


# --- Criterion 6: no label to read -----------------------------------------------


@pytest.mark.parametrize(
    "arrangement", ["no-build", "path-build", "frozen-before-labels", "not-a-mapping"]
)
def test_a_run_with_no_label_states_unknown(
    service: GenesisService, tmp_path: Path, arrangement: str
) -> None:
    if arrangement == "no-build":
        _no_build_run(service, "run")
    else:
        build = (
            _path_build(service, tmp_path)
            if arrangement == "path-build"
            else _imported_build(service, tmp_path)
        )
        _create_and_run(service, "run", build)
        if arrangement == "frozen-before-labels":
            _rewrite_stored_manifest(service, "run", lambda manifest: manifest.pop(KEY))
            assert KEY not in service.get_run("run")["manifest"]
        elif arrangement == "not-a-mapping":
            _rewrite_stored_manifest(
                service, "run", lambda manifest: manifest.__setitem__(KEY, "imported")
            )

    methods = _methods(_export(service, "run", ExportMode.EXPLORATION))

    assert methods.get(KEY) == UNKNOWN_PROVENANCE


# --- Criterion 7: a named session the store does not hold -----------------------


def test_a_session_the_store_does_not_hold_is_unknown(service: GenesisService) -> None:
    session_id, _build = _elicited_run(service)
    stages = _approved(service, session_id)
    absent = "session-not-in-this-workspace"
    _rewrite_stored_manifest(
        service, "elicited-run", lambda manifest: manifest[KEY]["sessions"].append(absent)
    )
    label = service.get_run("elicited-run")["manifest"][KEY]
    assert label["sessions"] == [session_id, absent]

    methods = _methods(_export(service, "elicited-run", ExportMode.EXPLORATION))

    provenance = methods.get(KEY)
    assert provenance == {**label, "approved_stages": {session_id: stages, absent: "unknown"}}
    assert list(provenance["approved_stages"]) == [session_id, absent]


# --- Criterion 7a: an unreadable session store -----------------------------------


def _corrupt(path: Path, form: str) -> None:
    if form == "not-json":
        path.write_text("this is { not json")
    elif form == "fails-validation":
        saved = json.loads(path.read_text())
        [first] = list(saved["sessions"])[:1]
        saved["sessions"][first] = {"session_id": 7, "not_a_field": True}
        path.write_text(json.dumps(saved))
    elif form == "sessions-null":
        path.write_text(json.dumps({"sessions": None}))
    else:
        path.write_text(json.dumps({"sessions": []}))


@pytest.mark.parametrize("form", ["not-json", "fails-validation", "sessions-null", "sessions-list"])
def test_an_unreadable_session_store_gives_unknown_and_refuses_nothing(
    service: GenesisService, form: str
) -> None:
    session_id, _build = _elicited_run(service)
    label = service.get_run("elicited-run")["manifest"][KEY]
    path = _store_path(service)
    assert path.is_file()
    _corrupt(path, form)
    before = path.read_bytes()

    for mode in MODES:
        methods = _methods(_export(service, "elicited-run", mode))

        assert methods.get(KEY) == {**label, "approved_stages": {session_id: "unknown"}}, mode
        assert path.read_bytes() == before, mode


# --- Criterion 8: read from the frozen label -------------------------------------


def test_the_label_is_read_from_the_run_manifest(service: GenesisService) -> None:
    session_id, build = _elicited_run(service)
    label = copy.deepcopy(service.get_run("elicited-run")["manifest"][KEY])
    _write_provenance(service, ELICITED_SPEC, {"origin": "imported", "sessions": ["edited"]})
    _writable(Path(build))
    _rewrite_build_record(build, {"origin": "imported", "sessions": [], "imported_at": "edited"})

    methods = _methods(_export(service, "elicited-run", ExportMode.EXPLORATION))

    provenance = dict(methods.get(KEY) or {})
    assert "approved_stages" in provenance
    provenance.pop("approved_stages")
    assert provenance == label
    assert service.get_run("elicited-run")["manifest"][KEY] == label
    assert session_id in label["sessions"]


# --- Criterion 9: runs with missing parts ----------------------------------------


def test_a_run_with_no_build_has_the_summary_of_no_build(service: GenesisService) -> None:
    _no_build_run(service, "run")
    run = service.get_run("run")

    methods = _methods(_export(service, "run", ExportMode.EXPLORATION))

    odd = methods.get("odd")
    assert odd == _odd(run, None)
    elements = [e for block in ("overview", "design_concepts", "details") for e in odd[block]]
    assert len(elements) == 7
    purpose = next(e for e in elements if e["element"] == PURPOSE)
    assert "closure/study.yaml" in purpose["unavailable"]


def test_a_build_with_no_closure_exports_with_purpose_unavailable(
    service: GenesisService, tmp_path: Path
) -> None:
    build = Path(_imported_build(service, tmp_path))
    _create_and_run(service, "run", build)
    _writable(build)
    shutil.rmtree(build / "closure")
    run = service.get_run("run")

    methods = _methods(_export(service, "run", ExportMode.EXPLORATION))

    odd = methods.get("odd")
    assert odd == _odd(run, build)
    [purpose] = [e for e in odd["overview"] if e["element"] == PURPOSE]
    assert "closure/study.yaml" in purpose["unavailable"]


def test_a_build_with_no_closure_is_still_refused_reproducibility(
    service: GenesisService, tmp_path: Path
) -> None:
    """Criterion 12's refusal, as the base refuses it (a pin)."""
    build = Path(_imported_build(service, tmp_path))
    _create_and_run(service, "run", build)
    _writable(build)
    shutil.rmtree(build / "closure")

    with pytest.raises(ValueError, match="REPRODUCIBILITY_EXPORT_INCOMPLETE"):
        _export(service, "run", ExportMode.REPRODUCIBILITY)


def test_a_run_without_code_labels_exports_the_producer_s_submodels(
    service: GenesisService,
) -> None:
    _source, build, _run_record = _mixed(service)
    _rewrite_stored_manifest(service, "r", lambda manifest: manifest.pop("code_labels"))
    run = service.get_run("r")
    assert "code_labels" not in run["manifest"]

    methods = _methods(_export(service, "r", ExportMode.EXPLORATION))

    odd = methods.get("odd")
    assert odd == _odd(run, build)
    [exported] = [e for e in odd["details"] if e["element"] == SUBMODELS]
    [expected] = [e for e in _odd(run, build)["details"] if e["element"] == SUBMODELS]
    assert exported == expected


# --- Criterion 10: an imported run in a fresh workspace --------------------------


def test_a_reimported_run_keeps_its_summary_and_label_with_unknown_stages(
    service: GenesisService, tmp_path: Path
) -> None:
    session_id, _build = _elicited_run(service)
    original_bundle = _export(service, "elicited-run", ExportMode.REPRODUCIBILITY)
    original = _methods(original_bundle)
    assert NEW_KEYS <= set(original)

    receiver = _receiver(tmp_path, original_bundle, "fresh")
    try:
        assert receiver.import_run("imports/bundle", run_id="imp")["status"] == "imported"
        for mode in MODES:
            again = _methods(_export(receiver, "imp", mode))

            assert again.get("odd") == original["odd"], mode
            expected = {
                **original[KEY],
                "approved_stages": {session_id: "unknown"},
            }
            assert again.get(KEY) == expected, mode
    finally:
        receiver.close()


def test_a_reimported_exploration_bundle_has_the_summary_of_no_build(
    service: GenesisService, tmp_path: Path
) -> None:
    _elicited_run(service)
    bundle = _export(service, "elicited-run", ExportMode.EXPLORATION)

    receiver = _receiver(tmp_path, bundle, "fresh-exploration")
    try:
        assert receiver.import_run("imports/bundle", run_id="imp")["status"] == "imported"
        imported = receiver.get_run("imp")
        assert not (imported.get("build") or imported.get("build_path"))

        again = _methods(_export(receiver, "imp", ExportMode.EXPLORATION))

        assert again.get("odd") == _odd(imported, None)
    finally:
        receiver.close()


# --- Criterion 11: repeat exports ------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_repeat_exports_give_byte_identical_methods(service: GenesisService, mode: str) -> None:
    _elicited_run(service)

    first = (_export(service, "elicited-run", mode) / "methods.json").read_bytes()
    second = (_export(service, "elicited-run", mode) / "methods.json").read_bytes()

    assert NEW_KEYS <= set(json.loads(first))
    assert first == second


# --- Criterion 13: exporting writes nothing --------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_exporting_writes_neither_the_session_store_nor_the_run(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from genesis.elicitation import ElicitationSessionStore

    session_id, _build = _elicited_run(service)
    record_before = copy.deepcopy(_stored_sessions(service)[session_id])
    store_before = _store_path(service).read_bytes()
    manifest_before = copy.deepcopy(service.get_run("elicited-run")["manifest"])

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the export saved the session store")

    monkeypatch.setattr(ElicitationSessionStore, "_save", refuse)
    methods = _methods(_export(service, "elicited-run", mode))

    assert (methods.get(KEY) or {}).get("approved_stages") == {
        session_id: _approved(service, session_id)
    }
    assert _stored_sessions(service)[session_id] == record_before
    assert _store_path(service).read_bytes() == store_before
    assert service.get_run("elicited-run")["manifest"] == manifest_before


# --- Criterion 14: what methods.json does not hold -------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_methods_hold_no_prompt_endpoint_key_or_model_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    svc = GenesisService(workspace)
    try:
        build, run = _core(svc, monkeypatch)
        profiles = json.loads((build / "model_profiles.json").read_text())
        assert profiles and all("endpoint_ref" in profile for profile in profiles)

        bundle = _export(svc, str(run["id"]), mode)
        text = (bundle / "methods.json").read_text()

        assert NEW_KEYS <= set(json.loads(text))
        for sentinel in (PROMPT_SENTINEL, ENDPOINT_SENTINEL, KEY_VARIABLE_SENTINEL):
            assert sentinel not in text, sentinel
        assert "model_profiles.json" not in text
        assert "endpoint_ref" not in text
        held = list(_dicts(json.loads(text)))
        assert not any(profile in held for profile in profiles)
    finally:
        svc.close()


# --- Criterion 15: package code is not imported ----------------------------------


def test_a_package_module_that_raises_on_import_is_never_imported(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    svc = GenesisService(workspace)
    try:
        source = _package(
            svc.workspace,
            [_code_process("score", "package:rules:score")],
            [_entry("score")],
            rules=RAISING_RULES,
        )
        build = _compile(svc, source)
        svc.create_run({"id": "r", "study_id": PACKAGE_STUDY, "build": str(build)})
        run = svc._attach_run_manifest(svc.get_run("r"))
        modules_before = set(sys.modules)

        methods = _methods(_export(svc, "r", ExportMode.EXPLORATION))

        assert methods.get("odd") == _odd(run, build)
        added = set(sys.modules) - modules_before
        assert not any(
            name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules"
            for name in added
        ), added
    finally:
        svc.close()
