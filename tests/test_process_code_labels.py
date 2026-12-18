"""Every new run manifest labels each process whose code is study code (Issue #315).

Design note T8 defines the process labels this slice writes as data in the run
manifest's top-level ``code_labels``: for each process with an
``executor_code`` entry, or a ``deterministic`` process marked
``supplied_at_run_time: true`` in the build's ``processes.json``, a mapping of
``outside_code``, ``opaque``, ``supplied_by_caller`` and (Issue #331)
``effects_checked``:

=================================  ============  ======  ==================  ===============
process                            outside_code  opaque  supplied_by_caller  effects_checked
=================================  ============  ======  ==================  ===============
outside ``module:attribute``       true          true    false               false
``package:<module>:<function>``    false         false   false               true
marked ``supplied_at_run_time``    false         true    true                false
=================================  ============  ======  ==================  ===============

The key is left out when no process qualifies. Every package reference here is
bound by an entry of the build's ``closure/code/declarations.yaml``, so its
``opaque`` is ``false`` (Issue #329); undeclared and unreadable cases are in
``tests/test_declaration_digest_and_opaque_label.py``. The labels are read only
from the build, import nothing, refuse nothing, and stay out of
``executor_code`` and ``execution``.

The entry points are ``compile_study``, ``create_run``, ``execute_run``,
``get_run``, ``replay_preview`` / ``replay_run``, ``export_run``
(reproducibility mode), ``import_run``, ``persistence.transition_run`` and
``_build_run_manifest`` / ``_attach_run_manifest`` (the one place a run
manifest is built). Every executor is a test override or test code: no
provider is called.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.evidence import ExportMode
from genesis.execution_manifest import executor_code_digest
from genesis.replay import ReplayMode
from genesis.service import GenesisService

STUDY_ID = "code-labels-study"
KEY = "code_labels"

OUTSIDE = {
    "outside_code": True,
    "opaque": True,
    "supplied_by_caller": False,
    "effects_checked": False,
}
PACKAGE = {
    "outside_code": False,
    "opaque": False,
    "supplied_by_caller": False,
    "effects_checked": True,
}
CALLER = {
    "outside_code": False,
    "opaque": True,
    "supplied_by_caller": True,
    "effects_checked": False,
}

OUTSIDE_COMPUTATIONAL = "tests.executor_functions:computational_double"
OUTSIDE_STOCHASTIC = "tests.executor_functions:stochastic_tick"
UNRESOLVED = "genesis_no_such_module_315:rule"
RAISING_MODULE = "genesis_raises_on_import_315"

RULES = """\
def score(invocation):
    return {"tally": 1}
"""

DECLARATIONS = {
    "schema_version": "1.0",
    "study_id": STUDY_ID,
    "functions": [
        {
            "id": "score",
            "module": "rules",
            "function": "score",
            "assumption": "The score rule sets the tally.",
            "draws_random": False,
            "rationale": "No core executor carries this rule.",
            # Issue #331 refuses at run time an effect `writes` does not name.
            "writes": {"states": ["tally"]},
        }
    ],
}

CONDITION = {"id": "policy-strict", "factors": {"policy": "strict"}}
BRANCH = {"overrides": {"policy": "lenient"}, "justification": "branch under the lenient policy"}


# ---------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def _forget_loaded_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(("genesis_package_", "genesis_outside_")) or name in {
            RAISING_MODULE,
            "rules",
        }:
            sys.modules.pop(name, None)


def _outside(pid: str = "outside", reference: str = OUTSIDE_COMPUTATIONAL) -> dict[str, Any]:
    mode = "stochastic" if reference == OUTSIDE_STOCHASTIC else "computational"
    key = "function" if mode == "stochastic" else "entry_point"
    return {
        "id": pid,
        "executor": {"mode": mode, "parameters": {key: reference}},
        "context_policy": "v",
        "trigger": {"phase": 0, "repeat": True},
        "state_effects": [{"field": "counter", "op": "set"}],
    }


def _package_process(pid: str = "packaged") -> dict[str, Any]:
    return {
        "id": pid,
        "executor": {"mode": "computational", "parameters": {"entry_point": "package:rules:score"}},
        "context_policy": "v",
        "trigger": {"phase": 0, "repeat": True},
        "state_effects": [{"field": "tally", "op": "set"}],
    }


def _marked(pid: str = "marked", *, reads_policy: bool = False) -> dict[str, Any]:
    executor: dict[str, Any] = {"mode": "deterministic", "supplied_at_run_time": True}
    if reads_policy:
        executor["parameters"] = {"reads_condition": ["condition.factors.policy"]}
    return {
        "id": pid,
        "executor": executor,
        "context_policy": "v",
        "trigger": {"phase": 0, "repeat": True},
        "state_effects": [{"field": "marks", "op": "set"}],
    }


def _inert(pid: str = "inert") -> dict[str, Any]:
    """An unmarked deterministic process with no declared work: qualifies for no label."""
    return {
        "id": pid,
        "executor": {"mode": "deterministic"},
        "context_policy": "v",
        "trigger": {"phase": 0, "repeat": True},
    }


def _mixed(*, reads_policy: bool = False) -> list[dict[str, Any]]:
    return [_outside(), _package_process(), _marked(reads_policy=reads_policy), _inert()]


def _write_package(
    workspace: Path,
    name: str,
    processes: list[dict[str, Any]],
    *,
    branchable: bool = False,
) -> Path:
    """A minimal valid package under the workspace, with ``code/rules.py``."""
    source = workspace / name
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "start": 0, "end": 3}}
    if branchable:
        protocol["factors"] = [
            {"id": "policy", "levels": ["strict", "lenient"], "branchable": True}
        ]
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": protocol,
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": ["counter", "tally", "marks"]}],
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 1},
                {"id": "tally", "value_type": "integer", "initial": 0},
                {"id": "marks", "value_type": "integer", "initial": 0},
            ],
        },
        "openness": {"processes": copy.deepcopy(processes)},
    }
    for file_name, value in documents.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    (source / "code").mkdir()
    (source / "code" / "rules.py").write_text(RULES)
    # Issue #321 refuses a path compile of a `package:` reference with no bound
    # declaration, so `package:rules:score` is declared; `opaque` is false (#329).
    (source / "code" / "declarations.yaml").write_text(
        yaml.safe_dump(DECLARATIONS, sort_keys=False)
    )
    return source


def _compile(
    service: GenesisService,
    processes: list[dict[str, Any]],
    name: str = "build",
    *,
    branchable: bool = False,
) -> Path:
    source = _write_package(service.workspace, f"pkg-{name}", processes, branchable=branchable)
    return Path(service.compile_study(source, f"builds/{name}")["path"])


def _processes(build: str | Path) -> list[dict[str, Any]]:
    return list(json.loads((Path(build) / "processes.json").read_text()))


def _override_for(process: dict[str, Any]) -> Callable[[Any], dict[str, Any]]:
    field = next(iter(process.get("state_effects") or [{}]), {}).get("field")
    return lambda _invocation: {field: 3} if field else {}


def _overrides(build: str | Path) -> dict[str, Any]:
    """An override for every process the build declares."""
    return {str(p["id"]): _override_for(p) for p in _processes(build)}


def _create(
    service: GenesisService, run_id: str, build: str | Path, *, condition: bool = False
) -> dict[str, Any]:
    run: dict[str, Any] = {"id": run_id, "study_id": STUDY_ID, "build": str(build)}
    if condition:
        run["condition_id"] = CONDITION["id"]
        run["condition"] = copy.deepcopy(CONDITION)
    return service.create_run(run)


def _run(
    service: GenesisService,
    run_id: str,
    build: str | Path,
    *,
    overrides: dict[str, Any] | None = None,
    condition: bool = False,
) -> dict[str, Any]:
    """Create and execute a run of ``build``; its attached manifest."""
    _create(service, run_id, build, condition=condition)
    result = service.execute_run(
        run_id, executor_overrides=_overrides(build) if overrides is None else overrides
    )
    assert result["status"] == "completed", result.get("status")
    manifest = service.get_run(run_id)["manifest"]
    assert isinstance(manifest, dict)
    return manifest


def _dir_digest(path: str | Path) -> dict[str, str]:
    root = Path(path)
    return {
        str(item.relative_to(root)): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in sorted(root.rglob("*"))
        if item.is_file()
    }


def _build_row(service: GenesisService, build: str | Path) -> dict[str, Any]:
    build_hash = json.loads((Path(build) / "build_manifest.json").read_text())["build_hash"]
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


@pytest.fixture
def service(tmp_path: Path) -> Iterator[GenesisService]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    svc = GenesisService(workspace)
    try:
        yield svc
    finally:
        svc.close()


# ---------------------------------------------------------------- criteria 1 to 3, 17


@pytest.mark.parametrize(
    "reference", [OUTSIDE_COMPUTATIONAL, OUTSIDE_STOCHASTIC], ids=["computational", "stochastic"]
)
def test_an_outside_reference_is_outside_and_opaque(
    service: GenesisService, reference: str
) -> None:
    """Criterion 1 (and the regression of 17: at the base there is no key)."""
    build = _compile(service, [_outside(reference=reference)])

    manifest = _run(service, "run", build)

    assert manifest["executor_code"]["outside"]["reference"] == reference
    assert manifest.get(KEY) == {"outside": OUTSIDE}


def test_a_declared_package_reference_is_package_code_not_opaque(
    service: GenesisService,
) -> None:
    """Criterion 2; Issue #329 criterion 7: a bound declaration makes ``opaque`` false."""
    build = _compile(service, [_package_process()])
    assert (build / "closure" / "code" / "rules.py").is_file()

    manifest = _run(service, "run", build)

    assert manifest["executor_code"]["packaged"]["reference"] == "package:rules:score"
    assert manifest.get(KEY) == {"packaged": PACKAGE}
    assert manifest[KEY]["packaged"] == {
        "outside_code": False,
        "opaque": False,
        "supplied_by_caller": False,
        "effects_checked": True,
    }


def test_a_marked_process_is_supplied_by_the_caller_and_opaque(
    service: GenesisService,
) -> None:
    """Criterion 3."""
    build = _compile(service, [_marked()])

    manifest = _run(service, "run", build)

    assert "marked" not in (manifest.get("executor_code") or {})
    assert manifest.get(KEY) == {"marked": CALLER}


# ---------------------------------------------------------------- criterion 4


def test_a_mixed_build_labels_exactly_its_three_qualifying_processes(
    service: GenesisService,
) -> None:
    build = _compile(service, _mixed())
    assert {p["id"] for p in _processes(build)} == {"outside", "packaged", "marked", "inert"}

    manifest = _run(service, "run", build)

    assert manifest.get(KEY) == {"outside": OUTSIDE, "packaged": PACKAGE, "marked": CALLER}
    assert "inert" not in manifest[KEY]


# ---------------------------------------------------------------- criterion 5


def test_an_unresolved_outside_reference_still_has_the_outside_labels(
    service: GenesisService,
) -> None:
    build = _compile(service, [_outside(reference=UNRESOLVED)])

    manifest = _run(service, "run", build)

    assert manifest["executor_code"]["outside"] == {
        "reference": UNRESOLVED,
        "source_sha256": None,
    }
    assert manifest.get(KEY) == {"outside": OUTSIDE}


# ---------------------------------------------------------------- criterion 6


def test_a_build_with_no_qualifying_process_has_no_key(service: GenesisService) -> None:
    """(a) Pins the base: only an inert deterministic process."""
    build = _compile(service, [_inert()])

    manifest = _run(service, "run", build)

    assert "executor_code" not in manifest
    assert KEY not in manifest


def test_a_run_with_no_build_has_no_key(service: GenesisService) -> None:
    """(b) Pins the base, through ``_attach_run_manifest``."""
    created = service.create_run({"id": "no-build", "study_id": STUDY_ID})
    assert not created.get("build")

    attached = service._attach_run_manifest(service.get_run("no-build"))

    manifest = attached["manifest"]
    assert manifest.get("legacy_unverified") is True
    assert KEY not in manifest


def test_a_build_without_processes_json_has_no_key(service: GenesisService) -> None:
    """The Rationale's third omission (the Specification Reviewer's suggestion):
    a copy of a build with ``processes.json`` removed, read by the builder."""
    build = _compile(service, _mixed())
    legacy = service.workspace / "builds" / "no-processes"
    shutil.copytree(build, legacy)
    (legacy / "processes.json").unlink()

    manifest = service._build_run_manifest({"id": "legacy", "build": str(legacy)})

    assert "executor_code" not in manifest
    assert KEY not in manifest


# ---------------------------------------------------------------- criterion 7


def test_an_override_for_an_unmarked_process_changes_no_label(
    service: GenesisService,
) -> None:
    build = _compile(service, [_outside()])

    with_override = _run(service, "with", build)
    without_override = _run(service, "without", build, overrides={})

    assert with_override.get(KEY) == {"outside": OUTSIDE}
    assert without_override.get(KEY) == with_override.get(KEY)


# ---------------------------------------------------------------- criterion 8


@pytest.mark.parametrize("compiled_as", ["outside", "package"])
def test_the_labels_come_from_the_compiled_build_not_the_edited_package(
    service: GenesisService, compiled_as: str
) -> None:
    """The package is edited after compile so the process's reference moves to
    the other form; a run of the original build states the original labels."""
    outside = _outside(pid="rule")
    package = _package_process(pid="rule")
    original, edited = (outside, package) if compiled_as == "outside" else (package, outside)
    build = _compile(service, [original], name="original")
    files_before = _dir_digest(build)

    _write_package(service.workspace, "pkg-original", [edited])

    manifest = _run(service, "run", build)

    assert manifest.get(KEY) == {"rule": OUTSIDE if compiled_as == "outside" else PACKAGE}
    assert _dir_digest(build) == files_before


# ---------------------------------------------------------------- criterion 9


def test_deriving_the_labels_imports_nothing(
    service: GenesisService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = tmp_path / "outside-code"
    code.mkdir()
    (code / f"{RAISING_MODULE}.py").write_text(
        'raise RuntimeError("imported while building a manifest")\n'
    )
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.delitem(sys.modules, RAISING_MODULE, raising=False)
    build = _compile(service, [_outside(reference=f"{RAISING_MODULE}:rule"), _marked()])
    _create(service, "run", build)
    assert RAISING_MODULE not in sys.modules

    manifest = service._build_run_manifest(service.get_run("run"))

    assert RAISING_MODULE not in sys.modules
    assert manifest.get(KEY) == {"outside": OUTSIDE, "marked": CALLER}


# ---------------------------------------------------------------- criterion 10


def test_building_the_manifest_writes_nothing_to_the_build(service: GenesisService) -> None:
    build = _compile(service, _mixed())
    _create(service, "run", build)
    files_before = _dir_digest(build)
    row_before = _build_row(service, build)

    manifest = service._build_run_manifest(service.get_run("run"))

    assert manifest.get(KEY) == {"outside": OUTSIDE, "packaged": PACKAGE, "marked": CALLER}
    assert _dir_digest(build) == files_before
    assert _build_row(service, build) == row_before
    assert StudyCompiler.verify_build(build)


# ---------------------------------------------------------------- criterion 11


@pytest.mark.parametrize(
    ("mode", "boundary"),
    [(ReplayMode.FULL, None), (ReplayMode.PARTIAL, "phase:1"), (ReplayMode.BRANCH, "phase:1")],
    ids=["full", "partial", "branch"],
)
def test_a_replay_child_states_its_source_s_labels(
    service: GenesisService, mode: ReplayMode, boundary: str | None
) -> None:
    build = _compile(service, _mixed(reads_policy=True), branchable=True)
    source = _run(service, "source", build, condition=True)
    assert source.get(KEY) == {"outside": OUTSIDE, "packaged": PACKAGE, "marked": CALLER}
    source_bytes = _stored_manifest_bytes(service, "source")

    child = _replay_child(service, "source", mode, boundary)

    assert child.get(KEY) == source[KEY]
    child_record = service.get_run(str(child["run_id"]))
    assert child_record.get("replay_unsupplied_processes") == ["marked"]
    assert _stored_manifest_bytes(service, "source") == source_bytes


# ---------------------------------------------------------------- criterion 12


@pytest.mark.parametrize(
    ("mode", "boundary"),
    [(ReplayMode.FULL, None), (ReplayMode.PARTIAL, "phase:1")],
    ids=["full", "partial"],
)
def test_a_legacy_source_s_child_states_its_build_s_labels(
    service: GenesisService,
    monkeypatch: pytest.MonkeyPatch,
    mode: ReplayMode,
    boundary: str | None,
) -> None:
    """The source's manifest is attached without the key, as before this slice."""
    build = _compile(service, _mixed())
    real = service._build_run_manifest

    def at_the_base(run: dict[str, Any]) -> dict[str, Any]:
        manifest = dict(real(run))
        manifest.pop(KEY, None)
        return manifest

    with monkeypatch.context() as patch:
        patch.setattr(service, "_build_run_manifest", at_the_base)
        source = _run(service, "legacy", build)
    assert KEY not in source
    source_bytes = _stored_manifest_bytes(service, "legacy")

    child = _replay_child(service, "legacy", mode, boundary)

    assert child.get(KEY) == {"outside": OUTSIDE, "packaged": PACKAGE, "marked": CALLER}
    assert _stored_manifest_bytes(service, "legacy") == source_bytes
    assert child["execution"]["executor_code_digest"] == source["execution"]["executor_code_digest"]
    assert child["scientific_config_digest"] == source["scientific_config_digest"]


# ---------------------------------------------------------------- criterion 13


def test_the_labels_survive_a_bundle_round_trip_and_a_replay_of_the_import(
    tmp_path: Path,
) -> None:
    sender = GenesisService(tmp_path / "ws-a")
    try:
        build = _compile(sender, [_outside(), _marked()])
        exported = _run(sender, "run", build)
        assert exported.get(KEY) == {"outside": OUTSIDE, "marked": CALLER}
        sender.export_run("run", "exports/bundle", mode=ExportMode.REPRODUCIBILITY)
        bundle = sender.workspace / "exports" / "bundle"
    finally:
        sender.close()

    workspace = tmp_path / "ws-b"
    (workspace / "imports").mkdir(parents=True)
    shutil.copytree(bundle, workspace / "imports" / "bundle")
    receiver = GenesisService(workspace)
    try:
        assert receiver.import_run("imports/bundle", run_id="imp")["status"] == "imported"
        imported = receiver.get_run("imp")

        assert imported["manifest"].get(KEY) == exported[KEY]

        child = _replay_child(receiver, "imp", ReplayMode.FULL)
        assert child.get(KEY) == exported[KEY]
    finally:
        receiver.close()


# ---------------------------------------------------------------- criterion 14


def test_the_labels_move_no_identity(service: GenesisService) -> None:
    build = _compile(service, _mixed())

    manifest = _run(service, "run", build)

    assert manifest.get(KEY) == {"outside": OUTSIDE, "packaged": PACKAGE, "marked": CALLER}
    assert set(manifest["executor_code"]) == {"outside", "packaged"}
    assert set(manifest["executor_code"]["outside"]) == {"reference", "source_sha256"}
    assert set(manifest["executor_code"]["packaged"]) == {
        "reference",
        "source_sha256",
        "declaration_sha256",
    }
    assert manifest["execution"]["executor_code_digest"] == executor_code_digest(
        manifest["executor_code"]
    )
    execution = json.dumps(manifest["execution"])
    for word in (KEY, "outside_code", "opaque", "supplied_by_caller", "effects_checked"):
        assert word not in execution


def test_the_labels_move_no_digest_against_a_manifest_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workspaces run the same build; one attaches its manifest without the
    key. The execution record and both digests agree."""
    services = [GenesisService(tmp_path / name) for name in ("labelled", "unlabelled")]
    try:
        labelled_build = _compile(services[0], _mixed())
        unlabelled_build = _compile(services[1], _mixed())
        labelled = _run(services[0], "run", labelled_build)
        real = services[1]._build_run_manifest

        def at_the_base(run: dict[str, Any]) -> dict[str, Any]:
            manifest = dict(real(run))
            manifest.pop(KEY, None)
            return manifest

        monkeypatch.setattr(services[1], "_build_run_manifest", at_the_base)
        unlabelled = _run(services[1], "run", unlabelled_build)

        assert labelled.get(KEY) == {"outside": OUTSIDE, "packaged": PACKAGE, "marked": CALLER}
        assert KEY not in unlabelled
        assert labelled["executor_code"] == unlabelled["executor_code"]
        assert labelled["execution"] == unlabelled["execution"]
        assert labelled["scientific_config_digest"] == unlabelled["scientific_config_digest"]
    finally:
        for svc in services:
            svc.close()


def test_a_resume_of_a_manifest_without_labels_is_not_refused(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins the base: a paused run whose manifest was attached without the key
    resumes without ``RUN_CODE_CHANGED`` and its manifest is not rewritten."""
    build = _compile(service, _mixed())
    _create(service, "paused", build)
    calls: list[int] = []

    def pause(_invocation: Any) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            run = service.get_run("paused")
            service.transition_run("paused", "paused", run["version"])
        return {"marks": 1}

    real = service._build_run_manifest

    def at_the_base(run: dict[str, Any]) -> dict[str, Any]:
        manifest = dict(real(run))
        manifest.pop(KEY, None)
        return manifest

    overrides = {**_overrides(build), "marked": pause}
    with monkeypatch.context() as patch:
        patch.setattr(service, "_build_run_manifest", at_the_base)
        assert service.execute_run("paused", executor_overrides=overrides)["status"] == "paused"
    assert KEY not in service.get_run("paused")["manifest"]
    before = _stored_manifest_bytes(service, "paused")

    result = service.execute_run("paused", executor_overrides=overrides)

    assert result["status"] == "completed"
    assert _stored_manifest_bytes(service, "paused") == before


# ---------------------------------------------------------------- criterion 15


def test_the_labels_are_in_the_one_attached_manifest(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = _compile(service, _mixed())
    attached: list[dict[str, Any]] = []
    real = service.persistence.attach_run_manifest

    def spy(run_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
        attached.append(copy.deepcopy(manifest))
        return real(run_id, manifest)

    monkeypatch.setattr(service.persistence, "attach_run_manifest", spy)
    manifest = _run(service, "run", build)

    assert len(attached) == 1
    assert attached[0].get(KEY) == {"outside": OUTSIDE, "packaged": PACKAGE, "marked": CALLER}
    assert attached[0] == manifest


def test_a_run_resumed_after_a_crash_before_attachment_gets_the_labels(
    service: GenesisService,
) -> None:
    build = _compile(service, _mixed())
    created = _create(service, "crashed", build)
    service.persistence.transition_run("crashed", "running", created["version"])
    assert service.get_run("crashed").get("manifest") is None

    result = service.execute_run("crashed", executor_overrides=_overrides(build))

    assert result["status"] == "completed"
    assert service.get_run("crashed")["manifest"].get(KEY) == {
        "outside": OUTSIDE,
        "packaged": PACKAGE,
        "marked": CALLER,
    }
