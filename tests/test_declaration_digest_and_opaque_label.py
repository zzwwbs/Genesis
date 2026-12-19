"""Bound package code pins its declaration's digest and is labelled not opaque.

Slice `declaration-digest-and-opaque-label` (Issue #329), design note rules T5
and T8. A run manifest's `executor_code` entry for a `package:<m>:<f>` process
that an entry of the build's `closure/code/declarations.yaml` binds carries
`declaration_sha256`: the sha256 of `canonical_json(entry)`, the entry as
`yaml.safe_load` reads it from the closure bytes. A resume or replay whose
binding entry changed is refused with `RUN_CODE_CHANGED` or
`REPLAY_CODE_CHANGED`. `code_labels` states `opaque: false` for package code a
declaration binds, `opaque: true` for package code none binds (an imported
specification, or an absent closure file), and keeps `"unknown"` when the
closure file is present but cannot be read.

The entry points are `compile_study`, `import_package` /
`approve_specification`, `create_run`, `execute_run`, `resume_run`, `get_run`,
`replay_preview` / `replay_run`, `export_run` (reproducibility mode),
`import_run` and `_build_run_manifest` / `_attach_run_manifest`. A changed
closure is written with `StudyCompiler.verify_build` bypassed, as
`tests/test_package_code_loaded.py` rewrites the closure code file. Every
executor is study code or a test override: no provider is called.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.evidence import ExportMode
from genesis.execution_manifest import canonical_json, executor_code_digest
from genesis.replay import ReplayMode
from genesis.service import GenesisService

STUDY_ID = "declaration-digest-study"
KEY = "code_labels"
DIGEST = "declaration_sha256"

# Issue #331 adds `effects_checked`: true exactly for package code a declaration binds.
DECLARED = {
    "outside_code": False,
    "opaque": False,
    "supplied_by_caller": False,
    "effects_checked": True,
}
UNDECLARED = {
    "outside_code": False,
    "opaque": True,
    "supplied_by_caller": False,
    "effects_checked": False,
}
UNREADABLE = {
    "outside_code": False,
    "opaque": "unknown",
    "supplied_by_caller": False,
    "effects_checked": False,
}
OUTSIDE = {
    "outside_code": True,
    "opaque": True,
    "supplied_by_caller": False,
    "effects_checked": False,
}
CALLER = {
    "outside_code": False,
    "opaque": True,
    "supplied_by_caller": True,
    "effects_checked": False,
}

OUTSIDE_COMPUTATIONAL = "tests.executor_functions:computational_double"

SCORE = 111

RULES = f"""\
import random


def score(invocation):
    return {{"counter": {SCORE}}}


def draw(invocation, rng):
    assert isinstance(rng, random.Random)
    return {{"counter": 1000 + rng.randint(0, 5)}}


def tick(invocation):
    return {{"ticks": 1}}


def spare(invocation):
    return {{"ticks": 2}}
"""

RAISING_RULES = 'raise RuntimeError("imported")\n\ndef score(invocation):\n    return {}\n'


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules":
            sys.modules.pop(name, None)


def _process(
    process_id: str,
    reference: str,
    *,
    mode: str = "computational",
    effects: tuple[str, ...] = ("counter",),
    after: tuple[str, ...] = (),
) -> dict[str, Any]:
    key = "function" if mode == "stochastic" else "entry_point"
    process: dict[str, Any] = {
        "id": process_id,
        "executor": {"mode": mode, "parameters": {key: reference}},
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": field, "op": "set"} for field in effects],
    }
    if after:
        process["dependencies"] = {"after": list(after)}
    return process


def _marked(process_id: str = "marked") -> dict[str, Any]:
    return {
        "id": process_id,
        "executor": {"mode": "deterministic", "supplied_at_run_time": True},
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": "marks", "op": "set"}],
    }


# The state each function of `RULES` writes. Issue #331 refuses, at run time, an
# effect a bound declaration's `writes` does not name, so each entry names it.
WRITES = {"score": "counter", "draw": "counter", "tick": "ticks", "spare": "ticks"}


def _entry(
    function: str, *, draws_random: bool = False, assumption: str | None = None
) -> dict[str, Any]:
    return {
        "id": f"rules-{function}",
        "module": "rules",
        "function": function,
        "assumption": assumption or f"The {function} rule sets the state it names.",
        "draws_random": draws_random,
        "rationale": "No core executor carries this rule.",
        "writes": {"states": [WRITES[function]]},
    }


def _declarations(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema_version": "1.0", "study_id": STUDY_ID, "functions": entries}


def _package(
    workspace: Path,
    name: str,
    processes: list[dict[str, Any]],
    entries: list[dict[str, Any]] | None,
    rules: str = RULES,
) -> Path:
    """A minimal package with `code/rules.py`; no declarations file when ``entries`` is None."""
    source = workspace / name
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": ["counter", "ticks", "marks"]}],
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 0},
                {"id": "ticks", "value_type": "integer", "initial": 0},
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
    (source / "code" / "rules.py").write_text(rules)
    if entries is not None:
        (source / "code" / "declarations.yaml").write_text(
            yaml.safe_dump(_declarations(entries), sort_keys=False)
        )
    return source


def _compile(service: GenesisService, source: Path, name: str = "build") -> Path:
    return Path(service.compile_study(source, f"builds/{name}")["path"])


def _imported_build(service: GenesisService, source: Path, name: str = "build") -> Path:
    """Import, approve and compile ``source`` from its stored specification.

    As `tests/test_undeclared_package_code_compile_gate.py` does: the record says
    `origin: "imported"`, so undeclared package code compiles.
    """
    service.import_package(source)
    version = int(service.get_specification(STUDY_ID)["version"])
    service.approve_specification(STUDY_ID, version, "researcher")
    assert service.get_specification(STUDY_ID)["provenance"]["origin"] == "imported"
    compiled = service.compile_study(None, f"builds/{name}", specification_id=STUDY_ID)
    return Path(compiled["path"])


def _score_package(workspace: Path, name: str = "pkg", **kwargs: Any) -> Path:
    """`score` bound; an unbound `spare` entry beside it."""
    return _package(
        workspace,
        name,
        [_process("score", "package:rules:score")],
        [_entry("score", **kwargs), _entry("spare")],
    )


def _pausable_package(workspace: Path, name: str = "pkg") -> Path:
    """`score` and `tick` bound; `spare` declared and bound by no process."""
    return _package(
        workspace,
        name,
        [
            _process("score", "package:rules:score"),
            _process("tick", "package:rules:tick", effects=("ticks",), after=("score",)),
        ],
        [_entry("score"), _entry("tick"), _entry("spare")],
    )


def _start(service: GenesisService, build: Path, run_id: str = "r") -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": str(build)})


def _completed(
    service: GenesisService,
    build: Path,
    run_id: str = "r",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _start(service, build, run_id)
    result = service.execute_run(run_id, executor_overrides=overrides)
    assert result["status"] == "completed", result.get("status")
    manifest = service.get_run(run_id)["manifest"]
    assert isinstance(manifest, dict)
    return manifest


def _pausing_override(service: GenesisService, run_id: str) -> Callable[[Any], dict[str, Any]]:
    calls: list[int] = []

    def pause(_invocation: Any) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            run = service.get_run(run_id)
            service.transition_run(run_id, "paused", run["version"])
        return {"ticks": 0}

    return pause


def _paused(service: GenesisService, build: Path, run_id: str = "p") -> None:
    _start(service, build, run_id)
    result = service.execute_run(
        run_id, executor_overrides={"tick": _pausing_override(service, run_id)}
    )
    assert result["status"] == "paused", result["status"]


def _closure_declarations(build: Path) -> Path:
    return build / "closure" / "code" / "declarations.yaml"


def _closure_entry(build: Path, function: str, module: str = "rules") -> dict[str, Any]:
    document = yaml.safe_load(_closure_declarations(build).read_bytes())
    matches = [
        entry
        for entry in document["functions"]
        if entry.get("module") == module and entry.get("function") == function
    ]
    assert len(matches) == 1, matches
    return dict(matches[0])


def _entry_digest(entry: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(entry).encode("utf-8")).hexdigest()


def _closure_digest(build: Path, function: str) -> str:
    return _entry_digest(_closure_entry(build, function))


def _code_digest(build: Path) -> str:
    return hashlib.sha256((build / "closure" / "code" / "rules.py").read_bytes()).hexdigest()


def _make_writable(path: Path) -> None:
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)


def _write_closure_declarations(build: Path, text: str | None) -> None:
    """Rewrite (or, with None, remove) the build's closure `code/declarations.yaml`."""
    target = _closure_declarations(build)
    _make_writable(target.parent)
    if target.exists():
        _make_writable(target)
    if text is None:
        target.unlink()
    else:
        target.write_text(text)


def _edit_closure_entries(
    build: Path, edit: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
) -> None:
    document = yaml.safe_load(_closure_declarations(build).read_bytes())
    document["functions"] = edit(list(document["functions"]))
    _write_closure_declarations(build, yaml.safe_dump(document, sort_keys=False))


def _reassume(function: str) -> Callable[[list[dict[str, Any]]], list[dict[str, Any]]]:
    def edit(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {**entry, "assumption": "An edited assumption."}
            if entry.get("function") == function
            else entry
            for entry in entries
        ]

    return edit


def _remove(function: str) -> Callable[[list[dict[str, Any]]], list[dict[str, Any]]]:
    def edit(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [entry for entry in entries if entry.get("function") != function]

    return edit


def _bypass_build_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for `verify_build`, which refuses a changed or unlisted closure member."""
    monkeypatch.setattr(StudyCompiler, "verify_build", staticmethod(lambda path: True))


def _stored_manifest_bytes(service: GenesisService, run_id: str) -> bytes:
    manifest = service.get_run(run_id).get("manifest")
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def _run_ids(service: GenesisService) -> set[str]:
    return {str(run["id"]) for run in service.list_runs()}


def _replay(service: GenesisService, source: str, mode: ReplayMode) -> str:
    if mode == ReplayMode.FULL:
        replay = service.replay_run(source, mode=mode)
    else:
        preview = service.replay_preview(source, mode=mode, boundary="phase:1")
        replay = service.replay_run(
            source, mode=mode, boundary="phase:1", preview_token=preview["preview_token"]
        )
    child = service.get_run(str(replay["run_id"]))
    assert child["status"] == "completed", child["status"]
    assert child.get("replay_of") == source
    return str(child["id"])


@pytest.fixture
def service(tmp_path: Path) -> Iterator[GenesisService]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    opened = GenesisService(workspace)
    try:
        yield opened
    finally:
        opened.close()


# --- Criterion 1: a bound process records its declaration's digest -------------


@pytest.mark.parametrize(
    ("mode", "function"),
    [("computational", "score"), ("stochastic", "draw")],
    ids=["computational", "stochastic"],
)
def test_a_bound_process_records_its_declaration_digest(
    service: GenesisService, mode: str, function: str
) -> None:
    source = _package(
        service.workspace,
        "pkg",
        [_process("p", f"package:rules:{function}", mode=mode)],
        [_entry(function, draws_random=mode == "stochastic"), _entry("spare")],
    )
    build = _compile(service, source)

    manifest = _completed(service, build)

    record = manifest["executor_code"]["p"]
    assert set(record) == {"reference", "source_sha256", DIGEST}
    assert record["reference"] == f"package:rules:{function}"
    assert record["source_sha256"] == _code_digest(build)
    assert record[DIGEST] == _closure_digest(build, function)
    assert manifest["execution"]["executor_code_digest"] == executor_code_digest(
        manifest["executor_code"]
    )


def test_two_builds_differing_only_in_the_assumption_differ_in_both_digests(
    service: GenesisService,
) -> None:
    first = _compile(service, _score_package(service.workspace, "a"), "a")
    second = _compile(
        service,
        _score_package(service.workspace, "b", assumption="Another stated assumption."),
        "b",
    )
    assert _code_digest(first) == _code_digest(second)

    one = _completed(service, first, "r1")
    two = _completed(service, second, "r2")

    assert one["executor_code"]["score"][DIGEST] == _closure_digest(first, "score")
    assert two["executor_code"]["score"][DIGEST] == _closure_digest(second, "score")
    assert one["executor_code"]["score"][DIGEST] != two["executor_code"]["score"][DIGEST]
    assert one["execution"]["executor_code_digest"] != two["execution"]["executor_code_digest"]


# --- Criterion 2: no binding entry, no digest ----------------------------------


def test_an_outside_process_records_no_declaration_digest(service: GenesisService) -> None:
    """Pins the outside record and its digest as at ce6299b."""
    import tests.executor_functions as functions

    source = _package(
        service.workspace,
        "pkg",
        [_process("outside", OUTSIDE_COMPUTATIONAL), _process("score", "package:rules:score")],
        [_entry("score")],
    )
    build = _compile(service, source)

    manifest = _completed(service, build)

    expected = {
        "reference": OUTSIDE_COMPUTATIONAL,
        "source_sha256": hashlib.sha256(Path(str(functions.__file__)).read_bytes()).hexdigest(),
    }
    assert manifest["executor_code"]["outside"] == expected
    assert executor_code_digest({"outside": manifest["executor_code"]["outside"]}) == (
        hashlib.sha256(canonical_json({"outside": expected}).encode()).hexdigest()
    )


def test_undeclared_package_code_of_an_imported_specification_has_no_digest_and_is_opaque(
    service: GenesisService,
) -> None:
    """Criteria 2 and 8."""
    source = _package(service.workspace, "pkg", [_process("score", "package:rules:score")], None)
    build = _imported_build(service, source)

    manifest = _completed(service, build)

    assert manifest["executor_code"]["score"] == {
        "reference": "package:rules:score",
        "source_sha256": _code_digest(build),
    }
    assert manifest.get(KEY) == {"score": UNDECLARED}


def test_package_code_an_imported_declarations_file_leaves_unbound_is_opaque(
    service: GenesisService,
) -> None:
    """Criteria 2 and 8: the closure file exists, but binds another function only."""
    source = _package(
        service.workspace, "pkg", [_process("score", "package:rules:score")], [_entry("spare")]
    )
    build = _imported_build(service, source)
    assert _closure_declarations(build).is_file()

    manifest = _completed(service, build)

    assert manifest["executor_code"]["score"] == {
        "reference": "package:rules:score",
        "source_sha256": _code_digest(build),
    }
    assert manifest.get(KEY) == {"score": UNDECLARED}


CLOSURE_VARIANTS = {
    "absent": (None, UNDECLARED),
    "unparseable": ("functions: [unclosed\n  - {: :\n", UNREADABLE),
    "not-a-mapping": ("- module: rules\n  function: score\n", UNREADABLE),
    "no-functions": (yaml.safe_dump({"schema_version": "1.0"}), UNREADABLE),
    "functions-not-a-list": (
        yaml.safe_dump({"schema_version": "1.0", "functions": {"module": "rules"}}),
        UNREADABLE,
    ),
}


@pytest.mark.parametrize("variant", list(CLOSURE_VARIANTS), ids=list(CLOSURE_VARIANTS))
def test_a_closure_declarations_file_that_binds_nothing_readable_records_no_digest(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """Criteria 2 and 9: no refusal; absent is opaque, unreadable is unknown."""
    text, label = CLOSURE_VARIANTS[variant]
    build = _compile(service, _score_package(service.workspace))
    _write_closure_declarations(build, text)
    _bypass_build_verification(monkeypatch)
    _start(service, build)

    manifest = service._build_run_manifest(service.get_run("r"))

    assert manifest["executor_code"]["score"] == {
        "reference": "package:rules:score",
        "source_sha256": _code_digest(build),
    }
    assert manifest.get(KEY) == {"score": label}


# --- Criterion 3: nothing is imported ------------------------------------------


def test_the_declaration_digest_is_recorded_without_importing_the_module(
    service: GenesisService,
) -> None:
    """Criteria 3 and 10: as `test_the_record_is_built_without_importing_the_module`."""
    source = _package(
        service.workspace,
        "pkg",
        [_process("score", "package:rules:score")],
        [_entry("score")],
        rules=RAISING_RULES,
    )
    build = _compile(service, source)
    _start(service, build)
    modules_before = set(sys.modules)

    run = service._attach_run_manifest(service.get_run("r"))

    assert run["manifest"]["executor_code"]["score"] == {
        "reference": "package:rules:score",
        "source_sha256": hashlib.sha256(RAISING_RULES.encode()).hexdigest(),
        DIGEST: _closure_digest(build, "score"),
    }
    assert run["manifest"].get(KEY) == {"score": DECLARED}
    assert not any(
        name.startswith("genesis_package_") for name in set(sys.modules) - modules_before
    )


# --- Criterion 4: a changed declaration refuses a resume or replay -------------


CHANGES = {"assumption": _reassume("score"), "removed": _remove("score")}


@pytest.mark.parametrize("change", list(CHANGES), ids=list(CHANGES))
def test_resuming_after_the_declaration_changed_is_refused(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    build = _compile(service, _pausable_package(service.workspace))
    _paused(service, build)
    assert DIGEST in service.get_run("p")["manifest"]["executor_code"]["score"]
    before = _stored_manifest_bytes(service, "p")
    code_before = _code_digest(build)
    _edit_closure_entries(build, CHANGES[change])
    assert _code_digest(build) == code_before
    _bypass_build_verification(monkeypatch)

    with pytest.raises(ValueError) as caught:
        service.resume_run("p")

    message = str(caught.value)
    assert message.startswith("RUN_CODE_CHANGED:"), message
    assert "score" in message
    assert service.get_run("p")["status"] == "paused"
    assert _stored_manifest_bytes(service, "p") == before


@pytest.mark.parametrize("change", list(CHANGES), ids=list(CHANGES))
@pytest.mark.parametrize("mode", [ReplayMode.FULL, ReplayMode.PARTIAL], ids=["full", "partial"])
def test_replaying_after_the_declaration_changed_is_refused(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, mode: ReplayMode, change: str
) -> None:
    build = _compile(service, _score_package(service.workspace))
    manifest = _completed(service, build)
    assert DIGEST in manifest["executor_code"]["score"]
    before = _stored_manifest_bytes(service, "r")
    runs_before = _run_ids(service)
    code_before = _code_digest(build)
    _edit_closure_entries(build, CHANGES[change])
    assert _code_digest(build) == code_before
    _bypass_build_verification(monkeypatch)

    with pytest.raises(ValueError) as caught:
        _replay(service, "r", mode)

    message = str(caught.value)
    assert message.startswith("REPLAY_CODE_CHANGED:"), message
    assert "score" in message
    assert _run_ids(service) == runs_before
    assert _stored_manifest_bytes(service, "r") == before


# --- Criterion 5: another declaration's edit does not refuse -------------------


def test_an_unbound_declaration_change_refuses_neither_resume_nor_replay(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = _compile(service, _pausable_package(service.workspace))
    _paused(service, build)
    _completed(service, build, "c")
    _edit_closure_entries(build, _reassume("spare"))
    _bypass_build_verification(monkeypatch)

    assert service.resume_run("p")["status"] == "completed"
    _replay(service, "c", ReplayMode.FULL)
    _replay(service, "c", ReplayMode.PARTIAL)


# --- Criterion 6: what does not refuse -----------------------------------------


def test_an_unchanged_declared_run_resumes_and_replays(service: GenesisService) -> None:
    build = _compile(service, _pausable_package(service.workspace))
    _paused(service, build)
    _completed(service, build, "c")

    assert service.resume_run("p")["status"] == "completed"
    _replay(service, "c", ReplayMode.FULL)


@pytest.mark.parametrize("change", list(CHANGES), ids=list(CHANGES))
def test_a_frozen_record_without_the_digest_resumes_and_replays_whatever_the_declarations(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """The source manifests are attached without `declaration_sha256`, as before this slice."""
    import genesis.service as service_module

    build = _compile(service, _pausable_package(service.workspace))
    real = service_module._executor_code_identity

    def at_the_base(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
        identity = real(*args, **kwargs)
        return {
            process_id: {key: value for key, value in record.items() if key != DIGEST}
            for process_id, record in identity.items()
        }

    with monkeypatch.context() as patch:
        patch.setattr(service_module, "_executor_code_identity", at_the_base)
        _paused(service, build)
        _completed(service, build, "c")
    for run_id in ("p", "c"):
        for record in service.get_run(run_id)["manifest"]["executor_code"].values():
            assert DIGEST not in record
    _edit_closure_entries(build, CHANGES[change])
    _bypass_build_verification(monkeypatch)

    assert service.resume_run("p")["status"] == "completed"
    _replay(service, "c", ReplayMode.FULL)
    _replay(service, "c", ReplayMode.PARTIAL)


# --- Criterion 7: declared package code is not opaque --------------------------


def test_declared_package_code_is_not_opaque(service: GenesisService) -> None:
    build = _compile(service, _score_package(service.workspace))

    manifest = _completed(service, build)

    assert manifest.get(KEY) == {"score": DECLARED}


# --- Criterion 10: the labels come from the build ------------------------------


@pytest.mark.parametrize("edit", ["edited", "deleted"])
def test_editing_the_editable_declarations_changes_neither_label_nor_digest(
    service: GenesisService, edit: str
) -> None:
    source = _score_package(service.workspace)
    build = _compile(service, source)
    expected = _closure_digest(build, "score")
    editable = source / "code" / "declarations.yaml"
    if edit == "deleted":
        editable.unlink()
    else:
        editable.write_text(
            yaml.safe_dump(
                _declarations([_entry("score", assumption="Edited after compile.")]),
                sort_keys=False,
            )
        )

    manifest = _completed(service, build)

    assert manifest["executor_code"]["score"][DIGEST] == expected
    assert manifest.get(KEY) == {"score": DECLARED}


def _mixed_package(workspace: Path, name: str = "pkg") -> Path:
    return _package(
        workspace,
        name,
        [
            _process("outside", OUTSIDE_COMPUTATIONAL),
            _process("score", "package:rules:score"),
            _marked(),
        ],
        [_entry("score")],
    )


MIXED = {"outside": OUTSIDE, "score": DECLARED, "marked": CALLER}
SUPPLY = {"marked": lambda _invocation: {"marks": 1}}


def test_a_mixed_build_labels_outside_declared_and_caller_code(service: GenesisService) -> None:
    build = _compile(service, _mixed_package(service.workspace))

    manifest = _completed(service, build, overrides=SUPPLY)

    assert manifest.get(KEY) == MIXED
    assert set(manifest["executor_code"]["outside"]) == {"reference", "source_sha256"}
    assert set(manifest["executor_code"]["score"]) == {"reference", "source_sha256", DIGEST}
    text = json.dumps({"execution": manifest["execution"], "code": manifest["executor_code"]})
    for word in (KEY, "outside_code", "opaque", "supplied_by_caller", "effects_checked"):
        assert word not in text


@pytest.mark.parametrize("mode", [ReplayMode.FULL, ReplayMode.PARTIAL], ids=["full", "partial"])
def test_a_replay_child_states_its_source_s_labels(
    service: GenesisService, mode: ReplayMode
) -> None:
    build = _compile(service, _mixed_package(service.workspace))
    source = _completed(service, build, "source", SUPPLY)
    assert source.get(KEY) == MIXED

    child = service.get_run(_replay(service, "source", mode))["manifest"]

    assert child.get(KEY) == MIXED
    assert child["executor_code"]["score"][DIGEST] == source["executor_code"]["score"][DIGEST]


def test_the_labels_survive_a_bundle_round_trip_and_a_replay_of_the_import(
    tmp_path: Path,
) -> None:
    sender = GenesisService(tmp_path / "ws-a")
    try:
        build = _compile(sender, _mixed_package(sender.workspace))
        exported = _completed(sender, build, "run", SUPPLY)
        assert exported.get(KEY) == MIXED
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
        imported = receiver.get_run("imp")["manifest"]
        assert imported.get(KEY) == MIXED

        child = receiver.get_run(_replay(receiver, "imp", ReplayMode.FULL))["manifest"]
        assert child.get(KEY) == MIXED
    finally:
        receiver.close()


# --- Criterion 11: documentation -----------------------------------------------


ARCHITECTURE = Path(__file__).resolve().parents[1] / "docs" / "GENESIS_Architecture.md"


def _paragraph(text: str, heading: str) -> str:
    start = text.index(heading)
    end = text.find("\n**", start + len(heading))
    return text[start : end if end != -1 else len(text)]


@pytest.mark.skipif(not ARCHITECTURE.is_file(), reason="docs/GENESIS_Architecture.md is private")
def test_the_architecture_page_describes_the_digest_and_the_labels() -> None:
    text = ARCHITECTURE.read_text()

    references = _paragraph(text, "**Study-code references.**")
    assert DIGEST in references
    assert "canonical" in references
    assert "RUN_CODE_CHANGED" in references and "REPLAY_CODE_CHANGED" in references

    labels = _paragraph(text, "**Process code labels")
    row = re.search(r"^\|\s*`package:<module>:<function>`.*$", labels, re.MULTILINE)
    assert row is not None
    assert "false" in row.group(0).split("|")[3]
    assert "does not read" not in labels

    run_row = next(line for line in text.splitlines() if line.startswith("| Run |"))
    assert "until declarations are read" not in run_row
