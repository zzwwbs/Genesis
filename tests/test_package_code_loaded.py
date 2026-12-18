"""A `package:<module>:<function>` process runs the build's own closure code.

Slice `package-code-loaded` (Issue #307). Before it, `_resolve_callable`
split `package:rules:score` at the first colon and imported a module named
`package`, and `_executor_code_identity` walked `sys.path` for that module and
found none, so every run of such a build was refused with `RUN_CODE_UNPINNED`
in the preflight. Slice #305 already copies `code/*.py` into the build's
`closure/code/`; these tests pin that the run loads exactly those bytes, under
`genesis_package_<package_closure_digest[:16]>_<module>`, records their digest,
refuses a resume or replay whose closure code changed, and writes nothing into
the build while loading, even with bytecode writing enabled.

Packages are written into the workspace (compile refuses a source outside it),
as `tests/test_engine_gaps.py` does. Everything runs offline: the executors are
computational or stochastic study code, or test-supplied overrides.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.replay import ReplayMode
from genesis.service import GenesisService

STUDY_ID = "package-code-study"

SCORE = 111  # what the closure's `score` returns
EDITED = 222  # what the editable package's `score` returns after compile
ON_PATH = 333  # what a `rules` module on sys.path returns

RULES = f"""\
import random


def score(invocation):
    return {{"counter": {SCORE}, "module": __name__}}


def draw(invocation, rng):
    assert isinstance(rng, random.Random)
    return {{"counter": 1000 + rng.randint(0, 5), "module": __name__}}


def tick(invocation):
    return {{"ticks": 1}}


NOT_CALLABLE = 5
"""


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    """Each test loads package code afresh; no cached module masks a test."""
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name in {"rules", "package"}:
            sys.modules.pop(name, None)


def _process(
    process_id: str,
    reference: str,
    *,
    mode: str = "computational",
    effects: tuple[str, ...] = ("counter", "module"),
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


def _declarations_for(processes: list[dict[str, Any]]) -> dict[str, Any]:
    """A passing declaration for each well-formed `package:` reference of ``processes``.

    Issue #321 refuses a path compile of a reference with no bound declaration,
    so a fixture whose test needs a valid, available reference declares it.
    Issue #331 refuses at run time a state field the declaration's `writes` does
    not name, so each entry names the state effects of the process binding it.
    """
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for process in processes:
        executor = process["executor"]
        reference = str(next(iter(executor["parameters"].values())))
        parts = reference.split(":")
        if len(parts) != 3 or parts[0] != "package":
            continue
        module, function = parts[1], parts[2]
        if not (module.isidentifier() and function.isidentifier()) or (module, function) in seen:
            continue
        seen.add((module, function))
        entries.append(
            {
                "id": f"{module}-{function}",
                "module": module,
                "function": function,
                "assumption": f"The {function} rule sets the state it names.",
                "draws_random": executor["mode"] == "stochastic",
                "rationale": "No core executor carries this rule.",
                "writes": {"states": [effect["field"] for effect in process["state_effects"]]},
            }
        )
    return {"schema_version": "1.0", "study_id": STUDY_ID, "functions": entries}


def _package(
    workspace: Path,
    name: str,
    processes: list[dict[str, Any]],
    code: dict[str, str] | None = None,
    *,
    declare: bool = True,
) -> Path:
    """A minimal valid package under the workspace, with `code/` files added.

    With ``declare``, `code/declarations.yaml` declares each well-formed
    `package:` reference, as Issue #321 requires of a path compile.
    """
    source = workspace / name
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    files: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": ["counter", "module", "ticks"]}],
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 0},
                {"id": "module", "value_type": "string", "initial": ""},
                {"id": "ticks", "value_type": "integer", "initial": 0},
            ],
        },
        "openness": {"processes": processes},
    }
    for file_name, value in files.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    if code:
        for relative, text in code.items():
            path = source / "code" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        if declare:
            (source / "code" / "declarations.yaml").write_text(
                yaml.safe_dump(_declarations_for(processes), sort_keys=False)
            )
    return source


def _score_package(
    workspace: Path,
    name: str = "pkg",
    rules: str = RULES,
    reference: str = "package:rules:score",
    *,
    declare: bool = True,
) -> Path:
    return _package(
        workspace, name, [_process("score", reference)], {"rules.py": rules}, declare=declare
    )


def _compile(service: GenesisService, source: Path, name: str = "build") -> Path:
    return Path(service.compile_study(source, f"builds/{name}")["path"])


def _compile_imported(service: GenesisService, source: Path, name: str = "build") -> Path:
    """Import, approve and compile ``source`` as a stored specification.

    Issue #321 admits an undeclared, malformed or unavailable `package:`
    reference only from a specification whose record says it was imported.
    """
    service.import_package(source)
    version = int(service.get_specification(STUDY_ID)["version"])
    service.approve_specification(STUDY_ID, version, "researcher")
    compiled = service.compile_study(None, f"builds/{name}", specification_id=STUDY_ID)
    return Path(compiled["path"])


def _start(service: GenesisService, build: Path, run_id: str = "r") -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": str(build)})


def _state(service: GenesisService, run_id: str) -> dict[str, Any]:
    _version, state = service.persistence.latest_json_state(run_id)
    return dict(state)


def _closure_digest(build: Path) -> str:
    manifest = json.loads((build / "build_manifest.json").read_text())
    return str(manifest["package_closure_digest"])


def _expected_module_name(build: Path, module: str = "rules") -> str:
    return f"genesis_package_{_closure_digest(build)[:16]}_{module}"


def _closure_file(build: Path, module: str = "rules") -> Path:
    return build / "closure" / "code" / f"{module}.py"


def _declaration_digest(build: Path, module: str = "rules", function: str = "score") -> str:
    """Issue #329: sha256 of the canonical JSON of the closure entry binding the reference."""
    from genesis.execution_manifest import canonical_json

    document = yaml.safe_load((build / "closure" / "code" / "declarations.yaml").read_bytes())
    (entry,) = [
        item
        for item in document["functions"]
        if item.get("module") == module and item.get("function") == function
    ]
    return hashlib.sha256(canonical_json(entry).encode("utf-8")).hexdigest()


def _make_writable(path: Path) -> None:
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)


def _rewrite_closure_code(build: Path, text: str) -> None:
    target = _closure_file(build)
    _make_writable(target.parent)
    _make_writable(target)
    target.write_text(text)


def _snapshot(build: Path) -> dict[str, bytes]:
    closure = build / "closure"
    return {
        path.relative_to(closure).as_posix(): path.read_bytes()
        for path in sorted(closure.rglob("*"))
        if path.is_file()
    }


def _bypass_build_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for `verify_build`, which refuses a changed or unlisted closure member."""
    monkeypatch.setattr(StudyCompiler, "verify_build", staticmethod(lambda path: True))


def _pausing_override(service: GenesisService, run_id: str) -> Callable[[Any], dict[str, Any]]:
    """An override for the `tick` process that pauses the run the first time it runs.

    `tick` runs after `score` in the same phase, so the package function has run
    once by the time the run pauses. The status provider then sees `paused` and
    stops the run, as a researcher's Pause does.
    """
    calls: list[int] = []

    def pause(_invocation: Any) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            run = service.get_run(run_id)
            service.transition_run(run_id, "paused", run["version"])
        return {"ticks": 0}

    return pause


def _pausable_package(workspace: Path, name: str = "pkg", rules: str = RULES) -> Path:
    return _package(
        workspace,
        name,
        [
            _process("score", "package:rules:score"),
            _process("tick", "package:rules:tick", effects=("ticks",), after=("score",)),
        ],
        {"rules.py": rules},
    )


def _paused_run(service: GenesisService, build: Path, run_id: str) -> None:
    _start(service, build, run_id)
    result = service.execute_run(
        run_id, executor_overrides={"tick": _pausing_override(service, run_id)}
    )
    assert result["status"] == "paused", result["status"]
    # The package function ran before the pause.
    assert _state(service, run_id)["counter"] == SCORE


@pytest.fixture
def service(tmp_path: Path) -> Iterator[GenesisService]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    opened = GenesisService(workspace)
    try:
        yield opened
    finally:
        opened.close()


# --- A package function runs from the closure (criteria 1-4, 11) ---------------


def test_a_computational_package_function_runs_from_the_closure(
    service: GenesisService,
) -> None:
    """Criteria 1 and 11: `package:rules:score` runs and is not refused as unpinned."""
    build = _compile(service, _score_package(service.workspace))
    _start(service, build)
    result = service.execute_run("r")
    assert result["status"] == "completed"
    state = _state(service, "r")
    assert state["counter"] == SCORE
    assert state["module"] == _expected_module_name(build)


def test_a_stochastic_package_function_receives_the_seeded_stream(
    service: GenesisService,
) -> None:
    """Criterion 1: `package:rules:draw` is called with the run's random stream."""
    source = _package(
        service.workspace,
        "pkg",
        [_process("draw", "package:rules:draw", mode="stochastic")],
        {"rules.py": RULES},
    )
    build = _compile(service, source)
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    state = _state(service, "r")
    assert 1000 <= state["counter"] <= 1005
    assert state["module"] == _expected_module_name(build)


def test_neither_the_editable_package_nor_sys_path_changes_what_runs(
    service: GenesisService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2."""
    source = _score_package(service.workspace)
    build = _compile(service, source)
    (source / "code" / "rules.py").write_text(RULES.replace(str(SCORE), str(EDITED)))
    on_path = tmp_path / "on_path"
    on_path.mkdir()
    (on_path / "rules.py").write_text(
        f"def score(invocation):\n    return {{'counter': {ON_PATH}, 'module': __name__}}\n"
    )
    monkeypatch.syspath_prepend(str(on_path))
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    assert _state(service, "r")["counter"] == SCORE


def test_the_module_is_named_from_the_closure_digest_and_touches_no_path(
    service: GenesisService,
) -> None:
    """Criterion 3: the name, `sys.path` unchanged, no bare `rules` module."""
    build = _compile(service, _score_package(service.workspace))
    _start(service, build)
    path_before = list(sys.path)
    assert "rules" not in sys.modules
    assert service.execute_run("r")["status"] == "completed"
    assert sys.path == path_before
    assert "rules" not in sys.modules
    name = _expected_module_name(build)
    assert _state(service, "r")["module"] == name


def test_a_package_module_named_after_an_imported_module_does_not_collide(
    service: GenesisService,
) -> None:
    """Criterion 3: `code/json.py` neither replaces nor is replaced by `json`."""
    import json as stdlib_json

    source = _package(
        service.workspace,
        "pkg",
        [_process("score", "package:json:score")],
        {"json.py": RULES},
    )
    build = _compile(service, source)
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    assert sys.modules["json"] is stdlib_json
    assert not hasattr(sys.modules["json"], "score")
    state = _state(service, "r")
    assert state["counter"] == SCORE
    assert state["module"] == _expected_module_name(build, "json")


def test_two_builds_with_different_code_each_run_their_own(service: GenesisService) -> None:
    """Criterion 4: one interpreter, one service, two builds, two module names."""
    first = _compile(service, _score_package(service.workspace, "first"), "first")
    second = _compile(
        service,
        _score_package(service.workspace, "second", RULES.replace(str(SCORE), str(EDITED))),
        "second",
    )
    assert _closure_digest(first) != _closure_digest(second)
    _start(service, first, "r1")
    _start(service, second, "r2")
    assert service.execute_run("r1")["status"] == "completed"
    assert service.execute_run("r2")["status"] == "completed"
    one, two = _state(service, "r1"), _state(service, "r2")
    assert one["counter"] == SCORE
    assert two["counter"] == EDITED
    assert one["module"] == _expected_module_name(first)
    assert two["module"] == _expected_module_name(second)
    assert one["module"] != two["module"]


def test_two_builds_in_two_workspaces_each_run_their_own(tmp_path: Path) -> None:
    """Criterion 4: two services, one after the other, in one interpreter."""
    results = []
    for name, value in (("a", SCORE), ("b", EDITED)):
        workspace = tmp_path / name
        workspace.mkdir()
        opened = GenesisService(workspace)
        try:
            rules = RULES.replace(str(SCORE), str(value))
            build = _compile(opened, _score_package(workspace, rules=rules))
            _start(opened, build)
            assert opened.execute_run("r")["status"] == "completed"
            state = _state(opened, "r")
            assert state["counter"] == value
            assert state["module"] == _expected_module_name(build)
            results.append(state["module"])
        finally:
            opened.close()
    assert results[0] != results[1]


# --- Refusals (criteria 5-7) ---------------------------------------------------


@pytest.mark.parametrize(
    "reference",
    ["package:absent:score", "package:rules:nothere", "package:rules:NOT_CALLABLE"],
    ids=["absent-module", "absent-function", "not-callable"],
)
def test_an_unavailable_package_reference_is_refused_before_the_run(
    service: GenesisService, reference: str
) -> None:
    """Criterion 5 (and 11: a module file alone does not make a reference valid)."""
    source = _score_package(service.workspace, reference=reference, declare=False)
    build = _compile_imported(service, source)
    _start(service, build)
    with pytest.raises(ValueError) as caught:
        service.execute_run("r")
    message = str(caught.value)
    assert message.startswith("EXECUTOR_UNAVAILABLE:"), message
    assert reference in message
    assert service.get_run("r")["status"] == "created"


_OPENED: list[str] = []
_RECORDING: list[bool] = [False]
_HOOKED: list[bool] = [False]


def _record_opens(event: str, args: tuple[Any, ...]) -> None:
    if _RECORDING[0] and event == "open" and args and isinstance(args[0], (str, bytes, Path)):
        _OPENED.append(os.fsdecode(args[0]))


@pytest.mark.parametrize(
    "reference",
    ["package:helpers.util:f", "package:../x:f", "package::f", "package:rules:"],
    ids=["dotted", "relative", "empty-module", "empty-function"],
)
def test_a_malformed_package_reference_is_refused_and_never_imported(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, reference: str
) -> None:
    """Criterion 6.

    Decoys sit where a careless resolver would look: `code/helpers/util.py`
    (carried in the closure by #305), `x.py` beside the build, and a module
    named `package` on `sys.path`. Each defines a callable `f`, so a refusal
    shows none of them was used. File opens are recorded through an audit hook
    only while `execute_run` runs; no `.py` file under the test's directory
    outside the build's `closure/code/` may be opened.
    """
    decoy = "def f(invocation):\n    return {'counter': 999}\n"
    source = _package(
        service.workspace,
        "pkg",
        [_process("score", reference)],
        {"rules.py": RULES, "helpers/util.py": decoy},
        declare=False,
    )
    build = _compile_imported(service, source)
    (build.parent / "x.py").write_text(decoy)
    outside = service.workspace.parent / "outside"
    outside.mkdir()
    (outside / "package.py").write_text(decoy)
    monkeypatch.syspath_prepend(str(outside))

    imported: list[str] = []
    real_import = importlib.import_module

    def recording_import(name: str, package: str | None = None) -> Any:
        imported.append(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", recording_import)
    if not _HOOKED[0]:
        sys.addaudithook(_record_opens)
        _HOOKED[0] = True
    _start(service, build)
    _OPENED.clear()
    _RECORDING[0] = True
    try:
        with pytest.raises(ValueError) as caught:
            service.execute_run("r")
    finally:
        _RECORDING[0] = False
    message = str(caught.value)
    assert message.startswith("EXECUTOR_UNAVAILABLE:"), message
    assert reference in message
    assert service.get_run("r")["status"] == "created"
    assert not any(name == "package" or name.startswith("package.") for name in imported)
    assert "package" not in sys.modules
    code_dir = (build / "closure" / "code").resolve()
    root = service.workspace.parent.resolve()
    for opened in _OPENED:
        path = Path(opened).resolve()
        if path.suffix != ".py" or not path.is_relative_to(root):
            continue
        assert path.parent == code_dir and path.name != "util.py", opened


def test_an_override_replaces_an_unavailable_package_reference(
    service: GenesisService,
) -> None:
    """Criterion 7: with an override the reference is not resolved or refused."""
    source = _score_package(service.workspace, reference="package:absent:score", declare=False)
    build = _compile_imported(service, source)
    _start(service, build)
    result = service.execute_run(
        "r", executor_overrides={"score": lambda _invocation: {"counter": 7, "module": "x"}}
    )
    assert result["status"] == "completed"
    assert _state(service, "r")["counter"] == 7


# --- Pinning and change checks (criteria 8-10) ---------------------------------


def test_the_run_manifest_records_the_closure_file_digest(service: GenesisService) -> None:
    """Criterion 8: the record and its coverage by `executor_code_digest`."""
    from genesis.execution_manifest import executor_code_digest

    build = _compile(service, _score_package(service.workspace))
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    manifest = service.get_run("r")["manifest"]
    expected = hashlib.sha256(_closure_file(build).read_bytes()).hexdigest()
    assert manifest["executor_code"]["score"] == {
        "reference": "package:rules:score",
        "source_sha256": expected,
        "declaration_sha256": _declaration_digest(build),
    }
    digest = manifest["execution"]["executor_code_digest"]
    assert digest
    assert digest == executor_code_digest(manifest["executor_code"])


def test_the_record_is_built_without_importing_the_module(service: GenesisService) -> None:
    """Criterion 8: a module that raises at import still yields its record."""
    raising = 'raise RuntimeError("imported")\n\ndef score(invocation):\n    return {}\n'
    build = _compile(service, _score_package(service.workspace, rules=raising))
    _start(service, build)
    modules_before = set(sys.modules)
    run = service._attach_run_manifest(service.get_run("r"))
    expected = hashlib.sha256(raising.encode()).hexdigest()
    assert run["manifest"]["executor_code"]["score"] == {
        "reference": "package:rules:score",
        "source_sha256": expected,
        "declaration_sha256": _declaration_digest(build),
    }
    assert not any(
        name.startswith("genesis_package_") for name in set(sys.modules) - modules_before
    )


def test_resuming_after_the_closure_code_changed_is_refused(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 9, resume.

    The run is paused after `score` ran, then the build's `closure/code/rules.py`
    is rewritten. `build_manifest.json` is untouched, so the build-unchanged
    check passes; `StudyCompiler.verify_build`, which would refuse the changed
    closure member first, is bypassed so the code check is the one exercised.
    """
    build = _compile(service, _pausable_package(service.workspace))
    _paused_run(service, build, "r")
    _rewrite_closure_code(build, RULES.replace(str(SCORE), str(EDITED)))
    _bypass_build_verification(monkeypatch)
    with pytest.raises(ValueError) as caught:
        service.resume_run("r")
    message = str(caught.value)
    assert message.startswith("RUN_CODE_CHANGED:"), message
    assert "score" in message
    assert service.get_run("r")["status"] == "paused"


def test_replaying_after_the_closure_code_changed_is_refused(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 9, replay; `verify_build` bypassed as in the resume case."""
    build = _compile(service, _score_package(service.workspace))
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    _rewrite_closure_code(build, RULES.replace(str(SCORE), str(EDITED)))
    _bypass_build_verification(monkeypatch)
    with pytest.raises(ValueError) as caught:
        service.replay_run("r", mode=ReplayMode.FULL)
    message = str(caught.value)
    assert message.startswith("REPLAY_CODE_CHANGED:"), message
    assert "score" in message


def test_an_unchanged_package_run_resumes(service: GenesisService) -> None:
    """Criterion 10, resume."""
    build = _compile(service, _pausable_package(service.workspace))
    _paused_run(service, build, "r")
    assert service.resume_run("r")["status"] == "completed"
    state = _state(service, "r")
    assert state["counter"] == SCORE
    assert state["ticks"] == 1  # the closure's `tick` ran once the override was gone


def test_an_unchanged_package_run_replays_the_closure_function(
    service: GenesisService,
) -> None:
    """Criterion 10, replay: the child runs the closure's `score`."""
    build = _compile(service, _score_package(service.workspace))
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    child = service.replay_run("r", mode=ReplayMode.FULL)["run_id"]
    assert service.get_run(child)["status"] == "completed"
    state = _state(service, child)
    assert state["counter"] == SCORE
    assert state["module"] == _expected_module_name(build)


# --- The closure stays intact (criteria 12-13) ---------------------------------


@pytest.fixture
def bytecode_enabled() -> Iterator[None]:
    """Bytecode writing on, whatever `PYTHONDONTWRITEBYTECODE` says; restored after."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = False
    try:
        yield
    finally:
        sys.dont_write_bytecode = previous


def _assert_closure_intact(build: Path, snapshot: dict[str, bytes]) -> None:
    assert _snapshot(build) == snapshot
    assert not (build / "closure" / "code" / "__pycache__").exists()
    assert not list((build / "closure").rglob("*.pyc"))
    assert StudyCompiler.verify_build(build)
    # The loader did not turn bytecode writing off for the process.
    assert sys.dont_write_bytecode is False


def test_running_replaying_and_resuming_write_nothing_into_the_closure(
    service: GenesisService, bytecode_enabled: None
) -> None:
    """Criterion 12: `execute_run`, `replay_run`, then a paused run resumed."""
    build = _compile(service, _pausable_package(service.workspace))
    snapshot = _snapshot(build)
    assert "code/rules.py" in snapshot

    _start(service, build, "r1")
    assert service.execute_run("r1")["status"] == "completed"
    assert _state(service, "r1")["counter"] == SCORE
    _assert_closure_intact(build, snapshot)

    child = service.replay_run("r1", mode=ReplayMode.FULL)["run_id"]
    assert service.get_run(child)["status"] == "completed"
    _assert_closure_intact(build, snapshot)

    _paused_run(service, build, "r2")
    _assert_closure_intact(build, snapshot)
    assert service.resume_run("r2")["status"] == "completed"
    _assert_closure_intact(build, snapshot)


def test_a_matching_bytecode_cache_in_the_closure_is_not_used(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Criterion 13.

    After compile, a `.pyc` whose header matches `closure/code/rules.py`'s size
    and modification time, and whose code returns another value, is planted in
    `closure/code/__pycache__/`. The default source loader is first shown to use
    it. `verify_build`, which refuses the unlisted file, is bypassed so the run
    reaches the loader. The source is made unique to this test so no module a
    previous load cached can stand in for a fresh load.
    """
    rules = RULES + f"\n# {tmp_path.name}\n"
    build = _compile(service, _score_package(service.workspace, rules=rules))
    source_file = _closure_file(build)
    status = source_file.stat()
    planted_source = RULES.replace(str(SCORE), str(ON_PATH))
    planted = compile(planted_source, str(source_file), "exec")
    from importlib import _bootstrap_external

    data = _bootstrap_external._code_to_timestamp_pyc(  # type: ignore[attr-defined]
        planted, int(status.st_mtime), status.st_size
    )
    cache = Path(importlib.util.cache_from_source(str(source_file)))
    _make_writable(source_file.parent)
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(data)
    os.utime(source_file, (status.st_atime, status.st_mtime))

    probe_spec = importlib.util.spec_from_file_location("planted_pyc_probe", source_file)
    assert probe_spec is not None and probe_spec.loader is not None
    probe = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe)
    assert probe.score(None)["counter"] == ON_PATH, "the planted cache would not be used"

    _bypass_build_verification(monkeypatch)
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    assert _state(service, "r")["counter"] == SCORE


# --- Outside code is unchanged (criterion 14) ----------------------------------


@pytest.mark.parametrize(
    ("mode", "reference", "field"),
    [
        ("computational", "tests.executor_functions:computational_double", "counter"),
        ("stochastic", "tests.executor_functions:stochastic_tick", "counter"),
    ],
    ids=["computational", "stochastic"],
)
def test_an_outside_reference_resolves_and_is_recorded_as_before(
    service: GenesisService, mode: str, reference: str, field: str
) -> None:
    """Criterion 14: outside `module:attribute` code is resolved and recorded as today."""
    import tests.executor_functions as functions
    from genesis.service import _resolve_callable

    assert _resolve_callable(reference) is getattr(functions, reference.partition(":")[2])
    source = _package(
        service.workspace,
        "pkg",
        [_process("p", reference, mode=mode, effects=(field,))],
    )
    build = _compile(service, source)
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    record = service.get_run("r")["manifest"]["executor_code"]["p"]
    module_file = Path(str(functions.__file__))
    assert record == {
        "reference": reference,
        "source_sha256": hashlib.sha256(module_file.read_bytes()).hexdigest(),
    }


def test_a_one_colon_package_reference_is_an_outside_module_named_package(
    service: GenesisService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 14: `package:score` names the attribute `score` of a module `package`."""
    outside = tmp_path / "outside"
    outside.mkdir()
    text = "def score(invocation):\n    return {'counter': 55, 'module': __name__}\n"
    (outside / "package.py").write_text(text)
    monkeypatch.syspath_prepend(str(outside))
    build = _compile(service, _score_package(service.workspace, reference="package:score"))
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    state = _state(service, "r")
    assert state == {**state, "counter": 55, "module": "package"}
    record = service.get_run("r")["manifest"]["executor_code"]["score"]
    assert record == {
        "reference": "package:score",
        "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
