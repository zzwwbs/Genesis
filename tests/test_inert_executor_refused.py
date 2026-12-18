"""A deterministic process that declares work is refused unless its executor is supplied.

Finding BA of the 2026-12-07 guided clickbait test: five platform rules were
drafted as ``deterministic`` processes with state effects. That mode's executor
returns ``{}``, so the build compiled with only an ``EXECUTOR_INERT`` warning and
a run would have delivered no feeds, settled nothing and ranked nothing.

Compile now refuses such a process by name (``EXECUTOR_INERT``, an error), unless
its executor is marked ``supplied_at_run_time: true`` -- the author's statement
that the run supplies the callable through ``executor_overrides``. The marker is
accepted only on ``deterministic`` and is left out of the canonical dump unless
set, so an unmarked package hashes as before.

The slice's names (``ExecutorBinding``, ``StudyCompiler``, ``ValidationIssue``)
are imported inside each test, so this file collects before the slice exists.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

# --- helpers ----------------------------------------------------------------------


def _write_package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    models: list[dict[str, Any]] | None = None,
    mappings: list[dict[str, Any]] | None = None,
    files: dict[str, str] | None = None,
    study_id: str = "inert-study",
) -> Path:
    """A minimal package around ``processes`` (after ``_write_package`` in test_engine_gaps)."""
    source = root / "pkg"
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": study_id}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": study_id},
        "theory": {"theory_family": "exploratory", "process_mappings": mappings or []},
        "domain": {
            "states": [{"id": "counter", "value_type": "integer", "initial": 2}],
            "artifacts": [{"id": "note"}],
            "visibility": [{"id": "ctx", "allow": ["counter"]}],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": models or []},
        "openness": {"processes": processes},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    for relative, text in {"schemas/note-schema.yaml": "type: object\n", **(files or {})}.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return source


def _process(
    pid: str,
    executor: dict[str, Any],
    *,
    effects: bool = False,
    outputs: bool = False,
) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": pid,
        "executor": executor,
        "context_policy": "ctx",
        "trigger": {"phase": 0, "repeat": True},
    }
    if effects:
        process["state_effects"] = [{"field": "counter", "op": "set"}]
    if outputs:
        process["outputs"] = [{"artifact_type": "note", "schema_ref": "note-schema"}]
    return process


def _refused(source: Path, build: Path) -> list[Any]:
    """Compile ``source`` expecting a refusal; return its issues."""
    from genesis.compiler import StudyCompiler, ValidationIssue

    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(source).compile(build)
    return list(raised.value.issues)


def _nothing_written(build: Path) -> bool:
    return not build.exists() or not any(build.iterdir())


def _inert(issues: list[Any]) -> list[Any]:
    return [issue for issue in issues if issue.code == "EXECUTOR_INERT"]


def _report_entries(build: Path) -> list[dict[str, Any]]:
    report = json.loads((build / "validation_report.json").read_text())
    entries: list[dict[str, Any]] = []
    for value in report.values():
        if isinstance(value, list):
            entries.extend(item for item in value if isinstance(item, dict))
    return entries


MARKED = {"mode": "deterministic", "supplied_at_run_time": True}

# --- criterion 1: an inert process with state effects is refused ------------------


@pytest.mark.parametrize(
    "executor",
    [{"mode": "deterministic"}, {}],
    ids=["explicit-deterministic", "empty-executor"],
)
def test_an_inert_process_with_state_effects_is_refused(
    tmp_path: Path, executor: dict[str, Any]
) -> None:
    source = _write_package(tmp_path, [_process("settle", executor, effects=True)])
    build = tmp_path / "build"
    issues = _refused(source, build)
    inert = _inert(issues)
    assert len(inert) == 1
    assert inert[0].severity == "error"
    assert "settle" in inert[0].message
    assert _nothing_written(build)


# --- criterion 2: outputs alone are refused; no declared work compiles ------------


def test_an_inert_process_with_outputs_and_no_effects_is_refused(tmp_path: Path) -> None:
    source = _write_package(
        tmp_path, [_process("publish", {"mode": "deterministic"}, outputs=True)]
    )
    build = tmp_path / "build"
    inert = _inert(_refused(source, build))
    assert len(inert) == 1
    assert "publish" in inert[0].message
    assert _nothing_written(build)


def test_a_deterministic_process_declaring_no_work_compiles_unnamed(tmp_path: Path) -> None:
    from genesis.compiler import StudyCompiler

    source = _write_package(tmp_path, [_process("watch", {"mode": "deterministic"})])
    build = tmp_path / "build"
    StudyCompiler(source).compile(build)
    entries = _report_entries(build)
    assert not [entry for entry in entries if entry.get("code") == "EXECUTOR_INERT"]
    assert not [entry for entry in entries if "watch" in json.dumps(entry)]


# --- criterion 3: the message says what to do; every inert process is reported ----


def test_the_refusal_says_how_to_bind_or_mark_the_executor(tmp_path: Path) -> None:
    source = _write_package(tmp_path, [_process("settle", {}, effects=True)])
    (issue,) = _inert(_refused(source, tmp_path / "build"))
    text = issue.message
    assert "computational" in text
    assert "entry_point" in text
    assert "supplied_at_run_time: true" in text


def test_every_inert_process_is_reported_in_one_compile(tmp_path: Path) -> None:
    source = _write_package(
        tmp_path,
        [
            _process("settle", {"mode": "deterministic"}, effects=True),
            _process("publish", {}, outputs=True),
        ],
    )
    build = tmp_path / "build"
    inert = _inert(_refused(source, build))
    assert len(inert) == 2
    # One issue for each process, each naming its own.
    assert sorted(
        [pid for pid in ("settle", "publish") if pid in issue.message] for issue in inert
    ) == [["publish"], ["settle"]]
    assert _nothing_written(build)


# --- criterion 4: a marked process compiles and the build records the marker ------


@pytest.mark.parametrize(
    ("effects", "outputs"),
    [(True, False), (False, True)],
    ids=["state-effects", "outputs"],
)
def test_a_marked_process_compiles_and_carries_the_marker(
    tmp_path: Path, effects: bool, outputs: bool
) -> None:
    from genesis.compiler import StudyCompiler

    source = _write_package(
        tmp_path, [_process("settle", dict(MARKED), effects=effects, outputs=outputs)]
    )
    build = tmp_path / "build"
    StudyCompiler(source).compile(build)
    entries = _report_entries(build)
    assert not [entry for entry in entries if entry.get("code") == "EXECUTOR_INERT"]
    processes = json.loads((build / "processes.json").read_text())
    (settle,) = [process for process in processes if process["id"] == "settle"]
    assert settle["executor"]["supplied_at_run_time"] is True
    assert settle["executor"]["mode"] == "deterministic"


# --- criterion 5: an unmarked binding dumps exactly as before ---------------------

# Each mode with the fields its validator requires, and the dump it had at 3d3bc81.
_UNMARKED_BINDINGS: list[tuple[dict[str, Any], dict[str, Any]]] = [
    (
        {"mode": "deterministic"},
        {"mode": "deterministic", "model_profile": None, "extension_ref": None, "parameters": {}},
    ),
    (
        {},
        {"mode": "deterministic", "model_profile": None, "extension_ref": None, "parameters": {}},
    ),
    (
        {"mode": "stochastic", "parameters": {"function": "m:f"}},
        {
            "mode": "stochastic",
            "model_profile": None,
            "extension_ref": None,
            "parameters": {"function": "m:f"},
        },
    ),
    (
        {"mode": "generative", "model_profile": "m"},
        {"mode": "generative", "model_profile": "m", "extension_ref": None, "parameters": {}},
    ),
    (
        {"mode": "semantic-evaluator", "model_profile": "m"},
        {
            "mode": "semantic-evaluator",
            "model_profile": "m",
            "extension_ref": None,
            "parameters": {},
        },
    ),
    (
        {"mode": "rule", "parameters": {"rules": []}},
        {"mode": "rule", "model_profile": None, "extension_ref": None, "parameters": {"rules": []}},
    ),
    (
        {"mode": "state-transition", "parameters": {"operations": []}},
        {
            "mode": "state-transition",
            "model_profile": None,
            "extension_ref": None,
            "parameters": {"operations": []},
        },
    ),
    (
        {"mode": "computational", "parameters": {"entry_point": "m:f"}},
        {
            "mode": "computational",
            "model_profile": None,
            "extension_ref": None,
            "parameters": {"entry_point": "m:f"},
        },
    ),
    (
        {"mode": "extension", "extension_ref": "ext"},
        {"mode": "extension", "model_profile": None, "extension_ref": "ext", "parameters": {}},
    ),
    (
        {"mode": "recorded_artifact"},
        {
            "mode": "recorded_artifact",
            "model_profile": None,
            "extension_ref": None,
            "parameters": {},
        },
    ),
]


@pytest.mark.parametrize(
    ("given", "expected"),
    _UNMARKED_BINDINGS,
    ids=[
        "deterministic",
        "default",
        "stochastic",
        "generative",
        "semantic-evaluator",
        "rule",
        "state-transition",
        "computational",
        "extension",
        "recorded_artifact",
    ],
)
def test_an_unmarked_binding_dumps_as_before(
    given: dict[str, Any], expected: dict[str, Any]
) -> None:
    from genesis.specification.models import ExecutorBinding

    dumped = ExecutorBinding.model_validate(given).model_dump(mode="json")
    assert dumped == expected
    assert "supplied_at_run_time" not in dumped


def test_an_unmarked_process_dump_carries_no_marker_key() -> None:
    """The canonical hashing input of a whole process, not only its binding."""
    from genesis.specification.models import OpennessSpec

    openness = OpennessSpec.model_validate(
        {
            "schema_version": "1.0",
            "study_id": "inert-study",
            "processes": [_process("watch", {"mode": "deterministic"})],
        }
    )
    dumped = openness.model_dump(mode="json")
    assert "supplied_at_run_time" not in json.dumps(dumped)
    assert dumped["processes"][0]["executor"] == {
        "mode": "deterministic",
        "model_profile": None,
        "extension_ref": None,
        "parameters": {},
    }


# --- criterion 6: the marker is refused on any other mode -------------------------


def _computational_marked(root: Path) -> Path:
    executor = {
        "mode": "computational",
        "parameters": {"entry_point": "executor_functions:computational_double"},
        "supplied_at_run_time": True,
    }
    return _write_package(root, [_process("double", executor, effects=True)])


def _generative_marked(root: Path) -> Path:
    process = _process(
        "write",
        {"mode": "generative", "model_profile": "m", "supplied_at_run_time": True},
        outputs=True,
    )
    process.update(
        {"prompt_ref": "write-post", "openness_rationale": "x", "closure_rationale": "y"}
    )
    return _write_package(
        root,
        [process],
        models=[{"id": "m", "provider": "p", "model": "x"}],
        mappings=[{"process": "write", "theory_function": "variation"}],
        files={"prompts/write-post.txt": "Write from {context}"},
    )


@pytest.mark.parametrize(
    ("make", "mode"),
    [(_computational_marked, "computational"), (_generative_marked, "generative")],
    ids=["computational", "generative"],
)
def test_the_marker_is_refused_on_a_non_deterministic_mode(
    tmp_path: Path, make: Any, mode: str
) -> None:
    from genesis.compiler import StudyCompiler, ValidationIssue

    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(make(tmp_path)).compile(tmp_path / "build")
    text = str(raised.value)
    assert "supplied_at_run_time" in text
    assert mode in text


def test_the_unmarked_control_packages_compile(tmp_path: Path) -> None:
    """The refusals above are caused by the marker, not by the packages around it."""
    from genesis.compiler import StudyCompiler

    computational = _computational_marked(tmp_path / "c")
    openness = yaml.safe_load((computational / "openness.yaml").read_text())
    openness["processes"][0]["executor"].pop("supplied_at_run_time")
    (computational / "openness.yaml").write_text(yaml.safe_dump(openness, sort_keys=False))
    StudyCompiler(computational).compile(tmp_path / "c" / "build")

    generative = _generative_marked(tmp_path / "g")
    openness = yaml.safe_load((generative / "openness.yaml").read_text())
    openness["processes"][0]["executor"].pop("supplied_at_run_time")
    (generative / "openness.yaml").write_text(yaml.safe_dump(openness, sort_keys=False))
    StudyCompiler(generative).compile(tmp_path / "g" / "build")


# --- criterion 7: a marked process runs with the executor the run supplies --------


def test_a_marked_process_runs_with_the_supplied_executor(tmp_path: Path) -> None:
    from genesis.service import GenesisService

    workspace = tmp_path / "ws"
    workspace.mkdir()
    source = _write_package(workspace, [_process("settle", dict(MARKED), effects=True)])
    service = GenesisService(workspace)
    try:
        build = service.compile_study(source, "builds/inert")["path"]
        service.create_run({"id": "r", "study_id": "inert-study", "build": build})
        run = service.execute_run(
            "r",
            executor_overrides={
                "settle": lambda invocation: {
                    "counter": (
                        invocation.context.data.get("counter", 0) if invocation.context else 0
                    )
                    + 10
                }
            },
        )
        assert run["status"] == "completed"
        _version, state = service.persistence.latest_json_state("r")
        # Initial 2, raised by 10 in each of the rounds the override ran.
        assert state["counter"] > 2
        assert (state["counter"] - 2) % 10 == 0
    finally:
        service.close()
