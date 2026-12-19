"""Undeclared package code compiles only from a specification recorded as imported.

Slice `undeclared-package-code-compile-gate` (Issue #321). Before it, a process
whose `package:<module>:<function>` reference had no declaration in
`code/declarations.yaml` compiled everywhere: by path, from the CLI, in the
guided path's preview and final-stage check, and from any stored
specification. Design note T1 accepts such code only by import, and only when
the package's provenance record says it was imported.

These tests pin that:

- `StudyCompiler` takes a `package_provenance` keyword and trusts it as given;
  it never reads provenance from the source directory;
- `compile_study(None, ..., specification_id=...)` passes the stored
  specification's record, and a path compile passes none;
- a reference with no bound declaration is refused with
  `PACKAGE_CODE_UNDECLARED`, one issue per process naming the process and the
  reference, unless the record's `origin` is exactly `"imported"`;
- a reference is bound when an entry of the `functions` list has a `module`
  and `function` equal to its two parts, even when #317 refuses that entry;
- declarations that are present are still checked on an imported
  specification, and no hash moves.

Packages are written in `tmp_path` or the test's workspace. Guided cases use
the scripted provider of the existing approval tests; no real provider is
called and no Mode-B runner is run.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.service import GenesisService
from tests.private_documents import read_private

GATE = "PACKAGE_CODE_UNDECLARED"
KEY = "package_provenance"
STUDY_ID = "undeclared-gate-study"
SCORE = 111

RULES = f"""\
def score(invocation):
    return {{"counter": {SCORE}}}


def draw(invocation, rng):
    return {{"ticks": 1000 + rng.randint(0, 5)}}


def other(invocation):
    return {{"counter": 1}}
"""

COMPUTATIONAL = ("proc-score", "package:rules:score", "computational")
STOCHASTIC = ("proc-draw", "package:rules:draw", "stochastic")

MALFORMED = ["package:helpers.util:f", "package:../x:f", "package::f", "package:rules:"]
MALFORMED_IDS = ["dotted", "relative", "empty-module", "empty-function"]

IMPORTED = {"origin": "imported", "imported_at": "2026-12-10T00:00:00+00:00", "sessions": []}
NOT_IMPORTED: dict[str, Any] = {
    "elicitation": {"origin": "elicitation", "sessions": ["session-1"]},
    "unknown": {"origin": "unknown", "sessions": []},
    "origin-absent": {"sessions": [], "imported_at": "2026-12-10T00:00:00+00:00"},
    "not-a-mapping": "imported",
}
# The `none` sentinel: no record at all (no keyword, or no `provenance` key).
ABSENT = object()

FIXTURE = Path(__file__).parent / "fixtures" / "specification"
# tests/test_package_code_in_closure.py's pins for tests/fixtures/specification.
FIXTURE_IDENTITY = (
    "238be08bdf7891d0c216919f5cd908862598ba40bc2f2a4d6567cb920f58b3e3",
    "f892ed677216e9212c103a97ce511a26183d7c62f59000603d077b0f2c828323",
    "c9b4cb569cf0f5fe81ba17afa36acad00fa605e52a46bd53709afe02e1c1923a",
)
# Build hashes of the golden studies compiled by StudyCompiler at 37fcb07.
GOLDEN_BUILD_HASHES = {
    "clickbait_mini": "d07c8e1f07d11f96b1c96325bbb799333ac7c977d68247869a79f98dff81c2fe",
    "community_formation": "da57752b487a4af7641119fb3b1cde3f03e4403de1c2a6f101999cd6447d12af",
    "platform_governance": "9983617e10a3a5e77a52b91a33073d27f9bd7eca5e65a0c65898fbf71762612c",
}

# The issue codes the two refused-entry packages of criterion 5 give at 37fcb07.
BASE_UNSTATED_CODES = ["DECLARATION_UNSTATED"]
BASE_DOTTED_MODULE_CODES = ["DECLARATION_INVALID", "DECLARATION_NO_CODE"]


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name in {"rules", "helpers", "package"}:
            sys.modules.pop(name, None)


def _process(process_id: str, reference: str, mode: str = "computational") -> dict[str, Any]:
    key = "function" if mode == "stochastic" else "entry_point"
    field = "ticks" if mode == "stochastic" else "counter"
    return {
        "id": process_id,
        "executor": {"mode": mode, "parameters": {key: reference}},
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": field, "op": "set"}],
    }


def _package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    declarations: Any = None,
    code: dict[str, str] | None = None,
    name: str = "pkg",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """A minimal valid package under ``root`` with `code/rules.py`.

    ``declarations`` is written as YAML when it is a mapping or list, as raw
    text when it is a string, and not at all when it is None. ``metadata`` is
    written as the directory's `metadata.json` when given.
    """
    source = root / name
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    files: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": ["counter", "ticks"]}],
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 0},
                {"id": "ticks", "value_type": "integer", "initial": 0},
            ],
        },
        "openness": {"processes": processes},
    }
    for file_name, value in files.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    for relative, text in (code if code is not None else {"rules.py": RULES}).items():
        path = source / "code" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if declarations is not None:
        path = source / "code" / "declarations.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(declarations, str):
            path.write_text(declarations)
        else:
            path.write_text(yaml.safe_dump(declarations, sort_keys=False))
    if metadata is not None:
        (source / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return source


def _entry(
    declaration_id: str = "score",
    module: str = "rules",
    function: str = "score",
    *,
    draws_random: bool = False,
) -> dict[str, Any]:
    return {
        "id": declaration_id,
        "module": module,
        "function": function,
        "assumption": f"The {function} rule sets its state.",
        "draws_random": draws_random,
        "rationale": "No core executor carries this rule.",
        # Issue #323: a bound declaration states its evidence under an
        # elicitation record, which this file's elicitation cases pass.
        "evidence_refs": ["turn-1"],
    }


def _declarations(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.0", "study_id": STUDY_ID, "functions": list(entries)}


def _declared_both() -> dict[str, Any]:
    """Valid, bound declarations for both COMPUTATIONAL and STOCHASTIC."""
    return _declarations(
        _entry("score-rule"), _entry("draw-rule", function="draw", draws_random=True)
    )


def _both_processes() -> list[dict[str, Any]]:
    return [_process(*COMPUTATIONAL), _process(*STOCHASTIC)]


def _compiler(source: Path, record: Any = ABSENT) -> StudyCompiler:
    if record is ABSENT:
        return StudyCompiler(source)
    return StudyCompiler(source, package_provenance=copy.deepcopy(record))


def _issues_of(error: BaseException) -> list[tuple[str, str]]:
    """(code, text) for each issue of a compile refusal; the text joins the
    message and any related ids, wherever the compiler named the process."""
    records = getattr(error, "issues", None)
    if records is not None:
        return [
            (
                str(getattr(r, "code", "")),
                f"{getattr(r, 'message', '')} {' '.join(map(str, getattr(r, 'related_ids', ())))}",
            )
            for r in records
        ]
    issues = []
    for line in str(error).splitlines():
        code, _, rest = line.partition(":")
        issues.append((code.strip(), rest))
    return issues


def _refused(action: Callable[[], Any], output: Path) -> list[tuple[str, str]]:
    with pytest.raises(ValueError) as caught:
        action()
    assert not output.exists(), "a refused compile wrote a build"
    return _issues_of(caught.value)


def _compiler_issues(source: Path, output: Path, record: Any = ABSENT) -> list[tuple[str, str]]:
    return _refused(lambda: _compiler(source, record).compile(output), output)


def _codes(issues: list[tuple[str, str]]) -> list[str]:
    return [code for code, _text in issues]


def _assert_gate_names(
    issues: list[tuple[str, str]], processes: list[tuple[str, str, str]]
) -> None:
    """One gate issue per process, each naming its process and its reference."""
    gate = [text for code, text in issues if code == GATE]
    assert len(gate) == len(processes), issues
    for process_id, reference, _mode in processes:
        named = [text for text in gate if process_id in text and reference in text]
        assert len(named) == 1, (process_id, reference, issues)


def _manifest(build: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((Path(build) / "build_manifest.json").read_text())
    return loaded


def _identity(build: Path) -> tuple[str, str, str]:
    manifest = _manifest(build)
    return (
        str(manifest["source_hash"]),
        str(manifest["build_hash"]),
        str(manifest["package_closure_digest"]),
    )


@pytest.fixture
def service(tmp_path: Path) -> Iterator[GenesisService]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    opened = GenesisService(workspace)
    try:
        yield opened
    finally:
        opened.close()


def _spec_dir(service: GenesisService) -> Path:
    return service.workspace / ".genesis" / "specifications" / STUDY_ID


def _import_and_approve(service: GenesisService, source: Path) -> dict[str, Any]:
    service.import_package(source)
    version = int(service.get_specification(STUDY_ID)["version"])
    return service.approve_specification(STUDY_ID, version, "researcher")


def _write_provenance(service: GenesisService, record: Any) -> None:
    path = _spec_dir(service) / "metadata.json"
    metadata = json.loads(path.read_text())
    if record is ABSENT:
        metadata.pop("provenance", None)
    else:
        metadata["provenance"] = copy.deepcopy(record)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True))


def _keyed_compile(service: GenesisService, name: str = "build") -> dict[str, Any]:
    return service.compile_study(None, f"builds/{name}", specification_id=STUDY_ID)


def _imported_build(service: GenesisService, source: Path, name: str = "build") -> Path:
    _import_and_approve(service, source)
    assert service.get_specification(STUDY_ID)["provenance"]["origin"] == "imported"
    return Path(_keyed_compile(service, name)["path"])


def _start(service: GenesisService, build: Path, run_id: str = "r") -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": str(build)})


def _state(service: GenesisService, run_id: str) -> dict[str, Any]:
    _version, state = service.persistence.latest_json_state(run_id)
    return dict(state)


def _no_build_recorded(service: GenesisService) -> bool:
    return list(service.persistence.list_study_builds()) == []


# --- 1. A path compile refuses undeclared package code -------------------------

UNBOUND_CASES = ["no-declarations-file", "declares-only-another-function"]


def _unbound_declarations(case: str) -> Any:
    if case == "no-declarations-file":
        return None
    return _declarations(_entry("other-rule", function="other"))


@pytest.mark.parametrize("case", UNBOUND_CASES)
def test_a_path_compile_refuses_each_undeclared_process(tmp_path: Path, case: str) -> None:
    """Criterion 1: a computational and a stochastic process, one issue each."""
    source = _package(tmp_path, _both_processes(), declarations=_unbound_declarations(case))
    issues = _compiler_issues(source, tmp_path / "build")
    _assert_gate_names(issues, [COMPUTATIONAL, STOCHASTIC])


@pytest.mark.parametrize("case", UNBOUND_CASES)
@pytest.mark.parametrize(
    "process", [COMPUTATIONAL, STOCHASTIC], ids=["computational", "stochastic"]
)
def test_a_path_compile_refuses_one_undeclared_process(
    tmp_path: Path, case: str, process: tuple[str, str, str]
) -> None:
    """Criterion 1, each mode on its own."""
    source = _package(tmp_path, [_process(*process)], declarations=_unbound_declarations(case))
    issues = _compiler_issues(source, tmp_path / "build")
    _assert_gate_names(issues, [process])


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
@pytest.mark.parametrize("reference", MALFORMED, ids=MALFORMED_IDS)
def test_a_path_compile_refuses_a_malformed_reference_no_entry_names(
    tmp_path: Path, reference: str, mode: str
) -> None:
    """Criterion 1: a malformed two-colon reference is a package reference, unbound
    when no entry names it, whether or not a declarations file is present."""
    process = ("proc-x", reference, mode)
    for declarations in (None, _declarations(_entry("other-rule", function="other"))):
        name = "with-file" if declarations else "no-file"
        source = _package(tmp_path, [_process(*process)], declarations=declarations, name=name)
        issues = _compiler_issues(source, tmp_path / f"build-{name}")
        _assert_gate_names(issues, [process])


def test_a_path_compile_through_the_service_refuses_undeclared_code(
    service: GenesisService,
) -> None:
    """Criterion 1, through `compile_study` with a path: no build, no StudyBuild record."""
    source = _package(service.workspace, _both_processes())
    output = service.workspace / "builds" / "path"
    issues = _refused(lambda: service.compile_study(source, "builds/path"), output)
    _assert_gate_names(issues, [COMPUTATIONAL, STOCHASTIC])
    assert _no_build_recorded(service)


def test_a_source_metadata_json_saying_imported_is_not_read(tmp_path: Path) -> None:
    """Criterion 1: the record is never read from the package directory."""
    metadata = {"id": STUDY_ID, "status": "approved", "version": 1, "provenance": IMPORTED}
    source = _package(tmp_path, _both_processes(), metadata=metadata)
    issues = _compiler_issues(source, tmp_path / "build")
    _assert_gate_names(issues, [COMPUTATIONAL, STOCHASTIC])


def test_a_source_metadata_json_saying_imported_is_not_read_by_a_path_compile_study(
    service: GenesisService,
) -> None:
    """Criterion 1, through `compile_study` with a path."""
    metadata = {"id": STUDY_ID, "status": "approved", "version": 1, "provenance": IMPORTED}
    source = _package(service.workspace, _both_processes(), metadata=metadata)
    output = service.workspace / "builds" / "path"
    issues = _refused(lambda: service.compile_study(source, "builds/path"), output)
    _assert_gate_names(issues, [COMPUTATIONAL, STOCHASTIC])
    assert _no_build_recorded(service)


def test_a_one_colon_package_reference_is_not_refused_by_the_gate(tmp_path: Path) -> None:
    """Criterion 1: `package:score` is an outside `module:attribute` reference."""
    source = _package(tmp_path, [_process("proc-score", "package:score")])
    build = StudyCompiler(source).compile(tmp_path / "build")
    assert (Path(build.path) / "build_manifest.json").is_file()


# --- 2. Every record but "imported" is refused, on every caller ---------------

RECORD_IDS = [*NOT_IMPORTED, "absent"]
RECORDS = [*NOT_IMPORTED.values(), ABSENT]


@pytest.mark.parametrize("record", RECORDS, ids=RECORD_IDS)
def test_the_compiler_refuses_undeclared_code_under_a_record_not_imported(
    tmp_path: Path, record: Any
) -> None:
    """Criterion 2, through `StudyCompiler` with the record as `package_provenance`."""
    source = _package(tmp_path, _both_processes())
    issues = _compiler_issues(source, tmp_path / "build", record)
    _assert_gate_names(issues, [COMPUTATIONAL, STOCHASTIC])


@pytest.mark.parametrize(
    "record",
    [{"origin": "Imported"}, {"origin": "imported "}, {"origin": ["imported"]}],
    ids=["capitalised", "trailing-space", "a-list"],
)
def test_only_the_exact_string_imported_admits_undeclared_code(tmp_path: Path, record: Any) -> None:
    """Criterion 2: `origin` must be exactly `"imported"`."""
    source = _package(tmp_path, _both_processes())
    issues = _compiler_issues(source, tmp_path / "build", record)
    _assert_gate_names(issues, [COMPUTATIONAL, STOCHASTIC])


@pytest.mark.parametrize("record", RECORDS, ids=RECORD_IDS)
def test_a_stored_specification_whose_record_is_not_imported_is_refused(
    service: GenesisService, record: Any
) -> None:
    """Criterion 2, through `compile_study(None, ..., specification_id=...)`."""
    _import_and_approve(service, _package(service.workspace, _both_processes()))
    _write_provenance(service, record)
    assert service.get_specification(STUDY_ID)["status"] == "approved"
    output = service.workspace / "builds" / "keyed"
    issues = _refused(lambda: _keyed_compile(service, "keyed"), output)
    _assert_gate_names(issues, [COMPUTATIONAL, STOCHASTIC])
    assert _no_build_recorded(service)


def _cli_refusal(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    from genesis.cli import main

    with pytest.raises(SystemExit) as exited:
        main(argv)
    assert exited.value.code == 1, exited.value.code
    err = capsys.readouterr().err
    assert "Traceback" not in err
    return err


def test_the_cli_compile_without_a_workspace_refuses_undeclared_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Criterion 2: `genesis compile` outside a workspace."""
    source = _package(tmp_path, _both_processes())
    output = tmp_path / "out" / "build"
    assert not (tmp_path / ".genesis").exists()
    err = _cli_refusal(["compile", str(source), "--output", str(output)], capsys)
    assert GATE in err, err
    assert "package:rules:score" in err and "package:rules:draw" in err, err
    assert not output.exists()


def test_the_cli_compile_in_a_workspace_refuses_undeclared_code(
    service: GenesisService, capsys: pytest.CaptureFixture[str]
) -> None:
    """Criterion 2: `genesis compile` inside a workspace (through `compile_study`)."""
    source = _package(service.workspace, _both_processes())
    output = service.workspace / "builds" / "cli"
    err = _cli_refusal(["compile", str(source), "--output", str(output)], capsys)
    assert GATE in err, err
    assert "package:rules:score" in err and "package:rules:draw" in err, err
    assert not output.exists()


@pytest.mark.parametrize("with_output", [False, True], ids=["scratch", "output"])
def test_the_cli_validate_refuses_undeclared_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], with_output: bool
) -> None:
    """Criterion 2: `genesis validate`."""
    source = _package(tmp_path, _both_processes())
    output = tmp_path / "validated"
    argv = ["validate", str(source)] + (["--output", str(output)] if with_output else [])
    err = _cli_refusal(argv, capsys)
    assert GATE in err, err
    assert not output.exists()


# --- 2, guided: the preview and the final-stage approval pass no record --------

GUIDED_STUDY = "guided-gate-study"
GUIDED_PROCESS = {
    "id": "proc-score",
    "executor": {"mode": "computational", "parameters": {"entry_point": "package:rules:score"}},
    "context_policy": "public",
    "state_effects": [{"field": "counter", "op": "set"}],
}
STAGES = ("study-foundation", "openness", "theory", "domain", "experiment-design")


@pytest.fixture
def guided(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GenesisService]:
    """A workspace whose provider is the approval tests' scripted provider, holding
    an imported specification whose package has an undeclared `package:` process."""
    from tests.test_elicitation_approval import StageScriptedProvider
    from tests.test_package_reimport import STUDY

    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", StageScriptedProvider)
    monkeypatch.setenv("GENESIS_FAKE_KEY", "not-a-real-key")
    factory = GenesisService(tmp_path / "factory")
    try:
        study = copy.deepcopy(STUDY)
        study["id"] = GUIDED_STUDY
        study["processes"] = [copy.deepcopy(GUIDED_PROCESS)]
        factory.create_specification(study)
        written = factory.workspace / ".genesis" / "specifications" / GUIDED_STUDY
        package = tmp_path / "guided-ws" / "packages" / "guided"
        shutil.copytree(
            written, package, ignore=shutil.ignore_patterns("metadata.json", "checklist.json")
        )
    finally:
        factory.close()
    (package / "code").mkdir()
    (package / "code" / "rules.py").write_text(RULES)
    svc = GenesisService(tmp_path / "guided-ws")
    try:
        svc.import_package(package)
        svc.create_model_profile(
            {
                "id": "assistant",
                "provider": "openai-compatible",
                "base_url": "https://example.test/v1",
                "model": "m",
                "api_key_env": "GENESIS_FAKE_KEY",
            }
        )
        yield svc
    finally:
        svc.close()


def _guided_spec_dir(service: GenesisService) -> Path:
    return service.workspace / ".genesis" / "specifications" / GUIDED_STUDY


def _start_session(service: GenesisService) -> str:
    started = service.start_elicitation(
        {
            "specification_id": GUIDED_STUDY,
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    return str(started["session_id"])


def _preview(service: GenesisService, session_id: str) -> dict[str, Any]:
    service.submit_elicitation_message(session_id, "An answer.")
    service.draft_elicitation(session_id)
    preview = service.preview_elicitation_stage(session_id)["pending_preview"]
    return dict(preview["validation"])


def test_the_elicitation_preview_reports_undeclared_code(guided: GenesisService) -> None:
    """Criterion 2: the preview's full compile passes no record, so an imported
    specification's undeclared code is among its `compile_errors`."""
    assert guided.get_specification(GUIDED_STUDY)["provenance"]["origin"] == "imported"
    session_id = _start_session(guided)
    validation = _preview(guided, session_id)
    gate = [error for error in validation.get("compile_errors") or [] if error["code"] == GATE]
    assert len(gate) == 1, validation.get("compile_errors")
    assert "package:rules:score" in gate[0]["message"], gate
    assert "proc-score" in json.dumps(gate[0]), gate


def test_a_final_stage_approval_of_undeclared_code_is_refused(guided: GenesisService) -> None:
    """Criterion 2: the final-stage compile check refuses it with `SPECIFICATION_INVALID`.

    The guided path's own openness check refuses a study-code executor when the
    openness stage is approved, and the scripted openness draft replaces the
    processes. The undeclared process is therefore written back into the stored
    `openness.yaml` after the openness stage, as a package edited outside the
    session would be; the record stays `origin: "imported"` throughout.
    """
    session_id = _start_session(guided)
    for _stage in STAGES[:-1]:
        _preview(guided, session_id)
        guided.approve_elicitation_stage(session_id, approved_by="researcher")
    openness = _guided_spec_dir(guided) / "openness.yaml"
    document = yaml.safe_load(openness.read_text())
    document["processes"].append(copy.deepcopy(GUIDED_PROCESS))
    openness.write_text(yaml.safe_dump(document, sort_keys=False))
    assert guided.get_specification(GUIDED_STUDY)["provenance"]["origin"] == "imported"

    validation = _preview(guided, session_id)
    assert GATE in [error["code"] for error in validation.get("compile_errors") or []]
    with pytest.raises(ValueError) as caught:
        guided.approve_elicitation_stage(session_id, approved_by="researcher")
    assert str(caught.value).startswith("SPECIFICATION_INVALID:"), str(caught.value)
    assert guided.get_specification(GUIDED_STUDY)["status"] != "approved"


# --- 3. An imported record admits undeclared code ------------------------------


def test_an_imported_specification_compiles_and_runs_its_undeclared_code(
    service: GenesisService,
) -> None:
    """Criterion 3: the closure carries `code/`, and the run executes the package
    functions with no override."""
    source = _package(service.workspace, _both_processes())
    build = _imported_build(service, source)
    assert (build / "closure" / "code" / "rules.py").read_text() == RULES
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    state = _state(service, "r")
    assert state["counter"] == SCORE
    assert 1000 <= state["ticks"] <= 1005


@pytest.mark.parametrize(
    "reference",
    ["package:absent:score", "package:rules:nothere"],
    ids=["missing-file", "missing-function"],
)
def test_an_imported_unavailable_reference_is_refused_before_the_run(
    service: GenesisService, reference: str
) -> None:
    """Criterion 3: compile admits it; the loader refuses it before the run."""
    build = _imported_build(service, _package(service.workspace, [_process("proc", reference)]))
    _start(service, build)
    with pytest.raises(ValueError) as caught:
        service.execute_run("r")
    message = str(caught.value)
    assert message.startswith("EXECUTOR_UNAVAILABLE:"), message
    assert reference in message
    assert service.get_run("r")["status"] == "created"


def test_an_override_supplies_an_imported_unavailable_reference(
    service: GenesisService,
) -> None:
    """Criterion 3: an executor override still supplies the process."""
    process = _process("proc", "package:absent:score")
    build = _imported_build(service, _package(service.workspace, [process]))
    _start(service, build)
    result = service.execute_run("r", executor_overrides={"proc": lambda _i: {"counter": 7}})
    assert result["status"] == "completed"
    assert _state(service, "r")["counter"] == 7


def test_the_compiler_admits_undeclared_code_given_an_imported_record(tmp_path: Path) -> None:
    """Criterion 3, through `StudyCompiler`; malformed references included."""
    processes = [*_both_processes(), _process("proc-bad", "package:helpers.util:f")]
    source = _package(tmp_path, processes)
    build = _compiler(source, {"origin": "imported"}).compile(tmp_path / "build")
    assert (Path(build.path) / "closure" / "code" / "rules.py").is_file()


# --- 4. Declarations present on an imported specification are still checked ---

PRESENT_FAULTS: list[tuple[str, Any, dict[str, str], tuple[str, str, str], str]] = [
    ("malformed-file", "functions: [\n  - {id: score\n", {"rules.py": RULES}, COMPUTATIONAL,
     "DECLARATION_INVALID"),
    ("bound-without-code", _declarations(_entry("score-rule")),
     {"rules.py": "def unrelated(invocation):\n    return {}\n"}, COMPUTATIONAL,
     "DECLARATION_NO_CODE"),
    ("random-mode-disagrees", _declarations(_entry("draw-rule", function="draw")),
     {"rules.py": RULES}, STOCHASTIC, "DECLARATION_RANDOM_MODE"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("declarations", "code", "process", "expected"),
    [case[1:] for case in PRESENT_FAULTS],
    ids=[case[0] for case in PRESENT_FAULTS],
)
def test_an_imported_specification_s_declarations_are_still_checked(
    service: GenesisService,
    declarations: Any,
    code: dict[str, str],
    process: tuple[str, str, str],
    expected: str,
) -> None:
    """Criterion 4: #317's code, and not also the gate's."""
    source = _package(service.workspace, [_process(*process)], declarations=declarations, code=code)
    _import_and_approve(service, source)
    assert service.get_specification(STUDY_ID)["provenance"]["origin"] == "imported"
    issues = _refused(lambda: _keyed_compile(service), service.workspace / "builds" / "build")
    assert expected in _codes(issues), issues
    assert GATE not in _codes(issues), issues


@pytest.mark.parametrize(
    ("declarations", "code", "process", "expected"),
    [case[1:] for case in PRESENT_FAULTS],
    ids=[case[0] for case in PRESENT_FAULTS],
)
def test_the_compiler_checks_declarations_under_an_imported_record(
    tmp_path: Path,
    declarations: Any,
    code: dict[str, str],
    process: tuple[str, str, str],
    expected: str,
) -> None:
    """Criterion 4, through `StudyCompiler` with an imported record."""
    source = _package(tmp_path, [_process(*process)], declarations=declarations, code=code)
    issues = _compiler_issues(source, tmp_path / "build", {"origin": "imported"})
    assert expected in _codes(issues), issues
    assert GATE not in _codes(issues), issues


# --- 5. A bound declaration is never refused by the gate -----------------------

BOUND_RECORDS = [ABSENT, IMPORTED, NOT_IMPORTED["elicitation"], NOT_IMPORTED["unknown"]]
BOUND_IDS = ["path", "imported", "elicitation", "unknown"]


@pytest.mark.parametrize("record", BOUND_RECORDS, ids=BOUND_IDS)
def test_a_bound_passing_declaration_compiles_whatever_the_record(
    tmp_path: Path, record: Any
) -> None:
    """Criterion 5, through `StudyCompiler`."""
    source = _package(tmp_path, _both_processes(), declarations=_declared_both())
    build = _compiler(source, record).compile(tmp_path / "build")
    assert (Path(build.path) / "closure" / "code" / "declarations.yaml").is_file()


@pytest.mark.parametrize("record", BOUND_RECORDS, ids=BOUND_IDS)
def test_a_stored_specification_with_bound_declarations_compiles_whatever_the_record(
    service: GenesisService, record: Any
) -> None:
    """Criterion 5, through `compile_study(None, ..., specification_id=...)`; the
    record-less case is a path compile through the service."""
    source = _package(service.workspace, _both_processes(), declarations=_declared_both())
    if record is ABSENT:
        compiled = service.compile_study(source, "builds/path")
    else:
        _import_and_approve(service, source)
        _write_provenance(service, record)
        compiled = _keyed_compile(service)
    assert Path(compiled["path"]).is_dir()


def test_a_matching_entry_without_its_assumption_is_reported_by_317_alone(
    tmp_path: Path,
) -> None:
    """Criterion 5: the entry binds the reference, so only `DECLARATION_UNSTATED`."""
    entry = _entry("score-rule")
    del entry["assumption"]
    source = _package(tmp_path, [_process(*COMPUTATIONAL)], declarations=_declarations(entry))
    issues = _compiler_issues(source, tmp_path / "build")
    assert _codes(issues) == BASE_UNSTATED_CODES, issues
    assert GATE not in _codes(issues)


def test_a_malformed_reference_its_entry_names_is_reported_by_317_alone(
    tmp_path: Path,
) -> None:
    """Criterion 5: `package:helpers.util:f` with an entry `module: helpers.util`,
    `function: f` is bound; #317 refuses the entry's module, and reports the
    absent `code/helpers.util.py`, as it does at 37fcb07."""
    process = ("proc-dotted", "package:helpers.util:f", "computational")
    entry = _entry("dotted-rule", module="helpers.util", function="f")
    source = _package(tmp_path, [_process(*process)], declarations=_declarations(entry))
    issues = _compiler_issues(source, tmp_path / "build")
    assert _codes(issues) == BASE_DOTTED_MODULE_CODES, issues
    assert GATE not in _codes(issues)
    invalid = [text for code, text in issues if code == "DECLARATION_INVALID"]
    assert any("helpers.util" in text for text in invalid), invalid


# --- 6. No hash moves ----------------------------------------------------------

ALL_RECORDS = [ABSENT, IMPORTED, *NOT_IMPORTED.values()]
ALL_RECORD_IDS = ["absent", "imported", *NOT_IMPORTED]


def test_a_declared_package_compiles_to_one_identity_under_every_record(
    tmp_path: Path,
) -> None:
    """Criterion 6: the record enters none of the three hashes."""
    source = _package(tmp_path, _both_processes(), declarations=_declared_both())
    identities = {
        name: _identity(Path(_compiler(source, record).compile(tmp_path / name).path))
        for name, record in zip(ALL_RECORD_IDS, ALL_RECORDS, strict=True)
    }
    assert len(set(identities.values())) == 1, identities


@pytest.mark.parametrize("record", ALL_RECORDS, ids=ALL_RECORD_IDS)
def test_the_fixture_specification_keeps_its_pinned_identity(tmp_path: Path, record: Any) -> None:
    """Criterion 6: `tests/fixtures/specification` (no `code/`) under each record."""
    build = _compiler(FIXTURE, record).compile(tmp_path / "build")
    assert _identity(Path(build.path)) == FIXTURE_IDENTITY


@pytest.mark.parametrize("name", list(GOLDEN_BUILD_HASHES))
def test_a_golden_study_keeps_its_build_hash(tmp_path: Path, name: str) -> None:
    """Criterion 6: each golden study compiles with its build hash at 37fcb07.

    `workflows/` holds only templates that do not compile at 37fcb07, and
    `studies/` holds no package."""
    source = Path(__file__).parent / "golden_studies" / name
    build = StudyCompiler(source).compile(tmp_path / "build")
    assert build.build_hash == GOLDEN_BUILD_HASHES[name]


@pytest.mark.parametrize("name", list(GOLDEN_BUILD_HASHES))
def test_a_golden_study_s_build_hash_is_the_same_under_an_imported_record(
    tmp_path: Path, name: str
) -> None:
    """Criterion 6: the record moves no golden build hash."""
    source = Path(__file__).parent / "golden_studies" / name
    build = _compiler(source, IMPORTED).compile(tmp_path / "build")
    assert build.build_hash == GOLDEN_BUILD_HASHES[name]


# --- 7. The provenance stamp stays the service's -------------------------------


@pytest.mark.parametrize("record", [IMPORTED, {"origin": "imported"}], ids=["full", "bare"])
def test_the_compiler_writes_no_package_provenance(tmp_path: Path, record: Any) -> None:
    """Criterion 7: a build compiled by `StudyCompiler` alone carries no record,
    even when one is passed."""
    source = _package(tmp_path, _both_processes())
    build = _compiler(source, record).compile(tmp_path / "build")
    assert KEY not in _manifest(Path(build.path))
    assert StudyCompiler.verify_build(build.path)


def test_an_imported_build_of_undeclared_code_is_stamped_with_its_record(
    service: GenesisService,
) -> None:
    """Criterion 7: `compile_study` stamps the stored record, exactly, into the
    build manifest and the StudyBuild record."""
    _import_and_approve(service, _package(service.workspace, _both_processes()))
    record = json.loads((_spec_dir(service) / "metadata.json").read_text())["provenance"]
    compiled = _keyed_compile(service)
    assert _manifest(Path(compiled["path"]))[KEY] == record
    rows = [
        row
        for row in service.persistence.list_study_builds()
        if row["build_hash"] == compiled["build_hash"]
    ]
    assert len(rows) == 1 and rows[0][KEY] == record, rows
    assert StudyCompiler.verify_build(compiled["path"])


# --- 9. The architecture page --------------------------------------------------


def test_the_architecture_page_states_the_gate() -> None:
    """Criterion 9: the "Study-code references" paragraph names the code, the
    record `compile_study` passes, and that undeclared code compiles only by import."""
    text = read_private(Path(__file__).parents[1] / "docs" / "GENESIS_Architecture.md")
    paragraphs = [p for p in text.split("\n\n") if p.startswith("**Study-code references.**")]
    assert len(paragraphs) == 1
    paragraph = paragraphs[0]
    assert GATE in paragraph
    assert "compile_study" in paragraph
    assert "imported" in paragraph
