"""Compile reads `code/declarations.yaml` as data and refuses a bad declaration.

Slice `declarations-checked-at-compile` (Issue #317). Before it, compile carried
`code/declarations.yaml` in the closure (Issue #305) but nothing read it: a
malformed declaration, one naming a function the code does not bind, one that
disagreed with its process's mode about randomness, or one bound to a process
without an assumption or rationale all compiled. These tests pin that compile
refuses each with its own code, in the note's T4 order, by reading the
declaration as YAML and the module with `ast` only: no package code is
imported or run at compile. Callability stays the run-time loader's check.

Compile-only cases build packages in `tmp_path` and call
`StudyCompiler(...).compile`. Run cases compile and execute through a
`GenesisService` workspace with no executor override. Nothing calls a provider.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.service import GenesisService

STUDY_ID = "declaration-study"
SCORE = 111

RULES = f"""\
def score(invocation):
    return {{"counter": {SCORE}}}


def draw(invocation, rng):
    return {{"ticks": 1000 + rng.randint(0, 5)}}
"""

# Hashes of `_package(tmp, "pkg", ..., {"rules.py": RULES})` with no
# declarations, computed at base commit b5368f8 (criterion 3).
BASE_WITH_REFERENCE = (
    "2950ddabce536e51bf0078fbc4b6285b9a9da7eec92a01eb2912c5cab0c219e1",
    "5b8081e782b22e3a5be33738a33cafb6ef08719d463b23b0510c26a1437ec6ce",
    "66824df62fd2e9fbe0bc0f77a8cdeb1762cc1def040babadb7d5867d4e22ad3e",
)
BASE_WITHOUT_REFERENCE = (
    "0b2cff7339c258a1eecfa2f384a244b90fbba29ddd556a34bf89d8309bc1f054",
    "7f9dabb871721c9d461f1a5cb1249e2badaba3571b071a6c3bfe901de0093982",
    "0972b338dbeb2b76cbb760bcd6d0d4184b4cfd36665ee18b405a3ce033c44a43",
)

DECLARATION_CODES = (
    "DECLARATION_INVALID",
    "DECLARATION_DUPLICATE",
    "DECLARATION_NO_CODE",
    "DECLARATION_RANDOM_MODE",
    "DECLARATION_UNSTATED",
)
T4_ORDER = {
    "DECLARATION_DUPLICATE": 0,
    "DECLARATION_NO_CODE": 1,
    "DECLARATION_RANDOM_MODE": 2,
    "DECLARATION_UNSTATED": 3,
}


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name in {"rules", "helpers", "package"}:
            sys.modules.pop(name, None)


def _process(
    process_id: str,
    reference: str,
    *,
    mode: str = "computational",
    effects: tuple[str, ...] = ("counter",),
) -> dict[str, Any]:
    key = "function" if mode == "stochastic" else "entry_point"
    return {
        "id": process_id,
        "executor": {"mode": mode, "parameters": {key: reference}},
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": field, "op": "set"} for field in effects],
    }


def _package(
    root: Path,
    name: str,
    processes: list[dict[str, Any]],
    code: dict[str, str] | None = None,
    declarations: Any = None,
) -> Path:
    """A minimal valid package under ``root``, with `code/` files and declarations.

    ``declarations`` is written as YAML when it is a mapping or list, as raw
    text when it is a string, and not at all when it is None.
    """
    source = root / name
    source.mkdir(parents=True, exist_ok=True)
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
    for relative, text in (code or {}).items():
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
    return source


def _entry(
    declaration_id: str = "score",
    module: str = "rules",
    function: str = "score",
    *,
    draws_random: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": declaration_id,
        "module": module,
        "function": function,
        "assumption": f"The {function} rule sets the counter.",
        "draws_random": draws_random,
        "rationale": "No core executor carries this rule.",
    }
    entry.update(extra)
    return entry


def _declarations(*entries: dict[str, Any], **top: Any) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema_version": "1.0",
        "study_id": STUDY_ID,
        "functions": list(entries),
    }
    document.update(top)
    return document


def _score_package(
    root: Path,
    declarations: Any,
    *,
    rules: str = RULES,
    reference: str | None = "package:rules:score",
    name: str = "pkg",
) -> Path:
    processes = [_process("score", reference)] if reference else []
    return _package(root, name, processes, {"rules.py": rules}, declarations)


def _compile(source: Path, output: Path) -> Path:
    return StudyCompiler(source).compile(output).path


def _issues(source: Path, output: Path) -> list[tuple[str, str]]:
    """Compile ``source``, expect a refusal, and return its (code, text) issues.

    The text joins the message and any related ids, so a test can ask whether
    an issue names a declaration or process wherever the compiler put it.
    """
    with pytest.raises(ValueError) as caught:
        StudyCompiler(source).compile(output)
    assert not output.exists(), "a refused compile wrote a build"
    error = caught.value
    records = getattr(error, "issues", None)
    if records is not None:
        return [(str(r.code), f"{r.message} {' '.join(map(str, r.related_ids))}") for r in records]
    issues = []
    for line in str(error).splitlines():
        code, _, rest = line.partition(":")
        issues.append((code.strip(), rest))
    return issues


def _declaration_issues(source: Path, output: Path) -> list[tuple[str, str]]:
    return [issue for issue in _issues(source, output) if issue[0] in DECLARATION_CODES]


def _codes(issues: list[tuple[str, str]]) -> list[str]:
    return [code for code, _text in issues]


def _manifest(build: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((build / "build_manifest.json").read_text())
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


def _service_build(service: GenesisService, source: Path, name: str = "build") -> Path:
    return Path(service.compile_study(source, f"builds/{name}")["path"])


def _start(service: GenesisService, build: Path, run_id: str = "r") -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": str(build)})


def _state(service: GenesisService, run_id: str) -> dict[str, Any]:
    _version, state = service.persistence.latest_json_state(run_id)
    return dict(state)


# --- 1. The file is data: compile runs no package code -------------------------


@pytest.mark.parametrize("effect", ["raises", "writes"])
def test_compile_runs_no_package_code(tmp_path: Path, effect: str) -> None:
    """Criterion 1."""
    marker = tmp_path / "written-at-import"
    top = (
        'raise RuntimeError("imported at compile")\n'
        if effect == "raises"
        else f"open({str(marker)!r}, 'w').write('imported')\n"
    )
    rules = top + "\n\n" + RULES
    source = _score_package(tmp_path, _declarations(_entry()), rules=rules)
    modules_before = set(sys.modules)
    path_before = list(sys.path)
    build = _compile(source, tmp_path / "build")
    assert (build / "closure" / "code" / "rules.py").read_text() == rules
    assert not marker.exists()
    assert sys.path == path_before
    added = set(sys.modules) - modules_before
    assert not [name for name in added if name == "rules" or name.startswith("genesis_package_")]


# --- 2. A malformed declaration file -------------------------------------------


def _with(entry_change: dict[str, Any] | None = None, *, drop: str = "") -> dict[str, Any]:
    entry = _entry()
    if drop:
        del entry[drop]
    entry.update(entry_change or {})
    return _declarations(entry)


MALFORMED: list[tuple[str, Any, str]] = [
    ("not-yaml", "functions: [\n  - {id: score\n", ""),
    ("not-a-mapping", "- score\n- draw\n", ""),
    ("schema-version-number", _declarations(_entry(), schema_version=1.0), "schema_version"),
    ("schema-version-other", _declarations(_entry(), schema_version="2.0"), "schema_version"),
    ("study-id-differs", _declarations(_entry(), study_id="another-study"), "study_id"),
    (
        "functions-absent",
        {"schema_version": "1.0", "study_id": STUDY_ID},
        "functions",
    ),
    ("functions-not-a-list", _declarations(functions={"score": _entry()}), "functions"),
    ("entry-lacks-id", _with(drop="id"), "id"),
    ("entry-lacks-module", _with(drop="module"), "module"),
    ("entry-lacks-function", _with(drop="function"), "function"),
    ("entry-lacks-draws-random", _with(drop="draws_random"), "draws_random"),
    ("id-not-string", _with({"id": 5}), "id"),
    ("module-not-string", _with({"module": ["rules"]}), "module"),
    ("function-not-string", _with({"function": 3}), "function"),
    ("assumption-not-string", _with({"assumption": ["a", "b"]}), "assumption"),
    ("rationale-not-string", _with({"rationale": 7}), "rationale"),
    ("draws-random-a-string", _with({"draws_random": "false"}), "draws_random"),
    ("parameters-not-a-list", _with({"parameters": {"name": "phase"}}), "parameters"),
    ("parameter-lacks-type", _with({"parameters": [{"name": "phase"}]}), "parameters"),
    (
        "parameter-type-not-string",
        _with({"parameters": [{"name": "phase", "type": 1}]}),
        "parameters",
    ),
    ("reads-not-a-mapping", _with({"reads": ["counter"]}), "reads"),
    ("reads-states-not-a-list", _with({"reads": {"states": "counter"}}), "reads"),
    ("reads-condition-not-strings", _with({"reads": {"condition": [1]}}), "reads"),
    ("reads-artifacts-not-a-list", _with({"reads": {"artifacts": "article"}}), "reads"),
    ("writes-not-a-mapping", _with({"writes": "counter"}), "writes"),
    ("writes-states-not-strings", _with({"writes": {"states": [{"id": "counter"}]}}), "writes"),
    ("imports-not-a-list", _with({"imports": "hashlib"}), "imports"),
    ("evidence-refs-not-strings", _with({"evidence_refs": [3]}), "evidence_refs"),
    ("unknown-entry-key", _with({"colour": "blue"}), "colour"),
    ("unknown-top-level-key", _declarations(_entry(), colour="blue"), "colour"),
    ("unknown-writes-key", _with({"writes": {"condition": ["x"]}}), "condition"),
    ("module-dotted", _with({"module": "rules.sub"}), "rules.sub"),
    ("module-path", _with({"module": "../rules"}), "../rules"),
    ("module-empty", _with({"module": ""}), "module"),
    ("module-not-identifier", _with({"module": "3rules"}), "3rules"),
]


@pytest.mark.parametrize(
    ("declarations", "names"),
    [(case[1], case[2]) for case in MALFORMED],
    ids=[case[0] for case in MALFORMED],
)
def test_a_malformed_declaration_file_is_refused(
    tmp_path: Path, declarations: Any, names: str
) -> None:
    """Criterion 2: `DECLARATION_INVALID`, naming the fault."""
    source = _score_package(tmp_path, declarations)
    issues = _issues(source, tmp_path / "build")
    invalid = [text for code, text in issues if code == "DECLARATION_INVALID"]
    assert invalid, issues
    if names:
        assert any(names in text for text in invalid), invalid


def test_a_declaration_with_every_optional_field_well_typed_compiles(tmp_path: Path) -> None:
    """Criterion 2's converse for the fields checked only for shape in this part."""
    entry = _entry(imports=["math"], evidence_refs=["turn-1"])
    _compile(_score_package(tmp_path, _declarations(entry)), tmp_path / "build")


# --- 3. No declaration file: the build is today's build ------------------------


@pytest.mark.parametrize("reference", [True, False], ids=["package-reference", "no-reference"])
def test_code_without_a_declaration_file_compiles_as_before(
    tmp_path: Path, reference: bool
) -> None:
    """Criterion 3: the same package bytes give the hashes they gave at b5368f8.

    Issue #321 reverses the `package-reference` case on a path compile: the
    undeclared reference is now refused with `PACKAGE_CODE_UNDECLARED`. The same
    bytes, compiled under an imported record, keep `BASE_WITH_REFERENCE`.
    """
    source = _score_package(tmp_path, None, reference="package:rules:score" if reference else None)
    if reference:
        issues = _issues(source, tmp_path / "path-build")
        assert "PACKAGE_CODE_UNDECLARED" in _codes(issues), issues
        imported = StudyCompiler(source, package_provenance={"origin": "imported"})
        assert _identity(imported.compile(tmp_path / "build").path) == BASE_WITH_REFERENCE
        return
    build = _compile(source, tmp_path / "build")
    expected = BASE_WITH_REFERENCE if reference else BASE_WITHOUT_REFERENCE
    assert _identity(build) == expected


# --- 4. Duplicates -------------------------------------------------------------


def test_two_declarations_with_one_id_are_refused(tmp_path: Path) -> None:
    """Criterion 4."""
    rules = RULES + "\n\ndef other(invocation):\n    return {}\n"
    declarations = _declarations(_entry("twin"), _entry("twin", function="other"))
    source = _score_package(tmp_path, declarations, rules=rules)
    issues = _declaration_issues(source, tmp_path / "build")
    duplicates = [text for code, text in issues if code == "DECLARATION_DUPLICATE"]
    assert len(duplicates) == 1, issues
    assert "twin" in duplicates[0]


def test_two_declarations_of_one_module_and_function_are_refused(tmp_path: Path) -> None:
    """Criterion 4: both declarations are named."""
    declarations = _declarations(_entry("first-name"), _entry("second-name"))
    source = _score_package(tmp_path, declarations)
    issues = _declaration_issues(source, tmp_path / "build")
    duplicates = [text for code, text in issues if code == "DECLARATION_DUPLICATE"]
    assert len(duplicates) == 1, issues
    assert "first-name" in duplicates[0]
    assert "second-name" in duplicates[0]


# --- 5. A declaration with no code --------------------------------------------

NO_CODE: list[tuple[str, dict[str, str], str]] = [
    ("module-file-absent", {"other.py": RULES}, "rules"),
    ("syntax-error", {"rules.py": "def score(invocation:\n    return {}\n"}, "rules"),
    ("name-not-bound", {"rules.py": "def something_else(invocation):\n    return {}\n"}, "score"),
    (
        "bound-only-in-a-function-body",
        {"rules.py": "def outer():\n    def score(invocation):\n        return {}\n"},
        "score",
    ),
    (
        "bound-only-in-a-class-body",
        {"rules.py": "class Holder:\n    def score(self, invocation):\n        return {}\n"},
        "score",
    ),
    (
        "reachable-only-by-star-import",
        {"rules.py": "from helpers import *\n", "helpers.py": RULES},
        "score",
    ),
    ("stdlib-star-import", {"rules.py": "from math import *\n"}, "score"),
]


@pytest.mark.parametrize("bound", [True, False], ids=["bound", "unbound"])
@pytest.mark.parametrize(
    ("code", "names"),
    [(case[1], case[2]) for case in NO_CODE],
    ids=[case[0] for case in NO_CODE],
)
def test_a_declaration_with_no_code_is_refused(
    tmp_path: Path, code: dict[str, str], names: str, bound: bool
) -> None:
    """Criterion 5, whether or not a process binds the declaration."""
    processes = [_process("score", "package:rules:score")] if bound else []
    source = _package(tmp_path, "pkg", processes, code, _declarations(_entry("decl-score")))
    issues = _declaration_issues(source, tmp_path / "build")
    no_code = [text for code_, text in issues if code_ == "DECLARATION_NO_CODE"]
    assert len(no_code) == 1, issues
    assert "decl-score" in no_code[0]
    assert names in no_code[0]


# --- 6. Module shapes that bind the name --------------------------------------

DECORATOR = "def keep(function):\n    return function\n\n\n"
ZERO = "def zero(function):\n    return 0\n\n\n"
BODY = f"    return {{'counter': {SCORE}}}\n"

SHAPES: dict[str, dict[str, str]] = {
    "a-plain-def": {"rules.py": f"def score(invocation):\n{BODY}"},
    "b-decorated-def": {"rules.py": f"{DECORATOR}@keep\ndef score(invocation):\n{BODY}"},
    "c-assigned": {
        "rules.py": f"def implementation(invocation):\n{BODY}\n\nscore = implementation\n"
    },
    "d-sibling-import": {
        "rules.py": "from helpers import score\n",
        "helpers.py": f"def score(invocation):\n{BODY}",
    },
    "d-stdlib-import": {"rules.py": "from math import floor as score\n"},
    "e-def-under-if": {"rules.py": f"if True:\n    def score(invocation):\n    {BODY}"},
    "f-rebound-to-zero": {"rules.py": f"def score(invocation):\n{BODY}\n\nscore = 0\n"},
    "g-decorator-returns-zero": {"rules.py": f"{ZERO}@zero\ndef score(invocation):\n{BODY}"},
}
RUN_TO_COMPLETION = ["a-plain-def", "b-decorated-def", "c-assigned", "e-def-under-if"]
REFUSED_AT_RUN = ["f-rebound-to-zero", "g-decorator-returns-zero"]


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_module_scope_binding_compiles(tmp_path: Path, shape: str) -> None:
    """Criterion 6: each shape compiles with a declaration bound to a process."""
    source = _package(
        tmp_path,
        "pkg",
        [_process("score", "package:rules:score")],
        SHAPES[shape],
        _declarations(_entry()),
    )
    _compile(source, tmp_path / "build")


@pytest.mark.parametrize("shape", RUN_TO_COMPLETION)
def test_a_bound_callable_runs_the_package_function(service: GenesisService, shape: str) -> None:
    """Criterion 6: (a) to (c) and (e) run to completion with no override."""
    source = _package(
        service.workspace,
        "pkg",
        [_process("score", "package:rules:score")],
        SHAPES[shape],
        # Issue #331: the run refuses a state field `writes` does not name.
        _declarations(_entry(writes={"states": ["counter"]})),
    )
    build = _service_build(service, source)
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    assert _state(service, "r")["counter"] == SCORE


@pytest.mark.parametrize("shape", REFUSED_AT_RUN)
def test_a_name_bound_to_a_non_callable_is_refused_before_the_run(
    service: GenesisService, shape: str
) -> None:
    """Criterion 6: (f) and (g) compile, and the loader refuses them before the run."""
    source = _package(
        service.workspace,
        "pkg",
        [_process("score", "package:rules:score")],
        SHAPES[shape],
        _declarations(_entry()),
    )
    build = _service_build(service, source)
    _start(service, build)
    with pytest.raises(ValueError) as caught:
        service.execute_run("r")
    message = str(caught.value)
    assert message.startswith("EXECUTOR_UNAVAILABLE:"), message
    assert "package:rules:score" in message
    assert "not callable" in message
    assert service.get_run("r")["status"] == "created"


# --- 7. draws_random against the mode ------------------------------------------


@pytest.mark.parametrize(
    ("mode", "draws_random"),
    [("computational", True), ("stochastic", False)],
)
def test_draws_random_that_disagrees_with_the_mode_is_refused(
    tmp_path: Path, mode: str, draws_random: bool
) -> None:
    """Criterion 7: the issue names the process and the declaration."""
    function = "draw" if mode == "stochastic" else "score"
    effects = ("ticks",) if mode == "stochastic" else ("counter",)
    source = _package(
        tmp_path,
        "pkg",
        [_process("proc-x", f"package:rules:{function}", mode=mode, effects=effects)],
        {"rules.py": RULES},
        _declarations(_entry("decl-x", function=function, draws_random=draws_random)),
    )
    issues = _declaration_issues(source, tmp_path / "build")
    random_mode = [text for code, text in issues if code == "DECLARATION_RANDOM_MODE"]
    assert len(random_mode) == 1, issues
    assert "proc-x" in random_mode[0]
    assert "decl-x" in random_mode[0]


@pytest.mark.parametrize(
    ("mode", "draws_random"),
    [("computational", False), ("stochastic", True)],
)
def test_draws_random_that_agrees_with_the_mode_compiles(
    tmp_path: Path, mode: str, draws_random: bool
) -> None:
    """Criterion 7's converse."""
    function = "draw" if mode == "stochastic" else "score"
    effects = ("ticks",) if mode == "stochastic" else ("counter",)
    source = _package(
        tmp_path,
        "pkg",
        [_process("proc-x", f"package:rules:{function}", mode=mode, effects=effects)],
        {"rules.py": RULES},
        _declarations(_entry("decl-x", function=function, draws_random=draws_random)),
    )
    _compile(source, tmp_path / "build")


def test_an_unbound_declaration_is_not_checked_against_a_mode(tmp_path: Path) -> None:
    """Criterion 7: only a bound declaration is compared with its process's mode."""
    declarations = _declarations(_entry(), _entry("draw", function="draw", draws_random=False))
    _compile(_score_package(tmp_path, declarations), tmp_path / "build")


# --- 8. Assumption and rationale on a bound declaration ------------------------

UNSTATED = [
    ("assumption-absent", "assumption", None),
    ("assumption-empty", "assumption", ""),
    ("rationale-absent", "rationale", None),
    ("rationale-empty", "rationale", ""),
]


def _unstated_entry(field: str, value: str | None) -> dict[str, Any]:
    entry = _entry("decl-u")
    if value is None:
        del entry[field]
    else:
        entry[field] = value
    return entry


@pytest.mark.parametrize(
    ("field", "value"), [(c[1], c[2]) for c in UNSTATED], ids=[c[0] for c in UNSTATED]
)
def test_a_bound_declaration_without_its_statement_is_refused(
    tmp_path: Path, field: str, value: str | None
) -> None:
    """Criterion 8."""
    source = _score_package(tmp_path, _declarations(_unstated_entry(field, value)))
    issues = _declaration_issues(source, tmp_path / "build")
    unstated = [text for code, text in issues if code == "DECLARATION_UNSTATED"]
    assert len(unstated) == 1, issues
    assert "decl-u" in unstated[0]


@pytest.mark.parametrize(
    ("field", "value"), [(c[1], c[2]) for c in UNSTATED], ids=[c[0] for c in UNSTATED]
)
def test_an_unbound_declaration_without_its_statement_compiles(
    tmp_path: Path, field: str, value: str | None
) -> None:
    """Criterion 8: unbound, so assumption and rationale are not required."""
    source = _score_package(tmp_path, _declarations(_unstated_entry(field, value)), reference=None)
    _compile(source, tmp_path / "build")


def test_evidence_refs_are_not_required(tmp_path: Path) -> None:
    """Criterion 8: a bound declaration with no `evidence_refs` compiles in this part."""
    entry = _entry()
    assert "evidence_refs" not in entry
    _compile(_score_package(tmp_path, _declarations(entry)), tmp_path / "build")


# --- 9. Every fault reported, in T4's order ------------------------------------


def test_every_fault_is_reported_once_in_the_note_order(tmp_path: Path) -> None:
    """Criterion 9: one issue per fault; one declaration's faults hide no other's."""
    alpha = _entry("decl-alpha", module="absent", function="score", draws_random=True)
    del alpha["assumption"]
    beta = _entry("decl-beta", function="draw", draws_random=False)
    del beta["rationale"]
    twin_one = _entry("decl-twin", function="tick")
    twin_two = _entry("decl-twin", function="tock")
    rules = RULES + (
        "\n\ndef tick(invocation):\n    return {}\n\n\ndef tock(invocation):\n    return {}\n"
    )
    source = _package(
        tmp_path,
        "pkg",
        [
            _process("proc-alpha", "package:absent:score"),
            _process("proc-beta", "package:rules:draw", mode="stochastic", effects=("ticks",)),
        ],
        {"rules.py": rules},
        _declarations(twin_one, alpha, beta, twin_two),
    )
    issues = _declaration_issues(source, tmp_path / "build")
    assert sorted(_codes(issues)) == sorted(
        [
            "DECLARATION_DUPLICATE",
            "DECLARATION_NO_CODE",
            "DECLARATION_RANDOM_MODE",
            "DECLARATION_UNSTATED",
            "DECLARATION_RANDOM_MODE",
            "DECLARATION_UNSTATED",
        ]
    ), issues
    for declaration_id in ("decl-alpha", "decl-beta"):
        own = [code for code, text in issues if declaration_id in text]
        assert own == sorted(own, key=T4_ORDER.__getitem__), (declaration_id, issues)
    alpha_codes = [code for code, text in issues if "decl-alpha" in text]
    assert alpha_codes == [
        "DECLARATION_NO_CODE",
        "DECLARATION_RANDOM_MODE",
        "DECLARATION_UNSTATED",
    ], issues
    beta_codes = [code for code, text in issues if "decl-beta" in text]
    assert beta_codes == ["DECLARATION_RANDOM_MODE", "DECLARATION_UNSTATED"], issues


# --- 10. A passing package runs its functions as before ------------------------


def test_a_package_whose_processes_bind_passing_declarations_runs(
    service: GenesisService,
) -> None:
    """Criterion 10: computational and stochastic package functions both run."""
    source = _package(
        service.workspace,
        "pkg",
        [
            _process("score", "package:rules:score"),
            _process("draw", "package:rules:draw", mode="stochastic", effects=("ticks",)),
        ],
        {"rules.py": RULES},
        _declarations(
            # Issue #331: the run refuses a state field `writes` does not name.
            _entry("score-rule", writes={"states": ["counter"]}),
            _entry("draw-rule", function="draw", draws_random=True, writes={"states": ["ticks"]}),
        ),
    )
    build = _service_build(service, source)
    _start(service, build)
    assert service.execute_run("r")["status"] == "completed"
    state = _state(service, "r")
    assert state["counter"] == SCORE
    assert 1000 <= state["ticks"] <= 1005
