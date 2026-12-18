"""Compile checks each name a bound declaration gives against its binding process.

Slice `declaration-binding-admission-checked` (Issue #327). Issue #325 made
compile refuse a `parameters`, `reads` or `writes` name in
`code/declarations.yaml` that the package does not declare. Nothing read the
binding process: a bound declaration with `writes: {states: [ticks]}` compiled
even when its process's `state_effects` named only `counter`. These tests pin
that every name a bound declaration gives must also be admitted by each process
that binds it -- by its context policy, its inputs, its `reads_condition`, its
`state_effects` and its outputs -- under the same three codes, naming the
process, in T4's place.

Every compile case builds a package in `tmp_path` and compiles it through
`StudyCompiler(source).compile`; criterion 9 compiles and runs one through
`GenesisService`. Nothing calls a provider.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler

STUDY_ID = "admission-study"

RULES = """\
def score(invocation):
    return {"counter": 1}


def other(invocation):
    return {}
"""

PARAMETER = "DECLARATION_PARAMETER_UNDECLARED"
READ = "DECLARATION_READ_UNDECLARED"
WRITE = "DECLARATION_WRITE_UNDECLARED"
NEW_CODES = (PARAMETER, READ, WRITE)

T4_ORDER = (
    "DECLARATION_DUPLICATE",
    "DECLARATION_NO_CODE",
    PARAMETER,
    READ,
    WRITE,
    "DECLARATION_RANDOM_MODE",
    "DECLARATION_UNSTATED",
)

# The package's context policies (see `_package`).
POLICIES: list[dict[str, Any]] = [
    {"id": "v", "allow": ["counter", "ticks"]},
    {"id": "w", "allow": ["inputs", "state.counter"]},
    # `counter` is allowed and redacted, so `ContextEngine.build` never places it.
    {"id": "redacted", "allow": ["counter", "ticks"], "redact": ["counter"]},
    {"id": "root", "allow": ["state"]},
    {"id": "beneath", "allow": ["counter.total", "state.ticks.last"]},
    {"id": "inputs-redacted", "allow": ["inputs", "counter"], "redact": ["inputs"]},
    {"id": "inputs-path", "allow": ["inputs.article"]},
]
BUILT_IN_POLICIES = ["private", "public", "none"]


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name == "rules":
            sys.modules.pop(name, None)


def _process(
    process_id: str = "score",
    reference: str = "package:rules:score",
    *,
    mode: str = "computational",
    policy: str = "v",
    effects: tuple[str, ...] = ("counter",),
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
    reads_condition: Any = ("condition.factors.dose",),
) -> dict[str, Any]:
    key = "function" if mode == "stochastic" else "entry_point"
    parameters: dict[str, Any] = {key: reference}
    if reads_condition is not None:
        parameters["reads_condition"] = (
            list(reads_condition) if isinstance(reads_condition, tuple) else reads_condition
        )
    process: dict[str, Any] = {
        "id": process_id,
        "executor": {"mode": mode, "parameters": parameters},
        "context_policy": policy,
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": field, "op": "set"} for field in effects],
    }
    if inputs:
        process["inputs"] = list(inputs)
    if outputs:
        process["outputs"] = [
            {"artifact_type": artifact, "schema_ref": artifact} for artifact in outputs
        ]
    return process


def _reader() -> dict[str, Any]:
    """A process bound to the clean `decl-other` declaration. It reads the factor,
    so FACTOR_UNREAD passes whatever the process under test reads, and produces
    `article`, so a process may take it as an input."""
    return _process("reader", "package:rules:other", effects=(), outputs=("article",))


def _package(
    root: Path,
    declarations: Any,
    *,
    processes: list[dict[str, Any]] | None = None,
    factors: bool = True,
    name: str = "pkg",
) -> Path:
    """A valid package declaring the factor `dose` (with ``factors``), the states
    `counter` and `ticks`, the artifact `article`, and the policies of `POLICIES`."""
    source = root / name
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "start": 0, "end": 2}}
    if factors:
        protocol["factors"] = [{"id": "dose", "levels": ["low", "high"]}]
    files: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": protocol,
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": POLICIES,
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 0},
                {"id": "ticks", "value_type": "integer", "initial": 0},
            ],
            "artifacts": [{"id": "article"}],
        },
        "openness": {"processes": [_process()] if processes is None else processes},
    }
    for file_name, value in files.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    code = source / "code"
    code.mkdir(parents=True, exist_ok=True)
    (code / "rules.py").write_text(RULES)
    (code / "declarations.yaml").write_text(yaml.safe_dump(declarations, sort_keys=False))
    return source


def _entry(
    declaration_id: str = "decl-bound",
    function: str = "score",
    *,
    draws_random: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": declaration_id,
        "module": "rules",
        "function": function,
        "assumption": f"The {function} rule sets the counter.",
        "draws_random": draws_random,
        "rationale": "No core executor carries this rule.",
    }
    entry.update(extra)
    return entry


def _declarations(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.0", "study_id": STUDY_ID, "functions": list(entries)}


def _bound(**fields: Any) -> dict[str, Any]:
    """`decl-bound` (bound by `score`) carries ``fields``; `decl-other` is clean."""
    return _declarations(_entry(**fields), _entry("decl-other", function="other"))


def _parameters(*names: str) -> list[dict[str, str]]:
    return [{"name": name, "type": "any"} for name in names]


def _compile(source: Path, output: Path) -> Path:
    return StudyCompiler(source).compile(output).path


def _records(source: Path, output: Path) -> list[tuple[str, str, tuple[str, ...]]]:
    """Compile ``source``, expect a refusal, and return (code, message, related_ids)."""
    with pytest.raises(ValueError) as caught:
        StudyCompiler(source).compile(output)
    assert not output.exists(), "a refused compile wrote a build"
    error = caught.value
    records = getattr(error, "issues", None)
    if records is not None:
        return [
            (str(r.code), str(r.message), tuple(str(i) for i in r.related_ids)) for r in records
        ]
    issues = []
    for line in str(error).splitlines():
        code, _, rest = line.partition(":")
        issues.append((code.strip(), rest, ()))
    return issues


def _new_code_records(source: Path, output: Path) -> list[tuple[str, str, tuple[str, ...]]]:
    """The issues under the three codes, or none when compile succeeds.

    Any other issue fails the test, so a fixture fault cannot pass for one."""
    try:
        StudyCompiler(source).compile(output)
    except ValueError:
        records = _records(source, output)
        assert all(record[0] in NEW_CODES for record in records), records
        return records
    return []


def _assert_refused_by_process(
    source: Path, output: Path, code: str, name: str, process_id: str = "score"
) -> None:
    """One issue under ``code`` naming `decl-bound`, ``name`` and ``process_id``,
    with the process in `related_ids`; no build written."""
    records = _records(source, output)
    matching = [(message, related) for code_, message, related in records if code_ == code]
    assert len(matching) == 1, records
    message, related = matching[0]
    text = f"{message} {' '.join(related)}"
    assert "decl-bound" in text, matching
    assert name in text, matching
    assert process_id in message, matching
    assert process_id in related, matching


def _process_issues(
    records: list[tuple[str, str, tuple[str, ...]]], code: str, process_id: str
) -> list[tuple[str, str, tuple[str, ...]]]:
    return [r for r in records if r[0] == code and process_id in r[2]]


# --- 1. Parameters a binding process does not admit ---------------------------

REFUSED_PARAMETERS = [
    # policy `w` allows `state.counter`; the process's policy `v` does not.
    ("context-allowed-by-another-policy", "context.data.state.counter", {}),
    # the only allow of `counter` in `redacted` is also redacted.
    ("context-allowed-only-redacted", "context.data.counter", {"policy": "redacted"}),
    *[
        (f"context-under-built-in-{policy}", "context.data.counter", {"policy": policy})
        for policy in BUILT_IN_POLICIES
    ],
    ("input-not-taken", "inputs.article", {}),
    # neither `reads.condition` nor the process's `reads_condition` covers `dose`;
    # `reader` reads it so FACTOR_UNREAD passes.
    ("factor-not-covered", "condition.factors.dose", {"reads_condition": ()}),
]


@pytest.mark.parametrize(
    ("name", "process"),
    [(case[1], case[2]) for case in REFUSED_PARAMETERS],
    ids=[case[0] for case in REFUSED_PARAMETERS],
)
def test_a_parameter_the_process_does_not_admit_is_refused(
    tmp_path: Path, name: str, process: dict[str, Any]
) -> None:
    """Criterion 1."""
    source = _package(
        tmp_path,
        _bound(parameters=_parameters(name)),
        processes=[_process(**process), _reader()],
    )
    _assert_refused_by_process(source, tmp_path / "build", PARAMETER, name)


ADMITTED_PARAMETERS = [
    *[
        (
            f"roots-under-built-in-{policy}",
            ["phase", "actor_ids", "context.data", "inputs"],
            {},
            {"policy": policy},
        )
        for policy in BUILT_IN_POLICIES
    ],
    ("context-equal-to-allow", ["context.data.counter"], {}, {}),
    ("context-beneath-allow", ["context.data.counter.total"], {}, {}),
    ("context-beneath-unredacted-allow", ["context.data.ticks"], {}, {"policy": "redacted"}),
    ("input-taken", ["inputs.article"], {}, {"inputs": ("article",)}),
    (
        "factor-covered-by-declaration-only",
        ["condition.factors.dose"],
        {"reads": {"condition": ["condition.factors.dose"]}},
        {"reads_condition": ()},
    ),
    (
        "factor-beneath-declaration-entry",
        ["condition.factors.dose"],
        {"reads": {"condition": ["condition.factors"]}},
        {"reads_condition": ()},
    ),
    ("factor-covered-by-process-only", ["condition.factors.dose"], {}, {}),
    (
        "condition-covered-by-condition",
        ["condition"],
        {"reads": {"condition": ["condition"]}},
        {"reads_condition": ()},
    ),
]


@pytest.mark.parametrize(
    ("names", "fields", "process"),
    [(case[1], case[2], case[3]) for case in ADMITTED_PARAMETERS],
    ids=[case[0] for case in ADMITTED_PARAMETERS],
)
def test_a_parameter_the_process_admits_compiles(
    tmp_path: Path, names: list[str], fields: dict[str, Any], process: dict[str, Any]
) -> None:
    """Criterion 2."""
    source = _package(
        tmp_path,
        _bound(parameters=_parameters(*names), **fields),
        processes=[_process(**process), _reader()],
    )
    _compile(source, tmp_path / "build")


# --- 3. Reads a binding process does not admit ---------------------------------

REFUSED_READS = [
    # policy `w` allows `inputs` and `state.counter`, not `ticks`.
    ("state-not-allowed", "states", "ticks", {"policy": "w"}),
    ("state-only-redacted", "states", "counter", {"policy": "redacted"}),
    ("state-under-built-in", "states", "counter", {"policy": "none"}),
    ("artifact-not-in-inputs", "artifacts", "article", {"policy": "w"}),
    # `v` allows no `inputs` root.
    ("artifact-input-without-inputs-allow", "artifacts", "article", {"inputs": ("article",)}),
    (
        "artifact-input-with-inputs-redacted",
        "artifacts",
        "article",
        {"inputs": ("article",), "policy": "inputs-redacted"},
    ),
]


@pytest.mark.parametrize(
    ("key", "name", "process"),
    [(case[1], case[2], case[3]) for case in REFUSED_READS],
    ids=[case[0] for case in REFUSED_READS],
)
def test_a_read_the_process_does_not_admit_is_refused(
    tmp_path: Path, key: str, name: str, process: dict[str, Any]
) -> None:
    """Criterion 3."""
    source = _package(
        tmp_path, _bound(reads={key: [name]}), processes=[_process(**process), _reader()]
    )
    _assert_refused_by_process(source, tmp_path / "build", READ, name)


ADMITTED_READS = [
    ("prefixed-state-under-bare-allow", {"states": ["state.counter"]}, {}),
    ("bare-state-under-prefixed-allow", {"states": ["counter"]}, {"policy": "w"}),
    ("state-under-allow-beneath-it", {"states": ["counter"]}, {"policy": "beneath"}),
    ("prefixed-state-under-allow-beneath-it", {"states": ["ticks"]}, {"policy": "beneath"}),
    ("state-under-state-root", {"states": ["ticks", "state.counter"]}, {"policy": "root"}),
    ("unredacted-state", {"states": ["ticks"]}, {"policy": "redacted"}),
    (
        "artifact-input-under-inputs-allow",
        {"artifacts": ["article"]},
        {"inputs": ("article",), "policy": "w"},
    ),
    (
        "condition-entries-under-built-in",
        {"condition": ["condition", "condition.factors.dose", "condition.id"]},
        {"policy": "none", "reads_condition": ()},
    ),
]


@pytest.mark.parametrize(
    ("reads", "process"),
    [(case[1], case[2]) for case in ADMITTED_READS],
    ids=[case[0] for case in ADMITTED_READS],
)
def test_a_read_the_process_admits_compiles(
    tmp_path: Path, reads: dict[str, list[str]], process: dict[str, Any]
) -> None:
    """Criterion 4."""
    source = _package(tmp_path, _bound(reads=reads), processes=[_process(**process), _reader()])
    _compile(source, tmp_path / "build")


def test_an_artifact_read_under_an_inputs_path_allow_compiles(tmp_path: Path) -> None:
    """Criterion 4 (the table): an allow entry beginning `inputs.` admits an input artifact."""
    source = _package(
        tmp_path,
        _bound(reads={"artifacts": ["article"]}),
        processes=[_process(inputs=("article",), policy="inputs-path"), _reader()],
    )
    _compile(source, tmp_path / "build")


# --- 5. Writes a binding process does not admit ---------------------------------

REFUSED_WRITES = [
    ("state-not-an-effect", "states", "ticks", {}),
    ("prefixed-state-not-an-effect", "states", "state.ticks", {}),
    ("artifact-not-an-output", "artifacts", "article", {}),
]


@pytest.mark.parametrize(
    ("key", "name", "process"),
    [(case[1], case[2], case[3]) for case in REFUSED_WRITES],
    ids=[case[0] for case in REFUSED_WRITES],
)
def test_a_write_the_process_does_not_admit_is_refused(
    tmp_path: Path, key: str, name: str, process: dict[str, Any]
) -> None:
    """Criterion 5."""
    source = _package(tmp_path, _bound(writes={key: [name]}), processes=[_process(**process)])
    _assert_refused_by_process(source, tmp_path / "build", WRITE, name)


ADMITTED_WRITES = [
    ("prefixed-state-under-bare-effect", {"states": ["state.counter"]}, {}),
    ("artifact-output", {"artifacts": ["article"]}, {"outputs": ("article",)}),
]


@pytest.mark.parametrize(
    ("writes", "process"),
    [(case[1], case[2]) for case in ADMITTED_WRITES],
    ids=[case[0] for case in ADMITTED_WRITES],
)
def test_a_write_the_process_admits_compiles(
    tmp_path: Path, writes: dict[str, list[str]], process: dict[str, Any]
) -> None:
    """Criterion 5's converse."""
    source = _package(tmp_path, _bound(writes=writes), processes=[_process(**process)])
    _compile(source, tmp_path / "build")


# --- 6. One issue per binding process that does not admit ----------------------

# (code, declaration fields, process kwargs that admit, process kwargs that do not)
PER_CODE = {
    PARAMETER: ({"parameters": _parameters("context.data.ticks")}, {}, {"policy": "w"}),
    READ: ({"reads": {"states": ["ticks"]}}, {}, {"policy": "w"}),
    WRITE: ({"writes": {"states": ["ticks"]}}, {"effects": ("counter", "ticks")}, {}),
}
UNDECLARED_PER_CODE = {
    PARAMETER: ({"parameters": _parameters("context.data.nosuch")}, "context.data.nosuch"),
    READ: ({"reads": {"states": ["nosuch"]}}, "nosuch"),
    WRITE: ({"writes": {"states": ["nosuch"]}}, "nosuch"),
}


@pytest.mark.parametrize("code", NEW_CODES)
def test_only_the_process_that_does_not_admit_is_named(tmp_path: Path, code: str) -> None:
    """Criterion 6: `score-a` admits the name, `score-b` does not: one issue, naming `score-b`."""
    fields, admits, refuses = PER_CODE[code]
    source = _package(
        tmp_path,
        _bound(**fields),
        processes=[_process("score-a", **admits), _process("score-b", **refuses)],
    )
    records = _new_code_records(source, tmp_path / "build")
    assert [r[0] for r in records] == [code], records
    assert "score-b" in records[0][1] and "score-b" in records[0][2], records
    assert "score-a" not in records[0][1] and "score-a" not in records[0][2], records


@pytest.mark.parametrize("code", NEW_CODES)
def test_each_process_that_does_not_admit_is_its_own_issue(tmp_path: Path, code: str) -> None:
    """Criterion 6: neither process admits the name: two issues, one per process."""
    fields, _admits, refuses = PER_CODE[code]
    source = _package(
        tmp_path,
        _bound(**fields),
        processes=[_process("score-a", **refuses), _process("score-b", **refuses)],
    )
    records = _new_code_records(source, tmp_path / "build")
    assert [r[0] for r in records] == [code, code], records
    assert len(_process_issues(records, code, "score-a")) == 1, records
    assert len(_process_issues(records, code, "score-b")) == 1, records


@pytest.mark.parametrize("code", NEW_CODES)
def test_a_package_fault_names_no_process(tmp_path: Path, code: str) -> None:
    """Criterion 6: a name the package does not declare is one issue, naming no
    process, however many processes bind the declaration (and neither admits it)."""
    fields, name = UNDECLARED_PER_CODE[code]
    _fields, _admits, refuses = PER_CODE[code]
    source = _package(
        tmp_path,
        _bound(**fields),
        processes=[_process("score-a", **refuses), _process("score-b", **refuses)],
    )
    records = _new_code_records(source, tmp_path / "build")
    assert [r[0] for r in records] == [code], records
    _code, message, related = records[0]
    assert name in f"{message} {' '.join(related)}", records
    for process_id in ("score-a", "score-b"):
        assert process_id not in message and process_id not in related, records


# --- 7. T4's order -------------------------------------------------------------


def test_process_faults_sit_in_the_note_order(tmp_path: Path) -> None:
    """Criterion 7: one declaration with process faults under all three codes, a
    random-mode fault and an unstated assumption: the codes come in T4's order."""
    entry = _entry(
        draws_random=True,
        parameters=_parameters("context.data.state.counter"),
        reads={"artifacts": ["article"]},
        writes={"states": ["ticks"]},
    )
    del entry["assumption"]
    source = _package(tmp_path, _declarations(entry), processes=[_process()])
    records = _records(source, tmp_path / "build")
    codes = [code for code, message, related in records if code in T4_ORDER]
    assert codes == [PARAMETER, READ, WRITE, "DECLARATION_RANDOM_MODE", "DECLARATION_UNSTATED"], (
        records
    )
    for code in NEW_CODES:
        assert _process_issues(records, code, "score"), (code, records)


# --- 8. Unbound declarations and malformed fields ------------------------------


def test_an_unbound_declaration_is_not_checked_against_a_process(tmp_path: Path) -> None:
    """Criterion 8: `decl-other` binds no process; names no process admits compile."""
    declarations = _declarations(
        _entry(),
        _entry(
            "decl-unbound",
            function="other",
            parameters=_parameters("context.data.state.counter", "inputs.article"),
            reads={"states": ["state.counter"], "artifacts": ["article"]},
            writes={"states": ["ticks"], "artifacts": ["article"]},
        ),
    )
    source = _package(tmp_path, declarations, processes=[_process(policy="none")])
    _compile(source, tmp_path / "build")


MALFORMED_FIELDS = [
    ("parameter-lacks-type", {"parameters": [{"name": "context.data.state.counter"}]}),
    ("reads-states-not-a-list", {"reads": {"states": "ticks"}}),
    ("reads-one-key-malformed", {"reads": {"states": ["ticks"], "artifacts": "article"}}),
    ("writes-states-not-strings", {"writes": {"states": [{"id": "ticks"}]}}),
    ("writes-unknown-key", {"writes": {"condition": ["x"], "states": ["ticks"]}}),
]


@pytest.mark.parametrize(
    "fields", [case[1] for case in MALFORMED_FIELDS], ids=[case[0] for case in MALFORMED_FIELDS]
)
def test_a_malformed_field_gives_no_process_issue(tmp_path: Path, fields: dict[str, Any]) -> None:
    """Criterion 8: a field refused as DECLARATION_INVALID is not checked against
    the binding process (policy `w` admits neither `ticks` nor that parameter)."""
    source = _package(tmp_path, _bound(**fields), processes=[_process(policy="w")])
    records = _records(source, tmp_path / "build")
    assert "DECLARATION_INVALID" in [r[0] for r in records], records
    assert not [r for r in records if r[0] in NEW_CODES], records


# --- 9. A passing package compiles and runs ------------------------------------


def test_a_passing_bound_declaration_compiles_and_runs(tmp_path: Path) -> None:
    """Criterion 9: a declaration naming only what the package declares and its
    process admits compiles through `GenesisService.compile_study`, and its
    computational process runs to `completed`."""
    from genesis.service import GenesisService

    workspace = tmp_path / "ws"
    workspace.mkdir()
    declarations = _declarations(
        _entry(
            parameters=_parameters("phase", "actor_ids", "context.data.counter", "inputs"),
            reads={"states": ["state.counter", "ticks"]},
            writes={"states": ["state.counter"]},
        )
    )
    source = _package(
        workspace,
        declarations,
        processes=[_process(reads_condition=None)],
        factors=False,
    )
    service = GenesisService(workspace)
    try:
        build = Path(service.compile_study(source, "builds/build")["path"])
        service.create_run({"id": "r", "study_id": STUDY_ID, "build": str(build)})
        result = service.execute_run("r")
        assert result["status"] == "completed"
        _version, state = service.persistence.latest_json_state("r")
        assert dict(state)["counter"] == 1
    finally:
        service.close()
