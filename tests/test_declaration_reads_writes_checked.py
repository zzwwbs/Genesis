"""Compile checks each name a declaration gives against the package.

Slice `declaration-reads-writes-checked` (Issue #325). Before it, compile
checked only the *shape* of a declaration's `parameters`, `reads` and `writes`
in `code/declarations.yaml`: `reads: {states: [no-such-state]}` compiled. These
tests pin that every name a well-shaped field gives must be one the package
declares, for a bound and an unbound declaration, refused with
`DECLARATION_PARAMETER_UNDECLARED`, `DECLARATION_READ_UNDECLARED` or
`DECLARATION_WRITE_UNDECLARED` between `DECLARATION_NO_CODE` and
`DECLARATION_RANDOM_MODE` (design note T4).

Admission by each process that binds a declaration is the following part
(`declaration-binding-admission-checked`). So every passing fixture with a
bound declaration names only what its binding process also admits, and no test
here asserts that a name a process does not admit compiles.

Every case builds a package in `tmp_path` and compiles it through
`StudyCompiler(source).compile`. Nothing calls a provider.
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
from tests.private_documents import read_private

STUDY_ID = "declaration-study"

RULES = """\
def score(invocation):
    return {"counter": 1}


def other(invocation):
    return {}


def spare(invocation):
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

# Identity of `_passing_package` (below) compiled at base commit 3e850bb, before
# this slice: (source_hash, build_hash, package_closure_digest). Criterion 9.
BASE_PASSING_IDENTITY = (
    "4f0f7e14305987355ab505ea9226b8a349ecc5dde3c449c56e8f08b3a39fdf1d",
    "bb768b6a7ddbf3233bb993121c49b3ece9e7e1222707832baeffa0b9152091c4",
    "51f247cd99ededd8a0f492c13b52cd68f1913b8d676d7b0b9b3e8aa1d93e4dbc",
)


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
    effects: tuple[str, ...] = ("counter",),
) -> dict[str, Any]:
    """A process whose `reads_condition` reads the factor, so FACTOR_UNREAD passes."""
    key = "function" if mode == "stochastic" else "entry_point"
    return {
        "id": process_id,
        "executor": {
            "mode": mode,
            "parameters": {key: reference, "reads_condition": ["condition.factors.dose"]},
        },
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": field, "op": "set"} for field in effects],
    }


def _package(
    root: Path,
    declarations: Any,
    *,
    processes: list[dict[str, Any]] | None = None,
    rules: str = RULES,
    conditions: list[dict[str, Any]] | None = None,
    name: str = "pkg",
) -> Path:
    """A valid package declaring what the cases name.

    It declares the factor `dose`, the states `counter` and `ticks`, the
    artifact `article`, the process `score` (by default), and two context
    policies: `v` allows `counter` and `ticks`, `w` allows `inputs` and
    `state.counter`.
    """
    source = root / name
    source.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    protocol: dict[str, Any] = {
        "time_model": {"type": "rounds", "start": 0, "end": 2},
        "factors": [{"id": "dose", "levels": ["low", "high"]}],
    }
    if conditions is not None:
        protocol["conditions"] = conditions
    files: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": protocol,
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [
                {"id": "v", "allow": ["counter", "ticks"]},
                {"id": "w", "allow": ["inputs", "state.counter"]},
            ],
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
    (code / "rules.py").write_text(rules)
    (code / "declarations.yaml").write_text(yaml.safe_dump(declarations, sort_keys=False))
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


def _declarations(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.0", "study_id": STUDY_ID, "functions": list(entries)}


def _with_bound(**fields: Any) -> dict[str, Any]:
    """The bound `score` declaration carries ``fields``."""
    return _declarations(_entry("decl-bound", **fields))


def _with_unbound(**fields: Any) -> dict[str, Any]:
    """A clean bound `score` declaration, and an unbound `other` one carrying ``fields``."""
    return _declarations(_entry(), _entry("decl-unbound", function="other", **fields))


DECLARED_BY = {"bound": _with_bound, "unbound": _with_unbound}
TARGET = {"bound": "decl-bound", "unbound": "decl-unbound"}


def _compile(source: Path, output: Path) -> Path:
    return StudyCompiler(source).compile(output).path


def _issues(source: Path, output: Path) -> list[tuple[str, str]]:
    """Compile ``source``, expect a refusal, and return its (code, text) issues.

    The text joins the message and any related ids, so a test can ask whether
    an issue names a declaration or a name wherever the compiler put it.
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


def _new_code_issues(source: Path, output: Path) -> list[tuple[str, str]]:
    """The issues under the three new codes, or none when compile succeeds."""
    try:
        StudyCompiler(source).compile(output)
    except ValueError:
        return [issue for issue in _issues(source, output) if issue[0] in NEW_CODES]
    return []


def _identity(build: Path) -> tuple[str, str, str]:
    manifest = json.loads((build / "build_manifest.json").read_text())
    return (
        str(manifest["source_hash"]),
        str(manifest["build_hash"]),
        str(manifest["package_closure_digest"]),
    )


def _assert_refused_once(
    source: Path, output: Path, code: str, declaration_id: str, name: str
) -> None:
    issues = _issues(source, output)
    matching = [text for code_, text in issues if code_ == code]
    assert len(matching) == 1, issues
    assert declaration_id in matching[0], matching
    assert name in matching[0], matching
    assert "declare" in matching[0], matching


# --- 1. Always-declared parameter roots ---------------------------------------

ALWAYS_DECLARED = ["phase", "actor_ids", "context.data", "inputs", "condition", "condition.factors"]


def _parameters(*names: str) -> list[dict[str, str]]:
    return [{"name": name, "type": "any"} for name in names]


def test_always_declared_parameters_compile_on_an_unbound_declaration(tmp_path: Path) -> None:
    """Criterion 1, unbound."""
    source = _package(tmp_path, _with_unbound(parameters=_parameters(*ALWAYS_DECLARED)))
    _compile(source, tmp_path / "build")


def test_always_declared_parameters_compile_on_a_bound_declaration(tmp_path: Path) -> None:
    """Criterion 1, bound: `reads.condition` names `condition` and policy `v` allows a path."""
    declarations = _with_bound(
        parameters=_parameters(*ALWAYS_DECLARED), reads={"condition": ["condition"]}
    )
    _compile(_package(tmp_path, declarations), tmp_path / "build")


# --- 2. Parameters the package does not declare --------------------------------

UNDECLARED_PARAMETERS = [
    ("root-state", "state.counter"),
    ("root-time", "time"),
    ("factor-not-declared", "condition.factors.nosuch"),
    ("condition-path-unresolvable", "condition.nosuch"),
    ("context-path-no-policy", "context.data.nothing"),
    # `ticks` is allowed only as `ticks`; the envelope key is the allow entry's
    # own spelling, so `state.ticks` is a key no policy places.
    ("context-path-other-spelling", "context.data.state.ticks"),
    ("input-neither-artifact-nor-process", "inputs.nosuch"),
]


@pytest.mark.parametrize("binding", ["bound", "unbound"])
@pytest.mark.parametrize(
    "name", [case[1] for case in UNDECLARED_PARAMETERS], ids=[c[0] for c in UNDECLARED_PARAMETERS]
)
def test_an_undeclared_parameter_is_refused(tmp_path: Path, binding: str, name: str) -> None:
    """Criterion 2: one issue naming the declaration and the name; no build written."""
    source = _package(tmp_path, DECLARED_BY[binding](parameters=_parameters(name)))
    _assert_refused_once(source, tmp_path / "build", PARAMETER, TARGET[binding], name)


DECLARED_PARAMETERS = [
    ("declared-factor", "condition.factors.dose"),
    ("deeper-into-declared-factor", "condition.factors.dose.level"),
    ("resolvable-condition-path", "condition.id"),
    ("context-path-policy-v", "context.data.counter"),
    ("context-path-beneath-policy-v", "context.data.counter.total"),
    ("context-path-policy-w", "context.data.state.counter"),
    ("context-path-inputs-root", "context.data.inputs"),
    ("input-artifact", "inputs.article"),
    ("input-process", "inputs.score"),
]


@pytest.mark.parametrize(
    "name", [case[1] for case in DECLARED_PARAMETERS], ids=[c[0] for c in DECLARED_PARAMETERS]
)
def test_a_declared_parameter_compiles_on_an_unbound_declaration(tmp_path: Path, name: str) -> None:
    """Criterion 2's converse, on an unbound declaration."""
    source = _package(tmp_path, _with_unbound(parameters=_parameters(name)))
    _compile(source, tmp_path / "build")


# --- 3. Reads the package does not declare -------------------------------------

UNDECLARED_READS = [
    ("condition-unresolvable", "condition", "condition.nosuch"),
    ("condition-factor-not-declared", "condition", "condition.factors.nosuch"),
    ("state-not-declared", "states", "nosuch"),
    ("state-prefixed-not-declared", "states", "state.nosuch"),
    ("artifact-not-declared", "artifacts", "nosuch"),
    ("artifact-is-a-state", "artifacts", "counter"),
]


@pytest.mark.parametrize("binding", ["bound", "unbound"])
@pytest.mark.parametrize(
    ("key", "name"),
    [(case[1], case[2]) for case in UNDECLARED_READS],
    ids=[case[0] for case in UNDECLARED_READS],
)
def test_an_undeclared_read_is_refused(tmp_path: Path, binding: str, key: str, name: str) -> None:
    """Criterion 3: one issue naming the declaration and the entry."""
    source = _package(tmp_path, DECLARED_BY[binding](reads={key: [name]}))
    _assert_refused_once(source, tmp_path / "build", READ, TARGET[binding], name)


DECLARED_READS = [
    ("condition-root", {"condition": ["condition"]}),
    ("condition-factors", {"condition": ["condition.factors"]}),
    ("condition-declared-factor", {"condition": ["condition.factors.dose"]}),
    ("condition-deeper-path", {"condition": ["condition.factors.dose.level"]}),
    ("condition-id", {"condition": ["condition.id"]}),
    ("state-bare", {"states": ["counter"]}),
    ("state-prefixed", {"states": ["state.ticks"]}),
    ("artifact", {"artifacts": ["article"]}),
]


@pytest.mark.parametrize(
    "reads", [case[1] for case in DECLARED_READS], ids=[case[0] for case in DECLARED_READS]
)
def test_a_declared_read_compiles_on_an_unbound_declaration(
    tmp_path: Path, reads: dict[str, list[str]]
) -> None:
    """Criterion 3's converse."""
    _compile(_package(tmp_path, _with_unbound(reads=reads)), tmp_path / "build")


@pytest.mark.parametrize(
    "reads",
    [{"states": ["counter"]}, {"states": ["state.counter"]}, {"condition": ["condition"]}],
    ids=["state-bare", "state-prefixed", "condition-root"],
)
def test_a_declared_read_compiles_on_a_bound_declaration(
    tmp_path: Path, reads: dict[str, list[str]]
) -> None:
    """Criterion 3's converse, bound: policy `v` allows `counter`."""
    _compile(_package(tmp_path, _with_bound(reads=reads)), tmp_path / "build")


# --- 4. Writes the package does not declare ------------------------------------

UNDECLARED_WRITES = [
    ("state-not-declared", "states", "nosuch"),
    ("state-prefixed-not-declared", "states", "state.nosuch"),
    ("artifact-not-declared", "artifacts", "nosuch"),
    ("artifact-is-a-state", "artifacts", "counter"),
]


@pytest.mark.parametrize("binding", ["bound", "unbound"])
@pytest.mark.parametrize(
    ("key", "name"),
    [(case[1], case[2]) for case in UNDECLARED_WRITES],
    ids=[case[0] for case in UNDECLARED_WRITES],
)
def test_an_undeclared_write_is_refused(tmp_path: Path, binding: str, key: str, name: str) -> None:
    """Criterion 4: one issue naming the declaration and the entry."""
    source = _package(tmp_path, DECLARED_BY[binding](writes={key: [name]}))
    _assert_refused_once(source, tmp_path / "build", WRITE, TARGET[binding], name)


@pytest.mark.parametrize(
    "writes",
    [{"states": ["counter"]}, {"states": ["state.ticks"]}, {"artifacts": ["article"]}],
    ids=["state-bare", "state-prefixed", "artifact"],
)
def test_a_declared_write_compiles_on_an_unbound_declaration(
    tmp_path: Path, writes: dict[str, list[str]]
) -> None:
    """Criterion 4's converse."""
    _compile(_package(tmp_path, _with_unbound(writes=writes)), tmp_path / "build")


# --- 5. Optional fields, and writes checked in one direction only --------------


def test_writes_that_omit_a_process_effect_compile(tmp_path: Path) -> None:
    """Criterion 5: the process sets `counter` and `ticks`; `writes` names only `counter`."""
    source = _package(
        tmp_path,
        _with_bound(writes={"states": ["counter"]}),
        processes=[_process(effects=("counter", "ticks"))],
    )
    _compile(source, tmp_path / "build")


def test_a_bound_declaration_without_parameters_reads_or_writes_compiles(tmp_path: Path) -> None:
    """Criterion 5."""
    entry = _entry("decl-bound")
    assert not {"parameters", "reads", "writes"} & set(entry)
    _compile(_package(tmp_path, _declarations(entry)), tmp_path / "build")


# --- 6. Every fault reported, once, in T4's order ------------------------------


def test_every_fault_is_reported_in_the_note_order(tmp_path: Path) -> None:
    """Criterion 6: each of the seven codes, for one declaration, in T4's order;
    another declaration's faults are kept."""
    alpha = _entry(
        "decl-alpha",
        module="absent",
        draws_random=True,
        parameters=_parameters("time"),
        reads={"states": ["no-such-read"]},
        writes={"states": ["no-such-write"]},
    )
    del alpha["assumption"]
    alpha_twin = _entry("decl-alpha", function="spare")
    beta = _entry(
        "decl-beta",
        function="other",
        parameters=_parameters("inputs.no-such-input"),
        reads={"artifacts": ["no-such-artifact"]},
        writes={"artifacts": ["no-such-output"]},
    )
    source = _package(
        tmp_path,
        _declarations(_entry(), alpha, beta, alpha_twin),
        processes=[_process(), _process("proc-alpha", "package:absent:score")],
    )
    issues = _issues(source, tmp_path / "build")
    alpha_codes = [code for code, text in issues if code in T4_ORDER and "decl-alpha" in text]
    assert alpha_codes == list(T4_ORDER), issues
    beta_issues = [(code, text) for code, text in issues if "decl-beta" in text]
    assert [code for code, _ in beta_issues] == [PARAMETER, READ, WRITE], issues
    for name in ("inputs.no-such-input", "no-such-artifact", "no-such-output"):
        assert sum(name in text for _code, text in beta_issues) == 1, (name, issues)


def test_every_undeclared_name_is_its_own_issue(tmp_path: Path) -> None:
    """Criterion 6: one issue per name, not one per field."""
    declarations = _with_unbound(
        parameters=_parameters("time", "state.counter"),
        reads={"states": ["no-such-a", "no-such-b"], "artifacts": ["no-such-c"]},
        writes={"states": ["no-such-d"], "artifacts": ["no-such-e", "no-such-f"]},
    )
    issues = _new_code_issues(_package(tmp_path, declarations), tmp_path / "build")
    expected = {
        PARAMETER: ["time", "state.counter"],
        READ: ["no-such-a", "no-such-b", "no-such-c"],
        WRITE: ["no-such-d", "no-such-e", "no-such-f"],
    }
    for code, names in expected.items():
        texts = [text for code_, text in issues if code_ == code]
        assert len(texts) == len(names), (code, issues)
        for name in names:
            assert sum(name in text for text in texts) == 1, (code, name, issues)


def test_a_package_fault_is_one_issue_however_many_processes_bind(tmp_path: Path) -> None:
    """Criterion 6: two processes bind the declaration; each undeclared name is one issue."""
    declarations = _with_bound(
        parameters=_parameters("time"),
        reads={"states": ["no-such-read"]},
        writes={"states": ["no-such-write"]},
    )
    source = _package(
        tmp_path,
        declarations,
        processes=[_process("score-a"), _process("score-b")],
    )
    issues = _new_code_issues(source, tmp_path / "build")
    assert sorted(code for code, _ in issues) == sorted([PARAMETER, READ, WRITE]), issues
    for _code, text in issues:
        assert "decl-bound" in text


# --- 7. A malformed field is not checked again ---------------------------------

MALFORMED_FIELDS = [
    ("parameter-lacks-type", {"parameters": [{"name": "time"}]}),
    (
        "one-parameter-malformed",
        {"parameters": [{"name": "time", "type": "any"}, {"name": "inputs.nosuch"}]},
    ),
    ("parameters-not-a-list", {"parameters": {"name": "time", "type": "any"}}),
    ("reads-states-not-a-list", {"reads": {"states": "nosuch"}}),
    ("reads-condition-not-strings", {"reads": {"condition": [1]}}),
    (
        "reads-one-key-malformed",
        {"reads": {"states": ["nosuch"], "artifacts": "nosuch-artifact"}},
    ),
    ("reads-not-a-mapping", {"reads": ["nosuch"]}),
    ("writes-states-not-strings", {"writes": {"states": [{"id": "nosuch"}]}}),
    ("writes-unknown-key", {"writes": {"condition": ["x"], "states": ["nosuch"]}}),
    ("writes-not-a-mapping", {"writes": "nosuch"}),
]


@pytest.mark.parametrize(
    "fields", [case[1] for case in MALFORMED_FIELDS], ids=[case[0] for case in MALFORMED_FIELDS]
)
def test_a_malformed_field_gives_only_declaration_invalid(
    tmp_path: Path, fields: dict[str, Any]
) -> None:
    """Criterion 7."""
    source = _package(tmp_path, _with_unbound(**fields))
    issues = _issues(source, tmp_path / "build")
    assert "DECLARATION_INVALID" in [code for code, _ in issues], issues
    assert not [code for code, _ in issues if code in NEW_CODES], issues


# --- 8. An ambiguous protocol leaves condition names unchecked -----------------


@pytest.mark.parametrize("binding", ["bound", "unbound"])
def test_an_ambiguous_protocol_gives_no_condition_name_issue(tmp_path: Path, binding: str) -> None:
    """Criterion 8: `PROTOCOL_CONDITIONS_AMBIGUOUS` reports the package instead."""
    declarations = DECLARED_BY[binding](
        parameters=_parameters("condition.factors.nosuch", "condition.nosuch"),
        reads={"condition": ["condition.factors.nosuch", "condition.nosuch"]},
    )
    source = _package(tmp_path, declarations, conditions=[{"id": "c1", "dose": "low"}])
    issues = _issues(source, tmp_path / "build")
    assert "PROTOCOL_CONDITIONS_AMBIGUOUS" in [code for code, _ in issues], issues
    assert not [code for code, _ in issues if code in NEW_CODES], issues


# --- 9. A passing declaration compiles to the build it compiled to -------------


def _passing_package(root: Path) -> Path:
    return _package(
        root,
        _declarations(
            _entry(
                parameters=_parameters("phase", "context.data.counter", "condition"),
                reads={"condition": ["condition"], "states": ["counter"]},
                writes={"states": ["counter"]},
            ),
            _entry(
                "decl-unbound",
                function="other",
                parameters=_parameters("inputs.article", "condition.factors.dose"),
                reads={"artifacts": ["article"], "states": ["state.ticks"]},
                writes={"artifacts": ["article"], "states": ["ticks"]},
            ),
        ),
    )


def test_a_passing_declaration_compiles_to_the_base_build(tmp_path: Path) -> None:
    """Criterion 9: no byte is added to a build by these checks."""
    build = _compile(_passing_package(tmp_path), tmp_path / "build")
    assert _identity(build) == BASE_PASSING_IDENTITY


# --- 10. The architecture page -------------------------------------------------


def test_the_architecture_page_states_the_package_level_checks() -> None:
    """Criterion 10: the "Study-code references" paragraph names the three codes in
    T4's place, and says the reverse direction is the runtime's.

    Issue #327 (criterion 11) builds admission by each binding process, so the
    paragraph no longer says admission is not yet checked: it names what a
    binding process admits by and says those faults name the process."""
    text = read_private(Path(__file__).parents[1] / "docs" / "GENESIS_Architecture.md")
    paragraphs = [p for p in text.split("\n\n") if p.startswith("**Study-code references.**")]
    assert len(paragraphs) == 1
    paragraph = paragraphs[0]
    positions = [paragraph.find(code) for code in T4_ORDER]
    assert all(position >= 0 for position in positions), dict(zip(T4_ORDER, positions, strict=True))
    assert positions == sorted(positions), dict(zip(T4_ORDER, positions, strict=True))
    for field in ("parameters", "reads", "writes"):
        assert paragraph.count(field) >= 2, f"the paragraph names {field} only as optional"
    lowered = paragraph.lower()
    assert "admi" in lowered, "admission by a binding process is not described"
    sentences = [s for s in lowered.replace(" -- ", " ").split(". ") if "admi" in s]
    assert not [s for s in sentences if "not yet" in s or "not checked" in s], (
        "the paragraph still says admission by a binding process is not yet checked"
    )
    assert "against the package alone" not in lowered
    assert "binding process" in lowered or "process that binds" in lowered
    for source in ("context policy", "inputs", "reads_condition", "state_effects", "outputs"):
        assert any(source in s for s in sentences), f"admission by its {source} is not described"
    assert any("name" in s and "process" in s for s in sentences), (
        "the paragraph does not say an admission fault names the process"
    )
    assert "reverse" in lowered, "the paragraph does not say compile skips the reverse check"
    assert any(word in lowered for word in ("runtime", "run time", "run-time"))
