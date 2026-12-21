"""Issue #461: a declaration refusal says what form the compiler accepts.

Finding BN of the 2026-12-21 blind-agent authoring test: an agent spent three
openness proposals on ``evidence_refs`` (integers, ``{target, source_turns}``
objects, a mixed list), each refused as "states no evidence_refs" although a
value was present; it guessed ``state`` and ``inputs`` as ``reads``/``writes``
keys; and it was told a parameter "the package does not declare" with no word on
what would. Here:

- a present ``evidence_refs`` that states no ref is refused under
  ``DECLARATION_UNSTATED`` with the accepted form, and one that is not a list of
  strings under ``DECLARATION_INVALID`` with the same form (criteria 1, 2); an
  absent one keeps its message, and what states evidence is unchanged (criterion 3);
- the package-level ``DECLARATION_PARAMETER_UNDECLARED`` message keeps its words
  and gains what a parameter may name (criterion 4); the process-level message is
  unchanged (criterion 5);
- a malformed ``reads`` or ``writes`` names the admitted keys (criterion 6); the
  ``parameters`` shape messages are unchanged (criterion 7);
- each changed fault is refused at the same stage with the same mark (criterion 8),
  and the clickbait build hash is unchanged (criterion 9);
- README Part 1 documents ``code/declarations.yaml`` field by field (criterion 10),
  and the architecture page says these refusals state the form (criterion 11).

Packages compile offline through ``StudyCompiler``; sessions are driven offline
through the service as ``tests/test_compile_errors_name_their_stage.py`` drives
them, with the intent check off and no provider call.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from genesis.compiler import StudyCompiler
from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_edits_through_session import (
    RESEARCHER,
    AgentScriptedProvider,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_compile_errors_name_their_stage import (
    _approval,
    _base,
    _build_hash,
    _run,
    _validation,
)
from tests.test_declaration_faults_reported_at_their_stage import (
    DECLARATION,
    INVALID,
    PARAMETER,
    UNSTATED,
    _agent_through,
    _assert_not_approved,
    _compile_errors,
    _entry,
    _errors,
    _hash,
    _openness,
    _propose,
    _refused,
    _version,
    _with_code,
)
from tests.test_declaration_reads_writes_checked import (
    _forget_loaded_package_modules,  # noqa: F401  (autouse: forget loaded package modules)
    _package,
    _parameters,
    _with_bound,
    _with_unbound,
)
from tests.test_declaration_shape_refused_at_openness import DOMAIN_REFUSED

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"

SHAPE = "DECLARATION_INVALID"
ELICITATION = {"origin": "elicitation", "sessions": ["session-1"]}
COMPILE_DECLARATION = "decl-bound"

# The accepted form of ``evidence_refs`` each evidence refusal states (criteria 1, 2).
EVIDENCE_FORM = ("evidence_refs", "a list of non-empty strings", "recorded turn")
OLD_UNSTATED = "states no evidence_refs"

# What the package-level parameter message gains (criterion 4). It holds no quote
# and not ``names parameter '``, so ``elicitation.py``'s matching reads the name
# it read before. The five scenarios of ``base.json`` carry exactly this text.
PARAMETER_FORM = (
    ". A parameter names a condition path (condition.*), a context item the context"
    " policy allows (context.data.*), a process input (inputs.*), phase or actor_ids,"
    " and never a setting in executor.parameters"
)

READ_KEYS = ("artifacts", "condition", "states")
WRITE_KEYS = ("artifacts", "states")


def _parameter_message(declaration_id: str, name: str) -> str:
    return (
        f"declaration '{declaration_id}' names parameter '{name}', "
        "which the package does not declare" + PARAMETER_FORM
    )


def _records(source: Path, output: Path, provenance: Any = None) -> list[Any]:
    """Compile ``source`` and return the refusal's records; no build is written."""
    compiler = (
        StudyCompiler(source)
        if provenance is None
        else StudyCompiler(source, package_provenance=dict(provenance))
    )
    with pytest.raises(ValueError) as caught:
        compiler.compile(output)
    assert not output.exists(), "a refused compile wrote a build"
    records = getattr(caught.value, "issues", None)
    assert records is not None, str(caught.value)
    return list(records)


def _coded(records: list[Any], code: str) -> list[Any]:
    return [record for record in records if record.code == code]


def _assert_states_evidence_form(message: str) -> None:
    for words in EVIDENCE_FORM:
        assert words in message, message


# === Criterion 1: a present evidence_refs that states no ref ==================================

PRESENT_NO_REF = {
    "integer": [1],
    "object": [{"target": "x"}],
    "mixed": ["ok", 2],
    "empty-list": [],
    "empty-string": [""],
    "blank": ["  "],
}


@pytest.mark.parametrize("refs", list(PRESENT_NO_REF.values()), ids=list(PRESENT_NO_REF))
def test_a_present_evidence_refs_that_states_no_ref_states_the_form(
    tmp_path: Path, refs: Any
) -> None:
    """Criterion 1: one ``DECLARATION_UNSTATED`` naming the declaration, with the
    accepted form and without "states no evidence_refs"."""
    source = _package(tmp_path, _with_bound(evidence_refs=refs))
    records = _records(source, tmp_path / "build", ELICITATION)
    unstated = [r for r in _coded(records, UNSTATED) if "evidence_refs" in r.message]
    assert len(unstated) == 1, records
    message = unstated[0].message
    assert f"'{COMPILE_DECLARATION}'" in message, message
    assert OLD_UNSTATED not in message, message
    _assert_states_evidence_form(message)


# === Criterion 2: an evidence_refs that is not a list of strings ==============================

NOT_STRINGS = {"integer": [1], "object": [{"target": "x"}], "string": "turn-1"}


@pytest.mark.parametrize("refs", list(NOT_STRINGS.values()), ids=list(NOT_STRINGS))
def test_an_evidence_refs_not_a_list_of_strings_states_the_form(tmp_path: Path, refs: Any) -> None:
    """Criterion 2: ``DECLARATION_INVALID`` at ``…/evidence_refs`` with the form."""
    source = _package(tmp_path, _with_bound(evidence_refs=refs))
    records = _records(source, tmp_path / "build", ELICITATION)
    invalid = _coded(records, SHAPE)
    assert len(invalid) == 1, records
    assert invalid[0].json_pointer == "code/declarations.yaml/functions[0]/evidence_refs"
    _assert_states_evidence_form(invalid[0].message)


# === Criterion 3: absent evidence_refs, and what states evidence ==============================


def test_an_absent_evidence_refs_keeps_its_message(tmp_path: Path) -> None:
    """Criterion 3."""
    source = _package(tmp_path, _with_bound())
    records = _records(source, tmp_path / "build", ELICITATION)
    assert [r.message for r in _coded(records, UNSTATED)] == [
        f"declaration '{COMPILE_DECLARATION}' is bound as an executor but states no evidence_refs"
    ], records


@pytest.mark.parametrize("refs", [["turn-3"], ["turn-3", ""]], ids=["one-ref", "ref-and-blank"])
def test_an_evidence_refs_that_states_a_ref_compiles(tmp_path: Path, refs: list[str]) -> None:
    """Criterion 3: which values state evidence does not change."""
    source = _package(tmp_path, _with_bound(evidence_refs=refs))
    build = StudyCompiler(source, package_provenance=dict(ELICITATION)).compile(tmp_path / "b")
    assert (Path(build.path) / "build_manifest.json").is_file()


# === Criterion 4: the package-level parameter message =========================================

UNDECLARED_NAMES = {
    "executor-setting": "threshold",
    "no-root": "time",
    "state-root": "state.counter",
    "context-no-policy": "context.data.nothing",
    "input-undeclared": "inputs.nosuch",
    "condition-unresolvable": "condition.nosuch",
}


@pytest.mark.parametrize("binding", ["bound", "unbound"])
@pytest.mark.parametrize("name", list(UNDECLARED_NAMES.values()), ids=list(UNDECLARED_NAMES))
def test_an_undeclared_parameter_says_what_a_parameter_names(
    tmp_path: Path, binding: str, name: str
) -> None:
    """Criterion 4: the old words first, then the accepted form."""
    fields = {"parameters": _parameters(name)}
    declarations = _with_bound(**fields) if binding == "bound" else _with_unbound(**fields)
    declaration_id = COMPILE_DECLARATION if binding == "bound" else "decl-unbound"
    records = _records(_package(tmp_path, declarations), tmp_path / "build")
    messages = [r.message for r in _coded(records, PARAMETER)]
    assert messages == [_parameter_message(declaration_id, name)], records


def test_the_parameter_form_names_each_root_and_excludes_executor_settings() -> None:
    """Criterion 4 and the constraint on ``elicitation.py``'s matching: the form
    names the three roots and the executor's settings, and holds no quote."""
    for words in ("condition.", "context.data.", "context policy", "inputs.", "executor"):
        assert words in PARAMETER_FORM
    assert "'" not in PARAMETER_FORM and "names parameter" not in PARAMETER_FORM
    assert "which process" not in PARAMETER_FORM


# === Criterion 5: the process-level message is unchanged ======================================


def test_the_process_level_parameter_message_is_unchanged(tmp_path: Path) -> None:
    """Criterion 5: policy ``w`` declares ``state.counter``; ``score``'s policy
    ``v`` does not allow it."""
    name = "context.data.state.counter"
    source = _package(tmp_path, _with_bound(parameters=_parameters(name)))
    records = _records(source, tmp_path / "build")
    assert [r.message for r in _coded(records, PARAMETER)] == [
        f"declaration '{COMPILE_DECLARATION}' names '{name}', which process 'score' "
        "does not admit: its context policy does not allow it"
    ], records


# === Criterion 6: reads and writes name the admitted keys =====================================

MALFORMED_PATHS = {
    "reads-not-a-mapping": ("reads", ["x"], READ_KEYS),
    "reads-entry-not-a-list": ("reads", {"states": "x"}, READ_KEYS),
    "reads-entry-not-strings": ("reads", {"condition": [1]}, READ_KEYS),
    "writes-not-a-mapping": ("writes", "x", WRITE_KEYS),
    "writes-entry-not-strings": ("writes", {"artifacts": [1]}, WRITE_KEYS),
}


@pytest.mark.parametrize("case", list(MALFORMED_PATHS))
def test_a_malformed_reads_or_writes_names_the_admitted_keys(tmp_path: Path, case: str) -> None:
    """Criterion 6: the two messages that did not name the keys now do."""
    field, value, keys = MALFORMED_PATHS[case]
    records = _records(_package(tmp_path, _with_bound(**{field: value})), tmp_path / "build")
    invalid = _coded(records, SHAPE)
    assert len(invalid) == 1, records
    assert invalid[0].json_pointer.startswith(f"code/declarations.yaml/functions[0]/{field}")
    message = invalid[0].message
    assert field in message, message
    for key in keys:
        assert re.search(rf"\b{key}\b", message), (key, message)


UNKNOWN_KEYS = {
    "reads-state": (
        "reads",
        {"state": ["x"]},
        "reads does not name the key 'state'; it admits ['artifacts', 'condition', 'states']",
    ),
    "writes-inputs": (
        "writes",
        {"inputs": ["x"]},
        "writes does not name the key 'inputs'; it admits ['artifacts', 'states']",
    ),
}


@pytest.mark.parametrize("case", list(UNKNOWN_KEYS))
def test_an_unknown_reads_or_writes_key_still_names_the_admitted_keys(
    tmp_path: Path, case: str
) -> None:
    """Criterion 6: the unknown-key message is unchanged."""
    field, value, expected = UNKNOWN_KEYS[case]
    records = _records(_package(tmp_path, _with_bound(**{field: value})), tmp_path / "build")
    assert [r.message for r in _coded(records, SHAPE)] == [expected], records


# === Criterion 7: the parameters shape messages are unchanged =================================

PARAMETER_SHAPES = {
    "not-a-list": (
        {"context.data.ticks": "any"},
        "parameters must be a list of {name, type} pairs",
    ),
    "pair-lacks-type": (
        [{"name": "time"}],
        "parameters must be a list of {name, type} string pairs",
    ),
}


@pytest.mark.parametrize("case", list(PARAMETER_SHAPES))
def test_the_parameters_shape_messages_are_unchanged(tmp_path: Path, case: str) -> None:
    """Criterion 7."""
    value, expected = PARAMETER_SHAPES[case]
    records = _records(_package(tmp_path, _with_bound(parameters=value)), tmp_path / "build")
    assert [r.message for r in _coded(records, SHAPE)] == [expected], records


# === Criterion 8: the same stage and the same mark ============================================


@pytest.mark.parametrize(
    ("name", "parameter"),
    [
        ("openness-parameter-context", "context.data.ticks"),
        ("openness-parameter-inputs", "inputs.article"),
        ("theory-parameter-context", "context.data.ticks"),
        ("theory-parameter-inputs", "inputs.article"),
    ],
)
def test_an_undeclared_parameter_with_the_form_still_clears_at_domain(
    service: GenesisService,  # noqa: F811
    name: str,
    parameter: str,
) -> None:
    """Criterion 8: marked cleared at domain at openness and theory, not refused."""
    session_id, view = _run(service, name)
    found = _with_code(_compile_errors(view), PARAMETER)
    assert [error["message"] for error in found] == [_parameter_message(DECLARATION, parameter)]
    assert found[0].get("blocking") is False, found
    assert found[0].get("clears_at") == "domain", found
    assert _with_code(_errors(view), PARAMETER) == [], _errors(view)
    stage = service.get_elicitation(session_id)["current_stage"]
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"][stage]["status"] == "approved"


@pytest.mark.parametrize("kind", ["a-context-no-policy", "b-input-undeclared", "c-no-root"])
def test_domain_refuses_an_undeclared_parameter_with_the_form(
    service: GenesisService,  # noqa: F811
    kind: str,
) -> None:
    """Criterion 8: the domain preview refuses it, and the refusal carries the form."""
    openness, refusing, _, _ = DOMAIN_REFUSED[kind]
    session_id = _agent_through(service, "domain", openness())
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, refusing())

    refused = _with_code(_errors(view), PARAMETER)
    assert len(refused) == 1, _errors(view)
    message = refused[0]["message"]
    assert message.startswith(f"declaration '{DECLARATION}' names parameter '"), message
    assert message.endswith("which the package does not declare" + PARAMETER_FORM), message
    marked = [e for e in _with_code(_compile_errors(view), PARAMETER) if e["message"] == message]
    assert len(marked) == 1 and marked[0].get("blocking") is True, _compile_errors(view)
    refusal = _refused(service, session_id)
    assert refusal.startswith(INVALID), refusal
    assert message in refusal, refusal
    _assert_not_approved(service, session_id, "domain", version, content_hash)
    assert AgentScriptedProvider.calls == []


OPENNESS_FAULTS: dict[str, tuple[dict[str, Any], str, tuple[str, ...]]] = {
    "evidence-integer": ({"evidence_refs": [1]}, "evidence_refs", EVIDENCE_FORM),
    "evidence-object": ({"evidence_refs": [{"target": "x"}]}, "evidence_refs", EVIDENCE_FORM),
    "evidence-string": ({"evidence_refs": "turn-1"}, "evidence_refs", EVIDENCE_FORM),
    "reads-not-a-mapping": ({"reads": ["x"]}, "reads", READ_KEYS),
    "reads-entry-not-a-list": ({"reads": {"states": "x"}}, "reads", READ_KEYS),
    "writes-not-a-mapping": ({"writes": "x"}, "writes", WRITE_KEYS),
    "writes-entry-not-strings": ({"writes": {"artifacts": [1]}}, "writes", WRITE_KEYS),
}


@pytest.mark.parametrize("fault", list(OPENNESS_FAULTS))
def test_openness_refuses_a_malformed_field_with_the_form(
    service: GenesisService,  # noqa: F811
    fault: str,
) -> None:
    """Criterion 8: a malformed ``evidence_refs``, ``reads`` or ``writes`` is refused
    at the openness preview, blocking, and its refusal states the form."""
    fields, field, words = OPENNESS_FAULTS[fault]
    session_id = _agent_through(service, "openness", [])
    version, content_hash = _version(service), _hash(service)
    view = _propose(service, session_id, _openness(_entry(**fields)))

    refused = [e for e in _with_code(_errors(view), SHAPE) if f"/{field}" in str(e.get("path"))]
    assert len(refused) == 1, _errors(view)
    message = refused[0]["message"]
    for word in words:
        assert word in message, (word, message)
    marked = [e for e in _with_code(_compile_errors(view), SHAPE) if e["message"] == message]
    assert len(marked) == 1 and marked[0].get("blocking") is True, _compile_errors(view)
    if field == "evidence_refs":
        unstated = [
            e for e in _with_code(_errors(view), UNSTATED) if "evidence_refs" in e["message"]
        ]
        assert len(unstated) == 1, _errors(view)
        assert OLD_UNSTATED not in unstated[0]["message"], unstated
        _assert_states_evidence_form(unstated[0]["message"])
    refusal = _refused(service, session_id)
    assert refusal.startswith(INVALID), refusal
    assert message in refusal, refusal
    _assert_not_approved(service, session_id, "openness", version, content_hash)
    assert AgentScriptedProvider.calls == []


CHANGED_SCENARIOS = [
    "openness-parameter-context",
    "openness-parameter-inputs",
    "theory-parameter-context",
    "theory-parameter-inputs",
    "domain-faults-still-present",
]


@pytest.mark.parametrize("name", CHANGED_SCENARIOS)
def test_the_changed_scenarios_match_the_updated_base(
    service: GenesisService,  # noqa: F811
    name: str,
) -> None:
    """Criterion 8: the five scenarios whose parameter message gained the form match
    ``base.json`` in every field, and each of their parameter messages is the new one."""
    session_id, view = _run(service, name)
    validation = _validation(view)
    base = _base()["scenarios"][name]
    fields = ("code", "path", "source_file", "message")
    snapshot = {
        "errors": list(validation.get("errors") or []),
        "warnings": list(validation.get("warnings") or []),
        "compile_errors": [
            {key: error.get(key) for key in fields} for error in _compile_errors(view)
        ],
        "compile_warnings": list(validation.get("compile_warnings") or []),
        "approval": _approval(service, session_id),
    }
    assert snapshot["errors"] == base["errors"]
    assert snapshot["warnings"] == base["warnings"]
    assert snapshot["compile_errors"] == base["compile_errors"]
    deferred = {
        tuple(error.get(key) for key in fields)
        for error in _compile_errors(view)
        if error.get("blocking") is False
    }
    expected_warnings = [
        warning
        for warning in base["compile_warnings"]
        if tuple(warning.get(key) for key in fields) not in deferred
    ]
    assert snapshot["compile_warnings"] == expected_warnings
    assert snapshot["approval"] == base["approval"]
    parameter_messages = [
        error["message"]
        for error in snapshot["errors"] + snapshot["compile_errors"]
        if error["code"] == PARAMETER
    ]
    assert parameter_messages, snapshot
    for message in parameter_messages:
        assert message.endswith(PARAMETER_FORM), message


# === Criterion 9: the clickbait build hash ====================================================


def test_the_clickbait_build_hash_is_unchanged(service: GenesisService) -> None:  # noqa: F811
    """Criterion 9."""
    assert _build_hash(service) == _base()["clickbait_build_hash"]


# === Criterion 10: README Part 1 documents code/declarations.yaml =============================

_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def _declarations_section(text: str) -> str:
    """The README Part 1 section whose heading names ``code/declarations.yaml``,
    up to the next heading of the same or a higher level; fenced code is skipped
    when looking for headings."""
    part = text[text.index("# Part 1") : text.index("# Part 2")]
    lines = part.splitlines()
    fenced = False
    start: int | None = None
    level = 0
    for number, line in enumerate(lines):
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        heading = _HEADING.match(line)
        if heading is None:
            continue
        depth = len(heading.group(1))
        if start is None:
            if "declarations.yaml" in heading.group(2):
                start, level = number, depth
        elif depth <= level:
            return "\n".join(lines[start:number])
    assert start is not None, "README Part 1 has no heading naming code/declarations.yaml"
    return "\n".join(lines[start:])


def test_the_readme_documents_every_declaration_key() -> None:
    """Criterion 10: every key the compiler reads is in the section, backquoted."""
    from genesis.compiler import (
        _DECLARATION_ENTRY_KEYS,
        _DECLARATION_READ_KEYS,
        _DECLARATION_TOP_LEVEL_KEYS,
        _DECLARATION_WRITE_KEYS,
    )

    section = _declarations_section(README.read_text(encoding="utf-8"))
    keys = (
        _DECLARATION_TOP_LEVEL_KEYS
        | _DECLARATION_ENTRY_KEYS
        | _DECLARATION_READ_KEYS
        | _DECLARATION_WRITE_KEYS
    )
    missing = sorted(key for key in keys if f"`{key}`" not in section)
    assert missing == [], missing


def test_the_readme_section_states_the_form_and_the_requirements() -> None:
    """Criterion 10: the schema version, the parameter pairs and what a name may be,
    and which fields a bound declaration and an elicitation package require."""
    section = _declarations_section(README.read_text(encoding="utf-8"))
    lowered = section.lower()
    assert '"1.0"' in section
    assert "{name, type}" in section
    for root in ("condition.", "context.data.", "inputs."):
        assert root in section, root
    assert "required" in lowered or "requires" in lowered
    assert "bound" in lowered
    assert "elicitation" in lowered


# === Criterion 11: the architecture page =====================================================


def test_the_architecture_page_says_these_refusals_state_the_accepted_form() -> None:
    """Criterion 11: the "Study-code references" paragraph."""
    text = read_private(ARCHITECTURE)
    paragraphs = [p for p in text.split("\n\n") if p.startswith("**Study-code references.**")]
    assert len(paragraphs) == 1
    flat = re.sub(r"\s+", " ", paragraphs[0])
    sentences = [s.lower() for s in re.split(r"(?<=[.;])\s+(?=[A-Z*`(])", flat)]
    stating = [s for s in sentences if "accept" in s and "form" in s]
    assert stating, "the paragraph does not say these refusals state the accepted form"
    assert any(
        any(word in s for word in ("evidence_refs", "parameter", "reads", "writes"))
        for s in stating
    ), stating
