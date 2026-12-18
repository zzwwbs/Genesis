"""The 2.0 openness drafting text states the model-call state-effect grammar.

Issue #249 (findings V and T of the 2026-12-05 guided recheck). The openness
draft incremented an ``object`` state from a whole output record, and wrote
"retry up to 2 times" as ``max_attempts: 2``. Issue #247 made compile refuse
the first; the template never told the assistant the rule, nor what
``max_attempts`` counts.

As in slice #219 (``tests/test_drafting_prompts_state_the_grammar.py``), each
list the code reads sits on one marker line of the template, and each is
compared as a set with the constant in ``src/genesis/information_timing.py``,
so the text cannot drift from the check. The marker and request readers are
that module's, loaded as a sibling.
"""

from __future__ import annotations

import importlib.util
import shutil
import typing
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / "workflows" / "three-layer-study"
OPENNESS_TEMPLATE = WORKFLOW / "templates" / "openness.yaml"
OPENNESS_STAGE = WORKFLOW / "stages" / "10-openness.yaml"
OPENNESS_1_0 = WORKFLOW / "versions" / "1.0" / "templates" / "openness.yaml"
README = REPO / "README.md"
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
CODE = "STATE_EFFECT_INVALID"


def _load_test_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_effect_grammar_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRAMMAR = _load_test_module("test_drafting_prompts_state_the_grammar")
NOTHING_READS = GRAMMAR.NOTHING_READS
_stripped = GRAMMAR._stripped
_marker_line = GRAMMAR._marker_line
_stated = GRAMMAR._stated
_one_commented_line = GRAMMAR._one_commented_line
_request_carries = GRAMMAR._request_carries
_requests = GRAMMAR._requests
_normalise = GRAMMAR._normalise
service = GRAMMAR.service  # the fixture: a GenesisService with a scripted profile

# The op value-type markers of criterion 1, by the op of MODEL_EFFECT_VALUE_TYPES.
VALUE_TYPE_MARKER = "{op} needs value_type:"
KEYED_APPEND_MARKER = "append with key: actor needs value_type:"
NUMERIC_MARKER = "increment from needs schema type:"
KEY_MARKER = "key values:"
OPS_MARKER = "ops:"

DOTTED_FROM_PHRASE = "from is a dotted path into the output: <artifact>.<field>"
MAX_ATTEMPTS_PHRASE = (
    "max_attempts counts the first attempt: retry up to n times is max_attempts: n+1"
)
CANNOT_EXPRESS_PHRASE = (
    "when a stated effect cannot be expressed in this grammar, say so; "
    "do not draft an effect that cannot apply"
)
STAGE_PHRASES = (
    "from is a dotted path into the output",
    "say so instead of drafting an effect that cannot apply",
)


def _template() -> str:
    return OPENNESS_TEMPLATE.read_text()


def _value_type_markers() -> list[str]:
    from genesis.information_timing import MODEL_EFFECT_VALUE_TYPES

    return [VALUE_TYPE_MARKER.format(op=op) for op in sorted(MODEL_EFFECT_VALUE_TYPES)]


def _all_markers() -> list[str]:
    return [*_value_type_markers(), KEYED_APPEND_MARKER, NUMERIC_MARKER, KEY_MARKER, OPS_MARKER]


def _phrase_line(text: str, phrase: str) -> str:
    return _one_commented_line(text, lambda line: phrase in line)


def _commented_lines(text: str) -> list[str]:
    return [_stripped(line) for line in text.splitlines() if line.strip().startswith("#")]


def _phrase_and_next(text: str, phrase: str) -> str:
    """The commented line holding ``phrase`` and the commented line after it."""
    _phrase_line(text, phrase)
    lines = _commented_lines(text)
    index = next(i for i, line in enumerate(lines) if phrase in line)
    return " ".join(lines[index : index + 2])


def _compile_issues(package: Path, output: Path) -> list[Any]:
    try:
        StudyCompiler(package).compile(output)
    except ValidationIssue as refused:
        return list(refused.issues)
    return []


# --- criterion 1: the op value types --------------------------------------------------


@pytest.mark.parametrize("op", ["increment", "put", "append", "add-relation", "remove-relation"])
def test_template_states_the_value_types_each_op_needs(op: str) -> None:
    from genesis.information_timing import MODEL_EFFECT_VALUE_TYPES

    stated = _stated(_template(), VALUE_TYPE_MARKER.format(op=op))
    assert stated == set(MODEL_EFFECT_VALUE_TYPES[op])


def test_every_op_the_value_type_check_restricts_has_a_marker_line() -> None:
    from genesis.information_timing import MODEL_EFFECT_VALUE_TYPES

    template = _template()
    for op, types in MODEL_EFFECT_VALUE_TYPES.items():
        marker = VALUE_TYPE_MARKER.format(op=op)
        assert _stated(template, marker) == set(types), marker


def test_template_states_the_value_types_a_keyed_append_needs() -> None:
    from genesis.information_timing import KEYED_APPEND_VALUE_TYPES

    assert _stated(_template(), KEYED_APPEND_MARKER) == set(KEYED_APPEND_VALUE_TYPES)


# --- criterion 2: the numeric from source ---------------------------------------------


def test_template_states_the_schema_types_an_increment_reads_from() -> None:
    from genesis.information_timing import NUMERIC_VALUE_TYPES

    assert _stated(_template(), NUMERIC_MARKER) == set(NUMERIC_VALUE_TYPES)


# --- criterion 3: the only key is actor ------------------------------------------------


def test_template_states_actor_as_the_only_key() -> None:
    assert _stated(_template(), KEY_MARKER) == {"actor"}


@pytest.mark.parametrize("op", ["put", "append"])
def test_a_model_call_effect_keyed_by_anything_but_actor_is_refused(
    tmp_path: Path, op: str
) -> None:
    """A pin of existing behaviour: compile refuses a key other than ``actor``."""
    package = tmp_path / "pkg"
    shutil.copytree(MINI, package)
    domain_path = package / "domain.yaml"
    domain = yaml.safe_load(domain_path.read_text())
    domain["states"].append({"id": "tally", "value_type": "object", "initial": {}})
    domain_path.write_text(yaml.safe_dump(domain, sort_keys=False))
    openness_path = package / "openness.yaml"
    openness = yaml.safe_load(openness_path.read_text())
    for process in openness["processes"]:
        if process["id"] == "interpret-article":
            process["state_effects"] = [
                {"field": "tally", "op": op, "from": "user-action", "key": "article_id"}
            ]
    openness_path.write_text(yaml.safe_dump(openness, sort_keys=False))

    issues = _compile_issues(package, tmp_path / "build")
    messages = [issue.message for issue in issues if issue.code == CODE]
    assert any("only 'actor' is supported" in message for message in messages), [
        (issue.code, issue.message) for issue in issues
    ]


# --- criterion 4: the ops, stated once ------------------------------------------------


def test_template_states_the_model_call_ops() -> None:
    from genesis.information_timing import MODEL_EFFECT_OPS

    assert _stated(_template(), OPS_MARKER) == set(MODEL_EFFECT_OPS)


def test_the_free_text_op_list_is_gone() -> None:
    lines = _commented_lines(_template())
    old = [line for line in lines if "op: set|" in line.replace(" ", "").replace(":", ": ")]
    assert old == [], f"the free-text op list is still stated: {old}"


# --- criterion 5: from is a dotted path into the first output -------------------------


def test_template_says_from_is_a_dotted_path_into_the_first_declared_output() -> None:
    nearby = _phrase_and_next(_template(), DOTTED_FROM_PHRASE)
    assert "first declared output" in nearby, nearby


# --- criterion 6: the template's dotted-from example compiles -------------------------


def _example_effect() -> dict[str, Any]:
    line = _one_commented_line(
        _template(),
        lambda text: text.startswith("- {field:") and "op: increment" in text,
    )
    entries = yaml.safe_load(line)
    assert isinstance(entries, list) and len(entries) == 1, entries
    effect = entries[0]
    assert isinstance(effect, dict), effect
    assert effect.get("op") == "increment", effect
    assert "." in str(effect.get("from", "")), f"the example's from is not dotted: {effect}"
    return effect


def _example_package(root: Path, effect: dict[str, Any], value_type: str) -> Path:
    """A minimal package whose generative process's first output is the from's head."""
    head, _, tail = str(effect["from"]).partition(".")
    field = str(effect["field"])

    schema: dict[str, Any] = {"type": "integer"}
    for segment in reversed(tail.split(".")):
        schema = {"type": "object", "properties": {segment: schema}}

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        NOTHING_READS._with_generative(spec)
        process = spec["openness"]["processes"][-1]
        process["outputs"] = [{"artifact_type": head, "schema_ref": head}]
        process["state_effects"] = [dict(effect)]
        spec["domain"]["artifacts"].append({"id": head})
        initial: Any = 0 if value_type == "integer" else {}
        spec["domain"]["states"].append({"id": field, "value_type": value_type, "initial": initial})

    root.mkdir(parents=True, exist_ok=True)
    return typing.cast(
        Path,
        NOTHING_READS._package(
            root,
            mutate,
            {
                "prompts/write-post.txt": "Write from {context}",
                f"schemas/{head}.yaml": yaml.safe_dump(schema, sort_keys=False),
            },
        ),
    )


def test_template_example_effect_compiles_on_an_integer_state(tmp_path: Path) -> None:
    package = _example_package(tmp_path / "integer", _example_effect(), "integer")
    issues = _compile_issues(package, tmp_path / "build")
    assert issues == [], [(issue.code, issue.message) for issue in issues]


def test_template_example_effect_is_refused_on_an_object_state(tmp_path: Path) -> None:
    package = _example_package(tmp_path / "object", _example_effect(), "object")
    issues = _compile_issues(package, tmp_path / "build")
    assert CODE in {issue.code for issue in issues}, [
        (issue.code, issue.message) for issue in issues
    ]


# --- criterion 7: max_attempts counts the first attempt -------------------------------


def test_template_says_max_attempts_counts_the_first_attempt() -> None:
    _phrase_line(_template(), MAX_ATTEMPTS_PHRASE)


def test_max_attempts_three_is_one_attempt_and_two_retries() -> None:
    """A pin of existing behaviour: the runtime counts the first attempt."""
    from genesis.runtime import (
        ContextEngine,
        ExecutorRegistry,
        ProcessResult,
        RunController,
        Scheduler,
    )

    class AlwaysFails:
        def execute(self, invocation: Any) -> Any:
            return ProcessResult(status="failed", metadata={"code": "invalid_output"})

    controller = RunController(
        Scheduler([{"id": "p", "context_policy": "private", "retry_policy": {"max_attempts": 3}}]),
        ExecutorRegistry({"p": AlwaysFails()}),
        ContextEngine({"private": {"allow": []}}),
    )
    with pytest.raises(RuntimeError):
        controller.run("run-1")
    assert [failure["attempt"] for failure in controller.failures] == [1, 2, 3]


# --- criterion 8: say when a stated effect cannot be expressed ------------------------


def test_template_says_to_say_so_when_an_effect_cannot_be_expressed() -> None:
    nearby = _phrase_and_next(_template(), CANNOT_EXPRESS_PHRASE)
    assert "increment" in nearby, nearby
    assert "actor" in nearby, nearby


# --- criterion 9: the stage instructions ----------------------------------------------


@pytest.mark.parametrize("phrase", STAGE_PHRASES, ids=["dotted-from", "say-so"])
def test_stage_instructions_carry_the_effect_instructions(phrase: str) -> None:
    stage = yaml.safe_load(OPENNESS_STAGE.read_text())
    assert _normalise(phrase) in _normalise(str(stage["instructions"]))


# --- criterion 10: both openness requests carry the text ------------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_openness_requests_carry_the_effect_grammar(service: GenesisService, kind: str) -> None:
    template = _template()
    request = _requests(service, "openness")[kind]
    lines = [_marker_line(template, marker) for marker in _all_markers()]
    lines += [
        _phrase_line(template, phrase)
        for phrase in (DOTTED_FROM_PHRASE, MAX_ATTEMPTS_PHRASE, CANNOT_EXPRESS_PHRASE)
    ]
    for line in lines:
        assert _request_carries(request, line), f"openness {kind} request lacks {line!r}"
    for phrase in STAGE_PHRASES:
        assert _normalise(phrase) in _normalise(request), f"{kind} request lacks {phrase!r}"


# --- criteria 11 and 12: what stays unchanged -----------------------------------------


def test_the_1_0_openness_template_states_none_of_the_new_text() -> None:
    text = OPENNESS_1_0.read_text()
    for needle in [
        *_all_markers(),
        DOTTED_FROM_PHRASE,
        MAX_ATTEMPTS_PHRASE,
        CANNOT_EXPRESS_PHRASE,
    ]:
        assert needle not in text, needle


def test_the_template_parses_to_the_same_mapping() -> None:
    assert yaml.safe_load(_template()) == {
        "schema_version": "1.0",
        "study_id": "{{study_id}}",
        "processes": [],
    }


# --- criterion 14: the README says what max_attempts counts --------------------------


def test_readme_retry_policy_line_says_max_attempts_counts_the_first_attempt() -> None:
    lines = [
        line for line in README.read_text().splitlines() if line.startswith("- `retry_policy`")
    ]
    assert len(lines) == 1, lines
    assert "counts the first attempt" in lines[0], lines[0]
