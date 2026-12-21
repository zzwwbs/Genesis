"""The openness text states an operation's shape, and the agent text states evidence_refs.

Issue #449, slice ``openness-text-states-operation-shape`` (finding BK of the
2026-12-19 live recheck, and BH's note on ``evidence_refs``). The 2.0 openness
stage text, which both guided openness requests carry, says that an
operation's ``writes`` is a list of ``{output: <artifact_type>}`` and
``{state, op, key}`` entries, that the part of a mixed rule an operation
carries may be drafted as its own ``mode: operations`` process, and that a
process needing code is ``computational`` or ``stochastic`` and is not marked
``supplied_at_run_time``. The message an agent session gets for a process not
bound to declared package code says each bound declaration states
``evidence_refs``. No refusal changes.

Entry points, as the Issue names them: the ``instructions`` of
``workflows/three-layer-study/stages/10-openness.yaml`` read whole and
flattened by ``_flat``, as ``tests/test_guided_operations_offered.py`` reads
them; the two openness requests ``_requests`` of
``tests/test_drafting_prompts_state_the_grammar.py`` builds; guided sessions
driven by the scripted helpers of ``tests/test_guided_scope_stated.py``; the
agent session helpers of ``tests/test_agent_declared_code_session_completed.py``
and ``genesis.elicitation._AGENT_NEEDS_STUDY_CODE_REMEDY``; ``StudyCompiler``;
and ``README.md``. No provider call is made.

A sentence is found by the words it must hold, not by its wording, which is
the Developer's. Sentences are split as
``test_the_2_0_openness_text_states_the_reads_condition_line_once`` splits.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"


def _load_test_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_operation_shape_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OPS = _load_test_module("test_guided_operations_offered")
DECLARED = _load_test_module("test_agent_declared_code_session_completed")
SCOPE = OPS.SCOPE
GRAMMAR = OPS.GRAMMAR

# The fixtures, each under its own name: the request builder's service, the
# scripted guided service and the offline agent service.
service = GRAMMAR.service
guided_service = OPS.guided_service
agent_service = DECLARED.service

_flat = OPS._flat
_instructions = OPS._instructions
_plain = OPS._plain
_sentences = OPS._sentences
_word = OPS._word

GUIDED = "GUIDED_NEEDS_STUDY_CODE"
OUTPUT_FORM = "{output: <artifact_type>}"
STATE_FORM = "{state, op, key}"
MARKER = "supplied_at_run_time"
REMAINDER_WORDS = ("remainder", "remaining", "the rest")
NEGATIONS = ("not", "never")


def _text() -> str:
    return _plain(_instructions())


def _lower(text: str) -> str:
    return text.lower()


def _negated(sentence: str) -> bool:
    lowered = _lower(sentence)
    return any(_word(word, lowered) for word in NEGATIONS) or "do not" in lowered


# --- the sentences each criterion requires --------------------------------------------


def _writes_list_sentence(text: str) -> str:
    """Criterion 1: one sentence says writes is a list and gives both entry forms."""
    found = [
        sentence
        for sentence in _sentences(text)
        if _word("writes", sentence)
        and _word("list", sentence)
        and OUTPUT_FORM in sentence
        and STATE_FORM in sentence
    ]
    assert found, "no sentence says writes is a list holding both entry forms"
    return found[0]


def _split_rule_window(text: str) -> str:
    """Criterion 3: the sentence offering the split, with the sentence after it."""
    sentences = _sentences(text)
    for index, sentence in enumerate(sentences):
        lowered = _lower(sentence)
        if "mode: operations" not in sentence:
            continue
        if not any(word in lowered for word in REMAINDER_WORDS):
            continue
        return " ".join(sentences[index : index + 2])
    raise AssertionError(
        "no sentence offers the operation-shaped part of a rule as its own "
        "mode: operations process beside a remainder"
    )


def _reads_condition_sentence(text: str) -> str:
    found = [sentence for sentence in _sentences(text) if "parameters.reads_condition" in sentence]
    assert len(found) == 1, found
    return found[0]


def _marker_sentences(text: str) -> list[str]:
    return [sentence for sentence in _sentences(text) if MARKER in sentence]


def _marker_window(text: str) -> str:
    """Criterion 5: the sentence saying not to mark a code process, and the one after."""
    sentences = _sentences(text)
    for index, sentence in enumerate(sentences):
        if (
            MARKER in sentence
            and _negated(sentence)
            and _word("computational", sentence)
            and _word("stochastic", sentence)
        ):
            return " ".join(sentences[index : index + 2])
    raise AssertionError(
        "no sentence says a process needing code is computational or stochastic "
        "and is not marked supplied_at_run_time"
    )


# --- criterion 1: writes is a list of two entry forms ---------------------------------


def test_the_text_states_writes_is_a_list_of_both_entry_forms() -> None:
    sentence = _writes_list_sentence(_text())
    assert _word("writes", sentence) and _word("list", sentence), sentence


def test_no_sentence_describes_writes_as_naming_a_single_destination() -> None:
    for sentence in _sentences(_text()):
        if not _word("writes", sentence):
            continue
        lowered = _lower(sentence)
        for phrase in ("exactly one destination", "a single destination", "one destination"):
            assert phrase not in lowered, sentence


def _write_compile_package(root: Path, writes: Any) -> Path:
    """The existing operations fixture, with the last operation's writes replaced."""
    source = OPS._declared_package(root)
    openness = source / "openness.yaml"
    document = yaml.safe_load(openness.read_text())
    whole_run = document["processes"][0]
    assert whole_run["id"] == "leaderboard"
    whole_run["executor"]["parameters"]["operations"][-1]["writes"] = writes
    openness.write_text(yaml.safe_dump(document, sort_keys=False))
    return source


def _compile_issues(source: Path, output: Path) -> list[tuple[str, str, str]]:
    from genesis.compiler import StudyCompiler, ValidationIssue

    try:
        StudyCompiler(source).compile(output)
    except ValidationIssue as refused:
        return [(str(i.code), str(i.json_pointer), str(i.message)) for i in refused.issues]
    return []


def test_compile_still_refuses_writes_given_as_a_mapping(tmp_path: Path) -> None:
    """Pin: a mapping is refused as it is today."""
    source = _write_compile_package(tmp_path, {"output": OPS.ARTIFACT})
    issues = _compile_issues(source, tmp_path / "build")
    refused = [
        issue
        for issue in issues
        if issue[0] == "OPERATION_PARAMETERS_INVALID"
        and issue[2] == "operation writes must be a list"
    ]
    assert refused, issues
    assert refused[0][1].endswith("writes"), refused


# --- criterion 2: both forms inside one list in an example ----------------------------

_LIST_EXAMPLE = re.compile(
    r"writes:\s*\[\s*(\{[^{}\]]*\})\s*,\s*(\{[^{}\]]*\})\s*\]",
)


def test_the_text_shows_both_forms_inside_one_writes_list() -> None:
    text = _text()
    examples = _LIST_EXAMPLE.findall(text)
    assert examples, "no writes: [{...}, {...}] example in the text"
    shown = []
    for first, second in examples:
        entries = (first, second)
        if any(re.match(r"\{\s*output\s*:", e) for e in entries) and any(
            re.match(r"\{\s*state\s*:", e) and re.search(r"\bop\s*:", e) for e in entries
        ):
            shown.append((first, second))
    assert shown, examples


def test_compile_accepts_a_writes_list_holding_both_forms(tmp_path: Path) -> None:
    """Pin: the shape of the example compiles when its output and state are declared."""
    from genesis.compiler import StudyCompiler, _validate_operations_processes

    writes = [{"output": OPS.ARTIFACT}, {"state": "leaders", "op": "set"}]
    source = _write_compile_package(tmp_path, writes)
    assert _validate_operations_processes(StudyCompiler(source)._load()) == []
    issues = _compile_issues(source, tmp_path / "build")
    assert [i for i in issues if i[0].startswith("OPERATION_")] == [], issues


# --- criterion 3: a mixed rule may be split -------------------------------------------


def test_the_text_offers_splitting_a_mixed_rule() -> None:
    window = _split_rule_window(_text())
    lowered = _lower(window)
    assert any(_word(op, window) for op in ("route", "aggregate", "rank")), window
    assert "mode: operations" in window, window
    # What the operations process writes, the remaining process reads.
    assert _word("output", lowered) or _word("outputs", lowered), window
    assert _word("state", lowered), window
    assert _word("reads", lowered) or _word("read", lowered), window
    # Only the remainder is stated as needing code.
    assert _word("only", lowered), window
    assert "code" in lowered, window


# --- criterion 4: a split rule's guided preview refuses only the remainder (pin) ------

AGGREGATE_PART: dict[str, Any] = {
    "id": "tally-votes",
    "executor": {
        "mode": "operations",
        "parameters": {
            "operations": [
                {
                    "id": "tallies",
                    "op": "aggregate",
                    "from": "state.votes",
                    "group_by": "candidate",
                    "aggregates": [{"name": "votes", "op": "count"}],
                    "writes": [
                        {"output": OPS.ARTIFACT},
                        {"state": "tallies", "op": "set"},
                    ],
                }
            ]
        },
    },
    "context_policy": "public",
    "outputs": [dict(SCOPE.OUTPUT)],
    "state_effects": [{"field": "tallies", "op": "set"}],
}


def _remainder() -> dict[str, Any]:
    process = SCOPE._process("settle-market", SCOPE.STOCHASTIC, outputs=True)
    process["inputs"] = [OPS.ARTIFACT]
    return process


@pytest.mark.parametrize("op", ["aggregate", "rank"])
def test_a_split_rule_preview_refuses_only_the_code_remainder(
    guided_service: GenesisService, op: str
) -> None:
    if op == "aggregate":
        part = copy.deepcopy(AGGREGATE_PART)
    else:
        part = OPS._operations_process("tally-votes")
    sid = SCOPE._at_openness_with_draft(guided_service)
    SCOPE._set_processes(guided_service, sid, [part, _remainder()])
    guided = SCOPE._guided(SCOPE._preview_errors(guided_service, sid))
    assert len(guided) == 1, guided
    assert "settle-market" in guided[0]["message"], guided
    assert "tally-votes" not in guided[0]["message"], guided
    assert "tally-votes" not in str(guided[0].get("path", "")), guided


# --- criterion 5: code is computational or stochastic, and never marked ---------------


def test_the_reads_condition_sentence_names_the_code_modes_without_the_marker() -> None:
    sentence = _reads_condition_sentence(_text())
    for word in ("computational", "stochastic"):
        assert _word(word, sentence), (word, sentence)
    assert "condition.factors." in sentence, sentence
    assert MARKER not in sentence, sentence


def test_the_text_says_a_code_process_is_not_marked_and_why() -> None:
    window = _marker_window(_text())
    lowered = _lower(window)
    # The reason: the marker is refused on those modes, and a session supplies
    # no executor at run time.
    assert "refuse" in lowered, window
    assert "run time" in lowered, window


def test_the_marker_appears_only_where_the_text_says_not_to_use_it() -> None:
    sentences = _marker_sentences(_text())
    assert sentences, "the text never names supplied_at_run_time"
    for sentence in sentences:
        assert _negated(sentence), sentence


# --- criterion 6: a marked stochastic process is refused as today (pins) --------------

DISTRIBUTE = "distribute-feed"
STOCHASTIC_GUIDED_MESSAGE = (
    "process 'distribute-feed' cannot be built by the guided path: its stochastic "
    "executor names a function in study code (parameters.function); the guided path "
    "cannot build it without study code. Build this study through the agent path "
    "(Part 1 of the README), where the study code can be written and bound."
)
MARKER_MODE_MESSAGE = (
    "process 'distribute-feed' marks its executor supplied_at_run_time: true, but its "
    "mode is 'stochastic'; the marker is accepted only on mode 'deterministic', where "
    "it says the run supplies the callable through an executor override"
)
SCHEMA_MESSAGE = "unknown output schema 'creator-strategy-schema'"

# The preview of each draft on 81117a9, as (code, path, message).
BASE_ERRORS = {
    True: [
        (
            "EXECUTOR_MARKER_MODE",
            "/openness/processes/distribute-feed/executor/supplied_at_run_time",
            MARKER_MODE_MESSAGE,
        ),
        (GUIDED, "/openness/processes/distribute-feed/executor", STOCHASTIC_GUIDED_MESSAGE),
    ],
    False: [
        (GUIDED, "/openness/processes/distribute-feed/executor", STOCHASTIC_GUIDED_MESSAGE),
    ],
}
BASE_COMPILE_ERRORS = {
    True: [
        ("REF_SCHEMA", "openness.processes.distribute-feed.outputs", SCHEMA_MESSAGE),
        (
            "EXECUTOR_MARKER_MODE",
            "openness.processes.distribute-feed.executor.supplied_at_run_time",
            MARKER_MODE_MESSAGE,
        ),
    ],
    False: [
        ("REF_SCHEMA", "openness.processes.distribute-feed.outputs", SCHEMA_MESSAGE),
    ],
}


def _triples(entries: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    return [(e["code"], e["path"], e["message"]) for e in entries]


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "unmarked"])
def test_a_stochastic_process_is_refused_as_on_the_base(
    guided_service: GenesisService, marked: bool
) -> None:
    executor = copy.deepcopy(SCOPE.STOCHASTIC)
    if marked:
        executor[MARKER] = True
    sid = SCOPE._at_openness_with_draft(guided_service)
    SCOPE._set_processes(guided_service, sid, [SCOPE._process(DISTRIBUTE, executor, outputs=True)])
    validation = guided_service.preview_elicitation_stage(sid)["pending_preview"]["validation"]
    assert [e["code"] for e in SCOPE._guided(validation["errors"])] == [GUIDED]
    assert _triples(validation["errors"]) == BASE_ERRORS[marked]
    assert _triples(validation["compile_errors"]) == BASE_COMPILE_ERRORS[marked]


# --- criterion 7: both openness requests carry the sentences --------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_both_openness_requests_carry_the_new_sentences(service: GenesisService, kind: str) -> None:
    request = _plain(_flat(GRAMMAR._requests(service, "openness")[kind]))
    text = _text()
    carried = {
        "writes list (1)": _writes_list_sentence(text),
        "split rule (3)": _split_rule_window(text),
        "reads_condition (5)": _reads_condition_sentence(text),
        "no marker (5)": _marker_window(text),
    }
    for label, sentence in carried.items():
        assert sentence in request, (label, sentence)


# --- criterion 8: the agent message states evidence_refs ------------------------------


def _remedy() -> str:
    from genesis.elicitation import _AGENT_NEEDS_STUDY_CODE_REMEDY

    return str(_AGENT_NEEDS_STUDY_CODE_REMEDY)


def test_the_agent_remedy_states_what_a_bound_declaration_states() -> None:
    remedy = _remedy()
    lowered = remedy.lower()
    for word in ("assumption", "rationale", "evidence_refs"):
        assert word in remedy, (word, remedy)
    assert "turn" in lowered, remedy  # citing the recorded turns
    assert "recorded" in lowered, remedy
    assert "DECLARATION_UNSTATED" in remedy, remedy
    assert "preview" in lowered, remedy
    assert "openness" in lowered, remedy
    # The remedy keeps its subject: what binds a code process in an agent session.
    assert "package:<module>:<function>" in remedy, remedy
    assert "code/declarations.yaml" in remedy, remedy


def test_an_agent_session_refusal_carries_evidence_refs(
    agent_service: GenesisService,
) -> None:
    session_id = DECLARED._agent_at_openness(agent_service)
    view = DECLARED._propose(agent_service, session_id, [DECLARED.BIND, DECLARED.ADD_RULES])
    errors = DECLARED._guided_errors(view["pending_preview"])
    assert [error["code"] for error in errors] == [GUIDED], errors
    assert [error["path"] for error in errors] == ["/openness/processes/proc-score/executor"]
    message = errors[0]["message"]
    assert message == (
        "process 'proc-score' is not bound to declared package code: "
        f"{DECLARED.COMPUTATIONAL_REASON}. {_remedy()}"
    )
    assert "evidence_refs" in message, message


# --- criterion 9: the guided message is unchanged (pin) -------------------------------


def test_the_guided_message_is_unchanged(guided_service: GenesisService) -> None:
    sid = SCOPE._at_openness_with_draft(guided_service)
    SCOPE._set_processes(
        guided_service, sid, [SCOPE._process("compose-message", SCOPE.COMPUTATIONAL)]
    )
    guided = SCOPE._guided(SCOPE._preview_errors(guided_service, sid))
    assert [error["message"] for error in guided] == [
        DECLARED._today("compose-message", DECLARED.COMPUTATIONAL_REASON)
    ]
    assert "evidence_refs" not in guided[0]["message"]


# --- criterion 11: the README ---------------------------------------------------------


def _readme() -> str:
    return README.read_text()


def _agent_mode_section() -> str:
    text = _readme()
    start = text.index("### Authoring through an elicitation session in agent mode")
    end = text.index("\n## ", start)
    return _flat(text[start:end])


def _guided_openness_paragraphs() -> str:
    """The executor paragraph naming the 2.0 stage text, and the Part 2 walkthrough's."""
    text = _readme()
    executor = [
        _flat(line)
        for line in text.splitlines()
        if "openness stage text" in line and "10-openness.yaml" in line
    ]
    assert len(executor) == 1, executor
    part_two = text.split("# Part 2", 1)[1]
    stage_two = part_two.split("## 2. Specification", 1)[1].split("\n## ", 1)[0]
    return _plain(executor[0] + " " + _flat(stage_two))


def test_the_readme_agent_section_states_evidence_refs() -> None:
    section = _plain(_agent_mode_section())
    lowered = section.lower()
    for word in ("assumption", "rationale", "evidence_refs"):
        assert word in section, word
    assert "recorded turns" in lowered or "recorded turn" in lowered, section
    assert "openness preview" in lowered, section
    evidence = [s for s in _sentences(section) if "evidence_refs" in s]
    assert any("refuse" in s.lower() for s in evidence), evidence


def test_the_readme_says_the_text_states_writes_as_a_list() -> None:
    text = _guided_openness_paragraphs()
    found = [
        s
        for s in _sentences(text)
        if _word("writes", s) and _word("list", s) and "{output" in s and "{state" in s
    ]
    assert found, "no README sentence says writes is a list of both forms"


def test_the_readme_says_a_mixed_rule_may_be_split() -> None:
    text = _guided_openness_paragraphs()
    found = [
        s
        for s in _sentences(text)
        if "operations" in s
        and any(word in s.lower() for word in REMAINDER_WORDS)
        and "code" in s.lower()
    ]
    assert found, "no README sentence says a mixed rule may be split"


def test_the_readme_says_a_code_process_is_not_marked() -> None:
    text = _guided_openness_paragraphs()
    found = [
        s
        for s in _sentences(text)
        if MARKER in s and _negated(s) and _word("text", s) and "code" in s.lower()
    ]
    assert found, "no README sentence says the text does not mark a code process"
