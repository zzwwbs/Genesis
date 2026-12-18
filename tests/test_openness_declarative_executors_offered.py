"""The 2.0 openness stage offers the two declarative executors.

Finding BB of the 2026-12-07 clickbait guided test: v6 resets the round's
articles with a ``state-transition`` executor, but the guided draft left even
that reset inert. The assistant tried ``mode: rule`` once, was refused with
"rule executor requires parameters.rules", and fell back to ``deterministic``,
which the openness approval now refuses (#275). Nothing the drafter is given
describes either declarative executor.

The stage's ``instructions`` now describe ``rule`` and ``state-transition``,
state three list lines that are compared as sets with the constants the code
reads (``genesis.runtime.STATE_TRANSITION_OPS`` and
``genesis.runtime.CONDITION_OPERATORS``), and name the kinds of rule that need
code. Both openness requests are built offline with ``_requests`` from
``tests/test_drafting_prompts_state_the_grammar.py``; the guided session is
driven with the scripted helpers of ``tests/test_guided_scope_stated.py``.

Issue #277, slice ``declarative-executors-offered``.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / "workflows" / "three-layer-study"
OPENNESS_STAGE = WORKFLOW / "stages" / "10-openness.yaml"


def _load_test_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_declarative_executors_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRAMMAR = _load_test_module("test_drafting_prompts_state_the_grammar")
SCOPE = _load_test_module("test_guided_scope_stated")
_requests = GRAMMAR._requests
service = GRAMMAR.service  # the fixture: a GenesisService with a scripted profile

GUIDED = SCOPE.GUIDED

# --- the phrases of criteria 1, 3 and 4 -------------------------------------------------

RULE_PHRASE = "a rule executor needs parameters.rules"
TRANSITION_PHRASE = "a state-transition executor needs parameters.operations"
EXECUTOR_PHRASES = (RULE_PHRASE, TRANSITION_PHRASE)
RULE_WORDS = ("when", "default")
OPERATION_WORDS = ("op", "state", "value", "value_from")
WHOLE_STATE_PHRASES = ("state_effects", "without from", "whole")
NEEDS_CODE_PHRASES = ("looping over actors", "aggregating", "ranking", "sampling per pair")
ALL_PHRASES = EXECUTOR_PHRASES + WHOLE_STATE_PHRASES + NEEDS_CODE_PHRASES

# --- the list lines of criterion 2 ------------------------------------------------------

OPS_MARKER = "state-transition ops:"
OPERATORS_MARKER = "rule operators:"
COMBINE_MARKER = "combine conditions with:"
MARKERS = (OPS_MARKER, OPERATORS_MARKER, COMBINE_MARKER)

EXPECTED_OPS = {"set", "increment", "append", "add-relation", "remove-relation"}
EXPECTED_OPERATORS = {"eq", "ne", "gt", "gte", "lt", "lte", "in", "truthy"}
COMBINATORS = {"all", "any", "not"}


def _flat(text: str) -> str:
    """Collapse every run of whitespace to one space, so a folded line reads whole.

    The phrases of criteria 1, 3 and 4 are compared in lower case, so a phrase
    that opens a sentence still counts; the list lines are compared as written.
    """
    return " ".join(text.split())


def _instructions() -> str:
    stage = yaml.safe_load(OPENNESS_STAGE.read_text())
    return _flat(str(stage["instructions"]))


def _list_segment(text: str, marker: str) -> str:
    """The marker and its items, ending before the first ``;`` or ``.`` after it."""
    flat = _flat(text)
    assert flat.count(marker) == 1, f"expected exactly one {marker!r}, found {flat.count(marker)}"
    start = flat.index(marker)
    end = re.search(r"[;.]", flat[start + len(marker) :])
    assert end is not None, f"{marker!r} is not ended by ';' or '.'"
    return flat[start : start + len(marker) + end.start()]


def _listed(text: str, marker: str) -> set[str]:
    rest = _list_segment(text, marker)[len(marker) :]
    return {token.strip().strip("`").strip() for token in rest.split(" | ")}


# --- criterion 1: both executors are described ------------------------------------------


def test_stage_text_describes_the_rule_executor() -> None:
    text = _instructions()
    assert RULE_PHRASE in text.lower()
    for word in RULE_WORDS:
        assert re.search(rf"\b{word}\b", text), word
    lowered = text.lower()
    assert "first rule" in lowered
    # The first rule whose when holds answers; default answers when none does.
    assert re.search(r"first rule whose `?when`? holds", lowered), text
    assert re.search(r"`?default`? answers when (none|no rule)", lowered), text


def test_stage_text_describes_the_state_transition_executor() -> None:
    text = _instructions()
    assert TRANSITION_PHRASE in text.lower()
    for word in OPERATION_WORDS:
        assert re.search(rf"(?<![\w-]){word}(?![\w-])", text), word


# --- criterion 2: the three list lines agree with the code ------------------------------


def test_stage_text_states_the_state_transition_ops_the_executor_runs() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS

    assert _listed(_instructions(), OPS_MARKER) == set(STATE_TRANSITION_OPS)


def test_stage_text_states_the_rule_operators_the_predicate_grammar_accepts() -> None:
    from genesis.runtime import CONDITION_OPERATORS

    assert _listed(_instructions(), OPERATORS_MARKER) == set(CONDITION_OPERATORS)


def test_stage_text_states_the_condition_combinators() -> None:
    assert _listed(_instructions(), COMBINE_MARKER) == COMBINATORS


# --- criterion 3: whole-state declarations ----------------------------------------------


@pytest.mark.parametrize("phrase", WHOLE_STATE_PHRASES)
def test_stage_text_says_a_declarative_process_writes_each_state_whole(phrase: str) -> None:
    assert phrase in _instructions().lower()


# --- criterion 4: what needs code -------------------------------------------------------


@pytest.mark.parametrize("phrase", NEEDS_CODE_PHRASES)
def test_stage_text_names_each_kind_of_rule_that_needs_code(phrase: str) -> None:
    assert phrase in _instructions().lower()


def test_stage_text_says_such_a_rule_is_stated_as_needing_code() -> None:
    lowered = _instructions().lower()
    assert "needs code" in lowered or "needing code" in lowered, lowered
    assert "rather than" in lowered or "instead of" in lowered, lowered


# --- criterion 5: the existing phrases are kept -----------------------------------------


@pytest.mark.parametrize(
    "phrase",
    (
        "from is a dotted path into the output",
        "say so instead of drafting an effect that cannot apply",
    ),
    ids=["dotted-from", "say-so"],
)
def test_stage_text_keeps_the_effect_grammar_phrases(phrase: str) -> None:
    assert phrase in _instructions()


# --- criterion 6: both openness requests carry the text ---------------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_openness_request_carries_the_declarative_executor_text(
    service: GenesisService, kind: str
) -> None:
    request = _flat(_requests(service, "openness")[kind])
    assert "parameters.rules" in request
    for phrase in ALL_PHRASES:
        assert phrase in request.lower(), phrase
    stage_text = _instructions()
    for marker in MARKERS:
        segment = _list_segment(stage_text, marker)
        assert segment in request, segment


# --- criterion 7: the state-transition ops ----------------------------------------------


def _call(context: dict[str, Any]) -> Any:
    from genesis.runtime import ProcessInvocation

    return ProcessInvocation(
        "invocation-1", "run-1", "process-1", actor_ids=("creator-1",), context=context
    )


RELATION = {"source": "user-1", "target": "creator-1"}
OP_CASES: dict[str, tuple[Any, Any, Any]] = {
    # op: (current, value, expected)
    "set": ([1, 2], [], []),
    "increment": (10, -2, 8),
    "append": ([], {"kind": "share"}, [{"kind": "share"}]),
    "add-relation": ([], RELATION, [RELATION]),
    "remove-relation": ([RELATION], RELATION, []),
}


def _plain(value: Any) -> Any:
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def test_state_transition_ops_constant_is_exactly_the_five_ops() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS

    assert set(STATE_TRANSITION_OPS) == EXPECTED_OPS
    assert len(tuple(STATE_TRANSITION_OPS)) == len(EXPECTED_OPS)


def test_state_transition_executor_runs_each_op_of_the_constant() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS, StateTransitionExecutor

    assert set(OP_CASES) == set(STATE_TRANSITION_OPS)
    for op in STATE_TRANSITION_OPS:
        current, value, expected = OP_CASES[op]
        executor = StateTransitionExecutor(
            {"operations": [{"op": op, "state": "target", "value": value}]}
        )
        result = executor.execute(_call({"target": copy.deepcopy(current)}))
        assert _plain(result.state_effects["target"]) == expected, op


def test_state_transition_executor_refuses_an_op_outside_the_constant() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS, StateTransitionExecutor

    assert "multiply" not in STATE_TRANSITION_OPS
    executor = StateTransitionExecutor(
        {"operations": [{"op": "multiply", "state": "target", "value": 2}]}
    )
    with pytest.raises(ValueError, match="unsupported state-transition operation"):
        executor.execute(_call({"target": 3}))


# --- criterion 8: the predicate operators -----------------------------------------------


def test_condition_operators_constant_is_exactly_the_eight_operators() -> None:
    from genesis.runtime import CONDITION_OPERATORS

    assert set(CONDITION_OPERATORS) == EXPECTED_OPERATORS
    assert len(tuple(CONDITION_OPERATORS)) == len(EXPECTED_OPERATORS)


def test_validate_condition_accepts_each_operator_of_the_constant() -> None:
    from genesis.runtime import CONDITION_OPERATORS, _validate_condition

    for operator in CONDITION_OPERATORS:
        value: Any = ["a", "b"] if operator == "in" else 1
        _validate_condition({"path": "inputs.score", "op": operator, "value": value})


def test_validate_condition_refuses_an_operator_outside_the_constant() -> None:
    from genesis.runtime import CONDITION_OPERATORS, _validate_condition

    assert "contains" not in CONDITION_OPERATORS
    with pytest.raises(ValueError, match="unsupported condition operator"):
        _validate_condition({"path": "inputs.score", "op": "contains", "value": 1})


# --- criterion 9: a draft written to the text is accepted -------------------------------

RESET_ARTICLES: dict[str, Any] = {
    "id": "reset-articles",
    "executor": {
        "mode": "state-transition",
        "parameters": {"operations": [{"op": "set", "state": "articles", "value": []}]},
    },
    "context_policy": "public",
    "state_effects": [{"field": "articles", "op": "set"}],
}

APPLY_PENALTY: dict[str, Any] = {
    "id": "apply-penalty",
    "executor": {
        "mode": "rule",
        "parameters": {
            "rules": [
                {
                    "when": {"path": "condition.factors.governance", "op": "eq", "value": "strict"},
                    "outputs": {"governance-decision": {"penalty": 0.5}},
                }
            ],
            "default": {"outputs": {"governance-decision": {"penalty": 0.0}}},
        },
    },
    "context_policy": "public",
    "outputs": [{"artifact_type": "governance-decision", "schema_ref": "governance-schema"}],
}


@pytest.fixture
def guided_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GenesisService]:
    """A service whose provider is the scripted one of test_guided_scope_stated."""
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", SCOPE._ScriptedProvider)
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": "stage-study", "title": "Start", "description": "draft"})
    try:
        yield genesis
    finally:
        genesis.close()


def _binding_errors(errors: list[dict[str, Any]], pid: str) -> list[dict[str, Any]]:
    return [
        error
        for error in errors
        if pid in str(error.get("message", "")) + str(error.get("path", ""))
        and (
            "executor" in str(error.get("code", "")).lower()
            or "executor" in str(error.get("message", "")).lower()
        )
    ]


def test_a_guided_draft_with_both_declarative_executors_is_approved(
    guided_service: GenesisService,
) -> None:
    sid = SCOPE._at_openness_with_draft(guided_service)
    SCOPE._set_processes(
        guided_service, sid, [copy.deepcopy(RESET_ARTICLES), copy.deepcopy(APPLY_PENALTY)]
    )
    errors = SCOPE._preview_errors(guided_service, sid)
    assert SCOPE._guided(errors) == [], errors
    for pid in ("reset-articles", "apply-penalty"):
        assert _binding_errors(errors, pid) == [], errors
    approved = guided_service.approve_elicitation_stage(sid, approved_by="researcher")
    assert approved["current_stage"] == "theory"
    assert approved["stages"]["openness"]["status"] == "approved"


def test_the_reset_articles_operation_empties_the_articles() -> None:
    from genesis.runtime import StateTransitionExecutor

    executor = StateTransitionExecutor(RESET_ARTICLES["executor"]["parameters"])
    result = executor.execute(_call({"articles": [{"id": "a-1"}, {"id": "a-2"}]}))
    assert _plain(result.state_effects["articles"]) == []


# --- criterion 10: the required parameters stay required --------------------------------


def test_a_rule_binding_without_rules_is_refused() -> None:
    from genesis.specification.models import ExecutorBinding

    with pytest.raises(ValueError, match="rule executor requires parameters.rules"):
        ExecutorBinding(mode="rule")


def test_a_state_transition_binding_without_operations_is_refused() -> None:
    from genesis.specification.models import ExecutorBinding

    with pytest.raises(
        ValueError, match="state-transition executor requires parameters.operations"
    ):
        ExecutorBinding(mode="state-transition")
