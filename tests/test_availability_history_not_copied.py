"""An availability predicate reads the frozen history instead of copying it.

``ContextEngine._available_when`` built its predicate namespace through
``_invocation_namespace``, whose bare-runtime branch deep-copied every event of
the run's history, and then replaced ``namespace["events"]`` with a second
plain copy. A predicate that reads only the condition therefore paid for the
whole history twice on every call, and that cost grew with the run's length
(2026-11-25 performance review, finding 4).

The fixed path hands the already deeply frozen history to the namespace, and a
predicate thaws only the value it resolves. These tests pin the regression by
what grows with the run, not by time: a history whose iteration is counted is
visited once per entry on every call before the change and a constant number of
times after it. They also pin that a bounded executor still sees the same
values.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from genesis.runtime import (
    ContextEngine,
    ProcessInvocation,
    RuleExecutor,
    StateTransitionExecutor,
    _FrozenEventHistory,
    _invocation_namespace,
)

SHORT = 32
LONG = 512
CALLS = 3
CONDITION_PREDICATE = {
    "allow": ["inputs"],
    "available_when": {
        "inputs": {
            "predicate": {
                "path": "condition.factors.peer-visibility",
                "op": "eq",
                "value": "high",
            }
        }
    },
}


class _CountingHistory(_FrozenEventHistory):
    """A frozen history that counts how many entries a reader iterates."""

    visits = 0

    def __new__(cls, events: Any) -> _CountingHistory:
        history = super().__new__(cls, events)
        history.visits = 0
        return history

    def __iter__(self) -> Iterator[Mapping[str, Any]]:
        for event in tuple.__iter__(self):
            self.visits += 1
            yield event


def _invocation(history: _FrozenEventHistory) -> ProcessInvocation:
    return ProcessInvocation(
        "invocation-1",
        "run-1",
        "process-1",
        event_history=history,
        condition={"factors": {"peer-visibility": "high"}},
    )


def _visits_at(length: int) -> int:
    history = _CountingHistory({"type": "said", "n": index} for index in range(length))
    invocation = _invocation(history)
    for _attempt in range(CALLS):
        assert ContextEngine._available_when(CONDITION_PREDICATE, "inputs", invocation)
    return history.visits


def test_a_condition_only_availability_predicate_does_not_read_the_history() -> None:
    """Before the change each call visited the history twice; now it never does."""
    short = _visits_at(SHORT)
    long = _visits_at(LONG)
    assert short <= CALLS, "a condition-only predicate must not read the history"
    assert long <= short + CALLS, "history visits must not grow with the run"


def test_the_bare_namespace_does_not_copy_the_history() -> None:
    """Bare runtime use (no context policy) reads the frozen entries in place."""
    events = tuple({"type": "said", "n": index} for index in range(LONG))
    history = _CountingHistory(events)
    namespace = _invocation_namespace(_invocation(history))
    assert history.visits == 0
    assert [dict(event) for event in namespace["events"]] == list(events)


def test_an_availability_predicate_still_reads_event_values() -> None:
    """The frozen history is read through, with the same values as before."""
    invocation = _invocation(_CountingHistory([{"type": "article-selected", "payload": {"n": 1}}]))
    definition = {
        "available_when": {
            "inputs": {"predicate": {"path": "events.0.payload", "op": "eq", "value": {"n": 1}}}
        }
    }
    assert ContextEngine._available_when(definition, "inputs", invocation)


def test_a_rule_predicate_still_reads_event_values() -> None:
    """A bounded rule executor sees the same event values as before."""
    executor = RuleExecutor(
        {
            "rules": [
                {
                    "when": {"path": "events.0.type", "op": "eq", "value": "said"},
                    "outputs": {"hit": {"value": 1}},
                }
            ]
        }
    )
    invocation = _invocation(_CountingHistory([{"type": "said"}]))
    assert executor.execute(invocation).outputs == {"hit": {"value": 1}}


def test_a_state_transition_still_sets_a_value_read_from_an_event() -> None:
    """``value_from`` thaws the value it resolves, so the state keeps its value."""
    executor = StateTransitionExecutor(
        {"operations": [{"op": "set", "state": "seen", "value_from": "events.0.value"}]}
    )
    invocation = _invocation(_CountingHistory([{"type": "said", "value": {"n": 1}}]))
    result = executor.execute(invocation)
    assert result.state_effects == {"seen": {"n": 1}}
