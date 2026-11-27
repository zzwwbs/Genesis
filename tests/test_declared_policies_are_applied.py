"""A retry policy and a seed must do what their declarations say.

Found by the 2026-11-20 review and decided by the researcher on 2026-11-21:

* ``failure_policy`` was applied to the first failed attempt, so a process
  declaring ``max_attempts: 3`` and ``skip_with_event`` was skipped without a
  retry; and it was applied only to a result the executor *returned* as failed,
  so a raised exception or an output that broke its schema failed the run
  whatever the policy said. The policy is what happens once the attempts are
  spent, however the last one failed.
* an invocation's seed did not depend on the round or the attempt, so a
  repeating stochastic process drew the same numbers every round, and a retry
  repeated the draw that had just failed.
"""

from __future__ import annotations

from typing import Any

import pytest

from genesis.runtime import (
    ContextEngine,
    ExecutorRegistry,
    ProcessResult,
    RunController,
    Scheduler,
    StateStore,
)
from tests.test_interrupted_run_equals_straight_run import NONE, _controller, _Executor


def _raise(_invocation: Any) -> ProcessResult:
    raise RuntimeError("the provider returned nonsense")


def _run(retry_policy: dict[str, Any], executor: _Executor) -> tuple[RunController, list[str]]:
    controller = _controller(
        [
            {"id": "act", "retry_policy": retry_policy, **NONE},
            {"id": "tail", "after": ["act"], **NONE},
        ],
        {"act": executor, "tail": _Executor()},
        {"x": int},
        {"x": 0},
    )
    return controller, controller.run("r", phase_limit=1)


@pytest.mark.parametrize("failure_policy", ["skip_with_event", "use_declared_fallback"])
def test_a_failure_policy_waits_until_the_attempts_are_spent(failure_policy: str) -> None:
    attempts: list[int] = []

    def fail_once(invocation: Any) -> ProcessResult:
        attempts.append(invocation.attempt)
        if invocation.attempt == 1:
            return ProcessResult(status="failed", metadata={"code": "TRANSIENT"})
        return ProcessResult(outputs={"note": "second try"})

    controller, executed = _run(
        {
            "max_attempts": 2,
            "failure_policy": failure_policy,
            "fallback_outputs": {"note": "fallback"},
        },
        _Executor(fail_once),
    )
    assert attempts == [1, 2]
    assert "tail" in executed
    [first, second, _tail] = controller.results
    assert first.status == "failed"
    assert (second.status, dict(second.outputs)) == ("succeeded", {"note": "second try"})


def test_a_raised_exception_is_skipped_when_the_policy_says_skip() -> None:
    controller, executed = _run(
        {"max_attempts": 1, "failure_policy": "skip_with_event"}, _Executor(_raise)
    )
    assert "tail" in executed
    assert controller.status != "failed"
    assert controller.results[0].status == "skipped"
    assert "nonsense" in str(controller.results[0].metadata.get("error"))


def test_a_raised_exception_falls_back_when_the_policy_declares_a_fallback() -> None:
    controller, executed = _run(
        {
            "max_attempts": 1,
            "failure_policy": "use_declared_fallback",
            "fallback_outputs": {"note": "fallback"},
        },
        _Executor(_raise),
    )
    assert "tail" in executed
    fallback = controller.results[0]
    assert (fallback.status, dict(fallback.outputs)) == ("succeeded", {"note": "fallback"})
    assert fallback.metadata.get("fallback") is True


def test_a_raised_exception_still_fails_the_run_by_default() -> None:
    """The control: with no policy declared, nothing here changes."""
    with pytest.raises(RuntimeError, match="nonsense"):
        _run({"max_attempts": 1}, _Executor(_raise))


def test_an_output_that_breaks_its_schema_is_skipped_when_the_policy_says_skip() -> None:
    controller = RunController(
        Scheduler(
            [
                {
                    "id": "act",
                    "outputs": [{"artifact_type": "note", "schema_ref": "note-schema"}],
                    "retry_policy": {"max_attempts": 1, "failure_policy": "skip_with_event"},
                    **NONE,
                },
                {"id": "tail", "after": ["act"], **NONE},
            ]
        ),
        ExecutorRegistry(
            {
                "act": _Executor(lambda _i: ProcessResult(outputs={"note": {"text": 1}})),
                "tail": _Executor(),
            }
        ),
        ContextEngine({"none": {"allow": []}}),
        state_store=StateStore({"x": int}, {"x": 0}),
        output_schema_validator=lambda _ref, _value: ["text must be a string"],
    )
    assert "tail" in controller.run("r", phase_limit=1)
    assert controller.results[0].status == "skipped"


def test_a_repeating_process_draws_a_new_seed_each_round() -> None:
    seeds: list[int] = []

    def record(invocation: Any) -> ProcessResult:
        seeds.append(invocation.seed)
        return ProcessResult()

    controller = _controller(
        [{"id": "draw", "repeat": True, **NONE}], {"draw": _Executor(record)}, {"x": int}, {"x": 0}
    )
    controller.run("r", phase_limit=3)
    assert len(seeds) == 3
    assert len(set(seeds)) == 3, seeds


def test_a_retry_does_not_repeat_the_draw_that_failed() -> None:
    seeds: list[int] = []

    def fail_once(invocation: Any) -> ProcessResult:
        seeds.append(invocation.seed)
        return ProcessResult(status="failed" if invocation.attempt == 1 else "succeeded")

    controller = _controller(
        [{"id": "draw", "retry_policy": {"max_attempts": 2}, **NONE}],
        {"draw": _Executor(fail_once)},
        {"x": int},
        {"x": 0},
    )
    controller.run("r", phase_limit=1)
    assert len(seeds) == 2
    assert seeds[0] != seeds[1]


def test_the_same_run_draws_the_same_seeds_again() -> None:
    """The control: a seed still depends on nothing but the run's identity."""

    def seeds_of_one_run() -> list[int]:
        seeds: list[int] = []

        def record(invocation: Any) -> ProcessResult:
            seeds.append(invocation.seed)
            return ProcessResult()

        _controller(
            [{"id": "draw", "repeat": True, **NONE}],
            {"draw": _Executor(record)},
            {"x": int},
            {"x": 0},
        ).run("r", phase_limit=3)
        return seeds

    assert seeds_of_one_run() == seeds_of_one_run()
