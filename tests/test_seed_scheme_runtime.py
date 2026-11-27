"""A run's executor seeds follow the seed scheme ``RunController.run`` is given.

4622d76 changed the fourth ``derive_seed`` argument in ``_prepare_call`` from the
joined actor ids (``"per-actor"``) to ``f"{actor_seed_id}@{phase}#{attempt}"``
(``"per-round-attempt"``). A run that used the old scheme must be able to draw
it again when it is resumed or replayed, so the runtime takes the scheme as a
named argument. The default stays the new scheme, so a run that names none draws
exactly as it does today.

Every expected seed is computed here with ``derive_seed``; none is hard-coded.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from genesis.runtime import (
    ContextEngine,
    DeterministicExecutor,
    ExecutorRegistry,
    ProcessResult,
    RunController,
    Scheduler,
    derive_seed,
)

ACTOR_IDS = ("a1", "a2")
ACTOR_SEED_ID = "\x1f".join(ACTOR_IDS)
RUN_ID = "run-seed-scheme"
# Non-default values, so the expected seeds exercise every input.
RUN_ARGS: dict[str, Any] = {
    "seed": 1234,
    "experiment_id": "exp-7",
    "condition_id": "cond-b",
    "replication": 3,
    "seed_identity": "root-run-identity",
}
PHASES = 3

MATCHINGS: dict[str, tuple[dict[str, Any] | None, str | None]] = {
    "unmatched": (None, None),
    "matched": ({"enabled": True, "shared_streams": ["conventional"]}, "conventional"),
}


def _process(**extra: Any) -> dict[str, Any]:
    return {
        "id": "draw",
        "phase": 0,
        "context_policy": "private",
        "actors": {"ids": list(ACTOR_IDS), "fan_out": False},
        **extra,
    }


def _controller(process: dict[str, Any], executor: Any) -> RunController:
    return RunController(
        Scheduler([process]),
        ExecutorRegistry({"draw": executor}),
        ContextEngine({"private": {"allow": ()}}),
    )


def _recording_controller(calls: list[tuple[Any, ...]]) -> RunController:
    def record(call: Any) -> dict[str, Any]:
        calls.append((call.process_id, call.phase, call.attempt, call.seed))
        return {}

    return _controller(_process(repeat=True), DeterministicExecutor(record))


def _run(controller: RunController, matching: dict[str, Any] | None, **kwargs: Any) -> list[str]:
    if matching is not None:
        kwargs["matching"] = matching
    return controller.run(RUN_ID, phase_limit=PHASES, **RUN_ARGS, **kwargs)


def _seed(fourth: str, matching_key: str | None, *, identity: str | None = None) -> int:
    return derive_seed(
        RUN_ARGS["seed"],
        identity if identity is not None else RUN_ARGS["seed_identity"],
        "draw",
        fourth,
        experiment_id=RUN_ARGS["experiment_id"],
        condition_id=RUN_ARGS["condition_id"],
        replication=RUN_ARGS["replication"],
        matching_key=matching_key,
    )


def _old_seed(matching_key: str | None = None, *, identity: str | None = None) -> int:
    return _seed(ACTOR_SEED_ID, matching_key, identity=identity)


def _new_seed(phase: int, attempt: int, matching_key: str | None = None) -> int:
    return _seed(f"{ACTOR_SEED_ID}@{phase}#{attempt}", matching_key)


# Criterion 1 -------------------------------------------------------------------


@pytest.mark.parametrize("matching_name", sorted(MATCHINGS))
def test_per_actor_scheme_draws_the_old_seed_in_every_phase(matching_name: str) -> None:
    matching, matching_key = MATCHINGS[matching_name]
    calls: list[tuple[Any, ...]] = []
    executed = _run(_recording_controller(calls), matching, seed_scheme="per-actor")

    assert executed == ["draw"] * PHASES
    expected = _old_seed(matching_key)
    assert calls == [("draw", phase, 1, expected) for phase in range(PHASES)]
    # A process repeating over three phases receives the same seed in each.
    assert len({seed for *_, seed in calls}) == 1


def test_per_actor_scheme_uses_the_run_id_when_no_seed_identity_is_given() -> None:
    calls: list[tuple[Any, ...]] = []
    args = {k: v for k, v in RUN_ARGS.items() if k != "seed_identity"}
    _recording_controller(calls).run(RUN_ID, phase_limit=PHASES, seed_scheme="per-actor", **args)

    expected = _old_seed(identity=RUN_ID)
    assert calls == [("draw", phase, 1, expected) for phase in range(PHASES)]


# Criterion 2 -------------------------------------------------------------------


@pytest.mark.parametrize("matching_name", sorted(MATCHINGS))
def test_no_scheme_draws_the_round_and_attempt_seed(matching_name: str) -> None:
    """Pins current behaviour: passes on the base commit."""
    matching, matching_key = MATCHINGS[matching_name]
    calls: list[tuple[Any, ...]] = []
    _run(_recording_controller(calls), matching)

    assert calls == [
        ("draw", phase, 1, _new_seed(phase, 1, matching_key)) for phase in range(PHASES)
    ]


@pytest.mark.parametrize("matching_name", sorted(MATCHINGS))
def test_per_round_attempt_scheme_equals_the_default(matching_name: str) -> None:
    matching, matching_key = MATCHINGS[matching_name]
    default_calls: list[tuple[Any, ...]] = []
    named_calls: list[tuple[Any, ...]] = []
    _run(_recording_controller(default_calls), matching)
    _run(_recording_controller(named_calls), matching, seed_scheme="per-round-attempt")

    assert named_calls == default_calls
    assert named_calls == [
        ("draw", phase, 1, _new_seed(phase, 1, matching_key)) for phase in range(PHASES)
    ]


# Criterion 3 -------------------------------------------------------------------


class _FailFirstAttempt:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def execute(self, call: Any) -> ProcessResult:
        self.calls.append((call.process_id, call.phase, call.attempt, call.seed))
        return ProcessResult(status="failed" if call.attempt == 1 else "succeeded")


def _retry_run(**kwargs: Any) -> list[tuple[Any, ...]]:
    executor = _FailFirstAttempt()
    controller = _controller(_process(retry_policy={"max_attempts": 2}), executor)
    controller.run(RUN_ID, phase_limit=1, **RUN_ARGS, **kwargs)
    return executor.calls


def test_retry_draws_anew_under_per_round_attempt() -> None:
    calls = _retry_run(seed_scheme="per-round-attempt")
    assert calls == [("draw", 0, 1, _new_seed(0, 1)), ("draw", 0, 2, _new_seed(0, 2))]
    assert calls[0][3] != calls[1][3]


def test_retry_repeats_the_old_seed_under_per_actor() -> None:
    calls = _retry_run(seed_scheme="per-actor")
    assert calls == [("draw", 0, 1, _old_seed()), ("draw", 0, 2, _old_seed())]


# Criterion 4 -------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["per_actor", "Per-Actor", "per-round", "v2"])
def test_an_unknown_scheme_is_refused_before_anything_runs(scheme: str) -> None:
    calls: list[tuple[Any, ...]] = []
    controller = _recording_controller(calls)
    status_before = controller.status

    with pytest.raises(ValueError, match=re.escape(scheme)):
        _run(controller, None, seed_scheme=scheme)

    assert calls == []
    assert controller.status == status_before
    assert controller.results == []
    assert controller.failures == []
    assert controller.dispatch_log == []
    assert controller.commit_log == []


def test_a_refused_scheme_leaves_the_controller_usable() -> None:
    """After a refusal the same controller still runs with a valid scheme."""
    calls: list[tuple[Any, ...]] = []
    controller = _recording_controller(calls)
    with pytest.raises(ValueError, match="bogus"):
        _run(controller, None, seed_scheme="bogus")

    assert _run(controller, None, seed_scheme="per-actor") == ["draw"] * PHASES
    assert [seed for *_, seed in calls] == [_old_seed()] * PHASES
