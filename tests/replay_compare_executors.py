"""Outside functions for ``tests/test_replay_result_compared.py`` (Issue #333).

Each is a ``module:attribute`` computational entry point. Its code digest does
not change between a source run and its full replay, so ``REPLAY_CODE_CHANGED``
never refuses the replay, but the functions that read ``CALLS`` return a
different value on a later call. ``HOOKS`` lets a test act from inside a turn
(pause the source, lose the child's lease). The test resets both itself, so
test order does not matter.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

CALLS: dict[str, int] = {}
HOOKS: dict[str, Callable[[Any], None]] = {}


def reset() -> None:
    """Forget every call and hook; each test starts its counters at zero."""
    CALLS.clear()
    HOOKS.clear()


def _next(name: str) -> int:
    CALLS[name] = CALLS.get(name, 0) + 1
    return CALLS[name]


def _hook(name: str, invocation: Any) -> None:
    hook = HOOKS.get(name)
    if hook is not None:
        hook(invocation)


def make_input(invocation: Any) -> dict[str, Any]:
    """The same every call: the ``input`` artifact and the ``counter`` state."""
    _hook("make_input", invocation)
    return {"counter": 1, "input": {"label": "in", "phase": int(invocation.phase)}}


def make_report(invocation: Any) -> dict[str, Any]:
    """The same every call: the ``report`` artifact, which consumes ``input``."""
    _hook("make_report", invocation)
    return {"ticks": 1, "report": {"score": 7, "phase": int(invocation.phase)}}


def drift_state(invocation: Any) -> dict[str, Any]:
    """Writes the call count to state: a replay's final state differs."""
    _hook("drift_state", invocation)
    return {
        "counter": _next("drift_state"),
        "input": {"label": "in", "phase": int(invocation.phase)},
    }


def drift_artifact(invocation: Any) -> dict[str, Any]:
    """Writes the call count only to the ``report`` artifact, never to state."""
    _hook("drift_artifact", invocation)
    return {"ticks": 1, "report": {"score": _next("drift_artifact"), "phase": 0}}


def run_id_literal(invocation: Any) -> dict[str, Any]:
    """Returns the running run's id plus ``-result`` in the ``report`` artifact.

    The source's call and the child's call each name their own run id: study
    data that looks like an identity, and must still be compared exactly.
    """
    _next("run_id_literal")
    return {"ticks": 1, "report": {"score": 7, "label": f"{invocation.run_id}-result"}}
