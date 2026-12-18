"""Support for ``tests/test_declared_functions_conform.py`` (Issue #341).

``RULES`` is the source of ``code/rules.py`` in the packages that test writes
under ``tmp_path``. Each declared function records every call it receives in
``LOG``: the run, process, phase, actors, invocation id, attempt and seed, the
draws a stochastic function made, and the executor frames on the call stack.
That record is the "counting wrapper in the test's package code" of criterion 3:
it sees every call the runtime makes, whoever makes it.

``RAISE`` and ``STOP`` let a test make a declared function raise at a chosen
phase and attempt (criteria 6 and 10). ``outside`` is a ``module:attribute``
entry point, outside code with no declaration. The test resets all of it, so
test order does not matter.
"""

from __future__ import annotations

import sys
from typing import Any

LOG: list[dict[str, Any]] = []
# function name -> {"phases": [...], "attempts": [...] or None}
RAISE: dict[str, dict[str, Any]] = {}
# function name -> phase at which the call raises KeyboardInterrupt
STOP: dict[str, int] = {}
# The count ``outside_tally`` returns: outside code that is not repeatable (#343).
OUTSIDE_TALLY: list[int] = [0]


class DeclaredFailure(RuntimeError):
    """The exception a declared function raises when ``RAISE`` asks it to."""


def reset() -> None:
    LOG.clear()
    RAISE.clear()
    STOP.clear()
    OUTSIDE_TALLY[0] = 0


def _execute_frames() -> list[tuple[str, str]]:
    """``(module, class)`` of each ``execute`` method on the stack, innermost first."""
    frames: list[tuple[str, str]] = []
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_name == "execute":
            owner = frame.f_locals.get("self")
            kind = type(owner) if owner is not None else None
            frames.append(
                (
                    str(getattr(kind, "__module__", frame.f_globals.get("__name__", ""))),
                    str(getattr(kind, "__qualname__", "")),
                )
            )
        frame = frame.f_back  # type: ignore[assignment]
    return frames


def record(function: str, invocation: Any, **extra: Any) -> dict[str, Any]:
    entry = {
        "function": function,
        "run_id": str(invocation.run_id),
        "process_id": str(invocation.process_id),
        "phase": invocation.phase,
        "actor_ids": tuple(invocation.actor_ids or ()),
        "invocation_id": str(invocation.invocation_id),
        "attempt": int(invocation.attempt),
        "seed": invocation.seed,
        "frames": _execute_frames(),
        **extra,
    }
    LOG.append(entry)
    stop = STOP.get(function)
    if stop is not None and int(invocation.phase) == stop:
        raise KeyboardInterrupt
    planned = RAISE.get(function)
    if planned is not None and int(invocation.phase) in planned["phases"]:
        attempts = planned.get("attempts")
        if attempts is None or int(invocation.attempt) in attempts:
            raise DeclaredFailure(f"{function} failed at phase {int(invocation.phase)}")
    return entry


def calls(run_id: str, function: str | None = None) -> list[dict[str, Any]]:
    return [
        entry
        for entry in LOG
        if entry["run_id"] == run_id and (function is None or entry["function"] == function)
    ]


def outside(invocation: Any) -> dict[str, Any]:
    """Outside code (``module:attribute``): no declaration binds it."""
    record("outside", invocation)
    return {"marks": 1}


def outside_tally(invocation: Any) -> dict[str, Any]:
    """Outside code (``module:attribute``) returning a module-level count (#343).

    Each call returns a different ``marks``, so a full replay that runs it does
    not match its source, while no declaration binds it to be checked.
    """
    record("outside_tally", invocation)
    OUTSIDE_TALLY[0] += 1
    return {"marks": OUTSIDE_TALLY[0]}


RULES = """\
from genesis.runtime import ProcessResult
from tests import conformance_executors as _log

_tally = [0]


def calc(invocation):
    _log.record("calc", invocation)
    return {"counter": int(invocation.phase) + 1}


def explicit(invocation):
    _log.record("explicit", invocation)
    return ProcessResult(state_effects={"ticks": 10 * (int(invocation.phase) + 1)})


def draw(invocation, rng):
    draws = [rng.randint(0, 10**6) for _ in range(3)]
    _log.record("draw", invocation, draws=draws)
    return {"marks": draws[0] % 97}


def tally(invocation):
    _log.record("tally", invocation)
    _tally[0] += 1
    return {"counter": _tally[0]}


def flaky(invocation):
    _log.record("flaky", invocation)
    return {"counter": int(invocation.phase) + 1}


def opaque(invocation):
    _log.record("opaque", invocation)
    return {"marks": 2}


_seen = set()


def again_raises(invocation):
    # Returns on the first call with an invocation id and raises on any later
    # call with the same id: the conformance check's second call (#343).
    _log.record("again_raises", invocation)
    key = str(invocation.invocation_id)
    if key in _seen:
        raise _log.DeclaredFailure("again_raises was called again")
    _seen.add(key)
    return {"marks": int(invocation.phase) + 1}
"""
