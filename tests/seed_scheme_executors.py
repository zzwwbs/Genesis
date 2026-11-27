"""A declared stochastic executor that records the seed each invocation received.

Used by ``tests/test_seed_scheme_manifest.py`` to observe seeds on the paths that
take no executor override (``resume_run`` and the replays). Kept in a module
because a compiled package names its executors by ``module:attribute``.
"""

from __future__ import annotations

import random
from typing import Any

CREDIT = "PROVIDER_HTTP: provider returned HTTP 402: Insufficient Balance"

# Phases at which the next invocation raises the credit error once, pausing the run.
PAUSE_AT: set[int] = set()
# Every invocation, as (phase, attempt, actor_ids, seed).
CALLS: list[tuple[int, int, tuple[str, ...], int]] = []


def draw(invocation: Any, rng: random.Random) -> dict[str, Any]:
    phase = int(invocation.phase)
    if phase in PAUSE_AT:
        PAUSE_AT.discard(phase)
        raise ValueError(CREDIT)
    CALLS.append(
        (phase, int(invocation.attempt), tuple(invocation.actor_ids), int(invocation.seed))
    )
    return {
        "seed": str(invocation.seed),
        "phase": phase,
        "attempt": int(invocation.attempt),
        "draw": rng.randint(0, 1_000_000),
    }
