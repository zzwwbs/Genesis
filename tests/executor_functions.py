"""Declared executor functions used by AW-07 wiring tests."""

from __future__ import annotations

import random


def stochastic_tick(invocation, rng: random.Random) -> dict[str, object]:
    """A declared stochastic function: seeded per invocation."""
    return {"counter": rng.randint(0, 5)}


def computational_double(invocation) -> dict[str, object]:
    """A declared computational function over the authorised context."""
    value = 0
    if invocation.context is not None:
        value = invocation.context.data.get("counter", 0)
    return {"counter": int(value) * 2}


def writes_counter_and_ticks(invocation) -> dict[str, object]:
    """Outside code writing two fields; no package declaration can name it (#331)."""
    return {"counter": 1, "ticks": 2}


def extension_probe(invocation) -> dict[str, object]:
    """A declared workspace extension factory."""
    return {"extension": True, "value": 7}


def open_workspace_durability(workspace: str) -> tuple[str, int]:
    """Open ``GenesisService`` on ``workspace`` in this process; report its mode.

    Used in a ``ProcessPoolExecutor`` worker, so it must stay a picklable,
    module-level function. Returns the coordinator's durability and its
    connection's ``PRAGMA synchronous``.
    """
    from genesis.service import GenesisService

    service = GenesisService(workspace)
    try:
        synchronous = service.persistence.connection.execute("PRAGMA synchronous").fetchone()[0]
        return str(service.persistence.durability), int(synchronous)
    finally:
        service.close()
