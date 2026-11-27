"""Checkpoints are deferred (spec 12.2), so nothing writes or reads them."""

from __future__ import annotations


def test_checkpoints_are_neither_written_nor_read() -> None:
    """Spec 12.2 is deferred: checkpoints were written, never read, and could not
    restore a run without the scheduler state. Resume rebuilds from the ledger."""
    from genesis.persistence import PersistenceCoordinator
    from genesis.service import GenesisService

    assert not hasattr(GenesisService, "checkpoint_run")
    for name in ("create_checkpoint", "restore_checkpoint"):
        assert not hasattr(PersistenceCoordinator, name)
