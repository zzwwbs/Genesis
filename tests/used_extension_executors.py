"""Module-backed extension factories for the used-extension tests.

Used by ``tests/test_used_extensions_pinned.py`` and
``tests/test_used_extension_hashes_enforced.py``. Each factory is registered by
its ``module:attribute`` entry point, so the registry hashes this module's code
and the record carries a real integrity hash. Distinct entry points give
distinct hashes.

``CALL_HOOKS`` lets a test act from inside a run while ``alpha`` executes (for
example, pause the run that is calling it). It is empty unless a test fills it,
and a test that fills it empties it again.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

CALL_HOOKS: list[Callable[[Any], None]] = []


def alpha(invocation) -> dict[str, object]:
    """The extension a build binds."""
    for hook in list(CALL_HOOKS):
        hook(invocation)
    return {"extension": "alpha", "value": 1}


def beta(invocation) -> dict[str, object]:
    """An extension registered in the workspace and bound by no build."""
    return {"extension": "beta", "value": 2}


def gamma(invocation) -> dict[str, object]:
    """A second extension a build binds."""
    return {"extension": "gamma", "value": 3}
