"""Read a private document in a test, skipping by name where it is absent.

A private path is tracked on dev and stripped from the published tree, so a
test that reads one of its documents must skip there rather than fail.  The
guard is the file's existence immediately before the read: a present document
that no longer says what the test expects still fails the test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read_private(path: Path) -> str:
    """Return ``path``'s text, or skip with its repository-relative path."""
    relative = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
    if not path.is_file():
        pytest.skip(f"{relative} is private and absent from this checkout")
    return path.read_text(encoding="utf-8")
