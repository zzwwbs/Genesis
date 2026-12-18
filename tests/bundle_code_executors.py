"""Support for ``tests/test_bundle_carries_study_code.py`` (Issue #347).

The outside modules that test writes under ``tmp_path`` append to ``EXECUTED``
when their top level runs and when their function is called. A test clears it
after the source run, so any entry it finds afterwards was made by the export
or by the import check, which must import and execute no study code.
"""

from __future__ import annotations

EXECUTED: list[str] = []


def reset() -> None:
    EXECUTED.clear()
