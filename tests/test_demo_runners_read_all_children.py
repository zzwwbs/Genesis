"""A raised replication count reads and reports every child the dispatch returns.

The Test Author's cases pin the count at 1. The Issue also says the count is a
limit a later study can raise without changing how evidence is read, so this
case raises it to 2 and requires every returned child to be read and named in
the report. It reuses the Test Author's recording fake and temporary harness
rather than duplicating them.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = ROOT / "tests" / "test_demo_runners_dispatch.py"

pytestmark = pytest.mark.skipif(
    not (ROOT / "demos" / "paid_guard.py").is_file(),
    reason="demos/paid_guard.py is local-only and absent from this checkout",
)


def _author_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("author_demo_runner_dispatch", AUTHOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


author = _author_module()
RUNNERS = ["run_mode_b", "run_mode_b_full", "run_mode_b_large"]
RAISED = 2


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_raised_count_reads_and_reports_every_child(
    runner: str, tmp_path: Path, monkeypatch: Any
) -> None:
    harness = author.Harness(runner, tmp_path, monkeypatch)
    monkeypatch.setattr(harness.module, "REPLICATIONS", RAISED)
    recorder = harness.invoke()

    children = [str(child) for child in recorder.children()]
    dispatches = 1 + author.LARGE_REALIZATIONS if runner == "run_mode_b_large" else 1
    assert len(children) == RAISED * dispatches

    read_ids = {str(run_id) for _, run_id in recorder.evidence_reads(after_first_dispatch=True)}
    assert read_ids == set(children)

    if runner == "run_mode_b":
        summary = harness.read_summary("demos/demo-mode-b-smoke.json")
        assert summary["run"]["id"] == children[0]
        assert summary["runs"] == children
    elif runner == "run_mode_b_full":
        summary = harness.read_summary("demos/demo-mode-b-full.json")
        assert summary["run"]["id"] == children[0]
        assert summary["runs"] == children
    else:
        gate = harness.read_summary("demos/demo-mode-b-large-gate.json")
        assert gate["run"]["id"] == children[0]
        assert gate["runs"] == children[:RAISED]
        written = harness.read_summary("demos/demo-mode-b-large-realizations.json")
        assert [entry["runs"] for entry in written["realizations"]] == [
            children[RAISED * index : RAISED * (index + 1)]
            for index in range(1, author.LARGE_REALIZATIONS + 1)
        ]
