"""The guided factor-read site list matches what ``FACTOR_UNREAD`` counts.

Review #156 finding B1: the experiment-design prompt and the protocol template
named "an input artifact" and a process's ``context_policy`` as sites that read a
factor. ``_validate_factors_read`` scans neither ``process.inputs`` nor a policy
id; it scans a condition trigger predicate, a measurement use's ``when``, an
executor parameter, a visibility ``allow`` entry or ``available_when`` rule, and
a ``domain.availability`` entry's ``available_when``. A drafting model following
the old list could satisfy the prompt and still be refused.

Each named site is checked by compiling a package whose only factor read is that
site, reusing the mutations of ``tests/test_factor_unread_refused.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.test_factor_unread_refused import (
    FACTOR,
    READS,
    _compile_issues,
    _declare,
)

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / "workflows" / "three-layer-study"
STAGE = WORKFLOW / "stages" / "40-experiment-design.yaml"
TEMPLATE = WORKFLOW / "templates" / "protocol.yaml"

# The phrase each workflow place uses for a site, and the existing mutation that
# reads a factor only there.
SITES: dict[str, str] = {
    "condition trigger": "condition-trigger",
    "measurement use": "measurement-use-when",
    "executor parameter": "computational-parameter",
    "visibility allow": "allow-factor",
    "available_when": "policy-available-when",
    "domain availability": "domain-availability",
}


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("`", "")


@pytest.mark.parametrize("path", [STAGE, TEMPLATE], ids=["stage", "template"])
def test_the_list_names_only_sites_the_compiler_counts(path: Path) -> None:
    text = _text(path)
    for phrase in SITES:
        assert phrase in text, (path.name, phrase)
    # The old list named a process's inputs and its context_policy id; the
    # compiler scans neither.
    assert "input artifact" not in text
    assert "process context_policy" not in text


@pytest.mark.parametrize(("phrase", "read"), list(SITES.items()), ids=list(SITES))
def test_each_named_site_reads_the_factor(tmp_path: Path, phrase: str, read: str) -> None:
    """A package whose only factor read is that site compiles clean."""
    case = tmp_path / read
    case.mkdir()

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare(FACTOR)(spec)
        READS[read](spec)

    issues = _compile_issues(case, mutate)
    assert issues is None, (phrase, [(issue.code, issue.message) for issue in issues or ()])


def test_a_process_input_alone_does_not_read_the_factor(tmp_path: Path) -> None:
    """The site the old list named wrongly: ``inputs`` is not scanned."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare(FACTOR)(spec)
        spec["openness"]["processes"][1]["inputs"] = ["note"]

    issues = _compile_issues(tmp_path, mutate)
    codes = [issue.code for issue in issues or ()]
    assert "FACTOR_UNREAD" in codes, codes
