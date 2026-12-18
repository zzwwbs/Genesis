"""The README's dataset-operator line matches the code's lists (Issue #219).

The review of #220 found the line said ``comparison`` took ``truthy`` and
``falsy``, which the compiler refuses. This pins each stated list to the
constant the compiler or the materialiser reads, so a later list change must
update the README with it.
"""

from __future__ import annotations

import re
import typing
from pathlib import Path

from genesis.outcome_plan import ARITHMETIC_OPS, COMPARISON_OPS, DATASET_CONDITION_OPS
from genesis.specification.models import OutcomeDatasetFilter

README = Path(__file__).resolve().parents[1] / "README.md"


def _stated(pattern: str) -> set[str]:
    match = re.search(pattern, README.read_text(encoding="utf-8"))
    assert match is not None, f"the README does not state the list matching {pattern!r}"
    return {token.strip() for token in match.group(1).split("|")}


def test_the_readme_states_each_dataset_operator_list() -> None:
    assert _stated(r"`arithmetic` takes `([^`]*)`") == set(ARITHMETIC_OPS)
    assert _stated(r"`comparison` takes `([^`]*)`") == set(COMPARISON_OPS)
    assert _stated(r"`where` takes `([^`]*)`") == set(
        typing.get_args(OutcomeDatasetFilter.model_fields["op"].annotation)
    )
    assert _stated(r"`conditional` condition takes `([^`]*)`") == set(DATASET_CONDITION_OPS)


def test_the_readme_says_a_dataset_has_no_in_operator() -> None:
    assert "a dataset has no `in` operator" in README.read_text(encoding="utf-8").lower()
