"""README's executor guide names the operations mode and the operations it runs (Issue #403).

The guide "Choosing an executor for a fixed rule" gains a bullet for
``operations``. Its sentence ``The core operations are `...` `` lists what the
runtime runs, and this pin compares that list with ``CORE_OPERATIONS``, so an
operation added to or removed from either side fails here. The parts that
follow extend the sentence and pass the same pin.

``CORE_OPERATIONS`` is imported inside each test, so this file collects before
the slice exists.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
GUIDE = "### Choosing an executor for a fixed rule"
CORE_MARKER = "The core operations are `"
STATE_TRANSITION_SENTENCE = (
    "The operations are `set | increment | append | add-relation | remove-relation`"
)


def _section(heading: str) -> str:
    """The body of a README heading, to the next ``##`` or ``###`` heading."""
    text = README.read_text(encoding="utf-8")
    start = text.index(heading) + len(heading)
    rest = text[start:]
    following = re.search(r"\n#{2,3} ", rest)
    return rest if following is None else rest[: following.start()]


def _operations_bullet() -> str:
    bullets = re.findall(r"^- `operations` —.*$", _section(GUIDE), re.MULTILINE)
    assert len(bullets) == 1, bullets
    return bullets[0]


def _listed(text: str) -> list[str]:
    assert text.count(CORE_MARKER) == 1, text
    listed = text.split(CORE_MARKER, 1)[1].split("`", 1)[0]
    return [token.strip() for token in listed.split("|")]


def test_the_guide_lists_the_core_operations_the_runtime_runs() -> None:
    from genesis.runtime import CORE_OPERATIONS

    listed = _listed(_section(GUIDE))
    assert len(listed) == len(set(listed)), listed
    assert set(listed) == set(CORE_OPERATIONS)


def test_the_core_operations_sentence_is_in_the_operations_bullet() -> None:
    from genesis.runtime import CORE_OPERATIONS

    assert set(_listed(_operations_bullet())) == set(CORE_OPERATIONS)


def test_the_operations_bullet_states_its_parameters_and_its_boundary() -> None:
    bullet = _operations_bullet()
    for phrase in ("parameters.operations", "result:<id>", "outputs", "state_effects"):
        assert phrase in bullet, phrase
    lowered = bullet.lower()
    assert "context policy" in lowered, bullet
    assert re.search(r"\bop\b", lowered) and re.search(r"\bkey\b", lowered), bullet
    assert "refused" in lowered, bullet


def test_the_state_transition_sentence_is_unchanged() -> None:
    assert STATE_TRANSITION_SENTENCE in _section(GUIDE)
