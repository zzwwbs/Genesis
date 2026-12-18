"""The openness template's example effects fit the example process that shows them.

Issue #249 round 2: the template's dotted-``from`` increment example read
``post-record.repost_delta`` while the example process declares only the
``strategy`` output, so the assistant's shown example was one the compiler
refuses. The key rules the compiler still checks (``put`` requires a key, and a
key is only for ``put`` and ``append``) were also dropped from the text.

These tests pin the example block against ``model_effect_problems``, the check
the compiler runs, and the two key rules.
"""

from __future__ import annotations

import typing
from pathlib import Path
from typing import Any

import yaml

from genesis.information_timing import model_effect_problems

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "workflows" / "three-layer-study" / "templates" / "openness.yaml"


def _stripped(line: str) -> str:
    text = line.strip()
    while text.startswith("#"):
        text = text[1:].strip()
    return text


def _commented(text: str) -> list[str]:
    return [_stripped(line) for line in text.splitlines() if line.strip().startswith("#")]


def _one(lines: list[str], predicate: typing.Callable[[str], bool]) -> str:
    found = [line for line in lines if predicate(line)]
    assert len(found) == 1, f"expected exactly one line, found {found}"
    return found[0]


def _example_process(lines: list[str]) -> dict[str, Any]:
    outputs_line = _one(lines, lambda line: line.startswith("outputs:"))
    outputs = yaml.safe_load(outputs_line[len("outputs:") :])
    effects: list[Any] = []
    for line in lines:
        if line.startswith("- {field:"):
            effects.extend(yaml.safe_load(line))
    return {
        "id": "example",
        "executor": {"mode": "generative", "model_profile": "m"},
        "actors": {"source": "population.creators", "id_field": "id", "fan_out": True},
        "outputs": outputs,
        "state_effects": effects,
    }


def test_the_example_effects_fit_the_example_process() -> None:
    process = _example_process(_commented(TEMPLATE.read_text()))
    states = {"strategies": "object", "reposts": "integer"}
    schemas = {
        "strategy": {
            "type": "object",
            "properties": {"repost_delta": {"type": "integer"}},
        }
    }
    problems = model_effect_problems(process, states, schemas)
    assert problems == [], problems


def test_template_states_when_a_key_is_required_and_when_one_is_allowed() -> None:
    text = " ".join(_commented(TEMPLATE.read_text()))
    assert "put requires key: actor" in text
    assert "only put and append use a key" in text
