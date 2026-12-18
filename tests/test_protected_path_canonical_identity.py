"""A protected path is compared in canonical form, its model defaults included.

The ownership check must not mistake a field the canonical model fills for a
removal: a protocol written without ``factors`` still holds ``factors: []``, so
a broader stage that omits the key changes nothing. A value that is genuinely
absent or different is still refused.
"""

from __future__ import annotations

import pytest

from genesis.elicitation import (
    WorkflowDefinition,
    WorkflowStage,
    validate_protected_paths,
)

PROTOCOL = {
    "schema_version": "1.0",
    "study_id": "fixture",
    "time_model": {"type": "rounds"},
    "factors": [],
}


def _workflow(protected: str) -> WorkflowDefinition:
    return WorkflowDefinition(
        id="fixture",
        version="1",
        title="Fixture",
        stages=(
            WorkflowStage(
                id="study-foundation",
                title="Study foundation",
                opening_question="What is the study?",
                instructions="",
                owned_paths=(protected,),
            ),
            WorkflowStage(
                id="experiment-design",
                title="Experiment design",
                opening_question="How is it run?",
                instructions="",
                owned_paths=("/protocol",),
            ),
        ),
    )


def _without_factors(protocol: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in protocol.items() if key != "factors"}


def test_omitting_an_empty_protected_list_is_not_a_change() -> None:
    """``factors: []`` and no ``factors`` key are the same canonical value."""
    workflow = _workflow("/protocol/factors")
    validate_protected_paths(
        workflow,
        workflow.stage("experiment-design"),
        {"protocol": dict(PROTOCOL)},
        {"protocol": _without_factors(PROTOCOL)},
    )


def test_removing_a_non_empty_protected_list_is_refused() -> None:
    workflow = _workflow("/protocol/factors")
    current = {
        "protocol": {
            **PROTOCOL,
            "factors": [{"id": "warning-timing", "levels": ["early", "late"]}],
        }
    }
    with pytest.raises(
        ValueError,
        match=r"PATCH_PATH_FORBIDDEN: .*'/protocol/factors'.*'study-foundation'",
    ):
        validate_protected_paths(
            workflow,
            workflow.stage("experiment-design"),
            current,
            {"protocol": _without_factors(PROTOCOL)},
        )


def test_creating_a_missing_protected_value_is_refused() -> None:
    """A missing value is a value: the broader stage may not create it."""
    workflow = _workflow("/protocol/extensions/owned")
    candidate = {
        "protocol": {**PROTOCOL, "extensions": {"owned": {"value": 1}}},
    }
    with pytest.raises(
        ValueError,
        match=r"PATCH_PATH_FORBIDDEN: .*'/protocol/extensions/owned'.*'study-foundation'",
    ):
        validate_protected_paths(
            workflow,
            workflow.stage("experiment-design"),
            {"protocol": dict(PROTOCOL)},
            candidate,
        )
