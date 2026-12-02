"""The standalone validators refuse non-finite numbers as the catalog does (#165).

SCH-003 says NaN and infinity are not JSON values. ``PackageSchemaCatalog``
refuses them before it runs the Draft 2020-12 validator; ``validate_schema`` and
``validate_schema_details`` went straight to the validator, where a Python
``float('nan')`` satisfies ``{"type": "number"}``. A provider invocation
validated without a catalog then accepted a reply holding NaN.

No test calls a provider: ``ProviderExecutor`` is driven by a scripted provider.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from genesis.providers import ProviderExecutor, ProviderRequest, ProviderResponse
from genesis.schema_validation import (
    PackageSchemaCatalog,
    validate_schema,
    validate_schema_details,
)

NAN = float("nan")
INF = float("inf")

NON_FINITE = pytest.mark.parametrize("number", [NAN, INF, -INF], ids=["nan", "inf", "neg-inf"])

DECLARED_X: dict[str, Any] = {"type": "object", "properties": {"x": {"type": "number"}}}
LIST_XS: dict[str, Any] = {
    "type": "object",
    "properties": {"xs": {"type": "array", "items": {"type": "number"}}},
}
ADDITIONAL: dict[str, Any] = {"type": "object", "additionalProperties": {"type": "number"}}

# placement -> (schema, value builder, legacy location, catalog record)
PLACEMENTS: dict[str, tuple[dict[str, Any], Any, str, str]] = {
    "top-level": ({"type": "number"}, lambda n: n, "root", "root: non-finite"),
    "declared-property": (DECLARED_X, lambda n: {"x": n}, "root.x", "/x: non-finite"),
    "list-item": (LIST_XS, lambda n: {"xs": [1.0, n]}, "root.xs[1]", "/xs/1: non-finite"),
    "additional-property": (
        ADDITIONAL,
        lambda n: {"chosen": n},
        "root.chosen",
        "/*: non-finite",
    ),
}
PLACEMENT = pytest.mark.parametrize("placement", list(PLACEMENTS))

SEVERAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "a": {"type": "number"},
        "b": {"type": "array", "items": {"type": "number"}},
    },
}
MIXED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"x": {"type": "number"}, "y": {"type": "integer"}},
}


def _catalog_records(schema: dict[str, Any], value: Any) -> list[str]:
    return [
        diagnostic.recorded_message
        for diagnostic in PackageSchemaCatalog({"out": schema}).validate("out", value)
    ]


def _all_cases() -> list[Any]:
    cases = []
    for name, (schema, build, _, _) in PLACEMENTS.items():
        for label, number in (("nan", NAN), ("inf", INF), ("neg-inf", -INF)):
            cases.append(pytest.param(schema, build(number), id=f"{name}-{label}"))
    cases.append(pytest.param(SEVERAL_SCHEMA, {"a": NAN, "b": [INF, -INF]}, id="several"))
    cases.append(pytest.param(MIXED_SCHEMA, {"x": NAN, "y": "text"}, id="mixed"))
    return cases


# --- 1: one message per non-finite number, at the legacy location ------------


@PLACEMENT
@NON_FINITE
def test_validate_schema_refuses_a_non_finite_number(placement: str, number: float) -> None:
    schema, build, location, _ = PLACEMENTS[placement]
    messages = validate_schema(schema, build(number))

    assert len(messages) == 1, messages
    assert messages[0].startswith(location + ": "), messages
    assert "non-finite" in messages[0], messages


# --- 2: several non-finite numbers, in the catalog's order --------------------


def test_several_non_finite_numbers_give_one_message_each_in_catalog_order() -> None:
    value = {"a": NAN, "b": [INF, -INF]}
    messages = validate_schema(SEVERAL_SCHEMA, value)

    assert len(messages) == 3, messages
    for message, location in zip(messages, ["root.a", "root.b[0]", "root.b[1]"], strict=True):
        assert message.startswith(location + ": "), messages
        assert "non-finite" in message, messages
    assert _catalog_records(SEVERAL_SCHEMA, value) == [
        "/a: non-finite",
        "/b/0: non-finite",
        "/b/1: non-finite",
    ]


# --- 3: non-finite numbers are the whole result --------------------------------


def test_a_non_finite_number_hides_other_schema_errors() -> None:
    messages = validate_schema(MIXED_SCHEMA, {"x": NAN, "y": "text"})

    assert len(messages) == 1, messages
    assert messages[0].startswith("root.x: "), messages
    assert "non-finite" in messages[0], messages


# --- 4: the details agree with validate_schema and with the catalog -----------


@pytest.mark.parametrize(("schema", "value"), _all_cases())
def test_validate_schema_details_matches_validate_schema_and_the_catalog(
    schema: dict[str, Any], value: Any
) -> None:
    messages, recorded = validate_schema_details(schema, value)

    assert messages == validate_schema(schema, value)
    assert recorded == _catalog_records(schema, value)
    assert recorded, "a non-finite number is recorded"
    for entry in recorded:
        assert "chosen" not in entry, entry


@PLACEMENT
@NON_FINITE
def test_the_record_is_the_catalogs_text(placement: str, number: float) -> None:
    schema, build, _, record = PLACEMENTS[placement]
    _, recorded = validate_schema_details(schema, build(number))

    assert recorded == [record]


# --- 5: genesis.providers.validate_schema delegates ---------------------------


@PLACEMENT
@NON_FINITE
def test_providers_validate_schema_refuses_as_the_standalone_function(
    placement: str, number: float
) -> None:
    from genesis.providers import validate_schema as providers_validate_schema

    schema, build, location, _ = PLACEMENTS[placement]
    value = build(number)
    messages = providers_validate_schema(schema, value)

    assert messages == validate_schema(schema, value)
    assert len(messages) == 1 and messages[0].startswith(location + ": "), messages


# --- 6, 7: an invocation without a catalog refuses and repairs ----------------


class ScriptedProvider:
    """Replies with the scripted values in turn and remembers every request."""

    provider = "scripted"

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.requests: list[ProviderRequest] = []

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        index = min(len(self.requests), len(self._responses) - 1)
        self.requests.append(request)
        value = self._responses[index]
        return ProviderResponse(
            json.dumps(value),
            self.provider,
            request.model,
            f"req-{len(self.requests)}",
            parsed=value,
            usage={"prompt_tokens": 10, "completion_tokens": 3},
        )


def _executor(provider: ScriptedProvider) -> ProviderExecutor:
    return ProviderExecutor(
        provider,
        model="m",
        prompt_template="[user]\n{context}",
        output_schema=DECLARED_X,
        max_repairs=1,
    )


def _invocation() -> Any:
    from genesis.runtime import ProcessInvocation

    return ProcessInvocation("i1", "r1", "p1", context={"topic": "weather"})


def test_an_invocation_without_a_catalog_repairs_a_nan_reply() -> None:
    provider = ScriptedProvider([{"x": NAN}, {"x": 1.5}])
    result = _executor(provider).execute(_invocation())

    assert result.status == "succeeded"
    assert result.metadata["repair_count"] == 1
    first, second = result.metadata["provider_attempts"]
    assert list(first["validation_errors"]) == ["/x: non-finite"]
    assert not second.get("validation_errors")

    assert len(provider.requests) == 2
    (expected,) = validate_schema(DECLARED_X, {"x": NAN})
    assert expected.startswith("root.x: ") and "non-finite" in expected
    assert expected in provider.requests[1].prompt


def test_an_invocation_without_a_catalog_fails_when_nan_persists() -> None:
    provider = ScriptedProvider([{"x": NAN}, {"x": NAN}])
    result = _executor(provider).execute(_invocation())

    assert result.status == "failed"
    assert result.metadata["code"] == "OUTPUT_VALIDATION_FAILED"
    assert result.metadata["schema_valid"] is False
    first, second = result.metadata["provider_attempts"]
    assert list(first["validation_errors"]) == ["/x: non-finite"]
    assert list(second["validation_errors"]) == ["/x: non-finite"]


# --- 8: finite values are unchanged -------------------------------------------


@pytest.mark.parametrize("number", [1e308, -0.0, 0.0], ids=["1e308", "neg-zero", "zero"])
def test_finite_edge_numbers_validate(number: float) -> None:
    assert math.isfinite(number)
    assert validate_schema({"type": "number"}, number) == []
    assert validate_schema_details({"type": "number"}, number) == ([], [])


def test_a_bool_is_not_a_number_as_today() -> None:
    assert validate_schema({"type": "number"}, True) == ["root: expected number, got bool"]


def test_a_string_is_not_a_number_as_today() -> None:
    assert validate_schema({"type": "number"}, "abc") == ["root: expected number, got str"]
