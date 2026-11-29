"""A provider may fall back to a given value for a parameter GENESIS added.

Issue #76 (first part of ``elicitation-schema-enforced``, pilot finding 7):
``OpenAICompatibleProvider`` gains an opt-in, per-instance mapping
``parameter_fallbacks`` from a key of ``added_parameters`` to a fallback
value. On the one generic-400 retry for an added parameter, a provider with a
fallback sends that value in place of dropping the parameter, and records the
parameter in ``degraded_parameters``. A provider without a fallback behaves as
before (#74).

Every case constructs the real provider and calls ``generate`` against a faked
``providers._OPENER.open`` that captures each request's JSON body, as
``tests/test_study_schema_request.py`` does. Retry waits are made zero.
"""

from __future__ import annotations

import io
import json
import re
import urllib.error
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.providers import OpenAICompatibleProvider, ProviderRequest

KEY_ENV = "GENESIS_PARAMETER_FALLBACK_TEST_API_KEY"
SRC = Path(__file__).resolve().parent.parent / "src"


def _gemini_400(status: str = "INVALID_ARGUMENT") -> bytes:
    return json.dumps(
        [{"error": {"code": 400, "message": "Invalid JSON payload received.", "status": status}}]
    ).encode()


GEMINI_400 = _gemini_400()
UNSUPPORTED_RESPONSE_FORMAT_400 = json.dumps(
    {
        "error": {
            "message": "Unsupported parameter: 'response_format' is not supported with this model.",
            "type": "invalid_request_error",
            "param": "response_format",
            "code": "unsupported_parameter",
        }
    }
).encode()
UNSUPPORTED_TEMPERATURE_400 = json.dumps(
    {
        "error": {
            "message": "Unsupported parameter: 'temperature' is not supported with this model.",
            "type": "invalid_request_error",
            "param": "temperature",
            "code": "unsupported_parameter",
        }
    }
).encode()
SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "AssistantEvaluation",
        "schema": {
            "type": "object",
            "properties": {
                "proposed_status": {
                    "type": "string",
                    "enum": ["unresolved", "partial", "complete", "not_applicable"],
                }
            },
            "required": ["proposed_status"],
        },
    },
}
JSON_OBJECT = {"type": "json_object"}
VALID = '{"proposed_status": "complete"}'


class _Response:
    status = 200

    def __init__(self, content: str) -> None:
        self._body = json.dumps(
            {
                "id": "chatcmpl-fallback",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            }
        ).encode()

    def read(self, amt: int | None = None) -> bytes:
        return self._body if amt is None else self._body[:amt]

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


Step = str | tuple[int, bytes]


def _opener(monkeypatch: pytest.MonkeyPatch, steps: Sequence[Step]) -> list[dict[str, Any]]:
    """Answer each request with the next step; the last step repeats.

    A ``str`` step is a 200 reply with that content; an ``(status, body)``
    step is an ``HTTPError``. Returns the captured request bodies.
    """
    monkeypatch.setenv(KEY_ENV, "test-key")
    monkeypatch.setattr(providers, "retry_wait", lambda *_args, **_kwargs: 0.0)
    bodies: list[dict[str, Any]] = []

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        bodies.append(json.loads(request.data or b"{}"))
        step = steps[min(len(bodies), len(steps)) - 1]
        if isinstance(step, str):
            return _Response(step)
        status, body = step
        raise urllib.error.HTTPError(
            request.full_url,
            status,
            "Refused",
            None,  # type: ignore[arg-type]
            io.BytesIO(body),
        )

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return bodies


def _provider(**kwargs: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        model="fallback-model-v1",
        api_key_env=KEY_ENV,
        **kwargs,
    )


def _with_fallback(**kwargs: Any) -> OpenAICompatibleProvider:
    return _provider(
        added_parameters={"response_format"},
        parameter_fallbacks={"response_format": dict(JSON_OBJECT)},
        **kwargs,
    )


def _request(**parameters: Any) -> ProviderRequest:
    return ProviderRequest(
        model="fallback-model-v1",
        prompt="Evaluate the checklist item.",
        parameters={"temperature": 0, "response_format": SCHEMA_FORMAT, **parameters},
    )


def _first_body() -> dict[str, Any]:
    return {
        "model": "fallback-model-v1",
        "messages": [{"role": "user", "content": "Evaluate the checklist item."}],
        "temperature": 0,
        "response_format": SCHEMA_FORMAT,
    }


def _replaced(body: dict[str, Any], value: Any) -> dict[str, Any]:
    return {**body, "response_format": value}


def _without_format(body: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in body.items() if key != "response_format"}


# -- Criteria 1 to 4: the fallback is sent in place of the dropped parameter --


def test_generic_400_retries_once_with_the_fallback_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = _opener(monkeypatch, [(400, GEMINI_400), VALID])

    response = _with_fallback().generate(_request())

    assert len(bodies) == 2
    assert bodies[0] == _first_body()
    assert bodies[1] == _replaced(bodies[0], JSON_OBJECT)
    assert response.metadata["degraded_parameters"] == ["response_format"]
    assert "retries" not in response.metadata
    assert response.parsed == {"proposed_status": "complete"}


def test_transient_503_then_generic_400_then_the_fallback_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = _opener(monkeypatch, [(503, b"{}"), (400, GEMINI_400), VALID])

    response = _with_fallback().generate(_request())

    assert len(bodies) == 3
    assert bodies[0] == _first_body()
    assert bodies[1] == bodies[0]
    assert bodies[2] == _replaced(bodies[0], JSON_OBJECT)
    assert response.metadata["degraded_parameters"] == ["response_format"]
    retries = response.metadata["retries"]
    assert [entry["status"] for entry in retries] == [503]


def test_fallback_rejected_too_fails_with_the_second_response_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    second = _gemini_400("FAILED_PRECONDITION")
    bodies = _opener(monkeypatch, [(400, GEMINI_400), (400, second), VALID])

    with pytest.raises(ValueError) as caught:
        _with_fallback().generate(_request())

    assert len(bodies) == 2
    assert bodies[1] == _replaced(bodies[0], JSON_OBJECT)
    message = str(caught.value)
    assert message == "PROVIDER_HTTP: provider returned HTTP 400 FAILED_PRECONDITION"
    assert "INVALID_ARGUMENT" not in message
    assert "Invalid JSON payload" not in message


def test_fallback_is_copied_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _opener(monkeypatch, [(400, GEMINI_400), VALID])
    fallbacks: dict[str, Any] = {"response_format": dict(JSON_OBJECT)}
    provider = _provider(added_parameters={"response_format"}, parameter_fallbacks=fallbacks)
    fallbacks["response_format"] = {"type": "text"}
    fallbacks["temperature"] = 1

    response = provider.generate(_request())

    assert len(bodies) == 2
    assert bodies[1] == _replaced(bodies[0], JSON_OBJECT)
    assert response.metadata["degraded_parameters"] == ["response_format"]


def test_fallback_key_outside_added_parameters_is_refused() -> None:
    with pytest.raises(ValueError):
        _provider(
            added_parameters={"max_tokens"},
            parameter_fallbacks={"response_format": dict(JSON_OBJECT)},
        )
    with pytest.raises(ValueError):
        _provider(parameter_fallbacks={"response_format": dict(JSON_OBJECT)})


# -- Criteria 5 to 9: everything else is unchanged ---------------------------


def test_without_a_fallback_the_generic_400_drops_the_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = _opener(monkeypatch, [(400, GEMINI_400), VALID])

    response = _provider(added_parameters={"response_format"}).generate(_request())

    assert len(bodies) == 2
    assert bodies[0] == _first_body()
    assert bodies[1] == _without_format(bodies[0])
    assert response.metadata["degraded_parameters"] == ["response_format"]


def test_unsupported_parameter_repair_takes_precedence_over_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = _opener(monkeypatch, [(400, UNSUPPORTED_RESPONSE_FORMAT_400), VALID])

    response = _with_fallback().generate(_request())

    assert len(bodies) == 2
    assert bodies[1] == _without_format(bodies[0])
    assert response.metadata["degraded_parameters"] == ["response_format"]


def test_fallback_retry_is_not_repaired_again(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _opener(monkeypatch, [(400, GEMINI_400), (400, UNSUPPORTED_TEMPERATURE_400), VALID])

    with pytest.raises(ValueError) as caught:
        _with_fallback().generate(_request())

    assert len(bodies) == 2
    assert bodies[1] == _replaced(bodies[0], JSON_OBJECT)
    assert str(caught.value) == (
        "PROVIDER_HTTP: provider returned HTTP 400 unsupported_parameter invalid_request_error"
    )


def test_explicit_format_is_not_retried_by_a_provider_with_other_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = _opener(monkeypatch, [(400, GEMINI_400), VALID])
    provider = _provider(added_parameters={"max_tokens"}, parameter_fallbacks={"max_tokens": 256})

    with pytest.raises(ValueError) as caught:
        provider.generate(_request())

    assert len(bodies) == 1
    assert bodies[0] == _first_body()
    assert str(caught.value) == "PROVIDER_HTTP: provider returned HTTP 400 INVALID_ARGUMENT"


def _provider_calls_in_src() -> list[tuple[Path, str, str]]:
    """Each ``OpenAICompatibleProvider(...)`` call under ``src/``.

    Returns the file, the name of the enclosing function (the nearest
    preceding module-level function or method), and the call's arguments up
    to its matching close parenthesis.
    """
    calls = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text()
        definitions = [
            (found.start(), found.group(1))
            for found in re.finditer(r"^(?:    )?def (\w+)\(", text, re.MULTILINE)
        ]
        for match in re.finditer(r"OpenAICompatibleProvider\(", text):
            enclosing = ""
            for start, name in definitions:
                if start < match.start():
                    enclosing = name
            window = text[match.end() : match.end() + 2000]
            depth = 1
            end = 0
            for index, char in enumerate(window):
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        end = index
                        break
            calls.append((path, enclosing, window[:end]))
    assert calls, "no OpenAICompatibleProvider(...) call found under src/"
    return calls


def test_the_elicitation_provider_passes_parameter_fallbacks() -> None:
    """Issue #78 (criterion 11a): the assistant's provider is the one caller."""
    elicitation = [
        (path, arguments)
        for path, enclosing, arguments in _provider_calls_in_src()
        if path.name == "service.py" and enclosing == "_elicitation_provider"
    ]
    assert len(elicitation) == 1
    assert "parameter_fallbacks" in elicitation[0][1]


def test_no_other_caller_in_src_passes_parameter_fallbacks() -> None:
    """Issue #78 (criterion 11a): every other construction site passes none."""
    others = [
        (path, enclosing, arguments)
        for path, enclosing, arguments in _provider_calls_in_src()
        if not (path.name == "service.py" and enclosing == "_elicitation_provider")
    ]
    names = {enclosing for path, enclosing, _ in others if path.name == "service.py"}
    assert {"test_model_profile", "draft_from_model", "_build_executors"} <= names
    for path, enclosing, arguments in others:
        assert "parameter_fallbacks" not in arguments, (path, enclosing)
        assert "fallback" not in arguments, (path, enclosing)
