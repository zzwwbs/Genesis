"""A refused call names the provider's short error codes, and a key rejected as 400 pauses.

Gemini's OpenAI-compatible endpoint answers with a one-element list body whose
meaning is in the upper-case ``status`` and in ``details[].reason``. Only an
object's lower-case ``code`` or ``type`` was read, so the ledger got a bare
``HTTP 400``; and a wrong key, sent as HTTP 400 with the reason
``API_KEY_INVALID``, failed the run instead of pausing it (pilot finding 4).

Every case drives the real ``OpenAICompatibleProvider`` against a faked opener
and a recorded body shape from ``tests/fixtures/provider_errors/``, and the
real error into the real ``provider_pause_reason``.
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.provider_errors import provider_pause_reason
from genesis.providers import OpenAICompatibleProvider, ProviderRequest
from tests.test_run_interruption import _service

FIXTURES = Path(__file__).parent / "fixtures" / "provider_errors"
KEY = "AIza-NOT-A-REAL-KEY"
PROMPT = "Rate the private study vignette 7731 from 1 to 7"
BARE_400 = "PROVIDER_HTTP: provider returned HTTP 400"


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _json_fixture(name: str) -> Any:
    return json.loads(_fixture(name))


def _forbidden(name: str) -> list[str]:
    """What the body holds beyond tokens: none of it may be recorded."""
    strings = [KEY, PROMPT]
    if name.endswith(".json"):
        body = _json_fixture(name)
        error = (body[0] if isinstance(body, list) else body)["error"]
        strings.append(error["message"])
        for detail in error.get("details", []):
            if "message" in detail:
                strings.append(detail["message"])
            strings.extend(str(value) for value in detail.get("metadata", {}).values())
    else:
        strings += ["Access denied", "browser's signature", "Python-urllib", "8e1f2a3b4c5d6e7f"]
    return strings


def _refusing_opener(status: int, body: bytes) -> Any:
    calls: list[Any] = []

    def fake_open(request: Any, timeout: float) -> Any:
        calls.append(request)
        raise urllib.error.HTTPError(
            request.full_url,
            status,
            "Refused",
            None,
            io.BytesIO(body),  # type: ignore[arg-type]
        )

    fake_open.calls = calls  # type: ignore[attr-defined]
    return fake_open


def _provider() -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url="https://provider.example/v1",
        model="test-model",
        api_key_env="GENESIS_UNUSED_KEY_ENV",
        api_key=KEY,
        max_retries=0,
        backoff_base=0,
    )


def _refused(monkeypatch: pytest.MonkeyPatch, status: int, body: bytes) -> ValueError:
    """The error the real provider raises for this refusal."""
    monkeypatch.setattr(providers._OPENER, "open", _refusing_opener(status, body))
    with pytest.raises(ValueError) as caught:
        _provider().generate(ProviderRequest(model="test-model", prompt=PROMPT))
    assert str(caught.value).startswith(f"PROVIDER_HTTP: provider returned HTTP {status}")
    return caught.value


def _error_body(error: dict[str, Any]) -> bytes:
    return json.dumps([{"error": error}]).encode()


# -- Criteria 1 and 2: list bodies are read for their code ---------------------


def test_a_gemini_bad_request_names_its_status(monkeypatch: pytest.MonkeyPatch) -> None:
    error = _refused(monkeypatch, 400, _fixture("gemini_bad_request.json"))
    assert str(error) != BARE_400
    assert "INVALID_ARGUMENT" in str(error)


def test_a_gemini_rejected_key_names_its_status_and_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _refused(monkeypatch, 400, _fixture("gemini_rejected_key.json"))
    assert "INVALID_ARGUMENT" in str(error)
    assert "API_KEY_INVALID" in str(error)


# -- Criterion 3: an object body as before; bodies that give no token ----------


def test_an_openai_style_object_still_gives_its_code_or_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = str(_refused(monkeypatch, 400, _fixture("openai_object.json")))
    assert "unsupported_value" in message or "invalid_request_error" in message


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"upstream exploded <b>badly</b>", id="not-json"),
        pytest.param(b"", id="empty"),
        pytest.param(
            json.dumps(
                [
                    {"error": {"status": "INVALID_ARGUMENT", "code": "first_code"}},
                    {"error": {"status": "PERMISSION_DENIED", "code": "second_code"}},
                ]
            ).encode(),
            id="list-of-two",
        ),
        pytest.param(json.dumps(["INVALID_ARGUMENT"]).encode(), id="list-of-non-object"),
        pytest.param(
            json.dumps(
                {
                    "error": {
                        "code": "has space",
                        "type": "1starts_with_digit",
                        "status": "x" * 65,
                        "details": [{"reason": "dash-in-it"}],
                    }
                }
            ).encode(),
            id="object-no-token-shape",
        ),
        pytest.param(
            _error_body(
                {
                    "code": "has space",
                    "type": "1starts_with_digit",
                    "status": "x" * 65,
                    "details": [{"reason": "dash-in-it"}],
                }
            ),
            id="list-no-token-shape",
        ),
    ],
)
def test_a_body_without_a_token_gives_the_bare_status(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    assert str(_refused(monkeypatch, 400, body)) == BARE_400


# -- Criterion 4: the token shape and fields; nothing else of any fixture ------


@pytest.mark.parametrize(
    ("error", "token"),
    [
        pytest.param({"type": "INVALID_REQUEST"}, "INVALID_REQUEST", id="upper-case-type"),
        pytest.param({"code": "Quota9Exceeded"}, "Quota9Exceeded", id="mixed-case-digit-code"),
        pytest.param({"code": 400, "status": "NOT_FOUND"}, "NOT_FOUND", id="status"),
        pytest.param(
            {"code": 400, "details": [{"@type": "x", "reason": "RATE_LIMIT_EXCEEDED"}]},
            "RATE_LIMIT_EXCEEDED",
            id="details-reason",
        ),
    ],
)
def test_a_token_of_the_shape_in_a_named_field_is_recorded(
    monkeypatch: pytest.MonkeyPatch, error: dict[str, Any], token: str
) -> None:
    assert token in str(_refused(monkeypatch, 400, _error_body(error)))


@pytest.mark.parametrize(
    ("error", "value"),
    [
        pytest.param(
            {"code": "_leading_underscore"}, "_leading_underscore", id="leading-underscore"
        ),
        pytest.param({"type": "a" * 65}, "a" * 65, id="sixty-five-characters"),
        pytest.param({"code": 400, "param": "SomeParam"}, "SomeParam", id="param-field"),
        pytest.param(
            {"code": 400, "reason": "TopLevelReason"}, "TopLevelReason", id="error-reason"
        ),
        pytest.param(
            {"code": 400, "details": [{"domain": "SomeDomain", "locale": "enUS"}]},
            "SomeDomain",
            id="details-other-field",
        ),
    ],
)
def test_a_value_outside_the_shape_or_fields_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch, error: dict[str, Any], value: str
) -> None:
    body = json.dumps({"error": error}).encode()
    assert value not in str(_refused(monkeypatch, 400, body))


@pytest.mark.parametrize(
    ("name", "status", "pauses"),
    [
        ("gemini_bad_request.json", 400, False),
        ("gemini_rejected_key.json", 400, True),
        ("openai_object.json", 400, False),
        ("cloudflare_1010.html", 403, True),
    ],
)
def test_no_fixture_puts_its_free_text_in_the_error_or_pause_reason(
    monkeypatch: pytest.MonkeyPatch, name: str, status: int, pauses: bool
) -> None:
    error = _refused(monkeypatch, status, _fixture(name))
    for text in _forbidden(name):
        assert text not in str(error), text
    reason = provider_pause_reason(error)
    if not pauses:
        assert reason is None
        return
    assert reason is not None
    for text in _forbidden(name):
        assert text not in reason["error"], text


def test_the_fixtures_hold_no_real_key() -> None:
    for path in FIXTURES.iterdir():
        text = path.read_text()
        assert "AIza" not in text.replace(KEY, ""), path.name


# -- Criterion 5: a token-shaped echo is kept out by field, not by meaning -----


def test_a_token_shaped_echo_outside_the_named_fields_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _error_body(
        {
            "code": 400,
            "message": "PrivateStudyPrompt",
            "status": "INVALID_ARGUMENT",
            "metadata": {"echo": "PrivateStudyPrompt"},
            "details": [{"reason": "API_KEY_INVALID", "metadata": {"echo": "PrivateStudyPrompt"}}],
        }
    )
    error = _refused(monkeypatch, 400, body)
    assert "PrivateStudyPrompt" not in str(error)
    reason = provider_pause_reason(error)
    assert reason is not None and "PrivateStudyPrompt" not in reason["error"]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param({"code": 400, "details": [{"reason": "PrivateStudyPrompt"}]}, id="reason"),
        pytest.param({"code": 400, "status": "PrivateStudyPrompt"}, id="status"),
    ],
)
def test_a_token_shaped_echo_in_a_named_field_is_recorded(
    monkeypatch: pytest.MonkeyPatch, error: dict[str, Any]
) -> None:
    assert "PrivateStudyPrompt" in str(_refused(monkeypatch, 400, _error_body(error)))


# -- Criteria 6 and 7: a key rejected as 400 pauses, and nothing else does -----


def test_a_key_rejected_as_400_pauses_as_a_rejected_key(monkeypatch: pytest.MonkeyPatch) -> None:
    error = _refused(monkeypatch, 400, _fixture("gemini_rejected_key.json"))
    reason = provider_pause_reason(error)
    assert reason is not None
    assert reason["kind"] == "provider_auth"
    assert reason["status"] == 400
    assert "400" in reason["error"]
    assert "API_KEY_INVALID" in reason["error"]
    for text in _forbidden("gemini_rejected_key.json"):
        assert text not in reason["error"], text


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_fixture("gemini_bad_request.json"), id="gemini-bad-request"),
        pytest.param(_fixture("openai_object.json"), id="openai-object"),
        pytest.param(
            _error_body({"code": "API_KEY_INVALID", "status": "INVALID_ARGUMENT"}), id="as-code"
        ),
        pytest.param(
            _error_body({"code": 400, "type": "API_KEY_INVALID", "status": "INVALID_ARGUMENT"}),
            id="as-type",
        ),
        pytest.param(
            _error_body(
                {"code": 400, "message": "API_KEY_INVALID: bad key", "status": "INVALID_ARGUMENT"}
            ),
            id="in-message",
        ),
        pytest.param(
            json.dumps({"error": {"code": "API_KEY_INVALID"}}).encode(), id="object-as-code"
        ),
    ],
)
def test_any_other_400_does_not_pause(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    assert provider_pause_reason(_refused(monkeypatch, 400, body)) is None


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize(
    "name",
    [
        "gemini_bad_request.json",
        "gemini_rejected_key.json",
        "openai_object.json",
        "cloudflare_1010.html",
    ],
)
def test_401_and_403_still_pause_as_a_rejected_key(
    monkeypatch: pytest.MonkeyPatch, status: int, name: str
) -> None:
    reason = provider_pause_reason(_refused(monkeypatch, status, _fixture(name)))
    assert reason is not None
    assert reason["kind"] == "provider_auth"
    assert reason["status"] == status


# -- Criteria 8 and 9: what the run does, and what it records ------------------


def _calling_provider_at(phase: int) -> Any:
    """A tick whose phase ``phase`` makes the real provider call."""

    def tick(invocation: Any) -> dict[str, Any]:
        if invocation.phase == phase:
            _provider().generate(ProviderRequest(model="test-model", prompt=PROMPT))
        return {}

    return tick


def _recorded(service: Any) -> str:
    """Everything the service returns about the run, as one text."""
    return json.dumps(
        {
            "run": service.get_run("run"),
            "trace": service.trace_run("run"),
            "artifacts": service.artifacts_for_run("run"),
        },
        default=str,
    )


def test_a_rejected_key_sent_as_400_pauses_the_run_and_resume_completes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        providers._OPENER, "open", _refusing_opener(400, _fixture("gemini_rejected_key.json"))
    )
    service = _service(tmp_path)
    try:
        paused = service.execute_run("run", executor_overrides={"tick": _calling_provider_at(2)})
        assert paused["status"] == "paused"
        reason = service.get_run("run")["executions"][-1]["paused_by"]
        assert reason["kind"] == "provider_auth" and reason["status"] == 400
        assert reason["process_id"] == "tick" and reason["phase"] == 2
        # The call that could not be served is not a failure of the process.
        kinds = [(e["phase"], e["kind"]) for e in service.trace_run("run", evidence=False)]
        assert kinds == [(1, "process_completed")]
        recorded = _recorded(service)
        for text in _forbidden("gemini_rejected_key.json"):
            assert text not in reason["error"], text
            assert text not in recorded, text
        done = service.resume_run("run")
        assert done["status"] == "completed"
        phases = [e["phase"] for e in service.trace_run("run", evidence=False)]
        assert phases == [1, 2, 3, 4]
    finally:
        service.close()


def test_a_gemini_bad_request_fails_the_run_with_its_status_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        providers._OPENER, "open", _refusing_opener(400, _fixture("gemini_bad_request.json"))
    )
    service = _service(tmp_path)
    try:
        with pytest.raises(ValueError, match="PROVIDER_HTTP"):
            service.execute_run("run", executor_overrides={"tick": _calling_provider_at(2)})
        assert service.get_run("run")["status"] == "failed"
        failed = [e for e in service.trace_run("run") if e["kind"] == "process_failed"]
        assert len(failed) == 1
        assert failed[0]["phase"] == 2
        assert "INVALID_ARGUMENT" in failed[0]["error"]
        recorded = _recorded(service)
        for text in _forbidden("gemini_bad_request.json"):
            assert text not in failed[0]["error"], text
            assert text not in recorded, text
    finally:
        service.close()


def test_a_400_with_the_key_reason_only_as_its_code_still_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = _error_body({"code": "API_KEY_INVALID", "status": "INVALID_ARGUMENT"})
    monkeypatch.setattr(providers._OPENER, "open", _refusing_opener(400, body))
    service = _service(tmp_path)
    try:
        with pytest.raises(ValueError, match="PROVIDER_HTTP"):
            service.execute_run("run", executor_overrides={"tick": _calling_provider_at(2)})
        assert service.get_run("run")["status"] == "failed"
    finally:
        service.close()
