"""A study model that declares ``structured-output`` is sent its output schema.

Issue #74 (pilot finding 2, second part of ``structured-output-requested``):
a ``generative`` or ``semantic-evaluator`` process bound to an
``openai-compatible`` profile, whose compiled model declares the capability
``structured-output`` and whose output has a schema, sends that schema as
``response_format`` ``json_schema`` on every request. A provider that answers
HTTP 400 is retried once without it, and the downgrade is recorded in
``degraded_parameters``. Every other request is unchanged.

Every case goes through ``GenesisService`` with the real
``OpenAICompatibleProvider`` against a faked ``providers._OPENER.open`` that
captures each request's JSON body, as ``tests/test_fenced_json_reply.py``
does. Retry waits are made zero so nothing sleeps.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.replay import ReplayMode
from genesis.service import GenesisService

KEY_ENV = "GENESIS_SCHEMA_REQUEST_TEST_API_KEY"
FIXTURES = Path(__file__).parent / "fixtures" / "provider_errors"
GEMINI_400 = json.dumps(
    [
        {
            "error": {
                "code": 400,
                "message": "Invalid JSON payload received.",
                "status": "INVALID_ARGUMENT",
            }
        }
    ]
).encode()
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
OTHER_400 = (FIXTURES / "openai_object.json").read_bytes()
REJECTED_KEY_400 = (FIXTURES / "gemini_rejected_key.json").read_bytes()
VALID = '{"text": "x"}'
PROMPT_BODY = [{"role": "user", "content": "Answer briefly using this context: {}"}]
EXPLICIT_FORMAT = {"type": "json_object"}
SCHEMA_YAML = "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
LONG_SCHEMA_ID = (
    "answer-schema-with-a-deliberately-long-identifier-that-runs-well-past-sixty-four-characters"
)


class _Response:
    status = 200

    def __init__(self, content: str) -> None:
        self._body = json.dumps(
            {
                "id": "chatcmpl-schema",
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


def _study(
    workspace: Path,
    *,
    mode: str = "generative",
    capabilities: Sequence[str] | None = ("structured-output",),
    schema_id: str | None = "answer",
    profile_parameters: dict[str, Any] | None = None,
    model_parameters: dict[str, Any] | None = None,
) -> GenesisService:
    """One process ``respond`` bound to an openai-compatible local profile; run ``run``."""
    service = GenesisService(workspace)
    service.create_model_profile(
        {
            "id": "schema-model",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "schema-model-v1",
            "api_key_env": KEY_ENV,
            "parameters": profile_parameters or {"temperature": 0},
        }
    )
    model: dict[str, Any] = {
        "id": "schema-model",
        "provider": "openai-compatible",
        "model": "schema-model-v1",
        "parameters": model_parameters or {"temperature": 0},
    }
    if capabilities is not None:
        model["capabilities"] = list(capabilities)
    output: dict[str, Any] = {"artifact_type": "response"}
    if schema_id is not None:
        output["schema_ref"] = schema_id
    draft = service.create_specification(
        {
            "id": "schema-study",
            "title": "Schema study",
            "models": [model],
            "processes": [
                {
                    "id": "respond",
                    "openness_rationale": "Use the model to produce a bounded response.",
                    "closure_rationale": "the response form is part of the phenomenon studied",
                    "executor": {"mode": mode, "model_profile": "schema-model"},
                    "context_policy": "private",
                    "prompt_ref": "respond",
                    "outputs": [output],
                }
            ],
            "artifacts": [{"id": schema_id or "answer", "artifact_type": "text"}],
            "prompts": {"respond": "Answer briefly using this context: {context}"},
        }
    )
    if schema_id is not None:
        schema_dir = workspace / ".genesis/specifications/schema-study/schemas"
        schema_dir.mkdir(parents=True, exist_ok=True)
        (schema_dir / f"{schema_id}.yaml").write_text(SCHEMA_YAML)
    revised = service.update_specification(
        "schema-study", {"description": "with schema"}, draft["version"]
    )
    approved = service.approve_specification("schema-study", revised["version"], "researcher")
    assert approved["status"] == "approved"
    compiled = service.compile_study(None, "builds/schema-study", specification_id="schema-study")
    service.create_run({"id": "run", "study_id": "schema-study", "build": compiled["path"]})
    return service


def _catalog_schema(workspace: Path, schema_id: str) -> Any:
    catalog = json.loads((workspace / "builds/schema-study/schemas.json").read_text())
    return catalog[schema_id]


def _expected_format(workspace: Path, schema_id: str = "answer") -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_id[:64],
            "schema": _catalog_schema(workspace, schema_id),
        },
    }


def _plain_body(**extra: Any) -> dict[str, Any]:
    """The body sent today for this study's first request."""
    return {"model": "schema-model-v1", "messages": PROMPT_BODY, "temperature": 0, **extra}


def _without_format(body: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in body.items() if key != "response_format"}


def _completed_metadata(service: GenesisService, run_id: str = "run") -> dict[str, Any]:
    completed = [
        event
        for event in service.trace_run(run_id)
        if event.get("kind") == "process_completed" and event.get("process_id") == "respond"
    ]
    assert completed, "the respond process did not complete"
    metadata: dict[str, Any] = completed[-1]["metadata"]
    return metadata


def _final_state_digest(service: GenesisService, run_id: str) -> str:
    latest = service.persistence.latest_state(run_id)
    assert latest is not None
    return hashlib.sha256(latest[1]).hexdigest()


def _run_error(service: GenesisService) -> str:
    with pytest.raises(ValueError) as caught:
        service.execute_run("run")
    return str(caught.value)


# -- Criteria 1 to 4: the schema is requested --------------------------------


def test_a_structured_output_model_is_sent_its_output_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, [VALID])
    workspace = tmp_path / "workspace"
    service = _study(workspace)

    result = service.execute_run("run")

    assert len(bodies) == 1
    expected = _expected_format(workspace)
    assert bodies[0].get("response_format") == expected
    assert "strict" not in bodies[0]["response_format"]["json_schema"]
    assert bodies[0] == _plain_body(response_format=expected)
    assert result["status"] == "completed"
    assert _completed_metadata(service)["parameters"].get("response_format") == expected


def test_a_schema_repair_request_carries_the_same_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, ['{"wrong": 1}', VALID])
    workspace = tmp_path / "workspace"
    service = _study(workspace)

    result = service.execute_run("run")

    assert len(bodies) == 2, "the first reply fails the schema, so one repair is sent"
    expected = _expected_format(workspace)
    assert bodies[0].get("response_format") == expected
    assert bodies[1].get("response_format") == expected
    assert result["status"] == "completed"


def test_a_semantic_evaluator_is_sent_its_output_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, [VALID])
    workspace = tmp_path / "workspace"
    service = _study(workspace, mode="semantic-evaluator")

    result = service.execute_run("run")

    assert len(bodies) == 1
    assert bodies[0].get("response_format") == _expected_format(workspace)
    assert result["status"] == "completed"


def test_a_schema_name_longer_than_64_characters_is_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len(LONG_SCHEMA_ID) > 64
    bodies = _opener(monkeypatch, [VALID])
    workspace = tmp_path / "workspace"
    service = _study(workspace, schema_id=LONG_SCHEMA_ID)

    service.execute_run("run")

    sent = bodies[0].get("response_format")
    assert sent is not None, "no response_format was sent"
    assert sent["json_schema"]["name"] == LONG_SCHEMA_ID[:64]
    assert sent == _expected_format(workspace, LONG_SCHEMA_ID)


# -- Criteria 5 to 7: any other request is unchanged (pins) ------------------


@pytest.mark.parametrize("source", ["package", "profile"])
def test_an_explicit_response_format_is_sent_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    bodies = _opener(monkeypatch, [VALID])
    explicit = {"temperature": 0, "response_format": EXPLICIT_FORMAT}
    # A local profile may not add a key its package model does not set
    # (MODEL_PROFILE_DRIFT), so the profile case sets it in both.
    service = _study(
        tmp_path / "workspace",
        profile_parameters=explicit if source == "profile" else None,
        model_parameters=explicit,
    )

    result = service.execute_run("run")

    assert bodies == [_plain_body(response_format=EXPLICIT_FORMAT)]
    assert result["status"] == "completed"


@pytest.mark.parametrize(
    ("capabilities", "schema_id"),
    [
        pytest.param(None, "answer", id="no-capabilities"),
        pytest.param(("structured_output",), "answer", id="underscore-capability"),
    ],
)
# A generative process with no bound output schema cannot be built through
# GenesisService: the compiler refuses a generative output without a usable
# schema (OUTPUT_SCHEMA_MISSING), and a run refuses an edited build
# (BUILD_INTEGRITY). That boundary case is therefore not driven here.
def test_a_request_outside_the_condition_is_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capabilities: Sequence[str] | None,
    schema_id: str | None,
) -> None:
    bodies = _opener(monkeypatch, [VALID])
    service = _study(tmp_path / "workspace", capabilities=capabilities, schema_id=schema_id)

    result = service.execute_run("run")

    assert bodies == [_plain_body()]
    assert result["status"] == "completed"


@pytest.mark.parametrize(
    ("capabilities", "model_parameters", "expected_body"),
    [
        pytest.param(None, None, _plain_body(), id="no-format"),
        pytest.param(
            ("structured-output",),
            {"temperature": 0, "response_format": EXPLICIT_FORMAT},
            _plain_body(response_format=EXPLICIT_FORMAT),
            id="explicit-format",
        ),
    ],
)
def test_a_generic_400_without_an_added_format_is_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capabilities: Sequence[str] | None,
    model_parameters: dict[str, Any] | None,
    expected_body: dict[str, Any],
) -> None:
    bodies = _opener(monkeypatch, [(400, GEMINI_400), VALID])
    service = _study(
        tmp_path / "workspace", capabilities=capabilities, model_parameters=model_parameters
    )

    error = _run_error(service)

    assert bodies == [expected_body]
    assert error == "PROVIDER_HTTP: provider returned HTTP 400 INVALID_ARGUMENT"


# -- Criteria 9 to 11: a rejection degrades and is recorded ------------------


@pytest.mark.parametrize(
    "rejection",
    [
        pytest.param(GEMINI_400, id="generic-400"),
        pytest.param(UNSUPPORTED_RESPONSE_FORMAT_400, id="unsupported-parameter-400"),
    ],
)
def test_a_rejected_added_format_is_dropped_once_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rejection: bytes
) -> None:
    bodies = _opener(monkeypatch, [(400, rejection), VALID])
    workspace = tmp_path / "workspace"
    service = _study(workspace)

    result = service.execute_run("run")

    assert bodies[0].get("response_format") == _expected_format(workspace)
    assert len(bodies) == 2
    assert bodies[1] == _without_format(bodies[0])
    assert result["status"] == "completed"
    provider_metadata = _completed_metadata(service)["provider_metadata"]
    assert provider_metadata.get("degraded_parameters") == ["response_format"]


def test_a_400_after_a_transient_retry_still_drops_the_added_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, [(503, b""), (400, GEMINI_400), VALID])
    workspace = tmp_path / "workspace"
    service = _study(workspace)

    result = service.execute_run("run")

    expected = _expected_format(workspace)
    assert [body.get("response_format") for body in bodies] == [expected, expected, None]
    assert bodies[2] == _without_format(bodies[0])
    assert result["status"] == "completed"
    provider_metadata = _completed_metadata(service)["provider_metadata"]
    assert [retry["status"] for retry in provider_metadata.get("retries", [])] == [503]
    assert provider_metadata.get("degraded_parameters") == ["response_format"]


def test_a_second_400_fails_with_the_retry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The error the retry's body gives today, from a study that adds no format.
    _opener(monkeypatch, [(400, OTHER_400)])
    today = _run_error(_study(tmp_path / "today", capabilities=None))

    bodies = _opener(monkeypatch, [(400, GEMINI_400), (400, OTHER_400), VALID])
    workspace = tmp_path / "workspace"
    service = _study(workspace)

    error = _run_error(service)

    assert bodies[0].get("response_format") == _expected_format(workspace)
    assert len(bodies) == 2, "no third request is sent"
    assert bodies[1] == _without_format(bodies[0])
    assert error == today
    assert error != "PROVIDER_HTTP: provider returned HTTP 400 INVALID_ARGUMENT"


def test_a_key_rejected_as_400_still_pauses_as_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def pause(service: GenesisService) -> dict[str, Any]:
        result = service.execute_run("run")
        assert result["status"] == "paused"
        paused_by = dict(service.get_run("run")["executions"][-1]["paused_by"])
        paused_by.pop("at", None)
        return paused_by

    today_bodies = _opener(monkeypatch, [(400, REJECTED_KEY_400)])
    today = pause(_study(tmp_path / "today", capabilities=None))
    assert len(today_bodies) == 1
    assert today["kind"] == "provider_auth"

    bodies = _opener(monkeypatch, [(400, REJECTED_KEY_400)])
    workspace = tmp_path / "workspace"
    paused_by = pause(_study(workspace))

    assert bodies[0].get("response_format") == _expected_format(workspace)
    assert len(bodies) == 2, "one retry without the added format, then the call fails"
    assert bodies[1] == _without_format(bodies[0])
    assert paused_by == today


# -- Criterion 12: replay is unchanged ---------------------------------------


def test_a_degraded_run_replays_in_full_without_calling_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, [(400, GEMINI_400), VALID])
    service = _study(tmp_path / "workspace")
    assert service.execute_run("run")["status"] == "completed"
    assert _completed_metadata(service)["provider_metadata"].get("degraded_parameters") == [
        "response_format"
    ]
    source_digest = _final_state_digest(service, "run")
    bodies.clear()

    replay = service.replay_run("run", mode=ReplayMode.FULL)

    assert bodies == [], "a full replay must not call the provider"
    assert service.get_run(replay["run_id"])["status"] == "completed"
    assert _final_state_digest(service, replay["run_id"]) == source_digest
