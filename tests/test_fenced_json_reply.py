"""A reply that is exactly one Markdown-fenced JSON block is read as JSON.

Issue #72 (pilot finding 2, first part of ``structured-output-requested``):
Gemini often wrapped its JSON in a fence of three backticks and ``json``.
``OpenAICompatibleProvider.generate`` parsed a reply only when it started with
``{`` or ``[``, so the fenced reply stayed a string and failed the output
schema. The fence is now recognised on the way into ``json.loads`` only:
``text``, ``raw_response`` and ``raw_response_hash`` stay the reply as
received.

The network is faked as in ``tests/test_llm_component.py``:
``providers._OPENER.open`` is monkeypatched, each request's JSON body is
captured, and providers are built with ``backoff_base=0``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.providers import OpenAICompatibleProvider, ProviderRequest
from genesis.replay import ReplayMode
from genesis.service import GenesisService

KEY_ENV = "GENESIS_FENCED_TEST_API_KEY"
FENCE = "`" * 3
FENCED = f'{FENCE}json\n{{"text": "x"}}\n{FENCE}'


class _Response:
    status = 200

    def __init__(self, content: str) -> None:
        self._body = json.dumps(
            {
                "id": "chatcmpl-fenced",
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


def _opener(monkeypatch: pytest.MonkeyPatch, content: str) -> list[dict[str, Any]]:
    """Fake the opener: every call answers ``content``; returns captured bodies."""
    monkeypatch.setenv(KEY_ENV, "test-key")
    bodies: list[dict[str, Any]] = []

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        bodies.append(json.loads(request.data or b"{}"))
        return _Response(content)

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return bodies


def _generate(monkeypatch: pytest.MonkeyPatch, content: str) -> Any:
    _opener(monkeypatch, content)
    provider = OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        model="test-model",
        api_key_env=KEY_ENV,
        backoff_base=0,
    )
    return provider.generate(ProviderRequest(prompt="answer", model="test-model"))


# -- criterion 1: a fenced reply is read -------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(FENCED, id="json-info"),
        pytest.param(f'{FENCE}\n{{"text": "x"}}\n{FENCE}', id="no-info"),
        pytest.param(f'{FENCE}JSON\n{{"text": "x"}}\n{FENCE}', id="upper-json"),
        pytest.param(f'{FENCE}Json \t\n{{"text": "x"}}\n{FENCE}', id="mixed-case-trailing-space"),
        pytest.param(f"\n\n  {FENCED}  \n\n", id="surrounding-whitespace"),
        pytest.param(f'{FENCE}json\n{{\n  "text": "x"\n}}\n{FENCE}', id="multiline-body"),
    ],
)
def test_a_single_fenced_json_block_is_parsed_and_text_kept(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    response = _generate(monkeypatch, content)

    assert response.parsed == {"text": "x"}
    assert response.text == content


def test_a_fenced_json_array_is_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    content = f"{FENCE}json\n[1, 2]\n{FENCE}"
    response = _generate(monkeypatch, content)

    assert response.parsed == [1, 2]
    assert response.text == content


# -- criterion 2: anything that is not exactly one fenced block is as today --


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(f"Here it is:\n{FENCED}", id="text-before"),
        pytest.param(f"{FENCED}\nHope that helps.", id="text-after"),
        pytest.param(f"{FENCED}\n{FENCED}", id="two-blocks"),
        pytest.param(f"{FENCE}json\n{{text: x}}\n{FENCE}", id="invalid-json"),
        pytest.param(f'{FENCE}json\n"x"\n{FENCE}', id="json-string"),
        pytest.param(f"{FENCE}json\n42\n{FENCE}", id="json-number"),
        pytest.param('~~~json\n{"text": "x"}\n~~~', id="tilde-fence"),
    ],
)
def test_a_reply_that_is_not_one_fenced_block_stays_a_string(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    response = _generate(monkeypatch, content)

    assert response.parsed == content
    assert response.text == content


# -- criterion 3: plain JSON is parsed as today ------------------------------


def test_a_plain_json_reply_is_parsed_as_today(monkeypatch: pytest.MonkeyPatch) -> None:
    content = '  {"text": "x"}\n'
    response = _generate(monkeypatch, content)

    assert response.parsed == {"text": "x"}
    assert response.text == content


# -- criteria 4 and 5: service level, recorded as received, replay ----------


def _study_run(workspace: Path) -> GenesisService:
    service = GenesisService(workspace)
    service.create_model_profile(
        {
            "id": "fenced-model",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "fenced-model-v1",
            "api_key_env": KEY_ENV,
            "parameters": {"temperature": 0},
        }
    )
    draft = service.create_specification(
        {
            "id": "fenced-study",
            "title": "Fenced study",
            "models": [
                {
                    "id": "fenced-model",
                    "provider": "openai-compatible",
                    "model": "fenced-model-v1",
                    "parameters": {"temperature": 0},
                }
            ],
            "processes": [
                {
                    "id": "respond",
                    "openness_rationale": "Use the model to produce a bounded response.",
                    "closure_rationale": "the response form is part of the phenomenon studied",
                    "executor": {"mode": "generative", "model_profile": "fenced-model"},
                    "context_policy": "private",
                    "prompt_ref": "respond",
                    "outputs": [{"artifact_type": "response", "schema_ref": "answer"}],
                }
            ],
            "artifacts": [{"id": "answer", "artifact_type": "text"}],
            "prompts": {"respond": "Answer briefly using this context: {context}"},
        }
    )
    schema_dir = workspace / ".genesis/specifications/fenced-study/schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    (schema_dir / "answer.yaml").write_text(
        "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
    )
    revised = service.update_specification(
        "fenced-study", {"description": "with schema"}, draft["version"]
    )
    approved = service.approve_specification("fenced-study", revised["version"], "researcher")
    assert approved["status"] == "approved"
    compiled = service.compile_study(None, "builds/fenced-study", specification_id="fenced-study")
    service.create_run({"id": "fenced-run", "study_id": "fenced-study", "build": compiled["path"]})
    return service


def _runtime_hash(value: Any) -> str:
    """The hash ``src/genesis/runtime.py`` records as ``raw_response_hash``."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _respond_payload(service: GenesisService, run_id: str) -> dict[str, Any]:
    payloads = [
        artifact["payload"]
        for artifact in service.artifacts_for_run(run_id)
        if isinstance(artifact.get("payload"), dict)
        and artifact["payload"].get("process_id") == "respond"
    ]
    assert payloads, "the respond process committed no artifact"
    return payloads[-1]


def _final_state_digest(service: GenesisService, run_id: str) -> str:
    latest = service.persistence.latest_state(run_id)
    assert latest is not None
    return hashlib.sha256(latest[1]).hexdigest()


def test_a_fenced_reply_validates_and_is_recorded_as_received(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, FENCED)
    service = _study_run(tmp_path / "workspace")

    result = service.execute_run("fenced-run")

    assert result["status"] == "completed"
    payload = _respond_payload(service, "fenced-run")
    assert payload["outputs"] == {"response": {"text": "x"}}
    assert payload["raw_response"] == FENCED
    completed = [
        event
        for event in service.trace_run("fenced-run")
        if event.get("kind") == "process_completed" and event.get("process_id") == "respond"
    ]
    assert completed
    assert completed[-1]["metadata"]["raw_response_hash"] == _runtime_hash(FENCED)
    assert bodies == [
        {
            "model": "fenced-model-v1",
            "messages": [{"role": "user", "content": "Answer briefly using this context: {}"}],
            "temperature": 0,
        }
    ]


def test_a_fenced_reply_run_replays_in_full_without_calling_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = _opener(monkeypatch, FENCED)
    service = _study_run(tmp_path / "workspace")
    assert service.execute_run("fenced-run")["status"] == "completed"
    source_digest = _final_state_digest(service, "fenced-run")
    bodies.clear()

    replay = service.replay_run("fenced-run", mode=ReplayMode.FULL)

    assert bodies == [], "a full replay must not call the provider"
    assert service.get_run(replay["run_id"])["status"] == "completed"
    assert _final_state_digest(service, replay["run_id"]) == source_digest
