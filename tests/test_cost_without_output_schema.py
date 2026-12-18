"""A model call by a process with no output schema is priced like one with a schema.

Issue #209 (``replay-boundaries`` slice 7, ``cost-without-output-schema``):
``ProviderExecutor.execute`` priced only its schema branch. The no-schema
branch returned ``usage`` with no ``estimated_cost``, so a free-text
(generative) process's call was never priced, even under a priced profile.
Both branches now price the same total usage through
``ProviderExecutor._estimated_cost``, and the committed ``process_completed``
event carries that cost.

The entry points are ``ProviderExecutor.execute`` with a scripted provider (as
``tests/test_reasoning_tokens_priced.py`` drives it) and, for the recorded
event, ``GenesisService.execute_run`` and ``trace_run`` with the real
``OpenAICompatibleProvider`` behind a faked ``providers._OPENER.open`` (as
``tests/test_exhausted_actor_pauses.py`` does). Nothing leaves the machine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.providers import ProviderExecutor, ProviderRequest, ProviderResponse
from genesis.runtime import ProcessInvocation
from genesis.service import GenesisService

PRICES = {"price_per_1k_input": 1.0, "price_per_1k_output": 2.0}
SCHEMA = {
    "type": "object",
    "required": ["answer"],
    "properties": {"answer": {"type": "integer"}},
}
GEMINI = {"prompt_tokens": 100, "completion_tokens": 37, "total_tokens": 200}
OPENAI = {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200}
NO_TOTAL = {"prompt_tokens": 100, "completion_tokens": 50}
ZERO = {"prompt_tokens": 0, "completion_tokens": 0}

# The no-schema branch's metadata keys on the base (dev 196d22d), estimated_cost aside.
BASE_NO_SCHEMA_KEYS = {
    "mode",
    "provider",
    "model",
    "request_id",
    "prompt_hash",
    "context_hash",
    "parameters",
    "usage",
    "final_usage",
    "provider_metadata",
    "latency_ms",
    "raw_response",
    "parsed_response",
    "provider_attempts",
}


class _UsageProvider:
    """Answers each call with the next scripted value and its usage."""

    provider = "scripted"

    def __init__(self, replies: list[tuple[Any, dict[str, int]]]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        value, usage = self._replies[min(self.calls, len(self._replies) - 1)]
        self.calls += 1
        text = value if isinstance(value, str) else json.dumps(value)
        return ProviderResponse(
            text,
            self.provider,
            request.model,
            f"req-{self.calls}",
            parsed=value,
            usage=dict(usage),
        )


def _invocation() -> ProcessInvocation:
    return ProcessInvocation("i1", "r1", "p1", context={"x": 1})


def _free_text(usage: dict[str, int], parameters: dict[str, Any] | None = None):
    """A no-schema call answering ``"hello"`` with ``usage``."""
    provider = _UsageProvider([("hello", usage)])
    executor = ProviderExecutor(
        provider,
        model="m",
        parameters=dict(PRICES if parameters is None else parameters),
    )
    result = executor.execute(_invocation())
    assert result.status == "succeeded", result.metadata
    assert provider.calls == 1
    return result


def _structured(usage: dict[str, int], parameters: dict[str, Any] | None = None):
    provider = _UsageProvider([({"answer": 1}, usage)])
    executor = ProviderExecutor(
        provider,
        model="m",
        output_schema=SCHEMA,
        parameters=dict(PRICES if parameters is None else parameters),
    )
    result = executor.execute(_invocation())
    assert result.status == "succeeded", result.metadata
    return result


# -- criterion 1: a call without an output schema is priced --------------------


def test_a_no_schema_call_prices_the_gemini_shape_with_its_reasoning() -> None:
    result = _free_text(GEMINI)
    # Base: the key is absent. 100/1000*1 + max(37, 200-100)/1000*2 = 0.3.
    assert result.metadata["estimated_cost"] == pytest.approx(0.3)
    assert result.metadata["usage"] == GEMINI


def test_a_no_schema_call_does_not_price_the_openai_shape_twice() -> None:
    result = _free_text(OPENAI)
    assert result.metadata["estimated_cost"] == pytest.approx(0.3)


def test_a_no_schema_call_without_total_tokens_prices_completion_tokens() -> None:
    result = _free_text(NO_TOTAL)
    assert result.metadata["estimated_cost"] == pytest.approx(0.2)


# -- criterion 2: both branches price the same usage the same way ---------------


@pytest.mark.parametrize("usage", [GEMINI, OPENAI, NO_TOTAL], ids=["gemini", "openai", "no-total"])
def test_a_no_schema_call_and_a_schema_call_are_priced_alike(usage: dict[str, int]) -> None:
    free = _free_text(usage)
    structured = _structured(usage)
    assert "estimated_cost" in structured.metadata
    assert free.metadata["estimated_cost"] == structured.metadata["estimated_cost"]


# -- criterion 3: no price, no cost; a zero price is still a price --------------


@pytest.mark.parametrize(
    "parameters",
    [
        {"price_per_1k_output": 2.0},
        {"price_per_1k_input": 1.0},
        {},
        {"price_per_1k_input": "one", "price_per_1k_output": 2.0},
    ],
    ids=["no-input-price", "no-output-price", "no-prices", "input-price-not-a-number"],
)
def test_a_no_schema_call_has_no_estimated_cost_without_both_prices(
    parameters: dict[str, Any],
) -> None:
    result = _free_text(GEMINI, parameters)
    assert "estimated_cost" not in result.metadata


def test_a_no_schema_call_whose_usage_prices_to_zero_carries_zero() -> None:
    result = _free_text(ZERO)
    assert "estimated_cost" in result.metadata
    assert result.metadata["estimated_cost"] == 0.0


# -- criterion 4: nothing else in the result changes -----------------------------


def test_a_no_schema_call_keeps_its_other_metadata_keys_and_outputs() -> None:
    result = _free_text(GEMINI)
    assert set(result.metadata) - {"estimated_cost"} == BASE_NO_SCHEMA_KEYS
    assert result.outputs == {"response": "hello"}
    assert result.metadata["raw_response"] == "hello"
    assert result.metadata["parsed_response"] == "hello"
    assert result.metadata["final_usage"] == GEMINI
    assert result.metadata["parameters"] == PRICES
    assert "repair_count" not in result.metadata
    assert "schema_valid" not in result.metadata


# -- criterion 5: the committed event of a real run carries the cost ------------

KEY_ENV = "GENESIS_COST_NO_SCHEMA_TEST_API_KEY"
STUDY_ID = "free-text-study"
RUN = "free-text-run"
RUN_USAGE = [
    {"prompt_tokens": 100, "completion_tokens": 37, "total_tokens": 200},
    {"prompt_tokens": 120, "completion_tokens": 40},
]


class _Response:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self, amt: int | None = None) -> bytes:
        return self._body if amt is None else self._body[:amt]

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _opener(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fake the HTTP opener: each call answers free text with the next usage."""
    monkeypatch.setenv(KEY_ENV, "test-key")
    prompts: list[str] = []

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        body = json.loads(request.data or b"{}")
        prompts.append(str((body.get("messages") or [{}])[-1].get("content", "")))
        usage = RUN_USAGE[min(len(prompts) - 1, len(RUN_USAGE) - 1)]
        completion = {
            "id": f"chatcmpl-free-{len(prompts)}",
            "choices": [{"message": {"content": f"free text reply {len(prompts)}"}}],
            "usage": usage,
        }
        return _Response(json.dumps(completion).encode())

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return prompts


def _free_text_service(workspace: Path) -> GenesisService:
    """One generative process with no output schema, over two rounds, priced."""
    service = GenesisService(workspace)
    service.create_model_profile(
        {
            "id": "priced-model",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "priced-model-v1",
            "api_key_env": KEY_ENV,
            "parameters": {"temperature": 0, **PRICES},
            "max_retries": 0,
        }
    )
    draft = service.create_specification(
        {
            "id": STUDY_ID,
            "title": "Free-text study",
            "models": [
                {
                    "id": "priced-model",
                    "provider": "openai-compatible",
                    "model": "priced-model-v1",
                    "parameters": {"temperature": 0, **PRICES},
                }
            ],
            "processes": [
                {
                    "id": "respond",
                    "openness_rationale": "Use the model to produce a free-text response.",
                    "closure_rationale": "the response form is part of the phenomenon studied",
                    "executor": {"mode": "generative", "model_profile": "priced-model"},
                    "context_policy": "private",
                    "prompt_ref": "respond",
                    "trigger": {"type": "phase", "phase": 0, "repeat": True},
                    "outputs": [{"artifact_type": "response", "schema_ref": "answer"}],
                }
            ],
            "artifacts": [{"id": "answer", "artifact_type": "text"}],
            "protocol": {"time_model": {"type": "rounds", "end": 1}},
            "prompts": {"respond": "Answer using this context: {context}"},
        }
    )
    schema_dir = workspace / ".genesis" / "specifications" / STUDY_ID / "schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    (schema_dir / "answer.yaml").write_text("type: string\n")
    revised = service.update_specification(
        STUDY_ID, {"description": "free text, no output schema"}, draft["version"]
    )
    approved = service.approve_specification(STUDY_ID, revised["version"], "researcher")
    assert approved["status"] == "approved"
    compiled = service.compile_study(None, "builds/free-text", specification_id=STUDY_ID)
    service.create_run({"id": RUN, "study_id": STUDY_ID, "build": compiled["path"]})
    return service


def _price(usage: dict[str, Any]) -> float:
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))
    total = usage.get("total_tokens")
    if isinstance(total, int):
        output_tokens = max(output_tokens, total - prompt_tokens)
    return prompt_tokens / 1000 * 1.0 + output_tokens / 1000 * 2.0


def test_a_no_schema_runs_committed_events_carry_their_estimated_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = _opener(monkeypatch)
    service = _free_text_service(tmp_path / "ws")
    try:
        # The package binds the schema ``answer`` to ``respond``, so the service
        # alone builds a schema executor (a compiled generative process always
        # declares one). ``executor_overrides`` runs ``respond`` through a
        # ``ProviderExecutor`` with no output schema, the profile's provider and
        # its priced parameters: the path a free-text call takes.
        free_text = ProviderExecutor(
            providers.OpenAICompatibleProvider(
                base_url="https://example.test/v1",
                model="priced-model-v1",
                api_key_env=KEY_ENV,
                timeout=5.0,
                max_retries=0,
            ),
            model="priced-model-v1",
            prompt_template="Answer using this context: {context}",
            parameters={"temperature": 0, **PRICES},
        )
        assert free_text.output_schema is None
        service.execute_run(RUN, executor_overrides={"respond": free_text})
        assert service.get_run(RUN)["status"] == "completed"
        events = [
            event
            for event in service.trace_run(RUN, evidence=False)
            if event.get("process_id") == "respond"
        ]
        completed = [event for event in events if event.get("kind") == "process_completed"]
        # One committed event per model call: two rounds, one call each.
        assert len(completed) == len(prompts) == 2, events
        for event in completed:
            metadata = event.get("metadata") or {}
            usage = metadata.get("usage")
            assert isinstance(usage, dict), metadata
            assert "estimated_cost" in metadata, metadata
            assert metadata["estimated_cost"] == pytest.approx(_price(usage))
        assert sorted(e["metadata"]["estimated_cost"] for e in completed) == pytest.approx(
            sorted(_price(u) for u in RUN_USAGE)
        )
    finally:
        service.close()
