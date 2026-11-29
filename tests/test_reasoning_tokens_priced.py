"""``estimated_cost`` prices hidden reasoning tokens once.

Issue #100 (pilot finding 8, slice ``reasoning-tokens-priced``):
``ProviderExecutor._estimated_cost`` priced output as ``completion_tokens``
alone, so a provider that reports hidden reasoning only in ``total_tokens``
(Gemini) was underestimated by about 40%. Output is now priced as
``max(completion_tokens, total_tokens - prompt_tokens)``: the Gemini shape
counts its reasoning, the OpenAI shape (reasoning inside ``completion_tokens``)
is not charged twice, and a usage without ``total_tokens`` is priced as before.

The entry point is ``ProviderExecutor.execute``, driven by a scripted provider
returning ``ProviderResponse`` objects (as ``tests/test_provider_reliability.py``
does) or by the real ``OpenAICompatibleProvider`` behind a faked
``providers._OPENER.open`` (as ``tests/test_paused_run_replays.py`` does).
Nothing leaves the machine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.providers import ProviderExecutor, ProviderRequest, ProviderResponse
from genesis.runtime import ProcessInvocation

ROOT = Path(__file__).resolve().parents[1]
PRICES = {"price_per_1k_input": 1.0, "price_per_1k_output": 2.0}
SCHEMA = {
    "type": "object",
    "required": ["answer"],
    "properties": {"answer": {"type": "integer"}},
}
GEMINI = {"prompt_tokens": 100, "completion_tokens": 37, "total_tokens": 200}
KEY_ENV = "GENESIS_REASONING_PRICED_TEST_API_KEY"


class _UsageProvider:
    """Answers each call with the next scripted value and its usage."""

    provider = "scripted"

    def __init__(self, replies: list[tuple[Any, dict[str, int]]]) -> None:
        self._replies = list(replies)
        self.calls = 0

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        value, usage = self._replies[min(self.calls, len(self._replies) - 1)]
        self.calls += 1
        return ProviderResponse(
            json.dumps(value),
            self.provider,
            request.model,
            f"req-{self.calls}",
            parsed=value,
            usage=dict(usage),
        )


def _invocation() -> ProcessInvocation:
    return ProcessInvocation("i1", "r1", "p1", context={"x": 1})


def _execute(usage: dict[str, int], parameters: dict[str, Any] | None = None):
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


# -- criterion 1: the Gemini shape prices its hidden reasoning -----------------


def test_gemini_shape_prices_reasoning_reported_only_in_total_tokens() -> None:
    result = _execute(GEMINI)
    # Base: 100/1000*1 + 37/1000*2 = 0.174; the 63 reasoning tokens are unpriced.
    assert result.metadata["estimated_cost"] == pytest.approx(0.3)


def test_gemini_shape_leaves_the_recorded_usage_unchanged() -> None:
    result = _execute(GEMINI)
    assert result.metadata["usage"] == GEMINI
    assert result.metadata["final_usage"] == GEMINI


# -- criterion 2: the OpenAI shape is not charged twice ------------------------


def test_openai_shape_does_not_count_reasoning_twice() -> None:
    result = _execute({"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200})
    assert result.metadata["estimated_cost"] == pytest.approx(0.3)
    assert result.metadata["estimated_cost"] != pytest.approx(0.5)


# -- criterion 3: no total_tokens, or a short one, prices completion_tokens ----


def test_usage_without_total_tokens_is_priced_as_before() -> None:
    result = _execute({"prompt_tokens": 100, "completion_tokens": 50})
    assert result.metadata["estimated_cost"] == 100 / 1000 * 1.0 + 50 / 1000 * 2.0
    assert result.metadata["estimated_cost"] == pytest.approx(0.2)


def test_total_tokens_below_prompt_plus_completion_never_prices_below_completion() -> None:
    result = _execute({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 120})
    assert result.metadata["estimated_cost"] == pytest.approx(0.2)


# -- criterion 4: a repaired invocation sums usage before pricing --------------


def test_repaired_invocation_prices_the_summed_gemini_usage() -> None:
    provider = _UsageProvider([({"answer": "wrong"}, GEMINI), ({"answer": 7}, GEMINI)])
    executor = ProviderExecutor(provider, model="m", output_schema=SCHEMA, parameters=dict(PRICES))
    result = executor.execute(_invocation())
    assert result.status == "succeeded", result.metadata
    assert result.metadata["repair_count"] == 1
    assert provider.calls == 2
    assert result.metadata["usage"] == {
        "prompt_tokens": 200,
        "completion_tokens": 74,
        "total_tokens": 400,
    }
    assert result.metadata["estimated_cost"] == pytest.approx(0.6)


# -- criterion 5: total_tokens reaches the estimate through the real provider --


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


def test_openai_compatible_provider_usage_is_priced_with_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY_ENV, "test-key")
    calls: list[Any] = []

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        calls.append(request)
        body = {
            "id": "chatcmpl-reasoning",
            "choices": [{"message": {"content": json.dumps({"answer": 3})}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 37,
                "total_tokens": 200,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }
        return _Response(json.dumps(body).encode())

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    provider = providers.OpenAICompatibleProvider(
        base_url="http://127.0.0.1:9/v1",
        model="m",
        api_key_env=KEY_ENV,
        timeout=5.0,
        max_retries=0,
    )
    executor = ProviderExecutor(provider, model="m", output_schema=SCHEMA, parameters=dict(PRICES))
    result = executor.execute(_invocation())
    assert result.status == "succeeded", result.metadata
    assert len(calls) == 1
    assert result.metadata["usage"]["total_tokens"] == 200
    assert result.metadata["estimated_cost"] == pytest.approx(0.3)


# -- criterion 6: either price absent leaves estimated_cost out ----------------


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
def test_estimated_cost_is_absent_without_both_prices(parameters: dict[str, Any]) -> None:
    result = _execute(GEMINI, parameters)
    assert "estimated_cost" not in result.metadata


# -- criterion 7: the architecture page states the rule ------------------------


def test_the_architecture_provider_line_states_the_output_pricing_rule() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    lines = page.read_text(encoding="utf-8").splitlines()
    provider = next(line for line in lines if line.startswith("- **Provider:**") and "cost" in line)
    for term in ("completion_tokens", "total_tokens", "prompt_tokens", "reasoning"):
        assert term in provider, (term, provider)
