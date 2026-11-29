"""A provider call whose every attempt timed out says so in GENESIS's own words.

Issue #70 (pilot finding 4, part B2): a model with a 1-second timeout paused
with ``provider request failed after 3 retries``, which did not tell a
too-short timeout from an outage. The network is faked as in
``tests/test_llm_component.py``: ``providers._OPENER.open`` raises, and the
provider is built with ``backoff_base=0`` so retries do not sleep.
"""

from __future__ import annotations

import ssl
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.provider_errors import provider_pause_reason
from genesis.providers import OpenAICompatibleProvider, ProviderRequest

PROMPT = "PROMPT-SENTINEL describe the harbour at dawn"
KEY_ENV = "GENESIS_TIMEOUT_TEST_API_KEY"


def _provider(*, timeout: float, max_retries: int) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        model="test-model",
        api_key_env=KEY_ENV,
        timeout=timeout,
        max_retries=max_retries,
        backoff_base=0,
    )


def _opener(monkeypatch: pytest.MonkeyPatch, failures: Callable[[int], BaseException]) -> list[int]:
    """Fake the opener: call ``n`` (from 0) raises ``failures(n)``."""
    monkeypatch.setenv(KEY_ENV, "test-key")
    calls: list[int] = []

    def fake_open(_request: Any, timeout: float | None = None) -> Any:
        calls.append(1)
        raise failures(len(calls) - 1)

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return calls


def _generate(provider: OpenAICompatibleProvider) -> ValueError:
    with pytest.raises(ValueError) as caught:
        provider.generate(ProviderRequest(prompt=PROMPT, model="test-model"))
    return caught.value


def _own_part(message: str) -> str:
    """Everything before the ``: <exception text>`` suffix."""
    prefix, _, rest = message.partition(": ")
    return f"{prefix}: {rest.split(':', 1)[0]}"


def _timeout() -> BaseException:
    return TimeoutError("timed out")


def _url_timeout() -> BaseException:
    return urllib.error.URLError(TimeoutError("timed out"))


def _refused() -> BaseException:
    return urllib.error.URLError(ConnectionRefusedError())


# -- criteria 1 and 2: a timeout pause names the timeout --------------------


def test_every_attempt_timing_out_names_the_timeout_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _opener(monkeypatch, lambda _n: _timeout())
    error = _generate(_provider(timeout=1.5, max_retries=3))
    assert str(error).startswith(
        "PROVIDER_UNAVAILABLE: provider request timed out (timeout 1.5 seconds) after 3 retries"
    ), str(error)
    assert len(calls) == 4


@pytest.mark.parametrize(
    ("timeout", "shown"),
    [(1.5, "1.5"), (60.0, "60")],
    ids=["timeout-1.5", "timeout-60.0"],
)
def test_a_urlerror_wrapping_a_timeout_names_the_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout: float, shown: str
) -> None:
    calls = _opener(monkeypatch, lambda _n: _url_timeout())
    error = _generate(_provider(timeout=timeout, max_retries=3))
    assert str(error).startswith(
        f"PROVIDER_UNAVAILABLE: provider request timed out (timeout {shown} seconds) "
        "after 3 retries"
    ), str(error)
    assert len(calls) == 4


def test_a_bare_timeout_at_sixty_seconds_shows_sixty(monkeypatch: pytest.MonkeyPatch) -> None:
    _opener(monkeypatch, lambda _n: _timeout())
    error = _generate(_provider(timeout=60.0, max_retries=3))
    assert str(error).startswith(
        "PROVIDER_UNAVAILABLE: provider request timed out (timeout 60 seconds) after 3 retries"
    ), str(error)


@pytest.mark.parametrize("failure", [_timeout, _url_timeout], ids=["timeout", "urlerror"])
def test_a_single_timed_out_attempt_says_after_0_retries(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], BaseException]
) -> None:
    calls = _opener(monkeypatch, lambda _n: failure())
    error = _generate(_provider(timeout=1.5, max_retries=0))
    assert str(error).startswith(
        "PROVIDER_UNAVAILABLE: provider request timed out (timeout 1.5 seconds) after 0 retries"
    ), str(error)
    assert len(calls) == 1


# -- criterion 3: the real error through the real pause classifier ----------


def test_the_pause_reason_of_a_timeout_is_genesis_own_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _opener(monkeypatch, lambda _n: _timeout())
    error = _generate(_provider(timeout=1.5, max_retries=3))
    reason = provider_pause_reason(error)
    assert reason is not None
    assert reason["kind"] == "provider_unavailable"
    assert reason["status"] is None
    assert reason["error"] == (
        "PROVIDER_UNAVAILABLE: provider request timed out (timeout 1.5 seconds) after 3 retries"
    )
    assert reason["error"].count("timed out") == 1
    assert "PROMPT-SENTINEL" not in reason["error"]


# -- criteria 4 and 5: other connection failures are unchanged (pins) -------


def test_a_refused_connection_keeps_its_wording(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _opener(monkeypatch, lambda _n: _refused())
    error = _generate(_provider(timeout=1.5, max_retries=3))
    assert str(error).startswith("PROVIDER_UNAVAILABLE: provider request failed after 3 retries"), (
        str(error)
    )
    assert "timed out" not in str(error)
    assert len(calls) == 4


def test_a_certificate_failure_is_not_retried_and_keeps_its_wording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _opener(
        monkeypatch,
        lambda _n: urllib.error.URLError(
            ssl.SSLCertVerificationError(1, "certificate verify failed")
        ),
    )
    error = _generate(_provider(timeout=1.5, max_retries=3))
    assert str(error).startswith("PROVIDER_UNAVAILABLE: provider request failed"), str(error)
    assert "timed out" not in str(error)
    assert len(calls) == 1


# -- criterion 6: a call that did not time out on every attempt -------------


def _retry_records(
    monkeypatch: pytest.MonkeyPatch, failures: Callable[[int], BaseException]
) -> list[dict[str, Any]]:
    """The back-off records of a call, captured through ``_back_off``."""
    records: list[dict[str, Any]] = []
    original = OpenAICompatibleProvider._back_off

    def spy(self: Any, retries: list[dict[str, Any]], **kwargs: Any) -> None:
        original(self, retries, **kwargs)
        records.append({k: v for k, v in retries[-1].items() if k != "wait_seconds"})

    monkeypatch.setattr(OpenAICompatibleProvider, "_back_off", spy)
    _opener(monkeypatch, failures)
    _generate(_provider(timeout=1.5, max_retries=3))
    monkeypatch.setattr(OpenAICompatibleProvider, "_back_off", original)
    return records


@pytest.mark.parametrize(
    "failures",
    [
        lambda n: _refused() if n == 3 else _timeout(),
        lambda n: _timeout() if n == 3 else _refused(),
    ],
    ids=["timeouts-then-refused", "refused-then-timeout"],
)
def test_a_mixed_call_keeps_the_failed_wording(
    monkeypatch: pytest.MonkeyPatch, failures: Callable[[int], BaseException]
) -> None:
    calls = _opener(monkeypatch, failures)
    error = _generate(_provider(timeout=1.5, max_retries=3))
    message = str(error)
    assert len(calls) == 4
    assert message.startswith("PROVIDER_UNAVAILABLE: provider request failed after 3 retries"), (
        message
    )
    own = _own_part(message)
    assert "timed out" not in own and "(timeout" not in own, own
    reason = provider_pause_reason(error)
    assert reason is not None
    assert reason["kind"] == "provider_unavailable"
    assert reason["error"] == "PROVIDER_UNAVAILABLE: provider request failed after 3 retries"

    mixed = _retry_records(monkeypatch, failures)
    all_timeouts = _retry_records(monkeypatch, lambda _n: _timeout())
    assert (
        mixed
        == all_timeouts
        == [
            {"retry": 1, "status": "unavailable"},
            {"retry": 2, "status": "unavailable"},
            {"retry": 3, "status": "unavailable"},
        ]
    )


# -- criterion 7: the run pauses and says why --------------------------------


def test_a_run_whose_call_times_out_pauses_names_the_timeout_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_run_interruption import _service

    calls = _opener(monkeypatch, lambda _n: _timeout())
    provider = _provider(timeout=1.5, max_retries=2)

    def tick(invocation: Any) -> dict[str, Any]:
        if invocation.phase == 2:
            provider.generate(ProviderRequest(prompt=PROMPT, model="test-model"))
        return {}

    service = _service(tmp_path)
    try:
        paused = service.execute_run("run", executor_overrides={"tick": tick})
        assert paused["status"] == "paused"
        assert len(calls) == 3
        reason = service.get_run("run")["executions"][-1]["paused_by"]
        assert reason["kind"] == "provider_unavailable"
        assert reason["process_id"] == "tick" and reason["phase"] == 2
        assert "timed out" in reason["error"], reason["error"]
        assert "(timeout 1.5 seconds)" in reason["error"], reason["error"]
        assert "PROMPT-SENTINEL" not in reason["error"]
        # The call that could not be served is not a failure of the process.
        kinds = [(e["phase"], e["kind"]) for e in service.trace_run("run", evidence=False)]
        assert kinds == [(1, "process_completed")]
        done = service.resume_run("run")
        assert done["status"] == "completed"
        phases = [e["phase"] for e in service.trace_run("run", evidence=False)]
        assert phases == [1, 2, 3, 4]
    finally:
        service.close()
