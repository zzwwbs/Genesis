"""Every request OpenAICompatibleProvider.generate sends identifies GENESIS.

A Cloudflare-fronted provider refuses urllib's default ``Python-urllib/3.x``
signature with HTTP 403, error 1010 (Gemini pilot, finding 5). Each request,
on the first attempt, on every back-off retry and on the parameter-repair
retry, carries ``User-Agent: GENESIS/<genesis.__version__>``.
"""

from __future__ import annotations

import email.message
import http.server
import io
import json
import socketserver
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest

import genesis
from genesis import providers
from genesis.providers import OpenAICompatibleProvider, ProviderRequest

KEY_ENV = "GENESIS_UA_TEST_KEY"


def _expected() -> str:
    return f"GENESIS/{genesis.__version__}"


class _FakeResponse:
    status = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode()

    def read(self, amt: int | None = None) -> bytes:
        return self._body if amt is None else self._body[:amt]

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


_OK = {"id": "r-1", "choices": [{"message": {"content": "ok"}}], "usage": {}}


def _http_error(code: int, body: dict[str, Any] | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    headers["Content-Type"] = "application/json"
    raw = json.dumps(body or {"error": {"message": "unavailable"}}).encode()
    return urllib.error.HTTPError(
        "https://example.test/v1/chat/completions", code, "error", headers, io.BytesIO(raw)
    )


def _provider(base_url: str, **kwargs: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url=base_url,
        model="m",
        api_key_env=KEY_ENV,
        timeout=5,
        backoff_base=0,
        **kwargs,
    )


def _capture(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> list[urllib.request.Request]:
    """Fake ``_OPENER.open``: record each Request and answer from ``outcomes``."""
    seen: list[urllib.request.Request] = []

    def fake_open(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        seen.append(request)
        outcome = outcomes[min(len(seen) - 1, len(outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeResponse(outcome)

    monkeypatch.setenv(KEY_ENV, "secret-value")
    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return seen


# Criterion 1: the first attempt.


def test_the_first_attempt_carries_the_genesis_user_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _capture(monkeypatch, [_OK])

    _provider("https://example.test/v1").generate(ProviderRequest(model="m", prompt="hi"))

    assert len(seen) == 1
    assert seen[0].get_header("User-agent") == _expected()
    assert dict(seen[0].header_items()).get("User-agent") == _expected()


# Criterion 2: every back-off retry.


@pytest.mark.parametrize("status", [503, 429])
def test_every_back_off_retry_carries_the_genesis_user_agent(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    seen = _capture(monkeypatch, [_http_error(status), _http_error(status), _OK])

    response = _provider("https://example.test/v1", max_retries=3).generate(
        ProviderRequest(model="m", prompt="hi")
    )

    assert response.text == "ok"
    assert len(seen) == 3
    assert [request.get_header("User-agent") for request in seen] == [_expected()] * 3


# Criterion 3: the parameter-repair retry.


def test_the_parameter_repair_retry_carries_the_genesis_user_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsupported = {
        "error": {
            "message": "Unsupported parameter: 'max_tokens' is not supported "
            "with this model. Use 'max_completion_tokens' instead.",
            "type": "invalid_request_error",
            "param": "max_tokens",
            "code": "unsupported_parameter",
        }
    }
    seen = _capture(monkeypatch, [_http_error(400, unsupported), _OK])

    response = _provider("https://example.test/v1").generate(
        ProviderRequest(model="m", prompt="hi", parameters={"max_tokens": 64})
    )

    assert response.text == "ok"
    assert response.metadata.get("degraded_parameters") == ["max_tokens"]
    assert len(seen) == 2
    assert "max_tokens" not in json.loads(seen[1].data or b"{}")
    assert [request.get_header("User-agent") for request in seen] == [_expected()] * 2


# Criterion 4: what reaches the wire through the real _OPENER.


class _LoopbackServer(http.server.ThreadingHTTPServer):
    """Skip HTTPServer.server_bind's reverse-DNS getfqdn() call."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = port


def _serve(statuses: list[int]) -> tuple[_LoopbackServer, list[str | None]]:
    """A loopback endpoint answering ``statuses`` in turn, then 200."""
    agents: list[str | None] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            agents.append(self.headers.get("User-Agent"))
            index = len(agents) - 1
            status = statuses[index] if index < len(statuses) else 200
            payload = _OK if status == 200 else {"error": {"message": "unavailable"}}
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = _LoopbackServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    return server, agents


@pytest.fixture
def loopback() -> Iterator[Any]:
    servers: list[tuple[_LoopbackServer, threading.Thread]] = []

    def start(statuses: list[int]) -> tuple[str, list[str | None]]:
        server, agents = _serve(statuses)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))
        return f"http://127.0.0.1:{server.server_port}/v1", agents

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_the_server_receives_the_genesis_user_agent_not_python_urllib(
    monkeypatch: pytest.MonkeyPatch, loopback: Any
) -> None:
    monkeypatch.setenv(KEY_ENV, "secret-value")
    base_url, agents = loopback([])

    _provider(base_url).generate(ProviderRequest(model="m", prompt="hi"))

    assert agents == [_expected()]
    assert not any("Python-urllib" in (agent or "") for agent in agents)


def test_the_server_receives_the_genesis_user_agent_on_a_back_off_retry(
    monkeypatch: pytest.MonkeyPatch, loopback: Any
) -> None:
    monkeypatch.setenv(KEY_ENV, "secret-value")
    base_url, agents = loopback([503])

    response = _provider(base_url, max_retries=2).generate(ProviderRequest(model="m", prompt="hi"))

    assert response.text == "ok"
    assert agents == [_expected(), _expected()]
    assert not any("Python-urllib" in (agent or "") for agent in agents)
