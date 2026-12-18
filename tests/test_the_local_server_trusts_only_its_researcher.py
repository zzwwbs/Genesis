"""The local server, its keys and its exports serve the researcher and nobody else.

Found by the 2026-11-20 security review, each reproduced before these tests were
written:

* the server answered whatever ``Host`` it was addressed by and whatever
  ``Origin`` a write came from, so a page the researcher merely had open could
  reach it -- by rebinding its own name to 127.0.0.1, or by a "simple" POST
  (``text/plain``, no body) that a browser sends cross-site without asking.
  Testing a profile, executing or resuming a run, drafting and approving all
  take such a POST;
* a prompt id drafted by the model was used as a file name, so ``../../x`` wrote
  ``x.txt`` outside the preview directory before anything was approved;
* a pasted key with a trailing newline made ``http.client`` refuse the header
  with an error that quotes it, and that text reached the API response and log;
* a profile's stored key survived a change of ``base_url``, so pointing the
  profile at another host sent the old host's key there;
* a redirect from the provider was followed with ``Authorization`` intact, to
  whatever origin the ``Location`` named;
* a CSV cell beginning ``=``, ``+``, ``-``, ``@``, tab or CR was written raw, and
  a spreadsheet opens that as a formula.
"""

from __future__ import annotations

import csv
import http.client
import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from genesis.analysis import AnalysisExporter
from genesis.app import create_app
from genesis.elicitation import write_candidate_prompts
from genesis.providers import OpenAICompatibleProvider, ProviderRequest, ProviderResponse
from genesis.service import GenesisService
from tests.test_endpoint_binding import _profile

OWN_ORIGIN = "http://127.0.0.1:8000"
FOREIGN_ORIGIN = "https://attacker.example"
KEY = "sk-FAKE-do-not-leak-0123456789"
CALLS: list[dict[str, Any]] = []


class CapturingProvider:
    """Stands in for the HTTP provider and records where the key would go."""

    provider = "openai-compatible"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def generate(self, request: Any) -> ProviderResponse:
        CALLS.append(
            {"base_url": self.kwargs.get("base_url"), "api_key": self.kwargs.get("api_key")}
        )
        return ProviderResponse("OK", self.provider, request.model, "req")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", CapturingProvider)
    monkeypatch.delenv("GENESIS_ENDPOINT_KEY", raising=False)
    CALLS.clear()
    # Addressed as a browser on the same machine addresses it.
    with TestClient(create_app(tmp_path / "workspace"), base_url=OWN_ORIGIN) as test_client:
        yield test_client


# -- Host and Origin ---------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "attacker.example",
        "attacker.example:8000",
        "127.0.0.1.attacker.example:8000",
        "localhost.attacker.example",
    ],
)
def test_a_request_addressed_to_a_name_that_is_not_this_machine_is_refused(
    client: TestClient, host: str
) -> None:
    # A rebound name resolves to 127.0.0.1 but the browser still sends the name.
    response = client.get("/studies", headers={"Host": host})
    assert response.status_code in {400, 403, 421}, response.text


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "127.0.0.1", "localhost:8000", "[::1]:8000"])
def test_a_request_addressed_to_this_machine_is_served(client: TestClient, host: str) -> None:
    assert client.get("/studies", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize("origin", [FOREIGN_ORIGIN, "http://attacker.example:8000", "null"])
def test_a_write_from_another_origin_is_refused_and_changes_nothing(
    client: TestClient, origin: str
) -> None:
    response = client.post(
        "/llm/profiles", json=_profile("p", "https://api.example/v1"), headers={"Origin": origin}
    )
    assert response.status_code == 403, response.text
    assert client.get("/llm/profiles").json() == []


@pytest.mark.parametrize("headers", [{}, {"Origin": OWN_ORIGIN}])
def test_a_write_from_the_server_s_own_page_or_a_script_still_works(
    client: TestClient, headers: dict[str, str]
) -> None:
    response = client.post(
        "/llm/profiles", json=_profile("p", "https://api.example/v1"), headers=headers
    )
    assert response.status_code == 201, response.text


def test_a_change_or_removal_from_another_origin_is_refused(client: TestClient) -> None:
    client.post("/llm/profiles", json=_profile("p", "https://api.example/v1"))
    response = client.put(
        "/llm/profiles/p",
        json={"model": "m2"},
        headers={"Origin": FOREIGN_ORIGIN, "If-Match": "1"},
    )
    assert response.status_code == 403, response.text
    assert client.get("/llm/profiles/p").json()["model"] == "m1"


def test_reading_is_not_gated_on_origin(client: TestClient) -> None:
    # Reads are protected by the browser's same-origin policy and the Host check.
    assert client.get("/health", headers={"Origin": OWN_ORIGIN}).status_code == 200


# -- "Simple" cross-site POSTs -----------------------------------------------

SIMPLE_POST_ROUTES = [
    "/llm/profiles/p/test",
    "/runs/r/pause",
    "/runs/r/cancel",
    "/runs/r/resume",
    "/runs/r/execute",
    "/runs/r/protocol",
    "/runs/r/replays",
    "/elicitation/sessions/s/draft",
    "/elicitation/sessions/s/approve",
    "/elicitation/sessions/s/cancel",
    "/elicitation/sessions/s/preview",
]


@pytest.mark.parametrize("route", SIMPLE_POST_ROUTES)
@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded"])
def test_a_bodyless_post_a_browser_sends_cross_site_without_asking_is_refused(
    client: TestClient, route: str, content_type: str
) -> None:
    # 403 specifically: the ids do not exist, and a 404 would only mean the
    # route was reached and went looking.
    response = client.post(
        route, content=b"", headers={"Origin": FOREIGN_ORIGIN, "Content-Type": content_type}
    )
    assert response.status_code == 403, response.text


def test_another_site_cannot_make_the_server_spend_a_model_call(client: TestClient) -> None:
    created = client.post(
        "/llm/profiles", json={**_profile("p", "https://api.example/v1"), "api_key": KEY}
    )
    assert created.status_code == 201, created.text
    response = client.post(
        "/llm/profiles/p/test",
        content=b"",
        headers={"Origin": FOREIGN_ORIGIN, "Content-Type": "text/plain"},
    )
    assert response.status_code == 403, response.text
    assert CALLS == [], "the provider was called with the researcher's key"


def test_the_researcher_s_own_bodyless_post_still_tests_the_profile(client: TestClient) -> None:
    client.post("/llm/profiles", json={**_profile("p", "https://api.example/v1"), "api_key": KEY})
    assert client.post("/llm/profiles/p/test").status_code == 200
    assert len(CALLS) == 1


# -- The elicitation preview -------------------------------------------------
#
# Found by the 2026-11-21 review of 4622d76: ``GET .../preview`` builds the
# preview, runs the intent check (which may call the model) and stores the
# result, and the Origin check covered only writes. An ``<img src>`` on another
# site replaced the session's pending preview. Plan decision d2 made it a POST.

MODEL_CALLS: list[str] = []
PREVIEWS_ENTERED: list[str] = []


@pytest.fixture
def elicitation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, str]]:
    """A client addressed as the researcher's browser and a session with a pending patch."""
    from tests.elicitation_session_support import _drafted_session
    from tests.test_elicitation_api import ApiScriptedProvider

    class CountingProvider(ApiScriptedProvider):
        def generate(self, request: Any) -> Any:
            MODEL_CALLS.append(request.prompt)
            return super().generate(request)

    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", CountingProvider)
    with TestClient(create_app(tmp_path / "workspace"), base_url=OWN_ORIGIN) as test_client:
        session_id = _drafted_session(test_client)
        original = GenesisService.preview_elicitation_stage

        def spy(self: GenesisService, session_id: str) -> dict[str, Any]:
            PREVIEWS_ENTERED.append(session_id)
            return original(self, session_id)

        monkeypatch.setattr(GenesisService, "preview_elicitation_stage", spy)
        MODEL_CALLS.clear()
        PREVIEWS_ENTERED.clear()
        yield test_client, session_id


def _session(client: TestClient, session_id: str) -> Any:
    response = client.get(f"/elicitation/sessions/{session_id}")
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("origin", [FOREIGN_ORIGIN, "http://attacker.example:8000", "null"])
def test_a_preview_from_another_origin_is_refused_and_changes_nothing(
    elicitation: tuple[TestClient, str], origin: str
) -> None:
    client, session_id = elicitation
    before = _session(client, session_id)
    response = client.post(
        f"/elicitation/sessions/{session_id}/preview", headers={"Origin": origin}
    )
    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == "FORBIDDEN_ORIGIN"
    after = _session(client, session_id)
    assert after["pending_preview"] == before["pending_preview"]
    assert after == before


def test_a_preview_from_another_origin_spends_no_model_call(
    elicitation: tuple[TestClient, str],
) -> None:
    client, session_id = elicitation
    response = client.post(
        f"/elicitation/sessions/{session_id}/preview",
        content=b"",
        headers={"Origin": FOREIGN_ORIGIN, "Content-Type": "text/plain"},
    )
    assert response.status_code == 403, response.text
    assert PREVIEWS_ENTERED == [], "the preview was built for another site"
    assert MODEL_CALLS == [], "the intent check's model was called for another site"


def test_a_cross_site_get_of_the_preview_changes_nothing(
    elicitation: tuple[TestClient, str],
) -> None:
    # The regression: an <img src> or a no-cors fetch sends a GET, which the
    # Origin check does not look at, so no GET may reach the preview.
    client, session_id = elicitation
    before = _session(client, session_id)
    response = client.get(
        f"/elicitation/sessions/{session_id}/preview", headers={"Origin": FOREIGN_ORIGIN}
    )
    assert 400 <= response.status_code < 500, response.text
    assert PREVIEWS_ENTERED == [], "a GET reached preview_elicitation_stage"
    assert MODEL_CALLS == [], "a GET made the server spend a model call"
    after = _session(client, session_id)
    assert after["pending_preview"] == before["pending_preview"]
    assert after == before


# -- Prompt ids as file names ------------------------------------------------


@pytest.mark.parametrize("escape", ["relative", "absolute"])
def test_a_drafted_prompt_id_cannot_name_a_file_outside_the_prompt_directory(
    tmp_path: Path, escape: str
) -> None:
    preview = tmp_path / "preview" / "package"
    preview.mkdir(parents=True)
    outside = tmp_path / "escaped.txt"
    prompt_id = "../../../escaped" if escape == "relative" else str(tmp_path / "escaped")
    refused = False
    try:
        errors = write_candidate_prompts(preview / "prompts", {prompt_id: "Use {context}"})
    except ValueError:
        refused = True
    else:
        refused = bool(errors)
    assert not outside.exists(), f"prompt id {prompt_id!r} wrote {outside}"
    assert refused, "the id was neither refused nor reported as an error"


def test_an_ordinary_prompt_id_is_written_inside_the_prompt_directory(tmp_path: Path) -> None:
    assert write_candidate_prompts(tmp_path / "prompts", {"compose-message": "Use {context}"}) == []
    assert (tmp_path / "prompts" / "compose-message.txt").read_text() == "Use {context}"


# -- A key that cannot be a header -------------------------------------------


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No socket is opened: a key that is sent, or stripped and sent, fails here."""

    def refuse(self: http.client.HTTPConnection) -> None:
        raise OSError("offline test: no connection is made")

    monkeypatch.setattr(http.client.HTTPConnection, "connect", refuse)
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")


def test_a_key_with_a_trailing_newline_is_not_quoted_in_the_provider_s_error(
    offline: None,
) -> None:
    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:9/v1",
        model="m",
        api_key_env="GENESIS_UNSET_FAKE",
        api_key=KEY + "\n",
        max_retries=0,
    )
    with pytest.raises(Exception) as raised:  # noqa: PT011 - refusal or transport error
        provider.generate(ProviderRequest("m", "x"))
    assert KEY not in str(raised.value)
    assert KEY not in repr(raised.value)


def test_a_key_with_a_trailing_newline_is_not_quoted_by_the_profile_test_route(
    tmp_path: Path, offline: None, caplog: pytest.LogCaptureFixture
) -> None:
    with TestClient(create_app(tmp_path / "workspace"), base_url=OWN_ORIGIN) as test_client:
        profile = {**_profile("p", "http://127.0.0.1:9/v1"), "api_key": KEY + "\n"}
        created = test_client.post("/llm/profiles", json=profile)
        assert KEY not in created.text
        # Refusing the key when it is stored is as good as never echoing it.
        tested = test_client.post("/llm/profiles/p/test")
        assert KEY not in tested.text, "the API response quotes the key"
    assert KEY not in caplog.text, "the server log quotes the key"


def test_a_well_formed_key_fails_offline_without_being_quoted(offline: None) -> None:
    provider = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:9/v1",
        model="m",
        api_key_env="GENESIS_UNSET_FAKE",
        api_key=KEY,
        max_retries=0,
    )
    with pytest.raises(Exception) as raised:  # noqa: PT011
        provider.generate(ProviderRequest("m", "x"))
    assert KEY not in str(raised.value)


# -- A stored key belongs to the host it was stored for ----------------------


def _service_with_stored_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", CapturingProvider)
    monkeypatch.delenv("GENESIS_ENDPOINT_KEY", raising=False)
    CALLS.clear()
    service = GenesisService(tmp_path / "workspace")
    service.create_model_profile({**_profile("p", "https://api.good.example/v1"), "api_key": KEY})
    return service


def test_a_stored_key_is_not_sent_to_a_host_the_profile_is_later_pointed_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service_with_stored_key(tmp_path, monkeypatch)
    try:
        try:
            service.update_model_profile("p", {"base_url": "http://other.example/v1"}, 1)
        except ValueError:
            # Refusing the move until the key is re-supplied keeps it home too.
            assert service.get_model_profile("p")["base_url"] == "https://api.good.example/v1"
            return
        try:
            service.test_model_profile("p")
        except ValueError:
            pass  # no credential left for the new host
        assert [call for call in CALLS if call["api_key"] == KEY] == [], CALLS
    finally:
        service.close()


def test_a_key_supplied_with_the_new_host_is_the_one_sent_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service_with_stored_key(tmp_path, monkeypatch)
    try:
        service.update_model_profile(
            "p", {"base_url": "https://other.example/v1", "api_key": "sk-FAKE-new"}, 1
        )
        service.test_model_profile("p")
        assert CALLS == [{"base_url": "https://other.example/v1", "api_key": "sk-FAKE-new"}]
    finally:
        service.close()


def test_a_stored_key_survives_an_edit_that_leaves_the_host_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service_with_stored_key(tmp_path, monkeypatch)
    try:
        service.update_model_profile("p", {"model": "m2"}, 1)
        service.test_model_profile("p")
        assert CALLS == [{"base_url": "https://api.good.example/v1", "api_key": KEY}]
    finally:
        service.close()


# -- Redirects ---------------------------------------------------------------

COMPLETION = {"id": "r", "model": "m", "choices": [{"message": {"content": "hi"}}]}


class _Endpoint:
    """A loopback endpoint that records what it is sent and answers from a script.

    The provider reaches its transport through ``urllib.request.urlopen``; only a
    real response exercises the redirect handling it ends up with.
    """

    def __init__(self) -> None:
        seen: list[tuple[str, str | None, bytes]] = []
        script: list[tuple[int, dict[str, str]]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _answer(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.command, self.headers.get("Authorization"), body))
                status, headers = script.pop(0) if script else (200, {})
                raw = json.dumps(COMPLETION).encode() if status == 200 else b""
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = _answer  # noqa: N815

        self.seen, self.script = seen, script
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoints(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[_Endpoint, _Endpoint]]:
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    configured, elsewhere = _Endpoint(), _Endpoint()
    try:
        yield configured, elsewhere
    finally:
        configured.close()
        elsewhere.close()


def _provider(endpoint: _Endpoint) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        base_url=endpoint.url + "/v1",
        model="m",
        api_key_env="GENESIS_UNSET_FAKE",
        api_key=KEY,
        max_retries=0,
        timeout=5,
    )


@pytest.mark.parametrize("status", [301, 302, 303])
def test_a_redirect_to_another_origin_does_not_carry_the_key_there(
    endpoints: tuple[_Endpoint, _Endpoint], status: int
) -> None:
    configured, elsewhere = endpoints
    configured.script.append((status, {"Location": elsewhere.url + "/v1/chat/completions"}))
    try:
        _provider(configured).generate(ProviderRequest("m", "x"))
    except Exception:  # noqa: BLE001 - refusing the redirect is one of the two right answers
        pass
    assert [auth for _, auth, _ in configured.seen] == [f"Bearer {KEY}"]
    assert [auth for _, auth, _ in elsewhere.seen if auth is not None] == [], (
        "the other origin was sent the Authorization header"
    )


def test_the_configured_endpoint_is_sent_the_key(endpoints: tuple[_Endpoint, _Endpoint]) -> None:
    configured, elsewhere = endpoints
    assert _provider(configured).generate(ProviderRequest("m", "x")).text == "hi"
    assert [(method, auth) for method, auth, _ in configured.seen] == [("POST", f"Bearer {KEY}")]
    assert elsewhere.seen == []


# -- CSV cells a spreadsheet would run ---------------------------------------

FORMULAS = ['=HYPERLINK("http://x","click")', "+1+1", "-2+3", "@SUM(A1)", "\tx", "\rx"]


def _exported(tmp_path: Path, rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    path = AnalysisExporter().export_csv(rows, tmp_path / "out.csv")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("text", FORMULAS)
def test_a_text_cell_a_spreadsheet_would_read_as_a_formula_is_neutralised(
    tmp_path: Path, text: str
) -> None:
    assert _exported(tmp_path, [{"note": text}]) == [{"note": "'" + text}]


def test_numbers_and_ordinary_text_are_exported_unchanged(tmp_path: Path) -> None:
    rows = [{"count": -2, "mean": -3.5, "share": 0.25, "note": "plain text, a-b = c"}]
    assert _exported(tmp_path, rows) == [
        {"count": "-2", "mean": "-3.5", "share": "0.25", "note": "plain text, a-b = c"}
    ]


def test_a_bundle_s_csv_is_neutralised_like_any_other(tmp_path: Path) -> None:
    AnalysisExporter().export_bundle([{"outcome_id": "=cmd()", "mean": -1.5}], tmp_path / "bundle")
    with (tmp_path / "bundle" / "outcomes.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [{"mean": "-1.5", "outcome_id": "'=cmd()"}]
