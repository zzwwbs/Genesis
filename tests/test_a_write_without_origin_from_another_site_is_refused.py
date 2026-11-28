"""A write the browser marks as sent from another site is refused, with or without ``Origin``.

The local server refuses a POST, PUT, PATCH or DELETE whose ``Origin`` names
another origin. A browser does not always send ``Origin`` on a write: an older
engine, an extension or a privacy setting may leave it out. A browser that
implements Fetch Metadata still sends ``Sec-Fetch-Site``, which a page cannot
set, and marks such a write ``cross-site`` or ``same-site`` (another port or
subdomain of this machine is another origin, not this server's page).

These tests pin that a write with no ``Origin`` and ``Sec-Fetch-Site`` of
``cross-site`` or ``same-site`` (in any case, around any whitespace) is refused
with the same 403 ``FORBIDDEN_ORIGIN`` as a foreign ``Origin``, before any route
runs: nothing is stored or changed and no model is called. They also pin what
stays as it was: a write marked ``same-origin`` or ``none``, or carrying neither
header (the CLI, scripts, the test client), is served; when ``Origin`` is
present it alone decides; reads are not gated; and a request addressed to a
name that is not this machine is still refused with 421 first.

The gap was found by the 2026-11-21 review of 4622d76.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from genesis.app import create_app
from genesis.providers import ProviderResponse
from tests.test_endpoint_binding import _profile
from tests.test_the_local_server_trusts_only_its_researcher import SIMPLE_POST_ROUTES

OWN_ORIGIN = "http://127.0.0.1:8000"
FOREIGN_ORIGIN = "https://attacker.example"
ORIGIN_MESSAGE = "write requests must come from this server's own page"
CALLS: list[dict[str, Any]] = []


class CapturingProvider:
    """Stands in for the HTTP provider and records each model call."""

    provider = "openai-compatible"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def generate(self, request: Any) -> ProviderResponse:
        CALLS.append({"base_url": self.kwargs.get("base_url")})
        return ProviderResponse("OK", self.provider, request.model, "req")


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", CapturingProvider)
    monkeypatch.setenv("GENESIS_ENDPOINT_KEY", "test-only")
    CALLS.clear()
    # Addressed as a browser on the same machine addresses it.
    with TestClient(create_app(tmp_path / "workspace"), base_url=OWN_ORIGIN) as test_client:
        yield test_client


def _assert_refused_as_foreign_origin(response: Any) -> None:
    assert response.status_code == 403, response.text
    error = response.json()["error"]
    assert error["code"] == "FORBIDDEN_ORIGIN"
    assert error["message"] == ORIGIN_MESSAGE


def _create_profile(client: TestClient) -> dict[str, Any]:
    created = client.post("/llm/profiles", json=_profile("p", "https://api.example/v1"))
    assert created.status_code == 201, created.text
    stored = client.get("/llm/profiles/p")
    assert stored.status_code == 200, stored.text
    return dict(stored.json())


# -- 1. Refused from another site without Origin ------------------------------


@pytest.mark.parametrize(
    "site",
    ["cross-site", "same-site", "Cross-Site", "SAME-SITE", " cross-site "],
    ids=["cross-site", "same-site", "Cross-Site", "SAME-SITE", "padded-cross-site"],
)
def test_a_profile_created_from_another_site_without_origin_is_refused(
    client: TestClient, site: str
) -> None:
    response = client.post(
        "/llm/profiles",
        json=_profile("p", "https://api.example/v1"),
        headers={"Sec-Fetch-Site": site},
    )
    _assert_refused_as_foreign_origin(response)
    assert client.get("/llm/profiles").json() == []


# -- 2. No route behind the refusal is reached --------------------------------


def test_a_change_from_another_site_without_origin_is_refused(client: TestClient) -> None:
    before = _create_profile(client)
    response = client.put(
        "/llm/profiles/p",
        json={"model": "m2"},
        headers={"Sec-Fetch-Site": "cross-site", "If-Match": "1"},
    )
    _assert_refused_as_foreign_origin(response)
    assert client.get("/llm/profiles/p").json() == before


def test_a_removal_from_another_site_without_origin_is_refused(client: TestClient) -> None:
    before = _create_profile(client)
    response = client.delete(
        "/llm/profiles/p", headers={"Sec-Fetch-Site": "cross-site", "If-Match": "1"}
    )
    _assert_refused_as_foreign_origin(response)
    assert client.get("/llm/profiles/p").json() == before


@pytest.mark.parametrize("route", SIMPLE_POST_ROUTES)
def test_a_bodyless_post_from_another_site_without_origin_is_refused(
    client: TestClient, route: str
) -> None:
    # 403 specifically: the ids do not exist, and a 404 or 422 would mean the
    # route was reached.
    response = client.post(
        route,
        content=b"",
        headers={"Sec-Fetch-Site": "cross-site", "Content-Type": "text/plain"},
    )
    _assert_refused_as_foreign_origin(response)


def test_another_site_without_origin_cannot_make_the_server_spend_a_model_call(
    client: TestClient,
) -> None:
    before = _create_profile(client)
    response = client.post(
        "/llm/profiles/p/test",
        content=b"",
        headers={"Sec-Fetch-Site": "cross-site", "Content-Type": "text/plain"},
    )
    _assert_refused_as_foreign_origin(response)
    assert CALLS == [], "the provider was called for another site"
    assert client.get("/llm/profiles/p").json() == before


# -- 3. Still served: same-origin and none ------------------------------------


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_a_write_marked_same_origin_or_none_without_origin_is_served(
    client: TestClient, site: str
) -> None:
    response = client.post(
        "/llm/profiles",
        json=_profile("p", "https://api.example/v1"),
        headers={"Sec-Fetch-Site": site},
    )
    assert response.status_code == 201, response.text
    assert [profile["id"] for profile in client.get("/llm/profiles").json()] == ["p"]


# -- 4. Still served: neither header ------------------------------------------


def test_a_write_with_neither_header_is_served(client: TestClient) -> None:
    response = client.post("/llm/profiles", json=_profile("p", "https://api.example/v1"))
    assert response.status_code == 201, response.text


def test_a_bodyless_profile_test_with_neither_header_still_calls_the_provider(
    client: TestClient,
) -> None:
    _create_profile(client)
    response = client.post("/llm/profiles/p/test")
    assert response.status_code == 200, response.text
    assert len(CALLS) == 1


# -- 5. When Origin is present it alone decides --------------------------------


def test_a_write_from_the_server_s_own_page_is_served(client: TestClient) -> None:
    # As the bundled UI's fetch sends it from its own page.
    response = client.post(
        "/llm/profiles",
        json=_profile("p", "https://api.example/v1"),
        headers={"Origin": OWN_ORIGIN, "Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code == 201, response.text


def test_a_write_from_a_foreign_origin_marked_same_origin_is_still_refused(
    client: TestClient,
) -> None:
    response = client.post(
        "/llm/profiles",
        json=_profile("p", "https://api.example/v1"),
        headers={"Origin": FOREIGN_ORIGIN, "Sec-Fetch-Site": "same-origin"},
    )
    _assert_refused_as_foreign_origin(response)
    assert client.get("/llm/profiles").json() == []


# -- 6. Reads are not gated ----------------------------------------------------


@pytest.mark.parametrize("path", ["/studies", "/health"])
def test_a_read_from_another_site_is_served(client: TestClient, path: str) -> None:
    response = client.get(path, headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 200, response.text


# -- 7. The Host rule runs first -----------------------------------------------


def test_a_request_to_a_foreign_host_is_still_refused_first(client: TestClient) -> None:
    response = client.post(
        "/llm/profiles",
        json=_profile("p", "https://api.example/v1"),
        headers={"Host": "attacker.example:8000", "Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code == 421, response.text
    assert response.json()["error"]["code"] == "FORBIDDEN_HOST"
    assert client.get("/llm/profiles").json() == []
