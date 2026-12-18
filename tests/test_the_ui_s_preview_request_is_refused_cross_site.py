"""The preview request the UI sends works from its own page and from nowhere else.

The producer is ``previewElicitation`` in ``ui.html``; the consumer is the
``/elicitation/sessions/{id}/preview`` route. The 2026-11-21 review of 4622d76
found the UI sent a GET, which the Origin check does not look at, so the same
request from another site replaced the pending preview. Plan decision d2 made
it a POST. This replays the request exactly as the UI builds it -- its method,
``Content-Type: application/json`` from ``request()``, and no body.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genesis.app import create_app

OWN_ORIGIN = "http://127.0.0.1"
FOREIGN_ORIGIN = "https://attacker.example"


def _ui_preview_method(html: str) -> str:
    calls = re.findall(r"request\(`/elicitation/sessions/\$\{[^}]+\}/preview`,\s*\{([^}]*)\}", html)
    assert len(calls) == 1, "previewElicitation's request to the preview route was not found"
    method = re.search(r"method:\s*'([A-Z]+)'", calls[0])
    # fetch() sends a GET when no method is given.
    return method.group(1) if method else "GET"


def test_the_ui_s_preview_request_works_from_its_page_and_not_from_another_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.elicitation_session_support import _drafted_session
    from tests.test_elicitation_api import ApiScriptedProvider

    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", ApiScriptedProvider)
    client = TestClient(create_app(tmp_path / "workspace"), base_url=OWN_ORIGIN)
    method = _ui_preview_method(client.get("/ui").text)
    session_id = _drafted_session(client)
    route = f"/elicitation/sessions/{session_id}"

    before = client.get(route).json()
    foreign = client.request(
        method,
        route + "/preview",
        headers={"Origin": FOREIGN_ORIGIN, "Content-Type": "application/json"},
    )
    assert 400 <= foreign.status_code < 500, (method, foreign.status_code, foreign.text)
    assert client.get(route).json() == before, "another site changed the session"

    own = client.request(
        method,
        route + "/preview",
        headers={"Origin": OWN_ORIGIN, "Content-Type": "application/json"},
    )
    assert own.status_code == 200, own.text
    assert "study.yaml" in own.json()["pending_preview"]["yaml_files"]
