"""An elicitation session with a pending patch, for tests that need one."""

from __future__ import annotations

from fastapi.testclient import TestClient


def _profile(client: TestClient) -> None:
    response = client.post(
        "/llm/profiles",
        json={
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        },
    )
    assert response.status_code == 201
    client.post(
        "/specifications",
        json={"id": "api-study", "title": "Start", "description": "draft"},
    )


def _drafted_session(client: TestClient) -> str:
    """A session with a pending patch: one answer posted, then drafted."""
    _profile(client)
    started = client.post(
        "/elicitation/sessions",
        json={
            "specification_id": "api-study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        },
    )
    assert started.status_code == 201, started.text
    session_id = started.json()["session_id"]
    turn = client.post(
        f"/elicitation/sessions/{session_id}/messages",
        json={"answer": "A foundation answer.", "response_mode": "free_form"},
    )
    assert turn.status_code == 200, turn.text
    draft = client.post(f"/elicitation/sessions/{session_id}/draft")
    assert draft.status_code == 200, draft.text
    return session_id
