"""A setup failure on resuming a paused run still fails it, not leaves it running.

A pause is recorded in the run's execution, and a resume that fails before its
own execution segment is recorded used to see that earlier ``paused_by`` and
skip the ``failed`` transition. The run was then stuck ``running`` for any
pause kind, including provider pauses that were out of this slice's scope.
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.service import GenesisService

KEY_ENV = "GENESIS_RESUME_SETUP_TEST_API_KEY"
STUDY_ID = "resume-setup-study"
RUN = "resume-setup-run"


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


class _Script:
    def __init__(self) -> None:
        self.reply = json.dumps({"text": "fine"})
        self.http_status: int | None = None


def _completion(content: str) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-resume-setup",
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 5},
        }
    ).encode()


def _opener(monkeypatch: pytest.MonkeyPatch) -> _Script:
    monkeypatch.setenv(KEY_ENV, "test-key")
    script = _Script()

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        if script.http_status is not None:
            raise urllib.error.HTTPError(
                request.full_url,
                script.http_status,
                "Payment Required",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error": {"message": "no credit"}}'),
            )
        return _Response(_completion(script.reply))

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return script


def _service(workspace: Path) -> GenesisService:
    service = GenesisService(workspace)
    service.create_model_profile(
        {
            "id": "resume-model",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "resume-model-v1",
            "api_key_env": KEY_ENV,
            "parameters": {"temperature": 0},
            "max_retries": 0,
        }
    )
    process: dict[str, Any] = {
        "id": "respond",
        "openness_rationale": "Use the model to produce a bounded response.",
        "closure_rationale": "the response form is part of the phenomenon studied",
        "executor": {"mode": "generative", "model_profile": "resume-model"},
        "context_policy": "private",
        "prompt_ref": "respond",
        "outputs": [{"artifact_type": "response", "schema_ref": "answer"}],
        "retry_policy": {"max_attempts": 2},
    }
    draft = service.create_specification(
        {
            "id": STUDY_ID,
            "title": "Resume setup study",
            "models": [
                {
                    "id": "resume-model",
                    "provider": "openai-compatible",
                    "model": "resume-model-v1",
                    "parameters": {"temperature": 0},
                }
            ],
            "processes": [process],
            "artifacts": [{"id": "answer", "artifact_type": "text"}],
            "prompts": {"respond": "Answer for {actor_ids} using this context: {context}"},
        }
    )
    schema_dir = workspace / ".genesis" / "specifications" / STUDY_ID / "schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    (schema_dir / "answer.yaml").write_text(
        "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
    )
    revised = service.update_specification(
        STUDY_ID, {"description": "with schema"}, draft["version"]
    )
    approved = service.approve_specification(STUDY_ID, revised["version"], "researcher")
    assert approved["status"] == "approved"
    compiled = service.compile_study(None, "builds/resume-setup", specification_id=STUDY_ID)
    service.create_run({"id": RUN, "study_id": STUDY_ID, "build": compiled["path"]})
    return service


@pytest.mark.parametrize("pause_kind", ["provider", "output_invalid"])
def test_a_setup_failure_on_resuming_a_paused_run_fails_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pause_kind: str
) -> None:
    script = _opener(monkeypatch)
    if pause_kind == "provider":
        script.http_status = 402
    else:
        script.reply = json.dumps("not an object")
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        assert service.execute_run(RUN)["status"] == "paused"
    finally:
        service.close()

    restarted = GenesisService(workspace)

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("setup boom")

    monkeypatch.setattr(restarted, "_build_executors", boom)
    try:
        with pytest.raises(RuntimeError, match="setup boom"):
            restarted.resume_run(RUN)
        assert restarted.get_run(RUN)["status"] == "failed"
    finally:
        restarted.close()
