"""A model process that spends its last attempt on invalid output pauses the run.

Issue #80 (pilot finding 3, first part of ``exhausted-actor-pauses``): Gemini
broke ``publish-article``'s output schema on both of its two attempts often
enough to fail five runs, and a failed run cannot be resumed. A
``generative`` or ``semantic-evaluator`` process whose last attempt fails with
``OUTPUT_VALIDATION_FAILED``, or raises ``PROVIDER_RESPONSE:``, now pauses the
run with ``paused_by.kind == "output_invalid"``; resuming retries the
invocation with fresh attempts numbered after the failed ones. Every other
failure still fails the run.

The network is faked as in ``tests/test_fenced_json_reply.py``:
``providers._OPENER.open`` is monkeypatched, so the real ``ProviderExecutor``
and output-schema validation run. Nothing leaves the machine.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.replay import ReplayMode
from genesis.service import GenesisService

KEY_ENV = "GENESIS_EXHAUSTED_TEST_API_KEY"
MARKER = "REPLY-MARKER-7f3a9c"
# A JSON string where the schema requires an object: it fails the schema.
BAD = json.dumps(f"{MARKER} this reply is a string, not an object")
GOOD = json.dumps({"text": "fine"})
NOT_JSON = f"<html>{MARKER} gateway page</html>"
RUN = "exhausted-run"
STUDY_ID = "exhausted-study"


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


def _completion(content: str) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-exhausted",
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 5},
        }
    ).encode()


class _Script:
    """What the faked provider answers. Change ``reply`` between executions.

    ``reply`` is the completion text, or a callable of the prompt returning it.
    ``raw`` is a whole HTTP body sent instead of a completion. ``http_status``
    makes every call fail with that HTTP status.
    """

    def __init__(self) -> None:
        self.reply: str | Callable[[str], str] = BAD
        self.raw: bytes | None = None
        self.http_status: int | None = None
        self.prompts: list[str] = []


def _opener(monkeypatch: pytest.MonkeyPatch) -> _Script:
    monkeypatch.setenv(KEY_ENV, "test-key")
    script = _Script()

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        body = json.loads(request.data or b"{}")
        prompt = str((body.get("messages") or [{}])[-1].get("content", ""))
        script.prompts.append(prompt)
        if script.http_status is not None:
            raise urllib.error.HTTPError(
                request.full_url,
                script.http_status,
                "Bad Request",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error": {"message": "bad parameter"}}'),
            )
        if script.raw is not None:
            return _Response(script.raw)
        reply = script.reply(prompt) if callable(script.reply) else script.reply
        return _Response(_completion(reply))

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return script


def _service(
    workspace: Path,
    *,
    mode: str = "generative",
    retry_policy: dict[str, Any] | None = None,
    actors: list[str] | None = None,
    model_profile: dict[str, Any] | None = None,
) -> GenesisService:
    """One process, one round, an object output schema, ``max_attempts: 2``."""
    service = GenesisService(workspace)
    service.create_model_profile(
        {
            "id": "exhausted-model",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "exhausted-model-v1",
            "api_key_env": KEY_ENV,
            "parameters": {"temperature": 0},
            "max_retries": 0,
            **(model_profile or {}),
        }
    )
    executor: dict[str, Any] = {"mode": mode}
    if mode in {"generative", "semantic-evaluator"}:
        executor["model_profile"] = "exhausted-model"
    process: dict[str, Any] = {
        "id": "respond",
        "openness_rationale": "Use the model to produce a bounded response.",
        "closure_rationale": "the response form is part of the phenomenon studied",
        "executor": executor,
        "context_policy": "private",
        "prompt_ref": "respond",
        "outputs": [{"artifact_type": "response", "schema_ref": "answer"}],
        "retry_policy": retry_policy if retry_policy is not None else {"max_attempts": 2},
    }
    if actors is not None:
        process["actors"] = actors
    draft = service.create_specification(
        {
            "id": STUDY_ID,
            "title": "Exhausted study",
            "models": [
                {
                    "id": "exhausted-model",
                    "provider": "openai-compatible",
                    "model": "exhausted-model-v1",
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
    compiled = service.compile_study(None, "builds/exhausted", specification_id=STUDY_ID)
    service.create_run({"id": RUN, "study_id": STUDY_ID, "build": compiled["path"]})
    return service


def _execute(service: GenesisService, run_id: str = RUN, **kwargs: Any) -> str:
    """Execute (or resume) a run; the status it is left in, raised or not."""
    try:
        service.execute_run(run_id, **kwargs)
    except Exception:  # noqa: BLE001 - a failed run raises; the status is what is checked
        pass
    return str(service.get_run(run_id)["status"])


def _resume(service: GenesisService, run_id: str = RUN) -> str:
    try:
        service.resume_run(run_id)
    except Exception:  # noqa: BLE001 - as _execute
        pass
    return str(service.get_run(run_id)["status"])


def _events(service: GenesisService, run_id: str = RUN) -> list[dict[str, Any]]:
    return [
        event
        for event in service.trace_run(run_id, evidence=False)
        if event.get("process_id") == "respond"
    ]


def _attempts(service: GenesisService, run_id: str = RUN) -> list[tuple[int, str]]:
    return [(int(event["attempt"]), str(event["kind"])) for event in _events(service, run_id)]


def _marked(service: GenesisService, run_id: str = RUN) -> list[int]:
    return [
        int(event["attempt"])
        for event in _events(service, run_id)
        if (event.get("metadata") or {}).get("exhausted") == "output_invalid"
    ]


def _paused_by(service: GenesisService, run_id: str = RUN) -> dict[str, Any]:
    executions = service.get_run(run_id).get("executions") or [{}]
    return dict(executions[-1].get("paused_by") or {})


def _assert_ids_unique(service: GenesisService, run_id: str = RUN) -> None:
    ids = [event["event_id"] for event in service.trace_run(run_id, evidence=False)]
    assert len(ids) == len(set(ids)), ids


# -- criterion 1: the run pauses, and only the last attempt carries the marker --


def test_a_generative_process_out_of_attempts_on_invalid_output_pauses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        events = _events(service)
        assert _attempts(service) == [(1, "process_failed"), (2, "process_failed")]
        assert [event["metadata"]["code"] for event in events] == [
            "OUTPUT_VALIDATION_FAILED",
            "OUTPUT_VALIDATION_FAILED",
        ]
        assert _marked(service) == [2]
        assert "exhausted" not in events[0]["metadata"]
    finally:
        service.close()


# -- criterion 2: paused_by, GET /runs/{id} and the run_paused log event ------


def test_the_pause_names_the_process_actor_phase_and_error_in_genesis_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    monkeypatch.setenv("GENESIS_LOG", "1")
    _opener(monkeypatch)
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        assert _execute(service) == "paused"
        pausing = _events(service)[-1]
        assert pausing["attempt"] == 2 and pausing["kind"] == "process_failed"
        reason = _paused_by(service)

        assert reason["kind"] == "output_invalid"
        assert "status" in reason and reason["status"] is None
        assert reason["process_id"] == "respond"
        assert reason["phase"] == pausing["phase"]
        assert isinstance(reason["actors"], list)
        assert reason["actors"] == list(pausing["actors"])
        assert reason["invocation_id"] == pausing["invocation_id"]
        assert reason["attempt"] == 2
        assert reason["event_id"] == pausing["event_id"]
        assert reason.get("at")

        error = reason["error"]
        assert error.startswith("OUTPUT_VALIDATION_FAILED:"), error
        assert len(error) <= 300, error
        count = len(pausing["metadata"]["validation_errors"])
        assert count >= 1
        assert str(count) in error, error
        assert "2" in error, error
        for quoted in (MARKER, "this reply is a string", "not an object"):
            assert quoted not in error, error
        # The messages stay where they were: on the pausing event.
        assert pausing["metadata"]["validation_errors"]

        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        got = client.get(f"/runs/{RUN}")
        assert got.status_code == 200, got.text
        assert got.json()["executions"][-1]["paused_by"] == reason
    finally:
        service.close()

    log_path = workspace / ".genesis" / "logs" / "genesis.log"
    text = log_path.read_text()
    assert MARKER not in text
    records = [json.loads(line) for line in text.splitlines()]
    paused = [record for record in records if record.get("event") == "run_paused"]
    assert len(paused) == 1
    for key in ("kind", "process_id", "phase", "error"):
        assert paused[0][key] == reason[key], key


# -- criterion 3: an unreadable reply pauses the same way --------------------


def test_an_unreadable_reply_on_the_last_attempt_pauses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.raw = NOT_JSON.encode()
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        assert _attempts(service) == [(1, "process_failed"), (2, "process_failed")]
        assert all(
            str(event.get("error", "")).startswith("PROVIDER_RESPONSE:")
            for event in _events(service)
        )
        assert _marked(service) == [2]
        reason = _paused_by(service)
        assert reason["kind"] == "output_invalid"
        assert reason["process_id"] == "respond"
        assert reason["attempt"] == 2
        assert reason["event_id"] == _events(service)[-1]["event_id"]
        assert reason["error"].startswith("PROVIDER_RESPONSE:"), reason["error"]
        assert len(reason["error"]) <= 300
        assert MARKER not in reason["error"]
    finally:
        service.close()


# -- criterion 4: a semantic-evaluator process pauses the same way -----------


def test_a_semantic_evaluator_out_of_attempts_on_invalid_output_pauses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(tmp_path / "ws", mode="semantic-evaluator")
    try:
        assert _execute(service) == "paused"
        assert _attempts(service) == [(1, "process_failed"), (2, "process_failed")]
        assert _marked(service) == [2]
        reason = _paused_by(service)
        assert reason["kind"] == "output_invalid"
        assert reason["error"].startswith("OUTPUT_VALIDATION_FAILED:"), reason["error"]
        assert MARKER not in reason["error"]
    finally:
        service.close()


# -- criterion 5: the concurrent batch path -----------------------------------


def test_an_actor_out_of_attempts_in_a_concurrent_batch_pauses_and_its_sibling_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.reply = lambda prompt: BAD if "actor-bad" in prompt else GOOD
    service = _service(
        tmp_path / "ws", actors=["actor-ok", "actor-bad"], model_profile={"max_concurrency": 2}
    )
    try:
        assert _execute(service, max_concurrency=2) == "paused"
        decision = service.get_run(RUN)["executions"][-1]["processes"]["respond"]
        assert decision["concurrent"] is True, decision

        def by_actor(actor: str) -> list[tuple[int, str]]:
            return [
                (int(event["attempt"]), str(event["kind"]))
                for event in _events(service)
                if actor in event["actors"]
            ]

        assert by_actor("actor-ok") == [(1, "process_completed")]
        assert by_actor("actor-bad") == [(1, "process_failed"), (2, "process_failed")]
        reason = _paused_by(service)
        assert reason["kind"] == "output_invalid"
        assert reason["actors"] == ["actor-bad"]
        assert reason["attempt"] == 2

        # Resume: only the paused actor runs again, at attempt 3.
        script.reply = GOOD
        script.prompts.clear()
        assert _resume(service) == "completed"
        assert script.prompts and all("actor-bad" in prompt for prompt in script.prompts)
        assert by_actor("actor-ok") == [(1, "process_completed")]
        assert by_actor("actor-bad") == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]
        _assert_ids_unique(service)
    finally:
        service.close()


# -- criterion 6: a protocol lists the cell under paused_runs -----------------


def test_a_protocol_reports_an_exhausted_cell_as_paused_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        result = service.execute_protocol(RUN)
        assert result["failed_runs"] == []
        assert result["failures"] == {}
        assert len(result["paused_runs"]) == 1
        (detail,) = result["paused_runs"].values()
        assert "OUTPUT_VALIDATION_FAILED" in detail, detail
        assert MARKER not in detail
        assert result["status"] == "partial"
    finally:
        service.close()


# -- criterion 7: resume dispatches attempt 3 and completes -------------------


def test_resuming_retries_the_invocation_at_the_next_attempt_and_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        failed_before = [dict(event) for event in _events(service)]

        script.reply = GOOD
        assert _resume(service) == "completed"
        assert _attempts(service) == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]
        assert _events(service)[:2] == failed_before
        _assert_ids_unique(service)
    finally:
        service.close()


# -- criterion 8: a second exhaustion pauses again ----------------------------


def test_a_resumed_invocation_that_fails_again_pauses_again_and_resumes_at_attempt_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        assert _resume(service) == "paused"
        assert _attempts(service) == [(n, "process_failed") for n in (1, 2, 3, 4)]
        assert _marked(service) == [2, 4]
        reason = _paused_by(service)
        assert reason["kind"] == "output_invalid"
        assert reason["attempt"] == 4
        assert reason["event_id"] == _events(service)[-1]["event_id"]

        script.reply = GOOD
        assert _resume(service) == "completed"
        assert _attempts(service)[-1] == (5, "process_completed")
        assert len(_attempts(service)) == 5
        _assert_ids_unique(service)
    finally:
        service.close()


# -- criterion 9: a restart, and a run left running after the pausing row -----


def test_a_resume_after_a_restart_dispatches_attempt_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        assert _execute(service) == "paused"
    finally:
        service.close()

    script.reply = GOOD
    restarted = GenesisService(workspace)
    try:
        assert _resume(restarted) == "completed"
        assert _attempts(restarted) == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]
        _assert_ids_unique(restarted)
    finally:
        restarted.close()


def test_a_run_left_running_after_the_pausing_row_resumes_at_attempt_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    workspace = tmp_path / "ws"
    service = _service(workspace)
    original = service.persistence.transition_run
    refused: list[str] = []

    def no_pause(run_id: str, target: str, expected_version: int) -> dict[str, Any]:
        if target == "paused" and not refused:
            refused.append(target)
            raise RuntimeError("simulated crash before the paused transition")
        return original(run_id, target, expected_version)

    monkeypatch.setattr(service.persistence, "transition_run", no_pause)
    try:
        _execute(service)
        assert refused == ["paused"]
        assert service.get_run(RUN)["status"] == "running"
        assert _attempts(service) == [(1, "process_failed"), (2, "process_failed")]
        assert _marked(service) == [2]
    finally:
        service.close()

    script.reply = GOOD
    restarted = GenesisService(workspace)
    try:
        assert _resume(restarted) == "completed"
        assert _attempts(restarted) == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]
        _assert_ids_unique(restarted)
    finally:
        restarted.close()


# -- criteria 10 and 11: a non-model process still fails the run (pins) -------


def _assert_failed_as_today(service: GenesisService, attempts: int = 2) -> None:
    assert service.get_run(RUN)["status"] == "failed"
    assert _attempts(service) == [(n, "process_failed") for n in range(1, attempts + 1)]
    assert _marked(service) == []
    assert not _paused_by(service)
    with pytest.raises(ValueError, match="RUN_TRANSITION"):
        service.resume_run(RUN)


def test_a_non_model_process_that_raises_on_its_last_attempt_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(tmp_path / "ws", mode="deterministic")

    def raising(_invocation: Any) -> dict[str, Any]:
        raise ValueError("KeyError in study code")

    try:
        assert _execute(service, executor_overrides={"respond": raising}) == "failed"
        _assert_failed_as_today(service)
    finally:
        service.close()


def test_a_non_model_process_whose_outputs_break_the_schema_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(tmp_path / "ws", mode="deterministic")

    def schema_breaking(_invocation: Any) -> dict[str, Any]:
        return {"response": f"{MARKER} not an object"}

    try:
        assert _execute(service, executor_overrides={"respond": schema_breaking}) == "failed"
        _assert_failed_as_today(service)
    finally:
        service.close()


# -- criterion 12: other model failures and the non-failing policies (pins) --


def test_a_model_process_whose_last_attempt_gets_an_http_400_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.http_status = 400
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "failed"
        _assert_failed_as_today(service)
        assert str(_events(service)[-1].get("error", "")).startswith(
            "PROVIDER_HTTP: provider returned HTTP 400"
        )
    finally:
        service.close()


def test_a_model_process_raising_another_exception_on_its_last_attempt_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(tmp_path / "ws")

    def raising(_invocation: Any) -> dict[str, Any]:
        raise ValueError("KeyError in study code")

    try:
        assert _execute(service, executor_overrides={"respond": raising}) == "failed"
        _assert_failed_as_today(service)
    finally:
        service.close()


def test_an_exhausted_invalid_output_under_a_declared_fallback_takes_the_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(
        tmp_path / "ws",
        retry_policy={
            "max_attempts": 2,
            "failure_policy": "use_declared_fallback",
            "fallback_outputs": {"response": {"text": "fallback"}},
        },
    )
    try:
        assert _execute(service) == "completed"
        assert _attempts(service) == [(1, "process_failed"), (2, "process_completed")]
        assert _events(service)[-1]["metadata"].get("fallback") is True
        assert _marked(service) == []
        assert not _paused_by(service)
    finally:
        service.close()


def test_an_exhausted_invalid_output_under_skip_with_event_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opener(monkeypatch)
    service = _service(
        tmp_path / "ws", retry_policy={"max_attempts": 2, "failure_policy": "skip_with_event"}
    )
    try:
        assert _execute(service) == "completed"
        assert _attempts(service) == [(1, "process_failed"), (2, "process_skipped")]
        assert _marked(service) == []
        assert not _paused_by(service)
    finally:
        service.close()


# -- criterion 13: a marker-less ledger is refused as today (pin) -------------


class _Ledger:
    """The in-memory ledger of ``tests/test_pause_during_a_call.py``."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def commit_process_result(self, event, state, artifacts, fail_after=None, **_: Any) -> None:
        event_id = str(event.get("event_id"))
        if any(str(held.get("event_id")) == event_id for held in self.events):
            raise ValueError("IDEMPOTENCY: process-result commit differs")
        self.events.append(dict(event))

    def latest_json_state(self, run_id):
        return None

    def list_events(self, run_id):
        return list(self.events)

    def list_artifacts(self, run_id):
        return []


def test_a_ledger_spent_without_the_marker_is_refused_as_today() -> None:
    from genesis.runtime import (
        ContextEngine,
        ExecutorRegistry,
        ProcessResult,
        RunController,
        Scheduler,
    )

    def controller(process: dict[str, Any], executor: Any, ledger: _Ledger) -> RunController:
        return RunController(
            Scheduler([dict(process)]),
            ExecutorRegistry({"call": executor}),
            ContextEngine({"private": {"allow": []}}),
            persistence=ledger,
            status_provider=lambda: "running",
        )

    process = {
        "id": "call",
        "actors": None,
        "context_policy": "private",
        "trigger": {"phase": 1, "repeat": True},
        "retry_policy": {"max_attempts": 2},
    }

    class Invalid:
        def execute(self, invocation):
            return ProcessResult(
                status="failed", outputs={}, metadata={"code": "OUTPUT_VALIDATION_FAILED"}
            )

    # A ledger as a run that failed before this change left it: two failed
    # attempts, the last at max_attempts, and no marker.
    ledger = _Ledger()
    first = controller(process, Invalid(), ledger)
    try:
        first.run("old-run", phase_limit=2, seed=1)
    except Exception:  # noqa: BLE001 - the failed run raises
        pass
    assert first.status == "failed"
    assert [(e["attempt"], e["kind"]) for e in ledger.events] == [
        (1, "process_failed"),
        (2, "process_failed"),
    ]
    assert all("exhausted" not in (e.get("metadata") or {}) for e in ledger.events)

    calls: list[int] = []

    class Succeeds:
        def execute(self, invocation):
            calls.append(invocation.attempt)
            return ProcessResult(outputs={})

    # Restarted as a model process on the marker-less ledger: no attempt is left.
    model = {**process, "executor": {"mode": "generative", "model_profile": "m"}}
    second = controller(model, Succeeds(), ledger)
    with pytest.raises(Exception, match="no attempt left"):
        second.run("old-run", phase_limit=2, seed=1)
    assert second.status == "failed"
    assert calls == []
    assert len(ledger.events) == 2


# -- criterion 14: failed-then-successful attempts replay as before (pin) -----


def _final_state_digest(service: GenesisService, run_id: str) -> str:
    latest = service.persistence.latest_state(run_id)
    assert latest is not None
    return hashlib.sha256(latest[1]).hexdigest()


def test_a_run_that_recovered_within_its_attempts_replays_to_the_same_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    calls = {"n": 0}

    def bad_then_good(_prompt: str) -> str:
        calls["n"] += 1
        # The first attempt's reply and its repair both break the schema.
        return BAD if calls["n"] <= 2 else GOOD

    script.reply = bad_then_good
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "completed"
        assert _attempts(service) == [(1, "process_failed"), (2, "process_completed")]
        source_digest = _final_state_digest(service, RUN)
        script.prompts.clear()

        replay = service.replay_run(RUN, mode=ReplayMode.FULL)

        assert script.prompts == [], "a full replay must not call the provider"
        assert service.get_run(replay["run_id"])["status"] == "completed"
        assert _final_state_digest(service, replay["run_id"]) == source_digest
    finally:
        service.close()


# -- criterion 15: the pages say what changed --------------------------------

ROOT = Path(__file__).resolve().parents[1]


def test_the_readme_says_exhausted_invalid_output_pauses() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    provider = next(
        line for line in text.splitlines() if "Provider problems pause instead of failing" in line
    )
    assert "output_invalid" in provider
    run_control = next(line for line in text.splitlines() if "**Run control**" in line)
    assert "output_invalid" in run_control or "invalid output" in run_control


def test_the_architecture_reliability_section_names_output_invalid() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    section = page.read_text(encoding="utf-8").split("## 8.", 1)[1].split("\n## ", 1)[0]
    provider = next(line for line in section.splitlines() if line.startswith("- **Provider:**"))
    assert "output_invalid" in provider


def test_the_pilot_page_records_how_finding_3_was_settled() -> None:
    page = ROOT / "docs" / "findings" / "2026-11-28-gemini-pilot.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    text = page.read_text(encoding="utf-8")
    assert "output_invalid" in text
    assert "paused-run-replays" in text
