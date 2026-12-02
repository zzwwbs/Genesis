"""Issue #127: a session read never waits for an assistant model call.

Finding 6 of the 2026-11-30 heatwave end-to-end test: a status read timed out
after 60 s while an elicitation model call was running, because every read of
``ElicitationSessionStore`` entered the same lock that ``run_idempotent`` holds
across the mutation, and the mutation for ``/draft`` and ``/messages`` includes
the provider call.

The slow call is a scripted provider whose ``generate`` signals that it has been
entered and then waits on a ``threading.Event``. Every wait here has a timeout and
the blocking event is released in a ``finally``, so a failing test fails and never
hangs the suite.
"""

from __future__ import annotations

import json as _json
import multiprocessing
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient

from genesis.app import create_app
from genesis.elicitation import ElicitationSessionStore
from genesis.providers import ProviderResponse
from genesis.service import GenesisService
from tests.test_elicitation_api import _profile
from tests.test_elicitation_approval import StageScriptedProvider

SPEC_ID = "api-study"  # created by ``_profile``
BOUND = 3.0  # seconds a read may take while the model call is blocked
SETTLE = 0.5  # seconds a queued mutation is given to (wrongly) start
LONG = 30.0  # seconds for anything that is expected to finish


def _is_evaluation(prompt: str) -> bool:
    return "Evaluate the researcher's most recent answer" in prompt


class BlockingProvider(StageScriptedProvider):
    """The stage-approval scripted provider, whose draft or evaluation call can be
    made to block until released, or to raise, and whose drafted title can be set."""

    block_draft: ClassVar[bool] = False
    block_evaluation: ClassVar[bool] = False
    raise_on_draft: ClassVar[bool] = False
    draft_title: ClassVar[str | None] = None
    entered: ClassVar[threading.Event] = threading.Event()
    release: ClassVar[threading.Event] = threading.Event()
    draft_calls: ClassVar[list[str]] = []
    events: ClassVar[list[str]] = []
    saved_at_entry: ClassVar[dict[str, set[tuple[str, str]]]] = {}
    events_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def record(cls, event: str) -> None:
        with cls.events_lock:
            cls.events.append(event)

    def generate(self, request) -> ProviderResponse:
        evaluation = _is_evaluation(request.prompt)
        if not evaluation:
            type(self).draft_calls.append(request.prompt)
            if type(self).raise_on_draft:
                raise RuntimeError("the provider is down")
        blocks = type(self).block_evaluation if evaluation else type(self).block_draft
        if blocks:
            type(self).record("provider-entered")
            type(self).entered.set()
            if not type(self).release.wait(LONG):
                raise RuntimeError("the test never released the blocked provider call")
            type(self).record("provider-released")
        response = super().generate(request)
        title = type(self).draft_title
        if evaluation or title is None:
            return response
        payload = _json.loads(response.text)
        payload["operations"] = [{"op": "replace", "path": "/study/title", "value": title}]
        payload["evidence"] = [{"target": "/study/title", "source_turns": [1]}]
        text = _json.dumps(payload)
        return ProviderResponse(text, self.provider, "m", "req-title", parsed=payload)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", BlockingProvider)
    monkeypatch.setattr(BlockingProvider, "block_draft", False)
    monkeypatch.setattr(BlockingProvider, "block_evaluation", False)
    monkeypatch.setattr(BlockingProvider, "raise_on_draft", False)
    monkeypatch.setattr(BlockingProvider, "draft_title", None)
    monkeypatch.setattr(BlockingProvider, "entered", threading.Event())
    monkeypatch.setattr(BlockingProvider, "release", threading.Event())
    monkeypatch.setattr(BlockingProvider, "draft_calls", [])
    monkeypatch.setattr(BlockingProvider, "events", [])
    monkeypatch.setattr(BlockingProvider, "saved_at_entry", {})
    test_client = TestClient(create_app(tmp_path / "workspace"), base_url="http://127.0.0.1")
    _profile(test_client)
    try:
        yield test_client
    finally:
        # Never leave a request thread parked in the provider, nor one that would
        # outlive this test and write into the next test's records.
        BlockingProvider.release.set()
        while _CALLS:
            _CALLS.pop().join(LONG)


# --- helpers ------------------------------------------------------------------------


_CALLS: list[_Call] = []


class _Call:
    """One call run in a daemon thread, joined with a timeout."""

    def __init__(self, fn: Callable[[], Any]) -> None:
        _CALLS.append(self)
        self.result: Any = None
        self.error: BaseException | None = None
        self.finished_at: float | None = None
        self._thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self._thread.start()

    def _run(self, fn: Callable[[], Any]) -> None:
        try:
            self.result = fn()
        except BaseException as exc:  # reported by ``value``
            self.error = exc
        finally:
            self.finished_at = time.monotonic()

    def join(self, timeout: float) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def value(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.result


def _store_path(tmp_path: Path) -> Path:
    return tmp_path / "workspace" / ".genesis" / "elicitation-sessions.json"


def _start(client: TestClient) -> str:
    started = client.post(
        "/elicitation/sessions",
        json={
            "specification_id": SPEC_ID,
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        },
    )
    assert started.status_code == 201, started.text
    return str(started.json()["session_id"])


def _ready_to_draft(client: TestClient) -> str:
    session_id = _start(client)
    answered = client.post(
        f"/elicitation/sessions/{session_id}/messages",
        json={"answer": "A foundation answer.", "response_mode": "free_form"},
    )
    assert answered.status_code == 200, answered.text
    view = answered.json()
    assert view["status"] == "awaiting_approval"
    assert view["stages"][view["current_stage"]]["status"] == "draft_ready"
    return session_id


def _in_review_with_patch(client: TestClient) -> str:
    """A session in review mode whose stage has a pending patch."""
    session_id = _ready_to_draft(client)
    drafted = client.post(f"/elicitation/sessions/{session_id}/draft")
    assert drafted.status_code == 200, drafted.text
    view = drafted.json()
    assert view["stages"][view["current_stage"]]["review_mode"] is True
    return session_id


def _read(client: TestClient, session_id: str) -> dict[str, Any]:
    response = client.get(f"/elicitation/sessions/{session_id}")
    assert response.status_code == 200, response.text
    return dict(response.json())


def _summary(view: dict[str, Any]) -> dict[str, Any]:
    return {key: view[key] for key in ("status", "current_stage", "turns")}


def _block(*, draft: bool = False, evaluation: bool = False) -> None:
    BlockingProvider.block_draft = draft
    BlockingProvider.block_evaluation = evaluation


def _wait_entered() -> None:
    assert BlockingProvider.entered.wait(LONG), "the provider call was never entered"


def _answered_within_bound(call: _Call) -> Any:
    answered = call.join(BOUND)
    released = BlockingProvider.release.is_set()
    assert answered, f"the read did not answer within {BOUND} s while the model call was blocked"
    assert not released
    response = call.value()
    assert response.status_code == 200, response.text
    return response


def _stored(tmp_path: Path, session_id: str) -> dict[str, Any]:
    """The session as saved, read by a fresh store on the same file."""
    dumped = ElicitationSessionStore(_store_path(tmp_path)).get(session_id).model_dump(mode="json")
    return dict(dumped)


def _without(snapshot: dict[str, Any], *names: str) -> dict[str, Any]:
    return {key: value for key, value in snapshot.items() if key not in names}


def _saved_idempotency_keys(tmp_path: Path) -> set[tuple[str, str]]:
    saved = _json.loads(_store_path(tmp_path).read_text())
    return {(entry[0], entry[1]) for entry in saved.get("idempotency", [])}


# --- criteria 1 to 4: reads during a model call -------------------------------------


def test_a_session_read_answers_while_a_draft_is_in_its_model_call(client: TestClient) -> None:
    """Criterion 1, the regression test for finding 6, and criterion 4.

    On the base the read waits on the store lock until the provider is released.
    """
    session_id = _ready_to_draft(client)
    before = _read(client, session_id)
    _block(draft=True)
    draft = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft"))
    try:
        _wait_entered()
        read = _Call(lambda: client.get(f"/elicitation/sessions/{session_id}"))
        response = _answered_within_bound(read)
        assert _summary(response.json()) == _summary(before)
    finally:
        BlockingProvider.release.set()
    assert draft.join(LONG), "the draft did not finish after the provider was released"

    drafted = draft.value()
    assert drafted.status_code == 200, drafted.text
    after = _read(client, session_id)
    assert after["status"] == "awaiting_approval"
    stage = after["stages"][after["current_stage"]]
    assert stage["status"] == "awaiting_approval"
    assert stage["review_mode"] is True
    assert "preview" in after["allowed_actions"]
    assert after["pending_preview"] is None
    assert len(BlockingProvider.draft_calls) == 1


def test_the_session_list_answers_while_a_draft_is_in_its_model_call(
    client: TestClient,
) -> None:
    """Criterion 2, the list endpoint."""
    session_id = _ready_to_draft(client)
    before = client.get("/elicitation/sessions")
    assert before.status_code == 200
    _block(draft=True)
    draft = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft"))
    try:
        _wait_entered()
        listed = _Call(lambda: client.get("/elicitation/sessions"))
        response = _answered_within_bound(listed)
        assert response.json() == before.json()
    finally:
        BlockingProvider.release.set()
    assert draft.join(LONG)
    assert draft.value().status_code == 200


def test_a_session_read_answers_while_a_message_is_being_evaluated(
    client: TestClient,
) -> None:
    """Criterion 2, a read during ``/messages`` whose evaluation call blocks."""
    session_id = _start(client)
    before = _read(client, session_id)
    assert before["status"] == "awaiting_answer"
    _block(evaluation=True)
    message = _Call(
        lambda: client.post(
            f"/elicitation/sessions/{session_id}/messages",
            json={"answer": "A foundation answer.", "response_mode": "free_form"},
        )
    )
    try:
        _wait_entered()
        read = _Call(lambda: client.get(f"/elicitation/sessions/{session_id}"))
        response = _answered_within_bound(read)
        assert _summary(response.json()) == _summary(before)
    finally:
        BlockingProvider.release.set()
    assert message.join(LONG)
    answered = message.value()
    assert answered.status_code == 200, answered.text
    assert answered.json()["status"] == "awaiting_approval"


def test_the_specification_read_answers_while_a_draft_is_in_its_model_call(
    client: TestClient,
) -> None:
    """Criterion 3: a read outside the elicitation store is not held by the call."""
    session_id = _ready_to_draft(client)
    before = client.get(f"/specifications/{SPEC_ID}")
    assert before.status_code == 200
    _block(draft=True)
    draft = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft"))
    try:
        _wait_entered()
        read = _Call(lambda: client.get(f"/specifications/{SPEC_ID}"))
        response = _answered_within_bound(read)
        assert response.json()["version"] == before.json()["version"]
    finally:
        BlockingProvider.release.set()
    assert draft.join(LONG)
    assert draft.value().status_code == 200


# --- criteria 5 and 6: mutations stay serial ----------------------------------------


@pytest.fixture
def recorded(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Record when each mutation callback routed through
    ``execute_elicitation_mutation`` is entered and left, and which idempotency
    records were saved when it was entered."""
    original = GenesisService.execute_elicitation_mutation
    saved_at_entry = BlockingProvider.saved_at_entry

    def recording(self: GenesisService, session_id: str, **kwargs: Any) -> dict[str, Any]:
        operation = str(kwargs["operation"])
        key = kwargs.get("idempotency_key")
        label = f"{operation}:{key}"
        inner = kwargs["mutation"]

        def mutation() -> dict[str, Any]:
            saved_at_entry[label] = _saved_idempotency_keys(tmp_path)
            BlockingProvider.record(f"enter {label}")
            try:
                return dict(inner())
            finally:
                BlockingProvider.record(f"leave {label}")

        return dict(original(self, session_id, **{**kwargs, "mutation": mutation}))

    monkeypatch.setattr(GenesisService, "execute_elicitation_mutation", recording)
    return BlockingProvider.events


def test_a_second_mutation_waits_until_the_first_and_its_record_are_done(
    client: TestClient, recorded: list[str], tmp_path: Path
) -> None:
    """Criterion 5: ``/cancel`` sent while ``/draft`` is in its provider call starts
    only after the draft's callback returned and its idempotency record was saved.
    The order is observed inside the service, not from the responses."""
    session_id = _ready_to_draft(client)
    recorded.clear()  # the setup's own message
    _block(draft=True)
    draft = _Call(
        lambda: client.post(
            f"/elicitation/sessions/{session_id}/draft", headers={"Idempotency-Key": "draft-1"}
        )
    )
    try:
        _wait_entered()
        cancel = _Call(
            lambda: client.post(
                f"/elicitation/sessions/{session_id}/cancel",
                headers={"Idempotency-Key": "cancel-1"},
            )
        )
        assert not cancel.join(SETTLE), "the cancel finished while the draft was in its call"
        assert "enter cancel:cancel-1" not in recorded
    finally:
        BlockingProvider.release.set()
    assert draft.join(LONG) and cancel.join(LONG)
    assert draft.value().status_code == 200, draft.value().text
    assert cancel.value().status_code == 200, cancel.value().text

    assert recorded == [
        "enter draft:draft-1",
        "provider-entered",
        "provider-released",
        "leave draft:draft-1",
        "enter cancel:cancel-1",
        "leave cancel:cancel-1",
    ]
    assert (session_id, "draft-1") in BlockingProvider.saved_at_entry["cancel:cancel-1"]


def test_a_read_answers_while_a_second_mutation_waits_behind_the_first(
    client: TestClient, recorded: list[str]
) -> None:
    """Criteria 1 and 5 together: a mutation queued behind a blocked draft holds
    nothing a read needs, and still has not started when the read answers."""
    session_id = _ready_to_draft(client)
    recorded.clear()  # the setup's own message
    before = _read(client, session_id)
    _block(draft=True)
    draft = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft"))
    try:
        _wait_entered()
        second = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft"))
        assert not second.join(SETTLE)
        read = _Call(lambda: client.get(f"/elicitation/sessions/{session_id}"))
        response = _answered_within_bound(read)
        assert _summary(response.json()) == _summary(before)
        assert recorded.count("enter draft:None") == 1
    finally:
        BlockingProvider.release.set()
    assert draft.join(LONG) and second.join(LONG)
    assert draft.value().status_code == 200, draft.value().text
    entries = [event for event in recorded if event.startswith(("enter", "leave"))]
    assert entries == [
        "enter draft:None",
        "leave draft:None",
        "enter draft:None",
        "leave draft:None",
    ]


def test_an_idempotent_replay_during_the_call_returns_the_first_result(
    client: TestClient,
) -> None:
    """Criterion 6: the replay waits, returns the first request's result, and the
    provider is called for one draft only."""
    session_id = _ready_to_draft(client)
    headers = {"Idempotency-Key": "draft-once"}
    _block(draft=True)
    first = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft", headers=headers))
    try:
        _wait_entered()
        replay = _Call(
            lambda: client.post(f"/elicitation/sessions/{session_id}/draft", headers=headers)
        )
        assert not replay.join(SETTLE), "the replay answered before the first draft finished"
    finally:
        BlockingProvider.release.set()
    assert first.join(LONG) and replay.join(LONG)
    assert first.value().status_code == 200, first.value().text
    assert replay.value().status_code == 200, replay.value().text
    assert replay.value().json() == first.value().json()
    assert len(BlockingProvider.draft_calls) == 1


# --- criterion 7: a process killed during the provider call -------------------------


class _ChildBlockingProvider(StageScriptedProvider):
    """Installed in the spawned child: signals entry to the draft call by
    creating a file, then blocks until the parent kills the process."""

    signal: ClassVar[str] = ""

    def generate(self, request) -> ProviderResponse:
        if not _is_evaluation(request.prompt):
            Path(type(self).signal).touch()
            time.sleep(300)
        return super().generate(request)


def _draft_in_child(workspace: str, session_id: str, signal: str) -> None:
    os.environ["GENESIS_INTENT_CHECK"] = "0"
    import genesis.service as service_module

    _ChildBlockingProvider.signal = signal
    service_module.OpenAICompatibleProvider = _ChildBlockingProvider  # type: ignore[misc]
    service = GenesisService(Path(workspace))
    service.execute_elicitation_mutation(
        session_id,
        operation="draft",
        payload={},
        expected_version=None,
        idempotency_key="child-draft",
        mutation=lambda: service.draft_elicitation(session_id),
    )


def test_a_process_killed_in_its_model_call_leaves_the_saved_session_and_no_lock(
    client: TestClient, tmp_path: Path
) -> None:
    """Criterion 7. On the base the parent's read waits on the lock the child holds."""
    session_id = _ready_to_draft(client)
    reference_view = _read(client, session_id)
    reference = _stored(tmp_path, session_id)
    signal = tmp_path / "child-entered-provider"
    context = multiprocessing.get_context("spawn")
    child = context.Process(
        target=_draft_in_child,
        args=(str(tmp_path / "workspace"), session_id, str(signal)),
        daemon=True,
    )
    child.start()
    read: _Call | None = None
    try:
        deadline = time.monotonic() + 60
        while not signal.exists():
            assert child.is_alive(), f"the child exited early with code {child.exitcode}"
            assert time.monotonic() < deadline, "the child never entered the provider call"
            time.sleep(0.05)
        read = _Call(lambda: client.get(f"/elicitation/sessions/{session_id}"))
        answered = read.join(BOUND)
        assert answered, f"the read did not answer within {BOUND} s while the child was blocked"
        response = read.value()
        assert response.status_code == 200, response.text
        assert response.json() == reference_view
    finally:
        child.kill()
        child.join(10)
    assert not child.is_alive(), "the child was not killed"
    if read is not None:
        read.join(LONG)

    fresh = ElicitationSessionStore(_store_path(tmp_path))
    after = _Call(lambda: fresh.get(session_id).model_dump(mode="json"))
    assert after.join(LONG), "a fresh store could not read after the child was killed"
    assert after.value() == reference

    def mutate() -> dict[str, Any]:
        updated = fresh.update(
            session_id, lambda session: setattr(session, "current_question", "After the kill.")
        )
        return {"question": updated.current_question}

    mutation = _Call(lambda: fresh.run_idempotent(session_id, "after-kill", "payload", mutate))
    assert mutation.join(LONG), "a mutation after the kill waited on a lock left held"
    assert mutation.value() == {"question": "After the kill."}
    assert _stored(tmp_path, session_id)["current_question"] == "After the kill."


# --- criterion 8: a preview during a blocked redraft --------------------------------


def test_a_preview_during_a_blocked_redraft_never_outlives_the_new_patch(
    client: TestClient, tmp_path: Path
) -> None:
    """Criterion 8. On the base the preview waits behind the draft's lock."""
    session_id = _in_review_with_patch(client)
    old_patch = _stored(tmp_path, session_id)["pending_patch"]
    assert old_patch is not None
    BlockingProvider.draft_title = "Redrafted title"
    _block(draft=True)
    redraft = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft"))
    try:
        _wait_entered()
        preview = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/preview"))
        answered = preview.join(BOUND)
        released = BlockingProvider.release.is_set()
        assert answered, f"the preview was blocked by the draft for more than {BOUND} s"
        assert not released
        response = preview.value()
        if response.status_code != 200:
            assert response.json()["error"]["code"] == "ELICITATION_STATE_CONFLICT", response.text
    finally:
        BlockingProvider.release.set()
    assert redraft.join(LONG)
    assert redraft.value().status_code == 200, redraft.value().text

    stored = _stored(tmp_path, session_id)
    assert stored["pending_preview"] is None
    assert stored["pending_patch"] is not None
    assert stored["pending_patch"] != old_patch
    assert stored["pending_patch"]["operations"] == [
        {"op": "replace", "path": "/study/title", "value": "Redrafted title"}
    ]
    assert _read(client, session_id)["pending_preview"] is None


# --- criterion 9: a provider call that raises ---------------------------------------


def test_a_raising_model_call_saves_only_its_attempts_and_leaves_no_lock(
    client: TestClient, tmp_path: Path
) -> None:
    """Criterion 9."""
    session_id = _ready_to_draft(client)
    reference = _stored(tmp_path, session_id)
    BlockingProvider.raise_on_draft = True

    failed = client.post(f"/elicitation/sessions/{session_id}/draft")

    assert failed.status_code == 422, failed.text
    assert failed.json()["error"]["code"] == "ASSISTANT_UNAVAILABLE"
    stored = _stored(tmp_path, session_id)
    ignored = ("last_assistant_attempts", "updated_at")
    assert _without(stored, *ignored) == _without(reference, *ignored)
    assert [item["status"] for item in stored["last_assistant_attempts"]] == ["unavailable"]

    read = _Call(lambda: client.get(f"/elicitation/sessions/{session_id}"))
    assert read.join(BOUND), "a read after the raising call waited on a lock"
    assert read.value().status_code == 200

    fresh = ElicitationSessionStore(_store_path(tmp_path))

    def mutate() -> dict[str, Any]:
        fresh.update(session_id, lambda s: setattr(s, "current_question", "After the raise."))
        return {"ok": True}

    store_mutation = _Call(lambda: fresh.run_idempotent(session_id, None, "payload", mutate))
    assert store_mutation.join(BOUND), "a store mutation after the raise waited on a lock"
    assert store_mutation.value() == {"ok": True}

    BlockingProvider.raise_on_draft = False
    redraft = _Call(lambda: client.post(f"/elicitation/sessions/{session_id}/draft"))
    assert redraft.join(LONG), "a draft after the raise waited on a lock left held"
    assert redraft.value().status_code == 200, redraft.value().text
