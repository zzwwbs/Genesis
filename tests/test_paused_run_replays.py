"""A full replay of a run that paused on invalid output and was resumed completes.

Issue #82 (pilot finding 3, second part of ``exhausted-actor-pauses``, plan
decision ``d36``): a run whose model process spent its attempts on invalid
output pauses with ``paused_by.kind == "output_invalid"`` and a resume retries
the invocation at attempts numbered after the failed ones (#80). A failed
attempt commits no artifact, so a full replay fails those attempts with
``REPLAY_RECORD_MISSING``; the replay child is a new run with no marker of its
own, so it stopped at the bare ``max_attempts`` and never reached the attempt
the source recorded as successful. A full replay now takes each invocation's
attempt limit from the source's ``output_invalid`` markers, reaches that
attempt, calls no provider, and ends with the source's final state digest.

The runs are built as ``tests/test_exhausted_actor_pauses.py`` builds them: a
scripted provider behind a faked ``providers._OPENER.open``, so the real
``ProviderExecutor`` and output-schema validation run. Nothing leaves the
machine. The entry points are ``GenesisService.execute_run``, ``resume_run``,
``replay_run``, ``replay_preview``, ``trace_run``, ``get_run``, ``list_runs``
and ``persistence.latest_state``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.test_exhausted_actor_pauses import (
    BAD,
    GOOD,
    RUN,
    _execute,
    _opener,
    _resume,
    _Script,
    _service,
)

ROOT = Path(__file__).resolve().parents[1]


# -- helpers --------------------------------------------------------------------


def _respond_events(service: GenesisService, run_id: str) -> list[dict[str, Any]]:
    return [
        event
        for event in service.trace_run(run_id, evidence=False)
        if event.get("process_id") == "respond"
    ]


def _attempts(
    service: GenesisService, run_id: str, actor: str | None = None
) -> list[tuple[int, str]]:
    return [
        (int(event["attempt"]), str(event["kind"]))
        for event in _respond_events(service, run_id)
        if actor is None or actor in (event.get("actors") or [])
    ]


def _marked_rows(service: GenesisService, run_id: str) -> list[dict[str, Any]]:
    return [
        event
        for event in service.trace_run(run_id, evidence=False)
        if "exhausted" in (event.get("metadata") or {})
    ]


def _assert_ids_unique(service: GenesisService, run_id: str) -> None:
    ids = [event["event_id"] for event in service.trace_run(run_id, evidence=False)]
    assert len(ids) == len(set(ids)), ids


def _final_state_digest(service: GenesisService, run_id: str) -> str:
    latest = service.persistence.latest_state(run_id)
    assert latest is not None
    return hashlib.sha256(latest[1]).hexdigest()


def _children(service: GenesisService) -> list[dict[str, Any]]:
    return [run for run in service.list_runs() if str(run["id"]) != RUN]


def _source_snapshot(service: GenesisService) -> tuple[Any, ...]:
    """What the replay must only read: the source's ledger, record and state."""
    return (
        [dict(event) for event in service.trace_run(RUN, evidence=False)],
        service.get_run(RUN)["status"],
        len(service.get_run(RUN).get("executions") or []),
        _final_state_digest(service, RUN),
    )


def _replay_completes_like_the_source(
    service: GenesisService, script: _Script, expected: list[tuple[int, str]]
) -> dict[str, Any]:
    """Fully replay the completed source; check the child against it."""
    assert service.get_run(RUN)["status"] == "completed"
    source_digest = _final_state_digest(service, RUN)
    before = _source_snapshot(service)
    script.prompts.clear()

    replay = service.replay_run(RUN, mode=ReplayMode.FULL)

    child = replay["run_id"]
    assert child != RUN
    assert script.prompts == [], "a full replay must not call the provider"
    assert service.get_run(child)["status"] == "completed"
    assert _final_state_digest(service, child) == source_digest
    assert _attempts(service, child) == expected
    assert _marked_rows(service, child) == []
    _assert_ids_unique(service, child)
    assert _source_snapshot(service) == before
    return replay


# -- criterion 1: a paused-and-resumed generative run replays ------------------


def test_a_paused_and_resumed_generative_run_replays_to_the_same_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        script.reply = GOOD
        assert _resume(service) == "completed"
        assert _attempts(service, RUN) == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]

        _replay_completes_like_the_source(
            service,
            script,
            [(1, "process_failed"), (2, "process_failed"), (3, "process_completed")],
        )
        # The child's failed attempts are the recorded-executor misses, as for
        # a run that recovered within its attempts.
        (child,) = _children(service)
        failed = [
            event
            for event in _respond_events(service, str(child["id"]))
            if event["kind"] == "process_failed"
        ]
        assert len(failed) == 2
        assert all("REPLAY_RECORD_MISSING" in str(event.get("error", "")) for event in failed)
        # All three child attempts belong to one turn: one invocation id.
        assert len({e["invocation_id"] for e in _respond_events(service, str(child["id"]))}) == 1
    finally:
        service.close()


# -- criterion 2: a source that paused twice -----------------------------------


def test_a_source_that_paused_twice_replays_to_attempt_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        assert _resume(service) == "paused"
        script.reply = GOOD
        assert _resume(service) == "completed"
        source_events = _respond_events(service, RUN)
        assert _attempts(service, RUN) == [(n, "process_failed") for n in (1, 2, 3, 4)] + [
            (5, "process_completed")
        ]
        assert [
            int(e["attempt"])
            for e in source_events
            if (e.get("metadata") or {}).get("exhausted") == "output_invalid"
        ] == [2, 4]

        _replay_completes_like_the_source(
            service,
            script,
            [(n, "process_failed") for n in (1, 2, 3, 4)] + [(5, "process_completed")],
        )
    finally:
        service.close()


# -- criterion 3: a semantic-evaluator process ---------------------------------


def test_a_paused_and_resumed_semantic_evaluator_run_replays_to_the_same_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws", mode="semantic-evaluator")
    try:
        assert _execute(service) == "paused"
        script.reply = GOOD
        assert _resume(service) == "completed"

        _replay_completes_like_the_source(
            service,
            script,
            [(1, "process_failed"), (2, "process_failed"), (3, "process_completed")],
        )
    finally:
        service.close()


# -- criterion 4: the concurrent batch path ------------------------------------


def _concurrent_service(workspace: Path) -> GenesisService:
    return _service(
        workspace, actors=["actor-ok", "actor-bad"], model_profile={"max_concurrency": 2}
    )


def test_a_source_paused_in_a_concurrent_batch_replays_to_the_same_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.reply = lambda prompt: BAD if "actor-bad" in prompt else GOOD
    service = _concurrent_service(tmp_path / "ws")
    try:
        assert _execute(service, max_concurrency=2) == "paused"
        decision = service.get_run(RUN)["executions"][-1]["processes"]["respond"]
        assert decision["concurrent"] is True, decision
        script.reply = GOOD
        assert _resume(service) == "completed"
        source_digest = _final_state_digest(service, RUN)
        script.prompts.clear()

        replay = service.replay_run(RUN, mode=ReplayMode.FULL)

        child = replay["run_id"]
        assert script.prompts == [], "a full replay must not call the provider"
        assert service.get_run(child)["status"] == "completed"
        assert _final_state_digest(service, child) == source_digest
        assert _attempts(service, child, "actor-ok") == [(1, "process_completed")]
        assert _attempts(service, child, "actor-bad") == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
    finally:
        service.close()


# -- criterion 5: the grant goes only to the invocation that earned it ---------


def test_the_grant_goes_only_to_the_actor_whose_source_invocation_carries_the_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Actor B recovered within its attempts in the source; actor A paused.

    In the child, A goes on to the attempt its marker earned, and B makes
    exactly its recorded attempts: it is offered no attempt beyond
    ``max_attempts`` and none past its recorded success.
    """
    script = _opener(monkeypatch)
    calls = {"b": 0}

    def reply(prompt: str) -> str:
        if "actor-a" in prompt:
            return BAD
        calls["b"] += 1
        # B's first attempt's reply and its repair both break the schema.
        return BAD if calls["b"] <= 2 else GOOD

    script.reply = reply
    service = _service(
        tmp_path / "ws", actors=["actor-b", "actor-a"], model_profile={"max_concurrency": 2}
    )
    try:
        assert _execute(service, max_concurrency=2) == "paused"
        assert _attempts(service, RUN, "actor-b") == [
            (1, "process_failed"),
            (2, "process_completed"),
        ]
        marked_actors = [
            list(e["actors"])
            for e in _respond_events(service, RUN)
            if (e.get("metadata") or {}).get("exhausted") == "output_invalid"
        ]
        assert marked_actors == [["actor-a"]]
        script.reply = GOOD
        assert _resume(service) == "completed"
        source_digest = _final_state_digest(service, RUN)
        script.prompts.clear()

        replay = service.replay_run(RUN, mode=ReplayMode.FULL)

        child = replay["run_id"]
        assert script.prompts == []
        assert service.get_run(child)["status"] == "completed"
        assert _final_state_digest(service, child) == source_digest
        assert _attempts(service, child, "actor-b") == [
            (1, "process_failed"),
            (2, "process_completed"),
        ]
        assert _attempts(service, child, "actor-a") == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
    finally:
        service.close()


# -- criterion 6: a source left paused -----------------------------------------


def test_a_source_left_paused_with_no_recorded_output_is_refused_by_the_evidence_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6(a): pins the existing evidence gate, which runs before any grant."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        before = _source_snapshot(service)
        script.prompts.clear()

        with pytest.raises(ValueError) as raised:
            service.replay_run(RUN, mode=ReplayMode.FULL)

        message = str(raised.value)
        assert message.startswith("REPLAY_EVIDENCE_INCOMPLETE"), message
        assert "respond" in message
        assert _children(service) == []
        assert script.prompts == []
        assert _source_snapshot(service) == before
    finally:
        service.close()


def test_a_concurrent_source_left_paused_replays_to_the_granted_limit_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6(b): the child tries actor-bad up to 2 x 2 = 4 attempts, then fails."""
    script = _opener(monkeypatch)
    script.reply = lambda prompt: BAD if "actor-bad" in prompt else GOOD
    service = _concurrent_service(tmp_path / "ws")
    try:
        assert _execute(service, max_concurrency=2) == "paused"
        before = _source_snapshot(service)
        script.prompts.clear()

        with pytest.raises(ValueError) as raised:
            service.replay_run(RUN, mode=ReplayMode.FULL)

        message = str(raised.value)
        assert message.startswith("REPLAY_RECORD_MISSING"), message
        assert "attempt=4" in message, message
        assert "actors=['actor-bad']" in message, message
        assert script.prompts == [], "a full replay must not call the provider"

        (child,) = _children(service)
        child_id = str(child["id"])
        assert service.get_run(child_id)["status"] == "failed"
        assert _attempts(service, child_id, "actor-ok") == [(1, "process_completed")]
        assert _attempts(service, child_id, "actor-bad") == [
            (n, "process_failed") for n in (1, 2, 3, 4)
        ]
        assert _marked_rows(service, child_id) == []
        _assert_ids_unique(service, child_id)
        assert _source_snapshot(service) == before
    finally:
        service.close()


# -- criterion 7: a marker-less source replays as before (pin) -----------------


def test_a_marker_less_source_replays_with_the_same_child_ledger_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    calls = {"n": 0}

    def bad_then_good(_prompt: str) -> str:
        calls["n"] += 1
        return BAD if calls["n"] <= 2 else GOOD

    script.reply = bad_then_good
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "completed"
        assert _marked_rows(service, RUN) == []
        _replay_completes_like_the_source(
            service, script, [(1, "process_failed"), (2, "process_completed")]
        )
    finally:
        service.close()


# -- #199 criterion 1: a partial replay reaches the recorded attempt ------------


def test_a_partial_replay_of_a_paused_and_resumed_run_reaches_the_recorded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frozen prefix crosses the resumed invocation (#199, replacing #82's pin).

    #82 pinned that a partial replay got no grant: the child failed attempts 1
    and 2 of the frozen prefix and the replay raised ``REPLAY_PREFIX_DIVERGED``.
    The prefix is replayed from recordings, so it now gets the grant full
    replay gets and reaches attempt 3 with no provider call.
    """
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        script.reply = GOOD
        assert _resume(service) == "completed"
        source_digest = _final_state_digest(service, RUN)
        preview = service.replay_preview(RUN, mode=ReplayMode.PARTIAL, boundary="phase:1")
        before = _source_snapshot(service)
        script.prompts.clear()

        replay = service.replay_run(
            RUN,
            mode=ReplayMode.PARTIAL,
            boundary="phase:1",
            preview_token=preview["preview_token"],
        )

        child_id = str(replay["run_id"])
        assert [str(child["id"]) for child in _children(service)] == [child_id]
        assert script.prompts == [], "the frozen prefix must not call the provider"
        assert service.get_run(child_id)["status"] == "completed"
        assert _final_state_digest(service, child_id) == source_digest
        assert _attempts(service, child_id) == [
            (1, "process_failed"),
            (2, "process_failed"),
            (3, "process_completed"),
        ]
        assert _marked_rows(service, child_id) == []
        _assert_ids_unique(service, child_id)
        assert _source_snapshot(service) == before
    finally:
        service.close()


# -- criterion 10: the pages say what changed ----------------------------------


def test_the_architecture_full_replay_line_names_the_recorded_executor_and_the_grant() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    section = page.read_text(encoding="utf-8").split("### 5.5", 1)[1].split("\n### ", 1)[0]
    full = next(line for line in section.splitlines() if line.startswith("- **FULL**"))
    assert "fresh generative draws" not in full, full
    assert "_RecordedExecutor" in full, full
    assert "output_invalid" in full, full


def test_the_pilot_page_says_finding_3_replay_is_settled_by_82() -> None:
    page = ROOT / "docs" / "findings" / "2026-11-28-gemini-pilot.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    text = page.read_text(encoding="utf-8")
    finding = text.split("### 3.", 1)[1].split("\n### ", 1)[0]
    assert "paused-run-replays" in finding
    assert "#82" in finding, finding
