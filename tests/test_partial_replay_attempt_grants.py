"""A partial or branch replay across a resumed invocation reaches the recorded attempt.

Issue #199 (``replay-boundaries`` slice 2, ``replay-across-resumed-invocation``):
#82 gave **full** replay the attempt allowance an ``output_invalid`` pause
earns. A partial or branch replay got none, so a frozen prefix holding an
invocation that paused and was resumed failed attempts 1 and 2 (a failed
attempt commits no artifact) and stopped at the bare ``max_attempts``, before
the attempt the source recorded as successful: the replay raised
``REPLAY_PREFIX_DIVERGED`` and left a failed child. The frozen prefix now gets
the grant full replay computes from the source's lineage, restricted to the
invocations inside the prefix; the live suffix starts at the declared limit;
and a prefix the records cannot reach is refused with
``REPLAY_ATTEMPTS_UNREACHABLE`` before a child run exists.

The runs are built as ``tests/test_exhausted_actor_pauses.py`` builds them: a
scripted provider behind a faked ``providers._OPENER.open``, so the real
``ProviderExecutor`` and output-schema validation run, and ``_Script.prompts``
counts the provider calls. Nothing leaves the machine. The entry points are
``GenesisService.execute_run``, ``resume_run``, ``replay_preview``,
``replay_run``, ``trace_run``, ``get_run``, ``list_runs``,
``persistence.latest_state``, ``POST /runs/{id}/replays/preview``,
``POST /runs/{id}/replays`` and ``genesis.cli.main``.

Criterion 1 is ``tests/test_paused_run_replays.py::
test_a_partial_replay_of_a_paused_and_resumed_run_reaches_the_recorded_attempt``.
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
    KEY_ENV,
    RUN,
    _execute,
    _opener,
    _resume,
    _Script,
    _service,
)

CODE = "REPLAY_ATTEMPTS_UNREACHABLE"
PAUSED_ONCE = [(1, "process_failed"), (2, "process_failed"), (3, "process_completed")]
ROUNDS_STUDY = "rounds-study"


# -- helpers --------------------------------------------------------------------


def _respond_events(service: GenesisService, run_id: str) -> list[dict[str, Any]]:
    return [
        event
        for event in service.trace_run(run_id, evidence=False)
        if event.get("process_id") == "respond"
    ]


def _attempts(
    service: GenesisService,
    run_id: str,
    *,
    phase: int | None = None,
    actor: str | None = None,
) -> list[tuple[int, str]]:
    return [
        (int(event["attempt"]), str(event["kind"]))
        for event in _respond_events(service, run_id)
        if (phase is None or int(event.get("phase", 0)) == phase)
        and (actor is None or actor in (event.get("actors") or []))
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


def _run_ids(service: GenesisService) -> list[str]:
    return sorted(str(run["id"]) for run in service.list_runs())


def _children_of(service: GenesisService, run_id: str) -> list[str]:
    return [
        str(run["id"]) for run in service.list_runs() if str(run.get("replay_of") or "") == run_id
    ]


def _snapshot(service: GenesisService, run_id: str) -> tuple[Any, ...]:
    """What a replay must only read: a run's ledger, record and final state."""
    run = service.get_run(run_id)
    latest = service.persistence.latest_state(run_id)
    return (
        [dict(event) for event in service.trace_run(run_id, evidence=False)],
        run["status"],
        len(run.get("executions") or []),
        None if latest is None else hashlib.sha256(latest[1]).hexdigest(),
    )


def _paused_and_resumed(service: GenesisService, script: _Script) -> None:
    """``RUN`` pauses after two ``BAD`` replies; a resume with ``GOOD`` completes it."""
    script.reply = BAD
    assert _execute(service) == "paused"
    script.reply = GOOD
    assert _resume(service) == "completed"
    assert _attempts(service, RUN) == PAUSED_ONCE


def _replay(
    service: GenesisService,
    source: str,
    mode: ReplayMode,
    boundary: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Preview, then replay with the preview's token (the confirmed path)."""
    preview = service.replay_preview(source, mode=mode, boundary=boundary, **kwargs)
    return service.replay_run(
        source,
        mode=mode,
        boundary=boundary,
        preview_token=preview["preview_token"],
        **kwargs,
    )


def _replay_status(
    service: GenesisService, source: str, mode: ReplayMode, boundary: str, **kwargs: Any
) -> str:
    """Replay; the child's status, whether ``replay_run`` raised or not."""
    before = set(_children_of(service, source))
    try:
        _replay(service, source, mode, boundary, **kwargs)
    except Exception:  # noqa: BLE001 - a paused or failed child may raise; its status is checked
        pass
    (child,) = sorted(set(_children_of(service, source)) - before)
    return child


def _assert_reaches_the_recorded_attempt(
    service: GenesisService,
    script: _Script,
    source: str,
    boundary: str,
    expected: list[tuple[int, str]],
) -> str:
    """A partial replay of a whole frozen trajectory ends like the source."""
    source_digest = _final_state_digest(service, source)
    before = _snapshot(service, source)
    script.prompts.clear()

    replay = _replay(service, source, ReplayMode.PARTIAL, boundary)

    child = str(replay["run_id"])
    assert child != source
    assert script.prompts == [], "the frozen prefix must not call the provider"
    assert service.get_run(child)["status"] == "completed"
    assert _final_state_digest(service, child) == source_digest
    assert _attempts(service, child) == expected
    assert _marked_rows(service, child) == []
    _assert_ids_unique(service, child)
    assert _snapshot(service, source) == before
    return child


def _rounds_service(
    workspace: Path,
    *,
    branchable: bool = False,
    actors: list[str] | None = None,
    model_profile: dict[str, Any] | None = None,
) -> GenesisService:
    """As ``_service``, over two rounds: ``respond`` runs in phase 0 and phase 1.

    With ``branchable`` the protocol declares a branchable factor ``policy``
    and the run is created in condition ``strict``.
    """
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
    process: dict[str, Any] = {
        "id": "respond",
        "openness_rationale": "Use the model to produce a bounded response.",
        "closure_rationale": "the response form is part of the phenomenon studied",
        "executor": {"mode": "generative", "model_profile": "exhausted-model"},
        "context_policy": "private",
        "prompt_ref": "respond",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "outputs": [{"artifact_type": "response", "schema_ref": "answer"}],
        "retry_policy": {"max_attempts": 2},
    }
    if actors is not None:
        process["actors"] = actors
    processes: list[dict[str, Any]] = [process]
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "end": 1}}
    if branchable:
        protocol["factors"] = [
            {"id": "policy", "levels": ["strict", "lenient"], "branchable": True}
        ]
        # A deterministic process reads the factor, so its conditions differ.
        processes.append(
            {
                "id": "finalize",
                "executor": {"parameters": {"reads_condition": ["condition.factors.policy"]}},
                "context_policy": "public",
            }
        )
    draft = service.create_specification(
        {
            "id": ROUNDS_STUDY,
            "title": "Rounds study",
            "models": [
                {
                    "id": "exhausted-model",
                    "provider": "openai-compatible",
                    "model": "exhausted-model-v1",
                    "parameters": {"temperature": 0},
                }
            ],
            "processes": processes,
            "artifacts": [{"id": "answer", "artifact_type": "text"}],
            "protocol": protocol,
            "prompts": {"respond": "Answer for {actor_ids} using this context: {context}"},
        }
    )
    schema_dir = workspace / ".genesis" / "specifications" / ROUNDS_STUDY / "schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    (schema_dir / "answer.yaml").write_text(
        "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
    )
    revised = service.update_specification(
        ROUNDS_STUDY, {"description": "with schema"}, draft["version"]
    )
    approved = service.approve_specification(ROUNDS_STUDY, revised["version"], "researcher")
    assert approved["status"] == "approved"
    compiled = service.compile_study(None, "builds/rounds", specification_id=ROUNDS_STUDY)
    run: dict[str, Any] = {"id": RUN, "study_id": ROUNDS_STUDY, "build": compiled["path"]}
    if branchable:
        run["condition_id"] = "strict"
        run["condition"] = {"id": "strict", "factors": {"policy": "strict"}}
    service.create_run(run)
    return service


def _rounds_paused_in_round_1(service: GenesisService, script: _Script) -> int:
    """Round 1 (phase 0) pauses and is resumed; round 2 (phase 1) completes at once.

    Returns the provider calls ``max_attempts`` invalid attempts make (a reply
    and its repair each), so a test can count a live pause's calls.
    """
    script.prompts.clear()
    script.reply = BAD
    assert _execute(service) == "paused"
    calls_to_pause = len(script.prompts)
    script.reply = GOOD
    assert _resume(service) == "completed"
    assert _attempts(service, RUN, phase=0) == PAUSED_ONCE
    assert _attempts(service, RUN, phase=1) == [(1, "process_completed")]
    assert sorted({int(e.get("phase", 0)) for e in _respond_events(service, RUN)}) == [0, 1]
    return calls_to_pause


def _token_from_a_twin(tmp_path: Path, script: _Script, *, via_partial_child: bool) -> str:
    """The preview token a marker-free twin workspace gives for the same request.

    A preview token is bound to the request (source id, mode, boundary,
    condition, replication), not to the workspace, so a twin whose ``RUN``
    completed at attempt 1 yields the token a caller would hold for the same
    request before the condition under test arose. With ``via_partial_child``
    the token is for a ``phase:1`` partial replay *of* the twin's ``phase:1``
    partial child (whose id is derived from the same request).
    """
    twin = _service(tmp_path / "twin")
    try:
        script.reply = GOOD
        assert _execute(twin) == "completed"
        source = RUN
        if via_partial_child:
            source = str(_replay(twin, RUN, ReplayMode.PARTIAL, "phase:1")["run_id"])
            assert twin.get_run(source)["status"] == "completed"
        token = twin.replay_preview(source, mode=ReplayMode.PARTIAL, boundary="phase:1")
        return str(token["preview_token"])
    finally:
        twin.close()
        script.prompts.clear()


def _assert_refused(
    service: GenesisService,
    script: _Script,
    source: str,
    token: str,
    *,
    recorded: str,
) -> None:
    """``replay_preview`` and ``replay_run`` both refuse by name; nothing is made."""
    runs_before = _run_ids(service)
    source_before = _snapshot(service, source)
    script.prompts.clear()

    with pytest.raises(ValueError) as previewed:
        service.replay_preview(source, mode=ReplayMode.PARTIAL, boundary="phase:1")
    with pytest.raises(ValueError) as executed:
        service.replay_run(source, mode=ReplayMode.PARTIAL, boundary="phase:1", preview_token=token)

    for raised in (previewed, executed):
        message = str(raised.value)
        assert message.startswith(CODE), message
        assert "respond" in message, message
        assert "phase" in message, message
        assert "actors" in message, message
        assert recorded in message, message
        assert "limit" in message, message
    assert _run_ids(service) == runs_before, "a refused replay must create no child run"
    assert script.prompts == []
    assert _snapshot(service, source) == source_before


# -- criterion 2: the other boundary kinds and source shapes --------------------


def test_an_event_boundary_at_the_last_respond_row_reaches_the_recorded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2(a)."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        last = _respond_events(service, RUN)[-1]
        assert last["kind"] == "process_completed"

        _assert_reaches_the_recorded_attempt(
            service, script, RUN, f"event:{last['event_id']}", PAUSED_ONCE
        )
    finally:
        service.close()


def test_a_process_selection_boundary_reaches_the_recorded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2(b)."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)

        _assert_reaches_the_recorded_attempt(service, script, RUN, "respond", PAUSED_ONCE)
    finally:
        service.close()


def test_a_partial_replay_of_a_source_that_paused_twice_reaches_attempt_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2(c): markers on attempts 2 and 4, success at 5."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        assert _resume(service) == "paused"
        script.reply = GOOD
        assert _resume(service) == "completed"
        assert [
            int(e["attempt"])
            for e in _respond_events(service, RUN)
            if (e.get("metadata") or {}).get("exhausted") == "output_invalid"
        ] == [2, 4]

        _assert_reaches_the_recorded_attempt(
            service,
            script,
            RUN,
            "phase:1",
            [(n, "process_failed") for n in (1, 2, 3, 4)] + [(5, "process_completed")],
        )
    finally:
        service.close()


def test_a_partial_replay_of_a_paused_and_resumed_semantic_evaluator_reaches_attempt_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2(d)."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws", mode="semantic-evaluator")
    try:
        _paused_and_resumed(service, script)

        _assert_reaches_the_recorded_attempt(service, script, RUN, "phase:1", PAUSED_ONCE)
    finally:
        service.close()


# -- criterion 3: a branch replay ----------------------------------------------


def test_a_branch_replay_reaches_the_recorded_attempt_and_calls_the_provider_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws", branchable=True)
    try:
        _rounds_paused_in_round_1(service, script)
        before = _snapshot(service, RUN)
        script.prompts.clear()
        script.reply = GOOD

        replay = _replay(
            service,
            RUN,
            ReplayMode.BRANCH,
            "phase:1",
            overrides={"policy": "lenient"},
            justification="branch the suffix under the lenient policy",
        )

        child = str(replay["run_id"])
        assert service.get_run(child)["status"] == "completed"
        assert _attempts(service, child, phase=0) == PAUSED_ONCE
        assert _attempts(service, child, phase=1) == [(1, "process_completed")]
        # One provider call: the round-2 invocation after the boundary only.
        assert len(script.prompts) == 1, script.prompts
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
        assert _snapshot(service, RUN) == before
    finally:
        service.close()


# -- criterion 4: the live suffix starts at the declared limit ------------------


def test_the_live_suffix_after_a_granted_prefix_pauses_at_the_bare_max_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws")
    try:
        calls_to_pause = _rounds_paused_in_round_1(service, script)
        script.prompts.clear()
        script.reply = BAD

        child = _replay_status(service, RUN, ReplayMode.PARTIAL, "phase:1")

        assert service.get_run(child)["status"] == "paused"
        paused_by = (service.get_run(child).get("executions") or [{}])[-1].get("paused_by") or {}
        assert paused_by["kind"] == "output_invalid"
        assert _attempts(service, child, phase=0) == PAUSED_ONCE
        # Round 2 is live from attempt 1, under max_attempts = 2, not 2 x 2.
        assert _attempts(service, child, phase=1) == [
            (1, "process_failed"),
            (2, "process_failed"),
        ]
        # The calls of round 2's two live attempts, and none for round 1.
        assert len(script.prompts) == calls_to_pause, script.prompts
        marked = _marked_rows(service, child)
        assert [(int(e["phase"]), int(e["attempt"])) for e in marked] == [(1, 2)]
        assert all(e["metadata"]["exhausted"] == "output_invalid" for e in marked)
        _assert_ids_unique(service, child)
    finally:
        service.close()


# -- criterion 5: a pause after the boundary earns the child nothing ------------


def test_a_source_pause_after_the_boundary_gives_the_live_suffix_no_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws")
    try:
        calls = {"n": 0}

        def good_then_bad(_prompt: str) -> str:
            calls["n"] += 1
            return GOOD if calls["n"] == 1 else BAD

        script.reply = good_then_bad
        script.prompts.clear()
        assert _execute(service) == "paused"
        # Round 2's two invalid attempts, after round 1's one valid call.
        calls_to_pause = len(script.prompts) - 1
        script.reply = GOOD
        assert _resume(service) == "completed"
        assert _attempts(service, RUN, phase=0) == [(1, "process_completed")]
        assert _attempts(service, RUN, phase=1) == PAUSED_ONCE
        script.prompts.clear()
        script.reply = BAD

        child = _replay_status(service, RUN, ReplayMode.PARTIAL, "phase:1")

        assert service.get_run(child)["status"] == "paused"
        assert _attempts(service, child, phase=0) == [(1, "process_completed")]
        assert _attempts(service, child, phase=1) == [
            (1, "process_failed"),
            (2, "process_failed"),
        ]
        assert len(script.prompts) == calls_to_pause, script.prompts
        marked = _marked_rows(service, child)
        assert [(int(e["phase"]), int(e["attempt"])) for e in marked] == [(1, 2)]
    finally:
        service.close()


# -- criterion 6: the concurrent batch ------------------------------------------


def test_in_a_concurrent_batch_only_the_marked_actor_reaches_past_max_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Actor B recovered within its attempts in the source; actor A paused.

    In the partial child, A goes on to the attempt its marker earned, and B
    makes exactly its recorded attempts.
    """
    script = _opener(monkeypatch)
    calls = {"b": 0}

    def reply(prompt: str) -> str:
        if "actor-a" in prompt:
            return BAD
        calls["b"] += 1
        return BAD if calls["b"] <= 2 else GOOD

    script.reply = reply
    service = _service(
        tmp_path / "ws", actors=["actor-b", "actor-a"], model_profile={"max_concurrency": 2}
    )
    try:
        assert _execute(service, max_concurrency=2) == "paused"
        decision = service.get_run(RUN)["executions"][-1]["processes"]["respond"]
        assert decision["concurrent"] is True, decision
        assert _attempts(service, RUN, actor="actor-b") == [
            (1, "process_failed"),
            (2, "process_completed"),
        ]
        script.reply = GOOD
        assert _resume(service) == "completed"
        source_digest = _final_state_digest(service, RUN)
        script.prompts.clear()

        replay = _replay(service, RUN, ReplayMode.PARTIAL, "phase:1")

        child = str(replay["run_id"])
        assert script.prompts == []
        assert service.get_run(child)["status"] == "completed"
        assert _final_state_digest(service, child) == source_digest
        assert _attempts(service, child, actor="actor-b") == [
            (1, "process_failed"),
            (2, "process_completed"),
        ]
        assert _attempts(service, child, actor="actor-a") == PAUSED_ONCE
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
    finally:
        service.close()


# -- criterion 7: refused by name -----------------------------------------------


def test_a_source_paused_and_not_resumed_inside_the_prefix_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """7(a)."""
    script = _opener(monkeypatch)
    token = _token_from_a_twin(tmp_path, script, via_partial_child=False)
    service = _service(tmp_path / "ws")
    try:
        script.reply = BAD
        assert _execute(service) == "paused"

        _assert_refused(service, script, RUN, token, recorded="no recorded success")
    finally:
        service.close()


def test_a_full_replay_child_whose_marked_ancestor_is_not_in_the_workspace_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """7(b): the token is taken while the ancestor is still there."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        script.prompts.clear()
        a = str(service.replay_run(RUN, mode=ReplayMode.FULL)["run_id"])
        assert service.get_run(a)["status"] == "completed"
        assert _attempts(service, a) == PAUSED_ONCE
        token = service.replay_preview(a, mode=ReplayMode.PARTIAL, boundary="phase:1")[
            "preview_token"
        ]
        # The marked root's record is removed: A's lineage is no longer readable.
        # Its ledger rows reference the record, so the key check is lifted for
        # the one statement that removes it.
        connection = service.persistence.connection
        with service.persistence._lock:
            connection.commit()
            connection.execute("PRAGMA foreign_keys = OFF")
            connection.execute("DELETE FROM runs WHERE run_id = ?", (RUN,))
            connection.commit()
            connection.execute("PRAGMA foreign_keys = ON")
        assert RUN not in _run_ids(service)

        _assert_refused(service, script, a, token, recorded="3")
    finally:
        service.close()


# 7(c), the refusal of a partial replay of the partial child, pinned the defect
# #201 repairs. See tests/test_partial_lineage_attempt_grants.py::
# test_a_partial_replay_of_a_partial_child_that_crossed_the_resumed_invocation_completes.


# -- criterion 8: the API and the CLI -------------------------------------------


def test_the_api_returns_the_refusal_code_with_the_boundary_refusals_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    script = _opener(monkeypatch)
    token = _token_from_a_twin(tmp_path, script, via_partial_child=False)
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        script.reply = BAD
        assert _execute(service) == "paused"
        runs_before = _run_ids(service)
    finally:
        service.close()
    script.prompts.clear()
    client = TestClient(create_app(workspace), base_url="http://127.0.0.1")

    unsupported = client.post(
        f"/runs/{RUN}/replays/preview", json={"mode": "partial", "boundary": "phase:-1"}
    )
    assert unsupported.json()["error"]["code"] == "REPLAY_BOUNDARY_UNSUPPORTED"
    previewed = client.post(
        f"/runs/{RUN}/replays/preview", json={"mode": "partial", "boundary": "phase:1"}
    )
    executed = client.post(
        f"/runs/{RUN}/replays",
        json={"mode": "partial", "boundary": "phase:1", "preview_token": token},
    )

    for response in (previewed, executed):
        assert response.status_code == unsupported.status_code, response.text
        assert response.json()["error"]["code"] == CODE, response.text
    assert script.prompts == []
    service = GenesisService(workspace)
    try:
        assert _run_ids(service) == runs_before
    finally:
        service.close()


def test_the_cli_prints_one_refusal_line_and_exits_non_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from genesis.cli import main

    script = _opener(monkeypatch)
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        assert _execute(service) == "paused"
        runs_before = _run_ids(service)
    finally:
        service.close()
    script.prompts.clear()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exited:
        main(
            [
                "replay",
                str(workspace),
                "--run-id",
                RUN,
                "--mode",
                "partial",
                "--boundary",
                "phase:1",
            ]
        )

    assert exited.value.code not in (0, None)
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith(CODE), err
    assert "Traceback" not in err
    assert script.prompts == []
    service = GenesisService(workspace)
    try:
        assert _run_ids(service) == runs_before
    finally:
        service.close()


# -- criterion 9: a full replay of the partial child ---------------------------


# The pin that stood here (REPLAY_RECORD_MISSING) pinned the defect #201 repairs.
# See tests/test_partial_lineage_attempt_grants.py::
# test_a_full_replay_of_a_partial_child_that_crossed_the_resumed_invocation_completes.


# -- criterion 10: a marker-free source, as before (pins) -----------------------


def _grants_seen(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record the ``_attempt_grants`` each child execution receives."""
    seen: list[Any] = []
    real_execute = service.execute_run

    def spying(run_id: str, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("_attempt_grants"))
        return real_execute(run_id, *args, **kwargs)

    monkeypatch.setattr(service, "execute_run", spying)
    return seen


def test_a_partial_replay_of_a_marker_free_source_has_an_empty_grant_and_the_same_ledger(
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
        seen = _grants_seen(service, monkeypatch)

        _assert_reaches_the_recorded_attempt(
            service, script, RUN, "phase:1", [(1, "process_failed"), (2, "process_completed")]
        )

        assert seen and all(not grant for grant in seen), seen
    finally:
        service.close()


def test_a_branch_replay_of_a_marker_free_source_has_an_empty_grant_and_the_same_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.reply = GOOD
    service = _rounds_service(tmp_path / "ws", branchable=True)
    try:
        assert _execute(service) == "completed"
        assert _marked_rows(service, RUN) == []
        seen = _grants_seen(service, monkeypatch)
        script.prompts.clear()

        replay = _replay(
            service,
            RUN,
            ReplayMode.BRANCH,
            "phase:1",
            overrides={"policy": "lenient"},
            justification="branch the suffix under the lenient policy",
        )

        child = str(replay["run_id"])
        assert service.get_run(child)["status"] == "completed"
        assert _attempts(service, child, phase=0) == [(1, "process_completed")]
        assert _attempts(service, child, phase=1) == [(1, "process_completed")]
        assert len(script.prompts) == 1
        assert seen and all(not grant for grant in seen), seen
    finally:
        service.close()


# -- criterion 12: no public surface sets a grant (pins) -----------------------


@pytest.mark.parametrize("key", ["attempt_grants", "_attempt_grants"])
def test_a_replay_request_carrying_an_attempt_grant_is_ignored_by_the_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    script = _opener(monkeypatch)
    script.reply = GOOD
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        assert _execute(service) == "completed"
    finally:
        service.close()
    client = TestClient(create_app(workspace), base_url="http://127.0.0.1")
    body = {"mode": "partial", "boundary": "phase:1"}
    granted = {**body, key: {f"{RUN}-respond-0": 9}}

    plain = client.post(f"/runs/{RUN}/replays/preview", json=body)
    carrying = client.post(f"/runs/{RUN}/replays/preview", json=granted)
    assert plain.status_code == carrying.status_code == 200, carrying.text
    assert carrying.json() == plain.json()

    replay = client.post(
        f"/runs/{RUN}/replays",
        json={**granted, "preview_token": carrying.json()["preview_token"]},
    )
    assert replay.status_code == 200, replay.text
    child = replay.json()["run_id"]
    service = GenesisService(workspace)
    try:
        assert service.get_run(child)["status"] == "completed"
        assert _attempts(service, child) == [(1, "process_completed")]
        assert not any(key in str(field) for field in service.get_run(child))
    finally:
        service.close()


def test_the_cli_has_no_attempt_grant_option(tmp_path: Path) -> None:
    from genesis.cli import main

    with pytest.raises(SystemExit) as exited:
        main(
            [
                "replay",
                str(tmp_path),
                "--mode",
                "partial",
                "--boundary",
                "phase:1",
                "--attempt-grants",
                "respond=9",
            ]
        )
    assert exited.value.code == 2
