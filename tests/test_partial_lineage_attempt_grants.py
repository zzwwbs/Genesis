"""A replay of a partial or branch child reaches the attempt its source recorded.

Issue #201 (``replay-boundaries`` slice 3,
``replay-grants-through-partial-lineage``): #199 gave a partial or branch
replay's frozen prefix the attempt allowance an ``output_invalid`` pause earns.
The lineage walk that counts those markers followed ``replay_of`` only through
``full`` links, so a replay *of* a partial or branch child lost the allowance
its parent earned: a partial replay of it was refused with
``REPLAY_ATTEMPTS_UNREACHABLE`` and a full replay of it failed with
``REPLAY_RECORD_MISSING``. The walk now carries on through partial and branch
links, each passing on its parent's lineage counts for the invocations inside
that link's own frozen prefix.

The runs are built as ``tests/test_partial_replay_attempt_grants.py`` builds
them: a scripted provider behind a faked ``providers._OPENER.open``, so the
real ``ProviderExecutor`` and output-schema validation run, and
``_Script.prompts`` counts the provider calls. Nothing leaves the machine. The
entry points are ``GenesisService.execute_run``, ``resume_run``,
``replay_preview``, ``replay_run``, ``trace_run``, ``get_run``, ``list_runs``
and ``persistence.latest_state``; the grant each child receives is seen
through a spy on ``execute_run``'s ``_attempt_grants``, as ``_grants_seen``
does.
"""

from __future__ import annotations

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
from tests.test_partial_replay_attempt_grants import (
    PAUSED_ONCE,
    _assert_ids_unique,
    _assert_reaches_the_recorded_attempt,
    _assert_refused,
    _attempts,
    _children_of,
    _final_state_digest,
    _grants_seen,
    _marked_rows,
    _paused_and_resumed,
    _replay,
    _respond_events,
    _rounds_paused_in_round_1,
    _rounds_service,
    _run_ids,
    _snapshot,
    _token_from_a_twin,
)

ROOT = Path(__file__).resolve().parents[1]
PAUSED_TWICE = [(n, "process_failed") for n in (1, 2, 3, 4)] + [(5, "process_completed")]


# -- helpers --------------------------------------------------------------------


def _partial_child(service: GenesisService, script: _Script, boundary: str = "phase:1") -> str:
    """``P``: a partial replay of ``RUN`` that crossed the resumed invocation."""
    return _assert_reaches_the_recorded_attempt(service, script, RUN, boundary, PAUSED_ONCE)


def _assert_child_like(
    service: GenesisService,
    script: _Script,
    child: str,
    source_digest: str,
    expected: list[tuple[int, str]],
) -> None:
    """The five properties of criterion 1."""
    assert script.prompts == [], "a replay of recorded invocations must not call the provider"
    assert service.get_run(child)["status"] == "completed"
    assert _final_state_digest(service, child) == source_digest
    assert _attempts(service, child) == expected
    assert _marked_rows(service, child) == []
    _assert_ids_unique(service, child)


def _full_replay_reaches(
    service: GenesisService,
    script: _Script,
    source: str,
    expected: list[tuple[int, str]],
) -> str:
    """A full replay of ``source`` completes like it, with no provider call."""
    digest = _final_state_digest(service, source)
    before = _snapshot(service, source)
    script.prompts.clear()

    child = str(service.replay_run(source, mode=ReplayMode.FULL)["run_id"])

    assert child != source
    assert service.get_run(child)["replay_of"] == source
    _assert_child_like(service, script, child, digest, expected)
    assert _snapshot(service, source) == before
    return child


def _assert_partial_and_full_reach(
    service: GenesisService,
    script: _Script,
    source: str,
    expected: list[tuple[int, str]],
    *,
    root_digest: str,
) -> None:
    """Criteria 1 and 2 for a replayed child ``source``; ancestors are unchanged."""
    root_before = _snapshot(service, RUN)
    partial = _assert_reaches_the_recorded_attempt(service, script, source, "phase:1", expected)
    assert _final_state_digest(service, partial) == root_digest
    full = _full_replay_reaches(service, script, source, expected)
    assert _final_state_digest(service, full) == root_digest
    assert _snapshot(service, RUN) == root_before


def _remove_run(service: GenesisService, run_id: str) -> None:
    """Remove a run's record, as #199's criterion 7(b) test removes an ancestor."""
    connection = service.persistence.connection
    with service.persistence._lock:
        connection.commit()
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        connection.commit()
        connection.execute("PRAGMA foreign_keys = ON")
    assert run_id not in _run_ids(service)


def _invocation_of(
    service: GenesisService, run_id: str, *, phase: int | None = None, actor: str | None = None
) -> str:
    """The one ``respond`` invocation id of ``run_id`` at a phase or for an actor."""
    ids = {
        str(event["invocation_id"])
        for event in _respond_events(service, run_id)
        if (phase is None or int(event.get("phase", 0)) == phase)
        and (actor is None or actor in (event.get("actors") or []))
    }
    assert len(ids) == 1, ids
    return ids.pop()


def _paused_in_both_rounds(service: GenesisService, script: _Script) -> None:
    """``RUN`` pauses in round 0, is resumed, pauses in round 1, is resumed."""
    script.reply = BAD
    assert _execute(service) == "paused"
    calls = {"n": 0}

    def good_then_bad(_prompt: str) -> str:
        calls["n"] += 1
        return GOOD if calls["n"] == 1 else BAD

    script.reply = good_then_bad
    assert _resume(service) == "paused"
    script.reply = GOOD
    assert _resume(service) == "completed"
    assert _attempts(service, RUN, phase=0) == PAUSED_ONCE
    assert _attempts(service, RUN, phase=1) == PAUSED_ONCE
    marked = _marked_rows(service, RUN)
    assert sorted((int(e["phase"]), int(e["attempt"])) for e in marked) == [(0, 2), (1, 2)]


# -- criterion 1: a partial replay of the partial child (replaces #199 7(c)) ----


def test_a_partial_replay_of_a_partial_child_that_crossed_the_resumed_invocation_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        partial = _partial_child(service, script)
        root_before = _snapshot(service, RUN)
        partial_before = _snapshot(service, partial)
        script.prompts.clear()

        preview = service.replay_preview(partial, mode=ReplayMode.PARTIAL, boundary="phase:1")
        replay = service.replay_run(
            partial,
            mode=ReplayMode.PARTIAL,
            boundary="phase:1",
            preview_token=preview["preview_token"],
        )

        child = str(replay["run_id"])
        assert child not in {RUN, partial}
        assert service.get_run(child)["replay_of"] == partial
        _assert_child_like(service, script, child, root_digest, PAUSED_ONCE)
        assert _final_state_digest(service, partial) == root_digest
        assert _snapshot(service, RUN) == root_before
        assert _snapshot(service, partial) == partial_before
    finally:
        service.close()


# -- criterion 2: a full replay of the partial child (replaces #199 9) ----------


def test_a_full_replay_of_a_partial_child_that_crossed_the_resumed_invocation_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        partial = _partial_child(service, script)
        root_before = _snapshot(service, RUN)

        child = _full_replay_reaches(service, script, partial, PAUSED_ONCE)

        assert _final_state_digest(service, child) == root_digest
        assert _snapshot(service, RUN) == root_before
    finally:
        service.close()


# -- criterion 3: each way the link is made -------------------------------------


def test_a_partial_child_made_at_an_event_boundary_replays_to_the_recorded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3(a): ``P`` made with an ``event:<id>`` boundary at ``RUN``'s last ``respond`` row."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        last = _respond_events(service, RUN)[-1]
        assert last["kind"] == "process_completed"
        partial = _partial_child(service, script, f"event:{last['event_id']}")

        _assert_partial_and_full_reach(
            service, script, partial, PAUSED_ONCE, root_digest=root_digest
        )
    finally:
        service.close()


def test_a_partial_child_made_at_a_process_selection_replays_to_the_recorded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3(b): ``P`` made with a process-selection boundary selecting ``respond``."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        partial = _partial_child(service, script, "respond")

        _assert_partial_and_full_reach(
            service, script, partial, PAUSED_ONCE, root_digest=root_digest
        )
    finally:
        service.close()


def test_a_partial_replay_of_a_branch_child_calls_no_provider_for_the_resumed_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3(c): ``B`` is a ``phase:1`` branch child; the source paused and resumed in phase 0."""
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws", branchable=True)
    try:
        _rounds_paused_in_round_1(service, script)
        root_before = _snapshot(service, RUN)
        script.prompts.clear()
        script.reply = GOOD
        branch = str(
            _replay(
                service,
                RUN,
                ReplayMode.BRANCH,
                "phase:1",
                overrides={"policy": "lenient"},
                justification="branch the suffix under the lenient policy",
            )["run_id"]
        )
        assert service.get_run(branch)["status"] == "completed"
        assert _attempts(service, branch, phase=0) == PAUSED_ONCE
        branch_before = _snapshot(service, branch)
        script.prompts.clear()

        preview = service.replay_preview(branch, mode=ReplayMode.PARTIAL, boundary="phase:1")
        replay = service.replay_run(
            branch,
            mode=ReplayMode.PARTIAL,
            boundary="phase:1",
            preview_token=preview["preview_token"],
        )

        child = str(replay["run_id"])
        assert service.get_run(child)["replay_of"] == branch
        assert service.get_run(child)["status"] == "completed"
        assert _attempts(service, child, phase=0) == PAUSED_ONCE
        assert _attempts(service, child, phase=1) == [(1, "process_completed")]
        # One provider call: the live phase-1 invocation after the boundary only.
        assert len(script.prompts) == 1, script.prompts
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
        assert _snapshot(service, RUN) == root_before
        assert _snapshot(service, branch) == branch_before
    finally:
        service.close()


def test_a_partial_child_of_a_partial_child_replays_to_the_recorded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3(d): two partial links, ``RUN`` -> ``P`` -> ``P2``."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        partial = _partial_child(service, script)
        second = _assert_reaches_the_recorded_attempt(
            service, script, partial, "phase:1", PAUSED_ONCE
        )

        _assert_partial_and_full_reach(
            service, script, second, PAUSED_ONCE, root_digest=root_digest
        )
    finally:
        service.close()


def test_mixed_full_and_partial_links_replay_to_the_recorded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3(e): a partial and a full replay of ``F``, the full replay of ``P``."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        partial = _partial_child(service, script)
        full = _full_replay_reaches(service, script, partial, PAUSED_ONCE)
        partial_before = _snapshot(service, partial)

        _assert_partial_and_full_reach(service, script, full, PAUSED_ONCE, root_digest=root_digest)
        assert _snapshot(service, partial) == partial_before
    finally:
        service.close()


def test_a_partial_child_of_a_source_that_paused_twice_replays_to_attempt_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3(f): markers on attempts 2 and 4, success at 5, replayed through ``P``."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        assert _resume(service) == "paused"
        script.reply = GOOD
        assert _resume(service) == "completed"
        assert _attempts(service, RUN) == PAUSED_TWICE
        root_digest = _final_state_digest(service, RUN)
        partial = _assert_reaches_the_recorded_attempt(
            service, script, RUN, "phase:1", PAUSED_TWICE
        )

        _assert_partial_and_full_reach(
            service, script, partial, PAUSED_TWICE, root_digest=root_digest
        )
    finally:
        service.close()


# -- criteria 4 and 5: each link passes on only its own prefix ------------------


def test_a_full_replay_of_a_partial_child_is_granted_only_the_prefix_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4: ``RUN`` paused in both rounds; ``P`` replayed round 0 and ran round 1 live."""
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws")
    try:
        _paused_in_both_rounds(service, script)
        script.prompts.clear()
        script.reply = GOOD
        partial = str(_replay(service, RUN, ReplayMode.PARTIAL, "phase:1")["run_id"])
        assert service.get_run(partial)["status"] == "completed"
        assert _attempts(service, partial, phase=0) == PAUSED_ONCE
        assert _attempts(service, partial, phase=1) == [(1, "process_completed")]
        assert _marked_rows(service, partial) == []
        partial_digest = _final_state_digest(service, partial)
        partial_ledger = _attempts(service, partial)
        root_before = _snapshot(service, RUN)
        partial_before = _snapshot(service, partial)
        seen = _grants_seen(service, monkeypatch)
        script.prompts.clear()

        child = str(service.replay_run(partial, mode=ReplayMode.FULL)["run_id"])

        _assert_child_like(service, script, child, partial_digest, partial_ledger)
        assert seen == [{_invocation_of(service, child, phase=0): 1}], seen
        assert _snapshot(service, RUN) == root_before
        assert _snapshot(service, partial) == partial_before
    finally:
        service.close()


def test_a_partial_childs_own_live_pause_counts_once_with_the_prefix_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5: ``P``'s live round 1 pauses itself and is resumed; it is granted 1 there, not 2."""
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws")
    try:
        _paused_in_both_rounds(service, script)
        script.prompts.clear()
        script.reply = BAD
        partial = str(_replay(service, RUN, ReplayMode.PARTIAL, "phase:1")["run_id"])
        assert service.get_run(partial)["status"] == "paused"
        script.reply = GOOD
        assert _resume(service, partial) == "completed"
        assert _attempts(service, partial, phase=0) == PAUSED_ONCE
        assert _attempts(service, partial, phase=1) == PAUSED_ONCE
        assert [(int(e["phase"]), int(e["attempt"])) for e in _marked_rows(service, partial)] == [
            (1, 2)
        ]
        partial_digest = _final_state_digest(service, partial)
        partial_ledger = _attempts(service, partial)
        root_before = _snapshot(service, RUN)
        partial_before = _snapshot(service, partial)
        seen = _grants_seen(service, monkeypatch)
        script.prompts.clear()

        child = str(service.replay_run(partial, mode=ReplayMode.FULL)["run_id"])

        _assert_child_like(service, script, child, partial_digest, partial_ledger)
        assert _attempts(service, child, phase=1) == PAUSED_ONCE
        assert seen == [
            {
                _invocation_of(service, child, phase=0): 1,
                _invocation_of(service, child, phase=1): 1,
            }
        ], seen
        assert _snapshot(service, RUN) == root_before
        assert _snapshot(service, partial) == partial_before
    finally:
        service.close()


# -- criterion 6: the concurrent batch ------------------------------------------


@pytest.mark.parametrize("mode", [ReplayMode.FULL, ReplayMode.PARTIAL])
def test_through_a_partial_link_only_the_marked_actor_is_granted_in_a_concurrent_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ReplayMode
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
        script.reply = GOOD
        assert _resume(service) == "completed"
        root_digest = _final_state_digest(service, RUN)
        script.prompts.clear()
        partial = str(_replay(service, RUN, ReplayMode.PARTIAL, "phase:1")["run_id"])
        assert script.prompts == []
        assert service.get_run(partial)["status"] == "completed"
        assert _attempts(service, partial, actor="actor-bad") == PAUSED_ONCE
        root_before = _snapshot(service, RUN)
        partial_before = _snapshot(service, partial)
        seen = _grants_seen(service, monkeypatch)
        script.prompts.clear()

        if mode == ReplayMode.FULL:
            child = str(service.replay_run(partial, mode=mode)["run_id"])
        else:
            child = str(_replay(service, partial, mode, "phase:1")["run_id"])

        assert script.prompts == []
        assert service.get_run(child)["status"] == "completed"
        assert _final_state_digest(service, child) == root_digest
        assert _attempts(service, child, actor="actor-ok") == [(1, "process_completed")]
        assert _attempts(service, child, actor="actor-bad") == PAUSED_ONCE
        assert _marked_rows(service, child) == []
        _assert_ids_unique(service, child)
        assert seen == [{_invocation_of(service, child, actor="actor-bad"): 1}], seen
        assert _invocation_of(service, child, actor="actor-ok") not in seen[0]
        assert _snapshot(service, RUN) == root_before
        assert _snapshot(service, partial) == partial_before
    finally:
        service.close()


# -- criteria 7 and 8: a cut lineage --------------------------------------------


def test_a_partial_replay_of_a_partial_child_whose_marked_parent_is_gone_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """7: the token is taken from ``P`` while ``RUN`` is still in the workspace."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        partial = _partial_child(service, script)
        token = service.replay_preview(partial, mode=ReplayMode.PARTIAL, boundary="phase:1")[
            "preview_token"
        ]
        _remove_run(service, RUN)

        _assert_refused(service, script, partial, token, recorded="3")
        assert _children_of(service, partial) == []
    finally:
        service.close()


def test_a_full_replay_of_a_partial_child_whose_marked_parent_is_gone_fails_as_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8 (pin, left to ``imported-child-replay``)."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        partial = _partial_child(service, script)
        _remove_run(service, RUN)
        partial_before = _snapshot(service, partial)
        runs_before = set(_run_ids(service))
        script.prompts.clear()

        with pytest.raises(ValueError) as raised:
            service.replay_run(partial, mode=ReplayMode.FULL)

        message = str(raised.value)
        assert message.startswith("REPLAY_RECORD_MISSING"), message
        (child,) = sorted(set(_run_ids(service)) - runs_before)
        assert service.get_run(child)["replay_of"] == partial
        assert service.get_run(child)["status"] == "failed"
        assert script.prompts == []
        assert _snapshot(service, partial) == partial_before
    finally:
        service.close()


# -- criterion 9: a cyclic lineage through a partial link -----------------------


def _cyclic_through_the_partial_link(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, partial: str
) -> None:
    """``RUN``'s record is made to name ``P`` as its partial-replay source: P -> RUN -> P."""
    real_get_run = service.get_run

    def cyclic_get_run(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        record = dict(real_get_run(run_id, *args, **kwargs))
        if run_id == RUN:
            record["replay_of"] = partial
            record["replay_mode"] = ReplayMode.PARTIAL.value
            record["replay_boundary"] = "phase:1"
        return record

    monkeypatch.setattr(service, "get_run", cyclic_get_run)


def test_a_partial_replay_over_a_cyclic_lineage_through_a_partial_link_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    token = _token_from_a_twin(tmp_path, script, via_partial_child=True)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        partial = _partial_child(service, script)
        runs_before = _run_ids(service)
        _cyclic_through_the_partial_link(service, monkeypatch, partial)
        script.prompts.clear()

        with pytest.raises(ValueError) as previewed:
            service.replay_preview(partial, mode=ReplayMode.PARTIAL, boundary="phase:1")
        with pytest.raises(ValueError) as executed:
            service.replay_run(
                partial, mode=ReplayMode.PARTIAL, boundary="phase:1", preview_token=token
            )

        for raised in (previewed, executed):
            message = str(raised.value)
            assert message.startswith("REPLAY_LINEAGE_INVALID"), message
        assert script.prompts == []
        assert _run_ids(service) == runs_before
        assert _children_of(service, partial) == []
    finally:
        service.close()


def test_a_full_replay_over_a_cyclic_lineage_through_a_partial_link_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        partial = _partial_child(service, script)
        runs_before = _run_ids(service)
        _cyclic_through_the_partial_link(service, monkeypatch, partial)
        script.prompts.clear()

        with pytest.raises(ValueError) as raised:
            service.replay_run(partial, mode=ReplayMode.FULL)

        message = str(raised.value)
        assert message.startswith("REPLAY_LINEAGE_INVALID"), message
        assert script.prompts == []
        assert _run_ids(service) == runs_before
        assert _children_of(service, partial) == []
    finally:
        service.close()


# -- criterion 10: a marker-free lineage, as before (pins) ----------------------


def test_replays_of_a_marker_free_partial_child_have_an_empty_grant_and_the_same_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial, a branch and a full replay of a partial child with no marker."""
    script = _opener(monkeypatch)
    script.reply = GOOD
    service = _rounds_service(tmp_path / "ws", branchable=True)
    try:
        assert _execute(service) == "completed"
        assert _marked_rows(service, RUN) == []
        script.prompts.clear()
        partial = str(_replay(service, RUN, ReplayMode.PARTIAL, "phase:1")["run_id"])
        assert service.get_run(partial)["status"] == "completed"
        partial_digest = _final_state_digest(service, partial)
        expected = [(1, "process_completed"), (1, "process_completed")]
        assert _attempts(service, partial) == expected
        root_before = _snapshot(service, RUN)
        partial_before = _snapshot(service, partial)
        seen = _grants_seen(service, monkeypatch)

        script.prompts.clear()
        again = str(_replay(service, partial, ReplayMode.PARTIAL, "phase:1")["run_id"])
        assert service.get_run(again)["status"] == "completed"
        assert _attempts(service, again) == expected
        assert _final_state_digest(service, again) == partial_digest
        assert len(script.prompts) == 1

        script.prompts.clear()
        branch = str(
            _replay(
                service,
                partial,
                ReplayMode.BRANCH,
                "phase:1",
                overrides={"policy": "lenient"},
                justification="branch the suffix under the lenient policy",
            )["run_id"]
        )
        assert service.get_run(branch)["status"] == "completed"
        assert _attempts(service, branch) == expected
        assert len(script.prompts) == 1

        script.prompts.clear()
        full = str(service.replay_run(partial, mode=ReplayMode.FULL)["run_id"])
        assert service.get_run(full)["status"] == "completed"
        assert _attempts(service, full) == expected
        assert _final_state_digest(service, full) == partial_digest
        assert script.prompts == []

        assert len(seen) == 3 and all(not grant for grant in seen), seen
        assert _snapshot(service, RUN) == root_before
        assert _snapshot(service, partial) == partial_before
    finally:
        service.close()


# -- criterion 12: the architecture page says what changed ----------------------


def test_the_architecture_full_replay_line_names_partial_and_branch_links() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    section = page.read_text(encoding="utf-8").split("### 5.5", 1)[1].split("\n### ", 1)[0]
    full = next(line for line in section.splitlines() if line.startswith("- **FULL**"))
    assert "plus those of each FULL ancestor" not in full, full
    assert "lineage" in full, full
    assert "partial" in full.lower(), full
    assert "branch" in full.lower(), full
    assert "prefix" in full, full
