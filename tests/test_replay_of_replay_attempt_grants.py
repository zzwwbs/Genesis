"""A full replay of a completed full replay reaches the attempt the root recorded.

Issue #97 (``replay-of-replay-attempt-grants``, repairing #82, blocking finding 1
of review #96): #82 gave a full replay child the attempt allowance its source's
``output_invalid`` markers earned, held only in memory. The child writes no
marker of its own, so a full replay *of that child* found none and stopped at
the bare ``max_attempts``, failing with ``REPLAY_RECORD_MISSING`` before the
attempt that holds the recorded success. A full replay now takes its allowance
from the whole chain of ``full`` replay links back to the root.

The runs are built as ``tests/test_paused_run_replays.py`` builds them: a
scripted provider behind a faked ``providers._OPENER.open``, so the real
``ProviderExecutor`` and output-schema validation run. Nothing leaves the
machine. The entry points are ``GenesisService.execute_run``, ``resume_run``,
``replay_run``, ``replay_preview``, ``trace_run``, ``get_run``, ``list_runs``
and ``persistence.latest_state``.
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
from tests.test_paused_run_replays import (
    _assert_ids_unique,
    _attempts,
    _concurrent_service,
    _final_state_digest,
    _marked_rows,
    _respond_events,
)

ROOT = Path(__file__).resolve().parents[1]

PAUSED_ONCE = [(1, "process_failed"), (2, "process_failed"), (3, "process_completed")]
PAUSED_TWICE = [(n, "process_failed") for n in (1, 2, 3, 4)] + [(5, "process_completed")]


# -- helpers --------------------------------------------------------------------


def _paused_and_resumed(service: GenesisService, script: _Script) -> None:
    """``RUN`` pauses on invalid output and a resume with ``GOOD`` completes it."""
    assert _execute(service) == "paused"
    script.reply = GOOD
    assert _resume(service) == "completed"
    assert _attempts(service, RUN) == PAUSED_ONCE


def _snapshot(service: GenesisService, run_id: str) -> tuple[Any, ...]:
    """What a replay must only read: a run's ledger, record and final state."""
    run = service.get_run(run_id)
    return (
        [dict(event) for event in service.trace_run(run_id, evidence=False)],
        run["status"],
        len(run.get("executions") or []),
        _final_state_digest(service, run_id),
    )


def _replay_children_of(service: GenesisService, run_id: str) -> list[str]:
    return [
        str(run["id"]) for run in service.list_runs() if str(run.get("replay_of") or "") == run_id
    ]


def _full_replay(service: GenesisService, script: _Script, source: str) -> str:
    """Fully replay ``source``; the child completes, calls no provider, writes no marker."""
    script.prompts.clear()
    child = str(service.replay_run(source, mode=ReplayMode.FULL)["run_id"])
    assert child != source
    assert script.prompts == [], "a full replay must not call the provider"
    assert service.get_run(child)["status"] == "completed"
    assert _marked_rows(service, child) == []
    _assert_ids_unique(service, child)
    return child


def _assert_misses_only(service: GenesisService, run_id: str) -> None:
    failed = [e for e in _respond_events(service, run_id) if e["kind"] == "process_failed"]
    assert failed
    assert all("REPLAY_RECORD_MISSING" in str(e.get("error", "")) for e in failed), failed


# -- criterion 1: the regression -----------------------------------------------


def test_a_full_replay_of_a_full_replay_of_a_paused_and_resumed_run_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        a = _full_replay(service, script, RUN)
        assert _attempts(service, a) == PAUSED_ONCE

        b = _full_replay(service, script, a)

        assert b not in {RUN, a}
        assert service.get_run(b)["replay_of"] == a
        assert _attempts(service, b) == PAUSED_ONCE
        _assert_misses_only(service, b)
        assert len([e for e in _respond_events(service, b) if e["kind"] == "process_failed"]) == 2
        assert _final_state_digest(service, b) == root_digest
    finally:
        service.close()


# -- criterion 2: any number of full links -------------------------------------


def test_a_third_full_replay_in_the_chain_still_reaches_the_recorded_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        a = _full_replay(service, script, RUN)
        b = _full_replay(service, script, a)

        c = _full_replay(service, script, b)

        assert service.get_run(c)["replay_of"] == b
        assert _attempts(service, c) == PAUSED_ONCE
        _assert_misses_only(service, c)
        assert _final_state_digest(service, c) == root_digest
    finally:
        service.close()


# -- criterion 3: a root that paused twice -------------------------------------


def test_a_replay_of_a_replay_of_a_source_that_paused_twice_reaches_attempt_5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        assert _execute(service) == "paused"
        assert _resume(service) == "paused"
        script.reply = GOOD
        assert _resume(service) == "completed"
        assert _attempts(service, RUN) == PAUSED_TWICE
        root_digest = _final_state_digest(service, RUN)
        a = _full_replay(service, script, RUN)
        assert _attempts(service, a) == PAUSED_TWICE

        b = _full_replay(service, script, a)

        assert _attempts(service, b) == PAUSED_TWICE
        _assert_misses_only(service, b)
        assert _final_state_digest(service, b) == root_digest
    finally:
        service.close()


# -- criterion 4: a root paused in a concurrent batch --------------------------


def test_a_replay_of_a_replay_of_a_source_paused_in_a_concurrent_batch_completes(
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
        root_digest = _final_state_digest(service, RUN)
        a = _full_replay(service, script, RUN)

        b = _full_replay(service, script, a)

        assert _final_state_digest(service, b) == root_digest
        assert _attempts(service, b, "actor-ok") == [(1, "process_completed")]
        assert _attempts(service, b, "actor-bad") == PAUSED_ONCE
    finally:
        service.close()


# -- criterion 5: making B changes nothing it reads ----------------------------


def test_making_the_replay_of_a_replay_leaves_the_root_and_the_intermediate_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        a = _full_replay(service, script, RUN)
        root_before = _snapshot(service, RUN)
        a_before = _snapshot(service, a)

        b = _full_replay(service, script, a)

        assert _snapshot(service, RUN) == root_before
        assert _snapshot(service, a) == a_before
        assert _marked_rows(service, a) == []
        assert _marked_rows(service, b) == []
    finally:
        service.close()


# -- criterion 6: the allowance goes only to the actor that earned it ----------


def test_the_lineage_allowance_goes_only_to_the_actor_whose_root_invocation_was_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Actor B recovered within its attempts in the root; actor A paused."""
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
        marked_actors = [
            list(e["actors"])
            for e in _respond_events(service, RUN)
            if (e.get("metadata") or {}).get("exhausted") == "output_invalid"
        ]
        assert marked_actors == [["actor-a"]]
        script.reply = GOOD
        assert _resume(service) == "completed"
        root_digest = _final_state_digest(service, RUN)
        a = _full_replay(service, script, RUN)
        assert _attempts(service, a, "actor-b") == [(1, "process_failed"), (2, "process_completed")]

        b = _full_replay(service, script, a)

        assert _final_state_digest(service, b) == root_digest
        assert _attempts(service, b, "actor-a") == PAUSED_ONCE
        assert _attempts(service, b, "actor-b") == _attempts(service, a, "actor-b")
    finally:
        service.close()


# -- criterion 7: a marker-free lineage replays as before (pin) ----------------


def test_a_replay_of_a_replay_of_a_marker_free_source_has_the_same_ledger_as_before(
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
        root_digest = _final_state_digest(service, RUN)
        a = _full_replay(service, script, RUN)
        assert _attempts(service, a) == [(1, "process_failed"), (2, "process_completed")]

        b = _full_replay(service, script, a)

        assert _attempts(service, b) == [(1, "process_failed"), (2, "process_completed")]
        _assert_misses_only(service, b)
        assert _final_state_digest(service, b) == root_digest
    finally:
        service.close()


# -- criterion 8: partial replay, and a replay of a root, as before (pins) -----


def test_a_partial_replay_of_the_paused_and_resumed_root_still_diverges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        preview = service.replay_preview(RUN, mode=ReplayMode.PARTIAL, boundary="phase:1")
        before = _snapshot(service, RUN)
        script.prompts.clear()

        with pytest.raises(ValueError) as raised:
            service.replay_run(
                RUN,
                mode=ReplayMode.PARTIAL,
                boundary="phase:1",
                preview_token=preview["preview_token"],
            )

        message = str(raised.value)
        assert message.startswith("REPLAY_PREFIX_DIVERGED"), message
        assert script.prompts == []
        (child,) = _replay_children_of(service, RUN)
        assert service.get_run(child)["status"] == "failed"
        assert _attempts(service, child) == [(1, "process_failed"), (2, "process_failed")]
        assert _marked_rows(service, child) == []
        assert _snapshot(service, RUN) == before
    finally:
        service.close()


def test_a_full_replay_of_a_root_run_has_the_same_child_ledger_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        assert not service.get_run(RUN).get("replay_of")
        root_digest = _final_state_digest(service, RUN)

        a = _full_replay(service, script, RUN)

        assert _attempts(service, a) == PAUSED_ONCE
        _assert_misses_only(service, a)
        assert len({e["invocation_id"] for e in _respond_events(service, a)}) == 1
        assert _final_state_digest(service, a) == root_digest
    finally:
        service.close()


# -- criterion 9: the duplicate-request path -----------------------------------


def test_a_repeated_request_runs_the_created_child_with_the_lineage_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process died after ``create_run`` and before B executed anything."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        root_digest = _final_state_digest(service, RUN)
        a = _full_replay(service, script, RUN)

        real_execute = service.execute_run
        died = {"done": False}

        def dies_once(run_id: str, *args: Any, **kwargs: Any) -> Any:
            if run_id.startswith(f"{a}-replay-") and not died["done"]:
                died["done"] = True
                raise RuntimeError("simulated death after create_run")
            return real_execute(run_id, *args, **kwargs)

        monkeypatch.setattr(service, "execute_run", dies_once)
        with pytest.raises(RuntimeError, match="simulated death"):
            service.replay_run(a, mode=ReplayMode.FULL)
        (created,) = _replay_children_of(service, a)
        assert service.get_run(created)["status"] == "created"
        assert list(service.trace_run(created, evidence=False)) == []
        script.prompts.clear()

        repeated = service.replay_run(a, mode=ReplayMode.FULL)

        assert repeated["run_id"] == created
        assert _replay_children_of(service, a) == [created]
        assert script.prompts == []
        assert service.get_run(created)["status"] == "completed"
        assert _attempts(service, created) == PAUSED_ONCE
        _assert_misses_only(service, created)
        assert _marked_rows(service, created) == []
        _assert_ids_unique(service, created)
        assert _final_state_digest(service, created) == root_digest
    finally:
        service.close()


# -- criterion 10: a cyclic lineage is refused ---------------------------------


def test_a_cyclic_replay_lineage_is_refused_before_any_child_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root's record is made to name A as its full-replay source: A -> RUN -> A."""
    script = _opener(monkeypatch)
    service = _service(tmp_path / "ws")
    try:
        _paused_and_resumed(service, script)
        a = _full_replay(service, script, RUN)
        runs_before = sorted(str(run["id"]) for run in service.list_runs())

        real_get_run = service.get_run

        def cyclic_get_run(run_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
            record = dict(real_get_run(run_id, *args, **kwargs))
            if run_id == RUN:
                record["replay_of"] = a
                record["replay_mode"] = ReplayMode.FULL.value
            return record

        monkeypatch.setattr(service, "get_run", cyclic_get_run)
        script.prompts.clear()

        with pytest.raises(ValueError) as raised:
            service.replay_run(a, mode=ReplayMode.FULL)

        message = str(raised.value)
        assert message.startswith("REPLAY_LINEAGE_INVALID"), message
        assert script.prompts == []
        assert sorted(str(run["id"]) for run in service.list_runs()) == runs_before
        assert _replay_children_of(service, a) == []
    finally:
        service.close()


# -- criterion 11: the pages say what changed ----------------------------------


def test_the_architecture_full_replay_line_says_the_allowance_follows_the_lineage() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    section = page.read_text(encoding="utf-8").split("### 5.5", 1)[1].split("\n### ", 1)[0]
    full = next(line for line in section.splitlines() if line.startswith("- **FULL**"))
    assert "fresh generative draws" not in full, full
    assert "_RecordedExecutor" in full, full
    assert "output_invalid" in full, full
    assert "lineage" in full, full


def test_the_pilot_page_says_finding_3_replay_of_a_replay_is_settled_by_97() -> None:
    page = ROOT / "docs" / "findings" / "2026-11-28-gemini-pilot.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    text = page.read_text(encoding="utf-8")
    finding = text.split("### 3.", 1)[1].split("\n### ", 1)[0]
    assert "replay-of-replay-attempt-grants" in finding, finding
    assert "#97" in finding, finding
