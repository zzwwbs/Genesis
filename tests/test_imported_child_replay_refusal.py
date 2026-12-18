"""A replay of an imported replay child reproduces the record or names its ancestor.

Issue #207 (``replay-boundaries`` slice 6, ``imported-child-replay-refusal``,
the second part of ``imported-child-replay``): since #206 an import keeps the
bundle's replay lineage under ``manifest.origin.replay_lineage``. A replay of
such a run had no ``replay_of`` to follow for the ``output_invalid`` grant its
source earned, so a FULL replay created a child and failed it with
``REPLAY_RECORD_MISSING``, and a partial or branch replay was refused with
``REPLAY_ATTEMPTS_UNREACHABLE`` without naming the missing ancestor. The one
reachability rule is now applied, for a source with a stored lineage, to every
invocation served from recordings, and a failure is ``REPLAY_ANCESTOR_MISSING``
naming the ancestor, before any run is created or any executor is built.

The source runs are built as ``tests/test_partial_replay_attempt_grants.py``
builds them (``_rounds_service`` + ``_rounds_paused_in_round_1``). The scripted
provider behind a faked ``providers._OPENER.open`` makes no real call, and
``_Script.prompts`` counts the calls. The entry points are
``GenesisService.export_run`` (reproducibility mode), ``import_run``,
``replay_preview``, ``replay_run``, ``list_runs``, ``get_run``, ``trace_run``,
``persistence.latest_state``, ``POST /runs/{id}/replays``,
``POST /runs/{id}/replays/preview`` and ``genesis.cli.main`` (``replay``).
``GenesisService._build_executors`` is spied on, never replaced.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.test_exhausted_actor_pauses import GOOD, KEY_ENV, RUN, _execute, _opener, _Script
from tests.test_imported_child_replay import _export, _import
from tests.test_partial_replay_attempt_grants import (
    PAUSED_ONCE,
    _attempts,
    _final_state_digest,
    _replay,
    _rounds_paused_in_round_1,
    _rounds_service,
    _run_ids,
    _snapshot,
)

CODE = "REPLAY_ANCESTOR_MISSING"
NOT_A_PREVIEW = "not-a-preview"
LENIENT: dict[str, Any] = {
    "overrides": {"policy": "lenient"},
    "justification": "branch the suffix under the lenient policy",
}


# -- helpers --------------------------------------------------------------------


def _spy_build_executors(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record every ``GenesisService._build_executors`` call, on every service."""
    calls: list[Any] = []
    real = GenesisService._build_executors

    def spying(self: GenesisService, *args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(GenesisService, "_build_executors", spying)
    return calls


def _add_profile(service: GenesisService) -> None:
    """The scripted ``exhausted-model`` profile, as ``_rounds_service`` creates it."""
    service.create_model_profile(
        {
            "id": "exhausted-model",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "exhausted-model-v1",
            "api_key_env": KEY_ENV,
            "parameters": {"temperature": 0},
            "max_retries": 0,
        }
    )


def _local_child(
    service: GenesisService, mode: ReplayMode, boundary: str | None, **kwargs: Any
) -> str:
    if mode == ReplayMode.FULL:
        replay = service.replay_run(RUN, mode=ReplayMode.FULL)
    else:
        replay = _replay(service, RUN, mode, boundary, **kwargs)  # type: ignore[arg-type]
    child = str(replay["run_id"])
    assert service.get_run(child)["status"] == "completed"
    return child


class _Imported:
    """A run built in a first workspace and imported alone into a second."""

    def __init__(
        self,
        workspace: Path,
        run_id: str,
        script: _Script,
        digest: str,
        ledger: list[tuple[int, str]],
        lineage_source: str | None,
    ) -> None:
        self.workspace = workspace
        self.run_id = run_id
        self.script = script
        self.digest = digest
        self.ledger = ledger
        self.lineage_source = lineage_source


def _imported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    child: tuple[ReplayMode, str | None] | None,
    paused: bool = True,
    branchable: bool = False,
    imported_id: str = "imp-child",
) -> _Imported:
    """Build the source in ``ws``; export ``child`` of it (or the root); import into ``ws2``.

    The final state digest and ``respond`` ledger of the exported run are
    saved before export: an imported run has no state rows.
    """
    script = _opener(monkeypatch)
    source = _rounds_service(tmp_path / "ws", branchable=branchable)
    try:
        if paused:
            _rounds_paused_in_round_1(source, script)
        else:
            script.reply = GOOD
            assert _execute(source) == "completed"
            assert _attempts(source, RUN, phase=0) == [(1, "process_completed")]
        exported = RUN
        if child is not None:
            exported = _local_child(source, child[0], child[1])
        digest = _final_state_digest(source, exported)
        ledger = _attempts(source, exported)
        bundle = _export(source, exported, "exported")
    finally:
        source.close()
    receiver = _import(bundle, tmp_path / "ws2", imported_id)
    try:
        origin = (receiver.get_run(imported_id).get("manifest") or {}).get("origin") or {}
        lineage = origin.get("replay_lineage") or {}
        assert receiver.persistence.latest_state(imported_id) is None
    finally:
        receiver.close()
    script.prompts.clear()
    return _Imported(
        tmp_path / "ws2",
        imported_id,
        script,
        digest,
        ledger,
        lineage.get("source_run_id") if lineage else None,
    )


def _assert_clean_refusal(
    service: GenesisService,
    script: _Script,
    imported: str,
    spy: list[Any],
    calls: list[Callable[[], Any]],
) -> list[str]:
    """Each call raises ``REPLAY_ANCESTOR_MISSING`` naming ``RUN``; nothing is made."""
    runs_before = _run_ids(service)
    source_before = _snapshot(service, imported)
    script.prompts.clear()
    spy.clear()

    messages: list[str] = []
    for call in calls:
        with pytest.raises(ValueError) as refused:
            call()
        message = str(refused.value)
        assert message.startswith(f"{CODE}:"), message
        assert RUN in message, message
        assert imported in message, message
        messages.append(message)

    assert _run_ids(service) == runs_before, "a refused replay must create no run"
    assert _snapshot(service, imported) == source_before
    assert service.persistence.latest_state(imported) is None
    assert script.prompts == [], "a refused replay must not call the provider"
    assert spy == [], "a refused replay must build no executor"
    return messages


# -- criterion 1: a FULL replay of the imported full child ----------------------


def test_a_full_replay_of_an_imported_full_child_is_refused_naming_the_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(tmp_path, monkeypatch, child=(ReplayMode.FULL, None))
    assert built.lineage_source == RUN
    assert built.ledger[:3] == PAUSED_ONCE
    spy = _spy_build_executors(monkeypatch)
    service = GenesisService(built.workspace)
    try:
        (message,) = _assert_clean_refusal(
            service,
            built.script,
            built.run_id,
            spy,
            [lambda: service.replay_run(built.run_id, mode=ReplayMode.FULL)],
        )
    finally:
        service.close()
    assert "respond" in message, message
    assert re.search(r"phase\W*0\b", message), message
    assert re.search(r"attempt\D{0,3}3\b", message), message
    assert re.search(r"limit\D{0,6}2\b", message), message
    assert "workspace" in message, message
    assert "reproducibility bundle" in message, message
    # The message ends with the recovery, after the facts it names.
    assert message.rindex("reproducibility bundle") > message.index(RUN), message


# -- criterion 2: PARTIAL preview and replay of the imported full child ---------


@pytest.mark.parametrize("boundary", ["phase:1", "phase:2"])
def test_a_partial_replay_of_an_imported_full_child_is_refused_naming_the_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    built = _imported(tmp_path, monkeypatch, child=(ReplayMode.FULL, None))
    spy = _spy_build_executors(monkeypatch)
    service = GenesisService(built.workspace)
    try:
        _assert_clean_refusal(
            service,
            built.script,
            built.run_id,
            spy,
            [
                lambda: service.replay_preview(
                    built.run_id, mode=ReplayMode.PARTIAL, boundary=boundary
                ),
                lambda: service.replay_run(
                    built.run_id,
                    mode=ReplayMode.PARTIAL,
                    boundary=boundary,
                    preview_token=NOT_A_PREVIEW,
                ),
            ],
        )
    finally:
        service.close()


# -- criterion 3: BRANCH preview and replay of the imported full child ----------


def test_a_branch_replay_of_an_imported_full_child_is_refused_naming_the_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(tmp_path, monkeypatch, child=(ReplayMode.FULL, None), branchable=True)
    spy = _spy_build_executors(monkeypatch)
    service = GenesisService(built.workspace)
    try:
        _assert_clean_refusal(
            service,
            built.script,
            built.run_id,
            spy,
            [
                lambda: service.replay_preview(
                    built.run_id, mode=ReplayMode.BRANCH, boundary="phase:1", **LENIENT
                ),
                lambda: service.replay_run(
                    built.run_id,
                    mode=ReplayMode.BRANCH,
                    boundary="phase:1",
                    preview_token=NOT_A_PREVIEW,
                    **LENIENT,
                ),
            ],
        )
    finally:
        service.close()


# -- criterion 4: a FULL replay of the imported partial child -------------------


def test_a_full_replay_of_an_imported_partial_child_is_refused_naming_the_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(
        tmp_path, monkeypatch, child=(ReplayMode.PARTIAL, "phase:1"), imported_id="imp-partial"
    )
    assert built.lineage_source == RUN
    spy = _spy_build_executors(monkeypatch)
    service = GenesisService(built.workspace)
    try:
        _assert_clean_refusal(
            service,
            built.script,
            built.run_id,
            spy,
            [lambda: service.replay_run(built.run_id, mode=ReplayMode.FULL)],
        )
    finally:
        service.close()


# -- criterion 5: the ancestor survives a chain of imports ----------------------


def test_a_full_replay_after_a_chain_of_imports_is_refused_naming_the_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(tmp_path, monkeypatch, child=(ReplayMode.FULL, None))
    second = GenesisService(built.workspace)
    try:
        again = _export(second, built.run_id, "again")
    finally:
        second.close()
    _import(again, tmp_path / "ws3", "imp-again").close()

    spy = _spy_build_executors(monkeypatch)
    service = GenesisService(tmp_path / "ws3")
    try:
        _assert_clean_refusal(
            service,
            built.script,
            "imp-again",
            spy,
            [lambda: service.replay_run("imp-again", mode=ReplayMode.FULL)],
        )
    finally:
        service.close()


# -- criterion 6 (pin): an imported full child of a calm source -----------------


def test_a_full_replay_of_an_imported_child_of_a_calm_source_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(tmp_path, monkeypatch, child=(ReplayMode.FULL, None), paused=False)
    assert built.lineage_source == RUN
    service = GenesisService(built.workspace)
    try:
        replay = service.replay_run(built.run_id, mode=ReplayMode.FULL)
        child = str(replay["run_id"])
        assert service.get_run(child)["status"] == "completed"
        assert built.script.prompts == []
        assert _attempts(service, child) == built.ledger
        assert _final_state_digest(service, child) == built.digest
    finally:
        service.close()


# -- criterion 7 (pin): partial and branch of the imported calm child -----------


def test_a_partial_replay_of_an_imported_child_of_a_calm_source_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(
        tmp_path, monkeypatch, child=(ReplayMode.FULL, None), paused=False, branchable=True
    )
    service = GenesisService(built.workspace)
    try:
        _add_profile(service)
        built.script.reply = GOOD
        built.script.prompts.clear()
        replay = _replay(service, built.run_id, ReplayMode.PARTIAL, "phase:1")
        child = str(replay["run_id"])
        assert service.get_run(child)["status"] == "completed"
        assert _attempts(service, child, phase=0) == [(1, "process_completed")]
        # The live phase 1 only: phase 0 is served from the imported records.
        assert len(built.script.prompts) == 1, built.script.prompts
        assert _final_state_digest(service, child) == built.digest
    finally:
        service.close()


def test_a_branch_replay_of_an_imported_child_of_a_calm_source_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(
        tmp_path, monkeypatch, child=(ReplayMode.FULL, None), paused=False, branchable=True
    )
    service = GenesisService(built.workspace)
    try:
        _add_profile(service)
        built.script.reply = GOOD
        built.script.prompts.clear()
        replay = _replay(service, built.run_id, ReplayMode.BRANCH, "phase:1", **LENIENT)
        child = str(replay["run_id"])
        assert service.get_run(child)["status"] == "completed"
        assert _attempts(service, child, phase=0) == [(1, "process_completed")]
        assert _attempts(service, child, phase=1) == [(1, "process_completed")]
        assert len(built.script.prompts) == 1, built.script.prompts
    finally:
        service.close()


# -- criterion 8 (pin): the imported paused root --------------------------------


def test_replays_of_the_imported_paused_root_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _imported(tmp_path, monkeypatch, child=None, imported_id="imp-root")
    assert built.lineage_source is None
    service = GenesisService(built.workspace)
    try:
        full = str(service.replay_run(built.run_id, mode=ReplayMode.FULL)["run_id"])
        assert service.get_run(full)["status"] == "completed"
        assert built.script.prompts == []
        assert _attempts(service, full, phase=0) == PAUSED_ONCE
        assert _attempts(service, full, phase=1) == [(1, "process_completed")]
        assert _final_state_digest(service, full) == built.digest

        _add_profile(service)
        built.script.reply = GOOD
        built.script.prompts.clear()
        partial = str(_replay(service, built.run_id, ReplayMode.PARTIAL, "phase:1")["run_id"])
        assert service.get_run(partial)["status"] == "completed"
        assert _attempts(service, partial, phase=0) == PAUSED_ONCE
        # The live phase 1 only.
        assert len(built.script.prompts) == 1, built.script.prompts
    finally:
        service.close()


# -- criterion 9 (pin): local replays are unchanged -----------------------------


def test_local_replays_of_the_full_and_partial_children_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    service = _rounds_service(tmp_path / "ws", branchable=True)
    try:
        _rounds_paused_in_round_1(service, script)
        a = _local_child(service, ReplayMode.FULL, None)
        p = _local_child(service, ReplayMode.PARTIAL, "phase:1")
        script.reply = GOOD

        script.prompts.clear()
        full = str(service.replay_run(a, mode=ReplayMode.FULL)["run_id"])
        assert service.get_run(full)["status"] == "completed"
        assert _attempts(service, full, phase=0) == PAUSED_ONCE
        assert script.prompts == []

        for mode, kwargs in ((ReplayMode.PARTIAL, {}), (ReplayMode.BRANCH, LENIENT)):
            script.prompts.clear()
            child = str(_replay(service, a, mode, "phase:1", **kwargs)["run_id"])
            assert service.get_run(child)["status"] == "completed", mode
            assert _attempts(service, child, phase=0) == PAUSED_ONCE, mode
            assert _attempts(service, child, phase=1) == [(1, "process_completed")], mode
            assert len(script.prompts) == 1, (mode, script.prompts)

        script.prompts.clear()
        of_p = str(service.replay_run(p, mode=ReplayMode.FULL)["run_id"])
        assert service.get_run(of_p)["status"] == "completed"
        assert _attempts(service, of_p, phase=0) == PAUSED_ONCE
        assert script.prompts == []
    finally:
        service.close()


# -- criterion 10: the API ------------------------------------------------------

_PARTIAL = {"mode": "partial", "boundary": "phase:1"}
_BRANCH = {
    "mode": "branch",
    "boundary": "phase:1",
    "overrides": {"policy": "lenient"},
    "justification": "branch the suffix under the lenient policy",
}


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("replays", {"mode": "full"}),
        ("replays/preview", _PARTIAL),
        ("replays/preview", _BRANCH),
        ("replays", {**_PARTIAL, "preview_token": NOT_A_PREVIEW}),
        ("replays", {**_BRANCH, "preview_token": NOT_A_PREVIEW}),
    ],
    ids=["full", "preview-partial", "preview-branch", "replay-partial", "replay-branch"],
)
def test_the_api_refuses_a_replay_of_an_imported_full_child_naming_the_ancestor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, body: dict[str, Any]
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    built = _imported(tmp_path, monkeypatch, child=(ReplayMode.FULL, None), branchable=True)
    service = GenesisService(built.workspace)
    try:
        runs_before = _run_ids(service)
    finally:
        service.close()
    spy = _spy_build_executors(monkeypatch)
    built.script.prompts.clear()
    client = TestClient(create_app(built.workspace), base_url="http://127.0.0.1")

    response = client.post(f"/runs/{built.run_id}/{path}", json=body)

    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == CODE, response.text
    assert RUN in str(error.get("message")), response.text
    assert built.script.prompts == []
    assert spy == []
    service = GenesisService(built.workspace)
    try:
        assert _run_ids(service) == runs_before
    finally:
        service.close()


# -- criterion 11: the CLI ------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        ["--mode", "full"],
        ["--mode", "partial", "--boundary", "phase:1"],
        [
            "--mode",
            "branch",
            "--boundary",
            "phase:1",
            "--override",
            "policy=lenient",
            "--justification",
            "branch the suffix under the lenient policy",
        ],
    ],
    ids=["full", "partial", "branch"],
)
def test_the_cli_refuses_a_replay_of_an_imported_full_child_naming_the_ancestor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    from genesis.cli import main

    built = _imported(tmp_path, monkeypatch, child=(ReplayMode.FULL, None), branchable=True)
    service = GenesisService(built.workspace)
    try:
        runs_before = _run_ids(service)
    finally:
        service.close()
    spy = _spy_build_executors(monkeypatch)
    built.script.prompts.clear()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exited:
        main(["replay", str(built.workspace), "--run-id", built.run_id, *extra])

    assert exited.value.code == 1
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith(f"{CODE}:"), err
    assert RUN in lines[0], err
    assert built.script.prompts == []
    assert spy == []
    service = GenesisService(built.workspace)
    try:
        assert _run_ids(service) == runs_before
    finally:
        service.close()
