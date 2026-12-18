"""No conformance second call happens while the replay child is unsettled (Issue #343).

``_conformance_replay`` returns a child that may still be ``created``, ``running``
or ``paused``. The check must not call any captured declaration again while the
child is unsettled: the second call would run study code against a child another
execution may still own. The table still reports the child ``incomplete``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from tests import conformance_executors as log
from tests.test_declared_functions_conform import (
    SOURCE,
    _build,
    _declared,
    _entry,
    _run,
    _service,
)


@pytest.fixture(autouse=True)
def _reset_log() -> Iterator[None]:
    log.reset()
    yield
    log.reset()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    tried: list[str] = []

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        tried.append("open")
        raise AssertionError("the conformance check opened a provider network connection")

    monkeypatch.setattr(providers._OPENER, "open", refuse)
    yield
    assert tried == []


class _RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def execute(self, invocation: Any) -> Any:
        self.calls.append(invocation)
        return {"counter": 1}


@pytest.mark.parametrize("status", ["created", "running", "paused"])
def test_an_unsettled_child_with_captured_calls_is_not_called_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    service = _service(tmp_path)
    processes = [_declared("calc")]
    build = _build(service, processes, [_entry("calc", {"states": ["counter"]})])
    assert _run(service, build) == "completed"
    executor = _RecordingExecutor()
    captured = {
        "process_id": "calc",
        "declaration_id": "rules-calc",
        "reference": "package:rules:calc",
        "phase": 0,
        "actor_ids": (),
        "invocation_id": "invocation-1",
        "invocation": object(),
        "executor": executor,
        "result": {"counter": 2},
        "error": None,
    }

    def unsettled(run_id: str) -> dict[str, Any]:
        assert run_id == SOURCE
        return {
            "source_run_id": SOURCE,
            "child_run_id": "unsettled-child",
            "child": {"id": "unsettled-child", "status": status},
            "calls": [captured],
        }

    monkeypatch.setattr(service, "_conformance_replay", unsettled)

    report = service.check_conformance(SOURCE)

    assert executor.calls == [], "a declared function ran again for an unsettled child"
    assert report["status"] == "incomplete"
    assert report["reason"] == "replay_not_comparable"
    assert report["child_status"] == status
    assert report["functions"] == [
        {
            "process_id": "calc",
            "declaration_id": "rules-calc",
            "reference": "package:rules:calc",
            "calls": 0,
            "agreed": 0,
            "disagreed": 0,
            "disagreements": [],
        }
    ]
