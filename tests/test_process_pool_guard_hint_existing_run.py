"""A failed pool must hint even when the experiment already has finished runs.

The Issue defines "no cell started" as no submitted worker returning a result
and no run's status changing since dispatch. Re-running an existing experiment
dispatches runs that are already ``completed``, and those must not be mistaken
for cells that started in this dispatch (process-pool-guard-hint).
"""

from __future__ import annotations

import concurrent.futures
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.test_manifest_replication import _setup

EXPERIMENT = "experiment-guard-existing"
GUARD = "if __name__ == '__main__'"


def _workspace(tmp_path: Path) -> Path:
    # Process workers cannot carry executor_overrides, so tick is the
    # unmarked variant (issue #293).
    workspace = _setup(tmp_path, process_workers=True)
    service = GenesisService(workspace)
    try:
        service.create_run(
            {
                "id": EXPERIMENT,
                "study_id": "rep-study",
                "build": service.get_run("experiment-1")["build"],
            }
        )
        # One completed cell before the failing dispatch. A protocol re-uses an
        # existing run under the same experiment id, so its status is completed
        # when the pool fails.
        completed = service.execute_protocol(EXPERIMENT, only_conditions=["base"], replications=1)
        assert completed["status"] == "completed", completed
    finally:
        service.close()
    return workspace


def _fake_pool(
    submit: Callable[[int, Callable[..., Any], tuple[Any, ...]], Future[Any]],
) -> type:
    class FakePool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.calls = 0

        def __enter__(self) -> FakePool:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def shutdown(self, *args: Any, **kwargs: Any) -> None:
            return None

        def submit(self, fn: Callable[..., Any], *args: Any) -> Future[Any]:
            index = self.calls
            self.calls += 1
            return submit(index, fn, args)

    return FakePool


def _failed(error: BaseException) -> Future[Any]:
    future: Future[Any] = Future()
    future.set_exception(error)
    return future


@pytest.mark.parametrize("failure", ["submit_reset", "futures_broken"])
def test_pool_failure_with_an_existing_completed_run_still_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    workspace = _workspace(tmp_path)
    original = (
        ConnectionResetError(104, "Connection reset by peer")
        if failure == "submit_reset"
        else BrokenProcessPool("pool broken")
    )

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        if failure == "submit_reset":
            raise original
        return _failed(original)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
    service = GenesisService(workspace)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            service.execute_protocol(
                EXPERIMENT,
                parallel=True,
                max_workers=2,
                worker_kind="process",
                replications=2,
            )
        # The pre-existing run kept its status: no cell started in this dispatch.
        assert service.get_run(f"{EXPERIMENT}-base-1")["status"] == "completed"
    finally:
        service.close()
    message = str(excinfo.value)
    assert message.startswith("PROCESS_POOL_FAILED:"), message
    assert GUARD in message, message
    assert type(original).__name__ in message, message
    assert excinfo.value.__cause__ is original
