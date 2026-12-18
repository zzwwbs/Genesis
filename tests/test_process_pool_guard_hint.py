"""A process pool that fails before any protocol cell started (process-pool-guard-hint).

Finding 9 of the 2026-11-28 Gemini pilot: ``execute_protocol(parallel=True)``
called from a script without an ``if __name__ == '__main__':`` guard failed with
a bare ``ConnectionResetError`` from the forkserver. Such a failure is reported
as one ``PROCESS_POOL_FAILED`` error, chained from the original exception; a
pool that fails after a cell started is reported as it is today.

The failing pool is injected by patching ``concurrent.futures.ProcessPoolExecutor``,
which ``execute_protocol`` imports when it is called.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import subprocess
import sys
import textwrap
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.test_manifest_replication import _setup

EXPERIMENT = "experiment-guard"
GUARD = "if __name__ == '__main__'"


def _template(tmp_path: Path) -> Path:
    """Workspace with a template run, made as the process-pool semantics test does."""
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
    finally:
        service.close()
    return workspace


def _cells() -> list[str]:
    return [f"{EXPERIMENT}-{cond}-{rep}" for cond in ("base", "alt") for rep in (1, 2)]


def _execute(service: GenesisService) -> dict[str, Any]:
    return service.execute_protocol(
        EXPERIMENT, parallel=True, max_workers=2, worker_kind="process", replications=2
    )


def _fake_pool(
    submit: Callable[[int, Callable[..., Any], tuple[Any, ...]], Future[Any]],
) -> type:
    """A ProcessPoolExecutor stand-in whose ``submit`` is given by the test."""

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


def _returned(value: Any) -> Future[Any]:
    future: Future[Any] = Future()
    future.set_result(value)
    return future


def _assert_guard_error(excinfo: pytest.ExceptionInfo[BaseException], cause: BaseException) -> None:
    message = str(excinfo.value)
    assert message.startswith("PROCESS_POOL_FAILED:"), message
    assert GUARD in message, message
    assert type(cause).__name__ in message, message
    assert excinfo.value.__cause__ is cause


def _assert_cells_untouched(workspace: Path) -> None:
    service = GenesisService(workspace)
    try:
        for trial_id in _cells():
            assert service.get_run(trial_id)["status"] == "created", trial_id
        # Nothing new is written: no outcomes record on the template.
        assert not service.get_run(EXPERIMENT).get("outcomes")
    finally:
        service.close()


# -- A pool that fails at start ----------------------------------------------


def test_first_submit_connection_reset_raises_process_pool_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 1."""
    workspace = _template(tmp_path)
    reset = ConnectionResetError(104, "Connection reset by peer")

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        raise reset

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
    service = GenesisService(workspace)
    try:
        with pytest.raises(Exception) as excinfo:
            _execute(service)
    finally:
        service.close()
    _assert_guard_error(excinfo, reset)
    assert "ConnectionResetError" in str(excinfo.value)


def test_every_future_broken_raises_process_pool_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2: every future fails with BrokenProcessPool before any result."""
    workspace = _template(tmp_path)
    broken = BrokenProcessPool("A process in the process pool was terminated abruptly")

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        return _failed(broken)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
    service = GenesisService(workspace)
    try:
        with pytest.raises(Exception) as excinfo:
            _execute(service)
    finally:
        service.close()
    _assert_guard_error(excinfo, broken)


def test_submit_raising_broken_pool_raises_process_pool_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 2: ``submit`` itself raises BrokenProcessPool."""
    workspace = _template(tmp_path)
    broken = BrokenProcessPool("A child process terminated abruptly, the process pool is broken")

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        raise broken

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
    service = GenesisService(workspace)
    try:
        with pytest.raises(Exception) as excinfo:
            _execute(service)
    finally:
        service.close()
    _assert_guard_error(excinfo, broken)


@pytest.mark.parametrize("failure", ["submit_reset", "futures_broken"])
def test_refused_protocol_leaves_cells_created_and_a_retry_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Criterion 3: the cells stay created; a retry with a working pool runs them."""
    workspace = _template(tmp_path)

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        if failure == "submit_reset":
            raise ConnectionResetError(104, "Connection reset by peer")
        return _failed(BrokenProcessPool("pool broken"))

    with monkeypatch.context() as patch:
        patch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
        service = GenesisService(workspace)
        try:
            with pytest.raises(Exception, match=r"^PROCESS_POOL_FAILED:"):
                _execute(service)
        finally:
            service.close()

    _assert_cells_untouched(workspace)

    service = GenesisService(workspace)
    try:
        result = _execute(service)
        assert result["status"] == "completed", result
        assert sorted(result["runs"]) == sorted(_cells())
        for trial_id in _cells():
            assert service.get_run(trial_id)["status"] == "completed", trial_id
    finally:
        service.close()


# -- A pool that fails after cells started (pins) ----------------------------


def test_pool_breaking_after_a_result_is_reported_per_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 4 (pin): the first future returns, the later ones break."""
    workspace = _template(tmp_path)

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        if index == 0:
            return _returned((True, ""))
        return _failed(BrokenProcessPool("pool broken"))

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
    service = GenesisService(workspace)
    try:
        result = _execute(service)
    finally:
        service.close()
    assert result["status"] == "partial"
    first, *later = result["runs"]
    assert first not in result["failures"]
    for trial_id in later:
        assert result["failures"][trial_id].startswith("BrokenProcessPool:"), result
    assert "PROCESS_POOL_FAILED" not in repr(result)


def test_connection_reset_after_a_result_leaves_unwrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 5 (pin): a reset on a later submit leaves as it is today."""
    workspace = _template(tmp_path)
    reset = ConnectionResetError(104, "Connection reset by peer")

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        if index == 0:
            return _returned((True, ""))
        raise reset

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
    service = GenesisService(workspace)
    try:
        with pytest.raises(ConnectionResetError) as excinfo:
            _execute(service)
    finally:
        service.close()
    assert excinfo.value is reset
    assert "PROCESS_POOL_FAILED" not in str(excinfo.value)


def test_pool_breaking_after_a_cell_ran_is_not_blamed_on_the_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 6 (pin): a run left its created status before the futures broke.

    The fake executes the first cell with the real worker in-process, as a
    worker killed after running would, then fails every future.
    """
    workspace = _template(tmp_path)
    ran: list[str] = []

    def submit(index: int, fn: Callable[..., Any], args: tuple[Any, ...]) -> Future[Any]:
        if index == 0:
            fn(*args)
            ran.append(str(args[0]))
        return _failed(BrokenProcessPool("pool broken"))

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _fake_pool(submit))
    service = GenesisService(workspace)
    try:
        result = _execute(service)
        assert ran and service.get_run(ran[0])["status"] != "created"
    finally:
        service.close()
    assert result["status"] == "partial"
    assert set(result["failures"]) == set(result["runs"])
    for diagnostic in result["failures"].values():
        assert diagnostic.startswith("BrokenProcessPool:"), result
    assert "PROCESS_POOL_FAILED" not in repr(result)


# -- The real reproduction ---------------------------------------------------


def _default_start_method() -> str:
    # get_context() does not fix the start method, unlike get_start_method().
    return multiprocessing.get_context().get_start_method()


@pytest.mark.skipif(
    _default_start_method() != "forkserver",
    reason="the guard-less failure reproduces only where the default start method is forkserver",
)
def test_guardless_script_reports_process_pool_failed(tmp_path: Path) -> None:
    """Criterion 7: a real guard-less script under the forkserver."""
    workspace = _template(tmp_path)
    script = tmp_path / "guardless.py"
    script.write_text(
        textwrap.dedent(
            f"""\
            from genesis.service import GenesisService

            service = GenesisService({str(workspace)!r})
            service.execute_protocol(
                {EXPERIMENT!r}, parallel=True, max_workers=2, worker_kind="process"
            )
            service.close()
            """
        )
    )
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    stderr = completed.stderr
    assert completed.returncode != 0, stderr
    assert "PROCESS_POOL_FAILED" in stderr, stderr
    assert "__main__" in stderr, stderr
    last = [line for line in stderr.splitlines() if line.strip()][-1]
    assert not last.startswith("ConnectionResetError"), stderr
