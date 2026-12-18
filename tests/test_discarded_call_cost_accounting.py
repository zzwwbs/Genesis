"""A discarded call that ran keeps its estimated cost (#211).

``RunController._discard_pending`` accounts for the calls a stopped concurrent
batch drops. Beside ``calls``, ``unfinished`` and ``usage`` it records how many
finished results were priced, their summed ``estimated_cost``, and how many
finished unpriced. A call still running, or whose future raised or returned
``_ExecutorRaised``, is of unknown cost: ``calls - priced - unpriced``.

The futures are built by hand so every case is deterministic. The controller is
built as ``_pooled_controller`` in ``tests/test_concurrent_model_calls.py``
builds one.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest

from tests.test_concurrent_model_calls import _pooled_controller, _PooledCall

NEW_KEYS = ("priced", "estimated_cost", "unpriced")


def _controller(tmp_path: Path, name: str = "d") -> tuple[Any, Any]:
    return _pooled_controller(tmp_path, _PooledCall(), limit=4, name=name)


def _entry(actor: str, future: Future[Any]) -> tuple[Any, Any, Future[Any]]:
    from genesis.runtime import ProcessInvocation, _ActorTurn

    turn = _ActorTurn(
        process_id="write",
        process={},
        phase=1,
        actor_ids=(actor,),
        max_attempts=1,
        feedback_slots={},
    )
    call = ProcessInvocation(
        invocation_id=f"inv-{actor}", run_id="r", process_id="write", actor_ids=(actor,)
    )
    return turn, call, future


def _finished(metadata: dict[str, Any]) -> Future[Any]:
    from genesis.runtime import ProcessResult

    future: Future[Any] = Future()
    future.set_result(ProcessResult(metadata=metadata))
    return future


def _running() -> Future[Any]:
    future: Future[Any] = Future()
    assert future.set_running_or_notify_cancel()
    return future


def _raising() -> Future[Any]:
    future: Future[Any] = Future()
    future.set_exception(ValueError("the executor raised"))
    return future


def _executor_raised() -> Future[Any]:
    from genesis.runtime import _ExecutorRaised

    future: Future[Any] = Future()
    future.set_result(_ExecutorRaised(ValueError("wrapped")))
    return future


def _discard(controller: Any, futures: list[Future[Any]], prefix: str = "a") -> list[Any]:
    """Discard one batch; return the queue so the requeue can be checked."""
    pending = deque(_entry(f"{prefix}{index}", f) for index, f in enumerate(futures))
    queue: list[tuple[str, ...]] = [("later",)]
    controller._discard_pending(pending, queue)
    expected = [(f"{prefix}{index}",) for index in range(len(futures))] + [("later",)]
    # Criterion 6: every pending actor requeued at the head in pending order,
    # and the pending deque cleared.
    assert queue == expected
    assert len(pending) == 0
    return queue


def _assert_invariant(discarded: dict[str, Any]) -> None:
    assert discarded["priced"] + discarded["unpriced"] <= discarded["calls"]


# -- criterion 1 ---------------------------------------------------------------


def test_finished_discarded_calls_keep_their_estimated_cost(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        _discard(
            controller,
            [
                _finished(
                    {
                        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                        "estimated_cost": 0.2,
                    }
                ),
                _finished({"usage": {"prompt_tokens": 10}}),
                _finished({"usage": {"prompt_tokens": 5}, "estimated_cost": 0.1}),
            ],
        )
        discarded = controller.discarded_calls
        assert discarded["calls"] == 3
        assert discarded["unfinished"] == 0
        assert discarded["priced"] == 2
        assert discarded["unpriced"] == 1
        assert discarded["estimated_cost"] == pytest.approx(0.3)
        assert discarded["usage"] == {"prompt_tokens": 115, "completion_tokens": 50}
        _assert_invariant(discarded)
    finally:
        db.close()


# -- criterion 2 ---------------------------------------------------------------


def test_a_zero_estimated_cost_is_priced(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        _discard(controller, [_finished({"usage": {}, "estimated_cost": 0.0})])
        discarded = controller.discarded_calls
        assert discarded["calls"] == 1
        assert discarded["priced"] == 1
        assert discarded["unpriced"] == 0
        assert discarded["estimated_cost"] == 0.0
    finally:
        db.close()


def test_an_integer_estimated_cost_is_priced(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        _discard(controller, [_finished({"estimated_cost": 2})])
        discarded = controller.discarded_calls
        assert discarded["priced"] == 1
        assert discarded["unpriced"] == 0
        assert discarded["estimated_cost"] == pytest.approx(2.0)
    finally:
        db.close()


# -- criterion 3 ---------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "0.2", True], ids=["none", "string", "bool"])
def test_a_non_numeric_estimated_cost_is_unpriced_and_does_not_raise(
    tmp_path: Path, value: Any
) -> None:
    controller, db = _controller(tmp_path)
    try:
        _discard(
            controller,
            [
                _finished({"usage": {"prompt_tokens": 3}, "estimated_cost": value}),
                _finished({"usage": {"prompt_tokens": 4}, "estimated_cost": 0.5}),
            ],
        )
        discarded = controller.discarded_calls
        assert discarded["calls"] == 2
        assert discarded["priced"] == 1
        assert discarded["unpriced"] == 1
        assert discarded["estimated_cost"] == pytest.approx(0.5)
        assert discarded["usage"] == {"prompt_tokens": 7}
    finally:
        db.close()


# -- criterion 4 ---------------------------------------------------------------


def test_unfinished_and_raising_calls_are_of_unknown_cost(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        cancellable: Future[Any] = Future()
        _discard(
            controller,
            [
                _running(),
                _raising(),
                _executor_raised(),
                _finished({"usage": {"prompt_tokens": 7}, "estimated_cost": 0.25}),
                _finished({"usage": {"prompt_tokens": 2}}),
                cancellable,
            ],
        )
        assert cancellable.cancelled()
        discarded = controller.discarded_calls
        assert discarded["calls"] == 5
        assert discarded["unfinished"] == 1
        assert discarded["priced"] == 1
        assert discarded["unpriced"] == 1
        assert discarded["calls"] - discarded["priced"] - discarded["unpriced"] == 3
        assert discarded["estimated_cost"] == pytest.approx(0.25)
        assert discarded["usage"] == {"prompt_tokens": 9}
    finally:
        db.close()


def test_a_cancelled_future_changes_no_count(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        _discard(controller, [Future()])
        assert controller.discarded_calls == {
            "calls": 0,
            "unfinished": 0,
            "usage": {},
            "priced": 0,
            "estimated_cost": 0.0,
            "unpriced": 0,
        }
    finally:
        db.close()


# -- criterion 5 ---------------------------------------------------------------


def test_a_fresh_controller_has_every_discarded_key(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        assert controller.discarded_calls == {
            "calls": 0,
            "unfinished": 0,
            "usage": {},
            "priced": 0,
            "estimated_cost": 0.0,
            "unpriced": 0,
        }
        assert isinstance(controller.discarded_calls["estimated_cost"], float)
    finally:
        db.close()


def test_discarded_counts_accumulate_across_batches(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        _discard(
            controller,
            [_finished({"usage": {"prompt_tokens": 1}, "estimated_cost": 0.1}), _running()],
            prefix="a",
        )
        _discard(
            controller,
            [
                _finished({"usage": {"prompt_tokens": 2}, "estimated_cost": 0.2}),
                _finished({"usage": {"prompt_tokens": 4}}),
                _raising(),
            ],
            prefix="b",
        )
        discarded = controller.discarded_calls
        assert discarded["calls"] == 5
        assert discarded["unfinished"] == 1
        assert discarded["priced"] == 2
        assert discarded["unpriced"] == 1
        assert discarded["estimated_cost"] == pytest.approx(0.3)
        assert discarded["usage"] == {"prompt_tokens": 7}
        _assert_invariant(discarded)
    finally:
        db.close()


# -- criterion 6 (pin: the requeue is unchanged) -------------------------------


def test_discard_requeues_every_pending_actor_in_order(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    try:
        cancellable: Future[Any] = Future()
        _discard(
            controller,
            [
                _running(),
                _raising(),
                _executor_raised(),
                _finished({"estimated_cost": 0.1}),
                _finished({}),
                cancellable,
            ],
        )
    finally:
        db.close()


# -- criterion 7 ---------------------------------------------------------------


def _service_with_execution(tmp_path: Path) -> Any:
    from tests.test_run_interruption import _service

    service = _service(tmp_path / "svc")
    service.persistence.record_run_execution("run", {"model_concurrency": {}})
    return service


def test_the_execution_record_carries_the_discarded_cost(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    service = _service_with_execution(tmp_path)
    try:
        _discard(
            controller,
            [
                _finished({"usage": {"prompt_tokens": 100}, "estimated_cost": 0.2}),
                _finished({"usage": {"prompt_tokens": 10}}),
                _running(),
            ],
        )
        service._record_execution_outcome("run", controller)
        recorded = service.get_run("run")["executions"][-1]["discarded_calls"]
        for key in NEW_KEYS:
            assert key in recorded
        assert recorded["calls"] == 3
        assert recorded["unfinished"] == 1
        assert recorded["priced"] == 1
        assert recorded["unpriced"] == 1
        assert recorded["estimated_cost"] == pytest.approx(0.2)
        assert recorded["usage"] == {"prompt_tokens": 110}
        assert recorded == controller.discarded_calls
    finally:
        service.close()
        db.close()


def test_no_discarded_call_writes_no_discarded_record(tmp_path: Path) -> None:
    controller, db = _controller(tmp_path)
    service = _service_with_execution(tmp_path)
    try:
        controller.execution_decisions["write"] = {"concurrent": True}
        service._record_execution_outcome("run", controller)
        latest = service.get_run("run")["executions"][-1]
        assert "discarded_calls" not in latest
        assert latest["processes"] == {"write": {"concurrent": True}}
    finally:
        service.close()
        db.close()
