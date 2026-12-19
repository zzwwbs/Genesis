"""A run's estimated cost is summed on read, with what was unpriced or unknown.

Issue #213 (``replay-boundaries`` slice 9, ``run-estimated-cost-summary``):
#209 priced a model call whether or not its process has an output schema, and
#211 put ``priced``, ``estimated_cost`` and ``unpriced`` on a run's
``executions[].discarded_calls``. Nothing summed either. ``GET /runs/{run_id}``
and ``genesis status`` now return the stored record plus
``estimated_cost_summary``, computed each time by
``genesis.service.run_estimated_cost_summary(events, executions)`` and returned
by ``GenesisService.read_run(run_id)``. ``GenesisService.get_run`` and the
stored record do not change.

The entry points are those the Issue names: ``run_estimated_cost_summary``
(criteria 1 to 6, over hand-built mappings), ``GenesisService.read_run``
(criteria 7 to 12, 14), ``GET /runs/{run_id}`` through ``TestClient`` and
``genesis.cli.main(["status", ...])`` (criterion 13), and ``get_run`` /
``persistence.get_run`` to show the record is untouched.

Runs use the real ``OpenAICompatibleProvider`` behind a faked
``providers._OPENER.open``, as ``tests/test_cost_without_output_schema.py``
does. Nothing leaves the machine. The names the slice adds are imported inside
each test so the file collects on the base.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.providers import ProviderExecutor
from genesis.service import GenesisService
from tests.private_documents import read_private

FIELDS = {
    "total",
    "priced_results",
    "unpriced_results",
    "discarded_priced",
    "discarded_unpriced",
    "discarded_unknown",
    "incomplete",
}
USAGE = {"prompt_tokens": 10, "completion_tokens": 5}


def _summary(events: Any, executions: list[Any]) -> dict[str, Any]:
    from genesis.service import run_estimated_cost_summary

    result = run_estimated_cost_summary(events, executions)
    assert set(result) == FIELDS, result
    return dict(result)


def _call(**metadata: Any) -> dict[str, Any]:
    """A committed model-call event: its metadata carries a ``usage`` mapping."""
    return {"kind": "process_completed", "metadata": {"usage": dict(USAGE), **metadata}}


def _invariants(summary: dict[str, Any], calls: int, discarded: int) -> None:
    """Criterion 6: each counted thing is in exactly one count."""
    assert summary["priced_results"] + summary["unpriced_results"] == calls
    assert (
        summary["discarded_priced"] + summary["discarded_unpriced"] + summary["discarded_unknown"]
        == discarded
    )
    assert summary["incomplete"] is (
        summary["unpriced_results"] + summary["discarded_unpriced"] + summary["discarded_unknown"]
        > 0
    )


# -- criterion 1: the seven fields over priced and unpriced events --------------


def test_the_summary_counts_priced_and_unpriced_model_call_events() -> None:
    events = [_call(estimated_cost=0.2), _call(estimated_cost=0.0), _call()]
    summary = _summary(events, [])
    assert summary["total"] == pytest.approx(0.2)
    assert summary["priced_results"] == 2
    assert summary["unpriced_results"] == 1
    assert summary["discarded_priced"] == 0
    assert summary["discarded_unpriced"] == 0
    assert summary["discarded_unknown"] == 0
    assert summary["incomplete"] is True
    _invariants(summary, calls=3, discarded=0)


def test_the_summary_is_complete_when_every_event_is_priced() -> None:
    summary = _summary([_call(estimated_cost=0.2), _call(estimated_cost=0.0)], [])
    assert summary["total"] == pytest.approx(0.2)
    assert (summary["priced_results"], summary["unpriced_results"]) == (2, 0)
    assert summary["incomplete"] is False
    _invariants(summary, calls=2, discarded=0)


def test_the_summary_reads_the_events_from_a_one_pass_iterator() -> None:
    def events() -> Iterator[dict[str, Any]]:
        yield _call(estimated_cost=0.25)
        yield _call(estimated_cost=0.5)

    summary = _summary(events(), [])
    assert summary["total"] == pytest.approx(0.75)
    assert summary["priced_results"] == 2


# -- criterion 2: what is a model-call event, and what is a price ----------------


@pytest.mark.parametrize(
    "event",
    [
        {"kind": "process_completed", "process_id": "tick", "outputs": {}, "metadata": {}},
        {"kind": "process_completed", "process_id": "tick"},
        {
            "kind": "process_failed",
            "metadata": {"code": "PROCESS_RAISED", "error": "boom", "estimated_cost": 1.0},
        },
        {"kind": "run_paused", "metadata": None},
        {"kind": "process_completed", "metadata": "not a mapping"},
        {"kind": "process_completed", "metadata": {"usage": None, "estimated_cost": 1.0}},
        {"kind": "process_completed", "metadata": {"usage": [1, 2], "estimated_cost": 1.0}},
        {"kind": "process_completed", "metadata": {"usage": "10 tokens", "estimated_cost": 1.0}},
    ],
    ids=[
        "deterministic-empty-metadata",
        "no-metadata",
        "raised-attempt-without-usage",
        "run-level-event",
        "metadata-not-a-mapping",
        "usage-none",
        "usage-a-list",
        "usage-a-string",
    ],
)
def test_an_event_that_is_not_a_model_call_is_not_counted(event: dict[str, Any]) -> None:
    summary = _summary([event, _call(estimated_cost=0.1)], [])
    assert (summary["priced_results"], summary["unpriced_results"]) == (1, 0)
    assert summary["total"] == pytest.approx(0.1)
    assert summary["incomplete"] is False
    _invariants(summary, calls=1, discarded=0)


@pytest.mark.parametrize(
    "cost",
    [None, "0.3", True, False, [0.3], {"usd": 0.3}],
    ids=["none", "a-string", "true", "false", "a-list", "a-mapping"],
)
def test_a_model_call_whose_cost_is_not_a_number_is_unpriced(cost: Any) -> None:
    summary = _summary([_call(estimated_cost=cost), _call(estimated_cost=0.1)], [])
    assert (summary["priced_results"], summary["unpriced_results"]) == (1, 1)
    assert summary["total"] == pytest.approx(0.1)
    assert summary["incomplete"] is True
    _invariants(summary, calls=2, discarded=0)


def test_an_integer_cost_is_a_price() -> None:
    summary = _summary([_call(estimated_cost=2), _call(estimated_cost=0)], [])
    assert (summary["priced_results"], summary["unpriced_results"]) == (2, 0)
    assert summary["total"] == 2


def test_a_process_failed_event_with_usage_is_a_model_call() -> None:
    failed = {
        "kind": "process_failed",
        "metadata": {
            "code": "OUTPUT_VALIDATION_FAILED",
            "usage": dict(USAGE),
            "estimated_cost": 0.3,
        },
    }
    summary = _summary([failed, _call(estimated_cost=0.1)], [])
    assert summary["priced_results"] == 2
    assert summary["total"] == pytest.approx(0.4)


# -- criterion 3: nothing priced is None; a priced zero is a total of zero -------


def test_the_total_is_none_when_nothing_was_priced() -> None:
    assert _summary([], [])["total"] is None
    summary = _summary([_call()], [{"discarded_calls": {"calls": 2, "unfinished": 0, "usage": {}}}])
    assert summary["total"] is None
    assert summary["incomplete"] is True
    _invariants(summary, calls=1, discarded=2)


def test_a_single_priced_zero_makes_a_total_of_zero() -> None:
    summary = _summary([_call(estimated_cost=0.0)], [])
    assert summary["total"] is not None
    assert summary["total"] == 0.0
    assert summary["incomplete"] is False


# -- criterion 4: the execution entries' discarded calls -------------------------


def test_the_discarded_calls_of_each_execution_entry_are_counted() -> None:
    executions = [
        {
            "started_at": "t1",
            "discarded_calls": {
                "calls": 4,
                "unfinished": 1,
                "usage": {},
                "priced": 2,
                "estimated_cost": 0.5,
                "unpriced": 1,
            },
        },
        {"started_at": "t2", "discarded_calls": {"calls": 3, "unfinished": 0, "usage": {}}},
        {"started_at": "t3"},
    ]
    summary = _summary([], executions)
    assert summary["discarded_priced"] == 2
    assert summary["discarded_unpriced"] == 1
    assert summary["discarded_unknown"] == 1 + 3
    assert summary["total"] == pytest.approx(0.5)
    assert (summary["priced_results"], summary["unpriced_results"]) == (0, 0)
    assert summary["incomplete"] is True
    _invariants(summary, calls=0, discarded=7)


def test_the_discarded_cost_adds_to_the_events_cost() -> None:
    executions = [
        {
            "discarded_calls": {
                "calls": 2,
                "unfinished": 0,
                "usage": {},
                "priced": 2,
                "estimated_cost": 0.5,
                "unpriced": 0,
            }
        }
    ]
    summary = _summary([_call(estimated_cost=0.25)], executions)
    assert summary["total"] == pytest.approx(0.75)
    assert summary["discarded_priced"] == 2
    assert summary["incomplete"] is False
    _invariants(summary, calls=1, discarded=2)


# -- criterion 5: a malformed discarded_calls entry ------------------------------

WELL = {"calls": 4, "unfinished": 0, "usage": {}}


@pytest.mark.parametrize(
    "discarded",
    [
        {**WELL, "priced": 1},
        {**WELL, "estimated_cost": 0.5},
        {**WELL, "priced": 1, "unpriced": 1},
        {**WELL, "priced": 1, "estimated_cost": 0.5},
        {**WELL, "unpriced": 1, "estimated_cost": 0.5},
        {**WELL, "priced": True, "unpriced": 1, "estimated_cost": 0.5},
        {**WELL, "priced": 1, "unpriced": False, "estimated_cost": 0.5},
        {**WELL, "priced": "1", "unpriced": 1, "estimated_cost": 0.5},
        {**WELL, "priced": 1.0, "unpriced": 1, "estimated_cost": 0.5},
        {**WELL, "priced": -1, "unpriced": 1, "estimated_cost": 0.5},
        {**WELL, "priced": 1, "unpriced": -1, "estimated_cost": 0.5},
        {**WELL, "priced": 1, "unpriced": 1, "estimated_cost": "0.5"},
        {**WELL, "priced": 1, "unpriced": 1, "estimated_cost": None},
        {**WELL, "priced": 1, "unpriced": 1, "estimated_cost": True},
        {**WELL, "priced": 3, "unpriced": 2, "estimated_cost": 0.5},
    ],
    ids=[
        "only-priced",
        "only-estimated-cost",
        "no-estimated-cost",
        "no-unpriced",
        "no-priced",
        "priced-a-bool",
        "unpriced-a-bool",
        "priced-a-string",
        "priced-a-float",
        "priced-negative",
        "unpriced-negative",
        "cost-a-string",
        "cost-none",
        "cost-a-bool",
        "priced-plus-unpriced-above-calls",
    ],
)
def test_a_malformed_entry_counts_all_its_calls_as_unknown(discarded: dict[str, Any]) -> None:
    summary = _summary([_call(estimated_cost=0.1)], [{"discarded_calls": discarded}])
    assert summary["discarded_priced"] == 0
    assert summary["discarded_unpriced"] == 0
    assert summary["discarded_unknown"] == 4
    assert summary["total"] == pytest.approx(0.1)
    assert summary["incomplete"] is True
    _invariants(summary, calls=1, discarded=4)


def test_a_malformed_entry_alone_adds_nothing_to_the_total() -> None:
    discarded = {**WELL, "priced": True, "unpriced": 1, "estimated_cost": 0.5}
    summary = _summary([], [{"discarded_calls": discarded}])
    assert summary["total"] is None
    assert summary["discarded_unknown"] == 4


@pytest.mark.parametrize(
    "calls",
    [-1, True, False, "4", 4.0, None, [4]],
    ids=["negative", "true", "false", "a-string", "a-float", "none", "a-list"],
)
def test_an_entry_whose_calls_is_not_a_count_contributes_nothing(calls: Any) -> None:
    discarded = {
        "calls": calls,
        "unfinished": 0,
        "usage": {},
        "priced": 1,
        "estimated_cost": 0.5,
        "unpriced": 1,
    }
    summary = _summary([_call(estimated_cost=0.1)], [{"discarded_calls": discarded}])
    assert summary["discarded_priced"] == 0
    assert summary["discarded_unpriced"] == 0
    assert summary["discarded_unknown"] == 0
    assert summary["total"] == pytest.approx(0.1)
    assert summary["incomplete"] is False


def test_an_entry_without_calls_contributes_nothing() -> None:
    discarded = {"unfinished": 0, "usage": {}, "priced": 1, "estimated_cost": 0.5, "unpriced": 0}
    summary = _summary([], [{"discarded_calls": discarded}])
    assert summary["total"] is None
    assert summary["discarded_priced"] + summary["discarded_unknown"] == 0
    assert summary["incomplete"] is False


def test_a_well_formed_entry_counts_the_rest_of_its_calls_as_unknown() -> None:
    discarded = {**WELL, "priced": 1, "unpriced": 1, "estimated_cost": 0.5}
    summary = _summary([], [{"discarded_calls": discarded}])
    assert (
        summary["discarded_priced"],
        summary["discarded_unpriced"],
        summary["discarded_unknown"],
    ) == (1, 1, 2)
    assert summary["total"] == pytest.approx(0.5)
    _invariants(summary, calls=0, discarded=4)


# -- criterion 6: each counted thing in exactly one count, over a mixed record ---


def test_every_counted_call_falls_in_exactly_one_count() -> None:
    events = [
        _call(estimated_cost=0.2),
        _call(estimated_cost=0.0),
        _call(),
        _call(estimated_cost="x"),
        {"kind": "process_completed", "metadata": {}},
        {"kind": "run_paused"},
    ]
    executions = [
        {"discarded_calls": {**WELL, "priced": 2, "unpriced": 1, "estimated_cost": 0.5}},
        {"discarded_calls": {"calls": 3, "unfinished": 0, "usage": {}}},
        {"discarded_calls": {**WELL, "priced": "2", "unpriced": 1, "estimated_cost": 0.5}},
        {"discarded_calls": {**WELL, "calls": -2}},
        {},
    ]
    summary = _summary(events, executions)
    assert (summary["priced_results"], summary["unpriced_results"]) == (2, 2)
    assert (
        summary["discarded_priced"],
        summary["discarded_unpriced"],
        summary["discarded_unknown"],
    ) == (2, 1, 1 + 3 + 4)
    assert summary["total"] == pytest.approx(0.7)
    _invariants(summary, calls=4, discarded=4 + 3 + 4)


# -- runs through GenesisService ------------------------------------------------

KEY_ENV = "GENESIS_RUN_COST_SUMMARY_TEST_API_KEY"
PRICES = {"price_per_1k_input": 1.0, "price_per_1k_output": 2.0}
STUDY_ID = "cost-summary-study"
RUN = "cost-summary-run"
BASE_URL = "https://example.test/v1"
MODEL = "cost-model-v1"
# The output schema is ``type: string``: a JSON string passes it, an object fails it.
GOOD = json.dumps("a fine reply")
BAD = json.dumps({"not": "a string"})
U1 = {"prompt_tokens": 100, "completion_tokens": 37, "total_tokens": 200}
U2 = {"prompt_tokens": 120, "completion_tokens": 40}
U3 = {"prompt_tokens": 50, "completion_tokens": 10}


class _Response:
    status = 200

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self, amt: int | None = None) -> bytes:
        return self._body if amt is None else self._body[:amt]

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class _Script:
    """The faked provider's answers: ``(content, usage)``; the last one repeats."""

    def __init__(self) -> None:
        self.replies: list[tuple[str, dict[str, int]]] = [(GOOD, U1)]
        self.calls = 0


def _opener(monkeypatch: pytest.MonkeyPatch) -> _Script:
    monkeypatch.setenv(KEY_ENV, "test-key")
    script = _Script()

    def fake_open(request: Any, timeout: float | None = None) -> _Response:
        content, usage = script.replies[min(script.calls, len(script.replies) - 1)]
        script.calls += 1
        completion = {
            "id": f"chatcmpl-cost-{script.calls}",
            "choices": [{"message": {"content": content}}],
            "usage": usage,
        }
        return _Response(json.dumps(completion).encode())

    monkeypatch.setattr(providers._OPENER, "open", fake_open)
    return script


def _service(
    workspace: Path, *, priced: bool = True, end: int = 1, max_attempts: int = 1
) -> GenesisService:
    """One generative process ``respond`` repeated each round to ``end``."""
    parameters = {"temperature": 0, **(PRICES if priced else {})}
    service = GenesisService(workspace)
    service.create_model_profile(
        {
            "id": "cost-model",
            "provider": "openai-compatible",
            "base_url": BASE_URL,
            "model": MODEL,
            "api_key_env": KEY_ENV,
            "parameters": parameters,
            "max_retries": 0,
        }
    )
    draft = service.create_specification(
        {
            "id": STUDY_ID,
            "title": "Cost summary study",
            "models": [
                {
                    "id": "cost-model",
                    "provider": "openai-compatible",
                    "model": MODEL,
                    "parameters": parameters,
                }
            ],
            "processes": [
                {
                    "id": "respond",
                    "openness_rationale": "Use the model to produce a response.",
                    "closure_rationale": "the response form is part of the phenomenon studied",
                    "executor": {"mode": "generative", "model_profile": "cost-model"},
                    "context_policy": "private",
                    "prompt_ref": "respond",
                    "trigger": {"type": "phase", "phase": 0, "repeat": True},
                    "outputs": [{"artifact_type": "response", "schema_ref": "answer"}],
                    "retry_policy": {"max_attempts": max_attempts},
                }
            ],
            "artifacts": [{"id": "answer", "artifact_type": "text"}],
            "protocol": {"time_model": {"type": "rounds", "end": end}},
            "prompts": {"respond": "Answer using this context: {context}"},
        }
    )
    schema_dir = workspace / ".genesis" / "specifications" / STUDY_ID / "schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    (schema_dir / "answer.yaml").write_text("type: string\n")
    revised = service.update_specification(
        STUDY_ID, {"description": "cost summary"}, draft["version"]
    )
    approved = service.approve_specification(STUDY_ID, revised["version"], "researcher")
    assert approved["status"] == "approved"
    compiled = service.compile_study(None, "builds/cost-summary", specification_id=STUDY_ID)
    service.create_run({"id": RUN, "study_id": STUDY_ID, "build": compiled["path"]})
    return service


def _executor(*, priced: bool = True, schema: bool = False) -> ProviderExecutor:
    executor = ProviderExecutor(
        providers.OpenAICompatibleProvider(
            base_url=BASE_URL, model=MODEL, api_key_env=KEY_ENV, timeout=5.0, max_retries=0
        ),
        model=MODEL,
        prompt_template="Answer using this context: {context}",
        output_schema={"type": "string"} if schema else None,
        parameters={"temperature": 0, **(PRICES if priced else {})},
    )
    assert (executor.output_schema is not None) is schema
    return executor


class _Rotate:
    """Runs each invocation through the next executor of a fixed list."""

    def __init__(self, executors: list[Any]) -> None:
        self.executors = executors
        self.calls = 0

    def execute(self, invocation: Any) -> Any:
        executor = self.executors[self.calls % len(self.executors)]
        self.calls += 1
        return executor.execute(invocation)


class _InterruptAt:
    """Raises ``KeyboardInterrupt`` on call ``at``, as a killed process would stop."""

    def __init__(self, inner: Any, at: int) -> None:
        self.inner, self.at, self.calls = inner, at, 0

    def execute(self, invocation: Any) -> Any:
        self.calls += 1
        if self.calls == self.at:
            raise KeyboardInterrupt
        return self.inner.execute(invocation)


def _price(usage: dict[str, Any]) -> float:
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))
    total = usage.get("total_tokens")
    if isinstance(total, int):
        output_tokens = max(output_tokens, total - prompt_tokens)
    return prompt_tokens / 1000 * 1.0 + output_tokens / 1000 * 2.0


def _model_calls(service: GenesisService, run_id: str = RUN) -> list[dict[str, Any]]:
    return [
        event
        for event in service.trace_run(run_id, evidence=False)
        if isinstance(event.get("metadata"), dict)
        and isinstance(event["metadata"].get("usage"), dict)
    ]


def _read(service: GenesisService, run_id: str = RUN) -> dict[str, Any]:
    summary = service.read_run(run_id)["estimated_cost_summary"]  # type: ignore[attr-defined]
    assert set(summary) == FIELDS, summary
    return dict(summary)


def _no_discards(summary: dict[str, Any]) -> None:
    assert summary["discarded_priced"] == 0
    assert summary["discarded_unpriced"] == 0
    assert summary["discarded_unknown"] == 0


def _execute_no_schema(service: GenesisService) -> None:
    service.execute_run(RUN, executor_overrides={"respond": _executor(priced=True, schema=False)})
    assert service.get_run(RUN)["status"] == "completed"


# -- criterion 7: a no-schema run is priced in full ------------------------------


def test_a_no_schema_runs_summary_totals_every_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.replies = [("free text one", U1), ("free text two", U2)]
    service = _service(tmp_path / "ws")
    try:
        _execute_no_schema(service)
        calls = _model_calls(service)
        assert len(calls) == script.calls == 2
        for event in calls:
            assert event["metadata"]["estimated_cost"] == pytest.approx(
                _price(event["metadata"]["usage"])
            )
        summary = _read(service)
        assert summary["priced_results"] == len(calls)
        assert summary["unpriced_results"] == 0
        assert summary["total"] == pytest.approx(_price(U1) + _price(U2))
        assert summary["total"] == pytest.approx(
            sum(event["metadata"]["estimated_cost"] for event in calls)
        )
        assert summary["incomplete"] is False
        _no_discards(summary)
    finally:
        service.close()


# -- criterion 8: a run mixing schema, no-schema and unpriced calls --------------


def test_a_mixed_runs_summary_counts_the_unpriced_call_and_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.replies = [(GOOD, U1), (GOOD, U2), (GOOD, U3)]
    service = _service(tmp_path / "ws", end=2)
    try:
        rotate = _Rotate(
            [
                _executor(priced=True, schema=True),
                _executor(priced=True, schema=False),
                _executor(priced=False, schema=False),
            ]
        )
        service.execute_run(RUN, executor_overrides={"respond": rotate})
        assert service.get_run(RUN)["status"] == "completed"
        calls = _model_calls(service)
        assert len(calls) == 3, calls
        priced = [e for e in calls if "estimated_cost" in e["metadata"]]
        assert len(priced) == 2
        summary = _read(service)
        assert summary["priced_results"] == 2
        assert summary["unpriced_results"] == 1
        assert summary["total"] == pytest.approx(_price(U1) + _price(U2))
        assert summary["incomplete"] is True
        _no_discards(summary)
    finally:
        service.close()


# -- criterion 9: a failed, retried attempt is paid for and counted --------------


def test_a_failed_attempts_cost_is_in_the_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    # The reply and its repair both fail the schema, so attempt 1 fails; attempt 2 passes.
    script.replies = [(BAD, U1), (BAD, U1), (GOOD, U3)]
    service = _service(tmp_path / "ws", end=0, max_attempts=2)
    try:
        service.execute_run(RUN)
        assert service.get_run(RUN)["status"] == "completed"
        calls = _model_calls(service)
        kinds = [event["kind"] for event in calls]
        assert kinds == ["process_failed", "process_completed"], calls
        failed = calls[0]["metadata"]
        assert isinstance(failed.get("estimated_cost"), float), failed
        summary = _read(service)
        assert summary["priced_results"] == 2
        assert summary["unpriced_results"] == 0
        assert summary["total"] == pytest.approx(
            failed["estimated_cost"] + calls[1]["metadata"]["estimated_cost"]
        )
        assert summary["total"] > calls[1]["metadata"]["estimated_cost"]
        assert summary["incomplete"] is False
    finally:
        service.close()


# -- criterion 10: an unpriced run has no total ---------------------------------


def test_an_unpriced_runs_summary_has_no_total_and_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.replies = [(GOOD, U1)]
    service = _service(tmp_path / "ws", priced=False)
    try:
        service.execute_run(RUN)
        assert service.get_run(RUN)["status"] == "completed"
        calls = _model_calls(service)
        assert len(calls) == 2
        assert all("estimated_cost" not in event["metadata"] for event in calls)
        summary = _read(service)
        assert summary["total"] is None
        assert summary["priced_results"] == 0
        assert summary["unpriced_results"] == len(calls)
        assert summary["incomplete"] is True
        _no_discards(summary)
    finally:
        service.close()


# -- criterion 11: a paused and resumed run counts both segments once ------------


def test_a_paused_then_resumed_runs_summary_counts_both_segments_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    # Round 0 passes; round 1's reply and repair fail, so its last attempt pauses the run.
    script.replies = [(GOOD, U1), (BAD, U2), (BAD, U2)]
    service = _service(tmp_path / "ws", end=1)
    try:
        try:
            service.execute_run(RUN)
        except Exception:  # noqa: BLE001 - the status is what is checked
            pass
        run = service.get_run(RUN)
        assert run["status"] == "paused", run
        first = _model_calls(service)
        assert [event["kind"] for event in first] == ["process_completed", "process_failed"]
        paused = _read(service)
        assert paused["priced_results"] == len(first) == 2
        assert paused["unpriced_results"] == 0
        assert paused["total"] == pytest.approx(
            sum(event["metadata"]["estimated_cost"] for event in first)
        )
        _no_discards(paused)

        script.replies = [(GOOD, U3)]
        script.calls = 0
        service.resume_run(RUN)
        run = service.get_run(RUN)
        assert run["status"] == "completed", run
        assert len(run.get("executions") or []) == 2
        both = _model_calls(service)
        assert len(both) == 3
        assert len({event["event_id"] for event in both}) == 3
        summary = _read(service)
        assert summary["priced_results"] == 3
        assert summary["unpriced_results"] == 0
        assert summary["total"] == pytest.approx(
            sum(event["metadata"]["estimated_cost"] for event in both)
        )
        assert summary["incomplete"] is False
        _no_discards(summary)
    finally:
        service.close()


def test_a_resumed_runs_discarded_calls_are_summed_over_its_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each segment's ``discarded_calls`` adds to the counts, read from the record."""
    from genesis.service import run_estimated_cost_summary

    script = _opener(monkeypatch)
    script.replies = [(GOOD, U1), (BAD, U2), (BAD, U2)]
    service = _service(tmp_path / "ws", end=1)
    try:
        try:
            service.execute_run(RUN)
        except Exception:  # noqa: BLE001 - the status is what is checked
            pass
        script.replies = [(GOOD, U3)]
        service.resume_run(RUN)
        run = service.get_run(RUN)
        executions = [
            {
                **entry,
                "discarded_calls": {
                    "calls": 2,
                    "unfinished": 0,
                    "usage": {},
                    "priced": 1,
                    "estimated_cost": 0.5,
                    "unpriced": 1,
                },
            }
            for entry in run["executions"]
        ]
        events = service.trace_run(RUN, evidence=False)
        summary = dict(run_estimated_cost_summary(events, executions))
        assert summary["discarded_priced"] == 2
        assert summary["discarded_unpriced"] == 2
        assert summary["discarded_unknown"] == 0
        assert summary["priced_results"] == 3
        assert summary["total"] == pytest.approx(_read(service)["total"] + 1.0)
    finally:
        service.close()


# -- criterion 12: an interrupted run counts what it committed -------------------


def test_an_interrupted_runs_summary_counts_its_committed_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _opener(monkeypatch)
    script.replies = [("free text one", U1)]
    service = _service(tmp_path / "ws", end=2)
    try:
        stop = _InterruptAt(_executor(priced=True, schema=False), at=2)
        with pytest.raises(KeyboardInterrupt):
            service.execute_run(RUN, executor_overrides={"respond": stop})
        run = service.get_run(RUN)
        assert run["status"] == "running", run
        assert all("discarded_calls" not in entry for entry in run.get("executions") or [])
        calls = _model_calls(service)
        assert len(calls) == 1
        summary = _read(service)
        assert summary["priced_results"] == 1
        assert summary["unpriced_results"] == 0
        assert summary["total"] == pytest.approx(_price(U1))
        assert summary["incomplete"] is False
        _no_discards(summary)
    finally:
        service.close()


# -- criterion 13: the API and the CLI return the record plus the summary --------


def test_the_api_and_status_return_the_record_plus_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app
    from genesis.cli import main

    script = _opener(monkeypatch)
    script.replies = [("free text one", U1), ("free text two", U2)]
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        _execute_no_schema(service)
        stored = service.persistence.get_run(RUN)
        summary = _read(service)
        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        got = client.get(f"/runs/{RUN}")
        assert got.status_code == 200, got.text
        body = got.json()
        assert body == {**stored, "estimated_cost_summary": summary}
    finally:
        service.close()

    capsys.readouterr()
    main(["status", str(workspace), "--run-id", RUN])
    printed = json.loads(capsys.readouterr().out)
    assert printed == {**stored, "estimated_cost_summary": summary}

    service = GenesisService(workspace)
    try:
        assert service.persistence.get_run(RUN) == stored
        assert "estimated_cost_summary" not in service.persistence.get_run(RUN)
        assert "estimated_cost_summary" not in service.get_run(RUN)
        assert service.get_run(RUN) == stored
    finally:
        service.close()


def test_a_missing_run_is_refused_by_the_api_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app
    from genesis.cli import main

    workspace = tmp_path / "ws"
    service = GenesisService(workspace)
    try:
        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        missing = client.get("/runs/no-such-run")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "NOT_FOUND"
    finally:
        service.close()
    capsys.readouterr()
    with pytest.raises(SystemExit) as exited:
        main(["status", str(workspace), "--run-id", "no-such-run"])
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("NOT_FOUND") and "Traceback" not in err


# -- criterion 14: a run with no model call -------------------------------------

EMPTY = {
    "total": None,
    "priced_results": 0,
    "unpriced_results": 0,
    "discarded_priced": 0,
    "discarded_unpriced": 0,
    "discarded_unknown": 0,
    "incomplete": False,
}


def test_a_created_runs_summary_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from genesis.cli import main

    _opener(monkeypatch)
    workspace = tmp_path / "ws"
    service = _service(workspace)
    try:
        assert service.get_run(RUN)["status"] == "created"
        assert _read(service) == EMPTY
    finally:
        service.close()
    capsys.readouterr()
    main(["status", str(workspace), "--run-id", RUN])
    assert json.loads(capsys.readouterr().out)["estimated_cost_summary"] == EMPTY


def test_a_deterministic_runs_summary_is_empty(tmp_path: Path) -> None:
    from tests.test_dataset_export import STUDY

    service = GenesisService(tmp_path)
    try:
        draft = service.create_specification(STUDY)
        service.approve_specification("tables", draft["version"], "researcher")
        build = service.compile_study(None, "builds/tables", specification_id="tables")["path"]
        service.create_run({"id": "done", "study_id": "tables", "build": build})
        service.execute_run("done", executor_overrides={"tick": lambda _invocation: {}})
        assert service.get_run("done")["status"] == "completed"
        assert list(service.trace_run("done", evidence=False))
        assert _read(service, "done") == EMPTY
    finally:
        service.close()


# -- criterion 15: the documentation names the summary ---------------------------

ROOT = Path(__file__).resolve().parents[1]


def test_the_readme_endpoints_table_names_the_summary_and_its_fields() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start = readme.index("## 8. Useful endpoints")
    section = readme[start : readme.index("\n---", start)]
    rows = [line for line in section.splitlines() if "genesis status --run-id" in line]
    assert len(rows) == 1, section
    row = rows[0]
    assert "`GET /runs/{id}`" in row
    assert "estimated_cost_summary" in row
    for field in FIELDS:
        assert field in row, field


def test_the_concurrency_specification_says_the_summary_reads_discarded_calls() -> None:
    spec = ROOT / "docs" / "plans" / "2026-09-11-concurrent-model-calls-specification.md"
    text = read_private(spec)
    start = text.index("- Discarded calls:")
    end = text.find("\n- ", start + 1)
    item = text[start : end if end != -1 else len(text)]
    assert "estimated_cost_summary" in item, item
    assert "unknown" in item, item
