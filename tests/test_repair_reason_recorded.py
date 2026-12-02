"""A repaired invocation records why each refused reply was refused (#133).

Check B of the 2026-11-29 Gemini check: a repaired invocation recorded two
``provider_attempts`` and nothing saying why the first reply was refused. Each
refused attempt now carries ``validation_errors``, composed from the schema,
the keyword and a masked location, and never from the reply's text, so the
cause of a repair survives a retention purge without keeping reply text in the
immutable event ledger.

No test calls a provider: ``ProviderExecutor`` is driven by a scripted provider.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.persistence import PersistenceCoordinator
from genesis.providers import ProviderExecutor, ProviderRequest, ProviderResponse
from genesis.runtime import (
    ContextEngine,
    ExecutorRegistry,
    ProcessInvocation,
    RunController,
    Scheduler,
    StateStore,
)
from genesis.schema_validation import PackageSchemaCatalog, validate_schema

MARKER = "REPLY_ONLY_MARKER_q7z"

BODY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["body"],
    "properties": {"body": {"type": "string", "maxLength": 12}},
}

ATTEMPT_KEYS = {"request_id", "prompt_hash", "usage", "raw_response", "parsed_response"}


class ScriptedProvider:
    """Replies with the scripted values in turn and remembers every request."""

    provider = "scripted"

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.requests: list[ProviderRequest] = []

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        index = min(len(self.requests), len(self._responses) - 1)
        self.requests.append(request)
        value = self._responses[index]
        return ProviderResponse(
            json.dumps(value),
            self.provider,
            request.model,
            f"req-{len(self.requests)}",
            parsed=value,
            usage={"prompt_tokens": 10 * len(self.requests), "completion_tokens": 3},
        )


def _executor(
    provider: ScriptedProvider, schema: dict[str, Any], *, catalog: bool, max_repairs: int = 1
) -> ProviderExecutor:
    validator = None
    if catalog:
        bound = PackageSchemaCatalog({"out": schema})

        def validator(value: Any) -> list[Any]:
            return bound.validate("out", value)

    return ProviderExecutor(
        provider,
        model="m",
        prompt_template="[user]\n{context}",
        output_schema=schema,
        output_schema_validator=validator,
        max_repairs=max_repairs,
    )


def _invocation() -> ProcessInvocation:
    return ProcessInvocation("i1", "r1", "p1", context={"topic": "weather"})


def _base_messages(schema: dict[str, Any], value: Any, *, catalog: bool) -> list[str]:
    """The messages the base writes into the repair prompt, built the base's way."""
    if catalog:
        return [
            f"{diagnostic.instance_pointer or 'root'}: {diagnostic.message}"
            for diagnostic in PackageSchemaCatalog({"out": schema}).validate("out", value)
        ]
    return validate_schema(schema, value)


def _base_repair_prompt(prompt: str, schema: dict[str, Any], value: Any, *, catalog: bool) -> str:
    return (
        prompt
        + "\n\nValidation errors in your previous response: "
        + "; ".join(_base_messages(schema, value, catalog=catalog))
        + "\nRespond again with a corrected JSON object."
    )


BOTH_PATHS = pytest.mark.parametrize("catalog", [True, False], ids=["catalog", "standalone"])

# Replies that fail their schema with the marker in the value or in a key.
MARKER_CASES: dict[str, tuple[dict[str, Any], Any, Any]] = {
    "too-long": (BODY_SCHEMA, {"body": f"{MARKER} far too long"}, {"body": "short"}),
    "enum": (
        {
            "type": "object",
            "required": ["kind"],
            "properties": {"kind": {"enum": ["news", "opinion"]}},
        },
        {"kind": MARKER},
        {"kind": "news"},
    ),
    "type": (
        {
            "type": "object",
            "required": ["count"],
            "properties": {"count": {"type": "integer"}},
        },
        {"count": MARKER},
        {"count": 3},
    ),
    "undeclared-key": (
        {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "additionalProperties": False,
        },
        {"title": "ok", MARKER: MARKER},
        {"title": "ok"},
    ),
}

PATTERN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "patternProperties": {".*": {"type": "integer"}},
}
NESTED_ADDITIONAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"a": {"type": "object", "additionalProperties": {"type": "integer"}}},
}
# Schemas that accept reply-chosen keys: the failing value sits under the marker.
KEY_CASES: dict[str, tuple[dict[str, Any], Any, Any, str]] = {
    "patternProperties": (PATTERN_SCHEMA, {MARKER: "bad"}, {"n": 1}, "/*"),
    "additionalProperties": (
        NESTED_ADDITIONAL_SCHEMA,
        {"a": {MARKER: "bad"}},
        {"a": {"n": 1}},
        "/a/*",
    ),
}


def _entries(result: Any) -> list[str]:
    return [
        str(entry)
        for attempt in result.metadata["provider_attempts"]
        for entry in attempt.get("validation_errors", [])
    ]


# --- 1, 2: a repaired invocation records why ---------------------------------


@BOTH_PATHS
def test_a_repaired_invocation_records_why_its_first_reply_was_refused(catalog: bool) -> None:
    provider = ScriptedProvider([{"body": "this body is far too long"}, {"body": "short"}])
    result = _executor(provider, BODY_SCHEMA, catalog=catalog).execute(_invocation())

    assert result.status == "succeeded"
    assert result.metadata["repair_count"] == 1
    first, second = result.metadata["provider_attempts"]
    errors = first["validation_errors"]
    # ProcessResult freezes metadata sequences to tuples; the record is a list
    # before that freeze, as the event and artifact forms are.
    assert isinstance(errors, list | tuple) and errors
    assert all(isinstance(entry, str) for entry in errors)
    # It names the failing location and keyword.
    assert any("/body" in entry and "maxLength" in entry for entry in errors), errors
    assert "validation_errors" not in second


@BOTH_PATHS
def test_an_exhausted_invocation_records_each_attempts_own_messages(catalog: bool) -> None:
    replies = [{"body": "this body is far too long"}, {"body": 42}]
    provider = ScriptedProvider(replies)
    result = _executor(provider, BODY_SCHEMA, catalog=catalog, max_repairs=1).execute(_invocation())

    assert result.status == "failed"
    assert result.metadata["code"] == "OUTPUT_VALIDATION_FAILED"
    # The top-level list is as today: the last reply's messages, the base's way.
    assert list(result.metadata["validation_errors"]) == _base_messages(
        BODY_SCHEMA, replies[-1], catalog=catalog
    )
    first, second = result.metadata["provider_attempts"]
    assert first["validation_errors"] and second["validation_errors"]
    assert any("maxLength" in entry for entry in first["validation_errors"])
    assert not any("type" in entry for entry in first["validation_errors"])
    assert any("type" in entry for entry in second["validation_errors"])
    assert not any("maxLength" in entry for entry in second["validation_errors"])
    assert all(
        "/body" in entry for entry in first["validation_errors"] + second["validation_errors"]
    )


# --- 3, 4, 5: never the reply text --------------------------------------------


@BOTH_PATHS
@pytest.mark.parametrize("case", sorted(MARKER_CASES))
def test_the_marker_never_reaches_a_recorded_message(case: str, catalog: bool) -> None:
    schema, bad, good = MARKER_CASES[case]
    provider = ScriptedProvider([bad, good])
    result = _executor(provider, schema, catalog=catalog).execute(_invocation())

    assert result.status == "succeeded"
    first = result.metadata["provider_attempts"][0]
    assert first["validation_errors"], "the refused attempt records its messages"
    for entry in _entries(result):
        assert MARKER not in entry, entry


@BOTH_PATHS
@pytest.mark.parametrize("case", sorted(KEY_CASES))
def test_a_reply_chosen_key_is_masked_in_the_location(case: str, catalog: bool) -> None:
    schema, bad, good, location = KEY_CASES[case]
    provider = ScriptedProvider([bad, good])
    result = _executor(provider, schema, catalog=catalog).execute(_invocation())

    assert result.status == "succeeded"
    errors = result.metadata["provider_attempts"][0]["validation_errors"]
    assert errors
    assert any(
        entry.startswith(location + ":") or entry.startswith(location + " ") for entry in errors
    ), errors
    for entry in _entries(result):
        assert MARKER not in entry, entry


@BOTH_PATHS
@pytest.mark.parametrize(
    "case",
    [f"marker-{name}" for name in sorted(MARKER_CASES)]
    + [f"key-{name}" for name in sorted(KEY_CASES)],
)
def test_the_repair_prompt_is_the_one_the_base_builds(case: str, catalog: bool) -> None:
    kind, name = case.split("-", 1)
    if kind == "marker":
        schema, bad, good = MARKER_CASES[name]
    else:
        schema, bad, good, _ = KEY_CASES[name]
    provider = ScriptedProvider([bad, good])
    _executor(provider, schema, catalog=catalog).execute(_invocation())

    first, repair = provider.requests
    assert repair.prompt == _base_repair_prompt(first.prompt, schema, bad, catalog=catalog)
    assert repair.system == first.system


# --- 6: the reason reaches the event and the artifact, and survives a purge -----


def _run_repaired(workspace: Path, trace_policy: dict[str, Any], *, purge: bool) -> tuple:
    schema, bad, good = MARKER_CASES["too-long"]
    executor = _executor(ScriptedProvider([bad, good]), schema, catalog=False)
    processes = [
        {
            "id": "generate",
            "executor": {"mode": "generative"},
            "context_policy": "public",
            "trace_policy": trace_policy,
        }
    ]
    persistence = PersistenceCoordinator(workspace / "genesis.db", workspace / "objects")
    try:
        persistence.create_run({"id": "run-1", "build": "builds/demo"})
        controller = RunController(
            Scheduler(processes),
            ExecutorRegistry({"generate": executor}),
            ContextEngine({"public": {"allow": ["counter"]}}),
            persistence=persistence,
            state_store=StateStore({"counter": int}, {"counter": 0}),
        )
        controller.run("run-1", phase_limit=5)
        if purge:
            assert persistence.retention_purge("run-1") >= 1
        events = persistence.list_events("run-1")
        artifacts = persistence.list_artifacts("run-1")
    finally:
        persistence.close()
    return events, artifacts


def _assert_reason_recorded_without_marker(events: list[dict], artifacts: list[dict]) -> None:
    [completed] = [event for event in events if event["kind"] == "process_completed"]
    event_attempts = completed["metadata"]["provider_attempts"]
    assert len(event_attempts) == 2
    assert event_attempts[0]["validation_errors"]
    assert any("maxLength" in entry for entry in event_attempts[0]["validation_errors"])
    assert "validation_errors" not in event_attempts[1]

    [artifact] = artifacts
    payload = artifact["payload"]
    if not isinstance(payload, dict):
        payload = json.loads(payload)
    artifact_attempts = payload["provider_attempts"]
    assert artifact_attempts[0]["validation_errors"] == event_attempts[0]["validation_errors"]
    assert "validation_errors" not in artifact_attempts[1]

    assert MARKER not in json.dumps(events, default=str)
    assert MARKER not in json.dumps(payload, default=str)


def test_the_reason_is_in_the_event_and_artifact_without_raw_responses(tmp_path: Path) -> None:
    events, artifacts = _run_repaired(tmp_path, {"record_raw_response": False}, purge=False)
    _assert_reason_recorded_without_marker(events, artifacts)
    assert all(
        MARKER.encode() not in path.read_bytes() for path in (tmp_path / "objects").glob("??/*")
    )


def test_the_reason_survives_a_retention_purge(tmp_path: Path) -> None:
    events, artifacts = _run_repaired(tmp_path, {"record_raw_response": True}, purge=True)
    _assert_reason_recorded_without_marker(events, artifacts)


# --- 7, 8: nothing else changes -----------------------------------------------


@BOTH_PATHS
def test_hashes_usage_and_outcome_are_as_the_base_computes_them(catalog: bool) -> None:
    schema = BODY_SCHEMA
    bad, good = {"body": f"{MARKER} far too long"}, {"body": "short"}
    provider = ScriptedProvider([bad, good])
    result = _executor(provider, schema, catalog=catalog).execute(_invocation())

    first, repair = provider.requests
    attempts = result.metadata["provider_attempts"]
    assert [attempt["prompt_hash"] for attempt in attempts] == [
        first.content_digest(),
        ProviderRequest(
            model="m",
            prompt=_base_repair_prompt(first.prompt, schema, bad, catalog=catalog),
            system=first.system,
            parameters={},
        ).content_digest(),
    ]
    assert result.metadata["prompt_hash"] == repair.content_digest()
    assert [attempt["usage"] for attempt in attempts] == [
        {"prompt_tokens": 10, "completion_tokens": 3},
        {"prompt_tokens": 20, "completion_tokens": 3},
    ]
    assert result.metadata["usage"] == {"prompt_tokens": 30, "completion_tokens": 6}
    assert result.metadata["final_usage"] == {"prompt_tokens": 20, "completion_tokens": 3}
    assert result.metadata["repair_count"] == 1
    assert result.metadata["schema_valid"] is True
    assert result.status == "succeeded"
    assert result.outputs == {"response": good}
    assert "validation_errors" not in result.metadata
    assert "code" not in result.metadata


@BOTH_PATHS
def test_a_first_reply_that_validates_records_attempts_as_today(catalog: bool) -> None:
    provider = ScriptedProvider([{"body": "short"}])
    result = _executor(provider, BODY_SCHEMA, catalog=catalog).execute(_invocation())

    assert result.status == "succeeded"
    assert result.metadata["repair_count"] == 0
    [attempt] = result.metadata["provider_attempts"]
    assert set(attempt) == ATTEMPT_KEYS
    assert "validation_errors" not in result.metadata


def test_an_invocation_without_an_output_schema_records_attempts_as_today() -> None:
    provider = ScriptedProvider([{"body": "anything at all, of any length"}])
    executor = ProviderExecutor(provider, model="m", prompt_template="[user]\n{context}")
    result = executor.execute(_invocation())

    assert result.status == "succeeded"
    [attempt] = result.metadata["provider_attempts"]
    assert set(attempt) == ATTEMPT_KEYS
    assert "repair_count" not in result.metadata
    assert "validation_errors" not in result.metadata


# --- 9: replay, and records written before this change --------------------------


class _RepairingProvider:
    """Each process's first reply is refused; its repair is accepted."""

    provider = "openai-compatible"
    calls: list[str] = []

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        type(self).calls.append(request.prompt)
        repaired = "Validation errors in your previous response" in request.prompt
        value = {"text": f"gen-{len(type(self).calls)}"} if repaired else {"text": 7}
        return ProviderResponse(
            json.dumps(value),
            self.provider,
            request.model,
            f"req-{len(type(self).calls)}",
            parsed=value,
        )


class _RaisingProvider:
    provider = "openai-compatible"

    def __init__(self, **_kwargs: Any) -> None:
        raise AssertionError("provider must not be constructed during a full replay")

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        raise AssertionError("never called")


REPLAY_PAYLOAD: dict[str, Any] = {
    "id": "repair-replay-study",
    "title": "repair replay study",
    "models": [{"id": "mp", "provider": "openai-compatible", "model": "m1", "parameters": {}}],
    "processes": [
        {
            "id": "compose",
            "openness_rationale": "content form is the phenomenon",
            "closure_rationale": "a fixed corpus would remove the variation",
            "executor": {"mode": "generative", "model_profile": "mp"},
            "context_policy": "public",
            "prompt_ref": "compose",
            "outputs": [{"artifact_type": "text", "schema_ref": "compose-out"}],
        },
        {"id": "finalize", "executor": {}, "context_policy": "public"},
    ],
    "theory": {"theory_family": "exploratory"},
    "domain": {"artifacts": [{"id": "compose-out", "artifact_type": "text"}]},
    "protocol": {"time_model": {"type": "rounds", "end": 1}},
    "outcomes": [],
    "prompts": {"compose": "Compose content from {context}"},
}


def _compose_outputs(artifacts: list[dict]) -> dict:
    for artifact in artifacts:
        payload = artifact["payload"]
        if isinstance(payload, dict) and payload.get("process_id") == "compose":
            return payload["outputs"]
    raise AssertionError("no artifact for compose")


def test_a_run_with_a_repaired_invocation_replays_in_full_without_a_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from genesis.replay import ReplayMode
    from genesis.service import GenesisService

    _RepairingProvider.calls = []
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _RepairingProvider)
    service = GenesisService(tmp_path / "workspace")
    try:
        service.create_model_profile(
            {
                "id": "mp",
                "provider": "openai-compatible",
                "base_url": "https://example.test/v1",
                "model": "m1",
                "api_key_env": "GENESIS_FAKE_KEY",
            }
        )
        draft = service.create_specification(REPLAY_PAYLOAD)
        schema_dir = (
            tmp_path
            / "workspace"
            / ".genesis"
            / "specifications"
            / "repair-replay-study"
            / "schemas"
        )
        schema_dir.mkdir(parents=True, exist_ok=True)
        (schema_dir / "compose-out.yaml").write_text(
            "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
        )
        revised = service.update_specification(
            "repair-replay-study", {"description": "with schemas"}, draft["version"]
        )
        service.approve_specification("repair-replay-study", revised["version"], "researcher")
        compiled = service.compile_study(
            None, "builds/repair-replay-study", specification_id="repair-replay-study"
        )
        service.create_run(
            {"id": "source-1", "study_id": "repair-replay-study", "build": compiled["path"]}
        )
        assert service.execute_run("source-1")["status"] == "completed"

        # The source holds a repaired invocation whose refused attempt says why.
        [source_event] = [
            event
            for event in service.trace_run("source-1")
            if event.get("kind") == "process_completed" and event.get("process_id") == "compose"
        ]
        source_metadata = source_event["metadata"]
        assert source_metadata["repair_count"] == 1
        assert source_metadata["provider_attempts"][0]["validation_errors"]

        source_outputs = _compose_outputs(service.artifacts_for_run("source-1"))
        monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _RaisingProvider)
        replay = service.replay_run("source-1", mode=ReplayMode.FULL)
        assert _compose_outputs(replay["artifacts"]) == source_outputs
        recorded = {
            event["process_id"]: event.get("metadata", {}).get("recorded")
            for event in service.trace_run(replay["run_id"])
            if event.get("kind") == "process_completed"
        }
        assert recorded["compose"] is True
    finally:
        service.close()


def test_an_attempt_recorded_before_this_change_reads_exports_and_purges(tmp_path: Path) -> None:
    from genesis.service import GenesisService

    legacy_attempts = [
        {
            "request_id": "req-1",
            "prompt_hash": "a" * 64,
            "usage": {"prompt_tokens": 1},
            "raw_response": "first body",
            "parsed_response": {"text": 7},
        },
        {
            "request_id": "req-2",
            "prompt_hash": "b" * 64,
            "usage": {"prompt_tokens": 2},
            "raw_response": "second body",
            "parsed_response": {"text": "ok"},
        },
    ]
    payload = {
        "process_id": "compose",
        "outputs": {"response": {"text": "ok"}},
        "raw_response": "second body",
        "parsed_response": {"text": "ok"},
        "repair_count": 1,
        "provider_attempts": legacy_attempts,
    }
    store = PersistenceCoordinator(tmp_path / "db.sqlite", tmp_path / "objects")
    try:
        store.create_run({"id": "r", "study_id": "s"})
        store.commit_process_result(
            {
                "event_id": "e1",
                "run_id": "r",
                "kind": "process_completed",
                "state_version": 1,
                "metadata": {"provider_attempts": legacy_attempts, "repair_count": 1},
            },
            {"run_id": "r", "state_version": 1, "payload": b"{}"},
            [{"artifact_id": "a", "run_id": "r", "payload": json.dumps(payload).encode()}],
        )
        [row] = list(store.iter_artifacts("r"))
        read = json.loads(row["payload"])
        assert [set(attempt) for attempt in read["provider_attempts"]] == [
            set(attempt) for attempt in legacy_attempts
        ]

        exported = GenesisService._redact_raw_responses([{"artifact_id": "a", "payload": read}])
        assert [
            attempt["request_id"] for attempt in exported[0]["payload"]["provider_attempts"]
        ] == [
            "req-1",
            "req-2",
        ]

        assert store.retention_purge("r") == 1
        [row] = list(store.iter_artifacts("r"))
        purged = json.loads(row["payload"])
        assert all("validation_errors" not in attempt for attempt in purged["provider_attempts"])
        assert [attempt["usage"] for attempt in purged["provider_attempts"]] == [
            {"prompt_tokens": 1},
            {"prompt_tokens": 2},
        ]
        assert store.list_events("r")
    finally:
        store.close()
