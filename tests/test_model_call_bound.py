"""The protocol plan says how many model calls it could make, before any are paid for.

``plan_only`` reported how many runs a protocol would create and nothing about
what each would spend. It now reports an upper bound on model calls per model
profile -- actors x rounds the process can fire in x attempts x the calls an
attempt may send (1 + ``max_repairs`` when its output has a schema) -- per run
and for the whole protocol, counting each world from its own population, and names any
process whose actors cannot be counted before the run (a fan-out over what the run
itself produces). Beside it, ``expected_per_run`` and ``expected_total`` count
the calls when every attempt succeeds first time (actors x rounds), and a note
says which pair is the worst case. Provider-level retries of a failed HTTP
request are not counted by either.

The run-time cases below replace the adapter with a counting fake provider, so
every request a run sends is counted against the same plan -- a schema repair, a
retried attempt, a fanned-out actor and a concurrent batch included.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from genesis.providers import ProviderRequest, ProviderResponse
from genesis.service import GenesisService
from tests.test_release_qualification import _workspace_for

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
}


class CountingProvider:
    """A provider that counts every call by the model it was constructed with.

    The service constructs one provider per generative process with the
    profile's ``model`` as a keyword, so a distinct model string makes a distinct
    counter. A rule set by the test decides whether a response satisfies the
    output schema; invalid output drives the executor's repair loop.
    """

    provider = "openai-compatible"
    counts: dict[str, int] = {}
    rules: dict[str, Callable[[ProviderRequest], bool]] = {}
    valid_outputs: dict[str, Any] = {}
    _lock = threading.Lock()

    def __init__(self, **kwargs: Any) -> None:
        self.model = str(kwargs["model"])
        self._valid = type(self).rules.get(self.model, lambda _request: True)

    @classmethod
    def reset(
        cls,
        rules: Mapping[str, Callable[[ProviderRequest], bool]] | None = None,
        *,
        valid: Mapping[str, Any] | None = None,
    ) -> None:
        with cls._lock:
            cls.counts = {}
            cls.rules = dict(rules or {})
            cls.valid_outputs = dict(valid or {})

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        # A run with max_concurrency above 1 calls this from several threads.
        with type(self)._lock:
            type(self).counts[self.model] = type(self).counts.get(self.model, 0) + 1
        value = (
            type(self).valid_outputs.get(self.model, {"answer": 42})
            if self._valid(request)
            else {"answer": "not an integer"}
        )
        return ProviderResponse(
            json.dumps(value), self.provider, request.model, "req-count", parsed=value
        )


def _working_repair(request: ProviderRequest) -> bool:
    """The first call of every turn breaks the schema; the repair call is valid."""
    return "Validation errors in your previous response" in request.prompt


def _counting_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profiles: Mapping[str, str]
) -> GenesisService:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", CountingProvider)
    CountingProvider.reset()
    service = GenesisService(tmp_path / "workspace")
    for profile_id, model in profiles.items():
        service.create_model_profile(
            {
                "id": profile_id,
                "provider": "openai-compatible",
                "base_url": "https://example.test/v1",
                "model": model,
                "api_key_env": "GENESIS_COUNT_KEY",
            }
        )
    return service


def _study(
    study_id: str,
    profiles: Mapping[str, str],
    processes: list[dict[str, Any]],
    *,
    last_phase: int = 1,
) -> dict[str, Any]:
    return {
        "id": study_id,
        "title": study_id,
        "models": [
            {"id": profile_id, "provider": "openai-compatible", "model": model}
            for profile_id, model in profiles.items()
        ],
        "processes": processes,
        "theory": {"theory_family": "exploratory"},
        "domain": {"artifacts": [{"id": "answer", "artifact_type": "answer"}]},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": last_phase}},
        "outcomes": [],
        "prompts": {"compose": "Compose for {actor_ids} at phase {phase}."},
        "schemas": {"answer-schema": ANSWER_SCHEMA},
    }


def _generative(
    process_id: str,
    profile_id: str,
    *,
    actors: list[str] | None = None,
    max_attempts: int = 1,
    failure_policy: str | None = None,
) -> dict[str, Any]:
    retry: dict[str, Any] = {"max_attempts": max_attempts}
    if failure_policy is not None:
        retry["failure_policy"] = failure_policy
    process: dict[str, Any] = {
        "id": process_id,
        "openness_rationale": "the model's answer is the phenomenon",
        "closure_rationale": "a fixed answer would remove the variation",
        "executor": {"mode": "generative", "model_profile": profile_id},
        "context_policy": "public",
        "prompt_ref": "compose",
        "outputs": [{"artifact_type": "answer", "schema_ref": "answer-schema"}],
        "trigger": {"phase": 0, "repeat": True},
        "retry_policy": retry,
    }
    if actors is not None:
        process["actors"] = actors
    return process


def _compile(service: GenesisService, study: Mapping[str, Any]) -> str:
    draft = service.create_specification(dict(study))
    service.approve_specification(str(study["id"]), draft["version"], "researcher")
    compiled = service.compile_study(
        None, f"builds/{study['id']}", specification_id=str(study["id"])
    )
    return str(compiled["path"])


def _create_run(service: GenesisService, study_id: str, run_id: str, build: str) -> None:
    service.create_run({"id": run_id, "study_id": study_id, "build": build})


def _assert_provider_calls(
    profile: str, model: str, count: int, *, expected: int, bound: int
) -> None:
    """Every assertion names the profile, its bound and the count it received."""
    assert count <= bound, (
        f"profile '{profile}' (model '{model}') sent {count} provider calls, "
        f"over its planned bound of {bound}"
    )
    assert count == expected, (
        f"profile '{profile}' (model '{model}') sent {count} provider calls, "
        f"not the {expected} the study implies (planned bound {bound})"
    )


def test_the_counting_provider_counts_every_call() -> None:
    CountingProvider.reset({"counting-model": lambda _request: True})
    provider = CountingProvider(model="counting-model")
    provider.generate(ProviderRequest(model="counting-model", prompt="one"))
    provider.generate(ProviderRequest(model="counting-model", prompt="two"))
    assert CountingProvider.counts == {"counting-model": 2}


def test_fanned_out_actors_send_one_call_each_per_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _counting_service(tmp_path, monkeypatch, {"fan-profile": "fan-model"})
    try:
        study = _study(
            "fan-study",
            {"fan-profile": "fan-model"},
            [_generative("write", "fan-profile", actors=["a", "b"])],
        )
        build = _compile(service, study)
        _create_run(service, "fan-study", "fan-run", build)
        planned = service.execute_protocol("fan-run", plan_only=True)
        bound = planned["model_calls"]["per_run"]["fan-profile"]
        # 2 actors x 2 rounds (phases 0 and 1) x 1 attempt x (1 call + 1 repair).
        assert bound == 8
        CountingProvider.reset({"fan-model": lambda _request: True})
        result = service.execute_protocol("fan-run")
        assert result["status"] == "completed"
        _assert_provider_calls(
            "fan-profile",
            "fan-model",
            CountingProvider.counts.get("fan-model", 0),
            expected=4,
            bound=bound,
        )
    finally:
        service.close()


def test_a_schema_repair_counts_against_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _counting_service(tmp_path, monkeypatch, {"repair-profile": "repair-model"})
    try:
        study = _study(
            "repair-study",
            {"repair-profile": "repair-model"},
            [_generative("write", "repair-profile", actors=["a", "b"])],
        )
        build = _compile(service, study)
        _create_run(service, "repair-study", "repair-run", build)
        planned = service.execute_protocol("repair-run", plan_only=True)
        bound = planned["model_calls"]["per_run"]["repair-profile"]
        # 2 actors x 2 rounds x 1 attempt x (1 call + 1 repair).
        assert bound == 8
        CountingProvider.reset({"repair-model": _working_repair})
        result = service.execute_protocol("repair-run")
        assert result["status"] == "completed"
        _assert_provider_calls(
            "repair-profile",
            "repair-model",
            CountingProvider.counts.get("repair-model", 0),
            expected=8,
            bound=bound,
        )
    finally:
        service.close()


def test_retried_attempts_reach_the_bound_and_no_further(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _counting_service(tmp_path, monkeypatch, {"retry-profile": "retry-model"})
    try:
        study = _study(
            "retry-study",
            {"retry-profile": "retry-model"},
            [
                _generative(
                    "write",
                    "retry-profile",
                    actors=["a", "b"],
                    max_attempts=2,
                    failure_policy="skip_with_event",
                )
            ],
        )
        build = _compile(service, study)
        _create_run(service, "retry-study", "retry-run", build)
        planned = service.execute_protocol("retry-run", plan_only=True)
        bound = planned["model_calls"]["per_run"]["retry-profile"]
        # 2 actors x 2 rounds x 2 attempts x (1 call + 1 repair) == the bound.
        assert bound == 16
        CountingProvider.reset({"retry-model": lambda _request: False})
        result = service.execute_protocol("retry-run")
        assert result["status"] == "completed"
        _assert_provider_calls(
            "retry-profile",
            "retry-model",
            CountingProvider.counts.get("retry-model", 0),
            expected=bound,
            bound=bound,
        )
    finally:
        service.close()


def test_each_profile_is_counted_against_its_own_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = {"alpha-profile": "alpha-model", "beta-profile": "beta-model"}
    service = _counting_service(tmp_path, monkeypatch, profiles)
    try:
        study = _study(
            "two-profile-study",
            profiles,
            [
                _generative("alpha", "alpha-profile", actors=["a"]),
                _generative("beta", "beta-profile", actors=["b", "c"]),
            ],
            last_phase=0,
        )
        build = _compile(service, study)
        _create_run(service, "two-profile-study", "two-profile-run", build)
        planned = service.execute_protocol("two-profile-run", plan_only=True)
        per_run = planned["model_calls"]["per_run"]
        # One round each, with one repair call allowed per attempt: alpha has 1
        # actor, beta 2.
        assert per_run == {"alpha-profile": 2, "beta-profile": 4}
        CountingProvider.reset(
            {"alpha-model": lambda _request: True, "beta-model": lambda _request: True}
        )
        result = service.execute_protocol("two-profile-run")
        assert result["status"] == "completed"
        counts = CountingProvider.counts
        _assert_provider_calls(
            "alpha-profile",
            "alpha-model",
            counts.get("alpha-model", 0),
            expected=1,
            bound=per_run["alpha-profile"],
        )
        _assert_provider_calls(
            "beta-profile",
            "beta-model",
            counts.get("beta-model", 0),
            expected=2,
            bound=per_run["beta-profile"],
        )
        # A call sent under one model was not counted under the other.
        assert set(counts) == {"alpha-model", "beta-model"}
    finally:
        service.close()


def test_a_concurrent_batch_sends_the_same_calls_as_a_serial_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _counting_service(tmp_path, monkeypatch, {"batch-profile": "batch-model"})
    rules = {"batch-model": lambda _request: True}
    try:
        study = _study(
            "batch-study",
            {"batch-profile": "batch-model"},
            [_generative("write", "batch-profile", actors=["a", "b", "c"])],
        )
        build = _compile(service, study)
        _create_run(service, "batch-study", "serial-run", build)
        _create_run(service, "batch-study", "concurrent-run", build)
        planned = service.execute_protocol("serial-run", plan_only=True)
        bound = planned["model_calls"]["per_run"]["batch-profile"]
        # 3 actors x 2 rounds x 1 attempt x (1 call + 1 repair).
        assert bound == 12

        CountingProvider.reset(rules)
        serial = service.execute_protocol("serial-run", max_concurrency=1)
        assert serial["status"] == "completed"
        serial_count = CountingProvider.counts.get("batch-model", 0)

        CountingProvider.reset(rules)
        concurrent = service.execute_protocol("concurrent-run", max_concurrency=2)
        assert concurrent["status"] == "completed"
        concurrent_count = CountingProvider.counts.get("batch-model", 0)

        decisions = service.get_run(concurrent["runs"][0])["executions"][-1]["processes"]
        assert decisions["write"]["concurrent"] is True
        _assert_provider_calls(
            "batch-profile", "batch-model", serial_count, expected=6, bound=bound
        )
        _assert_provider_calls(
            "batch-profile", "batch-model", concurrent_count, expected=6, bound=bound
        )
        assert concurrent_count == serial_count
    finally:
        service.close()


def test_the_protocol_plan_bounds_its_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", CountingProvider)
    valid = {"creator-gpt": {"text": "generated", "body": "gen", "meaning": "made"}}
    CountingProvider.reset({"creator-gpt": lambda _request: True}, valid=valid)
    service = _workspace_for(tmp_path, "platform_governance")
    try:
        planned = service.execute_protocol(
            "platform-governance-run", replications=2, plan_only=True
        )
        # Neither process repeats, so each runs once per run: formulate-strategy
        # with up to 2 attempts, generate-content with 1. Both outputs have a
        # schema, so an attempt may send one repair call besides: (2 + 1) x 2.
        # The worst case is 6; one attempt per process, both valid first time,
        # sends 2.
        model_calls = planned["model_calls"]
        note = model_calls["note"]
        assert model_calls == {
            "per_run": {"creator-model": 6},
            "total": {"creator-model": 24},
            "expected_per_run": {"creator-model": 2},
            "expected_total": {"creator-model": 8},
            "unbounded": [],
            "note": note,
        }
        bound_per_run = planned["model_calls"]["per_run"]["creator-model"]
        bound_total = planned["model_calls"]["total"]["creator-model"]
        template = service.get_run("platform-governance-run")
        build, study_id = str(template["build"]), str(template["study_id"])
        # One dispatch of the whole protocol is what `total` bounds. With valid
        # output each of its 4 runs sends one call per model process: 2 each.
        CountingProvider.reset({"creator-gpt": lambda _request: True}, valid=valid)
        protocol = service.execute_protocol("platform-governance-run", replications=2)
        assert protocol["status"] == "completed"
        assert len(protocol["runs"]) == 4
        made = CountingProvider.counts.get("creator-gpt", 0)
        assert made <= bound_total, (
            f"profile 'creator-model' (model 'creator-gpt') sent {made} provider calls "
            f"across the protocol, over its planned bound of {bound_total}"
        )
        assert made == model_calls["expected_total"]["creator-model"] == 8, (
            f"profile 'creator-model' (model 'creator-gpt') sent {made} provider calls "
            f"across the protocol, not the 8 its 4 runs imply (planned bound {bound_total})"
        )
        # The fake sees no run id, so each run's own count is read from a
        # single-cell dispatch and checked against the per-run bound.
        for condition_index, condition in enumerate(planned["conditions"]):
            for replication in range(1, planned["replications"] + 1):
                run_id = f"platform-governance-cell-{condition_index}-{replication}"
                _create_run(service, study_id, run_id, build)
                CountingProvider.reset({"creator-gpt": lambda _request: True}, valid=valid)
                result = service.execute_protocol(
                    run_id, replications=1, only_conditions=[condition]
                )
                assert result["status"] == "completed"
                _assert_provider_calls(
                    "creator-model",
                    "creator-gpt",
                    CountingProvider.counts.get("creator-gpt", 0),
                    expected=model_calls["expected_per_run"]["creator-model"],
                    bound=bound_per_run,
                )
    finally:
        service.close()


def test_the_plan_note_says_which_count_is_the_worst_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _counting_service(tmp_path, monkeypatch, {"note-profile": "note-model"})
    try:
        study = _study(
            "note-study",
            {"note-profile": "note-model"},
            [_generative("write", "note-profile", actors=["a"])],
        )
        build = _compile(service, study)
        _create_run(service, "note-study", "note-run", build)
        note = service.execute_protocol("note-run", plan_only=True)["model_calls"]["note"]
        assert isinstance(note, str) and note
        for name in ("per_run", "total", "expected_per_run", "expected_total"):
            assert name in note
        assert "worst case" in note
        assert "first time" in note
        assert "HTTP" in note
        assert "schedule" in note
    finally:
        service.close()


def test_worlds_aggregate_the_expected_count_and_propagate_unbounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _counting_service(tmp_path, monkeypatch, {"world-profile": "world-model"})
    try:
        study = _study(
            "world-study",
            {"world-profile": "world-model"},
            [
                {
                    **_generative("post", "world-profile", max_attempts=2),
                    "actors": {
                        "source": "population.rows",
                        "id_field": "id",
                        "fan_out": True,
                    },
                }
            ],
        )
        study["domain"] = {
            "states": [{"id": "population", "value_type": "object", "initial": {}}],
            "initialization": {
                "mode": "empirical",
                "data_source": "data/small.json",
                "state_field": "population",
            },
            "artifacts": [{"id": "answer", "artifact_type": "answer"}],
        }
        study["protocol"]["conditions"] = [{"id": "base"}, {"id": "alt"}]
        # A deterministic process reads the condition's id, so base and alt are
        # two studies rather than one run twice. It sends no model call.
        study["processes"].append(
            {
                "id": "arm",
                "executor": {
                    "mode": "deterministic",
                    "parameters": {"reads_condition": ["condition.id"]},
                },
                "context_policy": "public",
            }
        )
        service.create_specification(study)
        source = service.workspace / ".genesis" / "specifications" / "world-study"
        (source / "data").mkdir(parents=True, exist_ok=True)
        (source / "data" / "small.json").write_text(json.dumps([{"id": "a"}]))
        (source / "data" / "big.json").write_text(
            json.dumps([{"id": f"n{index}"} for index in range(3)])
        )
        (source / "data" / "empty.json").write_text(json.dumps([]))
        version = service.get_specification("world-study")["version"]
        form = service._current_form_payload(source, "world-study")
        form["id"] = "world-study"
        version = service.update_specification("world-study", form, version)["version"]
        service.approve_specification("world-study", version, "researcher")
        compiled = service.compile_study(None, "builds/world-study", specification_id="world-study")
        service.create_run(
            {"id": "world-run", "study_id": "world-study", "build": compiled["path"]}
        )
        planned = service.execute_protocol(
            "world-run",
            replications=2,
            initializations=[
                {"id": "small", "data_source": "data/small.json"},
                {"id": "big", "data_source": "data/big.json"},
            ],
            plan_only=True,
        )
        # 2 conditions x 2 draws = 4 cells in each world. The small world has 1
        # actor, the big one 3, and the process fires in 2 rounds: expected 2
        # and 6, the worst case 8 and 24 with 2 attempts x (1 + 1 repair). The
        # per-run figures take the largest world, the totals sum both worlds x 4.
        model_calls = planned["model_calls"]
        assert model_calls["expected_per_run"] == {"world-profile": 6}
        assert model_calls["expected_total"] == {"world-profile": 32}
        assert model_calls["per_run"] == {"world-profile": 24}
        assert model_calls["total"] == {"world-profile": 128}
        assert model_calls["unbounded"] == []
        # A world whose population is empty cannot count the process at all,
        # so every map is None exactly as it is for the worst case.
        unbounded_plan = service.execute_protocol(
            "world-run",
            replications=2,
            initializations=[
                {"id": "small", "data_source": "data/small.json"},
                {"id": "empty", "data_source": "data/empty.json"},
            ],
            plan_only=True,
        )
        unbounded_calls = unbounded_plan["model_calls"]
        assert unbounded_calls["expected_per_run"] == {"world-profile": None}
        assert unbounded_calls["expected_total"] == {"world-profile": None}
        assert unbounded_calls["per_run"] == {"world-profile": None}
        assert unbounded_calls["total"] == {"world-profile": None}
        assert [item["process"] for item in unbounded_calls["unbounded"]] == ["post"]
    finally:
        service.close()


def _build(tmp_path: Path, processes: list[dict[str, Any]]) -> Path:
    build = tmp_path / "build"
    build.mkdir()
    (build / "processes.json").write_text(json.dumps(processes))
    (build / "protocol.json").write_text(
        json.dumps({"time_model": {"type": "rounds", "start": 1, "end": 4}})
    )
    (build / "model_profiles.json").write_text(
        json.dumps([{"id": "m1", "model": "a"}, {"id": "m2", "model": "b"}])
    )
    return build


def test_each_process_is_bounded_by_its_actors_rounds_and_attempts(tmp_path: Path) -> None:
    generative = {"mode": "generative", "model_profile": "m1"}
    build = _build(
        tmp_path,
        [
            {
                "id": "write",
                "executor": generative,
                "actors": ["a", "b", "c"],
                "trigger": {"phase": 1, "repeat": True},
                "retry_policy": {"max_attempts": 3},
            },
            # Fires once, in round 2.
            {"id": "once", "executor": generative, "trigger": {"phase": 2}},
            # Fires in rounds 3 and 4 only.
            {"id": "late", "executor": generative, "trigger": {"phase": 3, "repeat": True}},
            {"id": "calc", "executor": {"mode": "deterministic"}},
            {
                "id": "react",
                "executor": {"mode": "generative", "model_profile": "m2"},
                "actors": {
                    "ids": ["a"],
                    "fan_out": True,
                    "per": {"source": "clicks.${actor}.opened", "id_field": "article_id"},
                },
            },
        ],
    )
    bound = GenesisService._model_call_bound(build)
    assert bound["per_run"] == {"m1": 3 * 4 * 3 + 1 + 2, "m2": None}
    [unbounded] = bound["unbounded"]
    assert unbounded["process"] == "react" and unbounded["model_profile"] == "m2"
    assert "per" in unbounded["reason"]


def test_the_expected_count_assumes_every_attempt_succeeds_first_time(
    tmp_path: Path,
) -> None:
    build = _build(
        tmp_path,
        [
            {
                "id": "write",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": ["a", "b"],
                "outputs": [{"artifact_type": "note", "schema_ref": "note-schema"}],
                "trigger": {"phase": 1, "repeat": True},
                "retry_policy": {"max_attempts": 2},
            },
            # No retry and no schema: one attempt, one send.
            {
                "id": "free",
                "executor": {"mode": "generative", "model_profile": "m2"},
                "trigger": {"phase": 1},
            },
        ],
    )
    bound = GenesisService._model_call_bound(build)
    # write: 2 actors x 4 rounds = 8 invocations. The worst case adds
    # max_attempts 2 x (1 call + 1 repair): 8 x 2 x 2 = 32.
    assert bound["expected_per_run"] == {"m1": 8, "m2": 1}
    assert bound["per_run"] == {"m1": 32, "m2": 1}
    assert bound["per_run"]["m1"] == bound["expected_per_run"]["m1"] * 2 * 2


def test_the_expected_map_has_the_same_profiles_as_the_worst_case(tmp_path: Path) -> None:
    build = _build(
        tmp_path,
        [
            {
                "id": "bounded",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": ["a"],
                "trigger": {"phase": 1},
            },
            {
                "id": "unbounded",
                "executor": {"mode": "generative", "model_profile": "m2"},
                "actors": {
                    "per": {"source": "clicks.${actor}.opened", "id_field": "article_id"},
                },
                "trigger": {"phase": 1},
            },
        ],
    )
    bound = GenesisService._model_call_bound(build)
    assert bound["per_run"] == {"m1": 1, "m2": None}
    assert bound["expected_per_run"] == {"m1": 1, "m2": None}
    assert set(bound["expected_per_run"]) == set(bound["per_run"])


def test_actors_drawn_from_state_the_run_writes_are_not_counted_at_the_start(
    tmp_path: Path,
) -> None:
    build = _build(
        tmp_path,
        [
            {
                "id": "join",
                "executor": {"mode": "deterministic"},
                "state_effects": [{"field": "members", "op": "append"}],
            },
            {
                "id": "post",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": {"source": "members", "id_field": "id", "fan_out": True},
            },
        ],
    )
    (build / "state_model.json").write_text(
        json.dumps([{"id": "members", "initial": [{"id": "a"}]}])
    )
    bound = GenesisService._model_call_bound(build)
    assert bound["per_run"] == {"m1": None}
    assert "members" in bound["unbounded"][0]["reason"]


def _schema_bound(tmp_path: Path, profile: dict[str, Any]) -> dict[str, Any]:
    build = _build(
        tmp_path,
        [
            {
                "id": "write",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": ["a", "b"],
                "outputs": [{"artifact_type": "note", "schema_ref": "note-schema"}],
                "retry_policy": {"max_attempts": 2},
            },
            # No schema, so nothing to repair: one call per attempt.
            {"id": "free", "executor": {"mode": "generative", "model_profile": "m1"}},
        ],
    )
    (build / "model_profiles.json").write_text(json.dumps([{"id": "m1", "model": "a", **profile}]))
    return GenesisService._model_call_bound(build)["per_run"]


@pytest.mark.parametrize(
    ("profile", "calls_per_attempt"),
    [({}, 2), ({"max_repairs": 0}, 1), ({"max_repairs": 3}, 4)],
    ids=["default-one-repair", "no-repairs", "three-repairs"],
)
def test_a_schema_bound_process_counts_its_repair_calls(
    tmp_path: Path, profile: dict[str, Any], calls_per_attempt: int
) -> None:
    """An attempt whose output breaks its schema is sent again, up to `max_repairs` times."""
    assert _schema_bound(tmp_path, profile) == {"m1": 2 * 2 * calls_per_attempt + 1}


def test_a_larger_world_raises_the_bound(tmp_path: Path) -> None:
    """A run may be given another population than the package's own; the bound follows it."""
    build = _build(
        tmp_path,
        [
            {
                "id": "post",
                "executor": {"mode": "generative", "model_profile": "m1"},
                "actors": {"source": "population.rows", "id_field": "id", "fan_out": True},
            }
        ],
    )
    (build / "data").mkdir()
    (build / "data" / "small.json").write_text(json.dumps([{"id": "a"}, {"id": "b"}]))
    (build / "data" / "big.json").write_text(json.dumps([{"id": f"n{n}"} for n in range(5)]))
    (build / "initialization.json").write_text(
        json.dumps({"mode": "empirical", "data_source": "data/small.json"})
    )
    assert GenesisService._model_call_bound(build)["per_run"] == {"m1": 2}
    assert GenesisService._model_call_bound(build, data_source="data/big.json")["per_run"] == {
        "m1": 5
    }
