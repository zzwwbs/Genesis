"""A run's manifest records its seed scheme, and every re-executing path keeps it.

4622d76 changed the fourth ``derive_seed`` argument from the joined actor ids
(``"per-actor"``) to ``f"{actor_seed_id}@{phase}#{attempt}"``
(``"per-round-attempt"``) and recorded nothing. A run first executed before it
then drew new seeds when resumed or partially or branch replayed (found by the
2026-11-21 review). A manifest records ``seed_scheme``; one without it is read
by its ``generated_at`` against 2026-11-21T13:07:22Z.

An old run is made by wrapping ``service._build_run_manifest`` during its first
execution so the stored manifest is exactly what code without this change wrote:
no ``seed_scheme`` and a ``generated_at`` on the chosen side of the cutoff.

Every expected seed is computed with ``derive_seed``; none is hard-coded.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from genesis.replay import ReplayMode
from genesis.runtime import ProcessResult, derive_seed
from genesis.service import GenesisService
from tests import seed_scheme_executors as draws
from tests.test_dataset_export import STUDY
from tests.test_run_interruption import CREDIT, _service

BEFORE_CUTOFF = "2026-11-20T00:00:00+00:00"
AFTER_CUTOFF = "2026-11-22T00:00:00+00:00"
PER_ACTOR = "per-actor"
PER_ROUND_ATTEMPT = "per-round-attempt"

# The manifest keys the base commit writes for a run of these studies, plus
# ``package_provenance`` (Issue #313), which every new run manifest states.
BASE_MANIFEST_KEYS = {
    "build_hash",
    "compiler_version",
    "condition",
    "condition_id",
    "data_provenance",
    "execution",
    "generated_at",
    "genesis_version",
    "model_versions",
    "outcome_plan_digest",
    "package_closure_digest",
    "package_content_hash",
    "package_provenance",
    "package_version",
    "prompt_versions",
    "protocol_hash",
    "random_streams",
    "randomness_inputs",
    "realisation",
    "replication",
    "run_id",
    "scientific_config_digest",
    "seeds",
    "study_id",
}


# Helpers -----------------------------------------------------------------------


@contextmanager
def _stored_as_written_at(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, run_id: str, **changes: Any
) -> Iterator[None]:
    """Make the manifest frozen for ``run_id`` look as older code wrote it.

    ``seed_scheme`` is removed and each of ``changes`` is set (a value of
    ``None`` removes that key). The wrap is removed when the block ends, after
    the first execution has frozen the manifest.
    """
    real = service._build_run_manifest

    def wrapped(run: dict[str, Any]) -> dict[str, Any]:
        manifest = dict(real(run))
        if run["id"] == run_id:
            manifest.pop("seed_scheme", None)
            for key, value in changes.items():
                if value is None:
                    manifest.pop(key, None)
                else:
                    manifest[key] = value
        return manifest

    with monkeypatch.context() as patch:
        patch.setattr(service, "_build_run_manifest", wrapped)
        yield


def _randomness(service: GenesisService, run_id: str) -> dict[str, Any]:
    return dict(service.get_run(run_id)["manifest"]["randomness_inputs"])


def _seed(
    randomness: dict[str, Any],
    actor_ids: tuple[str, ...],
    *,
    phase: int | None = None,
    attempt: int | None = None,
    process_id: str = "tick",
) -> int:
    """The seed an invocation draws: per-actor when no phase is given."""
    fourth = "\x1f".join(actor_ids)
    if phase is not None:
        fourth = f"{fourth}@{phase}#{attempt}"
    return derive_seed(
        0,
        str(randomness["run_id"]),
        process_id,
        fourth,
        experiment_id=str(randomness["experiment_id"]),
        condition_id=str(randomness["condition_id"]),
        replication=int(randomness["replication"]),
    )


def _old(randomness: dict[str, Any], actor_ids: tuple[str, ...] = ()) -> int:
    return _seed(randomness, actor_ids)


def _new(randomness: dict[str, Any], phase: int, attempt: int = 1, actors: tuple = ()) -> int:
    return _seed(randomness, actors, phase=phase, attempt=attempt)


class _Recorder:
    """An executor override recording ``(phase, attempt, actor_ids, seed)``.

    It raises the credit error on its first call in ``pause_at``, which pauses
    the run, and fails the first attempt of any phase in ``fail_first``.
    """

    def __init__(self, *, pause_at: int | None = None, fail_first: set[int] | None = None):
        self.calls: list[tuple[int, int, tuple[str, ...], int]] = []
        self.pause_at = pause_at
        self.fail_first = set(fail_first or ())

    def execute(self, invocation: Any) -> ProcessResult:
        phase, attempt = int(invocation.phase), int(invocation.attempt)
        actors = tuple(invocation.actor_ids)
        self.calls.append((phase, attempt, actors, int(invocation.seed)))
        if self.pause_at is not None and phase == self.pause_at:
            self.pause_at = None
            raise ValueError(CREDIT)
        if phase in self.fail_first and attempt == 1:
            return ProcessResult(status="failed")
        return ProcessResult(outputs={})


def _stochastic_service(tmp_path: Path, *, end: int = 4, retry: bool = False) -> GenesisService:
    """The interruption study with ``tick`` as a declared stochastic executor.

    Its outputs record the seed each invocation received, and its ``policy``
    factor is branchable. The run ``run`` is created in condition
    ``policy-strict``.
    """
    process: dict[str, Any] = {
        **STUDY["processes"][0],
        "executor": {
            "mode": "stochastic",
            "parameters": {
                "function": "tests.seed_scheme_executors:draw",
                "reads_condition": ["condition.factors.policy"],
            },
        },
    }
    if retry:
        process["retry_policy"] = {"max_attempts": 2}
    study = {
        **STUDY,
        "processes": [process],
        "protocol": {
            **STUDY["protocol"],
            "time_model": {"type": "rounds", "start": 1, "end": end},
            "factors": [{"id": "policy", "levels": ["strict", "lenient"], "branchable": True}],
        },
    }
    service = GenesisService(tmp_path)
    draft = service.create_specification(study)
    service.approve_specification("tables", draft["version"], "researcher")
    build = service.compile_study(None, "builds/t", specification_id="tables")["path"]
    service.create_run(
        {
            "id": "run",
            "study_id": "tables",
            "build": build,
            "condition_id": "policy-strict",
            "condition": {"id": "policy-strict", "factors": {"policy": "strict"}},
        }
    )
    return service


@pytest.fixture(autouse=True)
def _reset_draws() -> Iterator[None]:
    draws.PAUSE_AT.clear()
    draws.CALLS.clear()
    yield
    draws.PAUSE_AT.clear()
    draws.CALLS.clear()


def _recorded_seeds(service: GenesisService, run_id: str) -> list[tuple[int, int, int]]:
    """``(phase, attempt, seed)`` from the stochastic executor's recorded outputs."""
    seeds = []
    for artifact in service.artifacts_for_run(run_id):
        payload = artifact["payload"]
        if isinstance(payload, dict) and payload.get("process_id") == "tick":
            outputs = payload["outputs"]
            seeds.append((int(outputs["phase"]), int(outputs["attempt"]), int(outputs["seed"])))
    return sorted(seeds)


def _replay(
    service: GenesisService, source: str, mode: ReplayMode, boundary: str = "phase:1"
) -> str:
    extra: dict[str, Any] = {}
    if mode == ReplayMode.BRANCH:
        extra = {
            "overrides": {"policy": "lenient"},
            "justification": "the old lineage must keep its seeds on a branch",
        }
    if mode == ReplayMode.FULL:
        return str(service.replay_run(source, mode=mode)["run_id"])
    preview = service.replay_preview(source, mode=mode, boundary=boundary, **extra)
    result = service.replay_run(
        source, mode=mode, boundary=boundary, preview_token=preview["preview_token"], **extra
    )
    return str(result["run_id"])


def _paused_old_stochastic_run(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, generated_at: str
) -> None:
    draws.PAUSE_AT.add(2)
    with _stored_as_written_at(service, monkeypatch, "run", generated_at=generated_at):
        assert service.execute_run("run")["status"] == "paused"
    assert "seed_scheme" not in service.get_run("run")["manifest"]
    draws.CALLS.clear()


def _completed_old_stochastic_run(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, generated_at: str
) -> None:
    with _stored_as_written_at(service, monkeypatch, "run", generated_at=generated_at):
        assert service.execute_run("run")["status"] == "completed"
    assert "seed_scheme" not in service.get_run("run")["manifest"]
    draws.CALLS.clear()


# Criterion 1: the regression test for the defect --------------------------------


def test_an_old_run_resumed_through_execute_run_draws_its_old_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    try:
        tick = _Recorder(pause_at=2)
        with _stored_as_written_at(service, monkeypatch, "run", generated_at=BEFORE_CUTOFF):
            assert service.execute_run("run", executor_overrides={"tick": tick})["status"] == (
                "paused"
            )
        manifest = service.get_run("run")["manifest"]
        assert "seed_scheme" not in manifest
        assert manifest["generated_at"] == BEFORE_CUTOFF
        before_resume = len(tick.calls)

        done = service.execute_run("run", executor_overrides={"tick": tick})

        assert done["status"] == "completed"
        resumed = tick.calls[before_resume:]
        assert [phase for phase, *_ in resumed] == [2, 3, 4]
        randomness = _randomness(service, "run")
        assert [(phase, seed) for phase, _a, _actors, seed in resumed] == [
            (phase, _old(randomness, actors)) for phase, _a, actors, _s in resumed
        ]
        # A process repeating over the remaining phases receives one seed in each.
        assert len({seed for *_, seed in resumed}) == 1
    finally:
        service.close()


# Criterion 2 -------------------------------------------------------------------


def test_an_old_run_resumed_through_resume_run_draws_its_old_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _stochastic_service(tmp_path)
    try:
        _paused_old_stochastic_run(service, monkeypatch, BEFORE_CUTOFF)

        assert service.resume_run("run")["status"] == "completed"

        old = _old(_randomness(service, "run"))
        after_resume = [(p, a, s) for p, a, s in _recorded_seeds(service, "run") if p >= 2]
        assert after_resume == [(2, 1, old), (3, 1, old), (4, 1, old)]
        assert [seed for *_, seed in draws.CALLS] == [old, old, old]
    finally:
        service.close()


# Criteria 3 and 4 --------------------------------------------------------------


@pytest.mark.parametrize("mode", [ReplayMode.PARTIAL, ReplayMode.BRANCH], ids=lambda m: m.value)
def test_a_replay_of_an_old_run_draws_the_old_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ReplayMode
) -> None:
    service = _stochastic_service(tmp_path)
    try:
        _completed_old_stochastic_run(service, monkeypatch, BEFORE_CUTOFF)

        child = _replay(service, "run", mode)

        assert service.get_run(child)["status"] == "completed"
        old = _old(_randomness(service, "run"))
        suffix = [(c[0], c[1], c[3]) for c in draws.CALLS if c[0] > 1]
        assert suffix == [(2, 1, old), (3, 1, old), (4, 1, old)]
        recorded = [(p, a, s) for p, a, s in _recorded_seeds(service, child) if p > 1]
        assert recorded == suffix
    finally:
        service.close()


@pytest.mark.parametrize("mode", [ReplayMode.PARTIAL, ReplayMode.BRANCH], ids=lambda m: m.value)
def test_a_replay_of_an_old_run_records_per_actor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ReplayMode
) -> None:
    service = _stochastic_service(tmp_path)
    try:
        _completed_old_stochastic_run(service, monkeypatch, BEFORE_CUTOFF)

        child = _replay(service, "run", mode)

        assert service.get_run(child)["manifest"].get("seed_scheme") == PER_ACTOR
        # The source's frozen manifest is not rewritten.
        assert "seed_scheme" not in service.get_run("run")["manifest"]
    finally:
        service.close()


# Criterion 5 -------------------------------------------------------------------


def test_a_replay_of_a_replay_of_an_old_run_keeps_the_old_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _stochastic_service(tmp_path)
    try:
        _completed_old_stochastic_run(service, monkeypatch, BEFORE_CUTOFF)
        child = _replay(service, "run", ReplayMode.PARTIAL)
        draws.CALLS.clear()

        grandchild = _replay(service, child, ReplayMode.PARTIAL)

        assert service.get_run(grandchild)["status"] == "completed"
        old = _old(_randomness(service, "run"))
        suffix = [(c[0], c[1], c[3]) for c in draws.CALLS if c[0] > 1]
        assert suffix == [(2, 1, old), (3, 1, old), (4, 1, old)]
        # Read from its parent's record: the parent has a manifest of its own.
        assert service.get_run(grandchild)["manifest"].get("seed_scheme") == PER_ACTOR
    finally:
        service.close()


# Criterion 6 -------------------------------------------------------------------


def test_a_run_made_after_the_cutoff_resumes_with_round_and_attempt_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins current behaviour: passes on the base commit."""
    service = _service(tmp_path)
    try:
        tick = _Recorder(pause_at=2)
        with _stored_as_written_at(service, monkeypatch, "run", generated_at=AFTER_CUTOFF):
            service.execute_run("run", executor_overrides={"tick": tick})
        assert service.get_run("run")["status"] == "paused"
        assert "seed_scheme" not in service.get_run("run")["manifest"]

        assert service.execute_run("run", executor_overrides={"tick": tick})["status"] == (
            "completed"
        )

        randomness = _randomness(service, "run")
        assert [(p, a, s) for p, a, _actors, s in tick.calls] == [
            (p, a, _new(randomness, p, a, actors)) for p, a, actors, _s in tick.calls
        ]
        assert [p for p, *_ in tick.calls] == [1, 2, 2, 3, 4]
    finally:
        service.close()


def test_a_partial_replay_of_a_run_made_after_the_cutoff_draws_round_and_attempt_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins current behaviour: passes on the base commit."""
    service = _stochastic_service(tmp_path)
    try:
        _completed_old_stochastic_run(service, monkeypatch, AFTER_CUTOFF)

        child = _replay(service, "run", ReplayMode.PARTIAL)

        randomness = _randomness(service, "run")
        suffix = [(c[0], c[1], c[3]) for c in draws.CALLS if c[0] > 1]
        assert suffix == [(p, 1, _new(randomness, p)) for p in (2, 3, 4)]
        assert service.get_run(child)["status"] == "completed"
    finally:
        service.close()


def test_a_partial_replay_of_a_run_made_after_the_cutoff_records_per_round_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _stochastic_service(tmp_path)
    try:
        _completed_old_stochastic_run(service, monkeypatch, AFTER_CUTOFF)

        child = _replay(service, "run", ReplayMode.PARTIAL)

        assert service.get_run(child)["manifest"].get("seed_scheme") == PER_ROUND_ATTEMPT
        assert "seed_scheme" not in service.get_run("run")["manifest"]
    finally:
        service.close()


@pytest.mark.parametrize("generated_at", ["2026-11-21T13:07:22+00:00", "2026-11-21T14:07:22+01:00"])
def test_a_run_made_at_the_cutoff_resumes_with_round_and_attempt_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, generated_at: str
) -> None:
    """At the cutoff, in any offset, is after it. Passes on the base commit."""
    service = _stochastic_service(tmp_path)
    try:
        _paused_old_stochastic_run(service, monkeypatch, generated_at)

        assert service.execute_run("run")["status"] == "completed"

        randomness = _randomness(service, "run")
        assert [(c[0], c[3]) for c in draws.CALLS] == [(p, _new(randomness, p)) for p in (2, 3, 4)]
    finally:
        service.close()


@pytest.mark.parametrize("generated_at", ["2026-11-21T13:07:21+00:00", "2026-11-21T14:07:21+01:00"])
def test_a_run_made_just_before_the_cutoff_resumes_with_old_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, generated_at: str
) -> None:
    """The cutoff is compared as a UTC time, not as a string."""
    service = _stochastic_service(tmp_path)
    try:
        _paused_old_stochastic_run(service, monkeypatch, generated_at)

        assert service.execute_run("run")["status"] == "completed"

        old = _old(_randomness(service, "run"))
        assert [(c[0], c[3]) for c in draws.CALLS] == [(2, old), (3, old), (4, old)]
    finally:
        service.close()


# Criterion 7 -------------------------------------------------------------------


def test_a_new_run_records_per_round_attempt(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        service.execute_run("run", executor_overrides={"tick": _Recorder()})

        assert service.get_run("run")["manifest"].get("seed_scheme") == PER_ROUND_ATTEMPT
    finally:
        service.close()


def test_a_new_run_draws_round_and_attempt_seeds(tmp_path: Path) -> None:
    """Pins current behaviour: passes on the base commit."""
    service = _service(tmp_path)
    try:
        tick = _Recorder()
        assert service.execute_run("run", executor_overrides={"tick": tick})["status"] == (
            "completed"
        )

        randomness = _randomness(service, "run")
        assert [(p, a, s) for p, a, _actors, s in tick.calls] == [
            (p, 1, _new(randomness, p, 1, actors)) for p, _a, actors, _s in tick.calls
        ]
        assert [p for p, *_ in tick.calls] == [1, 2, 3, 4]
        assert len({s for *_, s in tick.calls}) == 4
    finally:
        service.close()


# Criterion 8 -------------------------------------------------------------------


def test_a_new_run_paused_and_resumed_draws_round_and_attempt_seeds(tmp_path: Path) -> None:
    """Pins current behaviour: passes on the base commit."""
    service = _stochastic_service(tmp_path)
    try:
        draws.PAUSE_AT.add(2)
        assert service.execute_run("run")["status"] == "paused"
        assert service.resume_run("run")["status"] == "completed"

        randomness = _randomness(service, "run")
        assert _recorded_seeds(service, "run") == [
            (p, 1, _new(randomness, p)) for p in (1, 2, 3, 4)
        ]
    finally:
        service.close()


def test_a_new_run_paused_and_resumed_records_per_round_attempt(tmp_path: Path) -> None:
    service = _stochastic_service(tmp_path)
    try:
        draws.PAUSE_AT.add(2)
        service.execute_run("run")
        service.resume_run("run")

        assert service.get_run("run")["manifest"].get("seed_scheme") == PER_ROUND_ATTEMPT
    finally:
        service.close()


def test_a_partial_replay_of_a_new_run_draws_round_and_attempt_seeds(tmp_path: Path) -> None:
    """Pins current behaviour: passes on the base commit."""
    service = _stochastic_service(tmp_path)
    try:
        service.execute_run("run")
        draws.CALLS.clear()

        child = _replay(service, "run", ReplayMode.PARTIAL)

        randomness = _randomness(service, "run")
        suffix = [(c[0], c[1], c[3]) for c in draws.CALLS if c[0] > 1]
        assert suffix == [(p, 1, _new(randomness, p)) for p in (2, 3, 4)]
        assert service.get_run(child)["status"] == "completed"
    finally:
        service.close()


@pytest.mark.parametrize("mode", [ReplayMode.PARTIAL, ReplayMode.FULL], ids=lambda m: m.value)
def test_a_replay_of_a_new_run_records_per_round_attempt(tmp_path: Path, mode: ReplayMode) -> None:
    service = _stochastic_service(tmp_path)
    try:
        service.execute_run("run")

        child = _replay(service, "run", mode)

        assert service.get_run(child)["manifest"].get("seed_scheme") == PER_ROUND_ATTEMPT
    finally:
        service.close()


# Criterion 9 -------------------------------------------------------------------


def test_a_retry_in_a_new_run_draws_two_seeds(tmp_path: Path) -> None:
    """Pins current behaviour: passes on the base commit."""
    service = _stochastic_service(tmp_path, retry=True)
    try:
        tick = _Recorder(fail_first={3})
        assert service.execute_run("run", executor_overrides={"tick": tick})["status"] == (
            "completed"
        )

        randomness = _randomness(service, "run")
        retried = [(p, a, s) for p, a, _actors, s in tick.calls if p == 3]
        assert retried == [(3, 1, _new(randomness, 3, 1)), (3, 2, _new(randomness, 3, 2))]
        assert retried[0][2] != retried[1][2]
    finally:
        service.close()


def test_a_retry_in_a_resumed_old_run_repeats_the_old_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _stochastic_service(tmp_path, retry=True)
    try:
        first = _Recorder(pause_at=2)
        with _stored_as_written_at(service, monkeypatch, "run", generated_at=BEFORE_CUTOFF):
            assert service.execute_run("run", executor_overrides={"tick": first})["status"] == (
                "paused"
            )

        tick = _Recorder(fail_first={3})
        assert service.execute_run("run", executor_overrides={"tick": tick})["status"] == (
            "completed"
        )

        old = _old(_randomness(service, "run"))
        retried = [(p, a, s) for p, a, _actors, s in tick.calls if p == 3]
        assert retried == [(3, 1, old), (3, 2, old)]
    finally:
        service.close()


# Criterion 10 ------------------------------------------------------------------


def _trials(service: GenesisService) -> list[dict[str, Any]]:
    return [run for run in service.list_runs() if run["id"] != "run"]


def test_an_experiment_trial_records_per_round_attempt(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        service.execute_protocol("run", executor_overrides={"tick": _Recorder()})

        trials = _trials(service)
        assert len(trials) == 2
        assert [trial["manifest"].get("seed_scheme") for trial in trials] == [PER_ROUND_ATTEMPT] * 2
    finally:
        service.close()


def test_an_experiment_trial_draws_round_and_attempt_seeds(tmp_path: Path) -> None:
    """Pins current behaviour: passes on the base commit."""
    service = _service(tmp_path)
    try:
        tick = _Recorder()
        result = service.execute_protocol("run", executor_overrides={"tick": tick})
        assert result["status"] == "completed"

        expected = sorted(
            _new(trial["manifest"]["randomness_inputs"], phase)
            for trial in _trials(service)
            for phase in (1, 2, 3, 4)
        )
        assert sorted(seed for *_, seed in tick.calls) == expected
        assert len(set(expected)) == len(expected)
    finally:
        service.close()


# Criterion 11 ------------------------------------------------------------------


def _attach_manifest(service: GenesisService, run_id: str, **changes: Any) -> dict[str, Any]:
    """Store a manifest for a run before it executes, as older code could leave it."""
    run = service.get_run(run_id)
    manifest = dict(service._build_run_manifest(run))
    manifest.pop("seed_scheme", None)
    for key, value in changes.items():
        if value is None:
            manifest.pop(key, None)
        else:
            manifest[key] = value
    return service.persistence.attach_run_manifest(run_id, manifest)


REFUSED = {
    "unknown-scheme": ({"seed_scheme": "per-bogus"}, "per-bogus"),
    "unreadable-generated-at": ({"generated_at": "not-a-time"}, "not-a-time"),
    "no-generated-at": ({"generated_at": None}, None),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
@pytest.mark.parametrize("status", ["created", "paused"])
def test_a_run_whose_manifest_names_no_scheme_is_refused_and_left_as_it_was(
    tmp_path: Path, case: str, status: str
) -> None:
    changes, named = REFUSED[case]
    service = _service(tmp_path)
    try:
        _attach_manifest(service, "run", **changes)
        if status == "paused":
            current = service.get_run("run")
            service.transition_run("run", "paused", current["version"])
        before = service.get_run("run")
        assert before["status"] == status
        tick = _Recorder()

        with pytest.raises(ValueError, match=re.escape(named) if named else None):
            if status == "paused":
                service.resume_run("run")
            else:
                service.execute_run("run", executor_overrides={"tick": tick})

        after = service.get_run("run")
        assert after["status"] == status
        assert after["version"] == before["version"]
        assert after == before
        assert tick.calls == []
        assert service.trace_run("run", evidence=False) == []
    finally:
        service.close()


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_replay_of_a_source_whose_manifest_names_no_scheme_is_refused(
    tmp_path: Path, case: str
) -> None:
    changes, named = REFUSED[case]
    service = _stochastic_service(tmp_path)
    try:
        _attach_manifest(service, "run", **changes)
        source_before = service.get_run("run")

        with pytest.raises(ValueError, match=re.escape(named) if named else None):
            service.replay_run("run", mode=ReplayMode.FULL)

        assert draws.CALLS == []
        assert service.get_run("run") == source_before
        for child in (run for run in service.list_runs() if run.get("replay_of") == "run"):
            assert child["status"] != "failed"
            assert service.trace_run(child["id"], evidence=False) == []
    finally:
        service.close()


# Criterion 12 ------------------------------------------------------------------


def test_a_new_run_s_manifest_adds_only_seed_scheme(tmp_path: Path) -> None:
    service = _service(tmp_path)
    try:
        service.execute_run("run", executor_overrides={"tick": _Recorder()})
        manifest = service.get_run("run")["manifest"]

        assert set(manifest) == BASE_MANIFEST_KEYS | {"seed_scheme"}
    finally:
        service.close()


def test_a_new_run_s_manifest_keeps_its_digests_and_seeds(tmp_path: Path) -> None:
    """Pins current behaviour: passes on the base commit."""
    from genesis.execution_manifest import scientific_config_digest

    service = _service(tmp_path)
    try:
        service.execute_run("run", executor_overrides={"tick": _Recorder()})
        manifest = service.get_run("run")["manifest"]

        assert set(manifest) - {"seed_scheme"} == BASE_MANIFEST_KEYS
        # The scheme stays out of the execution block and every digest built from it.
        assert "seed_scheme" not in json.dumps(manifest["execution"])
        assert manifest["scientific_config_digest"] == scientific_config_digest(
            manifest["execution"]
        )
        assert manifest["randomness_inputs"] == {
            "run_id": "run",
            "experiment_id": "",
            "condition_id": "base",
            "replication": 1,
        }
        GenesisService.verify_manifest_seeds(manifest)
    finally:
        service.close()


def test_the_manifest_digests_do_not_depend_on_the_seed_scheme_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recorded scheme and an unrecorded one freeze the same digests and seeds."""
    service = _service(tmp_path)
    try:
        service.create_run(
            {"id": "unrecorded", "study_id": "tables", "build": service.get_run("run")["build"]}
        )
        service.execute_run("run", executor_overrides={"tick": _Recorder()})
        with _stored_as_written_at(service, monkeypatch, "unrecorded"):
            service.execute_run("unrecorded", executor_overrides={"tick": _Recorder()})
        recorded = service.get_run("run")["manifest"]
        unrecorded = service.get_run("unrecorded")["manifest"]

        for key in (
            "scientific_config_digest",
            "package_closure_digest",
            "execution",
        ):
            assert recorded[key] == unrecorded[key], key
    finally:
        service.close()


def test_verify_manifest_seeds_accepts_a_manifest_with_and_without_seed_scheme(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    try:
        service.execute_run("run", executor_overrides={"tick": _Recorder()})
        manifest = dict(service.get_run("run")["manifest"])

        GenesisService.verify_manifest_seeds(manifest)
        without = {k: v for k, v in manifest.items() if k != "seed_scheme"}
        GenesisService.verify_manifest_seeds(without)
        GenesisService.verify_manifest_seeds({**without, "seed_scheme": PER_ACTOR})
    finally:
        service.close()
