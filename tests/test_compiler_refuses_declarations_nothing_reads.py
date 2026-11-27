"""A declaration that compiles must be one the run reads the way it is written.

Found by the 2026-11-20 review, each reproduced before these tests were written.
Every package here compiled clean and then did something other than it said:

* a trigger whose ``type`` is misspelt, or whose predicate has no
  ``type: condition``, ran its process every round in every cell;
* a ``domain.availability`` rule spelt ``state.board`` beside ``allow: [board]``
  withheld nothing, and one naming a path no policy allows was never checked;
* a prompt placeholder naming a context path the policy cannot deliver
  rendered as ``null``;
* on a case-insensitive filesystem a prompt or schema reference matched a file
  of another case, and the build then held no template or schema under that id;
* ``matching`` keys the engine never reads, and a shared stream that does not
  exist, matched nothing;
* a dataset drawn from an artifact, state or process that does not exist was an
  empty table, an unknown operator failed only after the run, and a
  ``conditional`` field ignored its operator.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.outcome_plan import materialize_datasets
from genesis.runtime import ContextEngine, ProcessInvocation

BASE: dict[str, dict[str, Any]] = {
    "study": {"title": "t"},
    "openness": {
        "processes": [
            {"id": "a", "executor": {}, "context_policy": "ctx"},
            {
                "id": "b",
                "executor": {},
                "context_policy": "ctx",
                "dependencies": {"after": ["a"]},
            },
        ]
    },
    "theory": {"theory_family": "exploratory"},
    "domain": {
        "states": [{"id": "board", "value_type": "object", "initial": {}}],
        "artifacts": [{"id": "note"}],
        "visibility": [{"id": "ctx", "allow": ["board"]}],
    },
    "protocol": {"time_model": {"type": "rounds", "end": 3}},
    "outcomes": {"outcomes": []},
    "models": {"models": []},
}
GENERATIVE = {
    "id": "g",
    "executor": {"mode": "generative", "model_profile": "m"},
    "context_policy": "ctx",
    "prompt_ref": "write-post",
    "openness_rationale": "x",
    "closure_rationale": "y",
    "outputs": [{"artifact_type": "note", "schema_ref": "post-schema"}],
}
Mutation = Callable[[dict[str, dict[str, Any]]], None]


def _package(tmp: Path, mutate: Mutation | None, files: dict[str, str] | None = None) -> Path:
    spec = copy.deepcopy(BASE)
    if mutate:
        mutate(spec)
    source = tmp / "pkg"
    source.mkdir()
    for name, body in spec.items():
        document = {"schema_version": "1.0", "study_id": "probe", **body}
        (source / f"{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    for relative, text in (files or {}).items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return source


def _refused_with(
    tmp: Path, code: str, mutate: Mutation, files: dict[str, str] | None = None
) -> None:
    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(_package(tmp, mutate, files)).compile(tmp / "build")
    assert code in {issue.code for issue in raised.value.issues}


def _with_generative(spec: dict[str, dict[str, Any]]) -> None:
    spec["openness"]["processes"].append(dict(GENERATIVE))
    spec["models"]["models"] = [{"id": "m", "provider": "p", "model": "x"}]
    spec["theory"]["process_mappings"] = [{"process": "g", "theory_function": "variation"}]


def test_the_base_package_compiles(tmp_path: Path) -> None:
    """The control: every refusal below is caused by its one change."""
    StudyCompiler(_package(tmp_path, None)).compile(tmp_path / "build")


@pytest.mark.parametrize(
    ("trigger", "code"),
    [
        (
            {
                "type": "conditional",
                "repeat": True,
                "predicate": {"path": "protocol.phase", "op": "gte", "value": 2},
            },
            "TRIGGER_TYPE_UNKNOWN",
        ),
        (
            {"repeat": True, "predicate": {"path": "protocol.phase", "op": "gte", "value": 2}},
            "TRIGGER_PREDICATE_IGNORED",
        ),
        ({"type": "event"}, "TRIGGER_EVENT_MISSING"),
    ],
    ids=["misspelt-type", "predicate-without-type", "event-without-event"],
)
def test_a_trigger_the_scheduler_would_not_gate_on_is_refused(
    tmp_path: Path, trigger: dict[str, Any], code: str
) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["openness"]["processes"][1]["trigger"] = trigger

    _refused_with(tmp_path, code, mutate)


def test_an_availability_rule_spelt_with_the_state_prefix_still_withholds(
    tmp_path: Path,
) -> None:
    """templates/domain.yaml spells it `state.<id>` beside a bare `allow` entry."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["protocol"]["factors"] = [{"id": "vis", "levels": ["low", "high"]}]
        spec["domain"]["availability"] = [
            {
                "path": "state.board",
                "available_when": {"path": "condition.factors.vis", "op": "eq", "value": "high"},
            }
        ]

    build = tmp_path / "build"
    StudyCompiler(_package(tmp_path, mutate)).compile(build)
    engine = ContextEngine(json.loads((build / "context_policies.json").read_text()))
    low = ProcessInvocation("i", "r", "a", condition={"id": "vis-low", "factors": {"vis": "low"}})
    assert "board" not in engine.build("ctx", low, {"board": {"top": 1}}).data


def test_an_availability_rule_for_a_path_no_policy_allows_is_refused(tmp_path: Path) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["domain"]["availability"] = [
            {"path": "nonexistent", "available_when": {"phase_gte": 3}}
        ]

    _refused_with(tmp_path, "AVAILABILITY_RULE_INERT", mutate)


def test_a_prompt_placeholder_the_policy_cannot_fill_is_refused(tmp_path: Path) -> None:
    _refused_with(
        tmp_path,
        "PROMPT_CONTEXT_PATH_UNKNOWN",
        _with_generative,
        {
            "prompts/write-post.txt": "The leaderboard: {context.leaderbord}",
            "schemas/post-schema.yaml": "type: object\n",
        },
    )


def test_a_reference_must_match_its_file_s_case_exactly(tmp_path: Path) -> None:
    probe = tmp_path / "Case-Probe"
    probe.touch()
    if not (tmp_path / "case-probe").exists():
        pytest.skip("this filesystem is case-sensitive; the reference already fails")
    _refused_with(
        tmp_path,
        "REF_PROMPT",
        _with_generative,
        {
            "prompts/Write-Post.txt": "Write from {context}",
            "schemas/post-schema.yaml": "type: object\n",
        },
    )


@pytest.mark.parametrize(
    ("matching", "code"),
    [
        ({"enable": True, "shared_stream": ["population"]}, "MATCHING_KEY_UNKNOWN"),
        ({"enabled": True, "shared_streams": ["no-such-stream"]}, "MATCHING_STREAM_UNKNOWN"),
    ],
    ids=["misspelt-keys", "undeclared-stream"],
)
def test_matching_that_would_match_nothing_is_refused(
    tmp_path: Path, matching: dict[str, Any], code: str
) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["protocol"]["random_streams"] = [{"id": "population", "seed_policy": "fixed"}]
        spec["protocol"]["matching"] = matching

    _refused_with(tmp_path, code, mutate)


@pytest.mark.parametrize(
    "source",
    [
        {"kind": "artifacts", "artifact_type": "no-such-artifact"},
        {"kind": "state", "state": "no-such-state"},
        {"kind": "artifacts", "process": "no-such-process"},
    ],
    ids=["artifact", "state", "process"],
)
def test_a_dataset_drawn_from_something_undeclared_is_refused(
    tmp_path: Path, source: dict[str, Any]
) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["outcomes"]["datasets"] = [{"id": "d", "source": source}]

    _refused_with(tmp_path, "DATASET_SOURCE_UNKNOWN", mutate)


def test_a_dataset_field_with_an_unknown_operator_is_refused_at_compile(tmp_path: Path) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["outcomes"]["datasets"] = [
            {
                "id": "d",
                "source": {"kind": "artifacts", "artifact_type": "note"},
                "fields": [
                    {
                        "name": "x",
                        "op": "arithmetic",
                        "field": "score",
                        "operator": "plus",
                        "value": 1,
                    }
                ],
            }
        ]

    _refused_with(tmp_path, "DATASET_OPERATOR_UNKNOWN", mutate)


def test_a_conditional_field_applies_the_operator_it_declares() -> None:
    artifacts = [
        {
            "artifact_id": f"a{score}",
            "payload": {"declared_artifact_id": "note", "value": {"score": score}},
        }
        for score in (5, 6, 7, 8)
    ]
    plan = {
        "datasets": [
            {
                "id": "d",
                "source": {"kind": "artifacts", "artifact_type": "note"},
                "fields": [
                    {
                        "name": "high",
                        "op": "conditional",
                        "condition": {"field": "score", "op": "gte", "value": 7},
                        "value": 1,
                        "else_value": 0,
                    }
                ],
            }
        ]
    }
    rows = materialize_datasets(plan, {"artifacts": artifacts})["d"]
    assert [(row["score"], row["high"]) for row in rows] == [(5, 0), (6, 0), (7, 1), (8, 1)]


def _phases(spec: dict[str, dict[str, Any]]) -> None:
    spec["protocol"]["phases"] = [{"id": "warm-up", "start": 0, "end": 1}]


def _model_freezing(spec: dict[str, dict[str, Any]]) -> None:
    spec["protocol"]["model_freezing"] = True


def _shared_initialization(spec: dict[str, dict[str, Any]]) -> None:
    spec["protocol"]["matching"] = {"enabled": True, "shared_initialization": True}


def _delay_rounds(spec: dict[str, dict[str, Any]]) -> None:
    spec["theory"]["delays"] = [
        {"process": "b", "rounds": 2, "execution": {"kind": "annotation", "reason": "settles"}}
    ]


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (_phases, "PROTOCOL_KEY_UNREAD"),
        (_model_freezing, "PROTOCOL_KEY_UNREAD"),
        (_shared_initialization, "MATCHING_KEY_UNKNOWN"),
        (_delay_rounds, "THEORY_DELAY_ROUNDS_UNREAD"),
    ],
    ids=["phases", "model-freezing", "shared-initialization", "delay-rounds"],
)
def test_a_key_the_engine_never_reads_is_refused(
    tmp_path: Path, mutate: Mutation, code: str
) -> None:
    """Decided 2026-11-21: each of these compiled and changed nothing about the run.

    Named phases gated nothing, `model_freezing` pinned nothing, a shared
    initialization shared nothing, and a theory delay's `rounds` delayed nothing:
    the delay the scheduler honours is `dependencies.delay.rounds` on the process.
    """
    _refused_with(tmp_path, code, mutate)


def test_a_theory_delay_without_rounds_still_compiles(tmp_path: Path) -> None:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["theory"]["delays"] = [
            {"process": "b", "execution": {"kind": "annotation", "reason": "settles"}}
        ]

    StudyCompiler(_package(tmp_path, mutate)).compile(tmp_path / "build")
