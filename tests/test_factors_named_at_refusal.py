"""The guided openness refusal names each stated factor whose only readers are refused.

Finding BE of the 2026-12-08 clickbait recheck: openness refused four platform
rules with ``GUIDED_NEEDS_STUDY_CODE`` and the researcher left them out. Both
treatment factors were then unread -- ``governance`` lived only in settlement and
``peer-visibility`` only in the leaderboard -- but nothing said so until
experiment design, three stages later. The factors are known from study
foundation (``/protocol/factors``), so the openness refusal can say it.

Entry points (issue #287, slice ``factors-named-at-refusal``):

- ``genesis.elicitation.guided_needs_study_code_issues`` on small package
  directories (criteria 1 to 8);
- the guided service calls ``start_elicitation``, ``draft_elicitation``,
  ``preview_elicitation_stage`` and ``approve_elicitation_stage`` with scripted
  replies, as ``tests/test_guided_scope_stated.py`` does (criteria 9 and 11);
- the 2.0 openness stage text and README Part 2 (criteria 10 and 12).

The fixed phrase that follows the remedy sentence lives in a constant the slice
adds; its wording is not known here. The tests therefore check that the message
starts with today's bytes, that what follows names each qualifying factor once
and speaks of the guided path, and that the text around the factor id is the
same on every refusal naming one factor. No provider is called.
"""

from __future__ import annotations

import copy
import hashlib
import json as _json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.providers import ProviderResponse
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / "workflows"
OPENNESS_2_0 = WORKFLOWS / "three-layer-study" / "stages" / "10-openness.yaml"
KEPT_1_0 = WORKFLOWS / "three-layer-study" / "versions" / "1.0"
SHA_FIXTURE = REPO / "tests" / "fixtures" / "three_layer_study_1_0_sha256.json"
README = REPO / "README.md"

GUIDED = "GUIDED_NEEDS_STUDY_CODE"
PHRASE = "the guided path cannot build it without study code"
REMEDY_END = "where the study code can be written and bound."

COMPUTATIONAL_REASON = (
    "its computational executor names an entry point in study code (parameters.entry_point)"
)
STOCHASTIC_REASON = "its stochastic executor names a function in study code (parameters.function)"
MARKED_REASON = (
    "its deterministic executor is marked supplied_at_run_time, and the guided "
    "path supplies no executor at run time"
)


def _today(process_id: str, reason: str) -> str:
    """Today's full refusal message, byte for byte (criterion 7)."""
    return (
        f"process '{process_id}' cannot be built by the guided path: {reason}; "
        f"{PHRASE}. Build this study through the agent path (Part 1 of the README), "
        "where the study code can be written and bound."
    )


# --- package helpers ---------------------------------------------------------------

FACTOR_IDS = ("tone", "audience")


def _factors(*ids: str) -> list[dict[str, Any]]:
    return [{"id": factor, "levels": ["low", "high"]} for factor in ids]


def _when(factor: str) -> dict[str, Any]:
    return {"path": f"condition.factors.{factor}", "op": "eq", "value": "high"}


def _computational(pid: str, **extra: Any) -> dict[str, Any]:
    parameters = {"entry_point": f"study_code:{pid.replace('-', '_')}"}
    parameters.update(extra.pop("parameters", {}))
    return {
        "id": pid,
        "executor": {"mode": "computational", "parameters": parameters},
        "context_policy": "public",
        **extra,
    }


def _stochastic(pid: str, **extra: Any) -> dict[str, Any]:
    parameters = {"function": f"study_code:{pid.replace('-', '_')}"}
    parameters.update(extra.pop("parameters", {}))
    return {
        "id": pid,
        "executor": {"mode": "stochastic", "parameters": parameters},
        "context_policy": "public",
        **extra,
    }


def _marked(pid: str, **extra: Any) -> dict[str, Any]:
    executor: dict[str, Any] = {"mode": "deterministic", "supplied_at_run_time": True}
    if "parameters" in extra:
        executor["parameters"] = extra.pop("parameters")
    return {"id": pid, "executor": executor, "context_policy": "public", **extra}


def _rule(pid: str, factor: str, **extra: Any) -> dict[str, Any]:
    """A rule executor the package builds, whose rule reads ``factor``."""
    return {
        "id": pid,
        "executor": {
            "mode": "rule",
            "parameters": {"rules": [{"when": _when(factor), "outputs": {"flag": True}}]},
        },
        "context_policy": "public",
        **extra,
    }


def _measurement(pid: str, mode: str = "semantic-evaluator", **extra: Any) -> dict[str, Any]:
    executor: dict[str, Any] = {"mode": mode}
    if mode == "computational":
        executor["parameters"] = {"entry_point": f"study_code:{pid.replace('-', '_')}"}
    return {
        "id": pid,
        "measurement": True,
        "executor": executor,
        "context_policy": "public",
        "outputs": [{"artifact_type": f"{pid}-assessment", "schema_ref": "assessment-schema"}],
        **extra,
    }


def _use(source: str, factor: str) -> dict[str, Any]:
    return {"source": source, "rationale": "Applied under one condition.", "when": _when(factor)}


def _write(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    factors: list[dict[str, Any]] | None = None,
    domain: dict[str, Any] | None = None,
) -> Path:
    package = root / "package"
    package.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "factor-study"}
    documents: dict[str, dict[str, Any]] = {
        "openness": {"processes": copy.deepcopy(processes)},
        "protocol": {
            "time_model": {"type": "rounds", "start": 0, "end": 2},
            "factors": copy.deepcopy(factors if factors is not None else _factors(*FACTOR_IDS)),
        },
    }
    if domain is not None:
        documents["domain"] = copy.deepcopy(domain)
    for name, value in documents.items():
        (package / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    return package


def _issues(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    factors: list[dict[str, Any]] | None = None,
    domain: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    from genesis.elicitation import (
        WorkflowRegistry,
        guided_needs_study_code_issues,
        known_checklist_ids,
    )

    workflow = WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        "three-layer-study"
    )
    stage = workflow.stage("openness")
    package = _write(root, processes, factors=factors, domain=domain)
    return guided_needs_study_code_issues(package, workflow=workflow, stage=stage)


def _messages(issues: list[dict[str, Any]]) -> dict[str, str]:
    """Each refused process's message, keyed by the process id in its pointer."""
    out: dict[str, str] = {}
    for issue in issues:
        assert issue["code"] == GUIDED, issue
        pid = str(issue["json_pointer"]).split("/")[3]
        out[pid] = str(issue["message"])
    return out


def _tail(message: str) -> str:
    """What follows the remedy sentence; the prefix is today's text (criterion 7)."""
    index = message.index(REMEDY_END) + len(REMEDY_END)
    return message[index:]


def _named(message: str, candidates: tuple[str, ...] = FACTOR_IDS) -> set[str]:
    tail = _tail(message)
    return {
        factor
        for factor in candidates
        if re.search(rf"(?<![\w-]){re.escape(factor)}(?![\w-])", tail)
    }


def _assert_names(
    message: str,
    pid: str,
    reason: str,
    expected: set[str],
    candidates: tuple[str, ...] = FACTOR_IDS,
) -> None:
    today = _today(pid, reason)
    if not expected:
        assert message == today, message
        return
    assert message.startswith(today), message
    tail = message[len(today) :]
    assert tail.strip(), message
    for factor in expected:
        count = len(re.findall(rf"(?<![\w-]){re.escape(factor)}(?![\w-])", tail))
        assert count == 1, (factor, count, message)
    assert _named(message, candidates) == expected, message
    assert "guided path" in tail.lower(), message


# --- criterion 1: stated factors and the paths that read them ----------------------


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        ("condition.factors.tone", {"tone"}),
        ("condition.factors.tone.level", {"tone"}),
        ("condition.factors", {"tone", "audience"}),
        ("condition", {"tone", "audience"}),
        ("condition.factors.tones", set()),
        ("condition.factors.ton", set()),
        ("condition.factor.tone", set()),
        ("condition.factors.undeclared", set()),
    ],
    ids=[
        "exact",
        "descendant",
        "all-factors",
        "whole-condition",
        "near-prefix-longer",
        "near-prefix-shorter",
        "misspelled-root",
        "undeclared-factor",
    ],
)
def test_a_path_reads_a_stated_factor_by_the_factor_unread_terms(
    tmp_path: Path, read: str, expected: set[str]
) -> None:
    issues = _issues(tmp_path, [_computational("settle", parameters={"reads_condition": [read]})])
    assert len(issues) == 1, issues
    message = _messages(issues)["settle"]
    _assert_names(
        message, "settle", COMPUTATIONAL_REASON, expected, ("tone", "audience", "undeclared")
    )


def test_a_factor_not_under_protocol_factors_is_not_named(tmp_path: Path) -> None:
    """Only an entry of /protocol/factors is stated."""
    issues = _issues(
        tmp_path,
        [_computational("settle", parameters={"reads_condition": ["condition.factors.tone"]})],
        factors=_factors("audience"),
    )
    message = _messages(issues)["settle"]
    assert message == _today("settle", COMPUTATIONAL_REASON), message


# --- criterion 2: a process's own trigger and executor parameters -------------------


def test_a_condition_trigger_read_belongs_to_its_process(tmp_path: Path) -> None:
    process = _computational(
        "settle", trigger={"type": "condition", "predicate": {"all": [_when("tone")]}}
    )
    message = _messages(_issues(tmp_path, [process]))["settle"]
    _assert_names(message, "settle", COMPUTATIONAL_REASON, {"tone"})


def test_a_nested_executor_parameter_read_belongs_to_its_process(tmp_path: Path) -> None:
    process = _stochastic(
        "sample-pairs",
        parameters={"config": {"gates": [{"when": {"not": _when("audience")}}]}},
    )
    message = _messages(_issues(tmp_path, [process]))["sample-pairs"]
    _assert_names(message, "sample-pairs", STOCHASTIC_REASON, {"audience"})


def test_reads_condition_on_a_marked_executor_belongs_to_its_process(tmp_path: Path) -> None:
    process = _marked("rank", parameters={"reads_condition": ["condition.factors.tone"]})
    message = _messages(_issues(tmp_path, [process]))["rank"]
    _assert_names(message, "rank", MARKED_REASON, {"tone"})


def test_a_read_is_attributed_to_its_own_process_only(tmp_path: Path) -> None:
    issues = _issues(
        tmp_path,
        [
            _computational("first", parameters={"reads_condition": ["condition.factors.tone"]}),
            _computational("second"),
        ],
    )
    messages = _messages(issues)
    _assert_names(messages["first"], "first", COMPUTATIONAL_REASON, {"tone"})
    _assert_names(messages["second"], "second", COMPUTATIONAL_REASON, set())


# --- criterion 3: measurement_use when ---------------------------------------------


def test_a_use_declared_by_a_non_measurement_belongs_to_the_declarer(tmp_path: Path) -> None:
    issues = _issues(
        tmp_path,
        [
            _measurement("detect"),
            _computational(
                "settle",
                inputs=["detect-assessment"],
                measurement_use=[_use("detect", "tone")],
            ),
        ],
    )
    messages = _messages(issues)
    assert set(messages) == {"settle"}
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, {"tone"})


@pytest.mark.parametrize(
    "reference",
    ["detect", "detect-assessment"],
    ids=["by-process-id", "by-artifact-type"],
)
def test_a_use_declared_by_a_measurement_belongs_to_its_consumers(
    tmp_path: Path, reference: str
) -> None:
    issues = _issues(
        tmp_path,
        [
            _measurement("detect", measurement_use=[_use("detect", "tone")]),
            _computational("settle", inputs=[reference]),
            _marked("rank", inputs=[reference]),
            _computational("unrelated"),
        ],
    )
    messages = _messages(issues)
    assert set(messages) == {"settle", "rank", "unrelated"}
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, {"tone"})
    _assert_names(messages["rank"], "rank", MARKED_REASON, {"tone"})
    _assert_names(messages["unrelated"], "unrelated", COMPUTATIONAL_REASON, set())


def test_a_measurement_use_with_a_buildable_consumer_names_nothing(tmp_path: Path) -> None:
    """A consumer the guided path builds is a reader too, so the factor is not named."""
    issues = _issues(
        tmp_path,
        [
            _measurement("detect", measurement_use=[_use("detect", "tone")]),
            _computational("settle", inputs=["detect-assessment"]),
            {
                "id": "publish",
                "executor": {"mode": "recorded_artifact"},
                "context_policy": "public",
                "inputs": ["detect"],
            },
        ],
    )
    messages = _messages(issues)
    assert set(messages) == {"settle"}
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, set())


def test_a_measurement_use_without_a_consumer_stays_with_a_buildable_measurement(
    tmp_path: Path,
) -> None:
    issues = _issues(
        tmp_path,
        [
            _measurement("detect", measurement_use=[_use("detect", "tone")]),
            _computational("settle", parameters={"reads_condition": ["condition.factors.tone"]}),
        ],
    )
    messages = _messages(issues)
    assert set(messages) == {"settle"}
    # The measurement keeps the read and the guided path builds it.
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, set())


def test_a_measurement_use_without_a_consumer_stays_with_a_refused_measurement(
    tmp_path: Path,
) -> None:
    issues = _issues(
        tmp_path,
        [_measurement("detect", mode="computational", measurement_use=[_use("detect", "tone")])],
    )
    messages = _messages(issues)
    assert set(messages) == {"detect"}
    _assert_names(messages["detect"], "detect", COMPUTATIONAL_REASON, {"tone"})


def test_a_measurement_consumer_does_not_take_the_read(tmp_path: Path) -> None:
    """Only a non-measurement consumer takes the read; a measurement one leaves it."""
    issues = _issues(
        tmp_path,
        [
            _measurement("detect", measurement_use=[_use("detect", "tone")]),
            _measurement("audit", mode="computational", inputs=["detect-assessment"]),
        ],
    )
    messages = _messages(issues)
    assert set(messages) == {"audit"}
    # The read stays with 'detect', which is built, so 'audit' names nothing.
    _assert_names(messages["audit"], "audit", COMPUTATIONAL_REASON, set())


# --- criterion 4: a domain read is a buildable reader ------------------------------

DOMAIN_READS = {
    "visibility-allow": {"visibility": [{"id": "ctx", "allow": ["condition.factors.tone"]}]},
    "visibility-available-when-inline": {
        "visibility": [
            {"id": "ctx", "allow": ["counter"], "available_when": {"counter": _when("tone")}}
        ]
    },
    "visibility-available-when-nested": {
        "visibility": [
            {
                "id": "ctx",
                "allow": ["counter"],
                "available_when": {"counter": {"predicate": {"any": [_when("tone")]}}},
            }
        ]
    },
    "availability-inline": {"availability": [{"path": "counter", "available_when": _when("tone")}]},
    "availability-nested": {
        "availability": [
            {"path": "counter", "available_when": {"predicate": {"not": _when("tone")}}}
        ]
    },
}


@pytest.mark.parametrize("site", sorted(DOMAIN_READS))
def test_a_factor_read_in_the_domain_is_never_named(tmp_path: Path, site: str) -> None:
    issues = _issues(
        tmp_path,
        [
            _computational(
                "settle",
                parameters={
                    "reads_condition": ["condition.factors.tone", "condition.factors.audience"]
                },
            )
        ],
        domain=DOMAIN_READS[site],
    )
    message = _messages(issues)["settle"]
    # 'audience' has only the refused reader; 'tone' is read by the domain too.
    _assert_names(message, "settle", COMPUTATIONAL_REASON, {"audience"})


# --- criterion 5: every factor, on every refused reader ----------------------------


def test_every_refused_reader_names_every_qualifying_factor_once(tmp_path: Path) -> None:
    reads = ["condition.factors.tone", "condition.factors.audience", "condition.factors.tone"]
    issues = _issues(
        tmp_path,
        [
            _computational(
                "settle",
                parameters={"reads_condition": reads},
                trigger={"type": "condition", "predicate": _when("tone")},
            ),
            _marked("rank", parameters={"reads_condition": ["condition.factors.tone"]}),
        ],
    )
    messages = _messages(issues)
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, {"tone", "audience"})
    _assert_names(messages["rank"], "rank", MARKED_REASON, {"tone"})


def test_the_factor_sentence_is_one_fixed_phrase(tmp_path: Path) -> None:
    """Two refusals naming one factor each differ only in the factor id."""
    issues = _issues(
        tmp_path,
        [
            _computational("settle", parameters={"reads_condition": ["condition.factors.tone"]}),
            _stochastic("sample", parameters={"reads_condition": ["condition.factors.audience"]}),
        ],
    )
    messages = _messages(issues)
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, {"tone"})
    _assert_names(messages["sample"], "sample", STOCHASTIC_REASON, {"audience"})
    first = _tail(messages["settle"]).replace("tone", "<factor>")
    second = _tail(messages["sample"]).replace("audience", "<factor>")
    assert first == second, (first, second)


# --- criterion 6: factors that are not named ---------------------------------------


def test_an_unread_factor_is_not_named(tmp_path: Path) -> None:
    issues = _issues(tmp_path, [_computational("settle"), _marked("rank")])
    messages = _messages(issues)
    assert messages == {
        "settle": _today("settle", COMPUTATIONAL_REASON),
        "rank": _today("rank", MARKED_REASON),
    }


def test_a_factor_with_a_buildable_process_reader_is_not_named(tmp_path: Path) -> None:
    issues = _issues(
        tmp_path,
        [
            _computational(
                "settle",
                parameters={
                    "reads_condition": ["condition.factors.tone", "condition.factors.audience"]
                },
            ),
            _rule("gate", "tone"),
        ],
    )
    messages = _messages(issues)
    assert set(messages) == {"settle"}
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, {"audience"})


# --- criterion 7: the rest of the refusal is today's --------------------------------


def test_the_other_fields_and_the_refused_set_are_today_s(tmp_path: Path) -> None:
    processes = [
        _computational("settle", parameters={"reads_condition": ["condition.factors.tone"]}),
        _stochastic("sample"),
        _marked("rank", outputs=[{"artifact_type": "ranking", "schema_ref": "ranking-schema"}]),
        {
            "id": "inert",
            "executor": {"mode": "deterministic"},
            "context_policy": "public",
            "state_effects": [{"field": "counter", "op": "set"}],
        },
        {"id": "bare", "executor": {"mode": "deterministic"}, "context_policy": "public"},
        _rule("gate", "audience"),
        {"id": "write", "executor": {"mode": "generative"}, "context_policy": "public"},
    ]
    issues = _issues(tmp_path, processes)
    assert [issue["json_pointer"] for issue in issues] == [
        f"/openness/processes/{pid}/executor" for pid in ("settle", "sample", "rank", "inert")
    ]
    for issue in issues:
        pid = str(issue["json_pointer"]).split("/")[3]
        assert set(issue) >= {"code", "severity", "source_file", "json_pointer", "path", "message"}
        assert issue["code"] == GUIDED
        assert issue["severity"] == "error"
        assert issue["source_file"] == "openness.yaml"
        assert issue["path"] == f"openness.processes.{pid}.executor"
    messages = _messages(issues)
    _assert_names(messages["settle"], "settle", COMPUTATIONAL_REASON, {"tone"})
    _assert_names(messages["sample"], "sample", STOCHASTIC_REASON, set())
    _assert_names(messages["rank"], "rank", MARKED_REASON, set())
    inert_reason = (
        "its unmarked deterministic executor produces nothing for the declared state effects"
    )
    _assert_names(messages["inert"], "inert", inert_reason, set())


# --- criterion 8: the recorded clickbait case (finding BE) --------------------------

RECORDED_FACTORS = [
    {"id": "governance", "levels": ["none", "sanction"]},
    {"id": "peer-visibility", "levels": ["hidden", "shown"]},
]
RECORDED_IDS = ("governance", "peer-visibility")


def _recorded_processes(*, leaderboard_reads: bool) -> list[dict[str, Any]]:
    leaderboard_parameters: dict[str, Any] = {"function": "platform:compute_leaderboard"}
    if leaderboard_reads:
        leaderboard_parameters["reads_condition"] = ["condition.factors.peer-visibility"]
    return [
        {
            "id": "write-article",
            "executor": {"mode": "generative", "model_profile": "assistant"},
            "context_policy": "creator-context",
            "outputs": [{"artifact_type": "article", "schema_ref": "article-schema"}],
        },
        {
            "id": "detect-clickbait",
            "measurement": True,
            "executor": {"mode": "semantic-evaluator", "model_profile": "assistant"},
            "context_policy": "evaluator-context",
            "inputs": ["article"],
            "outputs": [
                {"artifact_type": "clickbait-assessment", "schema_ref": "assessment-schema"}
            ],
            "measurement_use": [
                {
                    "source": "detect-clickbait",
                    "rationale": "The detector's score drives sanctions under governance.",
                    "when": {
                        "path": "condition.factors.governance",
                        "op": "eq",
                        "value": "sanction",
                    },
                }
            ],
        },
        {
            "id": "settle-round",
            "executor": {
                "mode": "computational",
                "parameters": {"function": "platform:settle_round"},
            },
            "context_policy": "platform-context",
            "inputs": ["article", "clickbait-assessment"],
        },
        {
            "id": "compute-leaderboard",
            "executor": {"mode": "computational", "parameters": leaderboard_parameters},
            "context_policy": "platform-context",
        },
    ]


def test_the_recorded_case_names_governance_on_settle_round(tmp_path: Path) -> None:
    issues = _issues(
        tmp_path, _recorded_processes(leaderboard_reads=False), factors=RECORDED_FACTORS
    )
    messages = _messages(issues)
    assert set(messages) == {"settle-round", "compute-leaderboard"}
    _assert_names(
        messages["settle-round"], "settle-round", COMPUTATIONAL_REASON, {"governance"}, RECORDED_IDS
    )
    _assert_names(
        messages["compute-leaderboard"],
        "compute-leaderboard",
        COMPUTATIONAL_REASON,
        set(),
        RECORDED_IDS,
    )


def test_the_recorded_case_names_peer_visibility_once_the_leaderboard_declares_it(
    tmp_path: Path,
) -> None:
    issues = _issues(
        tmp_path, _recorded_processes(leaderboard_reads=True), factors=RECORDED_FACTORS
    )
    messages = _messages(issues)
    assert set(messages) == {"settle-round", "compute-leaderboard"}
    _assert_names(
        messages["settle-round"], "settle-round", COMPUTATIONAL_REASON, {"governance"}, RECORDED_IDS
    )
    _assert_names(
        messages["compute-leaderboard"],
        "compute-leaderboard",
        COMPUTATIONAL_REASON,
        {"peer-visibility"},
        RECORDED_IDS,
    )


# --- scripted guided service (after tests/test_guided_scope_stated.py) --------------

SERVICE_FACTORS = [
    {"id": "tone", "levels": ["calm", "urgent"]},
    {"id": "audience", "levels": ["narrow", "broad"]},
]

STAGE_DECISIONS = {
    "study-foundation": ("focal-question", "simulation-boundary", "comparison-objective"),
    "openness": (
        "open-processes",
        "actors-and-triggers",
        "information-context",
        "outputs-and-consumers",
        "executor-bindings",
        "trace-and-retry",
    ),
    "theory": (
        "theoretical-functions",
        "process-mappings",
        "causal-relations",
        "feedback-and-delays",
        "theoretical-observables",
    ),
    "domain": (
        "actors-and-population",
        "process-state",
        "artifacts-and-lifecycle",
        "visibility-and-availability",
        "updates-and-mechanisms",
        "initialization-and-provenance",
    ),
    "experiment-design": (
        "time-and-termination",
        "conditions-and-interventions",
        "randomness-and-matching",
        "model-and-schema-freezing",
        "outcome-plan",
    ),
}

BUILDABLE = [
    {"id": "compose-message", "executor": {"mode": "deterministic"}, "context_policy": "public"}
]

# The openness processes the scripted assistant drafts; a test replaces them.
SCRIPT: dict[str, list[dict[str, Any]]] = {"openness": BUILDABLE}


def _stage_patches() -> dict[str, list[dict[str, Any]]]:
    return {
        "study-foundation": [
            {"op": "replace", "path": "/study/title", "value": "Factor study"},
            {"op": "replace", "path": "/study/description", "value": "Approved description."},
            {"op": "add", "path": "/protocol/factors", "value": copy.deepcopy(SERVICE_FACTORS)},
        ],
        "openness": [
            {
                "op": "replace",
                "path": "/openness/processes",
                "value": copy.deepcopy(SCRIPT["openness"]),
            }
        ],
    }


def _evaluation_stage(prompt: str) -> str:
    match = re.search(r"## Current stage\n.* — ([a-z0-9-]+)", prompt)
    return match.group(1) if match else "study-foundation"


def _pending_turn(prompt: str) -> int:
    match = re.search(r"Pending researcher turn: (\d+)", prompt)
    return int(match.group(1)) if match else 1


class _ScriptedProvider:
    provider = "scripted"

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: Any) -> ProviderResponse:
        prompt = request.prompt
        if "Evaluate the researcher's most recent answer" in prompt:
            stage_id = _evaluation_stage(prompt)
            pending_turn = _pending_turn(prompt)
            text = _json.dumps(
                {
                    "status": "ready_to_draft",
                    "summary": "Stage settled.",
                    "evidence": [{"claim": "Accepted.", "source_turns": [pending_turn]}],
                    "decision_coverage": [
                        {
                            "decision_id": decision_id,
                            "status": "covered",
                            "evidence_turns": [pending_turn],
                        }
                        for decision_id in STAGE_DECISIONS[stage_id]
                    ],
                    "ambiguities": [],
                }
            )
        else:
            base_version = 1
            base_match = re.search(r"Base specification version: (\d+)", prompt)
            if base_match:
                base_version = int(base_match.group(1))
            stage_id = "study-foundation"
            match = re.search(r"Stage: .*\((.*)\)", prompt)
            if match:
                stage_id = match.group(1)
            operations = _stage_patches().get(stage_id, [])
            text = _json.dumps(
                {
                    "stage_id": stage_id,
                    "base_specification_version": base_version,
                    "operations": operations,
                    "evidence": [
                        {"target": operation["path"], "source_turns": [1]}
                        for operation in operations
                    ],
                    "assumptions": [],
                    "unresolved_questions": [],
                    "affected_checklist_items": [],
                }
            )
        return ProviderResponse(text, self.provider, "m", "req-1", parsed=_json.loads(text))


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _ScriptedProvider)
    monkeypatch.setitem(SCRIPT, "openness", copy.deepcopy(BUILDABLE))
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": "stage-study", "title": "Start", "description": "draft"})
    try:
        yield genesis
    finally:
        genesis.close()


def _start(service: GenesisService) -> str:
    session = service.start_elicitation(
        {
            "specification_id": "stage-study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    return str(session["session_id"])


def _answer(service: GenesisService, sid: str) -> None:
    service.submit_elicitation_message(sid, "An answer.")


def _draft_and_approve(service: GenesisService, sid: str) -> dict[str, Any]:
    service.draft_elicitation(sid)
    service.preview_elicitation_stage(sid)
    return service.approve_elicitation_stage(sid, approved_by="researcher")


def _guided_messages(service: GenesisService, sid: str) -> dict[str, str]:
    preview = service.preview_elicitation_stage(sid)["pending_preview"]
    out: dict[str, str] = {}
    for error in preview["validation"]["errors"]:
        if error.get("code") != GUIDED:
            continue
        match = re.match(r"process '([^']+)'", str(error["message"]))
        assert match, error
        out[match.group(1)] = str(error["message"])
    return out


def _refusal(service: GenesisService, sid: str) -> str:
    with pytest.raises(ValueError) as raised:
        service.approve_elicitation_stage(sid, approved_by="researcher")
    return str(raised.value)


SERVICE_IDS = ("tone", "audience")


def _service_processes() -> list[dict[str, Any]]:
    return [
        _computational(
            "settle-market",
            parameters={
                "reads_condition": ["condition.factors.tone", "condition.factors.audience"]
            },
        ),
        _marked("rank-posts", parameters={"reads_condition": ["condition.factors.tone"]}),
        _stochastic("pair-readers"),
    ]


def _expected_service_names() -> dict[str, tuple[str, set[str]]]:
    return {
        "settle-market": (COMPUTATIONAL_REASON, {"tone", "audience"}),
        "rank-posts": (MARKED_REASON, {"tone"}),
        "pair-readers": (STOCHASTIC_REASON, set()),
    }


# --- criterion 9: the fresh preview and the unchanged re-approval agree ------------


def test_the_preview_and_the_unchanged_reapproval_report_the_same_messages(
    service: GenesisService,
) -> None:
    # The fresh preview of a drafted openness stage.
    SCRIPT["openness"] = _service_processes()
    sid = _start(service)
    _answer(service, sid)
    _draft_and_approve(service, sid)
    assert service.get_elicitation(sid)["current_stage"] == "openness"
    _answer(service, sid)
    service.draft_elicitation(sid)
    previewed = _guided_messages(service, sid)
    assert set(previewed) == set(_expected_service_names())
    for pid, (reason, names) in _expected_service_names().items():
        _assert_names(previewed[pid], pid, reason, names, SERVICE_IDS)
    fresh_refusal = _refusal(service, sid)
    for message in previewed.values():
        assert message in fresh_refusal, fresh_refusal

    # The unchanged re-approval of a marked openness stage, over the same processes.
    SCRIPT["openness"] = copy.deepcopy(BUILDABLE)
    service.draft_elicitation(sid)
    service.preview_elicitation_stage(sid)
    approved = service.approve_elicitation_stage(sid, approved_by="researcher")
    assert approved["current_stage"] == "theory"
    service.reopen_elicitation_stage(sid, "study-foundation")
    _answer(service, sid)
    _draft_and_approve(service, sid)
    session = service.get_elicitation(sid)
    assert session["current_stage"] == "openness"
    assert session["stages"]["openness"]["status"] == "needs_review"
    assert service._elicitation_engine.require_session(sid).pending_patch is None
    openness = service._specification_dir("stage-study") / "openness.yaml"
    document = yaml.safe_load(openness.read_text())
    document["processes"] = _service_processes()
    openness.write_text(yaml.safe_dump(document, sort_keys=False))
    refusal = _refusal(service, sid)
    assert refusal.startswith("SPECIFICATION_INVALID"), refusal
    for message in previewed.values():
        assert message in refusal, (message, refusal)
    assert service.get_elicitation(sid)["current_stage"] == "openness"


# --- criterion 10: the 2.0 openness drafting line ----------------------------------


def _normalised(text: str) -> str:
    text = text.replace("`", "").replace("*", "")
    return re.sub(r"\s+", " ", text).lower()


def _openness_instructions_2_0() -> str:
    from genesis.elicitation import WorkflowRegistry, known_checklist_ids

    workflow = WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        "three-layer-study", "2.0"
    )
    return str(workflow.stage("openness").instructions)


def test_the_2_0_openness_text_states_the_reads_condition_line_once() -> None:
    text = _normalised(_openness_instructions_2_0())
    assert text == _normalised(yaml.safe_load(OPENNESS_2_0.read_text())["instructions"])
    assert text.count("parameters.reads_condition") == 1, text
    for phrase in (
        "computational",
        "stochastic",
        "condition.factors.",
        "/protocol/factors",
    ):
        assert phrase in text, phrase
    # One statement: the sentence holding the rule names each code-bound mode a
    # session can draft. Since #449 that is computational and stochastic only:
    # the sentence no longer offers supplied_at_run_time as a way to draft code.
    sentence = next(
        part for part in re.split(r"(?<=\.)\s", text) if "parameters.reads_condition" in part
    )
    for phrase in ("computational", "stochastic", "condition.factors."):
        assert phrase in sentence, (phrase, sentence)
    assert "supplied_at_run_time" not in sentence, sentence


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_kept_1_0_package_is_unchanged() -> None:
    recorded: dict[str, str] = _json.loads(SHA_FIXTURE.read_text())["files"]
    assert recorded
    for relative, digest in recorded.items():
        assert _sha256(KEPT_1_0 / relative) == digest, relative
    kept = yaml.safe_load((KEPT_1_0 / "stages" / "10-openness.yaml").read_text())
    assert "reads_condition" not in kept["instructions"]


# --- criterion 11: a scripted reply that follows the line, end to end ---------------


def test_a_drafted_reads_condition_reaches_the_preview_refusal(service: GenesisService) -> None:
    drafted = [
        _computational(
            "settle-market", parameters={"reads_condition": ["condition.factors.audience"]}
        ),
        {
            "id": "compose-message",
            "executor": {"mode": "deterministic"},
            "context_policy": "public",
        },
    ]
    SCRIPT["openness"] = drafted
    sid = _start(service)
    _answer(service, sid)
    _draft_and_approve(service, sid)
    assert service.get_elicitation(sid)["current_stage"] == "openness"
    _answer(service, sid)
    service.draft_elicitation(sid)
    stored = service._elicitation_engine.require_session(sid).pending_patch
    assert stored is not None, "the real draft path did not accept the scripted reply"
    accepted = stored["operations"][0]["value"]
    settle = next(process for process in accepted if process["id"] == "settle-market")
    assert settle["executor"]["parameters"]["reads_condition"] == ["condition.factors.audience"]
    messages = _guided_messages(service, sid)
    assert set(messages) == {"settle-market"}
    _assert_names(
        messages["settle-market"], "settle-market", COMPUTATIONAL_REASON, {"audience"}, SERVICE_IDS
    )


# --- criterion 12: README Part 2 ----------------------------------------------------


def test_readme_part_2_describes_the_factor_names_and_reads_condition() -> None:
    text = README.read_text()
    part_2 = text[text.index("# Part 2 — Instructions for a human researcher") :]
    paragraph = next(
        line
        for line in part_2.splitlines()
        if "At the openness stage, approval also refuses any process" in line
    )
    normalised = _normalised(paragraph)
    assert "reads_condition" in normalised, paragraph
    assert "factor" in normalised, paragraph
    assert (
        "/protocol/factors" in normalised
        or "stated" in normalised
        or "study foundation" in normalised
    ), paragraph
