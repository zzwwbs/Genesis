"""Clickbait v6's settle, split into three aggregates and package code, as declared (#423).

In the copy ``tests/fixtures/clickbait_v6_operations/``, v6's ``settle`` is
split into the whole-round operations process ``settle-aggregate`` (three
``aggregate`` steps over ``reader-response``, written to the carrier states
``item-counts``, ``follow-counts`` and ``unfollow-counts``) and the whole-round
package-code process ``settle-apply``, which turns the carriers into
``article-performance``, ``revenue`` and ``settlements``.

This file holds the declaration criteria (1 to 5) and the direct call of
``settle_apply`` (criterion 6). The two runs and their comparison (criteria 7
to 12) live beside #421's in ``tests/test_clickbait_copy_matches_code.py``, so
that the two packages are run once and not once per file.

The entry points are the ones the Issue names: ``GenesisService.compile_study``,
the built ``processes.json`` and ``context_policies.json``, the copy's
``domain.yaml`` and ``code/declarations.yaml``, and a direct call of the copy's
``settle_apply``. Every name the slice adds is reached inside the test that
uses it, so the file collects on the base, where the split does not exist.
``tests/fixtures/clickbait_v6_operations/``, ``studies/`` and
``genesis-workspace/`` are private paths: every test here is skipped, with a
reason, when any of them is missing (criterion 14, shown by #421's scratch
probe, which runs this file too).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import shutil
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.test_clickbait_copy_matches_code import (
    COPY,
    SKIP_REASON,
    V6,
    _after,
    _code_reference,
    _declaration,
    _forget_loaded_package_modules,
    _ids,
    _ops,
    _plain,
    _source_processes,
    _source_yaml,
)

pytestmark = pytest.mark.skipif(SKIP_REASON is not None, reason=SKIP_REASON or "")

CARRIERS = ("item-counts", "follow-counts", "unfollow-counts")
SETTLE_WRITES = ("article-performance", "revenue", "settlements")
APPLY_STATES = {
    "item-counts",
    "follow-counts",
    "unfollow-counts",
    "articles",
    "feeds",
    "revenue",
    "article-performance",
}
RESPONSE_COUNTS = (
    "likes",
    "favourites",
    "comments",
    "reports",
    "read_throughs",
    "follows",
    "unfollows",
)


class Built:
    """The copy, compiled once in a workspace of its own. Nothing is run."""

    def __init__(self, root: Path) -> None:
        from genesis.service import GenesisService

        assert COPY.is_dir(), f"the copy {COPY} does not exist"
        self.source = root / "package"
        shutil.copytree(COPY, self.source)
        self.service = GenesisService(root)
        self.build = self.service.compile_study(self.source, "builds/ops")
        path = Path(self.build["path"])
        self.processes = {
            str(process["id"]): process
            for process in json.loads((path / "processes.json").read_text())
        }
        policies = json.loads((path / "context_policies.json").read_text())
        if isinstance(policies, list):
            policies = {str(policy["id"]): policy for policy in policies}
        self.policies: dict[str, Any] = policies

    def policy(self, process: str) -> dict[str, Any]:
        return _plain(self.policies[str(self.processes[process]["context_policy"])])


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Built]:
    before = set(sys.modules)
    patch = pytest.MonkeyPatch()
    patch.setenv("GENESIS_INTENT_CHECK", "0")
    opened: Built | None = None
    try:
        opened = Built(tmp_path_factory.mktemp("settle-built"))
        yield opened
    finally:
        if opened is not None:
            opened.service.close()
        patch.undo()
        _forget_loaded_package_modules(before)


def _last(path: Any) -> str:
    return str(path).split(".")[-1]


def _allowed(policy: Mapping[str, Any]) -> set[str]:
    return {_last(path) for path in policy.get("allow") or []}


def _effects(process: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [_plain(effect) for effect in process.get("state_effects") or []]


# === criterion 1: the copy compiles with settle split ===================================


def test_1_the_copy_compiles_with_settle_split_in_two(built: Built) -> None:
    assert built.build["study_id"] == "clickbait-2x2-v6"
    assert "settle" not in built.processes
    assert {"settle-aggregate", "settle-apply"} <= set(built.processes)
    assert "settle" not in _source_processes(COPY)
    assert _source_processes(COPY)["apply-responses"]["executor"]["parameters"]["entry_point"] == (
        "studies.clickbait_2x2:apply_responses"
    )


def test_1_reflect_runs_after_settle_apply_in_place_of_settle() -> None:
    v6 = _source_processes(V6)["reflect"]
    copied = _source_processes(COPY)["reflect"]
    assert "settle" in _after(v6)
    assert _after(copied) == [
        "settle-apply" if item == "settle" else item for item in _after(v6)
    ], copied.get("dependencies")
    expected = json.loads(json.dumps(v6))
    expected["dependencies"]["after"] = _after(copied)
    assert copied == expected


def test_1_the_domain_keeps_v6_and_renames_settles_updates_to_settle_apply() -> None:
    original = _source_yaml(V6, "domain.yaml")
    copied = _source_yaml(COPY, "domain.yaml")
    artifacts = {str(entry["id"]): entry for entry in copied["artifacts"]}
    assert artifacts["reader-response"]["lifecycle_scope"] == "run"
    for kind in ("states", "artifacts", "visibility"):
        found = [_plain(entry) for entry in copied[kind]]
        for entry in original[kind]:
            assert _plain(entry) in found, (kind, entry)
    updates = [_plain(entry) for entry in copied["updates"]]
    for state in SETTLE_WRITES:
        mine = [entry for entry in updates if entry.get("state") == state]
        assert mine == [{"declared_by": "settle-apply", "op": "set", "state": state}], mine
    assert not [entry for entry in updates if entry.get("declared_by") == "settle"], updates
    # Every other v6 update is kept, with the declared_by names #421 and this
    # slice split renamed to their new processes.
    renamed = {
        "distribute": "distribute-shape",
        "top-3-leaderboard": "leaderboard-project",
        "settle": "settle-apply",
    }
    for entry in original["updates"]:
        expected = _plain(entry)
        expected["declared_by"] = renamed.get(
            expected.get("declared_by"), expected.get("declared_by")
        )
        assert expected in updates, entry


# === criterion 2: settle-aggregate ======================================================


def test_2_settle_aggregate_is_a_whole_round_operations_process_over_reader_response(
    built: Built,
) -> None:
    v6 = _source_processes(V6)["settle"]
    process = built.processes["settle-aggregate"]
    assert process["executor"]["mode"] == "operations"
    assert not process.get("actors"), process.get("actors")
    assert _plain(process.get("trigger")) == v6["trigger"]
    assert {"respond-to-read", "detect-clickbait"} <= set(_after(process)), process.get(
        "dependencies"
    )
    assert _ids(process.get("inputs")) == ["reader-response"], process.get("inputs")
    source = _source_processes(COPY)["settle-aggregate"]
    assert _ids(source.get("inputs")) == ["reader-response"], source.get("inputs")


def _without_ids(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in op.items() if key != "id"} for op in operations]


def test_2_settle_aggregate_is_exactly_three_aggregates_into_the_carriers(built: Built) -> None:
    operations = _without_ids(_ops(built.processes["settle-aggregate"]))
    assert operations == [
        {
            "op": "aggregate",
            "from": "artifacts.reader-response",
            "group_by": "article_id",
            "aggregates": [
                {"name": "clicks", "op": "count"},
                {"name": "likes", "op": "sum", "field": "liked"},
                {"name": "favourites", "op": "sum", "field": "favourited"},
                {"name": "comments", "op": "sum", "field": "commented"},
                {"name": "reports", "op": "sum", "field": "reported"},
                {"name": "read_throughs", "op": "sum", "field": "read_through"},
            ],
            "writes": [{"state": "item-counts", "op": "set"}],
        },
        {
            "op": "aggregate",
            "from": "artifacts.reader-response",
            "where": {"path": "record.follow_action", "op": "eq", "value": "follow"},
            "group_by": "article_id",
            "aggregates": [{"name": "follows", "op": "count"}],
            "writes": [{"state": "follow-counts", "op": "set"}],
        },
        {
            "op": "aggregate",
            "from": "artifacts.reader-response",
            "where": {"path": "record.follow_action", "op": "eq", "value": "unfollow"},
            "group_by": "article_id",
            "aggregates": [{"name": "unfollows", "op": "count"}],
            "writes": [{"state": "unfollow-counts", "op": "set"}],
        },
    ]


def test_2_settle_aggregates_policy_admits_its_inputs_unscoped_and_nothing_else(
    built: Built,
) -> None:
    policy = built.policy("settle-aggregate")
    allowed = _allowed(policy)
    assert allowed, policy
    assert allowed <= {"inputs", "reader-response"}, policy
    for key in policy.get("scope") or {}:
        assert _last(key) not in {"inputs", "reader-response"}, policy


# === criterion 3: settle-apply ==========================================================


def test_3_settle_apply_is_whole_round_package_code_after_settle_aggregate(
    built: Built,
) -> None:
    v6 = _source_processes(V6)["settle"]
    process = built.processes["settle-apply"]
    assert process["executor"]["mode"] == "computational"
    assert _code_reference(process) == "package:clickbait_rules:settle_apply"
    assert not process.get("actors"), process.get("actors")
    assert _plain(process.get("trigger")) == v6["trigger"]
    assert "settle-aggregate" in _after(process), process.get("dependencies")
    inputs = _ids(process.get("inputs"))
    assert "detection-result" in inputs, inputs
    assert "reader-response" not in inputs, inputs
    assert _plain(process.get("measurement_use")) == v6["measurement_use"]
    effects = _effects(process)
    assert sorted(effect["field"] for effect in effects) == sorted(SETTLE_WRITES), effects
    assert all(effect.get("op") == "set" for effect in effects), effects


# === criterion 4: settle-apply's read boundary ==========================================


def test_4_settle_applys_policy_admits_the_carriers_and_not_responses_or_settlements(
    built: Built,
) -> None:
    policy = built.policy("settle-apply")
    allowed = _allowed(policy)
    assert "inputs" in allowed, policy
    assert allowed - {"inputs"} <= APPLY_STATES, policy
    assert {"item-counts", "follow-counts", "unfollow-counts"} <= allowed, policy
    assert "reader-response" not in allowed, policy
    assert "settlements" not in allowed, policy


def test_4_settle_applys_declaration_reads_seven_states_detection_and_the_factor() -> None:
    entry = _declaration(COPY, "settle_apply")
    reads = entry.get("reads") or {}
    assert set(reads.get("states") or []) == APPLY_STATES, entry
    assert list(reads.get("artifacts") or []) == ["detection-result"], entry
    condition = [_last(path) for path in reads.get("condition") or []]
    assert condition == ["governance"], entry
    writes = entry.get("writes") or {}
    assert sorted(writes.get("states") or []) == sorted(SETTLE_WRITES), entry
    assert not writes.get("artifacts"), entry
    assert not entry.get("draws_random"), entry
    assert "reader-response" not in json.dumps(reads), entry
    assert "settlements" not in (reads.get("states") or []), entry


# === criterion 5: the leaderboard's order and the carrier states =======================


def test_5_leaderboard_rank_runs_after_settle_apply(built: Built) -> None:
    v6 = _source_processes(V6)["top-3-leaderboard"]
    source = _source_processes(COPY)["leaderboard-rank"]
    assert _after(source) == ["settle-apply" if item == "settle" else item for item in _after(v6)]
    assert "settle" not in _after(built.processes["leaderboard-rank"])
    assert "settle-apply" in _after(built.processes["leaderboard-rank"])


def test_5_the_domain_declares_the_three_carriers_as_empty_arrays() -> None:
    domain = _source_yaml(COPY, "domain.yaml")
    states = {str(entry["id"]): entry for entry in domain["states"]}
    for carrier in CARRIERS:
        assert carrier in states, carrier
        assert states[carrier]["value_type"] == "array", states[carrier]
        assert states[carrier]["initial"] == [], states[carrier]
        declared = [entry for entry in domain["updates"] if entry.get("state") == carrier]
        assert [entry.get("declared_by") for entry in declared] == ["settle-aggregate"], declared
        assert [entry.get("op") for entry in declared] == ["set"], declared


# === criterion 6: settle_apply reads the carriers and keeps the sanction ===============

PHASE_ARTICLES = ("w1", "w2")
COUNTED = "a-{phase}-w1"
UNCOUNTED = "a-{phase}-w2"


def _load_rules() -> Any:
    path = COPY / "code" / "clickbait_rules.py"
    name = "clickbait_rules_under_test_423"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _settle_directly(built: Built, *, phase: int, governance: str) -> dict[str, dict[str, Any]]:
    """``settle_apply`` called with carriers and a detection result, and no response."""
    from genesis.runtime import ContextEngine, ProcessInvocation

    counted = COUNTED.format(phase=phase)
    articles = [
        {
            "id": f"a-{phase}-{creator}",
            "creator_id": creator,
            "phase": phase,
            "track": "health",
            "title": f"title {creator}",
            "body": f"body {creator}",
        }
        for creator in PHASE_ARTICLES
    ]
    state = {
        "articles": articles,
        "feeds": {},
        "revenue": {},
        "article-performance": {},
        "item-counts": [
            {
                "key": counted,
                "clicks": 5,
                "likes": 2,
                "favourites": 1,
                "comments": 0,
                "reports": 3,
                "read_throughs": 4,
            }
        ],
        "follow-counts": [],
        "unfollow-counts": [],
    }
    inputs = {
        "detection-probe-1": {
            "artifact_type": "detection-result",
            "actors": [counted],
            "phase": phase,
            "value": {
                "article_id": counted,
                "rationale": "probe",
                "checks": {
                    "delivers_core_promise": False,
                    "exaggeration_beyond_body": True,
                    "omits_key_condition": True,
                },
                "score": 7,
            },
        }
    }
    condition = {
        "id": f"governance-{governance}-peer-visibility-high",
        "factors": {"governance": governance, "peer-visibility": "high"},
    }
    process = built.processes["settle-apply"]
    base = ProcessInvocation(
        "settle-probe-1",
        "probe-run",
        "settle-apply",
        actor_ids=(),
        phase=phase,
        inputs=inputs,
        condition=condition,
    )
    envelope = ContextEngine(built.policies).build(str(process["context_policy"]), base, state)
    invocation = dataclasses.replace(base, context=envelope)
    rules = _load_rules()
    try:
        result = rules.settle_apply(invocation)
    finally:
        sys.modules.pop("clickbait_rules_under_test_423", None)
    effects = {str(effect["field"]): _plain(effect) for effect in result.state_effects}
    assert set(effects) == set(SETTLE_WRITES), effects
    settled = effects["settlements"]["value"]
    rows = list(settled.values()) if isinstance(settled, Mapping) else list(settled)
    return {str(row["article_id"]): row for row in rows}


def test_6_settle_apply_counts_from_the_carrier_and_sanctions_from_round_21(
    built: Built,
) -> None:
    phase = 21
    rows = _settle_directly(built, phase=phase, governance="hidden-sanction")
    row = rows[COUNTED.format(phase=phase)]
    assert row["clicks"] == 5, row
    assert row["gross_revenue"] == 5.0, row
    assert row["actual_revenue"] == 2.5, row
    assert row["penalised"] is True, row
    assert (row["likes"], row["favourites"], row["reports"], row["read_throughs"]) == (
        2,
        1,
        3,
        4,
    ), row
    assert row["follows"] == 0 and row["unfollows"] == 0, row


@pytest.mark.parametrize(
    ("phase", "governance"),
    [(20, "hidden-sanction"), (21, "none")],
    ids=["before-onset", "no-governance"],
)
def test_6_settle_apply_does_not_sanction_before_the_onset_or_without_the_factor(
    built: Built, phase: int, governance: str
) -> None:
    rows = _settle_directly(built, phase=phase, governance=governance)
    row = rows[COUNTED.format(phase=phase)]
    assert row["clicks"] == 5, row
    assert row["gross_revenue"] == 5.0, row
    assert row["actual_revenue"] == 5.0, row
    assert row["penalised"] is False, row


def test_6_an_article_in_no_carrier_settles_with_zero_counts(built: Built) -> None:
    phase = 21
    rows = _settle_directly(built, phase=phase, governance="hidden-sanction")
    assert set(rows) == {f"a-{phase}-{creator}" for creator in PHASE_ARTICLES}, rows
    row = rows[UNCOUNTED.format(phase=phase)]
    assert row["clicks"] == 0, row
    for count in RESPONSE_COUNTS:
        assert row[count] == 0, (count, row)
    assert row["gross_revenue"] == 0.0 and row["actual_revenue"] == 0.0, row
