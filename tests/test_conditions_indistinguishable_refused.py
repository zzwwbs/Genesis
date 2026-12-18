"""Two conditions the study cannot tell apart are one study run twice.

Finding J of the 2026-12-02 guided recheck: the first experiment-design draft
declared the factor ``warning-timing`` (early, late), the preview refused it
with ``FACTOR_UNREAD``, and the redraft swapped the factor for the bare
conditions ``early`` and ``late``. That compiled clean, and both cells would
have run the same study.

A condition reaches the engine only through what the study reads of it, at the
sites ``FACTOR_UNREAD`` scans: a condition trigger, a measurement use's
``when``, an executor parameter, a visibility ``allow`` entry or
``available_when`` rule, and a domain ``availability`` rule. Two conditions are
indistinguishable when every ``condition`` path read there resolves to the same
value in both, and compile refuses them with ``CONDITIONS_INDISTINGUISHABLE``.

Every test here goes through ``StudyCompiler.compile``, the entry point the
preview and the stage approval call.
"""

from __future__ import annotations

import copy
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue

CODE = "CONDITIONS_INDISTINGUISHABLE"

# The minimal package of tests/test_factor_unread_refused.py, copied rather than
# imported so these tests do not lean on a sibling module's private helper.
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
Spec = dict[str, dict[str, Any]]
Mutation = Callable[[Spec], None]


def _package(tmp: Path, mutate: Mutation | None) -> Path:
    spec = copy.deepcopy(BASE)
    if mutate:
        mutate(spec)
    source = tmp / "pkg"
    if source.exists():
        shutil.rmtree(source)
    source.mkdir()
    for name, body in spec.items():
        document = {"schema_version": "1.0", "study_id": "probe", **body}
        (source / f"{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    return source


def _compile(tmp: Path, mutate: Mutation | None) -> tuple[Any, list[Any]]:
    """The build, or None with the issues compilation refused with."""
    build_dir = tmp / "build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    try:
        return StudyCompiler(_package(tmp, mutate)).compile(build_dir), []
    except ValidationIssue as raised:
        return None, list(raised.issues)


def _indistinguishable(tmp: Path, mutate: Mutation) -> list[Any]:
    """The CONDITIONS_INDISTINGUISHABLE issues, asserting compilation refused."""
    build, issues = _compile(tmp, mutate)
    assert build is None, f"compiled, but {CODE} was expected"
    found = [issue for issue in issues if issue.code == CODE]
    assert found, [(issue.code, issue.message) for issue in issues]
    return found


def _compiles(tmp: Path, mutate: Mutation | None) -> Any:
    build, issues = _compile(tmp, mutate)
    assert build is not None, [(issue.code, issue.message) for issue in issues]
    return build


def _codes(tmp: Path, mutate: Mutation | None) -> list[str]:
    _build, issues = _compile(tmp, mutate)
    return [issue.code for issue in issues]


def _names(message: str, condition_id: str) -> bool:
    """Whether a message names a condition id as a whole token."""
    return re.search(rf"(?<![\w-]){re.escape(condition_id)}(?![\w-])", message) is not None


def _messages(issues: list[Any]) -> str:
    return "\n".join(issue.message for issue in issues)


def _conditions(*conditions: dict[str, Any]) -> Mutation:
    def mutate(spec: Spec) -> None:
        spec["protocol"]["conditions"] = [dict(condition) for condition in conditions]

    return mutate


def _allow(*paths: str) -> Mutation:
    def mutate(spec: Spec) -> None:
        spec["domain"]["visibility"][0]["allow"] = [
            *spec["domain"]["visibility"][0]["allow"],
            *paths,
        ]

    return mutate


def _both(*mutations: Mutation) -> Mutation:
    def mutate(spec: Spec) -> None:
        for mutation in mutations:
            mutation(spec)

    return mutate


# --- criterion 1: finding J's design -----------------------------------------------


def test_bare_conditions_nothing_reads_are_refused(tmp_path: Path) -> None:
    """Criterion 1, the finding-J pin: on the base this package compiles clean."""
    found = _indistinguishable(tmp_path, _conditions({"id": "early"}, {"id": "late"}))
    assert len(found) == 1, _messages(found)
    issue = found[0]
    assert issue.json_pointer == "/protocol/conditions"
    # The protocol section owns the refusal.
    assert issue.source_file == "protocol.yaml", issue.source_file
    assert _names(issue.message, "early"), issue.message
    assert _names(issue.message, "late"), issue.message
    assert "read" in issue.message.lower(), issue.message


# --- criterion 2: identical assignments of every read factor -----------------------


def test_identical_assignment_of_the_read_factor_is_refused(tmp_path: Path) -> None:
    """Criterion 2: both conditions set f to x, and f is the only read."""
    found = _indistinguishable(
        tmp_path,
        _both(
            _conditions({"id": "a", "factors": {"f": "x"}}, {"id": "b", "factors": {"f": "x"}}),
            _allow("condition.factors.f"),
        ),
    )
    message = _messages(found)
    assert _names(message, "a") and _names(message, "b"), message


def test_different_assignment_of_the_read_factor_compiles(tmp_path: Path) -> None:
    """Criterion 2's other half: the same pair with b at f: y compiles."""
    _compiles(
        tmp_path,
        _both(
            _conditions({"id": "a", "factors": {"f": "x"}}, {"id": "b", "factors": {"f": "y"}}),
            _allow("condition.factors.f"),
        ),
    )


# --- criterion 3: a key nothing reads, and each site that reads it ------------------

DIFFER_IN_NOTE = _conditions(
    {"id": "a", "arm": 1, "note": "p"},
    {"id": "b", "arm": 1, "note": "q"},
)
ARM_ONLY = _both(DIFFER_IN_NOTE, _allow("condition.arm"))
NOTE = "condition.note"


def _eq(path: str, value: Any = "p") -> dict[str, Any]:
    return {"path": path, "op": "eq", "value": value}


def _trigger_on(spec: Spec, predicate: dict[str, Any]) -> None:
    spec["openness"]["processes"][1]["trigger"] = {
        "type": "condition",
        "repeat": True,
        "predicate": predicate,
    }


# The site mutations of tests/test_factor_unread_refused.py, reading a given path.
def _read_by_trigger(path: str) -> Mutation:
    return lambda spec: _trigger_on(spec, _eq(path))


def _read_by_nested_trigger(path: str) -> Mutation:
    return lambda spec: _trigger_on(
        spec,
        {
            "all": [
                {"path": "protocol.phase", "op": "gte", "value": 0},
                {"any": [{"not": _eq(path)}]},
            ]
        },
    )


def _read_by_measurement_use(path: str) -> Mutation:
    def mutate(spec: Spec) -> None:
        processes = spec["openness"]["processes"]
        processes[0]["measurement"] = True
        processes[1]["measurement_use"] = [
            {"source": "a", "rationale": "the score is an instrument", "when": _eq(path)}
        ]

    return mutate


def _read_by_policy_available_when(path: str) -> Mutation:
    def mutate(spec: Spec) -> None:
        spec["domain"]["visibility"][0]["available_when"] = {"board": _eq(path)}

    return mutate


def _read_by_domain_availability(path: str) -> Mutation:
    def mutate(spec: Spec) -> None:
        spec["domain"]["availability"] = [{"path": "board", "available_when": _eq(path)}]

    return mutate


def _read_by_rule_when(path: str) -> Mutation:
    def mutate(spec: Spec) -> None:
        spec["openness"]["processes"][1]["executor"] = {
            "mode": "rule",
            "parameters": {"rules": [{"when": _eq(path)}], "default": {}},
        }

    return mutate


def _read_by_allow(path: str) -> Mutation:
    return _allow(path)


def _read_by_computational_parameter(path: str) -> Mutation:
    def mutate(spec: Spec) -> None:
        spec["openness"]["processes"][1]["executor"] = {
            "mode": "computational",
            "parameters": {
                "entry_point": "tests.executor_functions:computational_double",
                "reads_condition": [path],
            },
        }

    return mutate


SITES: dict[str, Callable[[str], Mutation]] = {
    "condition-trigger": _read_by_trigger,
    "nested-condition-trigger": _read_by_nested_trigger,
    "measurement-use-when": _read_by_measurement_use,
    "policy-available-when": _read_by_policy_available_when,
    "domain-availability": _read_by_domain_availability,
    "rule-when": _read_by_rule_when,
    "allow-entry": _read_by_allow,
    "computational-parameter": _read_by_computational_parameter,
}


def test_conditions_differing_only_in_an_unread_key_are_refused(tmp_path: Path) -> None:
    """Criterion 3: a and b differ only in `note`, and only `condition.arm` is read."""
    found = _indistinguishable(tmp_path, ARM_ONLY)
    message = _messages(found)
    assert _names(message, "a") and _names(message, "b"), message


@pytest.mark.parametrize("site", list(SITES.values()), ids=list(SITES))
def test_reading_the_differing_key_at_each_site_tells_them_apart(
    tmp_path: Path, site: Callable[[str], Mutation]
) -> None:
    """Criterion 3: the read of `condition.note` at this one site lifts the refusal."""
    _indistinguishable(tmp_path, ARM_ONLY)
    _compiles(tmp_path, _both(ARM_ONLY, site(NOTE)))


# --- criterion 4: reads of the condition as a whole ----------------------------------


def test_a_read_of_condition_id_tells_every_condition_apart(tmp_path: Path) -> None:
    """Criterion 4: `condition.id` differs between any two conditions."""
    bare = _conditions({"id": "early"}, {"id": "late"})
    _indistinguishable(tmp_path, bare)
    _compiles(tmp_path, _both(bare, _allow("condition.id")))


def test_a_read_of_condition_reads_every_key_under_it(tmp_path: Path) -> None:
    """Criterion 4: a whole-`condition` read sees `note`, which tells a and b apart."""
    _indistinguishable(tmp_path, ARM_ONLY)
    _compiles(tmp_path, _both(DIFFER_IN_NOTE, _allow("condition")))


def test_a_read_of_condition_factors_reads_every_factor(tmp_path: Path) -> None:
    """Criterion 4: `condition.factors` sees `g`, which only `condition.factors.f` misses."""
    differ_in_g = _conditions(
        {"id": "a", "factors": {"f": "x", "g": 1}},
        {"id": "b", "factors": {"f": "x", "g": 2}},
    )
    _indistinguishable(tmp_path, _both(differ_in_g, _allow("condition.factors.f")))
    _compiles(tmp_path, _both(differ_in_g, _allow("condition.factors")))


def test_a_read_of_condition_factors_does_not_read_outside_factors(tmp_path: Path) -> None:
    """Criterion 4: `condition.factors` reads only what is under it, not `note`."""
    found = _indistinguishable(
        tmp_path,
        _both(
            _conditions(
                {"id": "a", "factors": {"f": "x"}, "note": "p"},
                {"id": "b", "factors": {"f": "x"}, "note": "q"},
            ),
            _allow("condition.factors"),
        ),
    )
    message = _messages(found)
    assert _names(message, "a") and _names(message, "b"), message


# --- criterion 5: three or more conditions ------------------------------------------


def test_each_group_that_cannot_be_told_apart_is_named(tmp_path: Path) -> None:
    """Criterion 5: two colliding groups are both named; the odd one out is not."""
    found = _indistinguishable(
        tmp_path,
        _both(
            _conditions(
                {"id": "north-one", "factors": {"f": "x"}},
                {"id": "north-two", "factors": {"f": "x"}},
                {"id": "south-one", "factors": {"f": "y"}},
                {"id": "south-two", "factors": {"f": "y"}},
                {"id": "lone-west", "factors": {"f": "z"}},
            ),
            _allow("condition.factors.f"),
        ),
    )
    message = _messages(found)
    for condition_id in ("north-one", "north-two", "south-one", "south-two"):
        assert _names(message, condition_id), (condition_id, message)
    assert not _names(message, "lone-west"), message
    # Each group is named together: no single issue pairs a north with a south.
    groups = ({"north-one", "north-two"}, {"south-one", "south-two"})
    if len(found) > 1:
        for issue in found:
            named = {cid for group in groups for cid in group if _names(issue.message, cid)}
            assert named in groups, (named, issue.message)


def test_one_colliding_pair_of_three_is_refused_and_named(tmp_path: Path) -> None:
    """Criterion 5: only alpha and beta collide; gamma is told apart."""
    found = _indistinguishable(
        tmp_path,
        _both(
            _conditions(
                {"id": "alpha", "factors": {"f": "x"}},
                {"id": "beta", "factors": {"f": "x"}},
                {"id": "gamma", "factors": {"f": "y"}},
            ),
            _allow("condition.factors.f"),
        ),
    )
    message = _messages(found)
    assert _names(message, "alpha") and _names(message, "beta"), message
    assert not _names(message, "gamma"), message


# --- criterion 6: what the check leaves alone ----------------------------------------

# Build hashes on the base (dev 9f410c3), before the check existed. A package the
# check does not refuse compiles to the same hash: the check adds no build field.
BASE_HASHES = {
    "no-conditions": "f3fdaeb7859adbb6baca6205e7da4536ae9e67ae751606ed4ae0e5686c275035",
    "one-condition": "0f11c8ef39aaff4d63e3e4ba60c3fc5d993c4eae664e6291b6396f03dacfc89a",
    "factorial-read": "fcd1871e67e3d1b008cf6506a64f8d14276bca093679008e0d5ee60ff77b5825",
}


def _read_factorial(spec: Spec) -> None:
    spec["protocol"]["factors"] = [
        {"id": "tone", "levels": ["warm", "cold"]},
        {"id": "pace", "levels": ["fast", "slow"]},
    ]
    _trigger_on(spec, _eq("condition.factors.tone", "warm"))
    spec["domain"]["visibility"][0]["allow"] = ["board", "condition.factors.pace"]


PACKAGES_LEFT_ALONE: dict[str, Mutation | None] = {
    "no-conditions": None,
    "one-condition": _conditions({"id": "only"}),
    "factorial-read": _read_factorial,
}


@pytest.mark.parametrize("name", list(PACKAGES_LEFT_ALONE))
def test_a_package_the_check_accepts_compiles_to_its_base_hash(tmp_path: Path, name: str) -> None:
    """Criterion 6: zero or one condition, or every factor read, compiles unchanged."""
    build = _compiles(tmp_path, PACKAGES_LEFT_ALONE[name])
    assert build.build_hash == BASE_HASHES[name]


def test_an_id_collision_does_not_also_carry_the_new_code(tmp_path: Path) -> None:
    """Criterion 6: CONDITION_ID_COLLISION is the refusal, alone of the two."""

    def mutate(spec: Spec) -> None:
        spec["protocol"]["factors"] = [{"id": "tone", "levels": ["a b", "a-b"]}]
        _trigger_on(spec, _eq("condition.factors.tone", "a b"))

    codes = _codes(tmp_path, mutate)
    assert "CONDITION_ID_COLLISION" in codes, codes
    assert CODE not in codes, codes


def test_factors_and_conditions_together_do_not_carry_the_new_code(tmp_path: Path) -> None:
    """Criterion 6: PROTOCOL_CONDITIONS_AMBIGUOUS is the refusal, alone of the two."""

    def mutate(spec: Spec) -> None:
        spec["protocol"]["factors"] = [{"id": "tone", "levels": ["warm", "cold"]}]
        spec["protocol"]["conditions"] = [{"id": "c1"}, {"id": "c2"}]

    codes = _codes(tmp_path, mutate)
    assert "PROTOCOL_CONDITIONS_AMBIGUOUS" in codes, codes
    assert CODE not in codes, codes


# --- criterion 7: FACTOR_UNREAD and the new check read the same sites ----------------


@pytest.mark.parametrize("site", list(SITES.values()), ids=list(SITES))
def test_a_factorial_read_at_each_site_satisfies_both_checks(
    tmp_path: Path, site: Callable[[str], Mutation]
) -> None:
    """Criterion 7: where FACTOR_UNREAD counts a factor read, its levels tell cells apart."""

    def mutate(spec: Spec) -> None:
        spec["protocol"]["factors"] = [{"id": "warning-timing", "levels": ["early", "late"]}]
        site("condition.factors.warning-timing")(spec)

    _compiles(tmp_path, mutate)


def test_the_same_factor_unread_is_still_refused_as_unread(tmp_path: Path) -> None:
    """Criterion 7: a factorial design with an unread factor still carries FACTOR_UNREAD."""

    def mutate(spec: Spec) -> None:
        spec["protocol"]["factors"] = [{"id": "warning-timing", "levels": ["early", "late"]}]

    assert "FACTOR_UNREAD" in _codes(tmp_path, mutate)
