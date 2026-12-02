"""A declared factor that nothing reads makes every cell the same study.

Finding 3 of the 2026-11-30 heatwave end-to-end test: the guided study declared
the factor ``warning-timing`` (early, late), and no gate, trigger, predicate or
parameter read it. The package compiled, the specification was approved, and
its two cells would have run the same study. Only the read-back noticed.

A factor's level reaches the engine only as ``condition.factors.<id>``. So a
factor counts as read when that path (or ``condition``, ``condition.factors``,
or a deeper path under ``condition.factors.<id>.``) appears as a predicate path
at a site the engine evaluates, as a visibility ``allow`` entry, or as a string
anywhere in a process's ``executor.parameters``. Every other factor is refused
at compile with ``FACTOR_UNREAD``.
"""

from __future__ import annotations

import copy
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue

# The minimal package of tests/test_compiler_refuses_declarations_nothing_reads.py,
# copied rather than imported so these tests do not lean on a private helper.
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
Mutation = Callable[[dict[str, dict[str, Any]]], None]

FACTOR = "warning-timing"
FACTOR_PATH = f"condition.factors.{FACTOR}"


def _package(tmp: Path, mutate: Mutation | None) -> Path:
    spec = copy.deepcopy(BASE)
    if mutate:
        mutate(spec)
    source = tmp / "pkg"
    source.mkdir()
    for name, body in spec.items():
        document = {"schema_version": "1.0", "study_id": "probe", **body}
        (source / f"{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    return source


def _compile_issues(tmp: Path, mutate: Mutation | None) -> list[Any] | None:
    """The issues compilation refuses with, or None when it compiles."""
    try:
        StudyCompiler(_package(tmp, mutate)).compile(tmp / "build")
    except ValidationIssue as raised:
        return list(raised.issues)
    return None


def _refusal(tmp: Path, mutate: Mutation) -> list[Any]:
    with pytest.raises(ValidationIssue) as raised:
        StudyCompiler(_package(tmp, mutate)).compile(tmp / "build")
    return list(raised.value.issues)


def _unread(issues: list[Any]) -> list[Any]:
    return [issue for issue in issues if issue.code == "FACTOR_UNREAD"]


def _declare(*factors: str) -> Mutation:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["protocol"]["factors"] = [
            {"id": factor, "levels": ["early", "late"]} for factor in factors
        ]

    return mutate


def _eq(path: str) -> dict[str, Any]:
    return {"path": path, "op": "eq", "value": "early"}


def _trigger_on(spec: dict[str, dict[str, Any]], predicate: dict[str, Any]) -> None:
    spec["openness"]["processes"][1]["trigger"] = {
        "type": "condition",
        "repeat": True,
        "predicate": predicate,
    }


# --- the refusal -----------------------------------------------------------------


def test_the_base_package_with_no_factor_compiles(tmp_path: Path) -> None:
    """The control: each refusal below is caused by the factor it declares."""
    StudyCompiler(_package(tmp_path, None)).compile(tmp_path / "build")


def test_a_factor_nothing_reads_is_refused(tmp_path: Path) -> None:
    """Criterion 1, the regression: on the base this package compiles clean."""
    issues = _refusal(tmp_path, _declare(FACTOR))
    unread = _unread(issues)
    assert len(unread) == 1, [issue.code for issue in issues]
    assert unread[0].json_pointer == "/protocol/factors"
    assert FACTOR in unread[0].message


def test_only_the_unread_factor_of_two_is_refused(tmp_path: Path) -> None:
    """Criterion 2: one factor is read by a condition trigger, the other by nothing."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare("read-factor", "ignored-factor")(spec)
        _trigger_on(spec, _eq("condition.factors.read-factor"))

    unread = _unread(_refusal(tmp_path, mutate))
    assert len(unread) == 1
    assert "ignored-factor" in unread[0].message
    assert "read-factor" not in unread[0].message


# --- what counts as a read -------------------------------------------------------


def _read_by_trigger(spec: dict[str, dict[str, Any]]) -> None:
    _trigger_on(spec, _eq(FACTOR_PATH))


def _read_by_nested_trigger(spec: dict[str, dict[str, Any]]) -> None:
    _trigger_on(
        spec,
        {
            "all": [
                {"path": "protocol.phase", "op": "gte", "value": 0},
                {"any": [{"not": _eq(FACTOR_PATH)}]},
            ]
        },
    )


def _read_by_measurement_use(spec: dict[str, dict[str, Any]]) -> None:
    processes = spec["openness"]["processes"]
    processes[0]["measurement"] = True
    processes[1]["measurement_use"] = [
        {"source": "a", "rationale": "the score is an instrument", "when": _eq(FACTOR_PATH)}
    ]


def _read_by_policy_available_when(spec: dict[str, dict[str, Any]]) -> None:
    spec["domain"]["visibility"][0]["available_when"] = {"board": _eq(FACTOR_PATH)}


def _read_by_domain_availability(spec: dict[str, dict[str, Any]]) -> None:
    spec["domain"]["availability"] = [{"path": "board", "available_when": _eq(FACTOR_PATH)}]


def _read_by_rule_when(spec: dict[str, dict[str, Any]]) -> None:
    spec["openness"]["processes"][1]["executor"] = {
        "mode": "rule",
        "parameters": {"rules": [{"when": _eq(FACTOR_PATH)}], "default": {}},
    }


def _read_by_allow_factor(spec: dict[str, dict[str, Any]]) -> None:
    spec["domain"]["visibility"][0]["allow"] = ["board", FACTOR_PATH]


def _read_by_allow_condition(spec: dict[str, dict[str, Any]]) -> None:
    spec["domain"]["visibility"][0]["allow"] = ["board", "condition"]


def _read_by_computational_parameter(spec: dict[str, dict[str, Any]]) -> None:
    spec["openness"]["processes"][1]["executor"] = {
        "mode": "computational",
        "parameters": {
            "entry_point": "tests.executor_functions:computational_double",
            "reads_condition": [FACTOR_PATH],
        },
    }


READS: dict[str, Mutation] = {
    "condition-trigger": _read_by_trigger,
    "nested-condition-trigger": _read_by_nested_trigger,
    "measurement-use-when": _read_by_measurement_use,
    "policy-available-when": _read_by_policy_available_when,
    "domain-availability": _read_by_domain_availability,
    "rule-when": _read_by_rule_when,
    "allow-factor": _read_by_allow_factor,
    "allow-condition": _read_by_allow_condition,
    "computational-parameter": _read_by_computational_parameter,
}


@pytest.mark.parametrize("read", list(READS.values()), ids=list(READS))
def test_each_kind_of_read_satisfies_the_check(tmp_path: Path, read: Mutation) -> None:
    """Criterion 3: each of these alone reads the factor, so it compiles."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare(FACTOR)(spec)
        read(spec)

    issues = _compile_issues(tmp_path, mutate)
    assert issues is None, [(issue.code, issue.message) for issue in issues or ()]


def test_a_path_naming_another_factor_is_not_a_read(tmp_path: Path) -> None:
    """Criterion 4: a path naming one factor does not read another."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare("read-factor", "ignored-factor")(spec)
        spec["domain"]["availability"] = [
            {"path": "board", "available_when": _eq("condition.factors.read-factor")}
        ]

    unread = _unread(_refusal(tmp_path, mutate))
    assert len(unread) == 1
    assert "ignored-factor" in unread[0].message
    assert "read-factor" not in unread[0].message


def test_a_prefix_that_is_not_a_path_segment_is_not_a_read(tmp_path: Path) -> None:
    """Criterion 4: `condition.factors.Fx` does not read factor `F`.

    `Fx` is not declared, so the gate is also refused as reading nothing.
    """

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare("tone")(spec)
        _trigger_on(spec, _eq("condition.factors.tonex"))

    issues = _refusal(tmp_path, mutate)
    codes = [issue.code for issue in issues]
    assert "CONDITION_FACTOR_UNKNOWN" in codes
    unread = _unread(issues)
    assert len(unread) == 1, codes
    assert "tone" in unread[0].message


def test_a_prefix_in_an_executor_parameter_is_not_a_read(tmp_path: Path) -> None:
    """Criterion 4, through an executor parameter: `condition.factors.Fx`."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare("tone")(spec)
        spec["openness"]["processes"][1]["executor"] = {
            "mode": "computational",
            "parameters": {
                "entry_point": "tests.executor_functions:computational_double",
                "reads_condition": ["condition.factors.tonex"],
            },
        }

    assert len(_unread(_refusal(tmp_path, mutate))) == 1


@pytest.mark.parametrize(
    "conditions",
    [
        [{"id": "c1", FACTOR: "early"}, {"id": "c2", FACTOR: "late"}],
        [{"id": "c1", "factors": {FACTOR: "early"}}, {"id": "c2", "factors": {FACTOR: "late"}}],
    ],
    ids=["flat-keys", "nested-factors"],
)
def test_explicit_conditions_are_not_checked(
    tmp_path: Path, conditions: list[dict[str, Any]]
) -> None:
    """Criterion 5: explicit conditions declare no treatment to check."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["protocol"]["conditions"] = conditions

    issues = _compile_issues(tmp_path, mutate)
    assert not _unread(issues or [])


def test_factors_and_conditions_together_are_ambiguous_not_unread(tmp_path: Path) -> None:
    """Criterion 5: PROTOCOL_CONDITIONS_AMBIGUOUS is the refusal, alone."""

    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        _declare(FACTOR)(spec)
        spec["protocol"]["conditions"] = [{"id": "c1", "factors": {FACTOR: "early"}}]

    codes = [issue.code for issue in _refusal(tmp_path, mutate)]
    assert "PROTOCOL_CONDITIONS_AMBIGUOUS" in codes
    assert "FACTOR_UNREAD" not in codes


# --- existing studies ------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
WORKSPACE_SPECS = REPO / "genesis-workspace" / ".genesis" / "specifications"

# Build hashes each package compiles to on the base (1ae82b6), before the check
# existed. A package whose factors are all read must compile to the same hash.
BASE_HASHES: dict[str, str] = {
    "clickbait_mini": "d07c8e1f07d11f96b1c96325bbb799333ac7c977d68247869a79f98dff81c2fe",
    "clickbait-2x2-v6": "87794ac94c673a32aeb8db0d46472e7a3dabbe09876766284f2b6e87ee055da8",
    "clickbait-2x2-v5-full": "24a4708fe144947ea8235370dbe624c096ebb04ecc1924feda0ad1daaba17450",
    "clickbait-2x2-v5-smoke": "2bd4e4851e88e16ac6c2289a132423478f503e9e04ef139f375b97527de113ef",
}
PACKAGES: dict[str, Path] = {
    "clickbait_mini": REPO / "tests" / "golden_studies" / "clickbait_mini",
    "clickbait-2x2-v6": WORKSPACE_SPECS / "clickbait-2x2-v6",
    "clickbait-2x2-v5-full": WORKSPACE_SPECS / "clickbait-2x2-v5-full",
    "clickbait-2x2-v5-smoke": WORKSPACE_SPECS / "clickbait-2x2-v5-smoke",
}


@pytest.mark.parametrize("name", list(PACKAGES))
def test_a_clickbait_package_whose_factors_are_read_compiles_unchanged(
    tmp_path: Path, name: str
) -> None:
    """Criterion 6: same build hash as on the base."""
    source = PACKAGES[name]
    if not source.is_dir():
        pytest.skip(f"{source} is not present in this checkout")
    copy_of = tmp_path / name
    shutil.copytree(source, copy_of)
    build = StudyCompiler(copy_of).compile(tmp_path / "build")
    assert build.build_hash == BASE_HASHES[name]


# --- the guided path -------------------------------------------------------------


def test_the_approval_gate_sees_the_unread_factor(tmp_path: Path) -> None:
    """Criterion 7: `_compile_errors_for` is the list elicitation approval reads."""
    from genesis.service import GenesisService

    service = GenesisService(tmp_path / "workspace")
    stored = service._specification_dir("probe")
    stored.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(_package(tmp_path, _declare(FACTOR)), stored)
    errors = service._compile_errors_for(stored)
    unread = [error for error in errors if error["code"] == "FACTOR_UNREAD"]
    assert len(unread) == 1, errors
    assert FACTOR in unread[0]["message"]
