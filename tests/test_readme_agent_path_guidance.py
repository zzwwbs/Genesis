"""The README's agent-path guidance names only what the code defines (Issue #281).

Part 1 now carries an executor decision guide, the rules for study code and its
pinning, a design-fidelity checklist, the state-id convention and the warnings
to treat as questions. These tests read the names the new text cites out of the
code that defines them -- ``ExecutorBinding.mode``, ``STATE_TRANSITION_OPS`` and
the compiler's warning and refusal sites -- and compile the documented
``state-transition``, ``rule`` and ``reads_condition`` examples through the
compiler, so the text cannot quietly name something that does not exist.

The examples are extracted from README.md and compiled inside a minimal package
of this file's own, as ``tests/test_readme_visibility_scope.py`` does. Nothing
here reads ``.orch/``: the orchestration configuration is not tested.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

from genesis.compiler import StudyCompiler

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
COMPILER = ROOT / "src" / "genesis" / "compiler.py"
SERVICE = ROOT / "src" / "genesis" / "service.py"

GUIDE = "### Choosing an executor for a fixed rule"
STUDY_CODE = "### Study code: where it lives and how it is pinned"
DESIGN = "### Checking the package against the research design"
STATE_IDS = "### State ids are lowercase kebab-case"
WARNINGS = "### Compile warnings to treat as questions"

OPEN_MODES = {"generative", "semantic-evaluator"}

# The warnings criterion 9 requires by name; each is derived from the compiler
# below, and this list is the Issue's minimum, not a copy of the source.
REQUIRED_WARNINGS = {
    "STATE_NEVER_WRITTEN",
    "CONTEXT_UNBOUNDED",
    "OPENNESS_UNJUSTIFIED",
    "FEEDBACK_SLOT_UNFED",
    "READS_MANY_WRITES_ONE",
    "TRIGGER_ROUNDS_WITHOUT_REPEAT",
}

# The refusal names criterion 12 requires the README to cite.
REQUIRED_REFUSALS = {
    "RUN_CODE_UNPINNED",
    "RUN_CODE_CHANGED",
    "EXECUTOR_INERT",
    "FACTOR_UNREAD",
    "CONDITIONS_INDISTINGUISHABLE",
}

YAML_BLOCK = re.compile(r"```yaml\n(.*?)```", re.S)
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
CODE = re.compile(r"`([A-Z][A-Z0-9_]+)`")


# --- reading README ---------------------------------------------------------------


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(heading: str) -> str:
    """The body of a README heading, to the next ``##`` or ``###`` heading."""
    text = _readme()
    start = text.index(heading) + len(heading)
    rest = text[start:]
    following = re.search(r"\n#{2,3} ", rest)
    return rest if following is None else rest[: following.start()]


def _part1_section(number: int) -> str:
    text = _readme()
    start = text.index(f"## {number}. ")
    return text[start:].split("\n## ", 1)[0]


def _example(section: str, marker: str) -> Any:
    for block in YAML_BLOCK.findall(section):
        if marker in block:
            return yaml.safe_load(block)
    raise AssertionError(f"no YAML block containing {marker!r}")


def _policy(section: str, policy_id: str) -> list[dict[str, Any]]:
    """The visibility policy a documented example reads through."""
    document = _example(section, f"id: {policy_id}")
    assert isinstance(document, dict), document
    return document["visibility"]


# --- reading the code -------------------------------------------------------------


def _all_modes() -> set[str]:
    from genesis.specification.models import ExecutorBinding

    return set(get_args(ExecutorBinding.model_fields["mode"].annotation))


def _compiler_warning_codes() -> set[str]:
    tree = ast.parse(COMPILER.read_text(encoding="utf-8"))
    codes: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        keys = [key.value if isinstance(key, ast.Constant) else None for key in node.keys]
        if "code" not in keys or "severity" not in keys:
            continue
        code = node.values[keys.index("code")]
        severity = node.values[keys.index("severity")]
        if (
            isinstance(code, ast.Constant)
            and isinstance(code.value, str)
            and isinstance(severity, ast.Constant)
            and severity.value == "warning"
        ):
            codes.add(code.value)
    return codes


def _compiler_error_codes() -> set[str]:
    """Refusal codes the compiler raises through a ``code`` entry."""
    tree = ast.parse(COMPILER.read_text(encoding="utf-8"))
    codes: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        keys = [key.value if isinstance(key, ast.Constant) else None for key in node.keys]
        if "code" not in keys:
            continue
        code = node.values[keys.index("code")]
        if not (isinstance(code, ast.Constant) and isinstance(code.value, str)):
            continue
        severity = node.values[keys.index("severity")] if "severity" in keys else None
        if severity is None or (isinstance(severity, ast.Constant) and severity.value == "error"):
            codes.add(code.value)
    return codes


def _service_refusal_codes() -> set[str]:
    """Refusal codes the service prefixes a raised message with, as ``CODE: ...``."""
    return set(re.findall(r'"([A-Z][A-Z0-9_]+): ', SERVICE.read_text(encoding="utf-8")))


# --- a minimal package ------------------------------------------------------------


def _package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    factors: tuple[str, ...] = (),
    schemas: tuple[str, ...] = (),
    policies: list[dict[str, Any]] | None = None,
    study_id: str = "readme-example",
    code: dict[str, str] | None = None,
    declarations: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    source = root / "pkg"
    source.mkdir()
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "end": 3}}
    if factors:
        protocol["factors"] = [{"id": factor, "levels": ["a", "b"]} for factor in factors]
    files = {
        "study": {"title": "readme example"},
        "openness": {"processes": processes},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": [
                {"id": "articles", "value_type": "array", "initial": []},
                {"id": "score", "value_type": "number", "initial": 0},
            ],
            "visibility": (
                [{"id": "public", "allow": ["articles"]}] if policies is None else policies
            ),
        },
        "protocol": protocol,
        "outcomes": {"outcomes": []},
        "models": {"models": []},
    }
    for name, body in files.items():
        document = {"schema_version": "1.0", "study_id": study_id, **body}
        (source / f"{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    if schemas:
        (source / "schemas").mkdir()
        for schema in schemas:
            (source / "schemas" / f"{schema}.json").write_text(
                json.dumps(
                    {
                        "$schema": "https://json-schema.org/draft/2020-12/schema",
                        "type": "object",
                    }
                )
            )
    if code:
        (source / "code").mkdir()
        for relative, text in code.items():
            (source / "code" / relative).write_text(text)
    if declarations is not None:
        (source / "code").mkdir(exist_ok=True)
        (source / "code" / "declarations.yaml").write_text(
            yaml.safe_dump(declarations, sort_keys=False)
        )
    return source


def _compile(root: Path, name: str, **package: Any) -> dict[str, Any]:
    source = _package(root / name, **package)
    build = StudyCompiler(source).compile(root / name / "build")
    report = json.loads((build.path / "validation_report.json").read_text(encoding="utf-8"))
    return report


# --- criterion 2: the executor decision guide -------------------------------------


def test_the_guide_names_only_modes_the_binding_defines() -> None:
    modes = set(re.findall(r"^- `([a-z][a-z_-]*)` —", _section(GUIDE), re.MULTILINE))
    assert modes, "the decision guide names no executor mode"
    assert modes <= _all_modes(), modes - _all_modes()


def test_the_guide_covers_every_closed_mode() -> None:
    modes = set(re.findall(r"^- `([a-z][a-z_-]*)` —", _section(GUIDE), re.MULTILINE))
    closed = _all_modes() - OPEN_MODES
    assert closed <= modes, closed - modes


def test_the_guide_states_the_state_transition_ops_the_runtime_runs() -> None:
    from genesis.runtime import STATE_TRANSITION_OPS

    guide = _section(GUIDE)
    marker = "The operations are `"
    assert marker in guide, guide
    listed = guide.split(marker, 1)[1].split("`", 1)[0]
    assert {token.strip() for token in listed.split("|")} == set(STATE_TRANSITION_OPS)


def test_the_guide_says_which_rules_need_code() -> None:
    guide = " ".join(_section(GUIDE).split()).lower()
    assert "return each state they write whole" in guide
    for phrase in ("loop over actors", "aggregate", "rank", "sample per pair"):
        assert phrase in guide, phrase
    assert "computational" in guide and "stochastic" in guide


# --- criterion 3: the declarative examples compile --------------------------------


def test_the_state_transition_example_compiles(tmp_path: Path) -> None:
    processes = _example(_section(GUIDE), "mode: state-transition")
    report = _compile(tmp_path, "state-transition", processes=processes)
    assert report["valid"] is True
    assert [error["code"] for error in report["errors"]] == []


def test_the_rule_example_compiles(tmp_path: Path) -> None:
    section = _section(GUIDE)
    (process,) = _example(section, "mode: rule")
    policies = _policy(section, "rule-context")
    assert policies[0]["id"] == process["context_policy"]
    assert "condition.factors.governance" in policies[0]["allow"]
    report = _compile(
        tmp_path,
        "rule",
        processes=[process],
        factors=("governance",),
        schemas=("governance-decision",),
        policies=policies,
    )
    assert report["valid"] is True
    assert [error["code"] for error in report["errors"]] == []


def test_the_rule_example_fires_when_its_policy_admits_the_factor() -> None:
    """B1 of review round 1: the worked rule must answer, not fall to default."""
    section = _section(GUIDE)
    (process,) = _example(section, "mode: rule")
    (policy,) = _policy(section, "rule-context")
    assert _rule_result(process, policy["allow"], "strict") == (0, {"penalty": 0.5})
    assert _rule_result(process, policy["allow"], "lenient") == (None, {"penalty": 0.0})


def test_a_rule_path_the_policy_omits_falls_to_default() -> None:
    """The same kind as B1: a declared read outside the policy resolves to nothing."""
    section = _section(GUIDE)
    (process,) = _example(section, "mode: rule")
    (policy,) = _policy(section, "rule-context")
    without = [path for path in policy["allow"] if path != "condition.factors.governance"]
    assert without != policy["allow"]
    assert _rule_result(process, without, "strict") == (None, {"penalty": 0.0})


def test_a_value_from_path_and_a_read_op_resolve_through_the_policy() -> None:
    """The other instances of B1's kind: ``value_from`` and the read-modify ops."""
    from genesis.runtime import ContextEngine, ProcessInvocation, StateTransitionExecutor

    def invocation(allowed: list[str], condition: dict[str, Any]) -> Any:
        policy = {"id": "probe", "allow": allowed}
        engine = ContextEngine({"probe": policy})
        base = ProcessInvocation("inv-1", "run-1", "probe", actor_ids=("a",), condition=condition)
        return ProcessInvocation(
            "inv-2",
            "run-1",
            "probe",
            actor_ids=("a",),
            condition=condition,
            context=engine.build("probe", base, {"score": 3}),
        )

    read = StateTransitionExecutor(
        {"operations": [{"op": "set", "state": "target", "value_from": "condition.factors.tone"}]}
    )
    admitted = invocation(["condition.factors.tone"], {"factors": {"tone": "warm"}})
    assert read.execute(admitted).state_effects["target"] == "warm"
    omitted = invocation([], {"factors": {"tone": "warm"}})
    assert read.execute(omitted).state_effects["target"] is None

    increment = StateTransitionExecutor(
        {"operations": [{"op": "increment", "state": "score", "value": 1}]}
    )
    assert increment.execute(invocation(["score"], {})).state_effects["score"] == 4
    with pytest.raises(TypeError, match="increment requires numeric"):
        increment.execute(invocation([], {}))


def _rule_result(
    process: dict[str, Any], allowed: list[str], level: str
) -> tuple[Any, dict[str, Any]]:
    from genesis.runtime import ContextEngine, ProcessInvocation, RuleExecutor

    policy = {"id": process["context_policy"], "allow": allowed}
    engine = ContextEngine({policy["id"]: policy})
    condition = {"factors": {"governance": level}}
    base = ProcessInvocation(
        "inv-1", "run-1", process["id"], actor_ids=("creator-1",), condition=condition
    )
    invocation = ProcessInvocation(
        "inv-2",
        "run-1",
        process["id"],
        actor_ids=("creator-1",),
        condition=condition,
        context=engine.build(policy["id"], base, {"articles": []}),
    )
    result = RuleExecutor(process["executor"]["parameters"]).execute(invocation)
    return result.metadata.get("matched_rule"), dict(result.outputs["governance-decision"])


# --- criterion 6: the code-only factor example compiles ---------------------------


def test_the_reads_condition_example_is_the_only_read_of_its_factor(tmp_path: Path) -> None:
    section = _section(STUDY_CODE)
    (process,) = _example(section, "reads_condition")
    declarations = _example(section, "functions:")
    code = next(block for block in PYTHON_BLOCK.findall(section) if "def score" in block)
    policies = _policy(section, "score-context")
    assert policies[0]["id"] == process["context_policy"]
    assert "condition.factors.tone" in policies[0]["allow"]
    assert process["executor"]["parameters"]["entry_point"] == "package:scoring:score"
    assert declarations["functions"][0]["module"] == "scoring"
    report = _compile(
        tmp_path,
        "reads-condition",
        processes=[process],
        factors=("tone",),
        policies=policies,
        study_id=declarations["study_id"],
        code={"scoring.py": code},
        declarations=declarations,
    )
    assert report["valid"] is True
    codes = {warning["code"] for warning in report["warnings"]}
    assert "FACTOR_UNREAD" not in codes
    assert "CONDITIONS_INDISTINGUISHABLE" not in codes


def test_the_study_code_guide_says_where_a_factor_reaches_the_function() -> None:
    """B2 of review round 2: the condition is not filtered by the context policy."""
    section = " ".join(_section(STUDY_CODE).split())
    assert "invocation.condition" in section
    assert "invocation.context.data" in section
    assert "whatever the process's `context_policy` says" in section
    assert "needs no policy entry" in section


def test_a_study_function_receives_the_cell_condition_the_policy_omits() -> None:
    """B2's mechanism: ``condition`` passes through, ``context`` is policy-scoped."""
    from genesis.runtime import (
        ContextEngine,
        ExecutorRegistry,
        ProcessResult,
        RunController,
        Scheduler,
    )

    calls: list[Any] = []

    def score(invocation: Any) -> ProcessResult:
        calls.append(invocation)
        return ProcessResult()

    registry = ExecutorRegistry()
    registry.register("score", score, "computational")
    controller = RunController(
        Scheduler(
            [
                {
                    "id": "score",
                    "trigger": {"phase": 0, "repeat": False},
                    "context_policy": "score-context",
                }
            ]
        ),
        registry,
        ContextEngine({"score-context": {"allow": ["articles"]}}),
    )
    controller.run(
        "run-1",
        phase_end=1,
        condition={"id": "tone-a", "factors": {"tone": "a"}},
    )
    (call,) = calls
    assert call.condition["factors"]["tone"] == "a"
    assert "condition" not in call.context.data


def test_the_guide_says_declarative_reads_come_through_the_context_policy() -> None:
    guide = " ".join(_section(GUIDE).split())
    assert "reads only what its context policy admits" in guide
    for phrase in (
        "condition.factors.<factor>",
        "value_from",
        "increment",
        "append",
        "add-relation",
        "remove-relation",
        "falls to `default`",
    ):
        assert phrase in guide, phrase


# --- criterion 9: the warnings are real compiler warnings -------------------------


def _named_warning_codes() -> set[str]:
    return set(CODE.findall(_section(WARNINGS)))


def test_each_warning_the_guide_names_is_a_compiler_warning() -> None:
    named = _named_warning_codes()
    assert named, "the warnings subsection names no warning code"
    assert named <= _compiler_warning_codes(), named - _compiler_warning_codes()


def test_the_warnings_guide_names_the_required_design_questions() -> None:
    assert REQUIRED_WARNINGS <= _named_warning_codes()


# --- criterion 12: the cited refusals still exist ---------------------------------


def test_each_cited_refusal_is_still_raised_under_that_name() -> None:
    raised = _compiler_error_codes() | _service_refusal_codes()
    assert REQUIRED_REFUSALS <= raised, REQUIRED_REFUSALS - raised


# --- criterion 1: section 3 holds only refusals -----------------------------------


def test_section_3_holds_refusals_and_no_warning() -> None:
    section = _part1_section(3)
    assert not re.search(r"warn", section, re.IGNORECASE), "section 3 still describes a warning"
    warning_codes = _compiler_warning_codes()
    assert not warning_codes.intersection(CODE.findall(section))
    assert not warning_codes.intersection(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", section))


def test_the_stored_specification_note_moved_to_section_4() -> None:
    section = _part1_section(4)
    assert "A stored specification keeps" in section
    assert "genesis drop-unread" in section
    assert "A stored specification keeps" not in _part1_section(3)


# --- criteria 7 and 8: the design checklist and the state-id convention -----------


def test_the_design_subsection_has_a_map_and_a_unit_test() -> None:
    section = _section(DESIGN)
    for field in ("assumption", "rationale", "evidence_refs"):
        assert field in section, field
    assert "DECLARATION_UNSTATED" in section
    assert "Keep the map outside the package directory" not in section
    assert "the compiler does not read it" not in section
    assert "ProcessInvocation" in section
    assert "random.Random" in section
    assert "before compiling" in section


def test_the_state_id_subsection_names_every_site() -> None:
    section = _section(STATE_IDS)
    for site in (
        "`domain`",
        "`actors.source`",
        "`actors.per.source`",
        "`state_effects`",
        "visibility `allow`",
        "`initialization.state_field`",
    ):
        assert site in section, site
    assert "creator-revenues" in section
    assert "creator_revenues" in section


# --- publication boundary ---------------------------------------------------------


def test_part_1_names_no_path_under_studies() -> None:
    part_1 = _readme().split("# Part 2", 1)[0]
    assert "studies/" not in part_1
