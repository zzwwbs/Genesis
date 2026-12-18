"""The drafting prompts state the retry-policy and dataset-operator grammar the code accepts.

Issue #219 (findings P and R of the 2026-12-04 guided recheck): the openness
draft guessed ``retry_policy: {max_retries: 2}`` and then ``failure_policy:
abort``, and the experiment-design draft gave a ``conditional`` dataset field a
condition with ``op: in``. Each was refused at the preview, because no prompt
showed the assistant the grammar the compiler and the materialiser read.

Each list sits on one fixed marker line of a stage template. A marker line is
the one template line whose text, after its leading ``#`` characters and
whitespace are stripped, begins with the marker. The rest of the line is split
on ``|`` and each token is stripped of whitespace and backticks. The tokens are
the stated set, and each is compared, as a set, with the constant the code reads.
"""

from __future__ import annotations

import copy
import importlib.util
import shutil
import typing
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.elicitation import ElicitationAssistant, ElicitationTurn, WorkflowRegistry
from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
WORKFLOW_ID = "three-layer-study"
TEMPLATES = WORKFLOWS / WORKFLOW_ID / "templates"
OPENNESS_TEMPLATE = TEMPLATES / "openness.yaml"
OUTCOMES_TEMPLATE = TEMPLATES / "outcomes.yaml"
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"

OPENNESS_MARKERS = (
    "retry_policy keys:",
    "failure_policy values:",
    "fallback_outputs required with:",
)
OUTCOMES_MARKERS = (
    "arithmetic operators:",
    "comparison operators:",
    "condition operators:",
    "where operators:",
)
NO_IN_PHRASE = "a dataset has no in operator"


def _load_test_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_grammar_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WIRED = _load_test_module("test_guided_prompts_wire_the_study")
NOTHING_READS = _load_test_module("test_compiler_refuses_declarations_nothing_reads")
MODEL_BINDING = _load_test_module("test_model_binding_checked")
_normalise = WIRED._normalise


# --- reading a template ----------------------------------------------------------------


def _stripped(line: str) -> str:
    text = line.strip()
    while text.startswith("#"):
        text = text[1:].strip()
    return text


def _marker_line(text: str, marker: str) -> str:
    """The one line of ``text`` that begins with ``marker``, stripped of ``#``."""
    found = [_stripped(line) for line in text.splitlines() if _stripped(line).startswith(marker)]
    assert len(found) == 1, f"expected exactly one marker line {marker!r}, found {len(found)}"
    return found[0]


def _stated(text: str, marker: str) -> set[str]:
    rest = _marker_line(text, marker)[len(marker) :]
    return {token.strip().strip("`").strip() for token in rest.split("|")}


def _one_commented_line(text: str, predicate: typing.Callable[[str], bool]) -> str:
    found = [
        _stripped(line)
        for line in text.splitlines()
        if line.strip().startswith("#") and predicate(_stripped(line))
    ]
    assert len(found) == 1, f"expected exactly one such commented line, found {found}"
    return found[0]


def _codes(error: ValidationIssue) -> set[str]:
    return {str(issue.code) for issue in error.issues}


def _compile_codes(source: Path, output: Path) -> set[str]:
    """The error codes the real compiler raises for ``source``; empty when it compiles."""
    try:
        StudyCompiler(source).compile(output)
    except ValidationIssue as refused:
        return _codes(refused)
    return set()


# --- the requests of a stage ----------------------------------------------------------


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GenesisService:
    monkeypatch.setenv("GENESIS_WORKFLOWS", str(WORKFLOWS))
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "scripted-model",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": "study", "title": "Heatwave study", "description": "draft"})
    return genesis


def _requests(service: GenesisService, stage_id: str) -> dict[str, str]:
    """Build the evaluation and the draft request of one stage, with no provider call."""
    session = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    stored = service._elicitation_engine.require_session(session["session_id"])
    stored.current_stage = stage_id
    stored.turns = [
        ElicitationTurn(
            id=1,
            stage_id=stage_id,
            question="Opening question?",
            answer="A researcher answer for this stage.",
        )
    ]
    workflow = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID)
    stage = workflow.stage(stage_id)
    evaluation = ElicitationAssistant().assemble_evaluation_request(
        workflow,
        stage,
        stored,
        pending_answer="Another researcher answer.",
        clarification_state={"turns_used": 1, "turns_remaining": 5},
    )
    draft = service._assemble_draft_request(stored, workflow, stage)
    return {"evaluation": evaluation, "draft": draft}


def _request_carries(request: str, template_line: str) -> bool:
    return template_line in {_stripped(line) for line in request.splitlines()}


# --- criteria 1 and 2: the openness template states the retry-policy grammar -----------


def test_openness_template_states_the_retry_policy_keys() -> None:
    from genesis.compiler import RETRY_POLICY_KEYS

    stated = _stated(OPENNESS_TEMPLATE.read_text(), "retry_policy keys:")
    assert stated == set(RETRY_POLICY_KEYS)


def test_openness_template_states_the_failure_policy_values() -> None:
    from genesis.compiler import FAILURE_POLICIES

    stated = _stated(OPENNESS_TEMPLATE.read_text(), "failure_policy values:")
    assert stated == set(FAILURE_POLICIES)


# --- criterion 3: both openness requests carry the marker lines ----------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_openness_requests_carry_the_retry_policy_marker_lines(
    service: GenesisService, kind: str
) -> None:
    template = OPENNESS_TEMPLATE.read_text()
    request = _requests(service, "openness")[kind]
    for marker in OPENNESS_MARKERS:
        line = _marker_line(template, marker)
        assert _request_carries(request, line), f"openness {kind} request lacks {line!r}"


# --- criterion 4: the template's retry_policy example compiles ------------------------


def test_openness_retry_policy_example_is_accepted_by_the_compiler(tmp_path: Path) -> None:
    line = _one_commented_line(
        OPENNESS_TEMPLATE.read_text(), lambda text: text.startswith("retry_policy:")
    )
    policy = yaml.safe_load(line[len("retry_policy:") :])
    assert isinstance(policy, dict), f"the example's retry_policy is not a mapping: {policy!r}"

    package = tmp_path / "clickbait_mini"
    shutil.copytree(MINI, package)
    openness_path = package / "openness.yaml"
    openness = yaml.safe_load(openness_path.read_text())
    openness["processes"][0]["retry_policy"] = policy
    openness_path.write_text(yaml.safe_dump(openness, sort_keys=False))

    codes = _compile_codes(package, tmp_path / "build")
    assert "RETRY_POLICY_INVALID" not in codes, policy


# --- criterion 5: the policy that needs fallback_outputs ------------------------------


def test_fallback_outputs_required_with_names_the_policy_the_compiler_requires_it_for(
    tmp_path: Path,
) -> None:
    from genesis.compiler import FAILURE_POLICIES

    stated = _stated(OPENNESS_TEMPLATE.read_text(), "fallback_outputs required with:")
    assert stated == {"use_declared_fallback"}
    assert stated <= set(FAILURE_POLICIES)

    for value in sorted(FAILURE_POLICIES):

        def mutate(spec: dict[str, dict[str, Any]], value: str = value) -> None:
            spec["openness"]["processes"][0]["retry_policy"] = {"failure_policy": value}

        workdir = tmp_path / value
        workdir.mkdir()
        codes = _compile_codes(NOTHING_READS._package(workdir, mutate), workdir / "build")
        refused = "RETRY_POLICY_INVALID" in codes
        assert refused is (value in stated), (
            f"failure_policy {value} without fallback_outputs: refused={refused}, "
            f"template says required with {sorted(stated)}"
        )


# --- criterion 6: the conditional condition operators have a name --------------------


def _condition_operators() -> set[str]:
    from genesis.outcome_plan import COMPARISON_OPS

    return {"eq", "ne", "truthy", "falsy"} | set(COMPARISON_OPS)


def _conditional_field(op: str) -> dict[str, Any]:
    return {
        "name": "flag",
        "op": "conditional",
        "condition": {"field": "score", "op": op, "value": 1},
        "value": 1,
        "else_value": 0,
    }


def _dataset_codes(tmp_path: Path, field: dict[str, Any]) -> set[str]:
    def mutate(spec: dict[str, dict[str, Any]]) -> None:
        spec["outcomes"]["datasets"] = [
            {
                "id": "rows",
                "source": {"kind": "artifacts", "artifact_type": "note"},
                "fields": [copy.deepcopy(field)],
            }
        ]

    tmp_path.mkdir(parents=True, exist_ok=True)
    return _compile_codes(NOTHING_READS._package(tmp_path, mutate), tmp_path / "build")


def test_dataset_condition_ops_is_the_set_the_compiler_accepts(tmp_path: Path) -> None:
    from genesis.outcome_plan import DATASET_CONDITION_OPS

    assert isinstance(DATASET_CONDITION_OPS, frozenset)
    assert set(DATASET_CONDITION_OPS) == _condition_operators()
    for op in sorted(DATASET_CONDITION_OPS):
        codes = _dataset_codes(tmp_path / op, _conditional_field(op))
        assert "DATASET_OPERATOR_UNKNOWN" not in codes, op
    assert "DATASET_OPERATOR_UNKNOWN" in _dataset_codes(tmp_path / "in", _conditional_field("in"))


def test_matches_implements_each_condition_operator_and_not_in() -> None:
    from genesis.outcome_plan import _matches

    for op in sorted(_condition_operators()):
        result = _matches({"score": 3}, {"field": "score", "op": op, "value": 2})
        assert isinstance(result, bool), (op, result)
    with pytest.raises(ValueError):
        _matches({"score": 3}, {"field": "score", "op": "in", "value": [3]})


# --- criterion 7: the outcomes template states the dataset operators ------------------


def _arithmetic() -> set[str]:
    from genesis.outcome_plan import ARITHMETIC_OPS

    return set(ARITHMETIC_OPS)


def _comparison() -> set[str]:
    from genesis.outcome_plan import COMPARISON_OPS

    return set(COMPARISON_OPS)


def _condition() -> set[str]:
    from genesis.outcome_plan import DATASET_CONDITION_OPS

    return set(DATASET_CONDITION_OPS)


def _where() -> set[str]:
    from genesis.specification.models import OutcomeDatasetFilter

    return set(typing.get_args(OutcomeDatasetFilter.model_fields["op"].annotation))


OUTCOMES_LISTS: dict[str, tuple[str, typing.Callable[[], set[str]]]] = {
    "arithmetic": ("arithmetic operators:", _arithmetic),
    "comparison": ("comparison operators:", _comparison),
    "condition": ("condition operators:", _condition),
    "where": ("where operators:", _where),
}


@pytest.mark.parametrize("name", list(OUTCOMES_LISTS))
def test_outcomes_template_states_the_dataset_operators(name: str) -> None:
    marker, expected = OUTCOMES_LISTS[name]
    stated = _stated(OUTCOMES_TEMPLATE.read_text(), marker)
    assert stated == expected(), f"{marker} states {sorted(stated)}"


# --- criterion 8: a dataset condition has no in ---------------------------------------


def test_outcomes_template_says_a_dataset_has_no_in_operator() -> None:
    assert _normalise(NO_IN_PHRASE) in _normalise(OUTCOMES_TEMPLATE.read_text())


# --- criterion 9: both experiment-design requests carry them --------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_experiment_design_requests_carry_the_dataset_operator_lines(
    service: GenesisService, kind: str
) -> None:
    template = OUTCOMES_TEMPLATE.read_text()
    request = _requests(service, "experiment-design")[kind]
    for marker in OUTCOMES_MARKERS:
        line = _marker_line(template, marker)
        assert _request_carries(request, line), f"experiment-design {kind} request lacks {line!r}"
    assert _normalise(NO_IN_PHRASE) in _normalise(request)


# --- criterion 10: the template's conditional example compiles ------------------------


def test_outcomes_conditional_example_is_accepted_by_the_compiler(tmp_path: Path) -> None:
    line = _one_commented_line(
        OUTCOMES_TEMPLATE.read_text(),
        lambda text: text.startswith("- {") and "op: conditional" in text,
    )
    entries = yaml.safe_load(line)
    assert isinstance(entries, list) and len(entries) == 1, entries
    field = entries[0]
    assert isinstance(field, dict) and field.get("op") == "conditional", field
    assert isinstance(field.get("condition"), dict), field
    for key in ("name", "value", "else_value"):
        assert key in field, f"the conditional example has no {key}: {field}"

    codes = _dataset_codes(tmp_path / "pkg-root", field)
    assert "DATASET_OPERATOR_UNKNOWN" not in codes, field


# --- criterion 12: the clickbait packages compile to the same hashes ------------------


@pytest.mark.parametrize("name", list(MODEL_BINDING.PACKAGES))
def test_a_clickbait_package_keeps_its_build_hash(tmp_path: Path, name: str) -> None:
    source = MODEL_BINDING.PACKAGES[name]
    if not source.is_dir():
        pytest.skip(f"{source} is not present in this checkout")
    package = tmp_path / name
    shutil.copytree(source, package)
    build = StudyCompiler(package).compile(tmp_path / "build")
    assert build.build_hash == MODEL_BINDING.BASE_HASHES[name]


def test_the_marker_reader_needs_exactly_one_line() -> None:
    """The reader itself: a missing or doubled marker fails; one line gives its set."""
    one = "# a\n#   failure_policy values: `fail_run` | skip_with_event\n"
    assert _stated(one, "failure_policy values:") == {"fail_run", "skip_with_event"}
    with pytest.raises(AssertionError):
        _stated("# nothing here\n", "failure_policy values:")
    with pytest.raises(AssertionError):
        _stated(one + one, "failure_policy values:")
