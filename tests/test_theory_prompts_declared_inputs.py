"""The theory requests show what openness and the domain declare, as compile reads it.

Issue #193 (slice ``theory-prompts-declared-inputs``, finding O of the
2026-12-02 guided recheck). Two theory relations were refused at compile: a
precedence restating the openness dependency ``agency-post -> user-act``
(``THEORY_DEPENDENCY_CONFLICT``), and a ``mechanism_binding`` naming the
process ``user-act`` (``THEORY_MECHANISM_UNKNOWN``). On the base no theory
request lists the edges openness declares or the mechanism ids the domain
declares, nor says not to restate an edge or bind a process as a mechanism.

Both theory requests are checked:

- the draft request, from ``GenesisService._assemble_draft_request``;
- the evaluation request as the service sends it: a scripted
  ``_elicitation_provider`` records the prompt that reaches it during
  ``submit_elicitation_message`` and then stops the call.

The stored package is written under ``service._specification_dir("study")``
and read back by ``StudyCompiler(directory, stored=True)._load()``. Phrases are
matched by ``tests/test_guided_prompts_wire_the_study.py``'s ``_normalise`` /
``_missing``. A section runs from its heading line to the next markdown heading
line. An edge line is a line of the section that starts (after a bullet and
backticks) with ``<process id> -> <process id>``; a mechanism line is a line of
the section that is, after a bullet and backticks, one stable id alone.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

TESTS = Path(__file__).resolve().parent
WORKFLOWS = TESTS.parent / "workflows"
WORKFLOW_ID = "three-layer-study"

DEPENDENCIES_HEADING = "Dependencies openness declares"
MECHANISMS_HEADING = "Mechanisms the domain declares"
HEADINGS = (DEPENDENCIES_HEADING, MECHANISMS_HEADING)

DEPENDENCY_RULE_PHRASES: tuple[str, ...] = ("must not restate", "lag_rounds")
MECHANISM_RULE_PHRASES: tuple[str, ...] = ("never a process",)

PROCESS_IDS = ("agency-post", "user-act", "moderate")
BASE_EDGES = {("agency-post", "user-act"), ("user-act", "moderate")}

KINDS = ("evaluation", "draft")
OTHER_STAGES = ("study-foundation", "openness", "domain", "experiment-design")


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its matching helpers are the same ones."""
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_declared_inputs_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GUIDED = _load_test_module("test_guided_prompts_wire_the_study")
_normalise = GUIDED._normalise
_missing = GUIDED._missing


# --- the service and the stored package ---------------------------------------------


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from genesis.service import GenesisService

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


def _process(process_id: str, dependencies: Any = None) -> dict[str, Any]:
    process: dict[str, Any] = {
        "id": process_id,
        "executor": {"mode": "deterministic"},
        "context_policy": "default",
    }
    if dependencies is not None:
        process["dependencies"] = dependencies
    return process


def _write_package(
    service: Any,
    *,
    dependencies: dict[str, Any],
    mechanisms: tuple[str, ...],
) -> Path:
    """Write openness processes and domain mechanisms into the stored package."""
    directory = Path(service._specification_dir("study"))
    openness = yaml.safe_load((directory / "openness.yaml").read_text())
    openness["processes"] = [
        _process(process_id, dependencies.get(process_id)) for process_id in PROCESS_IDS
    ]
    (directory / "openness.yaml").write_text(yaml.safe_dump(openness, sort_keys=False))
    domain = yaml.safe_load((directory / "domain.yaml").read_text())
    domain["mechanisms"] = [{"id": mechanism} for mechanism in mechanisms]
    (directory / "domain.yaml").write_text(yaml.safe_dump(domain, sort_keys=False))
    return directory


def _base_package(service: Any) -> Path:
    """The base package of criteria 1-5."""
    return _write_package(
        service,
        dependencies={
            "user-act": {"after": ["agency-post"]},
            "moderate": {"after": ["user-act"], "delay": {"rounds": 1}},
        },
        mechanisms=("amplification",),
    )


def _mapping_after_package(service: Any) -> Path:
    """Criterion 3: ``after`` given as a mapping, which loads and gives no edge."""
    return _write_package(
        service,
        dependencies={"user-act": {"after": {"agency-post": 1}}},
        mechanisms=("amplification",),
    )


def _empty_package(service: Any) -> Path:
    """Criterion 3: no process declares a dependency and the domain declares no mechanism."""
    return _write_package(service, dependencies={}, mechanisms=())


def _list_form_package(service: Any) -> Path:
    """Criterion 3: the list form of ``dependencies``, which the model refuses on load."""
    directory = _base_package(service)
    openness = yaml.safe_load((directory / "openness.yaml").read_text())
    for process in openness["processes"]:
        if process["id"] == "user-act":
            process["dependencies"] = ["agency-post"]
    (directory / "openness.yaml").write_text(yaml.safe_dump(openness, sort_keys=False))
    return directory


def _no_stored_package(service: Any) -> Path:
    """Criterion 3: the specification has no stored package (no file, metadata.json included)."""
    directory = Path(service._specification_dir("study"))
    for path in directory.iterdir():
        if path.is_file():
            path.unlink()
    return directory


# --- building both requests -----------------------------------------------------------


class _Captured(Exception):
    """Raised by the scripted provider once it has recorded the request."""


class _RecordingProvider:
    provider = "scripted-recorder"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, request: Any) -> Any:
        self.prompts.append(str(request.prompt))
        raise _Captured("request recorded")


def _start(service: Any, stage_id: str, version: str | None) -> tuple[str, Any, Any]:
    from genesis.elicitation import ElicitationTurn, WorkflowRegistry, known_checklist_ids

    view = service.start_elicitation(
        {
            "specification_id": "study",
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    session_id = str(view["session_id"])
    workflow = WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        WORKFLOW_ID, version
    )

    def _move(stored: Any) -> None:
        stored.workflow_version = workflow.version
        stored.current_stage = stage_id
        stored.status = "awaiting_answer"
        stored.turns = [
            ElicitationTurn(
                id=1,
                stage_id=stage_id,
                question="Opening question?",
                answer="A researcher answer for this stage.",
            )
        ]

    service._elicitation_store.update(session_id, _move)
    return session_id, workflow, workflow.stage(stage_id)


def _requests(service: Any, stage_id: str, version: str | None = None) -> dict[str, str]:
    """Both requests of one stage: the draft as built, the evaluation as sent."""
    session_id, workflow, stage = _start(service, stage_id, version)
    recorder = _RecordingProvider()
    original = service._elicitation_provider
    service._elicitation_provider = lambda _profile_id, **_kwargs: recorder
    try:
        with pytest.raises(Exception):  # noqa: B017 - the recorder stops the call
            service.submit_elicitation_message(session_id, "Another researcher answer.")
    finally:
        service._elicitation_provider = original
    assert recorder.prompts, f"no evaluation request of {stage_id} reached the provider"
    stored = service._elicitation_engine.require_session(session_id)
    draft = service._assemble_draft_request(stored, workflow, stage)
    return {"evaluation": recorder.prompts[0], "draft": draft}


# --- reading a section ----------------------------------------------------------------


def _heading_text(line: str) -> str:
    stripped = line.strip().lstrip("#").strip()
    stripped = stripped.replace("*", "").replace("`", "").strip().rstrip(":").strip()
    return stripped.lower()


def _section(request: str, heading: str) -> str | None:
    """The section under ``heading``, up to the next markdown heading line."""
    lines = request.splitlines()
    for index, line in enumerate(lines):
        if _heading_text(line).startswith(heading.lower()):
            body = []
            for following in lines[index + 1 :]:
                if following.lstrip().startswith("#"):
                    break
                if any(_heading_text(following).startswith(h.lower()) for h in HEADINGS):
                    break
                body.append(following)
            return "\n".join([line, *body])
    return None


_EDGE = re.compile(
    r"^[-*\s`]*([a-z][a-z0-9]*(?:-[a-z0-9]+)*)`?\s*->\s*`?([a-z][a-z0-9]*(?:-[a-z0-9]+)*)"
)
_ID_LINE = re.compile(r"^[-*\s`]*([a-z][a-z0-9]*(?:-[a-z0-9]+)*)[`\s]*$")


def _edges(section: str) -> list[tuple[str, str]]:
    edges = []
    for line in section.splitlines()[1:]:
        match = _EDGE.match(line)
        if match:
            edges.append((match.group(1), match.group(2)))
    return edges


def _mechanism_lines(section: str) -> list[str]:
    found = []
    for line in section.splitlines()[1:]:
        match = _ID_LINE.match(line)
        if match and match.group(1) != "none":
            found.append(match.group(1))
    return found


def _require(request: str, heading: str, kind: str) -> str:
    section = _section(request, heading)
    assert section is not None, f"theory {kind} request has no section {heading!r}"
    return section


def _says_none(section: str) -> bool:
    return re.search(r"\bnone\b", _normalise(section)) is not None


# --- Criterion 1: the dependencies openness declares -----------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_theory_requests_list_the_dependencies_openness_declares(service: Any, kind: str) -> None:
    _base_package(service)
    request = _requests(service, "theory")[kind]
    section = _require(request, DEPENDENCIES_HEADING, kind)
    edges = _edges(section)
    assert sorted(edges) == sorted(BASE_EDGES), f"{kind}: listed edges {edges}"
    assert len(edges) == len(set(edges)), f"{kind}: an edge is listed twice: {edges}"
    missing = _missing(section, DEPENDENCY_RULE_PHRASES)
    assert not missing, f"theory {kind} dependencies section lacks: {missing}"


# --- Criterion 2: the mechanisms the domain declares ------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_theory_requests_list_the_mechanisms_the_domain_declares(service: Any, kind: str) -> None:
    _base_package(service)
    request = _requests(service, "theory")[kind]
    section = _require(request, MECHANISMS_HEADING, kind)
    assert _mechanism_lines(section) == ["amplification"], section
    missing = _missing(section, MECHANISM_RULE_PHRASES)
    assert not missing, f"theory {kind} mechanisms section lacks: {missing}"


# --- Criterion 3: each section says none, and the request still builds ----------------


@pytest.mark.parametrize("kind", KINDS)
def test_theory_requests_say_none_when_nothing_is_declared(service: Any, kind: str) -> None:
    _empty_package(service)
    request = _requests(service, "theory")[kind]
    dependencies = _require(request, DEPENDENCIES_HEADING, kind)
    mechanisms = _require(request, MECHANISMS_HEADING, kind)
    assert _edges(dependencies) == [] and _says_none(dependencies), dependencies
    assert _mechanism_lines(mechanisms) == [] and _says_none(mechanisms), mechanisms
    missing = _missing(mechanisms, ("execution binding",))
    assert not missing, f"theory {kind} mechanisms section (none) lacks: {missing}"


@pytest.mark.parametrize("kind", KINDS)
def test_theory_requests_list_no_edge_for_a_mapping_after(service: Any, kind: str) -> None:
    _mapping_after_package(service)
    request = _requests(service, "theory")[kind]
    dependencies = _require(request, DEPENDENCIES_HEADING, kind)
    assert _edges(dependencies) == [], dependencies
    assert _says_none(dependencies), dependencies


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "package",
    [
        pytest.param(_list_form_package, id="list-form"),
        pytest.param(_no_stored_package, id="no-package"),
    ],
)
def test_theory_requests_say_none_when_the_package_cannot_be_read(
    service: Any, kind: str, package: Any
) -> None:
    package(service)
    request = _requests(service, "theory")[kind]
    dependencies = _require(request, DEPENDENCIES_HEADING, kind)
    mechanisms = _require(request, MECHANISMS_HEADING, kind)
    assert _edges(dependencies) == [] and _says_none(dependencies), dependencies
    assert _mechanism_lines(mechanisms) == [] and _says_none(mechanisms), mechanisms


@pytest.mark.parametrize("kind", KINDS)
def test_1_0_theory_requests_carry_both_sections(service: Any, kind: str) -> None:
    _base_package(service)
    request = _requests(service, "theory", "1.0")[kind]
    dependencies = _require(request, DEPENDENCIES_HEADING, kind)
    mechanisms = _require(request, MECHANISMS_HEADING, kind)
    assert sorted(_edges(dependencies)) == sorted(BASE_EDGES), dependencies
    assert _mechanism_lines(mechanisms) == ["amplification"], mechanisms


# --- Criterion 4: stages that do not own /theory carry neither heading ----------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("stage_id", OTHER_STAGES)
def test_other_stage_requests_carry_neither_section(service: Any, stage_id: str, kind: str) -> None:
    _base_package(service)
    normalised = _normalise(_requests(service, stage_id)[kind])
    present = [heading for heading in HEADINGS if _normalise(heading) in normalised]
    assert not present, f"{stage_id} {kind} request carries: {present}"


# --- Criterion 5: producer and consumer agree -------------------------------------------


def _relation(relation_id: str, source: str, target: str, execution: dict[str, Any]) -> Any:
    return {
        "id": relation_id,
        "from": source,
        "to": target,
        "relation": "relates",
        "execution": execution,
    }


def _refused(compiler: Any, loaded: dict[str, Any], relations: list[Any], code: str) -> set[str]:
    theory = loaded["theory"].model_dump(mode="json", by_alias=True)
    theory["relations"] = relations
    probe = dict(loaded)
    probe["theory"] = type(loaded["theory"]).model_validate(theory)
    plan = compiler._compile_theory_execution(probe)
    return {str(issue.declaration_id) for issue in plan.issues if issue.code == code}


@pytest.mark.parametrize(
    "package",
    [
        pytest.param(_base_package, id="base"),
        pytest.param(_mapping_after_package, id="mapping-after"),
    ],
)
def test_listed_edges_and_mechanisms_are_exactly_what_compile_treats_as_declared(
    service: Any, package: Any
) -> None:
    from genesis.compiler import StudyCompiler

    directory = package(service)
    requests = _requests(service, "theory")
    compiler = StudyCompiler(directory, stored=True)
    loaded = compiler._load()
    process_ids = [str(process.id) for process in loaded["openness"].processes]
    mechanism_ids = [str(mechanism.id) for mechanism in loaded["domain"].mechanisms]

    pairs = [(a, b) for a in process_ids for b in process_ids if a != b]
    relations = []
    expected_ids: dict[str, tuple[str, str]] = {}
    for index, (producer, consumer) in enumerate(pairs):
        for lag in (0, 1):
            relation_id = f"precedence-{index}-lag-{lag}"
            expected_ids[relation_id] = (producer, consumer)
            relations.append(
                _relation(
                    relation_id,
                    producer,
                    consumer,
                    {
                        "kind": "precedence",
                        "producer_process": producer,
                        "consumer_process": consumer,
                        "lag_rounds": lag,
                    },
                )
            )
    conflicting = _refused(compiler, loaded, relations, "THEORY_DEPENDENCY_CONFLICT")
    compile_edges = {expected_ids[relation_id] for relation_id in conflicting}
    for relation_id, pair in expected_ids.items():
        # a pair is either refused at both lags or at neither
        assert (relation_id in conflicting) == (pair in compile_edges), relation_id

    candidates = [*mechanism_ids, *process_ids, "declared-nowhere"]
    bindings = [
        _relation(
            f"binding-{index}",
            "some-construct",
            "another-construct",
            {"kind": "mechanism_binding", "mechanism": candidate},
        )
        for index, candidate in enumerate(candidates)
    ]
    unknown = _refused(compiler, loaded, bindings, "THEORY_MECHANISM_UNKNOWN")
    compile_mechanisms = {
        candidate for index, candidate in enumerate(candidates) if f"binding-{index}" not in unknown
    }
    assert "amplification" in compile_mechanisms and "user-act" not in compile_mechanisms

    for kind in KINDS:
        dependencies = _require(requests[kind], DEPENDENCIES_HEADING, kind)
        mechanisms = _require(requests[kind], MECHANISMS_HEADING, kind)
        assert set(_edges(dependencies)) == compile_edges, (kind, dependencies)
        assert set(_mechanism_lines(mechanisms)) == compile_mechanisms, (kind, mechanisms)


# --- Criterion 6: the list branch of _compile_theory_execution is kept ----------------


def test_compile_reads_the_list_form_of_dependencies_as_the_after_list(service: Any) -> None:
    """The list form cannot be stored (the model refuses it), so it is built in memory.

    The Issue names no public name for the shared reader, so the list branch is
    checked through ``_compile_theory_execution``, which the reader backs.
    """
    from genesis.compiler import StudyCompiler

    directory = _base_package(service)
    compiler = StudyCompiler(directory, stored=True)
    loaded = compiler._load()
    process_type = type(loaded["openness"].processes[0])
    processes = []
    for process in loaded["openness"].processes:
        if str(process.id) == "user-act":
            data = dict(process)
            data["dependencies"] = ["agency-post"]
            process = process_type.model_construct(**data)
        processes.append(process)
    probe = dict(loaded)
    probe["openness"] = loaded["openness"].model_copy(update={"processes": processes})
    relation = _relation(
        "restates",
        "agency-post",
        "user-act",
        {
            "kind": "precedence",
            "producer_process": "agency-post",
            "consumer_process": "user-act",
            "lag_rounds": 0,
        },
    )
    assert _refused(compiler, probe, [relation], "THEORY_DEPENDENCY_CONFLICT") == {"restates"}
    assert _refused(compiler, loaded, [relation], "THEORY_DEPENDENCY_CONFLICT") == {"restates"}


# --- Criterion 7: no wiring phrase, and the decisions keep their ids ------------------


@pytest.mark.parametrize("kind", KINDS)
def test_theory_requests_with_a_declared_package_carry_no_wiring_phrase(
    service: Any, kind: str
) -> None:
    from genesis.elicitation import WorkflowRegistry

    _base_package(service)
    request = _requests(service, "theory")[kind]
    shared = WorkflowRegistry(WORKFLOWS).get(WORKFLOW_ID).instructions_text().strip()
    stage_only = _normalise(request.replace(shared, ""))
    present = [p for p in GUIDED.DISTINCTIVE_PHRASES if _normalise(p) in stage_only]
    assert not present, f"theory {kind} request carries wiring phrases: {present}"
