"""README Part 1 tells an agent to author through an elicitation session (Issue #385).

The new ``###`` subsection under ``## 4. Headless run`` describes the agent
mode the service already offers: starting a session, recording researcher
statements as turns, proposing evidence-backed edits, proposing package code at
the ``openness`` stage, continuing a guided session refused for study code, and
the researcher-only approval. The headless example no longer passes ``"agent"``
as the approver, and section 4 labels an imported package as having no
elicitation record.

The tests read the text and pin every name it cites against the code that
defines it: ``GenesisService``'s methods and their signatures, the elicitation
patch models, the constants in ``genesis.elicitation``, the routes registered in
``genesis.app`` and the ``openness`` stage in the packaged workflow. They call
no provider and read no ``.orch/`` file.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest
import yaml

from genesis.elicitation import (
    GUIDED_NEEDS_STUDY_CODE,
    SpecificationPatch,
    SpecificationPatchEvidence,
)
from genesis.service import GenesisService

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SERVICE = ROOT / "src" / "genesis" / "service.py"
APP = ROOT / "src" / "genesis" / "app.py"
ELICITATION = ROOT / "src" / "genesis" / "elicitation.py"
WORKFLOW = ROOT / "workflows" / "three-layer-study" / "workflow.yaml"
STAGES = ROOT / "workflows" / "three-layer-study" / "stages"
OPENNESS_STAGE = STAGES / "10-openness.yaml"

SECTION_4 = "## 4. Headless run"
SECTION_8 = "## 8. Useful endpoints"
PART_1 = "# Part 1 — Instructions for an AI agent"
PART_2 = "# Part 2 — Instructions for a human researcher"
SUBSECTION = "### Authoring through an elicitation session in agent mode"

ROUTE = re.compile(r"(GET|POST|PUT|PATCH|DELETE) (/elicitation/sessions[^\s`()]*)")
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
HEADING = re.compile(r"^#{2,3} ", re.MULTILINE)

REQUIRED_ROUTES = {
    ("POST", "/elicitation/sessions"),
    ("POST", "/elicitation/sessions/{session_id}/statements"),
    ("POST", "/elicitation/sessions/{session_id}/proposals"),
    ("POST", "/elicitation/sessions/{session_id}/mode"),
    ("POST", "/elicitation/sessions/{session_id}/approve"),
}

# The approval calls Part 1's examples make; none of them may pass an agent.
APPROVAL_CALLS = {"approve_specification", "approve_elicitation_stage"}

_PLACEHOLDER = object()


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """The body of a README heading, to the next ``##`` or ``###`` heading."""
    start = text.index(heading) + len(heading)
    rest = text[start:]
    following = HEADING.search(rest)
    return rest if following is None else rest[: following.start()]


def _subsection() -> str:
    """The agent-session subsection, found by the text of its heading."""
    matches = re.findall(r"^### [^\n]*elicitation session[^\n]*$", _readme(), re.MULTILINE)
    assert len(matches) == 1, matches
    return _section(_readme(), matches[0])


def _part1() -> str:
    text = _readme()
    return text[text.index(PART_1) : text.index(PART_2)]


def _part1_section(number: int) -> str:
    return _section(_part1(), f"## {number}. ")


def _python_blocks(text: str) -> list[str]:
    return PYTHON_BLOCK.findall(text)


def _registered_routes() -> dict[tuple[str, str], str]:
    """Every ``@app.<method>("/path")`` route, mapped to its handler's source."""
    source = APP.read_text(encoding="utf-8")
    tree = ast.parse(source)
    routes: dict[tuple[str, str], str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            func = decorator.func
            if not (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "app"
                and func.attr.upper() in {"GET", "POST", "PUT", "PATCH", "DELETE"}
            ):
                continue
            if not decorator.args or not isinstance(decorator.args[0], ast.Constant):
                continue
            path = decorator.args[0].value
            if not isinstance(path, str):
                continue
            segment = ast.get_source_segment(source, node)
            routes[(func.attr.upper(), path)] = segment or ""
    return routes


def _service_signature(name: str) -> inspect.Signature:
    method = getattr(GenesisService, name)
    signature = inspect.signature(method)
    return signature.replace(parameters=list(signature.parameters.values())[1:])


def _call_name(call: ast.Call) -> str | None:
    func = call.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "svc"
    ):
        return func.attr
    return None


def _is_agent_expression(node: ast.AST) -> bool:
    """Whether an approver expression names an agent rather than the researcher."""
    if isinstance(node, ast.Constant):
        return node.value == "agent" or (
            isinstance(node.value, str) and "agent" in node.value.lower()
        )
    if isinstance(node, ast.Name):
        return "agent" in node.id.lower()
    return "agent" in ast.unparse(node).lower()


def _stage(stage_id: str):
    for path in sorted(STAGES.glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if document.get("id") == stage_id:
            return document
    raise AssertionError(f"no stage file for {stage_id!r}")


def _first_call(block: str, name: str) -> ast.Call:
    calls = [
        node
        for node in ast.walk(ast.parse(block))
        if isinstance(node, ast.Call) and _call_name(node) == name
    ]
    assert calls, f"the example makes no svc.{name} call"
    return calls[0]


# --- criterion 1: the agent-mode passage ------------------------------------------


def test_the_subsection_introduces_the_agent_session() -> None:
    text = _subsection()
    assert "agent" in text.lower()
    assert "the same session, package and record" in text
    assert "start_elicitation" in text
    assert "`POST /elicitation/sessions`" in text
    assert "`mode: agent`" in text
    assert "`agent_id`" in text
    assert "`researcher_id`" in text
    assert '"assistant"' in text
    assert "`model_profile_id`" in text

    source = inspect.getsource(GenesisService.start_elicitation)
    for name in ("specification_id", "model_profile_id", "researcher_id", "mode", "agent_id"):
        assert f'"{name}"' in source, name
    assert '"assistant"' in source
    assert '"guided"' in source and '"agent"' in source


# --- criterion 2: recorded researcher turns ----------------------------------------


def test_a_recorded_statement_is_a_turn_with_no_model_call() -> None:
    text = _subsection()
    assert "record_elicitation_statement" in text
    assert "`POST /elicitation/sessions/{session_id}/statements`" in text
    assert "`recorded_by`" in text
    assert "`question`" in text
    assert "no model call" in text
    assert "changes no specification" in text

    signature = inspect.signature(GenesisService.record_elicitation_statement)
    assert "recorded_by" in signature.parameters
    assert signature.parameters["recorded_by"].kind is inspect.Parameter.KEYWORD_ONLY


# --- criterion 3: evidence-backed proposals ---------------------------------------


def test_a_proposal_is_previewed_and_cites_the_recorded_turns() -> None:
    text = _subsection()
    assert "propose_elicitation_edit" in text
    assert "`POST /elicitation/sessions/{session_id}/proposals`" in text
    assert "`proposed_by`" in text
    assert "`evidence`" in text
    assert "`source_turns`" in text
    assert "previewed" in text
    assert "does not alter the specification until the researcher approves" in text

    signature = inspect.signature(GenesisService.propose_elicitation_edit)
    assert "proposed_by" in signature.parameters
    assert "evidence" in SpecificationPatch.model_fields
    assert "source_turns" in SpecificationPatchEvidence.model_fields


# --- criterion 4: code arrives at the openness stage -------------------------------


def test_package_code_is_proposed_at_the_openness_stage() -> None:
    text = _subsection()
    assert "`openness` stage" in text
    assert "code/<module>.py" in text
    assert "code/declarations.yaml" in text
    assert "PATCH_PATH_FORBIDDEN" in text
    assert "Section 5" in text

    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert "openness" in workflow["stages"]
    stage = yaml.safe_load(OPENNESS_STAGE.read_text(encoding="utf-8"))
    assert stage["id"] == "openness"
    assert "/openness" in stage["owned_paths"]

    assert "a code operation needs a stage that owns /openness" in ELICITATION.read_text(
        encoding="utf-8"
    )


# --- criterion 5: a guided refusal continues in agent mode -------------------------


def test_a_guided_session_refused_for_study_code_continues_in_agent_mode() -> None:
    text = _subsection()
    assert "`GUIDED_NEEDS_STUDY_CODE`" in text
    assert "change_elicitation_mode" in text
    assert "`POST /elicitation/sessions/{session_id}/mode`" in text
    assert "`requested_by`" in text
    assert "agent_id" in text
    assert "one session and one package" in text

    assert GUIDED_NEEDS_STUDY_CODE == "GUIDED_NEEDS_STUDY_CODE"
    assert 'GUIDED_NEEDS_STUDY_CODE = "GUIDED_NEEDS_STUDY_CODE"' in ELICITATION.read_text(
        encoding="utf-8"
    )
    signature = inspect.signature(GenesisService.change_elicitation_mode)
    assert "requested_by" in signature.parameters
    assert "agent_id" in signature.parameters


# --- criterion 6: only the researcher approves -------------------------------------


def test_only_the_sessions_researcher_approves_a_stage() -> None:
    text = _subsection()
    assert "approve_elicitation_stage" in text
    assert "`POST /elicitation/sessions/{session_id}/approve`" in text
    assert "`approved_by`" in text
    assert "`STAGE_APPROVAL_REQUIRED`" in text
    assert "researcher_id" in text
    assert "the agent never approves its own package" in text.lower()

    signature = inspect.signature(GenesisService.approve_elicitation_stage)
    assert "approved_by" in signature.parameters
    source = inspect.getsource(GenesisService.approve_elicitation_stage)
    assert "STAGE_APPROVAL_REQUIRED" in source
    assert "session.researcher_id" in source
    assert ("POST", "/elicitation/sessions/{session_id}/approve") in _registered_routes()


# --- criterion 7: documented calls, routes and body fields resolve ------------------


def test_every_documented_service_call_binds_to_the_service() -> None:
    blocks = _python_blocks(_subsection())
    assert blocks, "the subsection has no Python example"
    calls = 0
    for block in blocks:
        tree = ast.parse(block)
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            name = _call_name(call)
            if name is None:
                continue
            calls += 1
            method = getattr(GenesisService, name, None)
            assert callable(method), f"svc.{name} is not a GenesisService method"
            signature = _service_signature(name)
            args = [_PLACEHOLDER for _ in call.args]
            kwargs = {}
            for keyword in call.keywords:
                assert keyword.arg is not None, f"svc.{name} is documented with **kwargs"
                kwargs[keyword.arg] = _PLACEHOLDER
            try:
                signature.bind(*args, **kwargs)
            except TypeError as exc:
                raise AssertionError(f"svc.{name} does not bind to {signature}: {exc}") from exc
    assert calls >= 4, calls


def test_the_example_proposes_the_current_stage_in_workflow_order() -> None:
    """A round-1 finding: the example proposed openness before the session reached it."""
    text = _subsection()
    assert "Each proposal targets the session's current stage" in text
    assert "workflow order" in text

    block = _python_blocks(text)[0]
    proposal = ast.literal_eval(_first_call(block, "propose_elicitation_edit").args[1])
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    first_stage = workflow["stages"][0]
    assert proposal["stage_id"] == first_stage

    patch = SpecificationPatch.model_validate(proposal)
    stage = _stage(first_stage)
    patch.validate_owned_paths(tuple(stage["owned_paths"]))
    patch.validate_evidence()


def test_every_documented_elicitation_route_is_registered() -> None:
    registered = _registered_routes()
    documented = {(match.group(1), match.group(2)) for match in ROUTE.finditer(_part1())}
    assert REQUIRED_ROUTES <= documented, REQUIRED_ROUTES - documented
    assert documented <= set(registered), documented - set(registered)


def test_every_documented_body_field_is_read_by_its_handler() -> None:
    section = _section(_readme(), SECTION_8)
    checked: set[str] = set()
    for line in section.splitlines():
        if "/elicitation/sessions" not in line:
            continue
        for part in line.split("·"):
            match = ROUTE.search(part)
            if match is None:
                continue
            route = (match.group(1), match.group(2))
            remainder = part[match.end() :]
            group = re.search(r"\(([^)]*)\)", remainder)
            fields = re.findall(r"`([^`]+)`", group.group(1)) if group is not None else []
            if not fields:
                continue
            if route == ("POST", "/elicitation/sessions"):
                source = inspect.getsource(GenesisService.start_elicitation)
            else:
                source = _registered_routes()[route]
            for field in fields:
                assert f'"{field}"' in source, (route, field)
                checked.add(f"{route[1]}:{field}")
    assert checked, "section 8 names no elicitation body fields"


# --- criterion 8: no agent approves in Part 1 --------------------------------------


def test_no_part1_text_passes_an_agent_as_an_approver() -> None:
    part1 = _part1()
    assert 'approve_specification("<id>", draft["version"], "agent")' not in part1
    assert 'approve_specification("<id>", draft["version"], "<researcher-id>")' in part1
    assert "an agent does not approve its own package" in part1

    for block in _python_blocks(part1):
        tree = ast.parse(block)
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            if _call_name(call) not in APPROVAL_CALLS:
                continue
            for argument in call.args:
                assert not _is_agent_expression(argument), ast.unparse(call)
            for keyword in call.keywords:
                assert not _is_agent_expression(keyword.value), ast.unparse(call)

    for line in part1.splitlines():
        if "approve_specification" in line:
            assert "refuse" not in line.lower()
            assert "reject" not in line.lower()


# --- criterion 9: an import is labelled without an elicitation record --------------


def test_an_imported_package_is_labelled_without_an_elicitation_record() -> None:
    section = _part1_section(4)
    assert "import_package" in section
    assert "`origin: imported`" in section
    assert "`imported_without_elicitation_record: true`" in section

    import_source = inspect.getsource(GenesisService.import_package)
    assert '"origin": "imported"' in import_source
    provenance = inspect.getsource(GenesisService._run_package_provenance)
    assert "imported_without_elicitation_record" in provenance
    assert 'origin == "imported"' in provenance


# --- criterion 10: the endpoints table names every agent-mode route ----------------


def test_the_endpoints_table_names_the_agent_mode_routes_and_creation_fields() -> None:
    section = _section(_readme(), SECTION_8)
    documented = {(match.group(1), match.group(2)) for match in ROUTE.finditer(section)}
    assert REQUIRED_ROUTES <= documented, REQUIRED_ROUTES - documented
    creation = next(line for line in section.splitlines() if "`POST /elicitation/sessions`" in line)
    for field in ("mode", "agent_id", "researcher_id"):
        assert f"`{field}`" in creation, field


# --- the refusals the text cites exist in the source -------------------------------


@pytest.mark.parametrize("code", ["PATCH_PATH_FORBIDDEN", "STAGE_APPROVAL_REQUIRED"])
def test_the_cited_refusal_codes_exist_in_the_source(code: str) -> None:
    text = _part1()
    assert f"`{code}`" in text
    assert code in inspect.getsource(GenesisService)
