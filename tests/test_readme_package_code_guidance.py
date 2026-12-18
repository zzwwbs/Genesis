"""README Part 1 puts study code and the requirement map in the package (Issue #387).

The design note's T12 supersedes the two Part 1 passages that kept study code on
the run's ``sys.path`` and the requirement-to-declaration map outside the
package. These tests read the rewritten passages and pin every claim against the
merged code: the closure and build hash, the package-unique module name, the
declaration key sets, each refusal the passage cites, the elicitation gate, and
the design note's completion wording.

The declared example is extracted from ``README.md`` and compiled inside a
minimal package in ``tmp_path``; the unit-test example is executed. No provider
is called, nothing is built outside ``tmp_path``, and no ``.orch/`` file is read.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import (
    _DECLARATION_ENTRY_KEYS,
    _DECLARATION_READ_KEYS,
    _DECLARATION_WRITE_KEYS,
    StudyCompiler,
)
from genesis.elicitation import GUIDED_NEEDS_STUDY_CODE
from genesis.service import _package_module_name

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
COMPILER = ROOT / "src" / "genesis" / "compiler.py"
SERVICE = ROOT / "src" / "genesis" / "service.py"
RUNTIME = ROOT / "src" / "genesis" / "runtime.py"
ELICITATION = ROOT / "src" / "genesis" / "elicitation.py"
NOTE = Path("docs") / "plans" / "2026-12-10-one-package-one-record-design.md"

SECTION_2 = "## 2. The canonical study package"
STUDY_CODE = "### Study code: where it lives and how it is pinned"
DESIGN = "### Checking the package against the research design"
HEADING = re.compile(r"^#{2,3} ", re.MULTILINE)
YAML_BLOCK = re.compile(r"```yaml\n(.*?)```", re.S)
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
CODE = re.compile(r"`([A-Z][A-Z0-9_]+)`")

MODULE_TEMPLATE = "genesis_package_<package_closure_digest[:16]>_<module>"

# The refusals criterion 4 requires the study-code subsection to cite.
REQUIRED_REFUSALS = {
    "DECLARATION_NO_CODE",
    "DECLARATION_UNSTATED",
    "DECLARATION_READ_UNDECLARED",
    "DECLARATION_WRITE_UNDECLARED",
    "DECLARATION_RANDOM_MODE",
    "PACKAGE_CODE_UNDECLARED",
    "PACKAGE_CODE_EFFECT_UNDECLARED",
    "RUN_CODE_CHANGED",
    "REPLAY_CODE_CHANGED",
}


# --- reading README and the note --------------------------------------------------


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(heading: str) -> str:
    """The body of a README heading, to the next ``##`` or ``###`` heading."""
    text = _readme()
    start = text.index(heading) + len(heading)
    rest = text[start:]
    following = HEADING.search(rest)
    return rest if following is None else rest[: following.start()]


def _note() -> str:
    if not (ROOT / NOTE).is_file():
        pytest.skip("docs/ is not in this checkout")
    return (ROOT / NOTE).read_text(encoding="utf-8")


def _note_section(start: str, end: str) -> str:
    text = _note()
    begin = text.index(start)
    return text[begin : text.index(end, begin + len(start))]


def _yaml_block(section: str, marker: str) -> Any:
    for block in YAML_BLOCK.findall(section):
        if marker in block:
            return yaml.safe_load(block)
    raise AssertionError(f"no YAML block containing {marker!r}")


def _python_block(section: str, marker: str) -> str:
    for block in PYTHON_BLOCK.findall(section):
        if marker in block:
            return block
    raise AssertionError(f"no Python block containing {marker!r}")


# --- the declared example ---------------------------------------------------------


def _example_blocks() -> tuple[dict[str, Any], str, dict[str, Any], list[dict[str, Any]]]:
    section = _section(STUDY_CODE)
    declarations = _yaml_block(section, "functions:")
    code = _python_block(section, "def score")
    (process,) = _yaml_block(section, "entry_point: package:scoring:score")
    policy = _yaml_block(section, "id: score-context")
    return declarations, code, process, policy["visibility"]


def _package(
    root: Path,
    declarations: dict[str, Any],
    code: str,
    process: dict[str, Any],
    policies: list[dict[str, Any]],
    name: str = "pkg",
) -> Path:
    """A minimal valid package carrying the README's three declared-example blocks."""
    source = root / name
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": declarations["study_id"]}
    files: dict[str, dict[str, Any]] = {
        "study": {"title": declarations["study_id"]},
        "theory": {"theory_family": "exploratory"},
        "protocol": {
            "time_model": {"type": "rounds", "start": 0, "end": 3},
            "factors": [{"id": "tone", "levels": ["warm", "cold"]}],
        },
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "states": [
                {"id": "articles", "value_type": "array", "initial": []},
                {"id": "score", "value_type": "number", "initial": 0},
            ],
            "visibility": policies,
        },
        "openness": {"processes": [process]},
    }
    for file_name, value in files.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    code_dir = source / "code"
    code_dir.mkdir()
    (code_dir / f"{declarations['functions'][0]['module']}.py").write_text(code)
    (code_dir / "declarations.yaml").write_text(yaml.safe_dump(declarations, sort_keys=False))
    return source


def _issue_codes(error: ValueError) -> set[str]:
    records = getattr(error, "issues", None)
    if records is not None:
        return {str(record.code) for record in records}
    return {line.partition(":")[0].strip() for line in str(error).splitlines() if line}


def _compile_report(source: Path, output: Path) -> dict[str, Any]:
    build = StudyCompiler(source).compile(output)
    return json.loads((build.path / "validation_report.json").read_text(encoding="utf-8"))


# --- criterion 1: new study code lives in the package -----------------------------


def test_the_study_code_subsection_puts_new_code_in_the_package() -> None:
    section = _section(STUDY_CODE)
    assert "code/<module>.py" in section
    assert "code/declarations.yaml" in section
    assert "package:<module>:<function>" in section
    assert "parameters.entry_point" in section
    assert "parameters.function" in section
    flattened = " ".join(section.split())
    for subject in ("guided path", "agent mode", "headless package"):
        assert subject in flattened, subject
    for forbidden in (
        "and not inside the package directory",
        "Put that code in a Python module importable",
        "study code outside the package",
    ):
        assert forbidden not in flattened, forbidden


# --- criterion 2: the closure pins the code and the module name -------------------


def test_the_study_code_subsection_pins_the_closure_and_the_unique_module_name(
    tmp_path: Path,
) -> None:
    section = _section(STUDY_CODE)
    flattened = " ".join(section.split())
    assert "closure" in flattened
    assert "build hash" in flattened
    assert "editable package" in flattened
    assert MODULE_TEMPLATE in section

    digest = "0123456789abcdef" * 4
    build = tmp_path / "build"
    build.mkdir()
    (build / "build_manifest.json").write_text(json.dumps({"package_closure_digest": digest}))
    name = _package_module_name(build, "scoring", "package:scoring:score")
    prefix, _, rest = MODULE_TEMPLATE.partition("<package_closure_digest[:")
    slice_text, _, tail = rest.partition("]>_<module>")
    assert prefix == "genesis_package_"
    assert tail == ""
    assert int(slice_text) == 16
    assert name == f"{prefix}{digest[: int(slice_text)]}_scoring"


# --- criterion 3: the declared example compiles and is checked --------------------


def test_the_declared_example_compiles(tmp_path: Path) -> None:
    declarations, code, process, policies = _example_blocks()
    source = _package(tmp_path, declarations, code, process, policies)
    report = _compile_report(source, tmp_path / "build")
    assert report["valid"] is True
    codes = {error["code"] for error in report["errors"]}
    assert not {code for code in codes if code.startswith("DECLARATION_")}, codes
    assert "PACKAGE_CODE_UNDECLARED" not in codes, codes


def test_the_declared_example_uses_only_known_declaration_keys(
    tmp_path: Path,
) -> None:
    declarations, _code, _process, _policies = _example_blocks()
    (entry,) = declarations["functions"]
    assert set(entry) <= _DECLARATION_ENTRY_KEYS, set(entry) - _DECLARATION_ENTRY_KEYS
    assert set(entry.get("reads", {})) <= _DECLARATION_READ_KEYS
    assert set(entry.get("writes", {})) <= _DECLARATION_WRITE_KEYS


def test_the_declared_example_is_checked_against_its_mode(tmp_path: Path) -> None:
    declarations, code, process, policies = _example_blocks()
    (entry,) = declarations["functions"]
    entry["draws_random"] = True
    source = _package(tmp_path, declarations, code, process, policies)
    with pytest.raises(ValueError) as caught:
        StudyCompiler(source).compile(tmp_path / "build")
    assert "DECLARATION_RANDOM_MODE" in _issue_codes(caught.value)


# --- criterion 4: every cited refusal is raised under that name -------------------


def _dict_code_values(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    codes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name.endswith("_issue") and node.args:
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    codes.add(argument.value)
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values, strict=True):
            if (
                isinstance(key, ast.Constant)
                and key.value == "code"
                and isinstance(value, ast.Constant)
                and isinstance(value.value, str)
            ):
                codes.add(value.value)
    return codes


def _message_codes(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    codes: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        match = re.match(r"([A-Z][A-Z0-9_]{2,}): ", node.value)
        if match:
            codes.add(match.group(1))
    return codes


def _emitted_codes() -> set[str]:
    return (
        _dict_code_values(COMPILER)
        | _dict_code_values(RUNTIME)
        | _message_codes(SERVICE)
        | _message_codes(ELICITATION)
        | {GUIDED_NEEDS_STUDY_CODE}
    )


def test_each_refusal_the_study_code_subsection_cites_is_raised() -> None:
    cited = set(CODE.findall(_section(STUDY_CODE)))
    assert REQUIRED_REFUSALS <= cited, REQUIRED_REFUSALS - cited
    assert cited <= _emitted_codes(), cited - _emitted_codes()


# --- criterion 5: outside code is import-only and the session refuses it ----------


def test_the_outside_code_paragraph_describes_the_import_only_path() -> None:
    section = _section(STUDY_CODE)
    paragraphs = [paragraph for paragraph in section.split("\n\n") if "Outside code" in paragraph]
    assert len(paragraphs) == 1, paragraphs
    paragraph = " ".join(paragraphs[0].split())
    assert "source_sha256" in paragraph
    assert "accepted by import" in paragraph
    assert "GUIDED_NEEDS_STUDY_CODE" in paragraph
    assert "compile refuses" not in paragraph.lower()


def test_the_outside_code_refusal_is_defined_in_elicitation() -> None:
    assert GUIDED_NEEDS_STUDY_CODE == "GUIDED_NEEDS_STUDY_CODE"
    assert "GUIDED_NEEDS_STUDY_CODE" in ELICITATION.read_text(encoding="utf-8")


# --- criteria 6 and 7: the declarations are the map, and the unit test runs -------


def test_the_design_subsection_traces_requirements_through_declarations() -> None:
    section = _section(DESIGN)
    for field in ("assumption", "rationale", "evidence_refs"):
        assert field in section, field
    assert "DECLARATION_UNSTATED" in section
    assert "file and id" in section
    assert "researcher sees the declarations with the code before approving" in section
    for obsolete in (
        "Keep the map outside the package directory",
        "the compiler does not read it",
    ):
        assert obsolete not in section, obsolete


def test_the_unit_test_example_runs() -> None:
    section = _section(DESIGN)
    assert "**Unit-test every function.**" in section
    block = _python_block(section, "ProcessInvocation")
    assert "random.Random(7)" in block
    namespace: dict[str, Any] = {}
    exec(compile(block, str(README), "exec"), namespace)


# --- criterion 8: section 2 and the note record the rewrite -----------------------


def test_section_2_lists_the_code_directory() -> None:
    section = _section(SECTION_2)
    assert "`code/`" in section
    assert "`<module>.py`" in section
    assert "`code/declarations.yaml`" in section


def test_t12_records_the_rewrite_and_the_objectives_no_longer_defer_it() -> None:
    t12 = _note_section("## T12.", "## Today's behaviour")
    assert "readme-package-code-guidance" in t12
    assert re.search(r"\brewritten\b", t12, re.IGNORECASE), t12
    assert "Study code: where it lives and how it is pinned" in t12
    assert "Keep a requirement-to-declaration map" in t12
    assert "Rewriting those passages is later work in this milestone" not in t12
    assert "**Rule.**" in t12 and "**Reason.**" in t12

    objectives = _note_section("## README Objectives", "## What this note does not do")
    assert "rewritten by later work in this milestone" not in objectives
    assert "readme-package-code-guidance" in objectives
