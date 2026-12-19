"""Issue #247: a model-call state effect that cannot apply is refused at compile.

Finding V of the 2026-12-05 guided recheck: the reopened openness stage gave
``user-act`` the effect ``{field: repost-counts, op: increment, from:
user-action-record}`` on a state declared ``value_type: object``. The build
compiled with no error, and the runtime's apply raised ``increment requires a
numeric field and value`` on the first user action of every run.

Compile now refuses, with ``STATE_EFFECT_INVALID``, a model-call effect whose op
the runtime cannot perform on its state's declared ``value_type``, and an
``increment`` whose ``from`` resolves in the output schema to a non-number. The
refusal names the process, the state, the op and the type.

The compile cases copy ``tests/golden_studies/clickbait_mini`` into ``tmp_path``
and edit the copy. Its ``interpret-article`` process is a model call
(``semantic-evaluator``) fanned out over the users, whose first output is
``user-action`` (schema ``schemas/user-action.yaml``, an open object). No
checked-in fixture is changed.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from genesis.compiler import StudyCompiler, ValidationIssue

REPO = Path(__file__).resolve().parents[1]
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
DEMOS = REPO / "demos"
CODE = "STATE_EFFECT_INVALID"
PROCESS = "interpret-article"
STATE = "tally"

INITIAL: dict[str, Any] = {
    "object": {},
    "json": {},
    "array": [],
    "string": "",
    "boolean": False,
    "integer": 0,
    "number": 0.0,
}


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its tables are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_effect_value_type_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- helpers ------------------------------------------------------------------------


def _mini(root: Path) -> Path:
    package = root / "pkg"
    shutil.copytree(MINI, package)
    return package


def _edit(package: Path, name: str) -> tuple[dict[str, Any], Path]:
    path = package / name
    return yaml.safe_load(path.read_text()), path


def _save(document: Any, path: Path) -> None:
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _add_state(package: Path, state_id: str, value_type: str) -> None:
    document, path = _edit(package, "domain.yaml")
    document["states"].append(
        {"id": state_id, "value_type": value_type, "initial": INITIAL[value_type]}
    )
    _save(document, path)


def _set_effects(package: Path, process_id: str, effects: list[dict[str, Any]]) -> None:
    document, path = _edit(package, "openness.yaml")
    for process in document["processes"]:
        if process["id"] == process_id:
            process["state_effects"] = effects
    _save(document, path)


def _add_properties(package: Path, properties: dict[str, Any]) -> None:
    document, path = _edit(package, "schemas/user-action.yaml")
    document["properties"].update(properties)
    _save(document, path)


def _package(
    root: Path,
    value_type: str,
    effect: dict[str, Any],
    properties: dict[str, Any] | None = None,
    process_id: str = PROCESS,
) -> Path:
    """clickbait_mini with one state ``tally`` and one effect on ``process_id``."""
    package = _mini(root)
    _add_state(package, STATE, value_type)
    _set_effects(package, process_id, [{"field": STATE, **effect}])
    if properties:
        _add_properties(package, properties)
    return package


def _compile_issues(package: Path, output: Path) -> list[Any]:
    """The compile's errors, or an empty list when it builds."""
    try:
        StudyCompiler(package).compile(output)
    except ValidationIssue as refused:
        return list(refused.issues)
    return []


def _invalid(issues: list[Any]) -> list[str]:
    return [issue.message for issue in issues if issue.code == CODE]


def _names_all(message: str, *names: str) -> bool:
    return all(name in message for name in names)


def _assert_refused_naming(issues: list[Any], *names: str) -> None:
    """One STATE_EFFECT_INVALID message names every one of ``names``."""
    messages = _invalid(issues)
    assert any(_names_all(message, *names) for message in messages), (
        names,
        [(issue.code, issue.message) for issue in issues],
    )


def _assert_compiles(package: Path, output: Path) -> None:
    issues = _compile_issues(package, output)
    assert issues == [], [(issue.code, issue.message) for issue in issues]


NUMERIC_SOURCE = {"count": {"type": "integer"}}


# --- criterion 1: increment on a state that is not numeric ------------------------------


@pytest.mark.parametrize("value_type", ["object", "json", "array", "string", "boolean"])
def test_increment_on_a_non_numeric_state_is_refused(tmp_path: Path, value_type: str) -> None:
    package = _package(
        tmp_path,
        value_type,
        {"op": "increment", "from": "user-action.count"},
        NUMERIC_SOURCE,
    )
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, PROCESS, STATE, "increment", value_type)


# --- criterion 2: append and relation ops on a state that is not an array --------------


@pytest.mark.parametrize("value_type", ["object", "json", "string", "integer", "boolean"])
@pytest.mark.parametrize("op", ["append", "add-relation", "remove-relation"])
def test_an_array_op_on_a_non_array_state_is_refused(
    tmp_path: Path, op: str, value_type: str
) -> None:
    package = _package(tmp_path, value_type, {"op": op, "from": "user-action"})
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, PROCESS, STATE, op, value_type)


# --- criterion 3: put, and keyed append, on a state that is not an object --------------


@pytest.mark.parametrize("value_type", ["array", "string", "integer", "boolean"])
def test_keyed_put_on_a_non_object_state_is_refused(tmp_path: Path, value_type: str) -> None:
    package = _package(tmp_path, value_type, {"op": "put", "key": "actor", "from": "user-action"})
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, PROCESS, STATE, "put", value_type)


@pytest.mark.parametrize("value_type", ["array", "string", "integer", "boolean"])
def test_unkeyed_put_on_a_non_object_state_is_refused_for_its_type_and_its_key(
    tmp_path: Path, value_type: str
) -> None:
    package = _package(tmp_path, value_type, {"op": "put", "from": "user-action"})
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, PROCESS, STATE, "put", value_type)
    _assert_refused_naming(issues, PROCESS, STATE, "requires key: actor")


@pytest.mark.parametrize("value_type", ["array", "string", "integer", "boolean"])
def test_keyed_append_on_a_non_object_state_is_refused(tmp_path: Path, value_type: str) -> None:
    package = _package(
        tmp_path, value_type, {"op": "append", "key": "actor", "from": "user-action"}
    )
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, PROCESS, STATE, "append", value_type)


# --- criterion 4: effects that fit are accepted -----------------------------------------


@pytest.mark.parametrize("source_type", ["integer", "number"])
@pytest.mark.parametrize("value_type", ["integer", "number"])
def test_increment_on_a_numeric_state_from_a_numeric_field_compiles(
    tmp_path: Path, value_type: str, source_type: str
) -> None:
    package = _package(
        tmp_path,
        value_type,
        {"op": "increment", "from": "user-action.count"},
        {"count": {"type": source_type}},
    )
    _assert_compiles(package, tmp_path / "build")


def test_unkeyed_append_on_an_array_state_compiles(tmp_path: Path) -> None:
    package = _package(tmp_path, "array", {"op": "append", "from": "user-action"})
    _assert_compiles(package, tmp_path / "build")


@pytest.mark.parametrize("value_type", ["object", "json"])
def test_keyed_put_on_an_object_state_compiles(tmp_path: Path, value_type: str) -> None:
    # interpret-article fans out over population.users, so a write under the
    # acting actor is allowed there.
    package = _package(tmp_path, value_type, {"op": "put", "key": "actor", "from": "user-action"})
    _assert_compiles(package, tmp_path / "build")


# --- criterion 5: the from path resolves to a non-number --------------------------------

REFUSED_SOURCES: dict[str, tuple[dict[str, Any] | None, str, str]] = {
    # case id: (properties added to user-action, from path, type found)
    "string-field": ({"label": {"type": "string"}}, "user-action.label", "string"),
    "whole-record": (None, "user-action", "object"),
    "type-list-without-number": (
        {"label": {"type": ["string", "null"]}},
        "user-action.label",
        "string",
    ),
    "nested-string": (
        {"detail": {"type": "object", "properties": {"label": {"type": "string"}}}},
        "user-action.detail.label",
        "string",
    ),
    "array-item-string": (
        {"tags": {"type": "array", "items": {"type": "string"}}},
        "user-action.tags.0",
        "string",
    ),
}


@pytest.mark.parametrize("case", list(REFUSED_SOURCES))
def test_increment_from_a_non_numeric_source_is_refused(tmp_path: Path, case: str) -> None:
    properties, source, found = REFUSED_SOURCES[case]
    package = _package(tmp_path, "integer", {"op": "increment", "from": source}, properties)
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, PROCESS, STATE, "increment", source, found)


# --- criterion 6: a path the schema cannot resolve is not refused -----------------------

ACCEPTED_SOURCES: dict[str, tuple[dict[str, Any] | None, str]] = {
    "absent-from-open-schema": (None, "user-action.missing"),
    "anyof-without-type": (
        {"score": {"anyOf": [{"type": "integer"}, {"type": "string"}]}},
        "user-action.score",
    ),
    "node-without-type": ({"score": {"description": "no declared type"}}, "user-action.score"),
    "boolean-true-schema": ({"score": True}, "user-action.score"),
    "type-list-with-number": ({"score": {"type": ["number", "null"]}}, "user-action.score"),
    "type-list-with-integer": ({"score": {"type": ["integer", "null"]}}, "user-action.score"),
    "nested-number": (
        {"detail": {"type": "object", "properties": {"score": {"type": "number"}}}},
        "user-action.detail.score",
    ),
    "array-item-integer": (
        {"scores": {"type": "array", "items": {"type": "integer"}}},
        "user-action.scores.0",
    ),
}


@pytest.mark.parametrize("case", list(ACCEPTED_SOURCES))
def test_increment_from_an_unresolved_or_numeric_source_compiles(tmp_path: Path, case: str) -> None:
    properties, source = ACCEPTED_SOURCES[case]
    package = _package(tmp_path, "integer", {"op": "increment", "from": source}, properties)
    _assert_compiles(package, tmp_path / "build")


def test_increment_from_an_undeclared_response_output_is_still_refused(tmp_path: Path) -> None:
    package = _package(tmp_path, "integer", {"op": "increment", "from": "response"})
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, PROCESS, STATE, "reads output")


# --- criterion 7: non-model-call executors are judged as before -------------------------


def test_a_computational_increment_on_an_object_state_compiles_as_before(tmp_path: Path) -> None:
    # recommend-titles is computational; at 959bb95 this package compiles.
    package = _package(tmp_path, "object", {"op": "increment"}, process_id="recommend-titles")
    _assert_compiles(package, tmp_path / "build")


# --- criterion 8: the drafted effect from 2026-12-05 ------------------------------------


def _recheck_package(root: Path) -> Path:
    package = _mini(root)
    _add_state(package, "repost-counts", "object")
    _set_effects(
        package,
        PROCESS,
        [{"field": "repost-counts", "op": "increment", "from": "user-action"}],
    )
    return package


RECHECK_NAMES = (PROCESS, "repost-counts", "increment", "object")


def test_the_recheck_effect_is_refused_by_the_compiler(tmp_path: Path) -> None:
    package = _recheck_package(tmp_path)
    issues = _compile_issues(package, tmp_path / "build")
    _assert_refused_naming(issues, *RECHECK_NAMES)


def test_the_recheck_effect_is_refused_by_the_service(tmp_path: Path) -> None:
    from genesis.service import GenesisService

    workspace = tmp_path / "ws"
    workspace.mkdir()
    package = _recheck_package(workspace)
    service = GenesisService(workspace)
    try:
        with pytest.raises(ValueError) as refused:
            service.compile_study(package, "builds/recheck")
    finally:
        service.close()
    lines = [line for line in str(refused.value).splitlines() if CODE in line]
    assert any(_names_all(line, *RECHECK_NAMES) for line in lines), str(refused.value)


# --- criterion 9: the clickbait packages keep their build hashes ------------------------

BINDING = _load_test_module("test_model_binding_checked")


@pytest.mark.parametrize("name", list(BINDING.PACKAGES))
def test_a_clickbait_package_keeps_its_build_hash(tmp_path: Path, name: str) -> None:
    source = BINDING.PACKAGES[name]
    if not source.is_dir():
        pytest.skip(f"{source} is not present in this checkout")
    copy_of = tmp_path / name
    shutil.copytree(source, copy_of)
    build = StudyCompiler(copy_of).compile(tmp_path / "build")
    assert build.build_hash == BINDING.BASE_HASHES[name]


# --- criterion 10: the demo packages keep their build hashes ----------------------------

DEMO_HASHES = {
    "full-chain-package": "afe534719794f209e200fd64be7f5639feeab67716671e4eec34fecfa1631257",
    "large-chain-package": "cea8dcae0e5b1f0d47e1134ff5d498987b866321d81a4f56a2e0fd708aed1a2a",
    "mode-b-package": "4c816e51ce9595fd02eb11a835a90242aaa4e2433b528b853c748fb5eea8379a",
}


@pytest.mark.skipif(
    not (DEMOS / "build_full_chain.py").is_file(),
    reason="demos/build_full_chain.py is private and absent from this checkout",
)
@pytest.mark.parametrize("name", list(DEMO_HASHES))
def test_a_demo_package_keeps_its_build_hash(tmp_path: Path, name: str) -> None:
    copy_of = tmp_path / name
    shutil.copytree(DEMOS / name, copy_of)
    build = StudyCompiler(copy_of).compile(tmp_path / "build")
    assert build.build_hash == DEMO_HASHES[name]
