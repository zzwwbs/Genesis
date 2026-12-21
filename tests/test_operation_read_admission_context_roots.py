"""A declared state whose name is a context root is not read through that root (Issue #445).

``ContextEngine.build`` reads an allow entry rooted at ``CONTEXT_ROOTS``
(``inputs``, ``condition``, ``actor``, ``events``, ``feedback``, ``exchanges``)
as that namespace, not as a state with that name. So a compile check that
admits ``state.<root>…`` through an allow entry for ``<root>`` hands the
operation the namespace value the runtime actually delivers, not the declared
state. Compile keeps the literal comparison for these reads: an allow entry
for ``state.<root>…`` admits them, and the root allow itself does not.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]

READ_NOT_ALLOWED = "OPERATION_READ_NOT_ALLOWED"

# A declared state sharing the name of a context root. Its allow entry is read
# by the runtime as the namespace, so compile must not admit it as the state.
# `state` is excluded: a state named `state` is read literally through the
# `state.` root, which already admits it.
COLLIDING_ROOTS = ("inputs", "condition", "actor", "events", "feedback", "exchanges")
# Namespace roots that are not `CONTEXT_ROOTS`: an allow entry for one of these
# is read by the runtime as the state with that name, so the other spelling
# still admits the state read.
NON_CONTEXT_ROOTS = ("artifacts", "context", "phase", "protocol", "time", "record")


def _load(name: str) -> ModuleType:
    path = ROOT / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_root_collision_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECK = _load("test_operations_checked_at_compile")
READS = _load("test_operations_reads_checked_at_compile")

TO_SUMMARY = [{"output": "summary"}]
OPS = READS.OPS


def _message(path: str) -> str:
    return f"reads '{path}', which the process context policy does not admit"


def _states(name: str) -> list[dict[str, Any]]:
    return [
        *CHECK.STATES,
        {"id": name, "value_type": "array", "initial": [{"id": "s1", "x": 1}]},
    ]


def _compile(tmp_path: Path, name: str, operation: dict[str, Any], allow: list[str]) -> Any:
    process = READS._process([operation], **READS.SUMMARY_ONLY)
    return CHECK.Compiled(tmp_path, [process], allow=allow, states=_states(name))


def _shape(kind: str, name: str) -> tuple[dict[str, Any], str, str]:
    """The operation, the refused pointer and the read path for one read shape."""
    if kind == "source":
        path = f"state.{name}"
        return READS._summary(from_=path), f"{OPS}.0.from", path
    if kind == "source-subpath":
        path = f"state.{name}.x"
        return READS._summary(from_=path), f"{OPS}.0.from", path
    if kind == "relation":
        path = f"state.{name}"
        operation = READS._route(from_="state.records", relation_from=path, writes=TO_SUMMARY)
        return operation, f"{OPS}.0.relation.from", path
    if kind == "where":
        path = f"state.{name}.x"
        operation = READS._aggregate(where={"path": path, "op": "truthy"}, writes=TO_SUMMARY)
        return operation, f"{OPS}.0.where", path
    raise AssertionError(kind)


SHAPES = ("source", "source-subpath", "relation", "where")


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize("root", COLLIDING_ROOTS)
def test_a_namespaced_read_of_a_state_named_a_context_root_is_refused(
    tmp_path: Path, root: str, kind: str
) -> None:
    operation, pointer, read = _shape(kind, root)
    compiled = _compile(tmp_path, root, operation, allow=[*CHECK.ALLOW, root])
    assert compiled.build is None, compiled.described()
    found = compiled.with_code(READ_NOT_ALLOWED)
    assert [(issue.json_pointer, issue.message) for issue in found] == [
        (pointer, _message(read))
    ], compiled.described()


@pytest.mark.parametrize("root", COLLIDING_ROOTS)
def test_the_literal_namespaced_spelling_still_admits_a_state_named_a_context_root(
    tmp_path: Path, root: str
) -> None:
    operation = READS._summary(from_=f"state.{root}")
    compiled = _compile(tmp_path, root, operation, allow=[*CHECK.ALLOW, f"state.{root}"])
    assert compiled.with_code(READ_NOT_ALLOWED) == [], compiled.described()
    assert compiled.build is not None, compiled.described()


@pytest.mark.parametrize("root", NON_CONTEXT_ROOTS)
def test_a_state_named_another_namespace_root_still_falls_back(tmp_path: Path, root: str) -> None:
    operation = READS._summary(from_=f"state.{root}")
    compiled = _compile(tmp_path, root, operation, allow=[*CHECK.ALLOW, root])
    assert compiled.with_code(READ_NOT_ALLOWED) == [], compiled.described()
    assert compiled.build is not None, compiled.described()
