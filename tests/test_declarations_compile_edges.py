"""Regression cases for declaration compile checks found in review.

Issue #317: a declaration field given a null value was skipped by the shape
check, so a null ``id``, ``module`` or ``function`` dropped the entry instead
of refusing it; and a function bound in an ``except*`` block (``ast.TryStar``)
was not seen at module scope, so it was refused as missing code. These tests
reuse the slice's package helpers and pin both fixes.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import pytest

from genesis.compiler import StudyCompiler, _module_scope_bindings


def _slice_helpers() -> Any:
    path = Path(__file__).with_name("test_declarations_checked_at_compile.py")
    spec = importlib.util.spec_from_file_location("_declaration_slice_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_HELPERS = _slice_helpers()


@pytest.mark.parametrize("field", ["id", "module", "function", "assumption", "rationale"])
def test_a_null_declaration_field_is_refused(tmp_path: Path, field: str) -> None:
    entry = _HELPERS._entry()
    entry[field] = None
    source = _HELPERS._score_package(tmp_path, _HELPERS._declarations(entry))
    issues = _HELPERS._issues(source, tmp_path / "build")
    invalid = [text for code, text in issues if code == "DECLARATION_INVALID"]
    assert invalid, issues
    assert field in " ".join(invalid), invalid


@pytest.mark.parametrize(
    "rules",
    [
        """\
try:
    def score(invocation):
        return {'counter': 111}
except* ValueError:
    pass
""",
        """\
try:
    pass
except* ValueError:
    def score(invocation):
        return {'counter': 111}
""",
    ],
    ids=["try-body", "except-star-body"],
)
def test_a_function_bound_in_a_try_star_is_seen_at_module_scope(tmp_path: Path, rules: str) -> None:
    source = _HELPERS._score_package(
        tmp_path,
        _HELPERS._declarations(_HELPERS._entry()),
        rules=rules,
    )
    StudyCompiler(source).compile(tmp_path / "build")


def test_the_try_star_walker_reaches_body_and_handler() -> None:
    body = _module_scope_bindings(
        ast.parse("try:\n    def score(i): pass\nexcept* ValueError:\n    pass\n")
    )
    handler = _module_scope_bindings(
        ast.parse("try:\n    pass\nexcept* ValueError:\n    def score(i): pass\n")
    )
    assert body == {"score"}
    assert handler == {"score"}
