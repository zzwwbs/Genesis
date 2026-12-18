"""Issue #361: the patch preview can preview package code when its caller enables it.

``PatchPreviewService.preview`` takes ``code_operations: bool = False``. With it
true, at a stage that owns ``/openness``, operations on ``/code/<module>.py`` and
``/code/declarations.yaml`` carry a file's whole text and are overlaid, in
order, on the preview's temporary copy of the live ``code/``. The preview then
adds a diff per changed code file, a ``declarations`` view and the
``code_digest`` of the live ``code/``. Without the keyword the preview is
today's, and nothing writes outside the preview's temporary directory.

The tests reach the preview only through ``service._patch_preview.preview``,
with ``current_form`` from ``service._current_form_payload``, ``package_hash``
from ``service._package_content_hash`` and ``live_directory`` set to the
specification directory, and ``edit_elicitation_draft`` for the pin of
the guided session's refusal. The specification is built by an offline
agent session with the helpers of ``tests/test_agent_edits_through_session.py``;
its live ``code/`` is then written by the test, standing in for code a later part's
approval writes. Every test is offline: the intent check is off and the
provider is scripted.
"""

from __future__ import annotations

import difflib
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.elicitation import SpecificationPatch
from genesis.service import GenesisService
from tests.test_agent_edits_through_session import (
    RESEARCHER,
    SPEC_ID,
    _completed_agent_session,
    _spec_state,
    _start_guided,
    _store_bytes,
    service,  # noqa: F401  (the offline service fixture)
)

PATH_FORBIDDEN = "PATCH_PATH_FORBIDDEN"
OUTPUT_INVALID = "ASSISTANT_OUTPUT_INVALID"
NO_CODE = "DECLARATION_NO_CODE"
_OMITTED = object()

RULES = """\
def score(invocation):
    return {"counter": 1}
"""

RULES_REVISED = """\
def score(invocation):
    return {"counter": 2}


def other(invocation):
    return {"counter": 3}
"""

RULES_WITHOUT_SCORE = """\
def other(invocation):
    return {"counter": 3}
"""

SCORING = """\
def tally(invocation):
    return {"counter": 7}
"""


def _declaration(declaration_id: str, module: str, function: str) -> dict[str, Any]:
    return {
        "id": declaration_id,
        "module": module,
        "function": function,
        "assumption": f"The {function} rule sets the counter.",
        "draws_random": False,
        "rationale": "No core executor carries this rule.",
        "evidence_refs": ["turn-2"],
    }


def _declarations_text(*entries: Any) -> str:
    return yaml.safe_dump(
        {"schema_version": "1.0", "study_id": SPEC_ID, "functions": list(entries)},
        sort_keys=False,
    )


LIVE_DECLARATIONS = _declarations_text(_declaration("score-rule", "rules", "score"))


def _bound_processes(module: str, function: str) -> dict[str, Any]:
    """An openness operation binding one computational process to package code."""
    return {
        "op": "replace",
        "path": "/openness/processes",
        "value": [
            {
                "id": "proc-score",
                "executor": {
                    "mode": "computational",
                    "parameters": {"entry_point": f"package:{module}:{function}"},
                },
                "context_policy": "public",
                "trigger": {"type": "phase", "phase": 0, "repeat": True},
            }
        ],
    }


def _code(op: str, name: str, text: Any = _OMITTED) -> dict[str, Any]:
    operation: dict[str, Any] = {"op": op, "path": f"/code/{name}"}
    if text is not _OMITTED:
        operation["value"] = text
    return operation


def _is_code(operation: dict[str, Any]) -> bool:
    path = str(operation["path"])
    return path == "/code" or path.startswith("/code/")


@dataclass
class Spec:
    """A completed agent-session specification and a way to preview patches over it."""

    service: GenesisService
    session_id: str

    @property
    def directory(self) -> Path:
        return self.service._specification_dir(SPEC_ID)

    @property
    def code_dir(self) -> Path:
        return self.directory / "code"

    def write_code(self, files: dict[str, str]) -> None:
        for relative, text in files.items():
            path = self.code_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def preview(
        self,
        operations: list[dict[str, Any]],
        *,
        stage_id: str = "openness",
        code_operations: Any = True,
        stage: Any = None,
    ) -> dict[str, Any]:
        session = self.service._elicitation_store.get(self.session_id)
        workflow = self.service._elicitation_engine.workflow_for(session)
        patch = SpecificationPatch.model_validate(
            {
                "stage_id": stage_id,
                "base_specification_version": session.base_specification_version,
                "operations": operations,
            }
        )
        kwargs: dict[str, Any] = {
            "patch": patch,
            "stage": stage if stage is not None else workflow.stage(stage_id),
            "workflow": workflow,
            "current_form": self.service._current_form_payload(self.directory, SPEC_ID),
            "source_turn_ids": set(session.turn_ids),
            "package_hash": self.service._package_content_hash(self.directory),
            "live_directory": self.directory,
        }
        if code_operations is not _OMITTED:
            kwargs["code_operations"] = code_operations
        return self.service._patch_preview.preview(**kwargs)


@pytest.fixture
def spec(service: GenesisService) -> Iterator[Spec]:  # noqa: F811
    """Every stage approved, then a live ``code/`` with ``rules.py`` and its declaration."""
    session_id = _completed_agent_session(service)
    built = Spec(service, session_id)
    built.write_code({"rules.py": RULES, "declarations.yaml": LIVE_DECLARATIONS})
    yield built


def _live_digest(code_dir: Path) -> str:
    """Criterion 8's digest, computed independently of the preview."""
    digest = hashlib.sha256()
    if code_dir.is_dir():
        files = sorted(
            (path.relative_to(code_dir).as_posix(), path)
            for path in code_dir.rglob("*")
            if path.is_file()
        )
        for relative, path in files:
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _changed_lines(diff: str) -> tuple[list[str], list[str]]:
    """The removed and added content lines of a unified diff, headers left out."""
    removed: list[str] = []
    added: list[str] = []
    for line in diff.splitlines():
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith("-"):
            removed.append(line[1:].rstrip("\n"))
        elif line.startswith("+"):
            added.append(line[1:].rstrip("\n"))
    return removed, added


def _expected_lines(before: str, after: str) -> tuple[list[str], list[str]]:
    diff = "\n".join(
        difflib.unified_diff(before.splitlines(), after.splitlines(), "a", "b", lineterm="")
    )
    return _changed_lines(diff)


def _compile_codes(preview: dict[str, Any]) -> list[str]:
    return [str(error["code"]) for error in preview["validation"].get("compile_errors") or []]


CANONICAL_KEYS = ("yaml_files", "diffs", "candidate_form", "validation")
UNCHANGED_KEYS = (
    "yaml_files",
    "diffs",
    "candidate_form",
    "validation",
    "base_package_version",
    "package_hash",
)


# --- 1. Off by default ------------------------------------------------------------------


@pytest.mark.parametrize("path", ["rules.py", "declarations.yaml", "helpers.py"])
def test_code_operation_without_the_keyword_is_refused(spec: Spec, path: str) -> None:
    before = _spec_state(spec.service)
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        spec.preview([_code("add", path, "x = 1\n")], code_operations=_OMITTED)
    assert _spec_state(spec.service) == before


@pytest.mark.parametrize("path", ["rules.py", "declarations.yaml", "helpers.py"])
def test_code_operation_with_the_keyword_false_is_refused(spec: Spec, path: str) -> None:
    before = _spec_state(spec.service)
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        spec.preview([_code("add", path, "x = 1\n")], code_operations=False)
    assert _spec_state(spec.service) == before


def test_canonical_preview_without_the_keyword_has_no_code_views(spec: Spec) -> None:
    preview = spec.preview([_bound_processes("rules", "score")], code_operations=_OMITTED)
    assert "code_digest" not in preview
    assert "declarations" not in preview
    assert preview["diffs"]
    assert set(preview["diffs"]) <= set(preview["yaml_files"])


def test_canonical_preview_with_the_keyword_false_is_todays_preview(spec: Spec) -> None:
    operations = [_bound_processes("rules", "score")]
    today = spec.preview(operations, code_operations=_OMITTED)
    off = spec.preview(operations, code_operations=False)
    for key in UNCHANGED_KEYS:
        assert _without_tmp_path(off[key]) == _without_tmp_path(today[key]), key
    assert "code_digest" not in off
    assert "declarations" not in off
    assert set(off["diffs"]) <= set(off["yaml_files"])


def _without_tmp_path(value: Any) -> Any:
    """The validation summary names the preview's temporary directory, which differs."""
    if isinstance(value, dict):
        return {
            key: _without_tmp_path(item)
            for key, item in value.items()
            if not (key == "path" and isinstance(item, str) and "tmp" in item)
        }
    if isinstance(value, list):
        return [_without_tmp_path(item) for item in value]
    return value


@pytest.mark.parametrize("filename", ["code/rules.py", "code/declarations.yaml"])
def test_guided_session_edit_of_a_code_file_is_still_refused(
    service: GenesisService,  # noqa: F811
    filename: str,
) -> None:
    """Issue #363 lets an agent session propose and edit code; a guided session still may not."""
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    service.submit_elicitation_message(session_id, "The openness stage, as I see it.")
    service.draft_elicitation(session_id)
    store_before = _store_bytes(service)
    before = _spec_state(service)
    text = RULES if filename.endswith(".py") else LIVE_DECLARATIONS
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        service.edit_elicitation_draft(session_id, filename, text)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == before


# --- 2. Accepted paths ------------------------------------------------------------------


ACCEPTED = {
    "add-module": [_code("add", "helpers.py", SCORING)],
    "add-underscored-module": [_code("add", "_score_2.py", SCORING)],
    "replace-module": [_code("replace", "rules.py", RULES_REVISED)],
    "remove-module": [_code("remove", "rules.py")],
    "replace-declarations": [
        _code(
            "replace",
            "declarations.yaml",
            _declarations_text(_declaration("other-rule", "rules", "score")),
        )
    ],
    "remove-declarations": [_code("remove", "declarations.yaml")],
    "with-canonical": [
        _bound_processes("helpers", "tally"),
        _code("add", "helpers.py", SCORING),
        _code(
            "replace",
            "declarations.yaml",
            _declarations_text(_declaration("tally-rule", "helpers", "tally")),
        ),
    ],
}


@pytest.mark.parametrize("case", sorted(ACCEPTED))
def test_code_operation_at_the_openness_stage_is_accepted(spec: Spec, case: str) -> None:
    operations = ACCEPTED[case]
    before = _spec_state(spec.service)
    preview = spec.preview(operations)
    for operation in operations:
        if _is_code(operation):
            assert f"code{operation['path'][len('/code') :]}" in preview["diffs"]
    assert _spec_state(spec.service) == before


def test_declarations_file_absent_from_live_code_can_be_added(spec: Spec) -> None:
    (spec.code_dir / "declarations.yaml").unlink()
    text = _declarations_text(_declaration("score-rule", "rules", "score"))
    preview = spec.preview([_code("add", "declarations.yaml", text)])
    assert "code/declarations.yaml" in preview["diffs"]
    assert [item["module"] for item in preview["declarations"]] == ["rules"]


def test_code_operation_at_another_stage_that_owns_openness_is_accepted(spec: Spec) -> None:
    session = spec.service._elicitation_store.get(spec.session_id)
    workflow = spec.service._elicitation_engine.workflow_for(session)
    theory = workflow.stage("theory")
    widened = theory.model_copy(update={"owned_paths": (*theory.owned_paths, "/openness")})
    preview = spec.preview([_code("add", "helpers.py", SCORING)], stage_id="theory", stage=widened)
    assert "code/helpers.py" in preview["diffs"]


# --- 3. Refused paths and values -------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/code/outside/x.py",
        "/code/pkg/mod.py",
        "/code/notes.txt",
        "/code/1bad.py",
        "/code/bad-name.py",
        "/code/.py",
        "/code/declarations.yml",
        "/code/rules.py/extra",
        "/code/outside",
        "/code",
    ],
)
def test_other_code_path_is_refused(spec: Spec, path: str) -> None:
    before = _spec_state(spec.service)
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        spec.preview([{"op": "add", "path": path, "value": "x = 1\n"}])
    assert _spec_state(spec.service) == before


@pytest.mark.parametrize("stage_id", ["study-foundation", "theory", "domain", "experiment-design"])
@pytest.mark.parametrize("path", ["rules.py", "declarations.yaml"])
def test_code_operation_at_a_stage_without_openness_is_refused(
    spec: Spec, stage_id: str, path: str
) -> None:
    before = _spec_state(spec.service)
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        spec.preview([_code("replace", path, "x = 1\n")], stage_id=stage_id)
    assert _spec_state(spec.service) == before


def test_openness_stage_stripped_of_openness_refuses_code(spec: Spec) -> None:
    session = spec.service._elicitation_store.get(spec.session_id)
    workflow = spec.service._elicitation_engine.workflow_for(session)
    openness = workflow.stage("openness")
    narrowed = openness.model_copy(
        update={"owned_paths": tuple(p for p in openness.owned_paths if p != "/openness")}
    )
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        spec.preview([_code("add", "helpers.py", SCORING)], stage=narrowed)


@pytest.mark.parametrize("name", ["absent.py", "declarations.yaml"])
def test_remove_of_a_file_live_code_lacks_is_refused(spec: Spec, name: str) -> None:
    if name == "declarations.yaml":
        (spec.code_dir / name).unlink()
    before = _spec_state(spec.service)
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        spec.preview([_code("remove", name)])
    assert _spec_state(spec.service) == before


def test_remove_when_live_code_is_absent_is_refused(spec: Spec) -> None:
    for path in spec.code_dir.iterdir():
        path.unlink()
    spec.code_dir.rmdir()
    with pytest.raises(ValueError, match=rf"^{PATH_FORBIDDEN}"):
        spec.preview([_code("remove", "rules.py")])
    assert not spec.code_dir.exists()


@pytest.mark.parametrize("op", ["add", "replace"])
@pytest.mark.parametrize(
    "value",
    [_OMITTED, "", 5, ["def f():", "    pass"], {"text": "x = 1"}],
    ids=["omitted", "empty", "integer", "list", "mapping"],
)
@pytest.mark.parametrize("name", ["rules.py", "declarations.yaml"])
def test_code_value_that_is_not_a_non_empty_string_is_refused(
    spec: Spec, op: str, value: Any, name: str
) -> None:
    before = _spec_state(spec.service)
    with pytest.raises(ValueError, match=rf"^{OUTPUT_INVALID}"):
        spec.preview([_code(op, name, value)])
    assert _spec_state(spec.service) == before


# --- 4. The overlay -------------------------------------------------------------------


def test_module_the_patch_adds_reaches_compile(spec: Spec) -> None:
    bind = _bound_processes("scoring", "tally")
    declare = _code(
        "replace",
        "declarations.yaml",
        _declarations_text(_declaration("tally-rule", "scoring", "tally")),
    )
    with_module = spec.preview([bind, declare, _code("add", "scoring.py", SCORING)])
    assert NO_CODE not in _compile_codes(with_module)
    without_module = spec.preview([bind, declare])
    assert NO_CODE in _compile_codes(without_module)


def test_code_operations_are_applied_in_order(spec: Spec) -> None:
    bind = _bound_processes("rules", "score")
    good_last = spec.preview(
        [
            bind,
            _code("replace", "rules.py", RULES_WITHOUT_SCORE),
            _code("replace", "rules.py", RULES_REVISED),
        ]
    )
    assert NO_CODE not in _compile_codes(good_last)
    bad_last = spec.preview(
        [
            bind,
            _code("replace", "rules.py", RULES_REVISED),
            _code("replace", "rules.py", RULES_WITHOUT_SCORE),
        ]
    )
    assert NO_CODE in _compile_codes(bad_last)


def test_removed_module_is_absent_from_the_compiled_candidate(spec: Spec) -> None:
    bind = _bound_processes("rules", "score")
    kept = spec.preview([bind])
    assert NO_CODE not in _compile_codes(kept)
    removed = spec.preview([bind, _code("remove", "rules.py")])
    assert NO_CODE in _compile_codes(removed)


# --- 5. Code diffs --------------------------------------------------------------------


def test_added_module_diff_is_from_empty(spec: Spec) -> None:
    preview = spec.preview([_code("add", "helpers.py", SCORING)])
    assert _changed_lines(preview["diffs"]["code/helpers.py"]) == _expected_lines("", SCORING)
    assert "code/rules.py" not in preview["diffs"]
    assert "code/declarations.yaml" not in preview["diffs"]


def test_replaced_module_diff_is_from_the_live_file(spec: Spec) -> None:
    preview = spec.preview([_code("replace", "rules.py", RULES_REVISED)])
    assert _changed_lines(preview["diffs"]["code/rules.py"]) == _expected_lines(
        RULES, RULES_REVISED
    )
    assert "code/declarations.yaml" not in preview["diffs"]


def test_removed_file_diff_is_to_empty(spec: Spec) -> None:
    preview = spec.preview([_code("remove", "declarations.yaml")])
    assert _changed_lines(preview["diffs"]["code/declarations.yaml"]) == _expected_lines(
        LIVE_DECLARATIONS, ""
    )
    assert "code/rules.py" not in preview["diffs"]


def test_replaced_declarations_diff_is_from_the_live_file(spec: Spec) -> None:
    text = _declarations_text(
        _declaration("score-rule", "rules", "score"), _declaration("other-rule", "rules", "other")
    )
    preview = spec.preview([_code("replace", "declarations.yaml", text)])
    assert _changed_lines(preview["diffs"]["code/declarations.yaml"]) == _expected_lines(
        LIVE_DECLARATIONS, text
    )


def test_file_restored_by_later_operations_has_no_diff(spec: Spec) -> None:
    preview = spec.preview(
        [_code("replace", "rules.py", RULES_REVISED), _code("replace", "rules.py", RULES)]
    )
    assert "code/rules.py" not in preview["diffs"]


def test_diffs_keep_the_canonical_files_beside_the_code_files(spec: Spec) -> None:
    preview = spec.preview(
        [_bound_processes("rules", "score"), _code("add", "helpers.py", SCORING)]
    )
    assert "openness.yaml" in preview["diffs"]
    assert "code/helpers.py" in preview["diffs"]
    code_keys = {key for key in preview["diffs"] if key.startswith("code/")}
    assert code_keys == {"code/helpers.py"}


# --- 6. Declarations ------------------------------------------------------------------


def test_declarations_list_each_entry_beside_its_module_text(spec: Spec) -> None:
    entries: list[Any] = [
        _declaration("tally-rule", "scoring", "tally"),
        _declaration("score-rule", "rules", "score"),
        _declaration("ghost-rule", "ghost", "haunt"),
        _declaration("bad-rule", "not-an-id", "f"),
        "just-a-string",
        {"id": "no-module", "function": "f"},
        {"id": "numeric-module", "module": 5},
        ["a", "list"],
    ]
    text = _declarations_text(*entries)
    preview = spec.preview(
        [
            _code("add", "scoring.py", SCORING),
            _code("replace", "rules.py", RULES_REVISED),
            _code("replace", "declarations.yaml", text),
        ]
    )
    read_back = yaml.safe_load(text)["functions"]
    assert preview["declarations"] == [
        {"entry": read_back[0], "module": "scoring", "module_text": SCORING},
        {"entry": read_back[1], "module": "rules", "module_text": RULES_REVISED},
        {"entry": read_back[2], "module": "ghost", "module_text": None},
        {"entry": read_back[3], "module": "not-an-id", "module_text": None},
        {"entry": "just-a-string", "module": None, "module_text": None},
        {"entry": read_back[5], "module": None, "module_text": None},
        {"entry": read_back[6], "module": None, "module_text": None},
        {"entry": ["a", "list"], "module": None, "module_text": None},
    ]


def test_declarations_read_the_candidate_not_the_live_module(spec: Spec) -> None:
    removed = spec.preview([_code("remove", "rules.py")])
    assert removed["declarations"] == [
        {
            "entry": _declaration("score-rule", "rules", "score"),
            "module": "rules",
            "module_text": None,
        }
    ]
    kept = spec.preview([])
    assert kept["declarations"] == [
        {
            "entry": _declaration("score-rule", "rules", "score"),
            "module": "rules",
            "module_text": RULES,
        }
    ]


@pytest.mark.parametrize(
    "text",
    [
        None,
        "functions: [unclosed\n",
        "- a\n- b\n",
        "just a scalar\n",
        "functions: 5\n",
        "functions: {id: x}\n",
        "schema_version: '1.0'\nstudy_id: agent-study\n",
    ],
    ids=[
        "absent",
        "invalid-yaml",
        "list-document",
        "scalar-document",
        "functions-integer",
        "functions-mapping",
        "no-functions",
    ],
)
def test_declarations_are_empty_without_a_functions_list(spec: Spec, text: str | None) -> None:
    operation = (
        _code("remove", "declarations.yaml")
        if text is None
        else _code("replace", "declarations.yaml", text)
    )
    preview = spec.preview([operation])
    assert preview["declarations"] == []


# --- 7. Canonical views unchanged ------------------------------------------------------


def test_code_operations_leave_the_canonical_views_unchanged(spec: Spec) -> None:
    operations = [
        _bound_processes("scoring", "tally"),
        _code("add", "scoring.py", SCORING),
        _code("replace", "rules.py", RULES_REVISED),
        _code(
            "replace",
            "declarations.yaml",
            _declarations_text(_declaration("tally-rule", "scoring", "tally")),
        ),
    ]
    mixed = spec.preview(operations)
    canonical = [operation for operation in operations if not _is_code(operation)]
    stripped = spec.preview(canonical)
    today = spec.preview(canonical, code_operations=_OMITTED)
    for reference in (stripped, today):
        assert mixed["yaml_files"] == reference["yaml_files"]
        assert mixed["candidate_form"] == reference["candidate_form"]
        assert {
            key: value for key, value in mixed["diffs"].items() if not key.startswith("code/")
        } == reference["diffs"]
    assert set(stripped["diffs"]) == set(today["diffs"])


# --- 8. The code digest ---------------------------------------------------------------


def test_code_digest_is_the_live_digest(spec: Spec) -> None:
    spec.write_code({"outside/helper.py": "VALUE = 1\n", "a_first.py": "A = 'é'\n"})
    expected = _live_digest(spec.code_dir)
    preview = spec.preview(
        [
            _code("add", "helpers.py", SCORING),
            _code("replace", "rules.py", RULES_REVISED),
            _code("remove", "declarations.yaml"),
        ]
    )
    assert preview["code_digest"] == expected
    assert preview["code_digest"] == spec.preview([])["code_digest"]


def test_code_digest_orders_files_by_posix_path(spec: Spec) -> None:
    spec.write_code({"outside/z.py": "Z = 1\n", "outside/a.py": "A = 1\n", "zeta.py": "ZETA = 1\n"})
    digest = hashlib.sha256()
    for relative in [
        "declarations.yaml",
        "outside/a.py",
        "outside/z.py",
        "rules.py",
        "zeta.py",
    ]:
        digest.update(relative.encode("utf-8") + b"\0" + (spec.code_dir / relative).read_bytes())
    assert spec.preview([])["code_digest"] == digest.hexdigest()


def test_code_digest_is_not_the_candidates(spec: Spec) -> None:
    preview = spec.preview([_code("replace", "rules.py", RULES_REVISED)])
    candidate = hashlib.sha256()
    for relative, data in sorted(
        {
            "declarations.yaml": LIVE_DECLARATIONS.encode("utf-8"),
            "rules.py": RULES_REVISED.encode("utf-8"),
        }.items()
    ):
        candidate.update(relative.encode("utf-8") + b"\0" + data)
    assert preview["code_digest"] != candidate.hexdigest()
    assert preview["code_digest"] == _live_digest(spec.code_dir)


@pytest.mark.parametrize("state", ["absent", "empty"])
def test_code_digest_of_no_live_code_is_the_digest_of_no_input(spec: Spec, state: str) -> None:
    for path in spec.code_dir.iterdir():
        path.unlink()
    if state == "absent":
        spec.code_dir.rmdir()
    preview = spec.preview([_bound_processes("rules", "score")])
    assert preview["code_digest"] == hashlib.sha256(b"").hexdigest()
    assert preview["declarations"] == []
    assert spec.code_dir.exists() is (state == "empty")


def test_keyword_gives_the_code_views_without_a_code_operation(spec: Spec) -> None:
    preview = spec.preview([_bound_processes("rules", "score")])
    assert preview["code_digest"] == _live_digest(spec.code_dir)
    assert preview["declarations"] == [
        {
            "entry": _declaration("score-rule", "rules", "score"),
            "module": "rules",
            "module_text": RULES,
        }
    ]
    assert not any(key.startswith("code/") for key in preview["diffs"])


# --- 9. Nothing is written ------------------------------------------------------------


def test_preview_with_code_operations_writes_nothing(spec: Spec) -> None:
    spec.write_code({"outside/helper.py": "VALUE = 1\n"})
    before = _spec_state(spec.service)
    digest = _live_digest(spec.code_dir)
    spec.preview(
        [
            _bound_processes("scoring", "tally"),
            _code("add", "scoring.py", SCORING),
            _code("replace", "rules.py", RULES_REVISED),
            _code("remove", "declarations.yaml"),
        ]
    )
    assert _spec_state(spec.service) == before
    assert _live_digest(spec.code_dir) == digest
    assert not (spec.code_dir / "scoring.py").exists()
    assert (spec.code_dir / "rules.py").read_text() == RULES
    assert (spec.code_dir / "declarations.yaml").read_text() == LIVE_DECLARATIONS
