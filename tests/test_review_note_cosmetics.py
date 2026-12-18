"""The three cosmetic notes review #195 deferred, settled without changing behaviour.

Issue #229 (slice ``review-note-cosmetics``, milestone ``replay-boundaries``).
On the base (``250d660``) three texts read wrongly while every compile,
preview, approval and build hash stays the same:

1. an actor-source refusal repeats a one-segment source, because it says the
   source ``starts from`` a root that is the source itself;
2. two entries of the 2.0 domain template's ``item-context`` allow list put
   their inline comment one column left of their neighbours;
3. the theory draft request runs the declared-inputs block straight into the
   ``Schema files:`` paragraph, with no empty line between them.

The first fails on the base for the one-segment messages, the second for
``heatwave-timeline`` and ``posts``, and the third for the theory draft request.
The dotted messages, the other stages' draft requests and the theory evaluation
request are pinned byte for byte as they are on the base.

Fixtures:

- The compile-level actor-source tests build small packages inline, as
  ``tests/test_actor_source_names_a_state_id.py`` does, and reuse its helpers.
- The template pin reads ``workflows/three-layer-study/templates/domain.yaml``.
- The request pins reuse ``tests/test_theory_prompts_declared_inputs.py``'s
  service fixture shape and its ``_base_package`` / ``_empty_package`` /
  ``_requests`` helpers. No provider is called.

Entry points: ``StudyCompiler(...).compile``, ``_actor_source_not_state_id``
(for the one-segment per source, which ``PerSelector`` refuses to model unless
it binds ``${actor}``), ``GenesisService._assemble_draft_request`` and the
service's scripted evaluation request.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
WORKFLOWS = REPO / "workflows"
TEMPLATE = WORKFLOWS / "three-layer-study" / "templates" / "domain.yaml"

CODE = "ACTOR_SOURCE_NOT_STATE_ID"
UNKNOWN = "ACTOR_SOURCE_UNKNOWN"
PATTERN = "^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$"
SOURCE_PATH = "openness.processes.act.actors.source"
PER_PATH = "openness.processes.act.actors.per.source"
OTHER_STAGES = ("study-foundation", "openness", "domain", "experiment-design")

# The base's exact strings for dotted sources, where source and root differ.
DOTTED_NOT_STATE_ID = (
    "ACTOR_SOURCE_NOT_STATE_ID: actor source 'official_accounts.records' starts from "
    "'official_accounts', which is not a state id; name it 'official-accounts' so it "
    "can name a declared state"
)
DOTTED_PER_NOT_STATE_ID = (
    "ACTOR_SOURCE_NOT_STATE_ID: per source 'post_reads.${actor}.items' starts from "
    "'post_reads', which is not a state id; name it 'post-reads' so it can name a "
    "declared state"
)
DOTTED_UNKNOWN = (
    "actor source 'creators.items' starts from 'creators', which is not a declared "
    "state (declared: population); name the state that holds the records, as a dotted "
    "path if they are nested"
)
DOTTED_PER_UNKNOWN = (
    "per source 'creators.${actor}' starts from 'creators', which is not a declared "
    "state (declared: population); name the state that holds each actor's own records"
)


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers are the same ones."""
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_cosmetics_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SOURCE_IDS = _load_test_module("test_actor_source_names_a_state_id")
THEORY = _load_test_module("test_theory_prompts_declared_inputs")


# --- actor-source wording -------------------------------------------------------------


def _one(issues: list, path: str, code: str) -> object:
    here = SOURCE_IDS._at(issues, path)
    assert [issue.code for issue in here] == [code], [
        (issue.code, issue.message) for issue in issues
    ]
    return here[0]


def test_a_one_segment_source_is_named_once(tmp_path: Path) -> None:
    """Criterion 1: on the base the name appears twice, in ``starts from '...'``."""
    issues = SOURCE_IDS._compile_issues(
        tmp_path, {"source": "official_accounts"}, ["official-accounts"]
    )
    issue = _one(issues, SOURCE_PATH, CODE)
    assert issue.message.count("'official_accounts'") == 1, issue.message
    assert "official-accounts" in issue.message, issue.message
    assert CODE in issue.message, issue.message


def test_a_one_segment_per_source_is_named_once() -> None:
    """Criterion 1: the modelling layer admits a one-segment per only as ``${actor}``.

    ``PerSelector`` refuses a per source that does not bind ``${actor}``, so
    ``post_reads`` cannot be loaded; the refusal text itself is pinned directly,
    because it is the same helper the compile calls.
    """
    from genesis.compiler import _actor_source_not_state_id

    issue = _actor_source_not_state_id("post_reads", "post_reads", PER_PATH, per=True)
    assert issue["message"] == (
        "ACTOR_SOURCE_NOT_STATE_ID: per source 'post_reads' is not a state id; "
        "name it 'post-reads' so it can name a declared state"
    )


@pytest.mark.parametrize("segment", ["9accounts", "__"])
def test_a_source_with_no_conforming_form_states_the_pattern(tmp_path: Path, segment: str) -> None:
    """Criterion 1: no suggestion exists, so the message states the pattern once."""
    issues = SOURCE_IDS._compile_issues(tmp_path, {"source": segment}, ["accounts"])
    issue = _one(issues, SOURCE_PATH, CODE)
    assert issue.message.count(f"'{segment}'") == 1, issue.message
    assert PATTERN in issue.message, issue.message


def test_a_dotted_source_message_is_the_base_message(tmp_path: Path) -> None:
    """Criterion 2: source and root differ, so ``starts from`` stays and is exact."""
    issues = SOURCE_IDS._compile_issues(
        tmp_path, {"source": "official_accounts.records"}, ["official-accounts"]
    )
    assert _one(issues, SOURCE_PATH, CODE).message == DOTTED_NOT_STATE_ID


def test_a_dotted_per_source_message_is_the_base_message(tmp_path: Path) -> None:
    """Criterion 2: the per path's dotted message is byte for byte the base's."""
    actors = {
        "source": "population.users",
        "per": {"source": "post_reads.${actor}.items", "id_field": "id"},
    }
    issues = SOURCE_IDS._compile_issues(tmp_path, actors, ["population", "post-reads"])
    assert _one(issues, PER_PATH, CODE).message == DOTTED_PER_NOT_STATE_ID


def test_a_one_segment_undeclared_source_names_the_missing_state_once(tmp_path: Path) -> None:
    """Criterion 3: on the base ``creators`` is named twice."""
    issues = SOURCE_IDS._compile_issues(tmp_path, {"source": "creators"}, ["population"])
    issue = _one(issues, SOURCE_PATH, UNKNOWN)
    assert issue.message.count("'creators'") == 1, issue.message
    assert "population" in issue.message, issue.message


def test_a_one_segment_undeclared_per_source_names_it_once(tmp_path: Path) -> None:
    """Criterion 3: the one-segment per source the model admits is ``${actor}``."""
    actors = {"source": "population.users", "per": {"source": "${actor}", "id_field": "id"}}
    issues = SOURCE_IDS._compile_issues(tmp_path, actors, ["population"])
    issue = _one(issues, PER_PATH, UNKNOWN)
    assert issue.message.count("'${actor}'") == 1, issue.message
    assert "population" in issue.message, issue.message


def test_a_dotted_undeclared_source_message_is_the_base_message(tmp_path: Path) -> None:
    """Criterion 3: a dotted undeclared source keeps the base's message."""
    issues = SOURCE_IDS._compile_issues(tmp_path, {"source": "creators.items"}, ["population"])
    assert _one(issues, SOURCE_PATH, UNKNOWN).message == DOTTED_UNKNOWN


def test_a_dotted_undeclared_per_source_message_is_the_base_message(tmp_path: Path) -> None:
    """Criterion 3: a dotted undeclared per source keeps the base's message."""
    actors = {
        "source": "population.users",
        "per": {"source": "creators.${actor}", "id_field": "id"},
    }
    issues = SOURCE_IDS._compile_issues(tmp_path, actors, ["population"])
    assert _one(issues, PER_PATH, UNKNOWN).message == DOTTED_PER_UNKNOWN


# --- domain-template comment columns --------------------------------------------------


def _inline_comment_column(line: str) -> int | None:
    """The column of a line's inline ``#``, or ``None`` when it carries none."""
    positions = [index for index, char in enumerate(line) if char == "#"]
    return positions[1] if len(positions) > 1 else None


def _allow_entries() -> list[str]:
    """The lines of the 2.0 template's ``item-context`` allow list."""
    lines = TEMPLATE.read_text().splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("#   allow:"))
    entries = []
    for line in lines[start + 1 :]:
        if not line.startswith("#   - "):
            break
        entries.append(line)
    assert entries, TEMPLATE
    return entries


def test_every_allow_comment_aligns_with_the_allow_comment() -> None:
    """Criterion 5: on the base ``heatwave-timeline`` and ``posts`` sit one left."""
    lines = TEMPLATE.read_text().splitlines()
    allow = next(line for line in lines if line.startswith("#   allow:"))
    column = _inline_comment_column(allow)
    assert column is not None, allow
    entries = _allow_entries()
    commented = {line: _inline_comment_column(line) for line in entries}
    assert sum(value is not None for value in commented.values()) >= 4, commented
    for line, entry_column in commented.items():
        if entry_column is not None:
            assert entry_column == column, line


def test_the_two_reflowed_comment_lines_keep_their_text() -> None:
    """Criterion 5: the change is whitespace only; collapsing runs of spaces matches."""
    expected = {
        "# - heatwave-timeline # a time-indexed state: scope it to the current phase",
        "# - posts # a per-account follow feed, scoped below",
    }
    collapsed = {" ".join(line.split()) for line in _allow_entries()}
    assert expected <= collapsed, collapsed


def test_the_kept_1_0_hash_fixture_still_holds() -> None:
    """Criterion 5: the 1.0 files are untouched; this test runs the existing pin."""
    import json

    kept = WORKFLOWS / "three-layer-study" / "versions" / "1.0"
    recorded = json.loads((TESTS / "fixtures" / "three_layer_study_1_0_sha256.json").read_text())[
        "files"
    ]
    import hashlib

    for relative, digest in recorded.items():
        assert hashlib.sha256((kept / relative).read_bytes()).hexdigest() == digest, relative


# --- theory draft request blank line --------------------------------------------------


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A service with a stored three-layer-study package, as #193's test builds it."""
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


def _newlines_before(request: str, marker: str) -> int:
    prefix = request.partition(marker)[0]
    assert prefix != request, f"request has no {marker!r}"
    return len(prefix) - len(prefix.rstrip("\n"))


def _last_line_before(request: str, marker: str) -> str:
    prefix = request.partition(marker)[0].rstrip("\n")
    return prefix.rsplit("\n", 1)[-1]


DECLARED_LAST_LINE = (
    "A `mechanism_binding` names one of the listed mechanism ids and never a process id."
)
NONE_LAST_LINE = "A mechanism relation is written without an execution binding, as an annotation."


@pytest.mark.parametrize(
    ("package", "last_line"),
    [
        pytest.param("_base_package", DECLARED_LAST_LINE, id="declared"),
        pytest.param("_empty_package", NONE_LAST_LINE, id="none"),
    ],
)
def test_the_theory_draft_request_has_one_empty_line_before_schema_files(
    service, package: str, last_line: str
) -> None:
    """Criterion 6: on the base the declared-inputs block runs into ``Schema files:``."""
    getattr(THEORY, package)(service)
    draft = THEORY._requests(service, "theory")["draft"]
    assert _last_line_before(draft, "Schema files:") == last_line
    assert _newlines_before(draft, "Schema files:") == 2, _last_line_before(draft, "Schema files:")


@pytest.mark.parametrize("stage_id", OTHER_STAGES)
def test_other_stage_draft_requests_keep_the_base_boundary(service, stage_id: str) -> None:
    """Criterion 7: no empty line appears before ``Schema files:`` in other stages."""
    THEORY._base_package(service)
    draft = THEORY._requests(service, stage_id)["draft"]
    assert _newlines_before(draft, "Schema files:") == 1, _last_line_before(draft, "Schema files:")


def test_the_theory_evaluation_request_is_unchanged(service) -> None:
    """Criterion 7: the evaluation request still has one blank line after the block."""
    THEORY._base_package(service)
    evaluation = THEORY._requests(service, "theory")["evaluation"]
    index = evaluation.index(DECLARED_LAST_LINE) + len(DECLARED_LAST_LINE)
    assert evaluation[index:].startswith("\n\n## Relevant checklist state"), evaluation[
        index : index + 80
    ]
