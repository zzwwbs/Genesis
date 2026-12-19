"""A bound declaration states its `evidence_refs` under an elicitation record.

Slice `elicitation-declaration-evidence-required` (Issue #323). Before it,
`evidence_refs` in `code/declarations.yaml` was optional everywhere: a package
created by an elicitation session compiled with bound declarations that cited
none of the session's statements. Design note T4 requires `evidence_refs` "for
a package with an elicitation record".

These tests pin that:

- under a `package_provenance` record whose `origin` is exactly
  `"elicitation"`, a bound declaration whose `evidence_refs` is absent, empty,
  or holds only blank strings is refused with `DECLARATION_UNSTATED`, one issue
  per declaration naming its id and `evidence_refs`, and no build is written;
- the refs are not resolved: any non-blank string states them;
- an unbound declaration, and every other record or none, require nothing new;
- the issue comes in T4's order, after the declaration's assumption and
  rationale issues, and #317's and #321's reports are otherwise unchanged;
- no hash moves, and the architecture page states the rule.

Packages are written in `tmp_path` or the test's workspace. Nothing calls a
provider and no Mode-B runner is run.
"""

from __future__ import annotations

import copy
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.service import GenesisService
from tests.private_documents import read_private

UNSTATED = "DECLARATION_UNSTATED"
INVALID = "DECLARATION_INVALID"
GATE = "PACKAGE_CODE_UNDECLARED"
FIELD = "evidence_refs"
STUDY_ID = "evidence-study"
SCORE = 111

RULES = f"""\
def score(invocation):
    return {{"counter": {SCORE}}}


def draw(invocation, rng):
    return {{"ticks": 1000 + rng.randint(0, 5)}}


def other(invocation):
    return {{"counter": 1}}
"""

COMPUTATIONAL = ("proc-score", "package:rules:score", "computational")
STOCHASTIC = ("proc-draw", "package:rules:draw", "stochastic")

ELICITATION = {"origin": "elicitation", "sessions": ["session-1"]}
IMPORTED = {"origin": "imported", "imported_at": "2026-12-10T00:00:00+00:00", "sessions": []}
UNKNOWN = {"origin": "unknown", "sessions": []}
# The `absent` sentinel: no record at all.
ABSENT = object()
_DROP = object()

FIXTURE = Path(__file__).parent / "fixtures" / "specification"
# tests/test_package_code_in_closure.py's pins for tests/fixtures/specification.
FIXTURE_IDENTITY = (
    "238be08bdf7891d0c216919f5cd908862598ba40bc2f2a4d6567cb920f58b3e3",
    "f892ed677216e9212c103a97ce511a26183d7c62f59000603d077b0f2c828323",
    "c9b4cb569cf0f5fe81ba17afa36acad00fa605e52a46bd53709afe02e1c1923a",
)
# tests/test_undeclared_package_code_compile_gate.py's golden build hashes.
GOLDEN_BUILD_HASHES = {
    "clickbait_mini": "d07c8e1f07d11f96b1c96325bbb799333ac7c977d68247869a79f98dff81c2fe",
    "community_formation": "da57752b487a4af7641119fb3b1cde3f03e4403de1c2a6f101999cd6447d12af",
    "platform_governance": "9983617e10a3a5e77a52b91a33073d27f9bd7eca5e65a0c65898fbf71762612c",
}

T4_EARLIER = ("DECLARATION_DUPLICATE", "DECLARATION_NO_CODE", "DECLARATION_RANDOM_MODE")


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name in {"rules", "helpers", "package"}:
            sys.modules.pop(name, None)


def _process(process_id: str, reference: str, mode: str = "computational") -> dict[str, Any]:
    key = "function" if mode == "stochastic" else "entry_point"
    field = "ticks" if mode == "stochastic" else "counter"
    return {
        "id": process_id,
        "executor": {"mode": mode, "parameters": {key: reference}},
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": field, "op": "set"}],
    }


def _package(
    root: Path,
    processes: list[dict[str, Any]],
    *,
    declarations: Any = None,
    code: dict[str, str] | None = None,
    name: str = "pkg",
) -> Path:
    """A minimal valid package under ``root`` with `code/rules.py`."""
    source = root / name
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    files: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": ["counter", "ticks"]}],
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 0},
                {"id": "ticks", "value_type": "integer", "initial": 0},
            ],
        },
        "openness": {"processes": processes},
    }
    for file_name, value in files.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    for relative, text in (code if code is not None else {"rules.py": RULES}).items():
        path = source / "code" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if declarations is not None:
        path = source / "code" / "declarations.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(declarations, sort_keys=False))
    return source


def _entry(
    declaration_id: str = "score-rule",
    module: str = "rules",
    function: str = "score",
    *,
    draws_random: bool = False,
    refs: Any = _DROP,
) -> dict[str, Any]:
    """A declaration that passes #317's checks; ``refs`` is its `evidence_refs`,
    left out when not given."""
    entry: dict[str, Any] = {
        "id": declaration_id,
        "module": module,
        "function": function,
        "assumption": f"The {function} rule sets its state.",
        "draws_random": draws_random,
        "rationale": "No core executor carries this rule.",
    }
    if refs is not _DROP:
        entry[FIELD] = copy.deepcopy(refs)
    return entry


def _declarations(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.0", "study_id": STUDY_ID, "functions": list(entries)}


def _score_entry(refs: Any = _DROP) -> dict[str, Any]:
    return _entry("score-rule", refs=refs)


def _draw_entry(refs: Any = _DROP) -> dict[str, Any]:
    return _entry("draw-rule", function="draw", draws_random=True, refs=refs)


def _both_processes() -> list[dict[str, Any]]:
    return [_process(*COMPUTATIONAL), _process(*STOCHASTIC)]


def _both_package(root: Path, score_refs: Any = _DROP, draw_refs: Any = _DROP) -> Path:
    """Both processes bound to passing declarations with the given refs."""
    declarations = _declarations(_score_entry(score_refs), _draw_entry(draw_refs))
    return _package(root, _both_processes(), declarations=declarations)


def _compiler(source: Path, record: Any = ABSENT) -> StudyCompiler:
    if record is ABSENT:
        return StudyCompiler(source)
    return StudyCompiler(source, package_provenance=copy.deepcopy(record))


def _issues_of(error: BaseException) -> list[tuple[str, str]]:
    """(code, text) for each issue of a compile refusal; the text joins the
    message and any related ids."""
    records = getattr(error, "issues", None)
    if records is not None:
        return [
            (
                str(getattr(r, "code", "")),
                f"{getattr(r, 'message', '')} {' '.join(map(str, getattr(r, 'related_ids', ())))}",
            )
            for r in records
        ]
    issues = []
    for line in str(error).splitlines():
        code, _, rest = line.partition(":")
        issues.append((code.strip(), rest))
    return issues


def _refused(action: Callable[[], Any], output: Path) -> list[tuple[str, str]]:
    with pytest.raises(ValueError) as caught:
        action()
    assert not output.exists(), "a refused compile wrote a build"
    return _issues_of(caught.value)


def _compiler_issues(source: Path, output: Path, record: Any = ABSENT) -> list[tuple[str, str]]:
    return _refused(lambda: _compiler(source, record).compile(output), output)


def _compiles(source: Path, output: Path, record: Any = ABSENT) -> Path:
    build = Path(_compiler(source, record).compile(output).path)
    assert (build / "build_manifest.json").is_file()
    return build


def _codes(issues: list[tuple[str, str]]) -> list[str]:
    return [code for code, _text in issues]


def _evidence_issues(issues: list[tuple[str, str]]) -> list[str]:
    return [text for code, text in issues if code == UNSTATED and FIELD in text]


def _assert_evidence_named(issues: list[tuple[str, str]], declaration_ids: list[str]) -> None:
    """Exactly one `evidence_refs` issue per declaration, and nothing else."""
    assert _codes(issues) == [UNSTATED] * len(declaration_ids), issues
    evidence = _evidence_issues(issues)
    assert len(evidence) == len(declaration_ids), issues
    for declaration_id in declaration_ids:
        named = [text for text in evidence if declaration_id in text]
        assert len(named) == 1, (declaration_id, issues)


def _identity(build: Path) -> tuple[str, str, str]:
    manifest = json.loads((build / "build_manifest.json").read_text())
    return (
        str(manifest["source_hash"]),
        str(manifest["build_hash"]),
        str(manifest["package_closure_digest"]),
    )


@pytest.fixture
def service(tmp_path: Path) -> Iterator[GenesisService]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    opened = GenesisService(workspace)
    try:
        yield opened
    finally:
        opened.close()


def _spec_dir(service: GenesisService) -> Path:
    return service.workspace / ".genesis" / "specifications" / STUDY_ID


def _import_and_approve(service: GenesisService, source: Path) -> None:
    service.import_package(source)
    version = int(service.get_specification(STUDY_ID)["version"])
    service.approve_specification(STUDY_ID, version, "researcher")


def _write_provenance(service: GenesisService, record: Any) -> None:
    path = _spec_dir(service) / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["provenance"] = copy.deepcopy(record)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True))


def _stored(service: GenesisService, source: Path, record: Any) -> None:
    """Import and approve ``source``; then, unless ``record`` is None, replace
    the stored record with ``record``."""
    _import_and_approve(service, source)
    if record is not None:
        _write_provenance(service, record)
    assert service.get_specification(STUDY_ID)["status"] == "approved"


def _keyed_compile(service: GenesisService, name: str = "build") -> dict[str, Any]:
    return service.compile_study(None, f"builds/{name}", specification_id=STUDY_ID)


def _keyed_issues(service: GenesisService) -> list[tuple[str, str]]:
    output = service.workspace / "builds" / "keyed"
    issues = _refused(lambda: _keyed_compile(service, "keyed"), output)
    assert list(service.persistence.list_study_builds()) == []
    return issues


# --- 1. Missing evidence is refused under an elicitation record ----------------

MISSING = [_DROP, [], [""], ["  "]]
MISSING_IDS = ["absent", "empty", "one-empty-string", "one-blank-string"]

WHICH = {
    "both": (True, True),
    "computational": (True, False),
    "stochastic": (False, True),
}


def _missing_package(root: Path, refs: Any, which: str) -> tuple[Path, list[str]]:
    score_missing, draw_missing = WHICH[which]
    stated = ["turn-1"]
    source = _both_package(
        root,
        score_refs=refs if score_missing else stated,
        draw_refs=refs if draw_missing else stated,
    )
    named = [
        declaration_id
        for declaration_id, missing in (("score-rule", score_missing), ("draw-rule", draw_missing))
        if missing
    ]
    return source, named


@pytest.mark.parametrize("which", list(WHICH))
@pytest.mark.parametrize("refs", MISSING, ids=MISSING_IDS)
def test_the_compiler_refuses_a_bound_declaration_without_evidence(
    tmp_path: Path, refs: Any, which: str
) -> None:
    """Criterion 1, through `StudyCompiler` with the elicitation record."""
    source, named = _missing_package(tmp_path, refs, which)
    issues = _compiler_issues(source, tmp_path / "build", ELICITATION)
    _assert_evidence_named(issues, named)


@pytest.mark.parametrize("which", list(WHICH))
@pytest.mark.parametrize("refs", MISSING, ids=MISSING_IDS)
def test_a_stored_elicitation_specification_without_evidence_is_refused(
    service: GenesisService, refs: Any, which: str
) -> None:
    """Criterion 1, through `compile_study(None, ..., specification_id=...)`."""
    source, named = _missing_package(service.workspace, refs, which)
    _stored(service, source, ELICITATION)
    _assert_evidence_named(_keyed_issues(service), named)


# --- 2. Stated evidence compiles, and is not resolved --------------------------

STATED = [["turn-1", ""], ["no-such-turn"]]
STATED_IDS = ["one-non-blank", "names-no-turn"]


@pytest.mark.parametrize("refs", STATED, ids=STATED_IDS)
def test_the_compiler_accepts_stated_evidence(tmp_path: Path, refs: list[str]) -> None:
    """Criterion 2, through `StudyCompiler` with the elicitation record."""
    source = _both_package(tmp_path, refs, refs)
    _compiles(source, tmp_path / "build", ELICITATION)


@pytest.mark.parametrize("refs", STATED, ids=STATED_IDS)
def test_a_stored_elicitation_specification_with_stated_evidence_compiles(
    service: GenesisService, refs: list[str]
) -> None:
    """Criterion 2, through `compile_study(None, ..., specification_id=...)`."""
    _stored(service, _both_package(service.workspace, refs, refs), ELICITATION)
    assert Path(_keyed_compile(service)["path"]).is_dir()


# --- 3. An unbound declaration needs no evidence -------------------------------


def test_an_unbound_declaration_alone_compiles_without_evidence(tmp_path: Path) -> None:
    """Criterion 3: no process binds the declaration."""
    declarations = _declarations(_entry("other-rule", function="other"))
    source = _package(tmp_path, [], declarations=declarations)
    _compiles(source, tmp_path / "build", ELICITATION)


def test_an_unbound_declaration_beside_a_stated_bound_one_compiles(tmp_path: Path) -> None:
    """Criterion 3: beside a bound declaration that states its refs."""
    declarations = _declarations(
        _score_entry(["turn-1"]),
        _draw_entry(["turn-2"]),
        _entry("other-rule", function="other"),
    )
    source = _package(tmp_path, _both_processes(), declarations=declarations)
    _compiles(source, tmp_path / "build", ELICITATION)


# --- 4. No other record, and no record, requires evidence ----------------------

OTHER_RECORDS = [
    ABSENT,
    {"origin": "imported"},
    {"origin": "unknown"},
    {"sessions": ["session-1"]},
    "elicitation",
    {"origin": "Elicitation"},
]
OTHER_RECORD_IDS = [
    "absent",
    "imported",
    "unknown",
    "origin-absent",
    "not-a-mapping",
    "capitalised",
]


@pytest.mark.parametrize("record", OTHER_RECORDS, ids=OTHER_RECORD_IDS)
def test_the_compiler_needs_no_evidence_under_another_record(tmp_path: Path, record: Any) -> None:
    """Criterion 4, through `StudyCompiler`."""
    _compiles(_both_package(tmp_path), tmp_path / "build", record)


def test_a_path_compile_study_needs_no_evidence(service: GenesisService) -> None:
    """Criterion 4, through `compile_study` with a path."""
    compiled = service.compile_study(_both_package(service.workspace), "builds/path")
    assert Path(compiled["path"]).is_dir()


@pytest.mark.parametrize("record", [None, UNKNOWN], ids=["as-imported", "unknown"])
def test_a_stored_imported_or_unknown_specification_needs_no_evidence(
    service: GenesisService, record: Any
) -> None:
    """Criterion 4, through `compile_study(None, ..., specification_id=...)`."""
    _stored(service, _both_package(service.workspace), record)
    if record is None:
        assert service.get_specification(STUDY_ID)["provenance"]["origin"] == "imported"
    assert Path(_keyed_compile(service)["path"]).is_dir()


# --- 5. T4's order -------------------------------------------------------------


def test_a_declaration_stating_nothing_gets_three_issues_in_order(tmp_path: Path) -> None:
    """Criterion 5: assumption, rationale, then evidence_refs."""
    entry = _score_entry()
    del entry["assumption"]
    del entry["rationale"]
    source = _package(tmp_path, [_process(*COMPUTATIONAL)], declarations=_declarations(entry))
    issues = _compiler_issues(source, tmp_path / "build", ELICITATION)
    assert _codes(issues) == [UNSTATED] * 3, issues
    fields = []
    for _code, text in issues:
        named = [field for field in ("assumption", "rationale", FIELD) if field in text]
        assert len(named) == 1, issues
        fields.append(named[0])
    assert fields == ["assumption", "rationale", FIELD], issues
    assert all("score-rule" in text for _code, text in issues), issues


def _multi_fault_package(root: Path) -> Path:
    """The package of `test_every_fault_is_reported_once_in_the_note_order` in
    tests/test_declarations_checked_at_compile.py, with no `evidence_refs`."""
    alpha = _entry("decl-alpha", module="absent", function="score", draws_random=True)
    del alpha["assumption"]
    beta = _entry("decl-beta", function="draw", draws_random=False)
    del beta["rationale"]
    twin_one = _entry("decl-twin", function="tick")
    twin_two = _entry("decl-twin", function="tock")
    rules = RULES + (
        "\n\ndef tick(invocation):\n    return {}\n\n\ndef tock(invocation):\n    return {}\n"
    )
    return _package(
        root,
        [
            _process("proc-alpha", "package:absent:score"),
            _process("proc-beta", "package:rules:draw", mode="stochastic"),
        ],
        code={"rules.py": rules},
        declarations=_declarations(twin_one, alpha, beta, twin_two),
    )


def test_the_multi_fault_package_adds_only_evidence_issues_in_t4_order(tmp_path: Path) -> None:
    """Criterion 5: the record-less report, plus one evidence issue per bound
    declaration, each after the earlier checks and its own statements."""
    source = _multi_fault_package(tmp_path)
    baseline = _compiler_issues(source, tmp_path / "build-none")
    elicited = _compiler_issues(source, tmp_path / "build-elicitation", ELICITATION)
    added = [issue for issue in elicited if issue[0] == UNSTATED and FIELD in issue[1]]
    assert [issue for issue in elicited if issue not in added] == baseline, (baseline, elicited)
    assert not _evidence_issues(baseline), baseline
    for declaration_id in ("decl-alpha", "decl-beta"):
        own = [index for index, issue in enumerate(added) if declaration_id in issue[1]]
        assert len(own) == 1, (declaration_id, elicited)
    assert len(added) == 2, elicited
    last_earlier = max(index for index, (code, _t) in enumerate(elicited) if code in T4_EARLIER)
    for issue in added:
        position = elicited.index(issue)
        assert position > last_earlier, elicited
        declaration_id = "decl-alpha" if "decl-alpha" in issue[1] else "decl-beta"
        statements = [
            index
            for index, (code, text) in enumerate(elicited)
            if code == UNSTATED and declaration_id in text and FIELD not in text
        ]
        assert statements, elicited
        assert position > max(statements), elicited


# --- 6. A malformed value is reported by shape and by presence -----------------

MALFORMED = ["turn-1", [3]]
MALFORMED_IDS = ["a-string", "a-list-of-int"]


@pytest.mark.parametrize("refs", MALFORMED, ids=MALFORMED_IDS)
def test_malformed_evidence_is_invalid_and_unstated_under_elicitation(
    tmp_path: Path, refs: Any
) -> None:
    """Criterion 6: #317's `DECLARATION_INVALID` and `DECLARATION_UNSTATED`."""
    declarations = _declarations(_score_entry(refs))
    source = _package(tmp_path, [_process(*COMPUTATIONAL)], declarations=declarations)
    issues = _compiler_issues(source, tmp_path / "build", ELICITATION)
    assert sorted(_codes(issues)) == [INVALID, UNSTATED], issues
    evidence = _evidence_issues(issues)
    assert len(evidence) == 1 and "score-rule" in evidence[0], issues


@pytest.mark.parametrize("record", [ABSENT, IMPORTED], ids=["absent", "imported"])
@pytest.mark.parametrize("refs", MALFORMED, ids=MALFORMED_IDS)
def test_malformed_evidence_is_invalid_alone_under_another_record(
    tmp_path: Path, refs: Any, record: Any
) -> None:
    """Criterion 6: `DECLARATION_INVALID` alone, as at f32c33a."""
    declarations = _declarations(_score_entry(refs))
    source = _package(tmp_path, [_process(*COMPUTATIONAL)], declarations=declarations)
    issues = _compiler_issues(source, tmp_path / "build", record)
    assert _codes(issues) == [INVALID], issues


# --- 7. An undeclared reference keeps the gate's issue alone -------------------


def test_an_undeclared_reference_is_refused_by_the_gate_alone(tmp_path: Path) -> None:
    """Criterion 7: no declaration binds it, so no `evidence_refs` issue."""
    declarations = _declarations(_entry("other-rule", function="other"))
    source = _package(tmp_path, _both_processes(), declarations=declarations)
    issues = _compiler_issues(source, tmp_path / "build", ELICITATION)
    assert _codes(issues) == [GATE, GATE], issues
    assert not _evidence_issues(issues), issues


# --- 8. No hash moves ----------------------------------------------------------

IDENTITY_RECORDS = [ABSENT, IMPORTED, ELICITATION, UNKNOWN]
IDENTITY_IDS = ["absent", "imported", "elicitation", "unknown"]


def test_a_package_stating_its_refs_has_one_identity_under_every_record(
    tmp_path: Path,
) -> None:
    """Criterion 8: the record enters none of the three hashes."""
    source = _both_package(tmp_path, ["turn-1"], ["turn-2"])
    identities = {
        name: _identity(_compiles(source, tmp_path / name, record))
        for name, record in zip(IDENTITY_IDS, IDENTITY_RECORDS, strict=True)
    }
    assert len(set(identities.values())) == 1, identities


@pytest.mark.parametrize("record", IDENTITY_RECORDS, ids=IDENTITY_IDS)
def test_the_fixture_specification_keeps_its_pinned_identity(tmp_path: Path, record: Any) -> None:
    """Criterion 8: `tests/fixtures/specification` under each record."""
    build = _compiles(FIXTURE, tmp_path / "build", record)
    assert _identity(build) == FIXTURE_IDENTITY


@pytest.mark.parametrize("name", list(GOLDEN_BUILD_HASHES))
def test_a_golden_study_keeps_its_build_hash_under_an_elicitation_record(
    tmp_path: Path, name: str
) -> None:
    """Criterion 8: each golden study compiles with its pinned build hash."""
    source = Path(__file__).parent / "golden_studies" / name
    build = _compiler(source, ELICITATION).compile(tmp_path / "build")
    assert build.build_hash == GOLDEN_BUILD_HASHES[name]


# --- 10. The architecture page -------------------------------------------------


def test_the_architecture_page_states_the_evidence_rule() -> None:
    """Criterion 10: the "Study-code references" paragraph says `evidence_refs`
    is required of a bound declaration under an elicitation record, that the
    refs are not resolved against turns, and that a path, CLI, guided, imported
    or unknown compile does not require them."""
    text = read_private(Path(__file__).parents[1] / "docs" / "GENESIS_Architecture.md")
    paragraphs = [p for p in text.split("\n\n") if p.startswith("**Study-code references.**")]
    assert len(paragraphs) == 1
    paragraph = paragraphs[0]
    assert UNSTATED in paragraph
    assert paragraph.count(FIELD) >= 2, "the paragraph names evidence_refs only as optional"
    assert '"elicitation"' in paragraph or "`elicitation`" in paragraph
    assert "turns" in paragraph
    assert "unknown" in paragraph
    for caller in ("path", "CLI", "guided", "imported"):
        assert caller in paragraph, caller
