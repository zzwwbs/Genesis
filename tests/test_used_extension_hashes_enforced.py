"""A resume, replay or conformance check refuses a changed used extension (Issue #357).

Design note T7, known gap 3: the changed-code check on a resume or a replay
read only ``manifest["executor_code"]``, so a run whose frozen manifest records
an extension it used went on under other code once that extension was
re-registered, or failed half-way (leaving a failed run or child behind) once
it was unregistered. Now every resume (``execute_run``, ``resume_run``, a
paused replay child included) refuses with ``RUN_CODE_CHANGED``, and every
full, partial or branch replay and every conformance check refuses with
``REPLAY_CODE_CHANGED``, naming the extension, before anything is written.

Only extensions both bound by the build's ``processes.json`` and named in the
frozen ``manifest["extensions"]`` are compared, and only on their integrity
hash. A manifest with no ``extensions`` key is not compared.

Entry points: ``GenesisService.register_extension``, ``create_specification``,
``approve_specification``, ``compile_study``, ``create_run``, ``execute_run``,
``resume_run``, ``transition_run``, ``replay_preview``, ``replay_run``,
``check_conformance``, ``get_run``, ``list_runs`` and ``trace_run``. A frozen
record of another shape is stored through ``persistence.attach_run_manifest``,
as #355's tests do. A registered extension is changed or removed by rewriting
the workspace's ``.genesis/extensions.json`` and opening a new
``GenesisService`` on the workspace, as the Issue's reproduction does.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests import used_extension_executors
from tests.private_documents import read_private
from tests.test_used_extensions_pinned import (
    ALPHA,
    BETA,
    GAMMA,
    _numbered_items,
    _register,
    _section,
)

ROOT = Path(__file__).resolve().parents[1]
DESIGN_NOTE = ROOT / "docs" / "plans" / "2026-12-10-one-package-one-record-design.md"
ARCHITECTURE = ROOT / "docs" / "GENESIS_Architecture.md"
README = ROOT / "README.md"
ISSUE = "#357"

STUDY = "hash-study"
CONDITION = {"id": "strict", "factors": {"policy": "strict"}}

# How a used extension is made to differ from its frozen record.
CHANGED = "changed"  # registered under other code, so another integrity hash
MISSING = "missing"  # its registration record is removed
NO_REGISTRY = "no-registry"  # the workspace has no extension store at all
CHANGES = [CHANGED, MISSING, NO_REGISTRY]
CHANGED_OR_MISSING = [CHANGED, MISSING]


# -- the workspace ---------------------------------------------------------------------


class Workspace:
    """A workspace whose service is reopened after its extension store is rewritten."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.service = GenesisService(root)

    @property
    def store(self) -> Path:
        return self.root / ".genesis" / "extensions.json"

    def reopen(self) -> GenesisService:
        self.service.close()
        self.service = GenesisService(self.root)
        return self.service

    def records(self) -> list[dict[str, Any]]:
        return json.loads(self.store.read_text())

    def rewrite(self, edit: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]) -> None:
        self.service.close()
        self.store.write_text(json.dumps(edit(self.records()), indent=2) + "\n")
        self.service = GenesisService(self.root)

    def change(self, extension_id: str, how: str) -> GenesisService:
        """Make ``extension_id`` differ from its frozen record, and reopen the service."""
        if how == NO_REGISTRY:
            self.service.close()
            self.store.unlink()
            self.service = GenesisService(self.root)
        elif how == MISSING:
            self.rewrite(lambda records: [r for r in records if r["id"] != extension_id])
        elif how == CHANGED:
            # The id now names gamma's code, carrying gamma's own (valid) hash,
            # so the registry reloads it with an integrity hash that differs
            # from the one the run froze.
            def edit(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
                other = next(r for r in records if r["id"] == GAMMA)
                for record in records:
                    if record["id"] == extension_id:
                        record["entry_point"] = other["entry_point"]
                        record["integrity_hash"] = other["integrity_hash"]
                return records

            before = self._hash(extension_id)
            self.rewrite(edit)
            after = self._hash(extension_id)
            assert after is not None and after != before, (before, after)
        else:  # pragma: no cover - a test names an unknown change
            raise AssertionError(how)
        if how != CHANGED:
            assert self._hash(extension_id) is None
        return self.service

    def _hash(self, extension_id: str) -> str | None:
        registry = self.service._extensions
        if registry is None:
            return None
        for manifest in registry.manifests():
            if manifest.id == extension_id:
                return str(manifest.integrity_hash)
        return None


@pytest.fixture
def ws(tmp_path: Path) -> Iterator[Workspace]:
    workspace = Workspace(tmp_path / "workspace")
    try:
        yield workspace
    finally:
        used_extension_executors.CALL_HOOKS.clear()
        workspace.service.close()


# -- building and running --------------------------------------------------------------


def _extension_process(process_id: str, extension_ref: str) -> dict[str, Any]:
    return {
        "id": process_id,
        "executor": {
            "mode": "extension",
            "extension_ref": extension_ref,
            # The process names the branchable factor, so a branch has an effect.
            "parameters": {"reads_condition": ["condition.factors.policy"]},
        },
        "context_policy": "public",
        "trigger": {"phase": 0, "repeat": True},
    }


def _compile(
    service: GenesisService,
    processes: list[dict[str, Any]] | None = None,
    *,
    study_id: str = STUDY,
    domain: dict[str, Any] | None = None,
) -> str:
    """Compile a three-round study with a branchable factor; return the build path."""
    payload = {
        "id": study_id,
        "title": "used extension hashes",
        "processes": processes if processes is not None else [_extension_process("probe", ALPHA)],
        "theory": {"theory_family": "exploratory"},
        "domain": domain or {},
        "protocol": {
            "time_model": {"type": "rounds", "start": 0, "end": 3},
            "factors": [{"id": "policy", "levels": ["strict", "lenient"], "branchable": True}],
        },
        "outcomes": [],
        "models": [],
    }
    draft = service.create_specification(payload)
    service.approve_specification(study_id, draft["version"], "researcher")
    compiled = service.compile_study(None, f"builds/{study_id}", specification_id=study_id)
    return str(compiled["path"])


def _setup(ws: Workspace, **kwargs: Any) -> str:
    for extension_id in (ALPHA, BETA, GAMMA):
        _register(ws.service, extension_id)
    return _compile(ws.service, **kwargs)


def _create(service: GenesisService, run_id: str, build: str, study_id: str = STUDY) -> None:
    service.create_run(
        {
            "id": run_id,
            "study_id": study_id,
            "build": build,
            "condition_id": CONDITION["id"],
            "condition": copy.deepcopy(CONDITION),
        }
    )


def _completed(ws: Workspace, run_id: str, build: str, study_id: str = STUDY) -> None:
    _create(ws.service, run_id, build, study_id)
    result = ws.service.execute_run(run_id)
    assert result["status"] == "completed", result


def _pause_at_phase_one(ws: Workspace, matches: Callable[[str], bool]) -> None:
    """While ``alpha`` runs at phase 1 of a matching run, pause that run."""

    def hook(invocation: Any) -> None:
        run_id = str(invocation.run_id)
        if not matches(run_id) or int(invocation.phase) != 1:
            return
        run = ws.service.get_run(run_id)
        if run["status"] == "running":
            ws.service.transition_run(run_id, "paused", run["version"])

    used_extension_executors.CALL_HOOKS.append(hook)


def _paused(ws: Workspace, run_id: str, build: str, study_id: str = STUDY) -> None:
    """A run frozen and executed through phase 1, then paused by its own extension."""
    _create(ws.service, run_id, build, study_id)
    _pause_at_phase_one(ws, lambda candidate: candidate == run_id)
    try:
        result = ws.service.execute_run(run_id)
    finally:
        used_extension_executors.CALL_HOOKS.clear()
    assert result["status"] == "paused", result
    run = ws.service.get_run(run_id)
    assert ALPHA in run["manifest"]["extensions"], run["manifest"].get("extensions")


def _record(service: GenesisService, run_id: str) -> tuple[Any, ...]:
    """What a refusal must leave as it was: the record, its executions and its ledger."""
    run = service.get_run(run_id)
    latest = service.persistence.latest_state(run_id)
    return (
        run["status"],
        run["version"],
        json.dumps(run.get("manifest"), sort_keys=True, default=str),
        json.dumps(run.get("executions") or [], sort_keys=True, default=str),
        json.dumps(
            [dict(event) for event in service.trace_run(run_id, evidence=False)],
            sort_keys=True,
            default=str,
        ),
        service.persistence.event_marker(run_id),
        service.persistence.state_versions(run_id),
        None if latest is None else hashlib.sha256(latest[1]).hexdigest(),
    )


def _run_ids(service: GenesisService) -> set[str]:
    return {str(run["id"]) for run in service.list_runs()}


def _refusal(code: str, call: Callable[[], Any]) -> str:
    with pytest.raises(ValueError) as raised:
        call()
    message = str(raised.value)
    assert message.startswith(f"{code}:"), message
    return message


def _replay_kwargs(service: GenesisService, source: str, mode: ReplayMode) -> dict[str, Any]:
    """A valid request for ``mode``; a branch carries its confirmed preview token."""
    if mode == ReplayMode.FULL:
        return {}
    kwargs: dict[str, Any] = {"boundary": "phase:1"}
    if mode == ReplayMode.BRANCH:
        kwargs["justification"] = "a lenient policy from phase 1"
        kwargs["overrides"] = {"policy": "lenient"}
    if mode in (ReplayMode.PARTIAL, ReplayMode.BRANCH):
        preview = service.replay_preview(source, mode=mode, **kwargs)
        kwargs["preview_token"] = preview["preview_token"]
    return kwargs


REPLAY_MODES = [ReplayMode.FULL, ReplayMode.PARTIAL, ReplayMode.BRANCH]
REPLAY_IDS = ["full", "partial", "branch"]


# -- Criteria 1 and 2: a resume through execute_run ------------------------------------


@pytest.mark.parametrize("how", CHANGES)
def test_execute_run_refuses_a_changed_or_missing_used_extension(ws: Workspace, how: str) -> None:
    build = _setup(ws)
    _paused(ws, "p", build)
    service = ws.change(ALPHA, how)
    before = _record(service, "p")
    runs_before = _run_ids(service)

    message = _refusal("RUN_CODE_CHANGED", lambda: service.execute_run("p"))

    assert ALPHA in message, message
    assert _record(service, "p") == before
    assert service.get_run("p")["status"] == "paused"
    assert _run_ids(service) == runs_before


# -- Criterion 3: resume_run, and a paused replay child --------------------------------


@pytest.mark.parametrize("how", CHANGES)
def test_resume_run_refuses_a_changed_or_missing_used_extension(ws: Workspace, how: str) -> None:
    build = _setup(ws)
    _paused(ws, "p", build)
    service = ws.change(ALPHA, how)
    before = _record(service, "p")
    runs_before = _run_ids(service)

    message = _refusal("RUN_CODE_CHANGED", lambda: service.resume_run("p"))

    assert ALPHA in message, message
    assert _record(service, "p") == before
    assert service.get_run("p")["status"] == "paused"
    assert _run_ids(service) == runs_before


@pytest.mark.parametrize("how", CHANGED_OR_MISSING)
def test_resuming_a_paused_full_replay_child_is_refused(ws: Workspace, how: str) -> None:
    build = _setup(ws)
    _completed(ws, "r", build)
    _pause_at_phase_one(ws, lambda candidate: candidate.startswith("r-replay-"))
    try:
        replay = ws.service.replay_run("r", mode=ReplayMode.FULL)
    finally:
        used_extension_executors.CALL_HOOKS.clear()
    child = str(replay["run_id"])
    assert child != "r"
    frozen = ws.service.get_run(child)
    assert frozen["status"] == "paused", frozen["status"]
    assert ALPHA in frozen["manifest"]["extensions"], frozen["manifest"].get("extensions")

    service = ws.change(ALPHA, how)
    before = _record(service, child)
    runs_before = _run_ids(service)

    message = _refusal("RUN_CODE_CHANGED", lambda: service.resume_run(child))

    assert ALPHA in message, message
    assert _record(service, child) == before
    assert service.get_run(child)["status"] == "paused"
    assert _run_ids(service) == runs_before


# -- Criterion 4 (pin): an unchanged extension resumes ---------------------------------


def test_an_unchanged_used_extension_resumes(ws: Workspace) -> None:
    build = _setup(ws)
    _paused(ws, "p", build)
    service = ws.reopen()

    assert service.resume_run("p")["status"] == "completed"


# -- Criteria 5 and 6: full, partial and branch replay ---------------------------------


@pytest.mark.parametrize("how", CHANGES)
@pytest.mark.parametrize("mode", REPLAY_MODES, ids=REPLAY_IDS)
def test_replay_refuses_a_changed_or_missing_used_extension(
    ws: Workspace, mode: ReplayMode, how: str
) -> None:
    build = _setup(ws)
    _completed(ws, "r", build)
    service = ws.change(ALPHA, how)
    kwargs = _replay_kwargs(service, "r", mode)
    before = _record(service, "r")
    runs_before = _run_ids(service)

    message = _refusal("REPLAY_CODE_CHANGED", lambda: service.replay_run("r", mode=mode, **kwargs))

    assert ALPHA in message, message
    assert _run_ids(service) == runs_before
    assert _record(service, "r") == before


# -- Criterion 7: conformance ----------------------------------------------------------


@pytest.mark.parametrize("how", CHANGES)
def test_conformance_refuses_a_changed_or_missing_used_extension(ws: Workspace, how: str) -> None:
    build = _setup(ws)
    _completed(ws, "r", build)
    service = ws.change(ALPHA, how)
    before = _record(service, "r")
    runs_before = _run_ids(service)

    message = _refusal("REPLAY_CODE_CHANGED", lambda: service.check_conformance("r"))

    assert ALPHA in message, message
    assert _run_ids(service) == runs_before
    assert _record(service, "r") == before


# -- Criterion 8 (pin): artifact replay is unaffected ----------------------------------


@pytest.mark.parametrize("how", CHANGES)
def test_artifact_replay_is_unaffected(ws: Workspace, how: str) -> None:
    build = _setup(ws)
    _completed(ws, "r", build)
    artifact_ids = tuple(
        str(artifact["artifact_id"]) for artifact in ws.service.artifacts_for_run("r")
    )[:1]
    assert artifact_ids, "the source run retained no artifact"
    unchanged = ws.service.replay_run("r", mode=ReplayMode.ARTIFACT, artifact_ids=artifact_ids)

    service = ws.change(ALPHA, how)
    runs_before = _run_ids(service)
    after = service.replay_run("r", mode=ReplayMode.ARTIFACT, artifact_ids=artifact_ids)

    assert json.dumps(after, sort_keys=True, default=str) == json.dumps(
        unchanged, sort_keys=True, default=str
    )
    assert _run_ids(service) == runs_before


# -- Criterion 9: only used extensions are compared ------------------------------------


def _whole_registry_record(ws: Workspace, run_id: str, build: str, *, complete: bool) -> None:
    """A run whose frozen record names ``ext-alpha`` (bound) and ``ext-beta`` (not bound).

    Stored through ``persistence.attach_run_manifest``, as #355's legacy pin
    stores a manifest frozen before that change. The run is left paused, or,
    with ``complete``, resumed to completion.
    """
    service = ws.service
    registered = {record["id"]: record for record in ws.records()}
    _create(service, run_id, build)
    legacy = service._build_run_manifest(service.get_run(run_id))
    legacy["extensions"] = {
        ext: {
            "version": registered[ext]["version"],
            "integrity_hash": registered[ext]["integrity_hash"],
        }
        for ext in (ALPHA, BETA)
    }
    service.persistence.attach_run_manifest(run_id, copy.deepcopy(legacy))
    assert set(service.get_run(run_id)["manifest"]["extensions"]) == {ALPHA, BETA}
    run = service.get_run(run_id)
    service.transition_run(run_id, "paused", run["version"])
    if complete:
        assert service.execute_run(run_id)["status"] == "completed"


@pytest.mark.parametrize("how", CHANGED_OR_MISSING)
def test_a_change_to_a_recorded_but_unbound_extension_is_not_refused(
    ws: Workspace, how: str
) -> None:
    build = _setup(ws)
    _whole_registry_record(ws, "p", build, complete=False)
    _whole_registry_record(ws, "r", build, complete=True)
    service = ws.change(BETA, how)

    assert service.resume_run("p")["status"] == "completed"
    replay = service.replay_run("r", mode=ReplayMode.FULL)
    assert replay["run_id"] != "r"


@pytest.mark.parametrize("entry", ["resume", "replay"])
def test_a_changed_bound_extension_in_a_whole_registry_record_is_refused(
    ws: Workspace, entry: str
) -> None:
    build = _setup(ws)
    _whole_registry_record(ws, "p", build, complete=False)
    _whole_registry_record(ws, "r", build, complete=True)
    service = ws.change(ALPHA, CHANGED)
    runs_before = _run_ids(service)

    if entry == "resume":
        before = _record(service, "p")
        message = _refusal("RUN_CODE_CHANGED", lambda: service.resume_run("p"))
        assert _record(service, "p") == before
    else:
        before = _record(service, "r")
        message = _refusal(
            "REPLAY_CODE_CHANGED", lambda: service.replay_run("r", mode=ReplayMode.FULL)
        )
        assert _record(service, "r") == before

    assert ALPHA in message, message
    assert BETA not in message, message
    assert _run_ids(service) == runs_before


# -- Criterion 10 (pin): a record with no extensions key is not compared


def _record_without_extensions(ws: Workspace, run_id: str, build: str, *, complete: bool) -> None:
    service = ws.service
    _create(service, run_id, build)
    manifest = service._build_run_manifest(service.get_run(run_id))
    manifest.pop("extensions", None)
    service.persistence.attach_run_manifest(run_id, copy.deepcopy(manifest))
    assert "extensions" not in service.get_run(run_id)["manifest"]
    run = service.get_run(run_id)
    service.transition_run(run_id, "paused", run["version"])
    if complete:
        assert service.execute_run(run_id)["status"] == "completed"


def _not_refused_with(code: str, call: Callable[[], Any]) -> None:
    try:
        call()
    except ValueError as error:
        assert not str(error).startswith(f"{code}:"), str(error)


def test_a_record_without_extensions_is_not_compared(ws: Workspace) -> None:
    build = _setup(ws)
    _record_without_extensions(ws, "p", build, complete=False)
    _record_without_extensions(ws, "r", build, complete=True)
    service = ws.change(ALPHA, CHANGED)

    _not_refused_with("RUN_CODE_CHANGED", lambda: service.resume_run("p"))
    _not_refused_with("REPLAY_CODE_CHANGED", lambda: service.replay_run("r", mode=ReplayMode.FULL))


# -- Criterion 11: only the hash is compared -------------------------------------------


def test_a_version_only_change_resumes(ws: Workspace) -> None:
    build = _setup(ws)
    _paused(ws, "p", build)
    recorded = ws.service.get_run("p")["manifest"]["extensions"][ALPHA]

    def bump(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for record in records:
            if record["id"] == ALPHA:
                record["version"] = "9.9.9"
        return records

    ws.rewrite(bump)
    service = ws.service
    current = {m.id: m for m in service._extensions.manifests()}[ALPHA]  # type: ignore[union-attr]
    assert current.version != recorded["version"]
    assert current.integrity_hash == recorded["integrity_hash"]

    assert service.resume_run("p")["status"] == "completed"


# -- Criterion 12: outside code and a used extension, both changed


@pytest.fixture
def study_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Path]]:
    """An outside-code module on sys.path whose source a test can change."""
    directory = tmp_path / "code"
    directory.mkdir()
    name = f"hash_enforced_study_code_{abs(hash(tmp_path)) % 10**8}"
    path = directory / f"{name}.py"
    path.write_text(
        "def tick(invocation):\n"
        "    current = invocation.context.data.get('counter', 0) if invocation.context else 0\n"
        "    return {'counter': current + 1}\n"
    )
    monkeypatch.syspath_prepend(str(directory))
    yield name, path
    sys.modules.pop(name, None)


def _mixed_build(ws: Workspace, module: str) -> str:
    for extension_id in (ALPHA, BETA, GAMMA):
        _register(ws.service, extension_id)
    outside = {
        "id": "tick",
        "executor": {
            "mode": "computational",
            "parameters": {"entry_point": f"{module}:tick"},
        },
        "context_policy": "s",
        "trigger": {"phase": 0, "repeat": True},
        "state_effects": [{"field": "counter", "op": "set"}],
    }
    extension = _extension_process("probe", ALPHA)
    extension["context_policy"] = "s"
    return _compile(
        ws.service,
        [outside, extension],
        study_id="mixed-study",
        domain={
            "visibility": [{"id": "s", "allow": ["counter"]}],
            "states": [{"id": "counter", "value_type": "integer", "initial": 0}],
        },
    )


@pytest.mark.parametrize("entry", ["resume", "replay"])
def test_changed_outside_code_and_a_changed_used_extension_are_refused(
    ws: Workspace, study_module: tuple[str, Path], entry: str
) -> None:
    module, path = study_module
    build = _mixed_build(ws, module)
    if entry == "resume":
        _paused(ws, "p", build, study_id="mixed-study")
        assert "tick" in ws.service.get_run("p")["manifest"]["executor_code"]
    else:
        _completed(ws, "r", build, study_id="mixed-study")
        assert "tick" in ws.service.get_run("r")["manifest"]["executor_code"]
    path.write_text(path.read_text() + "\n# the settlement rule changed\n")
    service = ws.change(ALPHA, CHANGED)
    runs_before = _run_ids(service)

    if entry == "resume":
        before = _record(service, "p")
        _refusal("RUN_CODE_CHANGED", lambda: service.resume_run("p"))
        assert _record(service, "p") == before
    else:
        before = _record(service, "r")
        _refusal("REPLAY_CODE_CHANGED", lambda: service.replay_run("r", mode=ReplayMode.FULL))
        assert _record(service, "r") == before
    assert _run_ids(service) == runs_before


# -- Criterion 14: the design note -----------------------------------------------------


TODAYS_BEHAVIOUR_SHA256 = "33aeb696de298243269a05117c19f44dfe4819b1a00da6b57a8dfc51e2970d96"


def _t7_gap_bullets() -> list[str]:
    t7 = _section(read_private(DESIGN_NOTE), "T7")
    marker = t7.find("Known gaps in this rule")
    assert marker != -1, "T7 has no 'Known gaps in this rule' list"
    bullets: list[str] = []
    for line in t7[marker:].splitlines()[1:]:
        if line.lstrip().startswith(("- ", "* ")):
            bullets.append(line)
        elif bullets and line.strip() and line.startswith((" ", "\t")):
            bullets[-1] += "\n" + line
        elif bullets and not line.strip():
            break
    return bullets


def test_design_note_t7_second_gap_is_closed() -> None:
    bullets = _t7_gap_bullets()
    assert len(bullets) >= 2, bullets
    assert "losed" in bullets[1] and ISSUE in bullets[1], bullets[1]
    # The first bullet stays closed by #355.
    assert "#355" in bullets[0] and "losed" in bullets[0], bullets[0]


def test_design_note_known_gap_three_is_closed() -> None:
    gaps = _numbered_items(_section(read_private(DESIGN_NOTE), "Known gaps"))

    assert sorted(gaps)[:6] == [1, 2, 3, 4, 5, 6], sorted(gaps)
    assert "**Closed**" in gaps[3] and ISSUE in gaps[3], gaps[3]
    assert "**Open**" not in gaps[3], gaps[3]
    assert "**Closed**" in gaps[2] and "#355" in gaps[2], gaps[2]
    assert "**Open**" in gaps[6], gaps[6]


def test_design_note_todays_behaviour_is_unchanged() -> None:
    section = _section(read_private(DESIGN_NOTE), "Today's behaviour")
    assert hashlib.sha256(section.encode()).hexdigest() == TODAYS_BEHAVIOUR_SHA256


# -- Criterion 15: the README ----------------------------------------------------------


def test_readme_extension_bullet_states_the_refusal() -> None:
    bullets = [
        line for line in README.read_text().splitlines() if line.startswith("- `extension` —")
    ]
    assert len(bullets) == 1, bullets
    bullet = bullets[0].lower()
    for word in ("resume", "replay", "conformance", "changed", "no longer registered"):
        assert word in bullet, (word, bullets[0])


def test_readme_run_code_changed_paragraph_covers_used_extensions() -> None:
    paragraphs = [
        paragraph
        for paragraph in README.read_text().split("\n\n")
        if "RUN_CODE_CHANGED" in paragraph and "RUN_CODE_UNPINNED" in paragraph
    ]
    assert len(paragraphs) == 1, paragraphs
    paragraph = paragraphs[0]
    assert "REPLAY_CODE_CHANGED" in paragraph, paragraph
    assert "extension" in paragraph.lower(), paragraph


# -- Criterion 16: the architecture page -----------------------------------------------


def test_architecture_extension_row_states_the_refusal() -> None:
    rows = [
        line for line in read_private(ARCHITECTURE).splitlines() if line.startswith("| Extension |")
    ]
    assert len(rows) == 1, rows
    row = rows[0].lower()
    assert "resume" in row and "replay" in row, rows[0]
    assert "refuse" in row, rows[0]
    assert "unregistered" in row or "not registered" in row, rows[0]
