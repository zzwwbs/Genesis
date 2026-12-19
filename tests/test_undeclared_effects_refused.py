"""A declaration-bound process cannot commit an effect its declaration does not name.

Slice `undeclared-effects-refused` (Issue #331), design note rules T4 and T8.
Take a process bound to a declared package function: its
`package:<module>:<function>` reference is matched by an entry of the build's
`closure/code/declarations.yaml`. When a succeeded result for that process
writes a state field or stores a catalogue artifact that the entry's `writes`
does not name, the runtime refuses it with `PACKAGE_CODE_EFFECT_UNDECLARED`:
the result becomes a failed one, nothing from it is committed, and the failure
policy applies as it does to a schema failure. A missing `writes` admits
nothing. Outside code, undeclared package code and caller-supplied code are not
checked. Each run manifest `code_labels` entry gains `effects_checked`, `true`
exactly for declared package code.

At 4c6c769 nothing reads the declaration at run time, so every refusal case
here commits its effects and every label lacks `effects_checked`.

The entry points are `compile_study`, `import_package` /
`approve_specification`, `create_run`, `execute_run` (with
`executor_overrides`), `resume_run`, `get_run`, `trace_run`,
`replay_preview` / `replay_run`, `transition_run`, `_build_run_manifest` /
`_attach_run_manifest`, and the persisted state and artifacts. A changed
closure is written with `StudyCompiler.verify_build` bypassed, as
`tests/test_declaration_digest_and_opaque_label.py` does. Every executor is
study code or a test override: no provider is called.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler
from genesis.execution_manifest import executor_code_digest
from genesis.replay import ReplayMode
from genesis.service import GenesisService

STUDY_ID = "effects-study"
CODE = "PACKAGE_CODE_EFFECT_UNDECLARED"
KEY = "code_labels"
LABEL_KEYS = {"outside_code", "opaque", "supplied_by_caller", "effects_checked"}
DIGEST = "declaration_sha256"

OUTSIDE_WRITER = "tests.executor_functions:writes_counter_and_ticks"

INITIAL = {"counter": 0, "ticks": 0, "marks": 0}

RULES = """\
from genesis.runtime import ProcessResult

_calls = []


def both(invocation):
    return {"counter": 1, "ticks": 2}


def only_counter(invocation):
    return {"counter": 1}


def many(invocation):
    return {"ticks": 2, "counter": 1, "marks": 3}


def effects_mapping(invocation):
    return ProcessResult(state_effects={"ticks": 2, "counter": 1, "marks": 3})


def effects_list(invocation):
    return ProcessResult(
        state_effects=[
            {"field": "ticks", "op": "set", "value": 2},
            {"field": "counter", "op": "set", "value": 1},
            {"field": "marks", "op": "set", "value": 3},
        ]
    )


def with_artifacts(invocation):
    return {"counter": 1, "memo": {"text": "m"}, "article": {"text": "a"}}


def declared_everything(invocation):
    return {
        "counter": invocation.phase + 1,
        "ticks": 10 * (invocation.phase + 1),
        "article": {"text": "a"},
        "module": __name__,
    }


def recorded_both(invocation):
    return ProcessResult(outputs={"counter": 1, "ticks": 2}, metadata={"recorded": True})


def first_call_writes_ticks(invocation):
    _calls.append(1)
    if len(_calls) == 1:
        return {"counter": 1, "ticks": 2}
    return {"counter": 5}


def ticks_at_phase_zero(invocation):
    if invocation.phase == 0:
        return {"counter": 1, "ticks": 5}
    return {"counter": invocation.phase + 1}


def ticks_from_phase_one(invocation):
    if invocation.phase == 0:
        return {"counter": 1}
    return {"counter": invocation.phase + 1, "ticks": 7}


def ticks_at_phase_zero_and_one(invocation):
    if invocation.phase == 0:
        return {"counter": 1, "ticks": 5}
    return {"counter": invocation.phase + 1, "ticks": 6}


def ticks_at_phase_two(invocation):
    if invocation.phase == 2:
        return {"counter": 3, "ticks": 7}
    return {"counter": invocation.phase + 1}


def tick(invocation):
    return {"marks": 1}


def draw_many(invocation, rng):
    return {"ticks": 2 + rng.randint(0, 0), "counter": 1, "marks": 3}


def draw_artifacts(invocation, rng):
    return {"counter": 1 + rng.randint(0, 0), "memo": {"text": "m"}, "article": {"text": "a"}}
"""

RAISING_RULES = 'raise RuntimeError("imported")\n\ndef both(invocation):\n    return {}\n'


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_") or name == "rules":
            sys.modules.pop(name, None)


def _process(
    function: str,
    *,
    process_id: str = "rule",
    reference: str | None = None,
    mode: str = "computational",
    effects: tuple[Any, ...] = ("counter", "ticks"),
    outputs: tuple[str, ...] = (),
    retry: dict[str, Any] | None = None,
    after: tuple[str, ...] = (),
) -> dict[str, Any]:
    key = "function" if mode == "stochastic" else "entry_point"
    process: dict[str, Any] = {
        "id": process_id,
        "executor": {
            "mode": mode,
            "parameters": {key: reference or f"package:rules:{function}"},
        },
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [
            effect if isinstance(effect, dict) else {"field": effect, "op": "set"}
            for effect in effects
        ],
    }
    if outputs:
        process["outputs"] = [
            {"artifact_type": artifact, "schema_ref": artifact} for artifact in outputs
        ]
    if retry is not None:
        process["retry_policy"] = retry
    if after:
        process["dependencies"] = {"after": list(after)}
    return process


def _marked(process_id: str = "marked") -> dict[str, Any]:
    return {
        "id": process_id,
        "executor": {"mode": "deterministic", "supplied_at_run_time": True},
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": "counter", "op": "set"}, {"field": "ticks", "op": "set"}],
    }


_ABSENT = object()


def _entry(
    function: str,
    writes: Any = _ABSENT,
    *,
    draws_random: bool = False,
) -> dict[str, Any]:
    """A declaration of `rules.<function>`; no `writes` key when ``writes`` is omitted."""
    entry: dict[str, Any] = {
        "id": f"rules-{function.replace('_', '-')}",
        "module": "rules",
        "function": function,
        "assumption": f"The {function} rule sets the state it names.",
        "draws_random": draws_random,
        "rationale": "No core executor carries this rule.",
    }
    if writes is not _ABSENT:
        entry["writes"] = writes
    return entry


def _package(
    workspace: Path,
    processes: list[dict[str, Any]],
    entries: list[dict[str, Any]] | None,
    *,
    name: str = "pkg",
    rules: str = RULES,
) -> Path:
    """A package declaring the states `counter`, `ticks`, `marks` and the artifacts
    `article` and `memo`; no declarations file when ``entries`` is None."""
    source = workspace / name
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": STUDY_ID}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": STUDY_ID},
        "theory": {"theory_family": "exploratory"},
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": ["counter", "ticks", "marks"]}],
            "states": [
                {"id": state, "value_type": "integer", "initial": value}
                for state, value in INITIAL.items()
            ],
            "artifacts": [{"id": "article"}, {"id": "memo"}],
        },
        "openness": {"processes": copy.deepcopy(processes)},
    }
    for file_name, value in documents.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    (source / "code").mkdir()
    (source / "code" / "rules.py").write_text(rules)
    if entries is not None:
        (source / "code" / "declarations.yaml").write_text(
            yaml.safe_dump(
                {"schema_version": "1.0", "study_id": STUDY_ID, "functions": entries},
                sort_keys=False,
            )
        )
    return source


def _compile(service: GenesisService, source: Path, name: str = "build") -> Path:
    return Path(service.compile_study(source, f"builds/{name}")["path"])


def _imported_build(service: GenesisService, source: Path, name: str = "build") -> Path:
    """Import, approve and compile ``source`` from its stored specification.

    As `tests/test_undeclared_package_code_compile_gate.py` does: the record says
    `origin: "imported"`, so undeclared package code compiles.
    """
    service.import_package(source)
    version = int(service.get_specification(STUDY_ID)["version"])
    service.approve_specification(STUDY_ID, version, "researcher")
    assert service.get_specification(STUDY_ID)["provenance"]["origin"] == "imported"
    compiled = service.compile_study(None, f"builds/{name}", specification_id=STUDY_ID)
    return Path(compiled["path"])


def _build(
    service: GenesisService,
    processes: list[dict[str, Any]],
    entries: list[dict[str, Any]] | None,
    name: str = "build",
) -> Path:
    return _compile(service, _package(service.workspace, processes, entries, name=name), name)


def _start(service: GenesisService, build: Path, run_id: str = "r") -> None:
    service.create_run({"id": run_id, "study_id": STUDY_ID, "build": str(build)})


def _execute(
    service: GenesisService,
    build: Path,
    run_id: str = "r",
    overrides: dict[str, Any] | None = None,
) -> str:
    """Create and execute a run; return its status, whether or not execution raised."""
    _start(service, build, run_id)
    try:
        service.execute_run(run_id, executor_overrides=overrides)
    except Exception:  # noqa: BLE001 - a failed run raises; the record is checked
        pass
    return str(service.get_run(run_id)["status"])


def _state(service: GenesisService, run_id: str = "r") -> dict[str, Any]:
    latest = service.persistence.latest_json_state(run_id)
    assert latest is not None
    return dict(latest[1])


def _artifacts(service: GenesisService, run_id: str = "r") -> list[str]:
    """The ids of the run's stored catalogue artifacts (`article`, `memo`)."""
    return sorted(
        str(record["artifact_id"])
        for record in service.persistence.list_artifacts(run_id)
        if str(record["artifact_id"]).startswith(("article-", "memo-"))
    )


def _events(service: GenesisService, run_id: str = "r") -> list[dict[str, Any]]:
    return list(service.trace_run(run_id, evidence=False))


def _rows(service: GenesisService, run_id: str = "r") -> list[tuple[Any, ...]]:
    """(kind, process, phase, attempt, code) of each process row."""
    return [
        (
            event.get("kind"),
            event.get("process_id"),
            event.get("phase"),
            event.get("attempt"),
            (event.get("metadata") or {}).get("code"),
        )
        for event in _events(service, run_id)
        if event.get("process_id")
    ]


def _failed_by(service: GenesisService, run_id: str = "r") -> dict[str, Any]:
    executions = service.get_run(run_id).get("executions") or []
    assert executions, "the run records no execution segment"
    reason = executions[-1].get("failed_by")
    assert isinstance(reason, dict), executions[-1]
    return reason


def _assert_names_in_order(text: str, names: list[str]) -> None:
    """Each name appears as a word in ``text``, in the given (sorted) order."""
    positions = []
    for name in names:
        found = re.search(rf"\b{re.escape(name)}\b", text)
        assert found is not None, (name, text)
        positions.append(found.start())
    assert positions == sorted(positions), (names, text)


def _assert_refused(
    service: GenesisService,
    run_id: str = "r",
    *,
    process_id: str = "rule",
    undeclared: list[str],
) -> None:
    """Criterion 1's refusal: the run failed, its failure names the code, the
    process and every undeclared name, sorted, and nothing was committed."""
    assert service.get_run(run_id)["status"] == "failed"
    reason = _failed_by(service, run_id)
    assert reason["process_id"] == process_id, reason
    error = str(reason["error"])
    assert CODE in error, error
    _assert_names_in_order(error, sorted(undeclared))
    rows = _rows(service, run_id)
    assert rows and rows[-1][0] == "process_failed" and rows[-1][4] == CODE, rows
    assert _state(service, run_id) == INITIAL
    assert _artifacts(service, run_id) == []


def _bypass_build_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for `verify_build`, which refuses a changed or unlisted closure member."""
    monkeypatch.setattr(StudyCompiler, "verify_build", staticmethod(lambda path: True))


def _closure_declarations(build: Path) -> Path:
    return build / "closure" / "code" / "declarations.yaml"


def _write_closure_declarations(build: Path, text: str | None) -> None:
    target = _closure_declarations(build)
    target.parent.chmod(0o755)
    if target.exists():
        target.chmod(0o644)
    if text is None:
        target.unlink()
    else:
        target.write_text(text)


def _set_closure_writes(build: Path, function: str, writes: dict[str, Any]) -> None:
    document = yaml.safe_load(_closure_declarations(build).read_bytes())
    for entry in document["functions"]:
        if entry.get("function") == function:
            entry["writes"] = writes
    _write_closure_declarations(build, yaml.safe_dump(document, sort_keys=False))


def _without_declaration_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attach manifests whose `executor_code` has no `declaration_sha256`, as a run
    recorded before #329 has, so a changed closure declaration is not compared."""
    import genesis.service as service_module

    real = service_module._executor_code_identity

    def at_the_base(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
        identity = real(*args, **kwargs)
        return {
            process_id: {key: value for key, value in record.items() if key != DIGEST}
            for process_id, record in identity.items()
        }

    monkeypatch.setattr(service_module, "_executor_code_identity", at_the_base)


def _stored_manifest_bytes(service: GenesisService, run_id: str) -> bytes:
    manifest = service.get_run(run_id).get("manifest")
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def _replay(service: GenesisService, source: str, mode: ReplayMode) -> str:
    """Start a replay of ``source`` and return the child's id, whatever its outcome."""
    before = {str(run["id"]) for run in service.list_runs()}
    try:
        if mode == ReplayMode.FULL:
            service.replay_run(source, mode=mode)
        else:
            preview = service.replay_preview(source, mode=mode, boundary="phase:1")
            service.replay_run(
                source, mode=mode, boundary="phase:1", preview_token=preview["preview_token"]
            )
    except Exception:  # noqa: BLE001 - a failed child raises; the record is checked
        pass
    children = [
        str(run["id"])
        for run in service.list_runs()
        if str(run["id"]) not in before and run.get("replay_of") == source
    ]
    assert len(children) == 1, children
    return children[0]


def _pausing_override(service: GenesisService, run_id: str) -> Callable[[Any], dict[str, Any]]:
    calls: list[int] = []

    def pause(_invocation: Any) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            run = service.get_run(run_id)
            service.transition_run(run_id, "paused", run["version"])
        return {"marks": 0}

    return pause


@pytest.fixture
def service(tmp_path: Path) -> Iterator[GenesisService]:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    opened = GenesisService(workspace)
    try:
        yield opened
    finally:
        opened.close()


# --- Criterion 1: the reproduction ---------------------------------------------


def test_an_undeclared_state_write_is_refused_and_nothing_commits(
    service: GenesisService,
) -> None:
    """The case under "How the gap shows": at 4c6c769 both fields commit."""
    build = _build(
        service,
        [_process("both", effects=("counter", "ticks"))],
        [_entry("both", {"states": ["counter"]})],
    )

    status = _execute(service, build)

    assert status == "failed"
    _assert_refused(service, undeclared=["ticks"])


# --- Criterion 2: each kind of undeclared effect -------------------------------


EFFECT_FORMS: dict[str, tuple[dict[str, Any], dict[str, Any], list[str]]] = {
    # name: (process keyword arguments, writes, undeclared names)
    "state-effects-mapping": (
        {"function": "effects_mapping", "effects": ("counter", "ticks", "marks")},
        {"states": ["counter"]},
        ["marks", "ticks"],
    ),
    "state-effects-list": (
        {"function": "effects_list", "effects": ("counter", "ticks", "marks")},
        {"states": ["counter"]},
        ["marks", "ticks"],
    ),
    "composable-op": (
        {
            "function": "many",
            "effects": (
                {"field": "counter", "op": "set"},
                {"field": "ticks", "op": "increment"},
                {"field": "marks", "op": "increment"},
            ),
        },
        {"states": ["counter"]},
        ["marks", "ticks"],
    ),
    "artifact-output": (
        {"function": "with_artifacts", "effects": ("counter",), "outputs": ("article", "memo")},
        {"states": ["counter"]},
        ["article", "memo"],
    ),
    "stochastic-derived-state": (
        {"function": "draw_many", "mode": "stochastic", "effects": ("counter", "ticks", "marks")},
        {"states": ["counter"]},
        ["marks", "ticks"],
    ),
    "stochastic-composable-op": (
        {
            "function": "draw_many",
            "mode": "stochastic",
            "effects": (
                {"field": "counter", "op": "set"},
                {"field": "ticks", "op": "increment"},
                {"field": "marks", "op": "increment"},
            ),
        },
        {"states": ["counter"]},
        ["marks", "ticks"],
    ),
    "stochastic-artifact-output": (
        {
            "function": "draw_artifacts",
            "mode": "stochastic",
            "effects": ("counter",),
            "outputs": ("article", "memo"),
        },
        {"states": ["counter"]},
        ["article", "memo"],
    ),
}


@pytest.mark.parametrize("form", list(EFFECT_FORMS), ids=list(EFFECT_FORMS))
def test_each_kind_of_undeclared_effect_is_refused(service: GenesisService, form: str) -> None:
    arguments, writes, undeclared = EFFECT_FORMS[form]
    arguments = dict(arguments)
    function = str(arguments.pop("function"))
    stochastic = arguments.get("mode") == "stochastic"
    build = _build(
        service,
        [_process(function, **arguments)],
        [_entry(function, writes, draws_random=stochastic)],
    )

    status = _execute(service, build)

    assert status == "failed"
    _assert_refused(service, undeclared=undeclared)


def test_an_undeclared_state_and_artifact_are_named_together_sorted(
    service: GenesisService,
) -> None:
    build = _build(
        service,
        [_process("with_artifacts", effects=("counter",), outputs=("article", "memo"))],
        [_entry("with_artifacts", {"artifacts": ["article"]})],
    )

    status = _execute(service, build)

    assert status == "failed"
    _assert_refused(service, undeclared=["counter", "memo"])


# --- Criterion 3: a missing `writes` admits nothing ----------------------------


def test_a_declaration_without_writes_admits_no_effect(service: GenesisService) -> None:
    build = _build(
        service, [_process("only_counter", effects=("counter",))], [_entry("only_counter")]
    )

    status = _execute(service, build)

    assert status == "failed"
    _assert_refused(service, undeclared=["counter"])


def test_an_empty_writes_list_admits_no_effect_of_that_kind(service: GenesisService) -> None:
    build = _build(
        service,
        [_process("with_artifacts", effects=("counter",), outputs=("article", "memo"))],
        [_entry("with_artifacts", {"states": ["counter"], "artifacts": []})],
    )

    status = _execute(service, build)

    assert status == "failed"
    _assert_refused(service, undeclared=["article", "memo"])


# --- Criterion 4: declared effects commit unchanged ----------------------------


def _event_projection(service: GenesisService, run_id: str) -> list[tuple[Any, ...]]:
    return [
        (
            event.get("kind"),
            event.get("process_id"),
            event.get("phase"),
            event.get("attempt"),
            json.dumps(event.get("state_delta"), sort_keys=True),
            json.dumps(
                {k: v for k, v in (event.get("metadata") or {}).items() if k != "module"},
                sort_keys=True,
            ),
        )
        for event in _events(service, run_id)
    ]


DECLARED_WRITES = {
    "bare": {"states": ["counter", "ticks"], "artifacts": ["article"]},
    "prefixed": {"states": ["state.counter", "state.ticks"], "artifacts": ["article"]},
}


@pytest.mark.parametrize("spelling", list(DECLARED_WRITES), ids=list(DECLARED_WRITES))
def test_named_effects_commit_as_before(service: GenesisService, spelling: str) -> None:
    """Pins 4c6c769: state, artifacts and events; the `module` output is not refused."""
    build = _build(
        service,
        [_process("declared_everything", effects=("counter", "ticks"), outputs=("article",))],
        [_entry("declared_everything", DECLARED_WRITES[spelling])],
    )

    status = _execute(service, build)

    assert status == "completed"
    assert _state(service) == {"counter": 3, "ticks": 30, "marks": 0}
    assert _artifacts(service) == [f"article-r-rule-{phase}-attempt-1" for phase in (0, 1, 2)]
    rows = _rows(service)
    assert [row[1:4] for row in rows] == [("rule", phase, 1) for phase in (0, 1, 2)], rows
    assert all(row[0] != "process_failed" and row[4] is None for row in rows), rows


def test_both_state_spellings_commit_the_same_events(tmp_path: Path) -> None:
    """Pins 4c6c769: the spelling of a named state changes nothing recorded."""
    projections = []
    for spelling, writes in DECLARED_WRITES.items():
        workspace = tmp_path / spelling
        workspace.mkdir()
        opened = GenesisService(workspace)
        try:
            build = _build(
                opened,
                [
                    _process(
                        "declared_everything", effects=("counter", "ticks"), outputs=("article",)
                    )
                ],
                [_entry("declared_everything", writes)],
            )
            assert _execute(opened, build) == "completed"
            projections.append(
                (_event_projection(opened, "r"), _state(opened), len(_artifacts(opened)))
            )
        finally:
            opened.close()
        for name in [n for n in sys.modules if n.startswith("genesis_package_")]:
            sys.modules.pop(name, None)
    assert projections[0] == projections[1]


# --- Criterion 5: the failure policy -------------------------------------------


def test_a_refused_attempt_that_is_not_the_last_is_recorded_and_retried(
    service: GenesisService,
) -> None:
    build = _build(
        service,
        [_process("first_call_writes_ticks", retry={"max_attempts": 2})],
        [_entry("first_call_writes_ticks", {"states": ["counter"]})],
    )

    status = _execute(service, build)

    assert status == "completed"
    rows = _rows(service)
    assert rows[0] == ("process_failed", "rule", 0, 1, CODE), rows
    assert rows[1][:4] == ("process_completed", "rule", 0, 2), rows
    assert all(row[4] != CODE for row in rows[1:]), rows
    assert _state(service) == {"counter": 5, "ticks": 0, "marks": 0}


def test_every_attempt_refused_fails_the_run_after_a_failed_row(
    service: GenesisService,
) -> None:
    build = _build(
        service,
        [_process("both", retry={"max_attempts": 2})],
        [_entry("both", {"states": ["counter"]})],
    )

    status = _execute(service, build)

    assert status == "failed"
    assert _rows(service) == [
        ("process_failed", "rule", 0, 1, CODE),
        ("process_failed", "rule", 0, 2, CODE),
    ]
    _assert_refused(service, undeclared=["ticks"])


def test_skip_with_event_commits_one_skipped_row_and_continues(service: GenesisService) -> None:
    build = _build(
        service,
        [_process("both", retry={"max_attempts": 1, "failure_policy": "skip_with_event"})],
        [_entry("both", {"states": ["counter"]})],
    )

    status = _execute(service, build)

    assert status == "completed"
    events = [event for event in _events(service) if event.get("process_id") == "rule"]
    assert [event.get("kind") for event in events] == ["process_skipped"] * 3, events
    for event in events:
        assert event["metadata"]["code"] == CODE, event
        assert event["metadata"]["skipped_fallback"] is True, event
    assert _state(service) == INITIAL
    assert _artifacts(service) == []


def test_a_declared_fallback_that_writes_only_named_effects_commits(
    service: GenesisService,
) -> None:
    retry = {
        "max_attempts": 1,
        "failure_policy": "use_declared_fallback",
        "fallback_outputs": {"counter": 7},
    }
    build = _build(
        service, [_process("both", retry=retry)], [_entry("both", {"states": ["counter"]})]
    )

    status = _execute(service, build)

    assert status == "completed"
    assert _state(service) == {"counter": 7, "ticks": 0, "marks": 0}


def test_a_declared_fallback_that_writes_an_unnamed_effect_fails_the_run(
    service: GenesisService,
) -> None:
    retry = {
        "max_attempts": 1,
        "failure_policy": "use_declared_fallback",
        "fallback_outputs": {"counter": 7, "ticks": 9},
    }
    build = _build(
        service, [_process("both", retry=retry)], [_entry("both", {"states": ["counter"]})]
    )

    status = _execute(service, build)

    assert status == "failed"
    _assert_refused(service, undeclared=["ticks"])


# --- Criterion 6: the check follows the process --------------------------------


def _recorded_override(_invocation: Any) -> Any:
    from genesis.runtime import ProcessResult

    return ProcessResult(outputs={"counter": 1, "ticks": 2}, metadata={"recorded": True})


OVERRIDES: dict[str, Callable[[Any], Any]] = {
    "plain": lambda _invocation: {"counter": 1, "ticks": 2},
    "recorded-metadata": _recorded_override,
}


@pytest.mark.parametrize("override", list(OVERRIDES), ids=list(OVERRIDES))
def test_an_override_for_a_bound_process_is_checked(service: GenesisService, override: str) -> None:
    build = _build(
        service, [_process("only_counter")], [_entry("only_counter", {"states": ["counter"]})]
    )

    status = _execute(service, build, overrides={"rule": OVERRIDES[override]})

    assert status == "failed"
    _assert_refused(service, undeclared=["ticks"])


def test_a_package_function_returning_recorded_metadata_is_checked(
    service: GenesisService,
) -> None:
    build = _build(
        service, [_process("recorded_both")], [_entry("recorded_both", {"states": ["counter"]})]
    )

    status = _execute(service, build)

    assert status == "failed"
    _assert_refused(service, undeclared=["ticks"])


# --- Criterion 7: code that is not declared is not checked ---------------------


def test_outside_code_commits_an_unnamed_write(service: GenesisService) -> None:
    """Pins 4c6c769."""
    build = _build(
        service,
        [
            _process("both", process_id="outside", reference=OUTSIDE_WRITER),
            _process("only_counter", effects=("counter",), after=("outside",)),
        ],
        [_entry("only_counter", {"states": ["counter"]})],
    )

    status = _execute(service, build)

    assert status == "completed"
    assert _state(service)["ticks"] == 2
    assert all(row[4] != CODE for row in _rows(service))


@pytest.mark.parametrize("declarations", ["absent", "binds-another"])
def test_unbound_package_code_of_an_imported_specification_commits_an_unnamed_write(
    service: GenesisService, declarations: str
) -> None:
    """Pins 4c6c769."""
    entries = None if declarations == "absent" else [_entry("only_counter", {"states": []})]
    source = _package(service.workspace, [_process("both")], entries)
    build = _imported_build(service, source)

    status = _execute(service, build)

    assert status == "completed"
    assert _state(service) == {"counter": 1, "ticks": 2, "marks": 0}


def test_a_supplied_at_run_time_process_commits_an_unnamed_write(
    service: GenesisService,
) -> None:
    """Pins 4c6c769."""
    build = _build(
        service,
        [_marked(), _process("only_counter", effects=("counter",), after=("marked",))],
        [_entry("only_counter", {"states": ["counter"]})],
    )

    status = _execute(
        service, build, overrides={"marked": lambda _invocation: {"counter": 4, "ticks": 2}}
    )

    assert status == "completed"
    assert _state(service)["ticks"] == 2


# --- Criterion 8: replay -------------------------------------------------------


REPLAY_MODES = {"full": ReplayMode.FULL, "partial": ReplayMode.PARTIAL}


@pytest.mark.parametrize("mode", list(REPLAY_MODES), ids=list(REPLAY_MODES))
def test_a_compliant_run_replays_as_the_source_did(service: GenesisService, mode: str) -> None:
    """Pins 4c6c769: a source whose declared function wrote only named effects."""
    build = _build(
        service,
        [_process("declared_everything", effects=("counter", "ticks"), outputs=("article",))],
        [_entry("declared_everything", DECLARED_WRITES["bare"])],
    )
    assert _execute(service, build, "source") == "completed"

    child = _replay(service, "source", REPLAY_MODES[mode])

    assert service.get_run(child)["status"] == "completed"
    assert _state(service, child) == _state(service, "source")


# (mode, function): which result writes `ticks`, which the edited closure declaration
# no longer names. The source ran with `ticks` named and its manifest pins no
# declaration digest, so the edit is not refused as REPLAY_CODE_CHANGED.
NONCOMPLIANT_REPLAYS = {
    "full-live": (ReplayMode.FULL, "ticks_at_phase_zero"),
    "partial-served-prefix": (ReplayMode.PARTIAL, "ticks_at_phase_zero"),
    "partial-live-suffix": (ReplayMode.PARTIAL, "ticks_at_phase_two"),
}


@pytest.mark.parametrize("case", list(NONCOMPLIANT_REPLAYS), ids=list(NONCOMPLIANT_REPLAYS))
def test_a_replayed_result_writing_an_unnamed_effect_is_refused(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    mode, function = NONCOMPLIANT_REPLAYS[case]
    build = _build(
        service, [_process(function)], [_entry(function, {"states": ["counter", "ticks"]})]
    )
    with monkeypatch.context() as patch:
        _without_declaration_digest(patch)
        assert _execute(service, build, "source") == "completed"
    source_state = _state(service, "source")
    assert source_state["ticks"] == 5 if function == "ticks_at_phase_zero" else 7
    _set_closure_writes(build, function, {"states": ["counter"]})
    _bypass_build_verification(monkeypatch)

    child = _replay(service, "source", mode)

    assert service.get_run(child)["status"] == "failed"
    reason = _failed_by(service, child)
    assert reason["process_id"] == "rule", reason
    assert CODE in str(reason["error"]), reason
    _assert_names_in_order(str(reason["error"]), ["ticks"])
    assert _state(service, child)["ticks"] == 0
    rows = _rows(service, child)
    assert rows[-1][0] == "process_failed" and rows[-1][4] == CODE, rows
    if function == "ticks_at_phase_zero":
        assert rows[-1][2] == 0, rows
        assert _state(service, child) == INITIAL
    else:
        assert rows[-1][2] == 2, rows
    assert _state(service, "source") == source_state


# --- Criterion 9: resume -------------------------------------------------------


def _resumable(service: GenesisService, function: str, writes: list[str]) -> Path:
    """`rule` binds ``function``; `tick` (bound to `tick`, writing `marks`) runs after it."""
    return _build(
        service,
        [
            _process(function),
            _process("tick", process_id="tick", effects=("marks",), after=("rule",)),
        ],
        [_entry(function, {"states": writes}), _entry("tick", {"states": ["marks"]})],
    )


def _pause(service: GenesisService, build: Path, run_id: str = "p") -> None:
    _start(service, build, run_id)
    result = service.execute_run(
        run_id, executor_overrides={"tick": _pausing_override(service, run_id)}
    )
    assert result["status"] == "paused", result["status"]


def _resume(service: GenesisService, run_id: str = "p") -> str:
    try:
        service.resume_run(run_id)
    except Exception:  # noqa: BLE001 - a failed run raises; the record is checked
        pass
    return str(service.get_run(run_id)["status"])


def test_a_resume_checks_the_attempts_it_executes(service: GenesisService) -> None:
    build = _resumable(service, "ticks_from_phase_one", ["counter"])
    _pause(service, build)
    assert _state(service, "p")["counter"] == 1

    status = _resume(service)

    assert status == "failed"
    reason = _failed_by(service, "p")
    assert reason["process_id"] == "rule" and reason["phase"] == 1, reason
    assert CODE in str(reason["error"]), reason
    _assert_names_in_order(str(reason["error"]), ["ticks"])
    assert _state(service, "p")["ticks"] == 0
    assert _state(service, "p")["counter"] == 1


def test_a_resume_of_a_manifest_without_effects_checked_is_checked_and_not_rewritten(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paused run's manifest is attached as before this slice: its labels have
    no `effects_checked`, and no declaration digest. Its rows before the pause
    wrote `ticks`, which the closure declaration then stops naming; the resume
    does not re-check those rows and refuses its own attempt that writes `ticks`."""
    build = _resumable(service, "ticks_at_phase_zero_and_one", ["counter", "ticks"])
    real = service._build_run_manifest

    def before_this_slice(run: dict[str, Any]) -> dict[str, Any]:
        manifest = dict(real(run))
        labels = manifest.get(KEY)
        if isinstance(labels, dict):
            manifest[KEY] = {
                process_id: {k: v for k, v in label.items() if k != "effects_checked"}
                for process_id, label in labels.items()
            }
        return manifest

    with monkeypatch.context() as patch:
        _without_declaration_digest(patch)
        patch.setattr(service, "_build_run_manifest", before_this_slice)
        _pause(service, build)
    manifest = service.get_run("p")["manifest"]
    assert all("effects_checked" not in label for label in manifest[KEY].values())
    assert _state(service, "p")["ticks"] == 5
    before = _stored_manifest_bytes(service, "p")
    _set_closure_writes(build, "ticks_at_phase_zero_and_one", {"states": ["counter"]})
    _bypass_build_verification(monkeypatch)

    status = _resume(service)

    assert status == "failed"
    reason = _failed_by(service, "p")
    assert reason["process_id"] == "rule" and reason["phase"] == 1, reason
    assert CODE in str(reason["error"]), reason
    assert _state(service, "p")["ticks"] == 5
    assert _state(service, "p")["counter"] == 1
    assert _stored_manifest_bytes(service, "p") == before


# --- Criteria 10 and 11: the label, and its agreement with the check ----------


def _label_case(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, case: str
) -> tuple[Path, str, dict[str, Any] | None]:
    """A build in which process `rule` writes the unnamed `ticks`; its overrides."""
    if case == "declared":
        return (
            _build(service, [_process("both")], [_entry("both", {"states": ["counter"]})]),
            "rule",
            None,
        )
    if case == "outside":
        return (
            _build(service, [_process("both", reference=OUTSIDE_WRITER)], None),
            "rule",
            None,
        )
    if case == "undeclared":
        source = _package(service.workspace, [_process("both")], None)
        return _imported_build(service, source), "rule", None
    if case == "caller":
        build = _build(service, [_marked("rule")], None)
        return build, "rule", {"rule": lambda _invocation: {"counter": 1, "ticks": 2}}
    assert case == "unreadable"
    build = _build(service, [_process("both")], [_entry("both", {"states": ["counter"]})])
    _write_closure_declarations(build, "functions: [unclosed\n  - {: :\n")
    _bypass_build_verification(monkeypatch)
    return build, "rule", None


LABEL_CASES = {
    "declared": (False, True),
    "outside": (True, False),
    "undeclared": (False, False),
    "caller": (False, False),
    "unreadable": (False, False),
}


@pytest.mark.parametrize("case", list(LABEL_CASES), ids=list(LABEL_CASES))
def test_effects_checked_labels_each_study_code_process(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Criterion 10: exactly four keys; the other three keep their 4c6c769 values."""
    build, process_id, _overrides = _label_case(service, monkeypatch, case)
    outside, checked = LABEL_CASES[case]
    _start(service, build)

    manifest = service._build_run_manifest(service.get_run("r"))

    label = manifest[KEY][process_id]
    assert set(label) == LABEL_KEYS, label
    assert label["effects_checked"] is checked
    assert label["outside_code"] is outside
    expected_opaque: Any = {
        "declared": False,
        "outside": True,
        "undeclared": True,
        "caller": True,
        "unreadable": "unknown",
    }[case]
    assert label["opaque"] == expected_opaque
    assert label["supplied_by_caller"] is (case == "caller")


@pytest.mark.parametrize("case", list(LABEL_CASES), ids=list(LABEL_CASES))
def test_effects_checked_is_true_exactly_when_an_unnamed_write_is_refused(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Criterion 11, over the cases of criteria 1, 7 and 10."""
    build, process_id, overrides = _label_case(service, monkeypatch, case)

    status = _execute(service, build, overrides=overrides)

    checked = service.get_run("r")["manifest"][KEY][process_id]["effects_checked"]
    refused = any(row[4] == CODE for row in _rows(service))
    assert checked is refused
    assert (status == "failed") is refused
    assert _state(service)["ticks"] == (0 if refused else 2)


def test_deriving_effects_checked_imports_nothing_and_moves_no_identity(
    service: GenesisService,
) -> None:
    source = _package(
        service.workspace,
        [_process("both")],
        [_entry("both", {"states": ["counter", "ticks"]})],
        rules=RAISING_RULES,
    )
    build = _compile(service, source)
    _start(service, build)
    modules_before = set(sys.modules)

    run = service._attach_run_manifest(service.get_run("r"))

    manifest = run["manifest"]
    assert manifest[KEY] == {
        "rule": {
            "outside_code": False,
            "opaque": False,
            "supplied_by_caller": False,
            "effects_checked": True,
        }
    }
    assert not any(
        name.startswith("genesis_package_") for name in set(sys.modules) - modules_before
    )
    assert set(manifest["executor_code"]["rule"]) == {"reference", "source_sha256", DIGEST}
    assert manifest["execution"]["executor_code_digest"] == executor_code_digest(
        manifest["executor_code"]
    )
    assert "effects_checked" not in json.dumps(
        {"execution": manifest["execution"], "code": manifest["executor_code"]}
    )


# Identity of the declared `declared_everything` package below, compiled at
# 4c6c769, before this slice: (source_hash, build_hash, package_closure_digest).
# Criterion 10 and the constraints: no identity moves.
BASE_IDENTITY = (
    "e73eece505d7e7e08b0ad955041c9f4e9f2d56b13db54258998fd8c005e1d283",
    "c39370eb67709c8ee786e2639a5d79070dab853862e10b1593d37b223eadb318",
    "7dd11b97d6bf296f1c3360353760359c715a2a62c90def0d057346ad13500aba",
)


def _identity(build: Path) -> tuple[str, str, str]:
    manifest = json.loads((build / "build_manifest.json").read_text())
    return (
        str(manifest["source_hash"]),
        str(manifest["build_hash"]),
        str(manifest["package_closure_digest"]),
    )


def test_a_declared_package_compiles_to_the_same_identity_as_before(
    service: GenesisService,
) -> None:
    """Pins 4c6c769."""
    build = _build(
        service,
        [_process("declared_everything", effects=("counter", "ticks"), outputs=("article",))],
        [_entry("declared_everything", DECLARED_WRITES["bare"])],
    )

    assert _identity(build) == BASE_IDENTITY


@pytest.mark.parametrize("mode", list(REPLAY_MODES), ids=list(REPLAY_MODES))
def test_a_replay_child_states_effects_checked(service: GenesisService, mode: str) -> None:
    build = _build(
        service,
        [
            _process("declared_everything", effects=("counter", "ticks"), outputs=("article",)),
            _process("both", process_id="outside", reference=OUTSIDE_WRITER, after=("rule",)),
        ],
        [_entry("declared_everything", DECLARED_WRITES["bare"])],
    )
    assert _execute(service, build, "source") == "completed"

    child = _replay(service, "source", REPLAY_MODES[mode])

    labels = service.get_run(child)["manifest"][KEY]
    assert set(labels) == {"rule", "outside"}
    for label in labels.values():
        assert set(label) == LABEL_KEYS, label
    assert labels["rule"]["effects_checked"] is True
    assert labels["outside"]["effects_checked"] is False


# --- Criterion 12: documentation -----------------------------------------------


ARCHITECTURE = Path(__file__).resolve().parents[1] / "docs" / "GENESIS_Architecture.md"


def _paragraph(text: str, heading: str) -> str:
    start = text.index(heading)
    end = text.find("\n**", start + len(heading))
    return text[start : end if end != -1 else len(text)]


@pytest.mark.skipif(not ARCHITECTURE.is_file(), reason="docs/GENESIS_Architecture.md is private")
def test_the_architecture_page_describes_the_effect_check_and_its_label() -> None:
    text = ARCHITECTURE.read_text()

    references = _paragraph(text, "**Study-code references.**")
    assert "planned and not yet built" not in references
    assert CODE in references
    assert "writes" in references

    labels = _paragraph(text, "**Process code labels")
    assert "effects_checked" in labels
    header = re.search(r"^\|.*outside_code.*$", labels, re.MULTILINE)
    assert header is not None and "effects_checked" in header.group(0)
    assert re.search(r"absent|not stated", labels)
