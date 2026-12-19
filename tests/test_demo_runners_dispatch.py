"""The Mode-B runners dispatch an explicit count and report the run they executed.

Slice #239 removed ``replications`` from every demo package, so a runner can no
longer leave the count to the package. Each runner must state it (1) and pass
it to ``service.execute_protocol``, and then read its evidence -- status,
trace, artifacts -- only from the child runs that call returns. The template it
dispatched is never executed, so reading it would report a run that did not
happen (or, after a rerun, an older one).

Every test here calls a runner's ``main()`` in-process against a fake service
that records each call and the run id it names. The fake's child ids differ
from the template id, so a runner that reads the template is caught. No runner
is executed as a script and no provider is called: the fake's ``execute_run``
fails the test if it is reached.

The runners' ``ROOT``, ``WORKSPACE`` and every path constant derived from them
are pointed into ``tmp_path``, so nothing is written under the real
``demos/``, ``docs/`` or ``genesis-workspace/``. The temporary workspace starts
with sentinels in the frozen pilot studies and recorded builds, which the
runners must leave byte-for-byte as they were.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
REAL_WORKSPACE = REPO / "genesis-workspace"

# demos/ is gitignored and tracked only on dev: on a clean clone of main the
# runners are absent, as in tests/test_paid_demo_guard.py.
pytestmark = pytest.mark.skipif(
    not (REPO / "demos" / "paid_guard.py").is_file(),
    reason="demos/paid_guard.py is local-only and absent from this checkout",
)

# runner module -> the demo package it mirrors and compiles
PACKAGES = {
    "run_mode_b": "mode-b-package",
    "run_mode_b_full": "full-chain-package",
    "run_mode_b_large": "large-chain-package",
}
RUNNERS = list(PACKAGES)

# The summaries each runner writes under ROOT, as they are named today.
SUMMARIES = {
    "run_mode_b": ["demos/demo-mode-b-smoke.json"],
    "run_mode_b_full": ["demos/demo-mode-b-full.json"],
    "run_mode_b_large": [
        "demos/demo-mode-b-large-gate.json",
        "demos/demo-mode-b-large-realizations.json",
    ],
}

PROTECTED = [
    "studies/pilot-b",
    "studies/pilot-full",
    "studies/pilot-large",
    "builds/pilot-b",
    "builds/pilot-full",
    "builds/pilot-large",
]

EVIDENCE_READS = (
    "get_run",
    "read_run",
    "trace_run",
    "artifacts_for_run",
    "iter_artifacts_for_run",
)

LARGE_REALIZATIONS = 2


# ---------------------------------------------------------------------------
# The fake service
# ---------------------------------------------------------------------------


class Recorder:
    """What the fake service saw, and how it was told to answer."""

    def __init__(
        self,
        *,
        module: Any,
        tmp_path: Path,
        workspace: Path,
        protocol_status: str = "completed",
        child_status: str = "completed",
        template_preexists: bool = False,
    ) -> None:
        self.module = module
        self.tmp_path = tmp_path
        self.workspace = workspace
        self.protocol_status = protocol_status
        self.child_status = child_status
        self.template_preexists = template_preexists
        # (method, run id or None, kwargs), in call order
        self.calls: list[tuple[str, str | None, dict[str, Any]]] = []
        self.runs: dict[str, dict[str, Any]] = {}
        self.events: dict[str, list[dict[str, Any]]] = {}
        self.artifacts: dict[str, list[dict[str, Any]]] = {}
        # (template id, kwargs, child ids)
        self.dispatches: list[tuple[str, dict[str, Any], list[str]]] = []
        self.compiles: list[dict[str, Any]] = []
        self.constructed: list[Any] = []
        self.path_observations: list[dict[str, Any]] = []
        self.sqlite_connects: list[Any] = []

    # -- observations -----------------------------------------------------

    def observe_paths(self) -> None:
        module = self.module
        paths = {name: value for name, value in vars(module).items() if isinstance(value, Path)}
        self.path_observations.append(
            {
                "ROOT": getattr(module, "ROOT", None),
                "WORKSPACE": getattr(module, "WORKSPACE", None),
                "paths": paths,
            }
        )

    def resolve(self, path: Any) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self.workspace / candidate

    # -- derived views ------------------------------------------------------

    def children(self) -> list[str]:
        return [child for _, _, kids in self.dispatches for child in kids]

    def templates(self) -> list[str]:
        return [template for template, _, _ in self.dispatches]

    def calls_named(self, method: str) -> list[tuple[str, str | None, dict[str, Any]]]:
        return [call for call in self.calls if call[0] == method]

    def evidence_reads(self, *, after_first_dispatch: bool) -> list[tuple[str, str | None]]:
        reads = []
        dispatched = False
        for method, run_id, _ in self.calls:
            if method == "execute_protocol":
                dispatched = True
            if method in EVIDENCE_READS and (dispatched or not after_first_dispatch):
                reads.append((method, run_id))
        return reads

    # -- fabricated evidence ---------------------------------------------------

    def fabricate(self, run_id: str) -> None:
        """Events and artifacts for one run; every id carries the run id."""
        metadata = {
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            "schema_valid": True,
            "provider_attempts": [{"attempt": 1}],
            "latency_ms": 12.5,
        }
        specs: list[tuple[str, str, int, dict[str, Any]]] = [
            (
                "create-article",
                "w1",
                1,
                {
                    "articles": [
                        {
                            "creator": "w1",
                            "phase": 1,
                            "article_id": f"{run_id}-a-w1-1",
                            "title": "A title",
                            "headline_style": "plain",
                        }
                    ]
                },
            ),
            ("user-interpret", "u3", 1, {"user-actions": [{"user": "u3", "phase": 1}]}),
            (
                "user-act",
                "u3",
                1,
                {
                    "analytics": [{"user": "u3", "phase": 1, "clicked": 1}],
                    "actions": [{"user": "u3", "phase": 1, "follow": True}],
                },
            ),
            (
                "settle-article-outcome",
                "w1",
                1,
                {"performance": [{"creator": "w1", "phase": 1, "clicks": 1}]},
            ),
            ("update-follow-relation", "u3", 2, {"follows": {"u3": ["w1"]}}),
            ("recommend", "u3", 2, {"exposure-detail": {"u3": [f"{run_id}-a-w1-1"]}}),
            ("reflect", "w1", 2, {"reflection": [{"actor": "w1", "phase": 2}]}),
            (
                "formulate-strategy",
                "w1",
                2,
                {"strategies": [{"creator": "w1", "phase": 2, "topic": "finance"}]},
            ),
            (
                "formulate-strategy",
                "w1",
                3,
                {"strategies": [{"creator": "w1", "phase": 3, "topic": "finance"}]},
            ),
        ]
        events = []
        for order, (process, actor, phase, delta) in enumerate(specs):
            events.append(
                {
                    "event_id": f"{run_id}-{process}-{actor}-{phase}-attempt-1",
                    "run_id": run_id,
                    "kind": "process_completed",
                    "process_id": process,
                    "phase": phase,
                    "commit_order": order,
                    "metadata": copy.deepcopy(metadata),
                    "state_delta": delta,
                }
            )
        self.events[run_id] = events

        values = [
            (
                f"article-{run_id}-w1-1",
                {
                    "creator": "w1",
                    "phase": 1,
                    "article_id": f"{run_id}-a-w1-1",
                    "title": "A title",
                    "headline_style": "plain",
                    "body_preview": "A body",
                },
            ),
            (
                f"article-{run_id}-w1-2",
                {
                    "creator": "w1",
                    "phase": 2,
                    "article_id": f"{run_id}-a-w1-2",
                    "title": "Another title",
                    "headline_style": "curiosity",
                    "body_preview": "Another body",
                },
            ),
            (
                f"user-action-{run_id}-u3-1",
                {
                    "user": "u3",
                    "phase": 1,
                    "selected_articles": [f"{run_id}-a-w1-1"],
                    "decided_follow": True,
                    "follow_creator": "w1",
                },
            ),
        ]
        self.artifacts[run_id] = [
            {
                "artifact_id": artifact_id,
                "run_id": run_id,
                "payload_ref": hashlib.sha256(artifact_id.encode()).hexdigest(),
                "media_type": "application/json",
                "size": 64,
                "payload": {"value": value},
            }
            for artifact_id, value in values
        ]


BUILD_HASH = "f" * 64


class FakeService:
    """Stands in for GenesisService; ``recorder`` is set on a per-test subclass."""

    recorder: Recorder

    def __init__(self, workspace: Any = None, *args: Any, **kwargs: Any) -> None:
        self.recorder.constructed.append(workspace)
        self.recorder.observe_paths()

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"the fake service has no {name!r}; the test does not cover it")

    def _note(self, method: str, run_id: Any = None, **kwargs: Any) -> None:
        self.recorder.calls.append((method, None if run_id is None else str(run_id), kwargs))
        self.recorder.observe_paths()

    def _run(self, run_id: str) -> dict[str, Any]:
        from genesis.errors import NotFoundError

        if run_id not in self.recorder.runs:
            raise NotFoundError(run_id)
        return self.recorder.runs[run_id]

    # -- workspace ------------------------------------------------------------

    def resolve_path(self, path: Any) -> Path:
        return self.recorder.resolve(path)

    def close(self) -> None:
        self._note("close")

    def compile_study(self, source: Any, output: Any, **kwargs: Any) -> dict[str, Any]:
        self._note("compile_study", **kwargs)
        source_path = self.recorder.resolve(source)
        output_path = self.recorder.resolve(output)
        self.recorder.compiles.append(
            {
                "source": source_path,
                "output": output_path,
                "source_tree": _tree(source_path) if source_path.is_dir() else None,
            }
        )
        output_path.mkdir(parents=True, exist_ok=True)
        manifest = {
            "build_hash": BUILD_HASH,
            "source_hash": "e" * 64,
            "compiler_version": "fake",
        }
        _write_json(output_path / "build_manifest.json", manifest)
        _write_json(
            output_path / "prompt_templates.json",
            {"create-article": "Write an article.", "user-interpret": "Read the titles."},
        )
        _write_json(
            output_path / "schemas.json",
            {"article-smoke": {"type": "object"}, "user-action": {"type": "object"}},
        )
        return {
            "study_id": "fake-study",
            "build_hash": BUILD_HASH,
            "path": str(output_path),
            "manifest": manifest,
            "warnings": [],
        }

    # -- runs -------------------------------------------------------------------

    def create_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_id = str(payload.get("id"))
        self._note("create_run", run_id, payload=copy.deepcopy(payload))
        recorder = self.recorder
        build = payload.get("build")
        build_path = str(recorder.resolve(build)) if build else None
        if run_id not in recorder.runs and recorder.template_preexists:
            # The workspace already holds a completed run under this id, with
            # events of its own: a run an earlier invocation left behind.
            recorder.runs[run_id] = {
                "id": run_id,
                "study_id": payload.get("study_id"),
                "build": build_path,
                "build_path": build_path,
                "status": "completed",
                "version": 3,
            }
            recorder.fabricate(run_id)
        if run_id in recorder.runs:
            raise ValueError(f"ALREADY_EXISTS: run '{run_id}' already exists")
        recorder.runs[run_id] = {
            "id": run_id,
            "study_id": payload.get("study_id"),
            "build": build_path,
            "build_path": build_path,
            "status": "created",
            "version": 1,
        }
        return copy.deepcopy(recorder.runs[run_id])

    def execute_run(self, run_id: str, *args: Any, **kwargs: Any) -> Any:
        self._note("execute_run", run_id, **kwargs)
        raise AssertionError(f"execute_run({run_id!r}) was called; runners dispatch the protocol")

    def execute_protocol(self, run_id: str, **kwargs: Any) -> dict[str, Any]:
        self._note("execute_protocol", run_id, **kwargs)
        recorder = self.recorder
        template = self._run(str(run_id))
        count = kwargs.get("replications") or 1
        number = len(recorder.dispatches) + 1
        children = [f"fake-child-{number}-{index}" for index in range(1, int(count) + 1)]
        for child in children:
            recorder.runs[child] = {
                "id": child,
                "study_id": template.get("study_id"),
                "build": template.get("build"),
                "build_path": template.get("build_path"),
                "status": recorder.child_status,
                "version": 4,
            }
            recorder.fabricate(child)
        recorder.dispatches.append((str(run_id), dict(kwargs), children))
        failed = [] if recorder.child_status == "completed" else list(children)
        return {
            "experiment_id": str(run_id),
            "runs": list(children),
            "failed_runs": failed,
            "failures": {child: "fake failure" for child in failed},
            "paused_runs": [],
            "capped_runs": {},
            "aggregates": {},
            "status": recorder.protocol_status,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        self._note("list_runs")
        return [copy.deepcopy(run) for run in self.recorder.runs.values()]

    def get_run(self, run_id: str) -> dict[str, Any]:
        self._note("get_run", run_id)
        return copy.deepcopy(self._run(str(run_id)))

    def read_run(self, run_id: str) -> dict[str, Any]:
        self._note("read_run", run_id)
        return {**copy.deepcopy(self._run(str(run_id))), "estimated_cost_summary": {}}

    def trace_run(self, run_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        self._note("trace_run", run_id, **kwargs)
        self._run(str(run_id))
        return copy.deepcopy(self.recorder.events.get(str(run_id), []))

    def artifacts_for_run(self, run_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        self._note("artifacts_for_run", run_id, **kwargs)
        self._run(str(run_id))
        return copy.deepcopy(self.recorder.artifacts.get(str(run_id), []))

    def iter_artifacts_for_run(self, run_id: str, **kwargs: Any) -> Any:
        # Recorded when called, not when iterated.
        self._note("iter_artifacts_for_run", run_id, **kwargs)
        self._run(str(run_id))
        return iter(copy.deepcopy(self.recorder.artifacts.get(str(run_id), [])))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_json(path: Path, value: Any) -> None:
    import json

    path.write_text(json.dumps(value, indent=2, sort_keys=True))


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def _real_tree_state() -> dict[str, Any]:
    """What a stray write under the real tree would change."""
    state: dict[str, Any] = {}
    for directory in (REPO / "demos", REPO / "docs" / "demos"):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    stat = path.stat()
                    state[str(path)] = (stat.st_size, stat.st_mtime_ns)
    for sub in ("studies", "builds"):
        directory = REAL_WORKSPACE / sub
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                state[str(path)] = path.stat().st_mtime_ns
    return state


class Harness:
    """One runner module, patched to a temporary ROOT, workspace and fake service."""

    def __init__(self, runner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.runner = runner
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.module = importlib.import_module(f"demos.{runner}")
        assert hasattr(self.module, "ROOT") and hasattr(self.module, "WORKSPACE")
        assert hasattr(self.module, "GenesisService")

        self.root = tmp_path / "root"
        self.workspace = tmp_path / "workspace"
        (self.root / "demos").mkdir(parents=True)
        (self.root / "docs" / "demos").mkdir(parents=True)
        self.package = self.root / "demos" / PACKAGES[runner]
        shutil.copytree(REPO / "demos" / PACKAGES[runner], self.package)

        # Sentinels: a frozen study and a recorded build, as the real
        # workspace holds them. A build sentinel is a manifest, which is what
        # today's runners take as a build to reuse.
        self.sentinels: dict[Path, bytes] = {}
        for protected in PROTECTED:
            directory = self.workspace / protected
            directory.mkdir(parents=True)
            name = "build_manifest.json" if protected.startswith("builds/") else "study.yaml"
            content = f"sentinel for {protected}: recorded, do not touch\n".encode()
            (directory / name).write_bytes(content)
            self.sentinels[directory / name] = content

        # Point ROOT, WORKSPACE and every path derived from them into tmp_path.
        for name, value in list(vars(self.module).items()):
            if not isinstance(value, Path):
                continue
            if _within(value, REAL_WORKSPACE):
                target = self.workspace / value.resolve().relative_to(REAL_WORKSPACE.resolve())
            elif _within(value, REPO):
                target = self.root / value.resolve().relative_to(REPO)
            else:
                continue
            monkeypatch.setattr(self.module, name, target)
        assert self.module.ROOT == self.root
        assert self.module.WORKSPACE == self.workspace

        self.sqlite_connects: list[Any] = []

        def refuse_connect(*args: Any, **kwargs: Any) -> Any:
            self.sqlite_connects.append(args)
            raise AssertionError(f"sqlite3.connect{args!r} while a runner's main() ran")

        monkeypatch.setattr(sqlite3, "connect", refuse_connect)
        monkeypatch.delenv("GENESIS_ENABLE_PAID_DEMOS", raising=False)

    def _install(self, options: dict[str, Any]) -> Recorder:
        recorder = Recorder(
            module=self.module, tmp_path=self.tmp_path, workspace=self.workspace, **options
        )
        fake = type("FakeGenesisService", (FakeService,), {"recorder": recorder})
        self.monkeypatch.setattr(self.module, "GenesisService", fake)
        import genesis.service

        self.monkeypatch.setattr(genesis.service, "GenesisService", fake)
        return recorder

    def run(self, **options: Any) -> Recorder:
        """``main()`` of the smoke or full-chain runner."""
        recorder = self._install(options)
        self.module.main()
        return recorder

    def run_large(self, argv: list[str], **options: Any) -> Recorder:
        """``main(argv)`` of the large-chain runner."""
        recorder = self._install(options)
        self.module.main(argv)
        return recorder

    def invoke(self, **options: Any) -> Recorder:
        if self.runner == "run_mode_b_large":
            return self.run_large(["--realizations", str(LARGE_REALIZATIONS)], **options)
        return self.run(**options)

    def read_summary(self, relative: str) -> Any:
        import json

        path = self.root / relative
        assert path.is_file(), f"{self.runner} wrote no {relative} under the temporary ROOT"
        return json.loads(path.read_text())


@pytest.fixture
def harness_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    def build(runner: str) -> Harness:
        return Harness(runner, tmp_path, monkeypatch)

    return build


def _expected_dispatches(runner: str) -> int:
    return 1 + LARGE_REALIZATIONS if runner == "run_mode_b_large" else 1


def _trace_event_ids(trace: Any) -> list[str]:
    assert isinstance(trace, dict) and trace, "the summary carries no connected trace"
    return [str(entry.get("event")) for entry in trace.values() if isinstance(entry, dict)]


# ---------------------------------------------------------------------------
# Criterion 1: an explicit count, dispatched through the protocol
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_each_runner_dispatches_through_the_protocol_with_a_count_of_one(
    runner: str, harness_for: Any
) -> None:
    harness = harness_for(runner)
    counts = {
        name: value
        for name, value in vars(harness.module).items()
        if "REPLICATION" in name.upper() and isinstance(value, int) and not isinstance(value, bool)
    }
    assert len(counts) == 1, f"{runner} states no single module-level replication count: {counts}"
    ((count_name, count),) = counts.items()
    assert count == 1, f"{runner}.{count_name} is {count}, not 1"

    recorder = harness.invoke()

    assert recorder.calls_named("execute_run") == []
    dispatches = recorder.calls_named("execute_protocol")
    assert len(dispatches) == _expected_dispatches(runner)
    for _, _, kwargs in dispatches:
        assert kwargs.get("replications") == count == 1


# ---------------------------------------------------------------------------
# Criterion 2: template ids that cannot collide with a recorded run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_template_ids_do_not_begin_with_pilot(runner: str, harness_for: Any) -> None:
    recorder = harness_for(runner).invoke()

    created = [run_id for _, run_id, _ in recorder.calls_named("create_run")]
    dispatched = recorder.templates()
    assert dispatched, f"{runner} dispatched nothing"
    for run_id in created + dispatched:
        assert run_id is not None and not run_id.startswith("pilot-"), run_id
    assert set(dispatched) <= set(created), "a dispatched template was never created"
    if runner == "run_mode_b_large":
        # gate, then each realization: each its own template, so a
        # realization neither reuses the gate's child nor another realization's
        assert len(set(dispatched)) == len(dispatched) == 1 + LARGE_REALIZATIONS


# ---------------------------------------------------------------------------
# Criterion 3: every evidence read after dispatch names a returned child
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_evidence_reads_name_only_the_returned_children(runner: str, harness_for: Any) -> None:
    recorder = harness_for(runner).invoke()

    children = recorder.children()
    templates = set(recorder.templates())
    assert len(recorder.dispatches) == _expected_dispatches(runner)
    assert not templates & set(children)
    reads = recorder.evidence_reads(after_first_dispatch=True)
    read_ids = {run_id for _, run_id in reads}
    assert not read_ids & templates, f"{runner} read the template after dispatch: {reads}"
    # every read names a returned child, and every child (the gate's and each
    # realization's, in the large runner) is read
    assert read_ids == set(children), (read_ids, children)


# ---------------------------------------------------------------------------
# Criterion 4: artifact payloads come through the service, not the store
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_no_runner_opens_the_store_directly(runner: str, harness_for: Any) -> None:
    harness = harness_for(runner)
    recorder = harness.invoke()

    assert harness.sqlite_connects == []
    artifact_reads = [
        run_id
        for method, run_id in recorder.evidence_reads(after_first_dispatch=True)
        if method in ("artifacts_for_run", "iter_artifacts_for_run")
    ]
    assert artifact_reads, f"{runner} read no artifact through the service"
    assert set(artifact_reads) <= set(recorder.children())


# ---------------------------------------------------------------------------
# Criterion 5: the summaries name the child
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_summaries_name_the_child_run(runner: str, harness_for: Any) -> None:
    harness = harness_for(runner)
    recorder = harness.invoke()
    dispatches = recorder.dispatches
    assert len(dispatches) == _expected_dispatches(runner)

    if runner == "run_mode_b":
        ((template, _, (child,)),) = dispatches
        summary = harness.read_summary("demos/demo-mode-b-smoke.json")
        assert summary["run"]["id"] == child != template
        artifact_ids = [str(entry["id"]) for entry in summary.get("artifacts", [])]
        assert artifact_ids, "the smoke summary carries no artifact"
        child_ids = {artifact["artifact_id"] for artifact in recorder.artifacts[child]}
        assert set(artifact_ids) <= child_ids, artifact_ids

    elif runner == "run_mode_b_full":
        ((template, _, (child,)),) = dispatches
        summary = harness.read_summary("demos/demo-mode-b-full.json")
        assert summary["run"]["id"] == child != template
        for event_id in _trace_event_ids(summary.get("trace")):
            assert child in event_id and template not in event_id, event_id

    else:
        (gate_template, _, (gate_child,)), *realizations = dispatches
        gate = harness.read_summary("demos/demo-mode-b-large-gate.json")
        assert gate["run"]["id"] == gate_child != gate_template
        for event_id in _trace_event_ids(gate.get("trace")):
            assert gate_child in event_id and gate_template not in event_id, event_id

        written = harness.read_summary("demos/demo-mode-b-large-realizations.json")
        entries = written["realizations"]
        assert len(entries) == len(realizations) == LARGE_REALIZATIONS
        for entry, (template, _, (child,)) in zip(entries, realizations, strict=True):
            assert entry["run"]["id"] == child != template
            for event_id in _trace_event_ids(entry.get("trace")):
                assert child in event_id and template not in event_id, event_id


# ---------------------------------------------------------------------------
# Criterion 6: a completed run under the template id is not evidence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", ["run_mode_b", "run_mode_b_full"])
def test_a_completed_run_under_the_template_id_is_not_read(runner: str, harness_for: Any) -> None:
    harness = harness_for(runner)
    recorder = harness.invoke(template_preexists=True)

    assert len(recorder.dispatches) == 1, f"{runner} did not dispatch over an existing template"
    ((template, _, children),) = recorder.dispatches
    assert template in recorder.events, "the fake's completed template was never set up"
    reads = recorder.evidence_reads(after_first_dispatch=False)
    assert {run_id for _, run_id in reads} == set(children), reads

    template_event_ids = [event["event_id"] for event in recorder.events[template]]
    outputs = [
        path.read_text()
        for path in sorted(harness.root.rglob("*"))
        if path.suffix in {".json", ".md"}
    ]
    for event_id in template_event_ids:
        assert not any(event_id in text for text in outputs), event_id
    summary = harness.read_summary(SUMMARIES[runner][0])
    assert summary["run"]["id"] == children[0]


# ---------------------------------------------------------------------------
# Criterion 7: an incomplete dispatch writes nothing
# ---------------------------------------------------------------------------


INCOMPLETE = [
    pytest.param("partial", "failed", id="protocol-partial-child-failed"),
    pytest.param("partial", "completed", id="protocol-partial-child-completed"),
    pytest.param("completed", "failed", id="protocol-completed-child-failed"),
]


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize(("protocol_status", "child_status"), INCOMPLETE)
def test_an_incomplete_dispatch_writes_nothing(
    runner: str,
    protocol_status: str,
    child_status: str,
    harness_for: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness = harness_for(runner)
    before = _tree(harness.root)
    options = {"protocol_status": protocol_status, "child_status": child_status}
    if runner == "run_mode_b_large":
        # the gate alone: it must not write "completed" without reading it
        recorder = harness.run_large([], **options)
    else:
        recorder = harness.run(**options)

    assert recorder.dispatches, f"{runner} dispatched nothing"
    assert _tree(harness.root) == before, f"{runner} wrote under ROOT for an incomplete run"
    not_completed = protocol_status if protocol_status != "completed" else child_status
    assert not_completed in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Criterion 8: recorded studies and builds are left as they were
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_recorded_studies_and_builds_are_left_untouched(runner: str, harness_for: Any) -> None:
    harness = harness_for(runner)
    recorder = harness.invoke()

    for path, content in harness.sentinels.items():
        assert path.is_file() and path.read_bytes() == content, path
    for protected in PROTECTED:
        directory = harness.workspace / protected
        assert sorted(p.name for p in directory.iterdir()) == [
            path.name for path in harness.sentinels if path.parent == directory
        ], directory

    assert recorder.compiles, f"{runner} compiled nothing"
    package_tree = _tree(REPO / "demos" / PACKAGES[runner])
    for compiled in recorder.compiles:
        for protected in PROTECTED:
            directory = harness.workspace / protected
            assert not _within(compiled["source"], directory), compiled["source"]
            assert not _within(compiled["output"], directory), compiled["output"]
        assert compiled["source_tree"] == package_tree, (
            f"{runner} compiled {compiled['source']}, not a mirror of demos/{PACKAGES[runner]}"
        )
    for run_id in [run_id for _, run_id, _ in recorder.calls]:
        assert run_id is None or not run_id.startswith("pilot-"), run_id


# ---------------------------------------------------------------------------
# Criterion 9: nothing is written under the real tree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_runner_paths_point_into_tmp_path(
    runner: str, harness_for: Any, tmp_path: Path
) -> None:
    before = _real_tree_state()
    harness = harness_for(runner)
    recorder = harness.invoke()

    assert recorder.constructed, f"{runner} never constructed its service"
    for workspace in recorder.constructed:
        assert _within(Path(workspace), tmp_path), workspace
    assert recorder.path_observations
    for observed in recorder.path_observations:
        assert _within(observed["ROOT"], tmp_path), observed["ROOT"]
        assert _within(observed["WORKSPACE"], tmp_path), observed["WORKSPACE"]
        for name, value in observed["paths"].items():
            if _within(value, REPO) and not _within(value, tmp_path):
                pytest.fail(f"{runner}.{name} points into the real tree: {value}")
    assert _real_tree_state() == before
