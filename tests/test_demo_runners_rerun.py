"""A guarded rerun reuses its own build and never an old child for a new one.

The real persistence records a build hash once, and ``compile_study`` refuses a
second record of it. Each runner used to delete its own build directory and
compile again on every start, so a second ``main()`` raised
``ALREADY_EXISTS: build ... already recorded`` before it reached
``execute_protocol`` -- and it had deleted the build its existing template and
children used. The runners now key their build path and template id to the
build, so a rerun of the same package reuses it while a changed package gets a
new build and a new child, never the old completed one under the new build.

These tests start each runner twice against the real ``GenesisService`` (the
real compiler and persistence). Most stub only the protocol dispatch and its
evidence reads; the changed-package dispatch case uses the real
``execute_protocol`` and stubs only ``execute_run``, so no provider is called
and no Mode-B run happens.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
AUTHOR = REPO / "tests" / "test_demo_runners_dispatch.py"

# demos/ is gitignored and tracked only on dev: on a clean clone of main the
# runners are absent, as in tests/test_paid_demo_guard.py.
pytestmark = pytest.mark.skipif(
    not (REPO / "demos" / "paid_guard.py").is_file(),
    reason="demos/paid_guard.py is local-only and absent from this checkout",
)

PACKAGES = {
    "run_mode_b": "mode-b-package",
    "run_mode_b_full": "full-chain-package",
    "run_mode_b_large": "large-chain-package",
}
RUNNERS = list(PACKAGES)


def _within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


class RecordingService(GenesisService):
    """The real service, with only the protocol dispatch and its reads stubbed."""

    created: list[RecordingService] = []

    def __init__(self, workspace: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(workspace, *args, **kwargs)
        type(self).created.append(self)
        self.dispatches: list[tuple[str, dict[str, Any]]] = []
        self.compiles: list[tuple[str, str]] = []
        self.compiled: list[dict[str, Any]] = []
        self._children: dict[str, dict[str, Any]] = {}

    def compile_study(self, source: Any, output: Any, **kwargs: Any) -> dict[str, Any]:
        compiled = super().compile_study(source, output, **kwargs)
        self.compiles.append((str(source), str(output)))
        self.compiled.append(dict(compiled))
        return compiled

    def execute_protocol(self, run_id: str, **kwargs: Any) -> dict[str, Any]:
        # The template must exist before it is dispatched; this is the real read.
        template = super().get_run(str(run_id))
        child_id = f"{run_id}-child-{len(self.dispatches) + 1}"
        self._children[child_id] = {
            "id": child_id,
            "study_id": template.get("study_id"),
            "build": template.get("build"),
            "build_path": template.get("build_path"),
            "status": "completed",
        }
        self.dispatches.append((str(run_id), dict(kwargs)))
        return {
            "experiment_id": str(run_id),
            "runs": [child_id],
            "failed_runs": [],
            "failures": {},
            "paused_runs": [],
            "capped_runs": {},
            "aggregates": {},
            "status": "completed",
        }

    def get_run(self, run_id: str) -> dict[str, Any]:
        if str(run_id) in self._children:
            return dict(self._children[str(run_id)])
        return super().get_run(str(run_id))

    def trace_run(self, run_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        return []

    def artifacts_for_run(self, run_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        return []


@pytest.fixture
def runner_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A factory: the imported runner, patched to a temporary ROOT and workspace."""

    def build(runner: str) -> Any:
        module = __import__(f"demos.{runner}", fromlist=["main"])
        root = tmp_path / "root"
        workspace = tmp_path / "workspace"
        (root / "demos").mkdir(parents=True)
        (root / "docs" / "demos").mkdir(parents=True)
        shutil.copytree(REPO / "demos" / PACKAGES[runner], root / "demos" / PACKAGES[runner])
        real_workspace = REPO / "genesis-workspace"
        for name, value in list(vars(module).items()):
            if not isinstance(value, Path):
                continue
            if _within(value, real_workspace):
                monkeypatch.setattr(
                    module,
                    name,
                    workspace / value.resolve().relative_to(real_workspace.resolve()),
                )
            elif _within(value, REPO):
                monkeypatch.setattr(
                    module, name, root / value.resolve().relative_to(REPO.resolve())
                )
        monkeypatch.setattr(module, "GenesisService", RecordingService)
        monkeypatch.delenv("GENESIS_ENABLE_PAID_DEMOS", raising=False)
        RecordingService.created = []
        return module

    return build


def _start(module: Any, runner: str, argv: list[str] | None = None) -> RecordingService:
    if runner == "run_mode_b_large":
        module.main(argv if argv is not None else [])
    else:
        module.main()
    return RecordingService.created[-1]


def _tree(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_second_guarded_run_reuses_the_build_and_dispatches(
    runner: str, runner_module: Any
) -> None:
    module = runner_module(runner)

    first = _start(module, runner)
    assert len(first.compiles) == 1, f"{runner} did not compile its first start"
    assert first.dispatches, f"{runner} did not dispatch on its first start"
    build_dir = Path(first.compiled[0]["path"])
    manifest = json.loads((build_dir / "build_manifest.json").read_text())
    compiled_tree = _tree(build_dir)

    if runner == "run_mode_b_large":
        # The documented pipeline: the gate first, then --realizations in a
        # later invocation. That invocation dispatches the gate and one
        # realization, and must reach both.
        second = _start(module, runner, ["--realizations", "1"])
        assert len(second.dispatches) == 2, second.dispatches
        assert [kwargs.get("replications") for _, kwargs in second.dispatches] == [1, 1]
    else:
        second = _start(module, runner)
        assert len(second.dispatches) == 1, second.dispatches
        assert second.dispatches[0][1].get("replications") == 1

    assert second.compiles == [], (
        f"{runner} recompiled on its second start instead of reusing "
        f"{build_dir}; the recorded build hash is refused"
    )
    assert json.loads((build_dir / "build_manifest.json").read_text()) == manifest, (
        f"{runner} rewrote its build on the second start"
    )
    assert _tree(build_dir) == compiled_tree, f"{runner} changed its build on the second start"


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_changed_package_compiles_a_new_build(runner: str, runner_module: Any) -> None:
    module = runner_module(runner)

    first = _start(module, runner)
    assert len(first.compiles) == 1, f"{runner} did not compile its first start"
    old_build_dir = Path(first.compiled[0]["path"])
    before = json.loads((old_build_dir / "build_manifest.json").read_text())
    old_tree = _tree(old_build_dir)

    prompt = module.SOURCED_PACKAGE / "prompts" / "create-article.txt"
    prompt.write_text(prompt.read_text() + "\nWrite one more sentence.\n")

    second = _start(module, runner)
    assert len(second.compiles) == 1, f"{runner} reused the old build for a changed package"
    new_build_dir = Path(second.compiled[0]["path"])
    assert new_build_dir != old_build_dir, (
        f"{runner} compiled the changed package over the build its first child used"
    )
    after = json.loads((new_build_dir / "build_manifest.json").read_text())
    assert after["build_hash"] != before["build_hash"], after
    assert after["package_closure_digest"] != before["package_closure_digest"], after
    assert _tree(old_build_dir) == old_tree, f"{runner} changed the first build"
    assert first.dispatches[0][0] != second.dispatches[0][0], (
        f"{runner} dispatched the changed package under the old template id"
    )


class RealDispatchService(GenesisService):
    """The real service, real protocol dispatch, with only the run execution stubbed.

    ``execute_run`` records the build the child was dispatched against and marks
    the child completed, so no provider is called while ``execute_protocol``
    names and reuses children exactly as it does for a guarded run.
    """

    created: list[RealDispatchService] = []

    def __init__(self, workspace: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(workspace, *args, **kwargs)
        type(self).created.append(self)
        self.executed: list[dict[str, Any]] = []

    def execute_run(self, run_id: str, **kwargs: Any) -> dict[str, Any]:
        run = self.get_run(str(run_id))
        build_ref = str(run.get("build") or run.get("build_path") or "")
        build_dir = self.resolve_path(build_ref) if build_ref else None
        build_hash = ""
        if build_dir is not None and (build_dir / "build_manifest.json").is_file():
            build_hash = str(
                json.loads((build_dir / "build_manifest.json").read_text()).get("build_hash", "")
            )
        self.executed.append({"run_id": str(run_id), "build": build_ref, "build_hash": build_hash})
        if run.get("status") != "completed":
            running = self.transition_run(str(run_id), "running", run["version"])
            self.transition_run(str(run_id), "completed", running["version"])
        return run

    def trace_run(self, run_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        return []

    def artifacts_for_run(self, run_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        return []


def _start_real(module: Any, runner: str, argv: list[str] | None = None) -> RealDispatchService:
    if runner == "run_mode_b_large":
        module.main(argv if argv is not None else [])
    else:
        module.main()
    return RealDispatchService.created[-1]


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_changed_package_dispatches_a_new_child_against_the_new_build(
    runner: str, runner_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: a changed package must not reuse the earlier completed child."""
    module = runner_module(runner)
    monkeypatch.setattr(module, "GenesisService", RealDispatchService)
    RealDispatchService.created = []

    first = _start_real(module, runner)
    assert len(first.executed) == 1, first.executed
    first_child = first.executed[0]
    old_build_dir = Path(first_child["build"])
    old_manifest = json.loads((old_build_dir / "build_manifest.json").read_text())
    assert old_manifest["build_hash"] == first_child["build_hash"]
    old_tree = _tree(old_build_dir)

    prompt = module.SOURCED_PACKAGE / "prompts" / "create-article.txt"
    prompt.write_text(prompt.read_text() + "\nWrite one more sentence.\n")

    second = _start_real(module, runner)
    assert len(second.executed) == 1, second.executed
    second_child = second.executed[0]
    assert second_child["run_id"] != first_child["run_id"], (
        f"{runner} dispatched the changed package as the earlier completed child"
    )
    assert second_child["build_hash"] != first_child["build_hash"], second_child
    new_build_dir = Path(second_child["build"])
    assert new_build_dir != old_build_dir, second_child
    assert _tree(old_build_dir) == old_tree, (
        f"{runner} overwrote the build the first child was executed against"
    )
    assert (
        json.loads((new_build_dir / "build_manifest.json").read_text())["build_hash"]
        == (second_child["build_hash"])
    )


def test_a_changed_package_dispatches_new_realizations(
    runner_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The large realizations use the same changed-package path as the gate."""
    runner = "run_mode_b_large"
    module = runner_module(runner)
    monkeypatch.setattr(module, "GenesisService", RealDispatchService)
    RealDispatchService.created = []
    argv = ["--realizations", "1"]

    first = _start_real(module, runner, argv)
    assert len(first.executed) == 2, first.executed
    first_ids = {entry["run_id"] for entry in first.executed}
    first_hashes = {entry["build_hash"] for entry in first.executed}
    old_build_dir = Path(first.executed[0]["build"])
    old_tree = _tree(old_build_dir)

    prompt = module.SOURCED_PACKAGE / "prompts" / "create-article.txt"
    prompt.write_text(prompt.read_text() + "\nWrite one more sentence.\n")

    second = _start_real(module, runner, argv)
    assert len(second.executed) == 2, second.executed
    assert {entry["run_id"] for entry in second.executed}.isdisjoint(first_ids), (
        "a changed package reused a completed gate or realization child"
    )
    assert all(entry["build_hash"] not in first_hashes for entry in second.executed), (
        second.executed
    )
    assert _tree(old_build_dir) == old_tree, (
        "the changed package overwrote the build the first realizations used"
    )


def _author_module() -> ModuleType:
    """The Test Author's fake and harness, loaded without changing that file."""
    spec = importlib.util.spec_from_file_location("author_demo_runner_dispatch_rerun", AUTHOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_compile_that_refuses_a_second_record_is_not_called_again(
    runner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finding's other probe: a fake that refuses a second build record."""
    author = _author_module()
    harness = author.Harness(runner, tmp_path, monkeypatch)
    compiled: list[tuple[str, str]] = []
    original = author.FakeService.compile_study

    def refusing(self: Any, source: Any, output: Any, **kwargs: Any) -> dict[str, Any]:
        key = (str(source), str(output))
        if key in compiled:
            raise ValueError(f"ALREADY_EXISTS: build {'f' * 64} already recorded")
        compiled.append(key)
        return original(self, source, output, **kwargs)

    monkeypatch.setattr(author.FakeService, "compile_study", refusing)
    harness.invoke()
    harness.invoke()
    assert len(compiled) == 1, f"{runner} compiled again after a refused build record"
