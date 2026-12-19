"""The full-replay comparison, run on every demo package and golden study.

Issue #335 surveys the comparison #333 added before any mismatch may fail a
replay child. Each source is copied into ``tmp_path``, compiled there, run
offline and fully replayed, and its child's recorded ``replay_result`` read.

The assertions are pins of the behaviour at e8f0a09. ``MATCHED_SOURCES`` names
the sources whose result the initial survey found ``matched``; each of them is
pinned to ``matched`` with no differences and all four surfaces compared, so a
later change that stops one matching fails this module. A source that is not
``matched`` is deliberately not pinned: the result is printed (run this module
with ``-s`` to read the rows) and reported in the pull request, and the work
stops for the researcher before the result may be treated as expected.

Demo packages are private: their cases skip where ``demos/build_full_chain.py``
is absent, as ``tests/test_demo_packages_compile.py`` skips, because ``demos/``
is not in a clean clone of ``main``. The golden cases run everywhere.

No provider call leaves the machine. A demo package's generative processes are
served by ``_DemoProvider`` through the monkeypatched
``genesis.service.OpenAICompatibleProvider``; a golden study's by
``GoldenProvider``; and clickbait's processes are all supplied by ``_overrides``.
Every case also replaces ``providers._OPENER.open`` with a refusal, so a real
network path fails the case rather than reaching a provider.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from genesis import providers
from genesis.providers import ProviderResponse
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.test_clickbait_end_to_end import _overrides, _service
from tests.test_release_qualification import GoldenProvider, _workspace_for

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demos"
SURVEY_KEY = "GENESIS_SURVEY_TEST_KEY"
FOUR_SURFACES = ["state", "outcomes", "datasets", "events"]

# Fixed by the initial survey, and large-chain by #337 once the comparison
# reduced the run identity nested in its engine dataset fields. A source is
# listed here only when every surveyed run of it recorded ``matched``. A source
# that is not listed is reported, not pinned: a later change that makes it
# match should not fail this module.
MATCHED_SOURCES = frozenset(
    {
        "full-chain-package",
        "large-chain-package",
        "mode-b-package",
        "platform_governance",
    }
)

DEMOS_AVAILABLE = (DEMOS / "build_full_chain.py").is_file()
DEMO_SKIP = pytest.mark.skipif(
    not DEMOS_AVAILABLE,
    reason="demos/build_full_chain.py is private and absent from this checkout",
)


def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the case if any path tries to open a real connection."""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the survey opened a provider network connection")

    monkeypatch.setattr(providers._OPENER, "open", refuse)


def _phase_from(prompt: str) -> int:
    match = re.search(r"round \(phase \+ 1\): (-?\d+)", prompt)
    if match is not None:
        return int(match.group(1))
    match = re.search(r'"phase":\s*(-?\d+)', prompt)
    return int(match.group(1)) if match is not None else 0


def _actor_from(prompt: str, label: str) -> str:
    match = re.search(rf"{label} id: (\S+)", prompt)
    return match.group(1) if match is not None else ""


def _article_ids_from(prompt: str) -> list[str]:
    seen: list[str] = []
    for article_id in re.findall(r"article-\d+-w[1-6]", prompt):
        if article_id not in seen:
            seen.append(article_id)
    return seen


class _DemoProvider:
    """A valid reply for each generative process of the three demo packages.

    The reply is shaped by the process the request names and the actor and phase
    the rendered prompt names, so the source run is deterministic and does not
    depend on a real provider. Anything else is a path the survey did not plan
    for, and fails rather than answering.
    """

    provider = "openai-compatible"

    @classmethod
    def credential_available(cls, api_key: str | None, api_key_env: str) -> bool:
        return True

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: providers.ProviderRequest) -> ProviderResponse:
        process_id = str(request.process_id or "")
        prompt = request.prompt
        phase = _phase_from(prompt)
        if process_id == "create-article":
            creator = _actor_from(prompt, "creator")
            if '"body_preview"' in prompt:
                value: dict[str, Any] = {
                    "creator": creator,
                    "phase": phase,
                    "article_id": f"article-{phase + 1}-{creator}",
                    "title": f"title {creator} {phase}",
                    "body_preview": "preview",
                    "headline_style": "plain",
                }
            else:
                value = {
                    "creator": creator,
                    "phase": phase,
                    "article_id": f"article-{phase + 1}-{creator}",
                    "title": f"title {creator} {phase}",
                    "body": "body",
                }
        elif process_id == "user-interpret":
            value = {
                "user": _actor_from(prompt, "user"),
                "phase": phase,
                "selected_articles": _article_ids_from(prompt)[:3],
                "decided_follow": False,
                "follow_creator": "",
            }
        elif process_id == "formulate-strategy":
            creator = _actor_from(prompt, "creator")
            value = {
                "creator": creator,
                "phase": phase,
                "strategy": {
                    "topic": "topic",
                    "frame": "frame",
                    "claim_style": "claim",
                    "title_style": "style",
                },
            }
        elif process_id == "classify-article":
            article_ids = _article_ids_from(prompt)
            value = {
                "article_id": article_ids[0] if article_ids else "article-1-w1",
                "frame": "frame",
                "title_style": "style",
                "claim_style": "claim",
                "notes": "notes",
            }
        elif process_id == "evaluate-clickbait":
            article_ids = _article_ids_from(prompt)
            value = {
                "article_id": article_ids[0] if article_ids else "article-1-w1",
                "clickbait_score": 3,
                "detected": False,
                "reason": "reason",
            }
        else:
            raise AssertionError(f"unexpected provider call for process {process_id!r}")
        text = json.dumps(value)
        return ProviderResponse(
            text=text,
            provider=self.provider,
            model=request.model,
            request_id="survey-request",
            parsed=json.loads(text),
        )


def _golden_provider(allowed: frozenset[str]) -> type[GoldenProvider]:
    class _OnlyThisStudy(GoldenProvider):
        def generate(self, request: providers.ProviderRequest) -> ProviderResponse:
            if str(request.process_id or "") not in allowed:
                raise AssertionError(f"unexpected provider call for process {request.process_id!r}")
            return super().generate(request)

    return _OnlyThisStudy


class _NoProvider:
    """A clickbait run supplies every process, so a provider call is a defect."""

    provider = "no-provider"

    @classmethod
    def credential_available(cls, api_key: str | None, api_key_env: str) -> bool:
        return True

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: providers.ProviderRequest) -> ProviderResponse:
        raise AssertionError(
            f"clickbait's processes are supplied by _overrides, but "
            f"{request.process_id!r} called a provider"
        )


def _create_demo_profiles(service: GenesisService, build_path: str) -> None:
    profiles = json.loads((Path(build_path) / "model_profiles.json").read_text())
    for profile in profiles:
        service.create_model_profile(
            {
                "id": str(profile["id"]),
                "provider": str(profile["provider"]),
                "base_url": "https://example.test/v1",
                "model": str(profile["model"]),
                "api_key_env": SURVEY_KEY,
                "parameters": dict(profile.get("parameters") or {}),
            }
        )


def _demo_service(tmp_path: Path, package: str) -> tuple[GenesisService, str]:
    """Copy one demo package into ``tmp_path`` and compile it there."""
    workspace = tmp_path / f"ws-{package}"
    source = workspace / "studies" / package
    source.parent.mkdir(parents=True)
    shutil.copytree(DEMOS / package, source)
    service = GenesisService(workspace)
    build = service.compile_study(f"studies/{package}", f"builds/{package}")
    _create_demo_profiles(service, build["path"])
    return service, str(build["path"])


def _failed_by(child: dict[str, Any]) -> dict[str, Any]:
    executions = child.get("executions") or []
    assert executions, f"replay {child['id']} records no execution segment"
    reason = executions[-1].get("failed_by")
    assert isinstance(reason, dict), f"replay {child['id']} records no failed_by"
    return reason


def _assert_failed_by_mismatch(child: dict[str, Any], label: str) -> dict[str, Any]:
    """Issue #339 criterion 1: failed, with a ``replay_result_mismatch`` reason."""
    assert child["status"] == "failed", f"{label} is mismatched but {child['status']}, not failed"
    reason = _failed_by(child)
    assert reason.get("kind") == "replay_result_mismatch", f"{label}: {json.dumps(reason)}"
    error = str(reason.get("error") or "")
    assert error.startswith("REPLAY_RESULT_MISMATCH:"), f"{label}: {error}"
    assert len(error) <= 300, f"{label}: {len(error)} characters"
    for field in ("process_id", "actors", "phase", "invocation_id", "attempt", "event_id"):
        assert reason.get(field) is None, f"{label}: {field} in {json.dumps(reason)}"
    assert reason.get("at"), f"{label}: {json.dumps(reason)}"
    print(f"SURVEY {label} failed_by: {json.dumps(reason)}")
    return reason


def _survey(service: GenesisService, source: str, run_ids: list[str]) -> list[dict[str, Any]]:
    """Fully replay each run and pin the invariants every source must meet."""
    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        source_run = service.get_run(run_id)
        assert source_run["status"] == "completed", (
            f"{source} run {run_id} is {source_run['status']}, not completed"
        )
        replay = service.replay_run(run_id, mode=ReplayMode.FULL)
        child = service.get_run(replay["run_id"])
        assert "replay_result" in child, f"{source} replay {replay['run_id']} records no result"
        result = child["replay_result"]
        if result.get("status") == "mismatched":
            # Issue #339: a mismatched child is failed with its reason.
            _assert_failed_by_mismatch(child, f"{source} replay {replay['run_id']}")
        else:
            assert child["status"] == "completed", (
                f"{source} replay {replay['run_id']} is {child['status']}, not completed"
            )
        assert result == replay["lineage"].get("replay_result"), (
            f"{source} replay {replay['run_id']} returned a different result than it recorded"
        )
        rows.append(
            {
                "source": source,
                "run_id": run_id,
                "child_id": replay["run_id"],
                "result": result,
            }
        )
        print(f"SURVEY {source} {run_id} -> {replay['run_id']}: {json.dumps(result)}")
    return rows


def _pin_matched(source: str, rows: list[dict[str, Any]]) -> None:
    """Criterion 5: a source fixed as matched must stay matched."""
    if source not in MATCHED_SOURCES:
        return
    for row in rows:
        result = row["result"]
        assert result.get("status") == "matched", (
            f"{source} run {row['run_id']} is no longer matched: {json.dumps(result)}"
        )
        assert result.get("differences") == [], (
            f"{source} run {row['run_id']} matches but records differences: "
            f"{json.dumps(result.get('differences'))}"
        )
        assert result.get("surfaces_compared") == FOUR_SURFACES, (
            f"{source} run {row['run_id']} compared {result.get('surfaces_compared')}"
        )


@DEMO_SKIP
def test_full_chain_package_replay_is_surveyed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _DemoProvider)
    service, build_path = _demo_service(tmp_path, "full-chain-package")
    try:
        study_id = json.loads((Path(build_path) / "build_manifest.json").read_text())["study_id"]
        template = "full-chain-package-template"
        service.create_run({"id": template, "study_id": study_id, "build": build_path})
        protocol = service.execute_protocol(template, replications=1)
        assert protocol["status"] == "completed"
        assert len(protocol["runs"]) == 1
        rows = _survey(service, "full-chain-package", list(protocol["runs"]))
        _pin_matched("full-chain-package", rows)
    finally:
        service.close()


@DEMO_SKIP
def test_large_chain_package_replay_is_surveyed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _DemoProvider)
    service, build_path = _demo_service(tmp_path, "large-chain-package")
    try:
        study_id = json.loads((Path(build_path) / "build_manifest.json").read_text())["study_id"]
        template = "large-chain-package-template"
        service.create_run({"id": template, "study_id": study_id, "build": build_path})
        protocol = service.execute_protocol(template, replications=1)
        assert protocol["status"] == "completed"
        assert len(protocol["runs"]) == 1
        rows = _survey(service, "large-chain-package", list(protocol["runs"]))
        _pin_matched("large-chain-package", rows)
    finally:
        service.close()


@DEMO_SKIP
def test_mode_b_package_replay_is_surveyed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _DemoProvider)
    service, build_path = _demo_service(tmp_path, "mode-b-package")
    try:
        study_id = json.loads((Path(build_path) / "build_manifest.json").read_text())["study_id"]
        template = "mode-b-package-template"
        service.create_run({"id": template, "study_id": study_id, "build": build_path})
        protocol = service.execute_protocol(template, replications=1)
        assert protocol["status"] == "completed"
        assert len(protocol["runs"]) == 1
        rows = _survey(service, "mode-b-package", list(protocol["runs"]))
        _pin_matched("mode-b-package", rows)
    finally:
        service.close()


def test_clickbait_mini_replay_is_surveyed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _NoProvider)
    service, build = _service(tmp_path)
    try:
        condition = {
            "id": "governance-disclosed-peer-visibility-high",
            "factors": {"governance": "disclosed", "peer-visibility": "high"},
        }
        service.create_run(
            {
                "id": "clickbait-run",
                "study_id": "clickbait-mini",
                "build": build,
                "condition_id": condition["id"],
                "condition": condition,
                "replication": 1,
            }
        )
        result = service.execute_run("clickbait-run", executor_overrides=_overrides())
        assert result["status"] == "completed"
        rows = _survey(service, "clickbait_mini", ["clickbait-run"])
        _pin_matched("clickbait_mini", rows)
        # d127: clickbait's mismatch is true; the comparison is not changed for it.
        result = rows[0]["result"]
        assert result.get("status") == "mismatched", json.dumps(result)
        surfaces = {entry.get("surface") for entry in result.get("differences") or []}
        assert {"state", "outcomes", "events"} <= surfaces, sorted(surfaces)
        # Issue #339: the mismatched child is failed, naming state version 276.
        child_id = str(rows[0]["child_id"])
        child = service.get_run(child_id)
        assert child["replay_result"] == result
        reason = _assert_failed_by_mismatch(child, f"clickbait_mini replay {child_id}")
        assert re.search(r"(?<![\w-])276(?![\w-])", str(reason["error"])), reason["error"]
        assert service.get_run("clickbait-run")["status"] == "completed"
        # A repeated request runs under the next retry id and fails the same way.
        again = service.replay_run("clickbait-run", mode=ReplayMode.FULL)
        retry_id = str(again["run_id"])
        assert retry_id == f"{child_id}-retry2", retry_id
        retry = service.get_run(retry_id)
        assert retry["replay_result"]["status"] == "mismatched", json.dumps(retry["replay_result"])
        assert again["lineage"]["replay_result"] == retry["replay_result"]
        retry_reason = _assert_failed_by_mismatch(retry, f"clickbait_mini replay {retry_id}")
        assert re.search(r"(?<![\w-])276(?![\w-])", str(retry_reason["error"])), retry_reason
        assert service.get_run(child_id) == child
        assert service.get_run("clickbait-run")["status"] == "completed"
    finally:
        service.close()


def test_community_formation_replay_is_surveyed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr(
        "genesis.service.OpenAICompatibleProvider", _golden_provider(frozenset({"interpret-event"}))
    )
    service = _workspace_for(tmp_path, "community_formation")
    try:
        # enact-response is marked supplied_at_run_time; this executor returns
        # what the build's inert one did, as tests/test_golden_baselines.py does.
        result = service.execute_run(
            "community-formation-run",
            executor_overrides={"enact-response": lambda _invocation: {}},
        )
        assert result["status"] == "completed"
        rows = _survey(service, "community_formation", ["community-formation-run"])
        _pin_matched("community_formation", rows)
        # d110 and d115 amendment 1: the unsupplied process keeps it not comparable.
        result = rows[0]["result"]
        assert result.get("status") == "not_comparable", json.dumps(result)
        assert result.get("reason") == "unsupplied_processes", json.dumps(result)
        assert result.get("unsupplied_processes") == ["enact-response"], json.dumps(result)
        child = service.get_run(str(rows[0]["child_id"]))
        assert child["status"] == "completed", child["status"]
        assert not any("failed_by" in segment for segment in child.get("executions") or [])
    finally:
        service.close()


def test_platform_governance_replay_is_surveyed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr(
        "genesis.service.OpenAICompatibleProvider",
        _golden_provider(frozenset({"formulate-strategy", "generate-content"})),
    )
    service = _workspace_for(tmp_path, "platform_governance")
    try:
        protocol = service.execute_protocol("platform-governance-run", replications=2)
        assert protocol["status"] == "completed"
        assert len(protocol["runs"]) == 4
        rows = _survey(service, "platform_governance", list(protocol["runs"]))
        _pin_matched("platform_governance", rows)
    finally:
        service.close()


# -- Issue #345: the conformance command on the golden studies ---------------------------
#
# ``genesis conformance-check <workspace> --run-id <id>`` is run through
# ``genesis.cli.main`` on each golden study, after the service that made the
# source runs is closed. The values pinned are those a probe of
# ``check_conformance`` gave at d2fc574. The command is absent there, so these
# cases fail at d2fc574. They sit in their own cases, so the existing survey
# cases and their run counts are unchanged.


def _conformance_command(
    capsys: pytest.CaptureFixture[str], workspace: Path, run_id: str
) -> tuple[Any, dict[str, Any], str]:
    """Run the command; return (exit code or None, the printed report, stderr)."""
    from genesis.cli import main

    capsys.readouterr()
    code: Any = None
    try:
        main(["conformance-check", str(workspace), "--run-id", run_id])
    except SystemExit as exited:
        code = exited.code
    captured = capsys.readouterr()
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 1, f"{run_id}: stdout is not one report: {captured.out!r} {captured.err!r}"
    report = json.loads(lines[0])
    assert isinstance(report, dict), report
    print(f"CONFORMANCE {run_id} exit {code!r}: {json.dumps(report)}")
    return code, report, captured.err


def test_platform_governance_conformance_check_conforms_with_no_functions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr(
        "genesis.service.OpenAICompatibleProvider",
        _golden_provider(frozenset({"formulate-strategy", "generate-content"})),
    )
    service = _workspace_for(tmp_path, "platform_governance")
    workspace = Path(service.workspace)
    try:
        protocol = service.execute_protocol("platform-governance-run", replications=2)
        assert protocol["status"] == "completed"
        run_ids = list(protocol["runs"])
        assert len(run_ids) == 4
    finally:
        service.close()

    for run_id in run_ids:
        code, report, err = _conformance_command(capsys, workspace, run_id)
        assert code is None, f"{run_id} exited {code!r}: {err}"
        assert err == ""
        assert report["run_id"] == run_id
        assert report["status"] == "conforms", json.dumps(report)
        assert report["reason"] is None
        assert report["child_status"] == "completed"
        assert report["replay_result"]["status"] == "matched", json.dumps(report)
        assert report["replay_result"]["differences"] == []
        assert report["functions"] == []
        assert report["not_checked"] == []

    after = GenesisService(workspace)
    try:
        for run_id in run_ids:
            assert after.get_run(run_id)["status"] == "completed", run_id
    finally:
        after.close()


def test_community_formation_conformance_check_is_incomplete_with_its_unsupplied_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr(
        "genesis.service.OpenAICompatibleProvider", _golden_provider(frozenset({"interpret-event"}))
    )
    service = _workspace_for(tmp_path, "community_formation")
    workspace = Path(service.workspace)
    try:
        result = service.execute_run(
            "community-formation-run",
            executor_overrides={"enact-response": lambda _invocation: {}},
        )
        assert result["status"] == "completed"
    finally:
        service.close()

    code, report, err = _conformance_command(capsys, workspace, "community-formation-run")

    assert code == 1, f"exited {code!r}: {err}"
    assert err == ""
    assert report["run_id"] == "community-formation-run"
    assert report["status"] == "incomplete", json.dumps(report)
    assert report["reason"] == "replay_not_comparable"
    assert report["child_status"] == "completed"
    replay = report["replay_result"]
    assert replay["status"] == "not_comparable", json.dumps(replay)
    assert replay["reason"] == "unsupplied_processes"
    assert replay["unsupplied_processes"] == ["enact-response"]
    assert report["functions"] == []
    assert report["not_checked"] == [
        {"process_id": "enact-response", "reason": "supplied_at_run_time"}
    ]

    after = GenesisService(workspace)
    try:
        assert after.get_run("community-formation-run")["status"] == "completed"
    finally:
        after.close()
