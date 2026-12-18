"""A scripted heatwave guided session compiles into the study its answers described.

Issue #159 carries the combined guarantee of #155 and #157: the five-stage guided
session, built from the researcher's heatwave answers, wires every process read,
seeds the users with their follow lists, scopes the feed with ``actor_record``,
gates the warning on ``condition.factors.warning-timing`` and binds the models to
the session's own profile. The checks below run that one session through the
public service calls -- ``start_elicitation``, ``submit_elicitation_message``,
``draft_elicitation``, ``preview_elicitation_stage``, ``approve_elicitation_stage``
-- then compile the approved package with the real ``compile_study``.

Two in-memory variants of the fixture show the absence checks are not vacuous:
removing the warning gate leaves the factor unread, and naming an artifact no
process produces leaves the input unproduced. The factor variant reaches the
final preview and is refused at the final approval. The input's producer error
belongs to the openness layer, so the domain-stage inspection reports it as soon
as the artifact is declared and the domain approval is refused there; a second
test pins that earlier refusal. The checked-in fixture is never changed.

Issue #181 made the shipped ``three-layer-study`` 2.0, in which study foundation
drafts the factor; this fixture is the 1.0 conversation. Each session here is
therefore a 1.0 session, made as a session recorded before 2.0 existed: it is
started by a service on a root holding only 1.0
(``workflows/three-layer-study/versions``, whose one package is the kept 1.0), then
continued by the test's service on the full ``workflows/`` root. Before the kept
copy exists the shipped top-level package is 1.0, and the session is started on
``workflows/`` itself.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from genesis.providers import ProviderResponse
from genesis.runtime import _evaluate_condition
from genesis.service import GenesisService

FIXTURE = Path(__file__).resolve().parent / "golden_conversations" / "heatwave.yaml"
WORKFLOW_ID = "three-layer-study"
WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
KEPT_1_0 = WORKFLOWS / WORKFLOW_ID / "versions" / "1.0"
PROFILE = {
    "id": "assistant",
    "provider": "openai-compatible",
    "base_url": "https://example.test/v1",
    "model": "scripted-model",
    "api_key_env": "GENESIS_FAKE_KEY",
}
WIRING_STAGES = ("openness", "domain", "experiment-design")
FORBIDDEN_CODES = {
    "INPUT_ARTIFACT_UNPRODUCED",
    "FACTOR_UNREAD",
    "CONDITION_FACTOR_UNKNOWN",
    "MODEL_PROFILE_UNRESOLVED",
}
USER_FOLLOWS = {
    "u1": ["weather-agency", "news-outlet"],
    "u2": ["news-outlet"],
    "u3": ["weather-agency"],
    "u4": [],
    "u5": ["weather-agency", "news-outlet"],
    "u6": ["news-outlet"],
    "u7": ["weather-agency", "news-outlet"],
    "u8": [],
}
FEED_ENTRY = {"actor_record": "state.users", "list": "follows"}
FACTOR_PATH = "condition.factors.warning-timing"
UNPRODUCED_INPUT = "unproduced-feed"


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers and phrase groups are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_heatwave_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GUIDED_PROMPTS = _load_test_module("test_guided_prompts_wire_the_study")
SESSION_DEFAULT = _load_test_module("test_guided_session_profile_default")
GOLDEN = _load_test_module("test_elicitation_golden_conversations")


class HeatwaveProvider:
    """Scripted assistant: readiness evaluations, and drafts taken from the fixture.

    A draft request is answered only with the operations the fixture's stage
    declares, so a prompt that lost a wiring question cannot change what the
    session drafts. Every request is recorded for the request checks.
    """

    provider = "scripted-heatwave"

    def __init__(self, fixture: dict[str, Any]) -> None:
        self.fixture = fixture
        self.requests: list[str] = []
        self.by_stage: dict[str, dict[str, list[str]]] = {
            stage_id: {"evaluation": [], "draft": []} for stage_id in fixture["stages"]
        }
        self.other_requests: list[str] = []

    def _respond(self, payload: dict[str, Any]) -> ProviderResponse:
        text = json.dumps(payload)
        return ProviderResponse(
            text,
            self.provider,
            "scripted-model",
            f"request-{len(self.requests)}",
            parsed=payload,
        )

    def generate(self, request: Any) -> ProviderResponse:
        prompt = request.prompt
        self.requests.append(prompt)
        if prompt.startswith("# What the researcher said"):
            # The advisory intent check; the fixture's drafts contradict no answer.
            return self._respond({"findings": []})
        if "Evaluate the researcher's most recent answer" in prompt:
            stage_id = GOLDEN._evaluation_stage(prompt)
            pending_turn = GOLDEN._pending_turn(prompt)
            self.by_stage[stage_id]["evaluation"].append(prompt)
            return self._respond(
                {
                    "status": "ready_to_draft",
                    "summary": "Stage settled by the researcher answer.",
                    "evidence": [
                        {
                            "claim": "Researcher answer accepted.",
                            "source_turns": [pending_turn],
                        }
                    ],
                    "decision_coverage": GOLDEN._decision_coverage(stage_id, pending_turn),
                    "ambiguities": [],
                }
            )
        match = re.search(r"Stage: .*\((.*)\)", prompt)
        if match is None:
            self.other_requests.append(prompt)
            return self._respond({"findings": []})
        stage_id = match.group(1)
        self.by_stage[stage_id]["draft"].append(prompt)
        base_version = 1
        base_match = re.search(r"Base specification version: (\d+)", prompt)
        if base_match:
            base_version = int(base_match.group(1))
        operations = self.fixture["stages"][stage_id]["draft"]
        return self._respond(
            {
                "stage_id": stage_id,
                "base_specification_version": base_version,
                "operations": operations,
                "evidence": [
                    {"target": operation["path"], "source_turns": [1]} for operation in operations
                ],
                "assumptions": [],
                "unresolved_questions": [],
                "affected_checklist_items": [],
            }
        )


def _root_holding_only_1_0() -> Path:
    """The kept 1.0 alone; before it is kept, the shipped root, whose package is 1.0."""
    return KEPT_1_0.parent if KEPT_1_0.is_dir() else WORKFLOWS


def _start_1_0_session(service: GenesisService, payload: dict[str, Any]) -> str:
    """Start the session on a root holding only 1.0, as before 2.0 existed."""
    previous = os.environ.get("GENESIS_WORKFLOWS")
    os.environ["GENESIS_WORKFLOWS"] = str(_root_holding_only_1_0())
    try:
        starter = GenesisService(service.workspace)
        try:
            session = starter.start_elicitation(payload)
        finally:
            starter.close()
    finally:
        if previous is None:
            os.environ.pop("GENESIS_WORKFLOWS", None)
        else:
            os.environ["GENESIS_WORKFLOWS"] = previous
    assert session["workflow_version"] == "1.0", session["workflow_version"]
    session_id = str(session["session_id"])
    # The test's service, on the full root, serves it the version it recorded.
    assert service.get_elicitation(session_id)["workflow_version"] == "1.0"
    return session_id


def _service(tmp_path: Path) -> GenesisService:
    service = GenesisService(tmp_path / "workspace")
    service.create_model_profile(dict(PROFILE))
    return service


def _drive(
    service: GenesisService,
    fixture: dict[str, Any],
    *,
    stop_stage: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Run the fixture through the service's public five-stage calls."""
    specification_id = fixture["specification_id"]
    service.create_specification(
        {
            "id": specification_id,
            "title": fixture["title"],
            "description": fixture["description"],
        }
    )
    session_id = _start_1_0_session(
        service,
        {
            "specification_id": specification_id,
            "workflow_id": WORKFLOW_ID,
            "model_profile_id": PROFILE["id"],
            "researcher_id": "researcher",
        },
    )
    attempts: list[dict[str, Any]] = []
    preview: dict[str, Any] | None = None
    for stage_id in fixture["stages"]:
        session = service.get_elicitation(session_id)
        assert session["current_stage"] == stage_id, (session["current_stage"], stage_id)
        for answer in fixture["stages"][stage_id]["answers"]:
            session = service.get_elicitation(session_id)
            if session["status"] != "awaiting_answer":
                break
            service.submit_elicitation_message(session_id, str(answer))
            attempts.extend(service.get_elicitation(session_id)["last_assistant_attempts"])
        service.draft_elicitation(session_id)
        attempts.extend(service.get_elicitation(session_id)["last_assistant_attempts"])
        session = service.preview_elicitation_stage(session_id)
        if stage_id == stop_stage:
            preview = session["pending_preview"]
            break
        service.approve_elicitation_stage(session_id, approved_by="researcher")
    session = service.get_elicitation(session_id)
    assert session["workflow_version"] == "1.0", session["workflow_version"]
    return session, attempts, preview


def _approved_specification(service: GenesisService, specification_id: str) -> dict[str, Any]:
    directory = service.workspace / ".genesis" / "specifications" / specification_id
    sections = {
        name: yaml.safe_load((directory / f"{name}.yaml").read_text())
        for name in ("openness", "domain", "protocol", "models")
    }
    sections["prompts"] = sorted(path.stem for path in (directory / "prompts").glob("*.txt"))
    return sections


def _processes(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(process["id"]): process for process in document["processes"]}


def _policy(document: dict[str, Any], policy_id: str) -> dict[str, Any]:
    return next(policy for policy in document["visibility"] if policy["id"] == policy_id)


def _feed_entries(scope: Any) -> list[dict[str, Any]]:
    entries = scope["in"]
    return entries if isinstance(entries, list) else [entries]


def _assert_openness_wiring(approved: dict[str, Any], domain: dict[str, Any]) -> None:
    processes = _processes(approved["openness"])
    assert {"agency-post", "user-act"} <= set(processes)
    produced = {
        str(output["artifact_type"])
        for process in processes.values()
        for output in process.get("outputs", ())
    }
    state_ids = {str(state["id"]) for state in domain["states"]}
    policies = {str(policy["id"]): policy for policy in domain["visibility"]}
    for process_id in ("agency-post", "user-act"):
        process = processes[process_id]
        assert process["executor"]["mode"] == "generative", process
        prompt_ref = str(process["prompt_ref"])
        assert prompt_ref in approved["prompts"], (prompt_ref, approved["prompts"])
        # Every read is state seen through the context policy or an artifact a
        # declared process produces.
        policy = policies[str(process["context_policy"])]
        for path in policy.get("allow", ()):
            text = str(path)
            if text.startswith(("state.", "condition", "inputs", "actor", "events")):
                continue
            assert text in state_ids, (process_id, text, state_ids)
        for artifact in process.get("inputs", ()):
            assert str(artifact) in produced, (process_id, artifact, produced)
    written = {
        str(effect["field"])
        for process in processes.values()
        for effect in process.get("state_effects", ())
    }
    assert {"posts", "repost-counts", "concern"} <= written, written
    concern_effects = [
        effect
        for process in processes.values()
        for effect in process.get("state_effects", ())
        if str(effect.get("field")) == "concern"
    ]
    assert any(effect.get("key") == "actor" for effect in concern_effects), concern_effects


def _assert_domain_wiring(domain: dict[str, Any]) -> dict[str, Any]:
    users = next(state for state in domain["states"] if state["id"] == "users")
    records = users["initial"]
    assert {str(record["id"]): list(record["follows"]) for record in records} == USER_FOLLOWS
    feed = _policy(domain, "user-feed")
    assert FEED_ENTRY in _feed_entries(feed["scope"]["posts"])
    official = _policy(domain, "official-context")
    return official["available_when"][FACTOR_PATH]


def _assert_factor_gate(gate: dict[str, Any]) -> None:
    for level in ("early", "late"):
        for round_number in range(1, 5):
            state = {
                "condition": {"factors": {"warning-timing": level}},
                "protocol": {"phase": round_number},
            }
            expected = level == "early" or round_number >= 3
            assert _evaluate_condition(gate, state) is expected, (level, round_number)


def _assert_experiment_wiring(approved: dict[str, Any], profile: dict[str, Any]) -> None:
    protocol = approved["protocol"]
    factor = next(factor for factor in protocol["factors"] if factor["id"] == "warning-timing")
    assert factor["levels"] == ["early", "late"], factor
    assert protocol["time_model"]["end"] == 4, protocol["time_model"]
    assert approved["models"]["models"], approved["models"]
    for model in approved["models"]["models"]:
        assert model["endpoint_ref"] == profile["id"], model
        assert model["provider"] == profile["provider"], model
        assert model["model"] == profile["model"], model


def _assert_recorded_requests(provider: HeatwaveProvider, profile_id: str) -> None:
    for stage_id in WIRING_STAGES:
        questions = {
            "openness": GUIDED_PROMPTS.OPENNESS_QUESTIONS,
            "domain": GUIDED_PROMPTS.DOMAIN_QUESTIONS,
            "experiment-design": GUIDED_PROMPTS.EXPERIMENT_QUESTIONS,
        }[stage_id]
        for kind in ("evaluation", "draft"):
            texts = provider.by_stage[stage_id][kind]
            assert texts, f"no {kind} request recorded for {stage_id}"
            for group, phrases in questions.items():
                for text in texts:
                    missing = GUIDED_PROMPTS._missing(text, phrases)
                    assert not missing, f"{stage_id} {kind} request lacks {group}: {missing}"
    drafts = provider.by_stage["experiment-design"]["draft"]
    assert drafts
    assert SESSION_DEFAULT._names(drafts[0], "endpoint_ref", profile_id), drafts[0]


def _build_dir(service: GenesisService, compiled: dict[str, Any]) -> Path:
    path = Path(compiled["path"])
    if not path.is_absolute():
        path = service.workspace / path
    assert (path / "validation_report.json").is_file(), path
    return path


def _assert_compile_warnings(compiled: dict[str, Any], build_dir: Path) -> None:
    report = json.loads((build_dir / "validation_report.json").read_text())
    assert report["valid"] is True, report
    for warnings in (compiled["warnings"], report["warnings"]):
        for warning in warnings:
            code = str(warning.get("code"))
            assert code not in FORBIDDEN_CODES, warning
            if code == "STATE_NEVER_WRITTEN":
                # The users' records are fixed data; only that state may stay unwritten.
                assert warning.get("path") == "domain.states.users", warning


def _assert_build_wiring(build_dir: Path, profile: dict[str, Any]) -> None:
    # Every check here reads a build file: state_model.json for the users'
    # initial records, context_policies.json for the feed scope and the gate,
    # model_profiles.json for the session-profile binding. The package checks
    # in _assert_openness_wiring, _assert_domain_wiring and
    # _assert_experiment_wiring read the accepted YAML under
    # .genesis/specifications/<id>/.
    state_model = json.loads((build_dir / "state_model.json").read_text())
    users = next(state for state in state_model if state["id"] == "users")
    assert {
        str(record["id"]): list(record["follows"]) for record in users["initial"]
    } == USER_FOLLOWS
    policies = {
        str(policy["id"]): policy
        for policy in json.loads((build_dir / "context_policies.json").read_text())
    }
    assert FEED_ENTRY in _feed_entries(policies["user-feed"]["scope"]["posts"])
    gate = policies["official-context"]["available_when"][FACTOR_PATH]
    _assert_factor_gate(gate)
    models = json.loads((build_dir / "model_profiles.json").read_text())
    assert models
    for model in models:
        assert model["endpoint_ref"] == profile["id"], model
        assert model["provider"] == profile["provider"], model
        assert model["model"] == profile["model"], model


def test_guided_heatwave_session_compiles_wired(tmp_path: Path) -> None:
    fixture = yaml.safe_load(FIXTURE.read_text())
    service = _service(tmp_path)
    provider = HeatwaveProvider(fixture)
    service._elicitation_provider = (  # type: ignore[method-assign]
        lambda _profile_id, **_kwargs: provider
    )
    try:
        session, attempts, _preview = _drive(service, fixture)

        # Criteria 3 and 4: the session finishes, and no response was refused.
        assert session["status"] == "completed"
        assert all(progress["status"] == "approved" for progress in session["stages"].values())
        assert attempts
        assert [attempt["status"] for attempt in attempts] == ["valid"] * len(attempts), attempts

        # Criteria 2 and 8: the approved package carries the wiring.
        approved = _approved_specification(service, fixture["specification_id"])
        _assert_openness_wiring(approved, approved["domain"])
        _assert_factor_gate(_assert_domain_wiring(approved["domain"]))
        _assert_experiment_wiring(approved, PROFILE)

        # Criterion 5: the requests the session sent carried the wiring questions.
        _assert_recorded_requests(provider, PROFILE["id"])

        # Criterion 6: the approved package compiles, and its warnings name no
        # missing producer, unread factor, unknown factor or unresolved profile.
        compiled = service.compile_study(
            None,
            f"builds/{fixture['specification_id']}",
            specification_id=fixture["specification_id"],
        )
        build_dir = _build_dir(service, compiled)
        _assert_compile_warnings(compiled, build_dir)

        # Criterion 8: the build carries the same wiring the package does.
        _assert_build_wiring(build_dir, PROFILE)
    finally:
        service.close()


def _declare_unproduced_artifact(fixture: dict[str, Any]) -> None:
    for operation in fixture["stages"]["domain"]["draft"]:
        if operation["path"] == "/domain/artifacts":
            operation["value"] = [
                *operation["value"],
                {
                    "id": UNPRODUCED_INPUT,
                    "artifact_type": "feed",
                    "schema_ref": "post-record",
                },
            ]


def _name_unproduced_input(fixture: dict[str, Any]) -> None:
    for operation in fixture["stages"]["openness"]["draft"]:
        if operation["path"] != "/openness/processes":
            continue
        for process in operation["value"]:
            if process["id"] == "user-act":
                process["inputs"] = [*process["inputs"], UNPRODUCED_INPUT]


def _mutate_variant(fixture: dict[str, Any], variant: str) -> dict[str, Any]:
    data = copy.deepcopy(fixture)
    if variant == "factor-unread":
        for operation in data["stages"]["domain"]["draft"]:
            if operation["path"] != "/domain/visibility":
                continue
            for policy in operation["value"]:
                if policy["id"] == "official-context":
                    policy.pop("available_when")
                    # The allow entry alone counts as a read, so the variant
                    # removes every site that names the factor.
                    policy["allow"] = [path for path in policy["allow"] if path != FACTOR_PATH]
        return data
    if variant == "bare-conditions":
        # Finding J of the 2026-12-02 guided recheck: the redraft answers
        # FACTOR_UNREAD by dropping the factor for two bare conditions, and the
        # domain still reads nothing of the condition.
        data = _mutate_variant(data, "factor-unread")
        for operation in data["stages"]["experiment-design"]["draft"]:
            if operation["path"] == "/protocol/factors":
                operation["path"] = "/protocol/conditions"
                operation["value"] = [{"id": "early"}, {"id": "late"}]
        return data
    _name_unproduced_input(data)
    _declare_unproduced_artifact(data)
    return data


def test_a_missing_wiring_is_refused_at_the_final_approval(tmp_path: Path) -> None:
    before = FIXTURE.read_text()
    fixture = _mutate_variant(yaml.safe_load(before), "factor-unread")
    intended_code = "FACTOR_UNREAD"
    specification_id = fixture["specification_id"]
    service = _service(tmp_path)
    provider = HeatwaveProvider(fixture)
    service._elicitation_provider = (  # type: ignore[method-assign]
        lambda _profile_id, **_kwargs: provider
    )
    try:
        session, _attempts, preview = _drive(service, fixture, stop_stage="experiment-design")
        assert preview is not None
        codes = [str(issue["code"]) for issue in preview["validation"]["compile_errors"]]
        assert intended_code in codes, codes
        with pytest.raises(ValueError) as refused:
            service.approve_elicitation_stage(session["session_id"], approved_by="researcher")
        assert str(refused.value).startswith("SPECIFICATION_INVALID"), str(refused.value)
        after = service.get_elicitation(session["session_id"])
        assert after["status"] != "completed"
        assert after["stages"]["experiment-design"]["status"] != "approved"
        with pytest.raises(ValueError, match="SPECIFICATION_NOT_APPROVED"):
            service.compile_study(
                None, f"builds/{specification_id}", specification_id=specification_id
            )
    finally:
        service.close()
    # The variants are in-memory copies; the checked-in fixture is untouched.
    assert FIXTURE.read_text() == before


def test_bare_conditions_nothing_reads_are_refused_at_the_final_approval(
    tmp_path: Path,
) -> None:
    """Issue #173, criterion 8: finding J's redraft is refused at the preview and approval.

    The experiment-design draft drops ``warning-timing`` and declares the bare
    conditions ``early`` and ``late``, and the domain draft carries no read of
    the factor. Nothing the study reads tells the two cells apart.
    """
    before = FIXTURE.read_text()
    fixture = _mutate_variant(yaml.safe_load(before), "bare-conditions")
    experiment = fixture["stages"]["experiment-design"]["draft"]
    assert not [op for op in experiment if op["path"] == "/protocol/factors"]
    assert not re.search(r"\bcondition\b", json.dumps(fixture["stages"]["domain"]["draft"]))
    specification_id = fixture["specification_id"]
    service = _service(tmp_path)
    provider = HeatwaveProvider(fixture)
    service._elicitation_provider = (  # type: ignore[method-assign]
        lambda _profile_id, **_kwargs: provider
    )
    try:
        session, _attempts, preview = _drive(service, fixture, stop_stage="experiment-design")
        assert preview is not None
        codes = [str(issue["code"]) for issue in preview["validation"]["compile_errors"]]
        assert "CONDITIONS_INDISTINGUISHABLE" in codes, codes
        with pytest.raises(ValueError) as refused:
            service.approve_elicitation_stage(session["session_id"], approved_by="researcher")
        assert str(refused.value).startswith("SPECIFICATION_INVALID"), str(refused.value)
        after = service.get_elicitation(session["session_id"])
        assert after["status"] != "completed"
        assert after["stages"]["experiment-design"]["status"] != "approved"
        with pytest.raises(ValueError, match="SPECIFICATION_NOT_APPROVED"):
            service.compile_study(
                None, f"builds/{specification_id}", specification_id=specification_id
            )
    finally:
        service.close()
    assert FIXTURE.read_text() == before


def test_an_unproduced_input_is_refused_at_the_domain_approval(tmp_path: Path) -> None:
    """Criterion 9's unproduced-input variant, refused at the domain approval.

    The researcher settled on 2026-12-01 that this refusal is the variant's
    evidence: the input names a declared artifact no process produces, and the
    service refuses the domain approval through the session calls. The
    final-stage form cannot be reached, because the openness layer is checked at
    the domain approval and the input producer error is refused there first.
    """
    before = FIXTURE.read_text()
    fixture = _mutate_variant(yaml.safe_load(before), "input-artifact-unproduced")
    service = _service(tmp_path)
    provider = HeatwaveProvider(fixture)
    service._elicitation_provider = (  # type: ignore[method-assign]
        lambda _profile_id, **_kwargs: provider
    )
    specification_id = fixture["specification_id"]
    try:
        session, _attempts, preview = _drive(service, fixture, stop_stage="domain")
        assert preview is not None
        errors = [str(issue["code"]) for issue in preview["validation"]["errors"]]
        compile_errors = [str(issue["code"]) for issue in preview["validation"]["compile_errors"]]
        assert "INPUT_ARTIFACT_UNPRODUCED" in errors, errors
        assert "INPUT_ARTIFACT_UNPRODUCED" in compile_errors, compile_errors
        with pytest.raises(ValueError) as refused:
            service.approve_elicitation_stage(session["session_id"], approved_by="researcher")
        assert str(refused.value).startswith("SPECIFICATION_INVALID"), str(refused.value)
        after = service.get_elicitation(session["session_id"])
        assert after["status"] != "completed"
        assert after["stages"]["domain"]["status"] != "approved"
        assert after["stages"]["experiment-design"]["status"] != "approved"
        with pytest.raises(ValueError, match="SPECIFICATION_NOT_APPROVED"):
            service.compile_study(
                None, f"builds/{specification_id}", specification_id=specification_id
            )
    finally:
        service.close()
    assert FIXTURE.read_text() == before
