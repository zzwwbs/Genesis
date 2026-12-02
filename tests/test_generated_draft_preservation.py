"""Issue #167: a generated draft approval keeps what the package declared.

#117 made ``_form_from_package`` keep a package's own ``domain.initialization``
and ``protocol.time_model`` instead of rebuilding them from the canonical
model, and made the form drop an ``initialization`` key the package never
declared. This pins that preservation for the guided path: an imported package
declares a state's ``initial`` (a mapping holding a nested list), an empty
``initialization`` and a partial ``time_model``, and approving a generated draft
that touches none of them leaves each value as the package declared it.

The test drives the real guided flow (start, answer, draft, preview, approve)
through the service with a scripted provider; it never writes the session or
the specification after the import. No generated operation touches
``/domain/initialization``, ``/domain/states`` or ``/protocol/time_model``;
the experiment-design operation changes another protocol key.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests import test_elicitation_approval as approval

FIXTURE = Path(__file__).parent / "fixtures" / "specification"
SPEC_ID = "generated-draft-preservation"
STAGES = ("study-foundation", "openness", "theory", "domain", "experiment-design")

INITIAL = {"a": 1, "b": [2, 3]}
TIME_MODEL = {"type": "rounds", "end": 10}
PINNED_PATHS = ("/domain/initialization", "/domain/states", "/protocol/time_model")
MISSING = object()


def _package(tmp_path: Path, *, initialization: Any) -> Path:
    """A package declaring the pinned values, inside the workspace it is imported to."""
    workspace = tmp_path / "workspace"
    source = workspace / "imports" / "generated-draft"
    source.parent.mkdir(parents=True)
    shutil.copytree(FIXTURE, source)

    domain = yaml.safe_load((source / "domain.yaml").read_text())
    domain["states"] = [
        {
            "id": "tally",
            "value_type": "object",
            "initial": INITIAL,
            "persistence": "retained",
        }
    ]
    if initialization is MISSING:
        domain.pop("initialization", None)
    else:
        domain["initialization"] = initialization
    (source / "domain.yaml").write_text(yaml.safe_dump(domain, sort_keys=False))

    protocol = yaml.safe_load((source / "protocol.yaml").read_text())
    protocol["time_model"] = TIME_MODEL
    (source / "protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False))
    return source


def _service_for(tmp_path: Path, source: Path) -> GenesisService:
    service = GenesisService(tmp_path / "workspace")
    service.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    imported = service.import_package(source, specification_id=SPEC_ID)
    assert imported["status"] == "draft"
    return service


@pytest.fixture
def pinned_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stock scripted drafts, except experiment design touches termination.

    The stock operation replaces ``/protocol/time_model/end``, one of the values
    this test pins; termination is another protocol key and leaves it alone.
    """
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", approval.StageScriptedProvider)
    monkeypatch.setitem(
        approval.STAGE_PATCHES,
        "experiment-design",
        [
            {
                "op": "replace",
                "path": "/protocol/termination",
                "value": [{"type": "end_time", "at": 10}],
            }
        ],
    )


def _assert_the_scripted_drafts_leave_the_pinned_values_alone() -> None:
    for stage_id, operations in approval.STAGE_PATCHES.items():
        for operation in operations:
            path = str(operation["path"])
            assert not any(path.startswith(pinned) for pinned in PINNED_PATHS), (
                f"the {stage_id} scripted draft touches {path}"
            )


def _accepted(service: GenesisService) -> tuple[dict[str, Any], dict[str, Any]]:
    files = service.get_specification(SPEC_ID)["files"]
    return yaml.safe_load(files["domain.yaml"]), yaml.safe_load(files["protocol.yaml"])


def _assert_untouched(service: GenesisService, *, initialization: Any) -> None:
    domain, protocol = _accepted(service)
    states = {state["id"]: state for state in domain["states"]}
    assert states["tally"]["initial"] == INITIAL
    if initialization is MISSING:
        assert "initialization" not in domain, (
            f"an approval materialised initialization={domain.get('initialization')!r}"
        )
    else:
        assert domain["initialization"] == initialization
    assert protocol["time_model"] == TIME_MODEL
    assert "start" not in protocol["time_model"]
    assert "step" not in protocol["time_model"]


def _approve_every_stage(service: GenesisService, *, initialization: Any) -> str:
    session = service.start_elicitation(
        {
            "specification_id": SPEC_ID,
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    session_id = str(session["session_id"])
    for stage_id in STAGES:
        answered = service.submit_elicitation_message(session_id, "A complete answer.")
        assert answered["stages"][stage_id]["status"] == "draft_ready"
        service.draft_elicitation(session_id)
        previewed = service.preview_elicitation_stage(session_id)
        assert previewed["pending_preview"] is not None
        try:
            approved = service.approve_elicitation_stage(session_id, approved_by="researcher")
        except ValueError as exc:
            pytest.fail(f"the {stage_id} approval was refused: {exc}")
        assert approved["stages"][stage_id]["status"] == "approved"
        _assert_untouched(service, initialization=initialization)
    return session_id


def test_a_generated_approval_keeps_declared_initialization_and_time_model(
    tmp_path: Path, pinned_stages: None
) -> None:
    """Criterion 1: an empty initialization and a partial time model stay as declared."""
    _assert_the_scripted_drafts_leave_the_pinned_values_alone()
    source = _package(tmp_path, initialization={})
    service = _service_for(tmp_path, source)
    try:
        session_id = _approve_every_stage(service, initialization={})
        completed = service.get_elicitation(session_id)
        assert completed["status"] == "completed"
    finally:
        service.close()


def test_a_generated_approval_keeps_an_absent_initialization_absent(
    tmp_path: Path, pinned_stages: None
) -> None:
    """Criterion 2: an initialization key the package never declared does not appear."""
    _assert_the_scripted_drafts_leave_the_pinned_values_alone()
    source = _package(tmp_path, initialization=MISSING)
    service = _service_for(tmp_path, source)
    try:
        session_id = _approve_every_stage(service, initialization=MISSING)
        completed = service.get_elicitation(session_id)
        assert completed["status"] == "completed"
    finally:
        service.close()
