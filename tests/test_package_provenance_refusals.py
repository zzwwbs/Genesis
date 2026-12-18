"""A refused session start leaves no specification and no provenance record.

The specification's ``provenance`` record says that a session created it, so it
must not survive a start the elicitation engine refuses: the specification that
start created is rolled back with the record (Issue #309, implementation review
round 1). These are Developer regression tests; the Test Author's file is
``tests/test_package_provenance_record.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from genesis.errors import NotFoundError
from genesis.service import GenesisService


@pytest.fixture
def service(tmp_path: Path) -> Iterator[GenesisService]:
    svc = GenesisService(tmp_path / "workspace")
    svc.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    try:
        yield svc
    finally:
        svc.close()


def _start(service: GenesisService, specification_id: str, **extra: Any) -> dict[str, Any]:
    return service.start_elicitation(
        {
            "specification_id": specification_id,
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
            **extra,
        }
    )


def _spec_dir(service: GenesisService, specification_id: str) -> Path:
    return service.workspace / ".genesis" / "specifications" / specification_id


def _provenance(service: GenesisService, specification_id: str) -> Any:
    path = _spec_dir(service, specification_id) / "metadata.json"
    return json.loads(path.read_text()).get("provenance") if path.is_file() else None


def test_a_session_conflict_does_not_leave_the_specification_or_a_record(
    service: GenesisService,
) -> None:
    _start(service, "spec-a", session_id="s-a")

    with pytest.raises(ValueError, match="ELICITATION_SESSION_CONFLICT"):
        _start(service, "spec-b", session_id="s-a")

    assert not _spec_dir(service, "spec-b").exists()
    assert _provenance(service, "spec-b") is None
    started = _start(service, "spec-b")
    assert _provenance(service, "spec-b") == {
        "origin": "elicitation",
        "sessions": [started["session_id"]],
    }


def test_an_unknown_workflow_does_not_leave_the_specification_or_a_record(
    service: GenesisService,
) -> None:
    with pytest.raises(NotFoundError, match="WORKFLOW_INVALID"):
        _start(service, "spec-c", workflow_id="no-such-workflow")

    assert not _spec_dir(service, "spec-c").exists()
    assert _provenance(service, "spec-c") is None
    started = _start(service, "spec-c")
    assert _provenance(service, "spec-c") == {
        "origin": "elicitation",
        "sessions": [started["session_id"]],
    }
