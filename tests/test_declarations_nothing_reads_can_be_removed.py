"""A stored specification must be able to shed the declarations the compiler refuses.

A save keeps ``phases``, a theory delay's ``rounds`` and an unread ``matching``
key, so that an edit cannot erase what the researcher wrote. That left no way to
remove them but editing the stored YAML by hand, behind the version record. The
three clickbait-2x2 packages (v5-full, v5-smoke, v6) are stuck there: what those
keys describe is implemented by a trigger, a ``when`` clause and the population
file, so removing them changes no behaviour, and nothing could remove them.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.compiler import StudyCompiler, ValidationIssue
from genesis.service import GenesisService
from tests.test_dataset_export import STUDY

PHASES = [{"id": "pre", "start": 1, "end": 2}]
REFUSED = {"PROTOCOL_KEY_UNREAD", "MATCHING_KEY_UNKNOWN", "THEORY_DELAY_ROUNDS_UNREAD"}


def _old(service: GenesisService) -> Path:
    """An imported specification that declares all three kinds of unread key."""
    service.create_specification(STUDY)
    source = service.workspace / "source"
    source.mkdir()
    for member in service._specification_dir("tables").glob("*.yaml"):
        shutil.copy(member, source / member.name)
    protocol = yaml.safe_load((source / "protocol.yaml").read_text())
    protocol.update(
        phases=PHASES,
        model_freezing=True,
        matching={"enabled": False, "shared_initialization": True},
    )
    (source / "protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False))
    theory = yaml.safe_load((source / "theory.yaml").read_text())
    theory["delays"] = [{"process": "tick", "rounds": 3}]
    (source / "theory.yaml").write_text(yaml.safe_dump(theory, sort_keys=False))
    service.import_package(source, "old")
    return service._specification_dir("old")


def _documents(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        yaml.safe_load((directory / "protocol.yaml").read_text()),
        yaml.safe_load((directory / "theory.yaml").read_text()),
    )


def test_the_fixture_is_refused_for_exactly_the_unread_keys(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _old(service)
        with pytest.raises(ValidationIssue) as raised:
            StudyCompiler(directory).compile(tmp_path / "build")
        assert {issue.code for issue in raised.value.issues} == REFUSED
    finally:
        service.close()


def test_removing_them_saves_a_draft_that_compiles_and_says_what_went(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _old(service)
        before = service.get_specification("old")
        result = service.drop_unread_declarations("old", before["version"])
        assert (result["version"], result["status"]) == (before["version"] + 1, "draft")
        removed = result["removed"]
        assert all(item["path"].startswith(("/protocol", "/theory")) for item in removed)
        assert sorted(repr(item["value"]) for item in removed) == sorted(
            repr(value) for value in (PHASES, True, 3)
        )
        protocol, theory = _documents(directory)
        assert not {"phases", "model_freezing"} & set(protocol)
        assert protocol["matching"] == {"enabled": False}
        # The delay stays; only the key nothing reads goes.
        assert [delay.get("process") for delay in theory["delays"]] == ["tick"]
        assert all("rounds" not in delay for delay in theory["delays"])
        StudyCompiler(directory).compile(tmp_path / "build")
    finally:
        service.close()


def test_a_later_edit_does_not_bring_them_back(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _old(service)
        dropped = service.drop_unread_declarations(
            "old", service.get_specification("old")["version"]
        )
        service.update_specification("old", {"title": "Renamed"}, dropped["version"])
        protocol, theory = _documents(directory)
        assert "phases" not in protocol and "shared_initialization" not in protocol["matching"]
        assert all("rounds" not in delay for delay in theory["delays"])
    finally:
        service.close()


def test_a_specification_with_nothing_to_remove_is_left_as_it_is(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        draft = service.create_specification(STUDY)
        result = service.drop_unread_declarations("tables", draft["version"])
        assert result["removed"] == []
        assert service.get_specification("tables")["version"] == draft["version"]
    finally:
        service.close()


def test_it_refuses_a_version_that_is_not_the_current_one(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        directory = _old(service)
        stale = service.get_specification("old")["version"] + 5
        with pytest.raises(ValueError, match="EXPECTED_VERSION"):
            service.drop_unread_declarations("old", stale)
        assert _documents(directory)[0]["phases"] == PHASES
    finally:
        service.close()


def test_delay_rounds_held_in_the_saved_form_go_too(tmp_path: Path) -> None:
    """The three real packages keep their theory block, delays included, in the form.

    The save rewrote ``theory.yaml`` from it, so the ``rounds`` just removed came back.
    """
    service = GenesisService(tmp_path)
    try:
        directory = _old(service)
        metadata = json.loads((directory / "metadata.json").read_text())
        theory = dict(metadata["form"].get("theory") or {})
        metadata["form"]["theory"] = {**theory, "delays": [{"process": "tick", "rounds": 3}]}
        (directory / "metadata.json").write_text(json.dumps(metadata))
        service.drop_unread_declarations("old", service.get_specification("old")["version"])
        assert all("rounds" not in delay for delay in _documents(directory)[1]["delays"])
        StudyCompiler(directory).compile(tmp_path / "build")
    finally:
        service.close()
