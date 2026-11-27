"""The service refuses malformed configuration by name, and lists what is on disk.

These paths ran in no test: every refusal of an invalid model profile, the
answer-pool provider's checks on its pool file, and listing builds in a
workspace whose registry has none recorded. A refusal that silently stopped
firing would have let a bad profile or pool reach a run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService

OPENAI = {
    "id": "m",
    "provider": "openai-compatible",
    "base_url": "https://example.test/v1",
    "model": "gpt",
    "api_key_env": "GENESIS_KEY",
}
POOL = {"id": "p", "provider": "answer-pool", "model": "m", "pool": "pool.json"}


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({**OPENAI, "id": "Bad Id"}, "INVALID_ID"),
        ({**OPENAI, "provider": "other"}, "MODEL_PROVIDER"),
        ({**OPENAI, "base_url": "ftp://example.test"}, "MODEL_URL"),
        ({**OPENAI, "model": " "}, "MODEL_NAME"),
        ({**OPENAI, "api_key_env": "lower_case"}, "MODEL_CREDENTIAL"),
        ({**OPENAI, "api_key": " "}, "MODEL_CREDENTIAL"),
        ({**OPENAI, "parameters": []}, "MODEL_PARAMETERS"),
        ({**POOL, "pool": ""}, "ANSWER_POOL"),
        ({**POOL, "model": ""}, "MODEL_NAME"),
        ({**POOL, "echo": {"field": 3}}, "ANSWER_POOL"),
        ({**POOL, "echo": {"field": "("}}, "ANSWER_POOL"),
        ({**POOL, "echo": {"field": "no-group"}}, "ANSWER_POOL"),
        ({**POOL, "seed": True}, "ANSWER_POOL"),
        ({**POOL, "parameters": "x"}, "MODEL_PARAMETERS"),
    ],
)
def test_an_invalid_model_profile_is_refused_by_name(payload: dict[str, Any], code: str) -> None:
    with pytest.raises(ValueError, match=f"^{code}"):
        GenesisService._validate_model_profile(payload)


def test_a_valid_profile_of_each_kind_is_accepted() -> None:
    assert GenesisService._validate_model_profile(OPENAI)["provider"] == "openai-compatible"
    pooled = GenesisService._validate_model_profile({**POOL, "echo": {"id": r"id=(\w+)"}})
    assert pooled["provider"] == "answer-pool" and pooled["echo"] == {"id": r"id=(\w+)"}


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "pool file not found"),
        ("{not json", "not valid JSON"),
        ("{}", "non-empty object"),
        ("[1]", "non-empty object"),
    ],
)
def test_a_broken_answer_pool_is_refused(tmp_path: Path, content: str | None, message: str) -> None:
    service = GenesisService(tmp_path)
    try:
        if content is not None:
            (tmp_path / "pool.json").write_text(content)
        with pytest.raises(ValueError, match=message):
            service._answer_pool_provider({"pool": "pool.json"})
        with pytest.raises(ValueError, match="requires a 'pool' path"):
            service._answer_pool_provider({})
    finally:
        service.close()


def test_builds_are_listed_from_disk_when_none_are_recorded(tmp_path: Path) -> None:
    service = GenesisService(tmp_path)
    try:
        builds = tmp_path / "builds"
        (builds / "good").mkdir(parents=True)
        (builds / "good" / "build_manifest.json").write_text(
            json.dumps({"build_hash": "h", "study_id": "s", "compiler_version": "1"})
        )
        (builds / "broken").mkdir()
        (builds / "broken" / "build_manifest.json").write_text("{not json")
        (builds / "empty").mkdir()
        (builds / "stray.txt").write_text("x")
        assert service.list_builds() == [
            {
                "build_hash": "h",
                "study_id": "s",
                "compiler_version": "1",
                "path": str(builds / "good"),
            }
        ]
    finally:
        service.close()


def _legacy_bundle(root: Path, **overrides: bytes) -> Path:
    """A bundle in the legacy form: its members listed in integrity.json."""
    import hashlib

    root.mkdir()
    files = {
        "run_manifest.json": b'{"run_id": "x"}',
        "events.json": b"[]",
        "artifacts.json": b"[]",
        **overrides,
    }
    for name, data in files.items():
        (root / name).write_bytes(data)
    (root / "integrity.json").write_text(
        json.dumps({name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    )
    return root


def test_a_legacy_bundle_with_a_linked_directory_is_refused(tmp_path: Path) -> None:
    import os

    service = GenesisService(tmp_path)
    try:
        bundle = _legacy_bundle(tmp_path / "bundle")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "dictionary.json").write_text("{}")
        os.symlink(outside, bundle / "datasets")
        with pytest.raises(ValueError, match="^IMPORT_"):
            service.import_run("bundle", run_id="imported")
        with pytest.raises(KeyError):
            service.get_run("imported")
    finally:
        service.close()


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        ("not-json", "IMPORT_INTEGRITY"),
        ("not-object", "IMPORT_INTEGRITY"),
        ("unsafe-path", "IMPORT_INTEGRITY"),
        ("missing-member", "IMPORT_INTEGRITY"),
        ("wrong-digest", "IMPORT_INTEGRITY"),
        ("unlisted-file", "IMPORT_INTEGRITY"),
        ("manifest-not-object", "IMPORT_RUN"),
    ],
)
def test_a_damaged_legacy_bundle_is_refused(tmp_path: Path, damage: str, code: str) -> None:
    service = GenesisService(tmp_path)
    try:
        bundle = _legacy_bundle(
            tmp_path / "bundle",
            **({"run_manifest.json": b"[1]"} if damage == "manifest-not-object" else {}),
        )
        integrity = bundle / "integrity.json"
        listed = json.loads(integrity.read_text())
        if damage == "not-json":
            integrity.write_text("{not json")
        elif damage == "not-object":
            integrity.write_text("[1]")
        elif damage == "unsafe-path":
            integrity.write_text(json.dumps({**listed, "../escape": "0"}))
        elif damage == "missing-member":
            integrity.write_text(json.dumps({**listed, "gone.json": "0"}))
        elif damage == "wrong-digest":
            integrity.write_text(json.dumps({**listed, "events.json": "0" * 64}))
        elif damage == "unlisted-file":
            (bundle / "extra.json").write_text("{}")
        with pytest.raises(ValueError, match=f"^{code}"):
            service.import_run("bundle", run_id="imported")
    finally:
        service.close()
