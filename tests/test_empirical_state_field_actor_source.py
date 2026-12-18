"""A seeded state used as an actor source must have a kebab-case ``state_field``.

``initialization.state_field`` is still a free string, but the researcher chose
to keep ``ACTOR_SOURCE_NOT_STATE_ID`` for the state root a source names: an
empirically seeded state is a declared state, and an actor source's first
segment must match the state-id pattern even when it is that seeded state. A
package that worked before the check (`state_field: creator_pool` with
`actors.source: creator_pool.rows`) now has to use `creator-pool` in both
places. These tests pin the refusal and the renamed package on the source and
`per.source` branches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

CODE = "ACTOR_SOURCE_NOT_STATE_ID"
UNKNOWN = "ACTOR_SOURCE_UNKNOWN"
SOURCE_PATH = "openness.processes.act.actors.source"
PER_PATH = "openness.processes.act.actors.per.source"


def _write_empirical_package(root: Path, actors: dict[str, Any], state_field: str) -> Path:
    """A package whose one process draws its actors from an empirical state."""
    source = root / "pkg"
    (source / "data").mkdir(parents=True, exist_ok=True)
    (source / "data" / "pop.json").write_text("[]")
    base = {"schema_version": "1.0", "study_id": "empirical-actor-source"}
    files: dict[str, Any] = {
        "study": {"title": "empirical actor source"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": [{"id": "creator-pool", "value_type": "object", "initial": {}}],
            "visibility": [{"id": "ctx", "allow": ["creator-pool"]}],
            "initialization": {
                "mode": "empirical",
                "data_source": "data/pop.json",
                "state_field": state_field,
                "origin": "researcher-constructed",
            },
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 2}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {
            "processes": [
                {
                    "id": "act",
                    "actors": {"id_field": "id", "fan_out": True, **actors},
                    "executor": {"mode": "deterministic"},
                    "context_policy": "ctx",
                    "trigger": {"phase": 0, "repeat": True},
                }
            ]
        },
    }
    for name, value in files.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    return source


def _compile_issues(tmp_path: Path, actors: dict[str, Any], state_field: str) -> list[Any]:
    """The compile's error records, or ``[]`` when the package compiles."""
    from genesis.compiler import StudyCompiler, ValidationIssue

    package = _write_empirical_package(tmp_path, actors, state_field)
    try:
        StudyCompiler(package).compile(tmp_path / "build")
    except ValidationIssue as raised:
        return list(raised.issues)
    return []


@pytest.mark.parametrize(
    ("actors", "path"),
    [
        ({"source": "creator_pool.rows"}, SOURCE_PATH),
        (
            {
                "source": "creator-pool.rows",
                "per": {"source": "creator_pool.${actor}", "id_field": "id"},
            },
            PER_PATH,
        ),
    ],
)
def test_an_empirical_state_field_used_as_an_actor_source_must_be_a_state_id(
    tmp_path: Path, actors: dict[str, Any], path: str
) -> None:
    """On the base this package compiled; the seeded state hid the non-kebab root."""
    issues = _compile_issues(tmp_path, actors, "creator_pool")
    [issue] = [item for item in issues if item.code == CODE]
    assert issue.json_pointer == path, [(item.code, item.json_pointer) for item in issues]
    assert "creator_pool" in issue.message, issue.message
    assert "creator-pool" in issue.message, issue.message
    # The first segment is openness's fault, not the domain's: no unknown-state
    # issue at the same path points the researcher at the later stage.
    assert UNKNOWN not in [item.code for item in issues if item.json_pointer == path]


@pytest.mark.parametrize(
    "actors",
    [
        {"source": "creator-pool.rows"},
        {
            "source": "creator-pool.rows",
            "per": {"source": "creator-pool.${actor}", "id_field": "id"},
        },
    ],
)
def test_the_same_package_with_a_kebab_case_state_field_compiles(
    tmp_path: Path, actors: dict[str, Any]
) -> None:
    """The suggestion from the refusal is enough: both places named `creator-pool`."""
    from genesis.compiler import StudyCompiler

    package = _write_empirical_package(tmp_path, actors, "creator-pool")
    build = StudyCompiler(package).compile(tmp_path / "build")
    assert build.build_hash
