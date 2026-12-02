"""A re-import copies only the members a first import checks and copies (Issue #129).

Round-one review finding: ``_reimport_package`` copied every top-level ``*.yaml``
while the ``IMPORT_LINK`` check covers only the canonical sections and the asset
directories. A stray top-level YAML (regular or a symbolic link to a file outside
the package) therefore entered the specification and its snapshot on a re-import,
although a first import of the same package drops it.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

from genesis.service import GenesisService

SPEC_ID = "reimport-members"

STUDY: dict[str, Any] = {
    "id": SPEC_ID,
    "title": "reimport members",
    "processes": [
        {
            "id": "tick",
            "executor": {},
            "context_policy": "public",
            "state_effects": [{"field": "counter", "op": "set"}],
        }
    ],
    "theory": {"theory_family": "exploratory"},
    "domain": {
        "states": [{"id": "counter", "value_type": "integer", "initial": 0}],
        "artifacts": [{"id": "note", "artifact_type": "text"}],
    },
    "protocol": {"time_model": {"type": "rounds", "end": 3}},
    "outcomes": [
        {
            "id": "note-count",
            "source": "events",
            "filters": [],
            "grouping": [],
            "aggregation": {"type": "count", "field": "phase"},
        }
    ],
    "models": [],
}


def test_reimport_drops_top_level_yaml_a_first_import_drops(tmp_path: Path) -> None:
    service = GenesisService(tmp_path / "workspace")
    try:
        service.create_specification(copy.deepcopy(STUDY))
        spec_dir = service.workspace / ".genesis/specifications" / SPEC_ID
        package = (service.workspace / "edits/pkg").resolve()
        shutil.copytree(spec_dir, package)
        outside = (service.workspace / "outside.txt").resolve()
        outside.write_text("OUTSIDE PACKAGE")
        # A non-section regular file and a non-section link to outside the package.
        (package / "extra.yaml").write_text("stray: true\n")
        (package / "notes.yaml").symlink_to(outside)

        service.import_package(package, specification_id="fresh-id")
        imported = service.import_package(package, specification_id=SPEC_ID, into_existing=True)

        assert imported["version"] == 2
        fresh = service.get_specification("fresh-id")["files"]
        current = service.get_specification(SPEC_ID)["files"]
        assert "extra.yaml" not in fresh
        assert "notes.yaml" not in fresh
        assert current == fresh
        snapshot = service.get_package_snapshot(SPEC_ID, 2)["files"]
        assert "extra.yaml" not in snapshot
        assert "notes.yaml" not in snapshot
    finally:
        service.close()
