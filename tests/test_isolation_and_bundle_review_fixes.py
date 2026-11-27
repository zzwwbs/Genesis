"""Measurement isolation, information timing and bundle verification close their gaps.

From the 2026-11-06 review:

- A ``when``-gated use of a measurement is withheld from a consumer's inputs
  only. Its exchanges -- what the measurement was given and answered -- are
  never withheld, yet reading them under ``when`` was accepted, so the
  measurement reached the very condition the gate excludes.
- An actor selector's ``per.source`` decides who acts, but was not counted as
  a read, so a fan-out steered by a measurement's state went unreported.
- Batch-dependency analysis counted only ``outputs``, not the other channels a
  process produces through, so an undeclared timing decision could pass.
- A directory symlink inside a bundle was neither listed nor refused, and import
  reads the bundle in place, so files from outside it loaded unverified; and a
  manifest that is not an object crashed instead of being refused.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from genesis.evidence import verify_bundle_manifest
from genesis.information_timing import batch_dependencies
from genesis.measurement import measurement_diagnostics
from tests.test_engine_gaps import DETECT, _settle

WHEN = {"path": "condition.factors.governance", "op": "eq", "value": "hidden"}


def test_a_conditional_use_may_not_gate_an_exchange_read() -> None:
    use = {"source": "detect", "rationale": "r", "when": WHEN}
    errors, _ = measurement_diagnostics(
        [DETECT, _settle(inputs=[], measurement_use=[use])],
        {"detector": {}, "settle": {"allow": ["exchanges.detect"]}},
    )
    assert [error["code"] for error in errors] == ["MEASUREMENT_USE_INVALID"]
    assert "exchanges.detect" in errors[0]["message"]
    # Without the gate, a declared use of the exchanges is admitted.
    ungated = {"source": "detect", "rationale": "r"}
    errors, _ = measurement_diagnostics(
        [DETECT, _settle(inputs=[], measurement_use=[ungated])],
        {"detector": {}, "settle": {"allow": ["exchanges.detect"]}},
    )
    assert errors == []


def test_a_fan_out_steered_by_measurement_state_is_a_read() -> None:
    steered = _settle(
        inputs=[],
        actors={"source": "agents", "fan_out": True, "per": {"source": "scores.${actor}"}},
    )
    errors, _ = measurement_diagnostics([DETECT, steered], {"detector": {}, "settle": {}})
    assert [error["code"] for error in errors] == ["MEASUREMENT_LEAK"]
    assert "state 'scores'" in errors[0]["message"]


def test_a_batch_reading_its_own_fallback_output_needs_declared_timing() -> None:
    process: dict[str, Any] = {
        "id": "draft",
        "actors": ["a", "b"],
        "executor": {"mode": "generative", "model_profile": "mp"},
        "context_policy": "p",
        "inputs": ["draft-note"],
        "retry_policy": {"fallback_outputs": {"draft-note": {}}},
    }
    reasons = batch_dependencies(process, {})
    assert any("draft-note" in reason for reason in reasons)


def _bundle(root: Path, files: dict[str, bytes]) -> Path:
    import hashlib

    root.mkdir(parents=True)
    members = []
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        members.append(
            {"path": name, "digest": hashlib.sha256(data).hexdigest(), "size": len(data)}
        )
    from genesis.evidence import BUNDLE_VERSION

    manifest = {"bundle_version": BUNDLE_VERSION, "members": members}
    (root / "bundle_manifest.json").write_text(json.dumps(manifest))
    return root


def test_a_directory_symlink_inside_a_bundle_is_refused(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle", {"a.txt": b"a"})
    assert verify_bundle_manifest(bundle)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "dictionary.json").write_text("{}")
    os.symlink(outside, bundle / "datasets")
    with pytest.raises(ValueError, match="^IMPORT_BUNDLE"):
        verify_bundle_manifest(bundle)


@pytest.mark.parametrize("manifest", [[1], {"bundle_version": None, "members": {"a": {}}}, "x"])
def test_a_malformed_manifest_is_refused_not_crashed_on(tmp_path: Path, manifest: Any) -> None:
    bundle = _bundle(tmp_path / "bundle", {"a.txt": b"a"})
    from genesis.evidence import BUNDLE_VERSION

    if isinstance(manifest, dict):
        manifest = {**manifest, "bundle_version": BUNDLE_VERSION}
    (bundle / "bundle_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="^IMPORT_BUNDLE"):
        verify_bundle_manifest(bundle)
