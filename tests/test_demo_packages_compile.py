"""Every study package under demos/ compiles under the compiler on this commit.

A study package is found by its contents, not its name: any directory under
``demos/``, at any depth, that holds a ``protocol.yaml``. ``demos/pilot-base/``
holds none; it is a base of inputs for the builders, not a package. Each
package is compiled with ``StudyCompiler`` into a temporary directory, never
into ``demos/``, and a failure names the package and its first error.

The remaining tests read the committed packages for the migrations the
compiler requires: no ``replications`` in a protocol, no ``rounds`` on a theory
delay, the 2020-12 JSON Schema dialect, and the large-chain brief outputs
declared on the deterministic processes that produce them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demos"

# demos/ is private: tracked on dev, absent from a clean clone of main. Where
# it is absent there is nothing to compile, so this skips, as the builder
# reproduction and paid-demo guard tests do.
pytestmark = pytest.mark.skipif(
    not (DEMOS / "build_full_chain.py").is_file(),
    reason="demos/build_full_chain.py is private and absent from this checkout",
)

REQUIRED_PACKAGES = ("full-chain-package", "large-chain-package", "mode-b-package")
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"


def _discover_packages() -> list[Path]:
    """Every directory under demos/, at any depth, that holds a protocol.yaml."""
    if not DEMOS.is_dir():
        return []
    return sorted(
        protocol.parent for protocol in DEMOS.rglob("protocol.yaml") if protocol.is_file()
    )


def _name(package: Path) -> str:
    return package.relative_to(DEMOS).as_posix()


PACKAGES = _discover_packages()


def _load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_discovery_finds_the_three_demo_packages() -> None:
    found = {_name(package) for package in PACKAGES}
    assert found, "discovery found no study package under demos/"
    missing = [name for name in REQUIRED_PACKAGES if name not in found]
    assert not missing, f"discovery missed {missing}; it found {sorted(found)}"
    assert "pilot-base" not in found, "demos/pilot-base is a base of inputs, not a package"


@pytest.mark.parametrize("package", PACKAGES, ids=_name)
def test_package_compiles_without_error(package: Path, tmp_path: Path) -> None:
    from genesis.compiler import StudyCompiler, ValidationIssue

    output = tmp_path / "build"
    try:
        build = StudyCompiler(package).compile(output)
    except ValidationIssue as issue:
        first = issue.issues[0] if issue.issues else None
        detail = f"{first.code} at {first.path}: {first.message}" if first else str(issue)
        pytest.fail(f"demos/{_name(package)} does not compile; first error: {detail}")
    except ValueError as error:
        first_line = str(error).splitlines()[0] if str(error) else repr(error)
        pytest.fail(f"demos/{_name(package)} does not compile; first error: {first_line}")

    assert build.path.resolve().is_relative_to(tmp_path.resolve())
    report_path = build.path / "validation_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        errors = report.get("errors") or []
        assert not errors, f"demos/{_name(package)} compiled with errors; first error: {errors[0]}"
        assert report.get("valid") is True, f"demos/{_name(package)} compiled as not valid"


def test_large_chain_brief_processes_declare_their_outputs() -> None:
    openness = _load_yaml(DEMOS / "large-chain-package" / "openness.yaml")
    processes = {str(process.get("id")): process for process in openness.get("processes", [])}
    expected = {"brief-strategy": "strategy-brief", "materialize-context": "user-brief"}
    for process_id, artifact_type in expected.items():
        assert process_id in processes, f"large-chain openness.yaml has no process {process_id}"
        outputs = processes[process_id].get("outputs") or []
        matching = [
            output
            for output in outputs
            if isinstance(output, dict) and output.get("artifact_type") == artifact_type
        ]
        assert matching, (
            f"{process_id} declares no output of artifact_type {artifact_type}; "
            f"its outputs are {outputs}"
        )
        assert any(output.get("schema_ref") == artifact_type for output in matching), (
            f"{process_id}'s {artifact_type} output does not carry schema_ref {artifact_type}: "
            f"{matching}"
        )


def test_no_package_protocol_has_replications() -> None:
    assert PACKAGES, "discovery found no study package under demos/"
    offending = [
        f"demos/{_name(package)}/protocol.yaml"
        for package in PACKAGES
        if "replications" in (_load_yaml(package / "protocol.yaml") or {})
    ]
    assert not offending, f"protocol.yaml still declares replications: {offending}"


def test_no_package_theory_delay_has_rounds() -> None:
    assert PACKAGES, "discovery found no study package under demos/"
    offending: list[str] = []
    for package in PACKAGES:
        theory_path = package / "theory.yaml"
        if not theory_path.is_file():
            continue
        theory = _load_yaml(theory_path) or {}
        for index, delay in enumerate(theory.get("delays") or []):
            if isinstance(delay, dict) and "rounds" in delay:
                offending.append(f"demos/{_name(package)}/theory.yaml /delays/{index}")
    assert not offending, f"theory delays still carry rounds: {offending}"


def test_every_package_schema_uses_the_2020_12_dialect() -> None:
    assert PACKAGES, "discovery found no study package under demos/"
    checked = 0
    offending: list[str] = []
    for package in PACKAGES:
        for schema_path in sorted((package / "schemas").glob("*.json")):
            checked += 1
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            dialect = schema.get("$schema") if isinstance(schema, dict) else None
            if dialect != SCHEMA_DIALECT:
                offending.append(f"demos/{_name(package)}/schemas/{schema_path.name}: {dialect}")
    assert checked, "no schema found under any discovered package"
    assert not offending, f"schemas not in the 2020-12 dialect: {offending}"
