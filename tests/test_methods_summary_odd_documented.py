"""The architecture document describes the methods summary, and compiling a package
still gives the build hash it gave before the summary existed (Issue #381).

Slice `methods-summary-odd-documented`, the last part of `methods-summary-odd`.
Section 3 of ``docs/GENESIS_Architecture.md`` describes ``methods_summary.py``
outside its generated module table, and section 5.6 describes ``methods.json``,
the ODD summary and the package's provenance label. Both sections are pinned by
terms rather than whole sentences, so the prose may be reworded without changing
a test.

The hashes below are the build hashes at ae64589, the ``dev`` head before #376
added the methods summary; the summary reads a run and its build and never
touches the compiler, so compiling each package at the head gives the same
value. The compiler reads copies under ``tmp_path``, never the packages in
place; no test opens a network connection or calls a provider.

``docs/`` and ``demos/`` are private and absent from the published checkout, so
the document tests and the demo cases skip there.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from genesis.compiler import StudyCompiler

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "GENESIS_Architecture.md"

# The build hashes at ae64589, the dev head before #376 added the summary.
BUILD_HASHES = {
    "tests/golden_studies/clickbait_mini": (
        "d07c8e1f07d11f96b1c96325bbb799333ac7c977d68247869a79f98dff81c2fe"
    ),
    "tests/golden_studies/community_formation": (
        "da57752b487a4af7641119fb3b1cde3f03e4403de1c2a6f101999cd6447d12af"
    ),
    "tests/golden_studies/platform_governance": (
        "9983617e10a3a5e77a52b91a33073d27f9bd7eca5e65a0c65898fbf71762612c"
    ),
    "demos/full-chain-package": (
        "afe534719794f209e200fd64be7f5639feeab67716671e4eec34fecfa1631257"
    ),
    "demos/large-chain-package": (
        "cea8dcae0e5b1f0d47e1134ff5d498987b866321d81a4f56a2e0fd708aed1a2a"
    ),
    "demos/mode-b-package": ("4c816e51ce9595fd02eb11a835a90242aaa4e2433b528b853c748fb5eea8379a"),
}

SECTION_3_TERMS = ("methods_summary", "odd_summary", "submodels", "_methods_report")

SECTION_5_6_TERMS = (
    "methods.json",
    "odd",
    "package_provenance",
    "approved_stages",
    "ODD",
    "overview",
    "design_concepts",
    "details",
    "Purpose",
    "Entities, state variables, and scales",
    "Process overview and scheduling",
    "Design concepts",
    "Initialization",
    "Input data",
    "Submodels",
    "core executor",
    "declared package code",
    "opaque code",
    "outside code",
    "supplied by the caller",
    "extension",
    "unknown",
    "imported_without_elicitation_record",
)


def _between(text: str, start: str, end: str) -> str:
    """The text after ``start`` and before ``end``."""
    return text.split(start, 1)[1].split(end, 1)[0]


@pytest.mark.skipif(
    not DOC.is_file(),
    reason="docs/GENESIS_Architecture.md is private and absent from this checkout",
)
def test_section_3_documents_the_methods_summary_module() -> None:
    """The module table alone is not documentation: section 3 says what it does."""
    section = _between(DOC.read_text(encoding="utf-8"), "## 3.", "## 4.")
    outside_table = (
        section.split("<!-- GEN:module-table -->", 1)[0]
        + section.split("<!-- /GEN:module-table -->", 1)[1]
    )
    missing = [term for term in SECTION_3_TERMS if term not in outside_table]
    assert not missing, f"section 3 outside the module table is missing: {', '.join(missing)}"


@pytest.mark.skipif(
    not DOC.is_file(),
    reason="docs/GENESIS_Architecture.md is private and absent from this checkout",
)
def test_section_5_6_documents_the_methods_summary_and_its_keys() -> None:
    """The export must be readable from the document, term by term."""
    section = _between(DOC.read_text(encoding="utf-8"), "### 5.6", "### 5.7")
    missing = [term for term in SECTION_5_6_TERMS if term not in section]
    assert not missing, f"section 5.6 is missing: {', '.join(missing)}"


@pytest.mark.parametrize("relative", list(BUILD_HASHES))
def test_a_package_keeps_the_build_hash_it_had_before_the_methods_summary(
    tmp_path: Path, relative: str
) -> None:
    """A summary change that moved a build hash would fail here, named for the rule."""
    source = ROOT / relative
    if relative.startswith("demos/") and not source.is_dir():
        pytest.skip(f"{relative} is private and absent from this checkout")
    assert source.is_dir(), f"{source} is not present in this checkout"
    copy_of = tmp_path / source.name
    shutil.copytree(source, copy_of)
    build = StudyCompiler(copy_of).compile(tmp_path / "build")
    assert build.build_hash == BUILD_HASHES[relative]
