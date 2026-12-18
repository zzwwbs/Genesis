"""The design note records its approval and the researcher's amendments (Issue #383).

Slice ``readme-and-note-updated``, the first of three parts of the planned slice
in milestone ``one-package-one-record``. The note
``docs/plans/2026-12-10-one-package-one-record-design.md`` records that zzwwbs
approved it in chat on 2026-12-10 (decision d115), with three amendments and
three wording corrections, and decision d118's module-name clarification. T5,
T6 and T9 carry the changes, the Known gaps section keeps six entries, and the
``Declaration before code`` Objectives bullet in README put the opaque-label
clause in the future tense until #392 turned it to the present tense under d143.
No file under ``src/`` changes, so no build hash, recorded run or golden byte
moves.

``docs/`` is private and absent from the published checkout, so the note tests
skip there; the README test still runs. No provider is called.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTE = Path("docs") / "plans" / "2026-12-10-one-package-one-record-design.md"
METHODS_SUMMARY = ROOT / "src" / "genesis" / "methods_summary.py"
SERVICE = ROOT / "src" / "genesis" / "service.py"
NUMBER_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _docs() -> Path:
    pages = ROOT / "docs"
    if not pages.is_dir():
        pytest.skip("docs/ is not in this checkout")
    return pages


def _note() -> str:
    return (_docs() / NOTE.relative_to("docs")).read_text(encoding="utf-8")


def _section(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin + len(start))]


def _header() -> str:
    return _note().split("\n## ", 1)[0]


def _t5() -> str:
    return _section(_note(), "## T5.", "## T6.")


def _t6() -> str:
    return _section(_note(), "## T6.", "## T7.")


def _t9() -> str:
    return _section(_note(), "## T9.", "## T10.")


def _gaps() -> str:
    return _section(_note(), "## Known gaps", "## README Objectives")


def _block(text: str, label: str) -> str:
    start = text.index(f"- {label}")
    end = text.find("\n- ", start + len(label))
    return text[start:] if end == -1 else text[start:end]


def _paragraphs(text: str) -> list[str]:
    return [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]


def test_the_header_records_the_approval_and_the_two_decisions() -> None:
    header = _header()

    assert "For the researcher's approval" not in header
    assert "zzwwbs" in header
    assert "chat" in header
    assert "2026-12-10" in header
    assert "three amendments" in header
    assert "three wording corrections" in header
    assert "d115" in header
    assert "d118" in header


def test_t6_reports_an_unsupplied_full_replay_as_not_comparable() -> None:
    stating = [
        paragraph
        for paragraph in _paragraphs(_t6())
        if "replay_unsupplied_processes" in paragraph
        and "not comparable" in paragraph
        and "d115" in paragraph
        and "d110" in paragraph
        and re.search(r"\bnames?\b|\bnaming\b", paragraph, re.IGNORECASE)
        and re.search(
            r"\bnot\s+(?:be\s+)?marked\s+failed\b|\bdoes\s+not\s+(?:mark|fail)\b",
            paragraph,
            re.IGNORECASE,
        )
    ]

    assert stating, "T6 does not report an unsupplied full replay as not comparable under d115/d110"


def test_t6_surveys_demo_and_golden_replays_before_failure() -> None:
    stating = [
        paragraph
        for paragraph in _paragraphs(_t6())
        if "demo" in paragraph
        and "golden" in paragraph
        and "researcher" in paragraph
        and "d115" in paragraph
        and "mismatch" in paragraph
        and "fail" in paragraph
        and re.search(r"\bbefore\b", paragraph, re.IGNORECASE)
    ]

    assert stating, "T6 does not put the demo/golden survey and researcher before mismatch failure"


def test_t6_settled_paragraph_credits_d113_for_the_comparison_rule() -> None:
    settled = next(
        paragraph
        for paragraph in _paragraphs(_t6())
        if "Settled here, not by the researcher" in paragraph
    )

    assert "d113's fourth topic" in settled
    assert re.search(r"d113's fourth topic (?:also )?assigns the comparison rule", settled), settled
    assert "d107 assigns the re-run distinction" in settled
    assert "d107 assigns the re-run distinction and the comparison rule to the note" not in _t6()


def test_t9_names_the_seven_odd_elements_under_their_blocks() -> None:
    t9 = _t9()
    source = METHODS_SUMMARY.read_text(encoding="utf-8")
    elements = re.findall(r'^_[A-Z_]+_ELEMENT = "([^"]+)"', source, flags=re.MULTILINE)
    elements.append("Submodels")

    assert len(elements) == 7, elements
    assert "d115" in t9
    overview = _block(t9, "**Overview**")
    design = _block(t9, "**Design concepts**")
    details = _block(t9, "**Details**")
    for element in elements[:3]:
        assert element in overview, (element, overview)
    assert elements[3] in design, (elements[3], design)
    for element in elements[4:]:
        assert element in details, (element, details)


def test_t5_names_the_closure_digest_module_pattern() -> None:
    t5 = _t5()
    service = SERVICE.read_text(encoding="utf-8")

    assert "genesis_package_<package_closure_digest[:16]>_<module>" in t5
    assert "package_content_hash" not in t5
    assert "d118" in t5
    assert 'f"genesis_package_{digest[:16]}_{module}"' in service


def test_the_known_gaps_section_has_six_entries_and_no_other_count() -> None:
    numbered = re.findall(r"^(\d+)\. ", _gaps(), flags=re.MULTILINE)
    counted = re.findall(
        r"\b(" + "|".join(NUMBER_WORDS) + r")\s+(?:known\s+)?gaps\b",
        _note(),
        flags=re.IGNORECASE,
    )

    assert numbered == [str(number) for number in range(1, 7)], numbered
    assert all(word.lower() == "six" for word in counted), counted


def test_readme_opaque_label_clause_is_in_the_present_tense() -> None:
    """d115's earlier wording correction put the clause in the future tense before
    the opaque label was built; d143 asks delivered features to be stated in the
    present tense, and #392 turns this pin accordingly.
    """
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    bullets = [
        line for line in readme.splitlines() if line.startswith("- **Declaration before code.**")
    ]

    assert len(bullets) == 1, bullets
    bullet = bullets[0]
    assert "undeclared code is accepted only by import and labelled opaque" in bullet, bullet
    assert "undeclared code will be accepted only by import and labelled opaque" not in bullet, (
        bullet
    )
