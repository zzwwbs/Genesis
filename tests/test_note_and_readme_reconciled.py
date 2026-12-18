"""The design note and README Objectives state what was decided and delivered (Issue #392).

Slice ``note-and-readme-reconciled``, milestone ``one-package-one-record``, under
decisions d124, d128 and d143. The design note states d124 (a full replay of a
source with no committed state, such as an imported source, is not comparable
with ``source_state_missing``) and d128 (the engine-written ``size`` row field
and the dataset dictionary's ``experiment_id`` column entry are left out, while
a declared study field of either name is compared) in T6, narrows Known gap 4 to
the remaining run-time override limitation, and records the later decisions in
its header. README's six Objectives rule bullets state delivered features in the
present tense. Known gap 4 stays **Open**.

No behaviour changes, so no build hash, recorded run or golden byte moves.
``docs/`` is private and absent from the published checkout, so the note tests
skip there; the README tests still run. No provider is called.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTE = Path("docs") / "plans" / "2026-12-10-one-package-one-record-design.md"
README = ROOT / "README.md"
NUMBER_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _docs() -> Path:
    pages = ROOT / "docs"
    if not pages.is_dir():
        pytest.skip("docs/ is not in this checkout")
    return pages


def _note() -> str:
    return (_docs() / NOTE.relative_to("docs")).read_text(encoding="utf-8")


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin + len(start))]


def _header() -> str:
    return _note().split("\n## ", 1)[0]


def _t6() -> str:
    return _section(_note(), "## T6.", "## T7.")


def _gaps() -> str:
    return _section(_note(), "## Known gaps", "## README Objectives")


def _paragraphs(text: str) -> list[str]:
    return [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]


def _sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


def _known_gap(number: int) -> str:
    matches = re.findall(rf"^{number}\. .*$", _gaps(), flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one known gap {number}, found {len(matches)}"
    return str(matches[0])


def _objective_rules() -> list[str]:
    readme = _readme()
    start = readme.index("The rules that make that true are:")
    rules: list[str] = []
    for line in readme[start:].splitlines():
        if line.startswith("- **"):
            rules.append(line)
        elif rules and line.strip():
            break
    return rules


# --- criteria 1 and 2: T6 states d124 and d128 ---------------------------------------


def test_t6_states_d124_for_a_source_without_committed_state() -> None:
    stating = [
        paragraph
        for paragraph in _paragraphs(_t6())
        if "d124" in paragraph
        and "not comparable" in paragraph
        and "source_state_missing" in paragraph
        and "import" in paragraph
    ]
    assert stating, "T6 has no paragraph stating d124 for an imported source"
    paragraph = stating[0].lower()

    assert "no committed state" in paragraph
    assert "neither matched nor marked failed" in paragraph
    assert "events, artifacts, outcomes and dataset tables" in paragraph
    assert "no state rows" in paragraph
    assert "import and export are unchanged" in paragraph
    assert "no state is carried" in paragraph
    assert "none is reconstructed" in paragraph


def test_t6_states_d128_engine_exclusions_and_study_field_exception() -> None:
    stating = [
        paragraph for paragraph in _paragraphs(_t6()) if "d128" in paragraph and "size" in paragraph
    ]
    assert stating, "T6 has no paragraph stating d128's engine field exclusions"
    paragraph = stating[0]
    lowered = paragraph.lower()

    assert "`size` is left out on every row" in paragraph
    assert "never compared, on any row" in paragraph
    assert "dataset dictionary's entry for the column `experiment_id` is left out" in paragraph
    assert "`experiment_id`" in paragraph and "row field already is" in paragraph
    assert (
        "declared study field named `size` or `experiment_id`"
        " that a dataset's declared fields step or an outcome's declared output defines"
        " is study data and is compared, in rows and in the dictionary" in paragraph
    )
    assert "`content_hash` and `outputs` are still compared exactly" in paragraph
    assert "left out" in lowered and "every row" in lowered


# --- criterion 3: no declared-artifact-only restriction on the size exclusion --------


def test_no_sentence_limits_the_size_exclusion_to_declared_artifact_rows() -> None:
    limiting = []
    for sentence in _sentences(_note()):
        lowered = sentence.lower()
        if "size" not in lowered or not re.search(r"declared[- ]artifact", lowered):
            continue
        restricted = re.search(
            r"\b(only|solely|just|limited to|restricted to|excluded on)\b|"
            r"\bdeclared[- ]artifact rows?\b",
            lowered,
        )
        negated = re.search(
            r"\b(not|never|no longer|rather than|instead of|unlike)\b",
            lowered,
        )
        if restricted and not negated:
            limiting.append(sentence)
    assert not limiting, limiting


# --- criterion 4: any count word agrees with the safeguards stated -------------------


def test_t6_count_word_agrees_with_the_safeguards_stated() -> None:
    t6 = _t6()
    paragraphs = _paragraphs(t6)

    def _stating(markers: tuple[str, ...]) -> list[str]:
        return [p for p in paragraphs if all(marker in p for marker in markers)]

    safeguards = [
        _stating(("replay_unsupplied_processes", "not comparable", "d115")),
        _stating(("demo", "golden", "researcher", "d115")),
        _stating(("d124", "source_state_missing")),
        _stating(("d128", "experiment_id")),
    ]
    assert all(safeguards), f"T6 is missing one of the four safeguards: {safeguards}"

    counts = re.findall(
        r"\b(" + "|".join(NUMBER_WORDS) + r")\s+(?:safeguards?|qualifications?)\b",
        t6,
        flags=re.IGNORECASE,
    )
    assert counts, "T6 has no count word introducing its safeguards"
    for word in counts:
        assert NUMBER_WORDS.index(word.lower()) + 1 == len(safeguards), (word, len(safeguards))


# --- criteria 5 and 6: Known gap 4 ---------------------------------------------------


def test_known_gap_4_no_longer_defers_to_this_milestone() -> None:
    gap = _known_gap(4)
    assert "deferred to the package-code work of this milestone" not in gap.lower(), gap
    assert not re.search(r"\bdefer", gap, flags=re.IGNORECASE), gap


def test_known_gap_4_is_open_for_the_remaining_supplied_process_limitation() -> None:
    gap = _known_gap(4)

    assert "**Open**" in gap, gap
    assert "**Closed**" not in gap, gap
    assert "d110" in gap, gap
    assert "`supplied_at_run_time`" in gap, gap
    assert "`replay_unsupplied_processes`" in gap, gap
    assert "package code" in gap.lower(), gap
    assert "declaration" in gap, gap
    assert "delivered in this milestone" in gap, gap
    assert "new studies" in gap, gap
    assert "not reproduced by a replay" in gap.lower(), gap


# --- criterion 7: the header ----------------------------------------------------------


def test_header_names_d124_d128_and_d143() -> None:
    header = _header()

    assert "d115" in header
    assert "d118" in header
    assert "d124" in header
    assert "d128" in header
    assert "approved clarifications written into the note" in header
    assert "d143" in header
    assert "present tense" in header
    assert "README's Objectives" in header


# --- criteria 8, 9 and 10: README Objectives ------------------------------------------


def test_readme_objectives_six_rule_bullets_are_present_tense() -> None:
    rules = _objective_rules()

    assert len(rules) == 6, rules
    assert rules[0].startswith("- **Declaration before code.**"), rules[0]
    assert rules[-1].startswith("- **Extensions are shared code only.**"), rules[-1]
    for rule in rules:
        assert "will " not in rule, rule
        assert "is to be" not in rule, rule


def test_readme_replay_objective_states_match_and_supplied_process_limitation() -> None:
    bullet = next(rule for rule in _objective_rules() if rule.startswith("- **A re-run"))
    lowered = bullet.lower()

    assert "new realization" in lowered, bullet
    assert "reuses recorded model outputs" in lowered, bullet
    assert "re-runs study code live" in lowered, bullet
    assert "hash check" in lowered, bullet
    assert "reports whether its result matches the source or is not comparable" in lowered, bullet
    assert "package code covers new studies" in lowered, bullet
    assert "supplied at run time" in lowered, bullet
    assert "does not reproduce it" in lowered, bullet
    assert "will " not in bullet, bullet
    assert "is to be" not in bullet, bullet


# --- criterion 11: the note's README Objectives section -------------------------------


def test_note_readme_objectives_section_records_present_tense_under_d143() -> None:
    section = _section(_note(), "## README Objectives", "## What this note does not do")

    assert "d143" in section, section
    assert "present tense" in section, section
    assert "delivered rules" in section, section
    assert "The Objectives do not state a rule this note does not." in section, section
