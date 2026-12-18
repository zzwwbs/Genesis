"""The clickbait copy stays out of the published branch (#429).

The copy of the recorded clickbait v6 study under
``tests/fixtures/clickbait_v6_operations`` is private: ``devtools/private-paths.txt``
lists it, so the tree ``devtools/publish_main.sh`` builds for ``main`` holds none
of it. The two test files that need the copy,
``tests/test_clickbait_copy_matches_code.py`` and
``tests/test_clickbait_settle_matches_code.py``, skip with a reason naming that
path whenever it is absent, and README describes the clickbait split without
naming any path under the copy.

The entry points are the ones the Issue names: the list file, ``git ls-files``,
the two test files run by pytest in a subprocess on a scratch tree (its own
``pytest.ini``, ``PYTHONPATH`` removed, the installed ``genesis`` package), and
``README.md``. ``devtools/``, ``studies/`` and ``genesis-workspace/`` are private
paths; a test that needs one of them skips, with a reason, where it is absent.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COPY_PATH = "tests/fixtures/clickbait_v6_operations"
COPY = ROOT / COPY_PATH
PRIVATE_LIST = ROOT / "devtools" / "private-paths.txt"
V6 = ROOT / "genesis-workspace" / ".genesis" / "specifications" / "clickbait-2x2-v6"
STUDIES = ROOT / "studies"
README = ROOT / "README.md"
COPY_TESTS = ("test_clickbait_copy_matches_code.py", "test_clickbait_settle_matches_code.py")

# Every line of the list at 91c7294, comments included.
LIST_AT_BASE = (
    "# Paths tracked on dev and pushed to the private remote, never published to main.",
    "# devtools/publish_main.sh strips them from main; devtools/hooks/pre-push refuses them"
    " on origin.",
    "CLAUDE.md",
    "AGENTS.md",
    "GENESIS_Complete_System_Design_Specification.md",
    ".claude",
    "devtools",
    "docs",
    "demos",
    "studies",
    "genesis-workspace",
    ".orch",
)


def _private_list_lines() -> list[str]:
    if not PRIVATE_LIST.is_file():
        pytest.skip(
            "devtools/private-paths.txt is absent (devtools/ is a private path, not on main)"
        )
    return PRIVATE_LIST.read_text(encoding="utf-8").splitlines()


# === criterion 1: the list ===========================================================


def test_1_the_private_list_holds_the_copy() -> None:
    lines = _private_list_lines()
    assert COPY_PATH in lines, lines


def test_1_the_private_list_keeps_every_line_it_had() -> None:
    lines = _private_list_lines()
    missing = [line for line in LIST_AT_BASE if line not in lines]
    assert not missing, (missing, lines)


# === criterion 2: the copy stays tracked and is not ignored ============================


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60, check=False
    )


def test_2_the_copy_stays_tracked_and_not_ignored() -> None:
    if not COPY.is_dir():
        pytest.skip(f"the clickbait copy is absent ({COPY_PATH} is a private path)")
    if shutil.which("git") is None or _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    listed = _git("ls-files", COPY_PATH)
    assert listed.returncode == 0, listed.stderr
    assert len(listed.stdout.splitlines()) == 29, listed.stdout
    ignored = _git("check-ignore", "-q", "--no-index", f"{COPY_PATH}/")
    assert ignored.returncode == 1, (ignored.returncode, ignored.stdout, ignored.stderr)


# === criteria 3 and 4: the two test files on a scratch tree ===========================


def _scratch_run(tmp_path: Path, *, copy: bool, v6: bool, studies: bool) -> str:
    """Run the two files in a scratch checkout holding only the private paths asked for."""
    scratch = tmp_path / "scratch"
    (scratch / "tests").mkdir(parents=True)
    # Its own ini file, so pytest neither finds this checkout's configuration
    # nor puts this checkout (and its studies/) on the path.
    (scratch / "pytest.ini").write_text("[pytest]\n")
    for name in COPY_TESTS:
        shutil.copy2(ROOT / "tests" / name, scratch / "tests" / name)
    if copy:
        shutil.copytree(COPY, scratch / COPY_PATH, ignore=shutil.ignore_patterns("__pycache__"))
    if studies:
        shutil.copytree(STUDIES, scratch / "studies", ignore=shutil.ignore_patterns("__pycache__"))
    if v6:
        shutil.copytree(V6, scratch / V6.relative_to(ROOT))
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests"],
        cwd=scratch,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    return output


def _skip_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("SKIPPED")]


def _skip_count(output: str) -> int:
    return sum(int(n) for n in re.findall(r"^SKIPPED \[(\d+)\]", output, flags=re.MULTILINE))


def _assert_all_skipped(output: str) -> list[str]:
    final = [line for line in output.splitlines() if line.strip()][-1]
    assert not re.search(r"\d+ (passed|failed|errors?|xfailed|xpassed)", final), output
    skips = _skip_lines(output)
    assert skips, output
    summary = re.search(r"(\d+) skipped", output)
    assert summary is not None, output
    assert _skip_count(output) == int(summary.group(1)), output
    return skips


def _needs(*paths: Path) -> None:
    for path in paths:
        if not path.exists():
            pytest.skip(f"{path.relative_to(ROOT)} is absent (a private path)")


@pytest.mark.parametrize(
    ("v6", "studies"),
    [(True, True), (False, True), (True, False), (False, False)],
    ids=["v6-and-studies", "no-v6-package", "no-studies", "neither"],
)
def test_3_without_the_copy_every_test_skips_naming_the_copy(
    tmp_path: Path, v6: bool, studies: bool
) -> None:
    _needs(*([V6] if v6 else []), *([STUDIES] if studies else []))
    output = _scratch_run(tmp_path, copy=False, v6=v6, studies=studies)
    for line in _assert_all_skipped(output):
        assert COPY_PATH in line, (line, output)


@pytest.mark.parametrize(
    ("v6", "studies"),
    [(False, True), (True, False)],
    ids=["no-v6-package", "no-studies"],
)
def test_4_with_the_copy_the_reason_does_not_name_it(
    tmp_path: Path, v6: bool, studies: bool
) -> None:
    _needs(COPY, *([V6] if v6 else []), *([STUDIES] if studies else []))
    output = _scratch_run(tmp_path, copy=True, v6=v6, studies=studies)
    for line in _assert_all_skipped(output):
        assert COPY_PATH not in line, (line, output)


# === criteria 6 and 7: README ========================================================


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def test_6_readme_does_not_name_the_copy() -> None:
    text = _readme()
    assert "clickbait_v6_operations" not in text
    for paragraph in _paragraphs(text):
        if "clickbait" in paragraph.lower():
            assert not re.search(r"\bopen\b[^.]*\bcopy\b", paragraph, flags=re.IGNORECASE), (
                paragraph
            )


def test_7_readme_keeps_the_heatwave_path_and_the_clickbait_split() -> None:
    text = _readme()
    assert "tests/fixtures/heatwave_feeds/" in text
    needed = (
        "`distribute`",
        "`settle`",
        "`top_3_leaderboard`",
        "operations process",
        "code process",
        "`apply_responses`",
        "package code",
    )
    split = [
        paragraph
        for paragraph in _paragraphs(text)
        if "clickbait" in paragraph.lower() and all(word in paragraph for word in needed)
    ]
    assert split, "no README paragraph describes clickbait's operations/code split"
