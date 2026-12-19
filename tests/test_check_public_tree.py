"""``devtools/check_public_tree.sh`` tests the tree ``publish_main.sh`` would publish (Issue #437).

The script builds ``refs/heads/dev``'s committed tree minus the paths listed in
``devtools/private-paths.txt`` in a temporary directory, runs pytest there and
exits 0 only when pytest passed. It writes nothing to the repository.

These tests never run the script on this checkout's suite. Each builds a small
throwaway git repository under ``tmp_path`` with a ``dev`` branch, a private-paths
list, a tiny ``tests/`` suite of probe tests and a copy of the script, and runs
the script there with ``GENESIS_PUBLIC_TREE_PYTHON`` set to this interpreter. The
probes record what they see into a directory outside the tree, named by the
environment variable ``PROBE_OUT``.

``devtools`` is itself private, so the script is absent from the published tree.
There, where ``devtools/private-paths.txt`` is absent too, every test skips naming
``devtools/check_public_tree.sh``; on dev, where the list is present, a missing
script fails the test (criterion 13).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_NAME = "devtools/check_public_tree.sh"
SCRIPT = ROOT / SCRIPT_NAME
PRIVATE_PATHS_LIST = ROOT / "devtools" / "private-paths.txt"

FAILED_LINE = "check_public_tree: tests failed on the published tree at"
SETUP_ERROR = "check_public_tree: could not complete:"

# The private-paths list of the throwaway repository: a comment, a blank line, a
# top-level file, directories and a nested directory.
THROWAWAY_LIST = """\
# Paths tracked on dev and never published.
SECRET.md

private
devtools
tests/fixtures/secret
"""

PYPROJECT = """\
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = [".", "src"]
"""

# Records what the tests the script runs see: their working directory, their own
# file, an imported module of the tree's src, their tmp_path, the temporary
# directory and every file of the tree.
PROBE = """\
import json
import os
import tempfile
from pathlib import Path

import probe_pkg

TREE = Path(__file__).resolve().parents[1]


def _record(name, data):
    out = Path(os.environ["PROBE_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data))


def test_probe(tmp_path):
    files = sorted(
        p.relative_to(TREE).as_posix()
        for p in TREE.rglob("*")
        if p.is_file() and "__pycache__" not in p.relative_to(TREE).parts
    )
    _record(
        "probe",
        {
            "cwd": str(Path.cwd().resolve()),
            "file": str(Path(__file__).resolve()),
            "module": str(Path(probe_pkg.__file__).resolve()),
            "tmp_path": str(Path(tmp_path).resolve()),
            "gettempdir": str(Path(tempfile.gettempdir()).resolve()),
            "files": files,
            "public_text": (TREE / "public.txt").read_text(),
        },
    )
"""

PASSING_TEST = """\
import pytest


def test_passes():
    assert True


def test_skipped():
    pytest.skip("skipped on purpose")
"""


def _script() -> Path:
    """The script, or a skip where it is absent from the published tree.

    On the published tree ``devtools/`` is gone, the list with it. On dev the list
    is present, so a missing script is a failure, not a skip.
    """
    if SCRIPT.is_file():
        return SCRIPT
    if not PRIVATE_PATHS_LIST.is_file():
        pytest.skip(f"{SCRIPT_NAME} is private and absent from this checkout")
    pytest.fail(f"{SCRIPT_NAME} is missing, although devtools/private-paths.txt is present")


def _clean_env() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GIT_", "PYTEST_", "GENESIS_"))
        and key not in {"PYTHONPATH", "TMPDIR", "PROBE_OUT"}
    }
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def _git(repo: Path, *args: str) -> str:
    process = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return process.stdout


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


class Repo:
    """A throwaway repository, its bare remote, and the places a run writes to."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.path = base / "repo"
        self.origin = base / "origin.git"
        self.out = base / "probe-out"
        self.tmpdir = base / "tmpdir"
        self.tmpdir.mkdir(parents=True)

    @property
    def dev(self) -> str:
        return _git(self.path, "rev-parse", "refs/heads/dev").strip()

    def records(self) -> dict[str, dict]:
        if not self.out.is_dir():
            return {}
        return {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in self.out.glob("*.json")
        }


def _make_repo(
    base: Path,
    tests: dict[str, str] | None = None,
    *,
    with_list: bool = True,
    with_dev: bool = True,
) -> Repo:
    """Build a throwaway repository whose dev holds public and private files.

    ``tests`` replaces the probe suite under ``tests/``. ``main`` is a first
    commit, pushed to the bare remote ``origin``; ``dev`` adds the rest.
    """
    script = _script()
    repo = Repo(base)
    repo.path.mkdir()
    _git(repo.path, "init", "-q", "-b", "main")
    _write(repo.path, {"README.md": "main\n"})
    _git(repo.path, "add", "-A")
    _git(repo.path, "commit", "-q", "-m", "main")
    _git(base, "init", "-q", "--bare", str(repo.origin))
    _git(repo.path, "remote", "add", "origin", str(repo.origin))
    _git(repo.path, "push", "-q", "origin", "main")
    _git(repo.path, "switch", "-q", "-c", "dev")

    files = {
        "README.md": "dev\n",
        "public.txt": "committed on dev\n",
        "pyproject.toml": PYPROJECT,
        ".gitignore": "ignored.log\n",
        "src/probe_pkg/__init__.py": "",
        "tests/fixtures/public/data.txt": "public fixture\n",
        "tests/fixtures/secretive.txt": "public: only a prefix of a listed path\n",
        "SECRET.md": "private file\n",
        "private/notes.txt": "private directory\n",
        "private/deeper/more.txt": "private directory\n",
        "tests/fixtures/secret/data.txt": "private nested directory\n",
    }
    if tests is None:
        tests = {"tests/test_probe.py": PROBE, "tests/test_passing.py": PASSING_TEST}
    files.update(tests)
    if with_list:
        files["devtools/private-paths.txt"] = THROWAWAY_LIST
    _write(repo.path, files)
    target = repo.path / SCRIPT_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(script, target)
    target.chmod(0o755)
    _git(repo.path, "add", "-A")
    _git(repo.path, "commit", "-q", "-m", "dev")
    if not with_dev:
        _git(repo.path, "switch", "-q", "-c", "other")
        _git(repo.path, "branch", "-q", "-D", "dev")
    # An ignored file and a stash, so the snapshot covers both.
    _write(repo.path, {"ignored.log": "ignored\n", "README.md": "stashed change\n"})
    _git(repo.path, "stash", "push", "-q", "-m", "throwaway-stash")
    return repo


def _run(
    repo: Repo,
    *args: str,
    python: str | None = None,
    cwd: Path | None = None,
    timeout: float = 300,
) -> subprocess.CompletedProcess[str]:
    env = _clean_env()
    env["GENESIS_PUBLIC_TREE_PYTHON"] = python or sys.executable
    env["TMPDIR"] = str(repo.tmpdir)
    env["PROBE_OUT"] = str(repo.out)
    return subprocess.run(
        [str(repo.path / SCRIPT_NAME), *args],
        cwd=cwd or repo.path,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _output(process: subprocess.CompletedProcess[str]) -> str:
    return process.stdout + process.stderr


def _last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _names_commit(text: str, commit: str) -> bool:
    """Whether ``text`` names ``commit``, in full or by an abbreviation of 7+ digits."""
    return any(
        len(token) >= 7 and commit.startswith(token)
        for token in re.findall(r"[0-9a-f]{7,40}", text)
    )


def _assert_tests_failed(process: subprocess.CompletedProcess[str], commit: str) -> None:
    output = _output(process)
    assert process.returncode != 0, output
    final = [_last_line(process.stdout), _last_line(process.stderr)]
    line = next((line for line in final if line.startswith(FAILED_LINE)), None)
    assert line is not None, output
    assert _names_commit(line[len(FAILED_LINE) :], commit), output
    assert SETUP_ERROR not in output, output
    assert "could not complete" not in output, output


def _assert_setup_error(process: subprocess.CompletedProcess[str], repo: Repo) -> None:
    output = _output(process)
    assert process.returncode != 0, output
    assert any(line.startswith(SETUP_ERROR) for line in process.stderr.splitlines()), output
    assert "tests failed" not in output, output
    assert repo.records() == {}, output


def _snapshot(repo: Repo) -> tuple[object, ...]:
    """Criterion 11's state of the repository and of its bare remote."""
    symbolic = subprocess.run(
        ["git", "symbolic-ref", "HEAD"],
        cwd=repo.path,
        env=_clean_env(),
        capture_output=True,
        text=True,
    ).stdout
    git_dir = Path(_git(repo.path, "rev-parse", "--absolute-git-dir").strip())
    return (
        _git(repo.path, "rev-parse", "HEAD"),
        symbolic,
        _git(repo.path, "for-each-ref"),
        (git_dir / "index").read_bytes(),
        _git(repo.path, "status", "--porcelain=v1", "--ignored"),
        _git(repo.origin, "for-each-ref"),
    )


def _leftovers(repo: Repo) -> list[str]:
    return sorted(p.name for p in repo.tmpdir.iterdir())


# --- The tree it tests (criteria 1-4) ---------------------------------------


def test_tests_see_public_files_and_no_private_path(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    process = _run(repo, "-n", "0")
    assert process.returncode == 0, _output(process)
    files = set(repo.records()["probe"]["files"])

    for public in (
        "README.md",
        "public.txt",
        "pyproject.toml",
        ".gitignore",
        "src/probe_pkg/__init__.py",
        "tests/test_probe.py",
        "tests/test_passing.py",
        "tests/fixtures/public/data.txt",
        "tests/fixtures/secretive.txt",
    ):
        assert public in files, sorted(files)
    for listed in ("SECRET.md", "private", "devtools", "tests/fixtures/secret"):
        assert not [f for f in files if f == listed or f.startswith(listed + "/")], sorted(files)


def test_tested_files_equal_the_tree_publish_main_would_write(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    listed = [
        line for line in THROWAWAY_LIST.splitlines() if line.strip() and not line.startswith("#")
    ]
    dev_files = _git(repo.path, "ls-tree", "-r", "--name-only", "refs/heads/dev").splitlines()
    expected = sorted(
        f for f in dev_files if not any(f == p or f.startswith(p + "/") for p in listed)
    )

    process = _run(repo, "-n", "0")
    assert process.returncode == 0, _output(process)
    assert repo.records()["probe"]["files"] == expected


def test_tests_run_on_committed_dev_from_another_dirty_branch(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    dev = repo.dev
    _git(repo.path, "switch", "-q", "-c", "feature")
    _write(repo.path, {"public.txt": "committed on feature\n"})
    _git(repo.path, "commit", "-q", "-am", "feature")
    _write(
        repo.path,
        {"public.txt": "uncommitted change\n", "untracked.txt": "untracked file\n"},
    )

    process = _run(repo, "-n", "0")
    output = _output(process)
    assert process.returncode == 0, output
    probe = repo.records()["probe"]
    assert probe["public_text"] == "committed on dev\n"
    assert "untracked.txt" not in probe["files"]
    assert _names_commit(output, dev), output


def test_printed_commit_is_the_tested_commit_when_dev_moves(tmp_path: Path) -> None:
    # A probe moves dev while pytest runs; the script must still name, and have
    # tested, the commit it resolved before extracting.
    mover = textwrap.dedent(
        f"""\
        import json
        import os
        import subprocess
        from pathlib import Path

        TREE = Path(__file__).resolve().parents[1]


        def test_move_dev():
            repo = {str(tmp_path / "repo")!r}
            env = {{k: v for k, v in os.environ.items() if not k.startswith("GIT_")}}
            env.update(
                GIT_CONFIG_GLOBAL=os.devnull,
                GIT_CONFIG_NOSYSTEM="1",
                GIT_AUTHOR_NAME="Test",
                GIT_AUTHOR_EMAIL="test@example.invalid",
                GIT_COMMITTER_NAME="Test",
                GIT_COMMITTER_EMAIL="test@example.invalid",
            )
            tree = subprocess.run(
                ["git", "rev-parse", "refs/heads/dev^{{tree}}"],
                cwd=repo, env=env, capture_output=True, text=True, check=True,
            ).stdout.strip()
            moved = subprocess.run(
                ["git", "commit-tree", tree, "-p", "refs/heads/dev", "-m", "moved"],
                cwd=repo, env=env, capture_output=True, text=True, check=True,
            ).stdout.strip()
            subprocess.run(
                ["git", "update-ref", "refs/heads/dev", moved],
                cwd=repo, env=env, check=True,
            )
            out = Path(os.environ["PROBE_OUT"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "mover.json").write_text(json.dumps({{"moved": moved}}))
        """
    )
    repo = _make_repo(tmp_path, {"tests/test_mover.py": mover})
    resolved = repo.dev

    process = _run(repo, "-n", "0")
    output = _output(process)
    assert process.returncode == 0, output
    moved = repo.records()["mover"]["moved"]
    assert repo.dev == moved != resolved
    assert _names_commit(output, resolved), output
    assert not _names_commit(output, moved), output


def test_tests_run_inside_the_temporary_tree(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    process = _run(repo, "-n", "0")
    assert process.returncode == 0, _output(process)
    probe = repo.records()["probe"]
    tmp_root = repo.tmpdir.resolve()
    repo_root = repo.path.resolve()

    created = set()
    for key in ("cwd", "file", "module", "tmp_path", "gettempdir"):
        path = Path(probe[key])
        assert path.is_relative_to(tmp_root), (key, path)
        assert not path.is_relative_to(repo_root), (key, path)
        created.add(path.relative_to(tmp_root).parts[0])
    # One directory the script created holds them all.
    assert len(created) == 1, probe
    cwd = Path(probe["cwd"])
    assert Path(probe["file"]) == cwd / "tests" / "test_probe.py"
    assert Path(probe["module"]) == cwd / "src" / "probe_pkg" / "__init__.py"
    assert not Path(probe["tmp_path"]).is_relative_to(cwd)


# --- What it reports (criteria 5-10) ----------------------------------------


def test_passing_suite_exits_zero(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, {"tests/test_passing.py": PASSING_TEST})
    process = _run(repo)
    output = _output(process)
    assert process.returncode == 0, output
    assert FAILED_LINE not in output
    assert SETUP_ERROR not in output


def test_one_failing_test_is_named_with_the_tested_commit(tmp_path: Path) -> None:
    failing = "def test_fails():\n    assert 1 == 2\n\n\ndef test_ok():\n    pass\n"
    repo = _make_repo(tmp_path, {"tests/test_failing.py": failing})
    process = _run(repo)
    assert "tests/test_failing.py::test_fails" in _output(process)
    _assert_tests_failed(process, repo.dev)


def test_an_erroring_test_is_named(tmp_path: Path) -> None:
    erroring = textwrap.dedent(
        """\
        import pytest


        @pytest.fixture
        def broken():
            raise RuntimeError("fixture setup failed")


        def test_uses_broken(broken):
            pass
        """
    )
    repo = _make_repo(tmp_path, {"tests/test_erroring.py": erroring})
    process = _run(repo)
    assert "tests/test_erroring.py::test_uses_broken" in _output(process)
    _assert_tests_failed(process, repo.dev)


def test_two_failing_tests_in_different_files_are_both_named(tmp_path: Path) -> None:
    repo = _make_repo(
        tmp_path,
        {
            "tests/test_first.py": "def test_first_fails():\n    assert False\n",
            "tests/test_second.py": "def test_second_fails():\n    assert False\n",
        },
    )
    process = _run(repo)
    output = _output(process)
    assert "tests/test_first.py::test_first_fails" in output
    assert "tests/test_second.py::test_second_fails" in output
    _assert_tests_failed(process, repo.dev)


def test_a_collection_error_names_the_module(tmp_path: Path) -> None:
    repo = _make_repo(
        tmp_path,
        {
            "tests/test_unimportable.py": "import no_such_module_anywhere_437\n",
            "tests/test_passing.py": PASSING_TEST,
        },
    )
    process = _run(repo)
    assert "tests/test_unimportable.py" in _output(process)
    _assert_tests_failed(process, repo.dev)


def test_no_tests_collected_is_a_failure(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, {"tests/helpers.py": "VALUE = 1\n"})
    process = _run(repo)
    _assert_tests_failed(process, repo.dev)


def test_missing_dev_is_a_setup_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, with_dev=False)
    process = _run(repo)
    _assert_setup_error(process, repo)
    assert "dev" in process.stderr


def test_missing_private_paths_list_is_a_setup_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, with_list=False)
    process = _run(repo)
    _assert_setup_error(process, repo)
    assert "private-paths.txt" in process.stderr


def test_missing_interpreter_is_a_setup_error(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    missing = tmp_path / "no-such-venv" / "bin" / "python"
    process = _run(repo, python=str(missing))
    _assert_setup_error(process, repo)
    assert str(missing) in process.stderr


def test_arguments_reach_pytest(tmp_path: Path) -> None:
    two = textwrap.dedent(
        """\
        import json
        import os
        from pathlib import Path


        def _ran(name):
            out = Path(os.environ["PROBE_OUT"])
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{name}.json").write_text(json.dumps({}))


        def test_selected():
            _ran("selected")


        def test_not_selected():
            _ran("not_selected")
        """
    )
    repo = _make_repo(tmp_path, {"tests/test_two.py": two})
    process = _run(repo, "tests/test_two.py::test_selected")
    assert process.returncode == 0, _output(process)
    assert sorted(repo.records()) == ["selected"]


def test_runs_from_a_subdirectory(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    process = _run(repo, "-n", "0", cwd=repo.path / "src" / "probe_pkg")
    assert process.returncode == 0, _output(process)
    assert "probe" in repo.records()


# --- It leaves the repository as it found it (criteria 11-12) ---------------


@pytest.mark.parametrize("kind", ["passing", "failing", "setup-error"])
def test_repository_and_remote_unchanged_and_temporary_directory_removed(
    tmp_path: Path, kind: str
) -> None:
    tests = None
    python = None
    if kind == "failing":
        tests = {"tests/test_failing.py": "def test_fails():\n    assert False\n"}
    repo = _make_repo(tmp_path, tests)
    if kind == "setup-error":
        python = str(tmp_path / "no-such-python")
    main_before = _git(repo.origin, "rev-parse", "refs/heads/main")
    before = _snapshot(repo)

    process = _run(repo, python=python)
    output = _output(process)
    if kind == "passing":
        assert process.returncode == 0, output
    elif kind == "failing":
        _assert_tests_failed(process, repo.dev)
    else:
        _assert_setup_error(process, repo)

    assert _snapshot(repo) == before
    assert _git(repo.path, "rev-parse", "refs/heads/main") == main_before
    assert _leftovers(repo) == []


def test_sigterm_cleans_up_and_leaves_the_repository_unchanged(tmp_path: Path) -> None:
    sleeper = textwrap.dedent(
        """\
        import os
        import time
        from pathlib import Path


        def test_sleeps():
            out = Path(os.environ["PROBE_OUT"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "started").write_text(str(os.getpid()))
            time.sleep(60)
        """
    )
    repo = _make_repo(tmp_path, {"tests/test_sleeps.py": sleeper})
    before = _snapshot(repo)
    env = _clean_env()
    env["GENESIS_PUBLIC_TREE_PYTHON"] = sys.executable
    env["TMPDIR"] = str(repo.tmpdir)
    env["PROBE_OUT"] = str(repo.out)
    process = subprocess.Popen(
        [str(repo.path / SCRIPT_NAME)],
        cwd=repo.path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    started = repo.out / "started"
    sleeper_pid = None
    try:
        deadline = time.monotonic() + 120
        while not started.exists():
            assert process.poll() is None, process.communicate()
            assert time.monotonic() < deadline, "the sleeping test never started"
            time.sleep(0.1)
        time.sleep(0.5)
        sleeper_pid = int(started.read_text())
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=45)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
        if sleeper_pid is not None:
            try:
                os.kill(sleeper_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    assert process.returncode != 0, stdout + stderr
    assert _leftovers(repo) == []
    assert _snapshot(repo) == before


# --- On the published tree (criterion 13) -----------------------------------

_NOT_COPIED = {".git", ".venv", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _listed_private_paths() -> list[str]:
    paths = []
    for line in PRIVATE_PATHS_LIST.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            paths.append(entry.strip("/"))
    return paths


def _copy_without_private_paths(destination: Path) -> Path:
    """Copy the checkout to ``destination`` without its private paths."""
    private = set(_listed_private_paths())

    def ignore(directory: str, names: list[str]) -> set[str]:
        relative = Path(directory).relative_to(ROOT)
        return {
            name
            for name in names
            if name in _NOT_COPIED
            or name == "__pycache__"
            or (relative / name).as_posix() in private
        }

    shutil.copytree(ROOT, destination, ignore=ignore, symlinks=True)
    return destination


def test_the_module_skips_by_name_on_the_published_tree(tmp_path: Path) -> None:
    _script()
    copy = _copy_without_private_paths(tmp_path / "published")
    assert not (copy / SCRIPT_NAME).exists()
    assert not (copy / "devtools" / "private-paths.txt").exists()
    report = tmp_path / "report.xml"
    env = _clean_env()
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            "-rs",
            f"--junitxml={report}",
            "tests/test_check_public_tree.py",
        ],
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = process.stdout + process.stderr
    assert process.returncode == 0, output
    cases = list(ET.parse(report).getroot().iter("testcase"))
    assert cases, output
    for case in cases:
        statuses = [child for child in case if child.tag in {"skipped", "failure", "error"}]
        assert [child.tag for child in statuses] == ["skipped"], (case.get("name"), output)
        assert SCRIPT_NAME in (statuses[0].get("message") or ""), (case.get("name"), output)
