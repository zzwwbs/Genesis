"""Each demo builder regenerates, byte for byte, the package committed for it.

The builders are run as scripts with the output directory as their one
positional argument (``python demos/build_full_chain.py <out>``). They run
inside a sandbox: a temporary root holding a copy of only the git-tracked
files under ``demos/``. That keeps the committed package directories out of
reach even of a builder that ignores its argument and writes to its default
path, and it means a builder that reads an untracked or ``demo-workspace``
input finds nothing there. The generated tree is compared with the committed
package in this checkout.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# demos/ is private: tracked on dev, absent from a clean clone of main. Where
# it is absent there is nothing to reproduce, so this skips, as the paid-demo
# guard test does.
pytestmark = pytest.mark.skipif(
    not (ROOT / "demos" / "build_full_chain.py").is_file(),
    reason="demos/build_full_chain.py is private and absent from this checkout",
)


def _tracked_demo_files() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "demos"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode()
    return [name for name in listed.split("\0") if name]


def _sandbox(tmp_path: Path) -> Path:
    """A root holding a copy of the tracked files under demos/ and nothing else."""
    root = tmp_path / "sandbox"
    for name in _tracked_demo_files():
        source = ROOT / name
        if not source.is_file():
            continue
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return root


def _files(tree: Path) -> dict[str, bytes]:
    return {
        path.relative_to(tree).as_posix(): path.read_bytes()
        for path in sorted(tree.rglob("*"))
        if path.is_file()
    }


def _first_difference(expected: dict[str, bytes], actual: dict[str, bytes]) -> str | None:
    for name in sorted(set(expected) | set(actual)):
        if name not in actual:
            return f"missing from the builder's output: {name}"
        if name not in expected:
            return f"extra in the builder's output, absent from the committed package: {name}"
        if expected[name] != actual[name]:
            return f"differs from the committed package: {name}"
    return None


def _assert_builder_reproduces(builder: str, package: str, tmp_path: Path) -> None:
    committed = ROOT / "demos" / package
    assert committed.is_dir(), f"the committed package demos/{package} is missing"
    expected = _files(committed)
    assert expected, f"the committed package demos/{package} holds no files"

    sandbox = _sandbox(tmp_path)
    out = tmp_path / "out"
    assert not out.exists()
    result = subprocess.run(
        [sys.executable, str(sandbox / "demos" / builder), str(out)],
        cwd=sandbox,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"demos/{builder} {out} exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert out.is_dir(), f"demos/{builder} wrote nothing into the directory it was given"

    difference = _first_difference(expected, _files(out))
    assert difference is None, f"demos/{builder} does not reproduce demos/{package}: {difference}"
    # The committed package in this checkout is left as it was.
    assert _files(committed) == expected


def test_full_chain_builder_reproduces_the_committed_package(tmp_path: Path) -> None:
    _assert_builder_reproduces("build_full_chain.py", "full-chain-package", tmp_path)


def test_large_chain_builder_reproduces_the_committed_package(tmp_path: Path) -> None:
    _assert_builder_reproduces("build_large_chain.py", "large-chain-package", tmp_path)
