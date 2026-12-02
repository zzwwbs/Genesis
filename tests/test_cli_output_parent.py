"""`genesis compile -o` and `genesis validate -o` create a missing parent.

The authoring recheck (finding H) found that `genesis compile SPEC -o builds/x`,
with no `builds/`, ended in a `FileNotFoundError` traceback: the compiler makes
its temporary build as a sibling of the target, which needs the parent to
exist, and the CLI's no-workspace compile and `validate --output` created
nothing first. Validate keeps no build, so the directories it creates to hold
the target are its own scratch and are removed again -- but never a directory
that existed before it ran.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from genesis.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "specification"


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _compile(capsys: pytest.CaptureFixture[str], output: Path) -> dict[str, object]:
    main(["compile", str(FIXTURE), "-o", str(output)])
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert "FileNotFoundError" not in captured.err
    result: dict[str, object] = json.loads(captured.out)
    return result


def test_compile_creates_missing_nested_parents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from genesis.compiler import StudyCompiler

    output = tmp_path / "missing" / "nested" / "build"
    assert not (tmp_path / "missing").exists()
    assert not (tmp_path / ".genesis").exists()
    result = _compile(capsys, output)
    assert Path(str(result["path"])).resolve() == output.resolve()
    assert output.is_dir()
    assert StudyCompiler.verify_build(output) is True


def test_compile_into_missing_parent_matches_existing_parent_build_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = _compile(capsys, tmp_path / "missing" / "nested" / "build")
    existing_parent = tmp_path / "present"
    existing_parent.mkdir()
    present = _compile(capsys, existing_parent / "build")
    assert missing["build_hash"] == present["build_hash"]


def test_validate_removes_the_parents_it_created(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "gone" / "deeper" / "build"
    before = _tree(tmp_path)
    main(["validate", str(FIXTURE), "-o", str(output)])
    captured = capsys.readouterr()
    assert '"valid": true' in captured.out
    assert "Traceback" not in captured.err
    assert "FileNotFoundError" not in captured.err
    assert not output.exists()
    assert not (tmp_path / "gone").exists()
    assert tmp_path.is_dir()
    assert _tree(tmp_path) == before


def test_validate_keeps_an_existing_ancestor_and_its_contents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / "notes.txt").write_text("keep me")
    before = _tree(tmp_path)
    main(["validate", str(FIXTURE), "-o", str(kept / "new" / "build")])
    captured = capsys.readouterr()
    assert '"valid": true' in captured.out
    assert "Traceback" not in captured.err
    assert not (kept / "new").exists()
    assert kept.is_dir()
    assert (kept / "notes.txt").read_text() == "keep me"
    assert _tree(tmp_path) == before


def test_refused_validate_leaves_no_missing_parent_behind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "pkg"
    shutil.copytree(FIXTURE, broken)
    (broken / "study.yaml").write_text("not: [valid")
    with pytest.raises(SystemExit) as exited:
        main(["validate", str(broken), "-o", str(tmp_path / "gone" / "build")])
    assert exited.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("SCHEMA_INVALID:") and "Traceback" not in err
    assert not (tmp_path / "gone").exists()
    assert tmp_path.is_dir()
