"""A package's study code is carried by the closure and pinned by the build hash.

Before slice `package-code-in-closure` (Issue #305), `build_package_closure`
walked only the root specification files, `prompts/`, `schemas/` and `data/`:
a `code/rules.py` in a package was silently not collected, and editing it left
the closure digest, `source_hash` and `build_hash` unchanged, so the build did
not describe the code that would run. A package with no carried code must keep
exactly the hashes it had at the base commit.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

from genesis.compiler import StudyCompiler
from genesis.execution_manifest import build_package_closure

FIXTURE = Path(__file__).parent / "fixtures" / "specification"

# Computed at base commit 8147f0347c6d8a9f28c51526ef304431c83730ef for
# tests/fixtures/specification, a package with no code/ directory.
BASE_SOURCE_HASH = "238be08bdf7891d0c216919f5cd908862598ba40bc2f2a4d6567cb920f58b3e3"
BASE_BUILD_HASH = "f892ed677216e9212c103a97ce511a26183d7c62f59000603d077b0f2c828323"
BASE_CLOSURE_DIGEST = "c9b4cb569cf0f5fe81ba17afa36acad00fa605e52a46bd53709afe02e1c1923a"

RULES = b"# The study's decision rule.\ndef decide(state):\n    return state\n"
# A well-formed declaration of `rules.decide` (Issue #317 checks it at compile).
DECLARATIONS = b"""\
schema_version: "1.0"
study_id: platform-governance
functions:
  - id: decide
    module: rules
    function: decide
    assumption: "The decision rule returns the state unchanged."
    draws_random: false
    rationale: "No core executor carries this rule."
"""

# A byte to flip in each member that keeps both packages valid: one inside the
# comment of `rules.py`, one inside the quoted `assumption` of the declaration.
VALID_FLIP = {
    "code/rules.py": RULES.index(b"decision rule"),
    "code/declarations.yaml": DECLARATIONS.index(b"decision rule returns"),
}

EXCLUDED = [
    ("code/notes.md", "unsupported file type"),
    ("code/__pycache__/rules.cpython-312.pyc", "unsupported file type"),
    ("code/helpers/declarations.yaml", "unsupported file type"),
    ("code/extra.yaml", "unsupported file type"),
    ("code/.env", "hidden"),
    ("code/api_key.py", "credential"),
    ("code/keys.py", "credential"),
]


def _package(tmp_path: Path, name: str = "pkg") -> Path:
    package = tmp_path / name
    shutil.copytree(FIXTURE, package)
    return package


def _with_code(package: Path, rules: bytes = RULES, declarations: bytes = DECLARATIONS) -> Path:
    code = package / "code"
    code.mkdir(exist_ok=True)
    (code / "rules.py").write_bytes(rules)
    (code / "declarations.yaml").write_bytes(declarations)
    return package


def _write(package: Path, relative: str, data: bytes = b"x = 1\n") -> None:
    path = package / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _manifest(build_path: Path) -> dict[str, object]:
    loaded: dict[str, object] = json.loads((build_path / "build_manifest.json").read_text())
    return loaded


def _identity(tmp_path: Path, package: Path, name: str) -> tuple[str, str, str]:
    build = StudyCompiler(package).compile(tmp_path / name)
    manifest = _manifest(build.path)
    return (
        str(manifest["source_hash"]),
        str(manifest["build_hash"]),
        str(manifest["package_closure_digest"]),
    )


def _symlink(link: Path, target: str, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:
        pytest.skip("symlinks unavailable on this filesystem")


# --- The closure carries package code (criteria 1-5) ---------------------------


def test_the_closure_carries_code_files_with_their_original_bytes(tmp_path: Path) -> None:
    """Criteria 1 and 12: `code/rules.py` and `code/declarations.yaml` are assets."""
    package = _with_code(_package(tmp_path))
    closure = build_package_closure(package)
    assets = closure.assets
    for relative, data in (("code/rules.py", RULES), ("code/declarations.yaml", DECLARATIONS)):
        assert relative in assets, f"{relative} not carried: {sorted(assets)}"
        asset = assets[relative]
        assert asset["digest"] == hashlib.sha256(data).hexdigest()
        assert asset["size"] == len(data)
        assert isinstance(asset["media_type"], str) and asset["media_type"]
        assert closure.contents[relative] == data


def test_a_python_file_in_a_code_subdirectory_is_carried(tmp_path: Path) -> None:
    """Criterion 2."""
    package = _with_code(_package(tmp_path))
    data = b"def helper():\n    return 1\n"
    _write(package, "code/helpers/util.py", data)
    closure = build_package_closure(package)
    assert "code/helpers/util.py" in closure.assets
    assert closure.assets["code/helpers/util.py"]["digest"] == hashlib.sha256(data).hexdigest()
    assert closure.contents["code/helpers/util.py"] == data


@pytest.mark.parametrize(("relative", "reason"), EXCLUDED, ids=[e[0] for e in EXCLUDED])
def test_an_unsupported_hidden_or_credential_code_file_is_excluded(
    tmp_path: Path, relative: str, reason: str
) -> None:
    """Criterion 3, at the closure."""
    package = _with_code(_package(tmp_path))
    _write(package, relative)
    closure = build_package_closure(package)
    assert relative not in closure.assets
    assert relative not in closure.contents
    assert (relative, reason) in closure.excluded
    # The admitted files beside it are still carried.
    assert "code/rules.py" in closure.assets


def test_excluded_code_files_are_listed_in_the_build_manifest(tmp_path: Path) -> None:
    """Criterion 3, at the build: `package_files_excluded` names every one."""
    package = _with_code(_package(tmp_path))
    for relative, _reason in EXCLUDED:
        _write(package, relative)
    manifest = _manifest(StudyCompiler(package).compile(tmp_path / "build").path)
    listed = manifest.get("package_files_excluded", [])
    assert isinstance(listed, list)
    pairs = {(entry["path"], entry["reason"]) for entry in listed}
    for relative, reason in EXCLUDED:
        assert (relative, reason) in pairs


@pytest.mark.parametrize("broken", [False, True], ids=["live", "broken"])
@pytest.mark.parametrize("where", ["code-dir", "inner-dir", "py-file"])
def test_a_symlink_under_code_is_refused(tmp_path: Path, where: str, broken: bool) -> None:
    """Criterion 4: `code/`, a directory inside it, or a `.py` file inside it."""
    package = _package(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "rules.py").write_bytes(RULES)
    missing = str(tmp_path / "does-not-exist")
    if where == "code-dir":
        _symlink(package / "code", missing if broken else str(outside), directory=True)
    elif where == "inner-dir":
        _with_code(package)
        _symlink(package / "code" / "helpers", missing if broken else str(outside), directory=True)
    else:
        (package / "code").mkdir()
        (package / "code" / "declarations.yaml").write_bytes(DECLARATIONS)
        target = missing + ".py" if broken else str(outside / "rules.py")
        _symlink(package / "code" / "rules.py", target)
    with pytest.raises(ValueError) as caught:
        build_package_closure(package)
    assert str(caught.value).startswith("PACKAGE_SYMLINK:")


@pytest.mark.parametrize("member", ["code/rules.py", "code/declarations.yaml"])
def test_one_changed_byte_of_code_changes_the_closure_digest(tmp_path: Path, member: str) -> None:
    """Criterion 5."""
    package = _with_code(_package(tmp_path))
    before = build_package_closure(package).digest
    path = package / member
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    path.write_bytes(bytes(data))
    assert build_package_closure(package).digest != before


# --- The build carries and hashes it (criteria 6-11) ---------------------------


def test_the_build_copies_code_into_its_closure_and_authenticates_it(tmp_path: Path) -> None:
    """Criterion 6."""
    package = _with_code(_package(tmp_path))
    build = StudyCompiler(package).compile(tmp_path / "build")
    root = build.path
    copied = root / "closure" / "code" / "rules.py"
    assert copied.is_file()
    assert copied.read_bytes() == RULES
    listed = json.loads((root / "package_closure.json").read_text())
    paths = {str(asset["path"]) for asset in listed["assets"]}
    assert "code/rules.py" in paths
    assert StudyCompiler.verify_build(root)
    os.chmod(copied, stat.S_IRUSR | stat.S_IWUSR)
    copied.write_bytes(RULES + b"# tampered\n")
    with pytest.raises(ValueError, match="BUILD_INTEGRITY"):
        StudyCompiler.verify_build(root)


@pytest.mark.parametrize("member", ["code/rules.py", "code/declarations.yaml"])
def test_one_changed_byte_of_code_changes_source_and_build_hash(
    tmp_path: Path, member: str
) -> None:
    """Criteria 7 and 12."""
    first = _with_code(_package(tmp_path, "first"))
    second = _with_code(_package(tmp_path, "second"))
    path = second / member
    data = bytearray(path.read_bytes())
    data[VALID_FLIP[member]] ^= 0x01
    path.write_bytes(bytes(data))
    a = _identity(tmp_path, first, "b1")
    b = _identity(tmp_path, second, "b2")
    assert a[0] != b[0], "source_hash unchanged by a code edit"
    assert a[1] != b[1], "build_hash unchanged by a code edit"


def test_renaming_a_code_file_changes_source_and_build_hash(tmp_path: Path) -> None:
    """Criterion 7: the path is part of the identity, not only the bytes."""
    first = _with_code(_package(tmp_path, "first"))
    second = _with_code(_package(tmp_path, "second"))
    # Neither package carries a declaration, so the rename leaves both valid
    # and stays the only difference between them.
    for package in (first, second):
        (package / "code" / "declarations.yaml").unlink()
    (second / "code" / "rules.py").rename(second / "code" / "other.py")
    a = _identity(tmp_path, first, "b1")
    b = _identity(tmp_path, second, "b2")
    assert a[0] != b[0]
    assert a[1] != b[1]


def test_byte_identical_packages_with_code_hash_alike_wherever_they_are(tmp_path: Path) -> None:
    """Criterion 7: relocating a package does not change its hashes."""
    first = _with_code(_package(tmp_path / "here", "pkg"))
    second = _with_code(_package(tmp_path / "there" / "deeper", "other-name"))
    assert _identity(tmp_path, first, "b1") == _identity(tmp_path, second, "b2")


def test_a_code_free_package_keeps_its_base_hashes(tmp_path: Path) -> None:
    """Criterion 8: values pinned at the base commit."""
    package = _package(tmp_path)
    assert not (package / "code").exists()
    assert _identity(tmp_path, package, "build") == (
        BASE_SOURCE_HASH,
        BASE_BUILD_HASH,
        BASE_CLOSURE_DIGEST,
    )


def test_an_empty_code_directory_keeps_the_base_hashes(tmp_path: Path) -> None:
    """Criterion 9."""
    package = _package(tmp_path)
    (package / "code").mkdir()
    assert _identity(tmp_path, package, "build") == (
        BASE_SOURCE_HASH,
        BASE_BUILD_HASH,
        BASE_CLOSURE_DIGEST,
    )


def test_a_code_directory_of_excluded_files_keeps_the_base_hashes(tmp_path: Path) -> None:
    """Criterion 9."""
    package = _package(tmp_path)
    for relative, _reason in EXCLUDED:
        _write(package, relative)
    assert _identity(tmp_path, package, "build") == (
        BASE_SOURCE_HASH,
        BASE_BUILD_HASH,
        BASE_CLOSURE_DIGEST,
    )


def test_code_edited_while_the_package_compiles_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 10: the edit lands between compile's two closure reads."""
    package = _with_code(_package(tmp_path))
    compiler = StudyCompiler(package)
    load = compiler._load

    def load_then_edit() -> dict[str, object]:
        loaded = load()
        rules = package / "code" / "rules.py"
        rules.write_bytes(rules.read_bytes() + b"# edited mid-compile\n")
        return loaded

    monkeypatch.setattr(compiler, "_load", load_then_edit)
    with pytest.raises(ValueError) as caught:
        compiler.compile(tmp_path / "build")
    assert str(caught.value).startswith("PACKAGE_CHANGED:")
    assert not (tmp_path / "build").exists()


def test_compiling_carries_code_without_importing_it(tmp_path: Path) -> None:
    """Criterion 11: a module that raises on import is carried, never imported."""
    raising = b'raise RuntimeError("imported")\n\n\ndef decide(state):\n    return state\n'
    package = _with_code(_package(tmp_path), rules=raising)
    code_dir = str((package / "code").resolve())
    path_before = list(sys.path)
    modules_before = set(sys.modules)
    build = StudyCompiler(package).compile(tmp_path / "build")
    # Carried, so the absence of an import below is not merely because the
    # compiler never looked at the file.
    assert (build.path / "closure" / "code" / "rules.py").read_bytes() == raising
    assert sys.path == path_before
    for name in set(sys.modules) - modules_before:
        origin = getattr(sys.modules[name], "__file__", None) or ""
        assert not str(Path(origin).resolve()).startswith(code_dir), name
    for module in list(sys.modules.values()):
        origin = getattr(module, "__file__", None) or ""
        assert code_dir not in str(origin)
