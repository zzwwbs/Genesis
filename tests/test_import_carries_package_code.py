"""Import and re-import carry a package's ``code/`` directory (Issue #319).

Before slice `undeclared-package-code-import-gate`, ``import_package`` copied the
section files and ``prompts/``, ``schemas/``, ``data/`` and ``extensions/`` but
not ``code/``: an imported package silently lost its study code, so a build
compiled from the imported specification carried none of it. Import now copies
every regular file under ``code/`` byte for byte, under the same link and
integrity checks as the other members; a re-import replaces ``code/`` exactly;
a refused or failed import leaves the specification as it was. Which members a
build carries stays the closure's rule, unchanged.

Every package is built from ``tests/fixtures/specification`` inside the test's
own workspace. The code it carries is referenced by no process, so these tests
do not depend on the compile gate that follows. No provider is called.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.private_documents import read_private

FIXTURE = Path(__file__).parent / "fixtures" / "specification"
SPEC_ID = "platform-governance"  # the fixture's study id

RULES = b"# The study's decision rule.\ndef decide(state):\n    return state\n"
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
UTIL = b"def helper():\n    return 1\n"

ADMITTED = {
    "code/rules.py": RULES,
    "code/declarations.yaml": DECLARATIONS,
    "code/helpers/util.py": UTIL,
}
EXCLUDED = {
    "code/notes.md": (b"# Notes on the rule\n", "unsupported file type"),
    "code/helpers/declarations.yaml": (b"functions: []\n", "unsupported file type"),
    "code/.env": (b"TOKEN=not-a-real-token\n", "hidden"),
    "code/api_key.py": (b"KEY = 'not-a-real-key'\n", "credential"),
}

# Read from import_package at base 97ca2f1 for tests/fixtures/specification.
BASE_FILES = [
    "checklist.json",
    "domain.yaml",
    "metadata.json",
    "models.yaml",
    "openness.yaml",
    "outcomes.yaml",
    "protocol.yaml",
    "study.yaml",
    "theory.yaml",
]
BASE_METADATA_KEYS = ["description", "form", "id", "provenance", "status", "title", "version"]
BASE_CONTENT_HASH = "3fbf47452fb9b777bda7f737cc5884ad95126109e33a58d90aa3e16e9883a4d3"


# ---------------------------------------------------------------- helpers


@pytest.fixture
def service(tmp_path: Path):
    svc = GenesisService(tmp_path / "ws")
    try:
        yield svc
    finally:
        svc.close()


def _package(service: GenesisService, name: str, code: dict[str, bytes] | None = None) -> Path:
    """The fixture package inside ``service``'s workspace, with ``code`` written under it."""
    package = service.workspace / "imports" / name
    shutil.copytree(FIXTURE, package)
    for relative, data in (code or {}).items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return package


def _full_code() -> dict[str, bytes]:
    return {**ADMITTED, **{relative: data for relative, (data, _) in EXCLUDED.items()}}


def _spec_dir(service: GenesisService, spec_id: str = SPEC_ID) -> Path:
    return service._specification_dir(spec_id)


def _code_files(directory: Path) -> dict[str, bytes]:
    """Every regular file under ``directory/code``, by package-relative path."""
    code = directory / "code"
    if not code.exists():
        return {}
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in code.rglob("*")
        if path.is_file()
    }


def _state(service: GenesisService, spec_id: str = SPEC_ID) -> dict[str, Any]:
    """Every file's bytes in the specification, plus its package-version rows."""
    directory = _spec_dir(service, spec_id)
    files = (
        {
            path.relative_to(directory).as_posix(): path.read_bytes()
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        }
        if directory.exists()
        else None
    )
    try:
        rows = [dict(row) for row in service.persistence.list_package_versions(spec_id)]
    except ValueError:
        rows = []
    return {"files": files, "rows": rows}


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("symlinks unavailable on this filesystem")


def _imported_with_code(service: GenesisService) -> dict[str, bytes]:
    """Import a package with code as the existing specification; return its code."""
    code = _full_code()
    service.import_package(_package(service, "first", code))
    assert _code_files(_spec_dir(service)) == code, "the first import did not carry code/"
    return code


def _fail_on_code_copy(monkeypatch: pytest.MonkeyPatch, source: Path) -> list[str]:
    """Make every copy that reads from ``source/code`` raise; record each one refused."""
    refused: list[str] = []
    code = (source / "code").resolve()

    def guard(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(src: Any, *args: Any, **kwargs: Any) -> Any:
            resolved = Path(src).resolve()
            if resolved == code or resolved.is_relative_to(code):
                refused.append(str(src))
                raise OSError(f"injected failure copying {src}")
            return original(src, *args, **kwargs)

        return wrapper

    for name in ("copytree", "copy", "copy2", "copyfile"):
        monkeypatch.setattr(shutil, name, guard(getattr(shutil, name)))
    return refused


# ------------------------------------------------- criterion 1: import carries code


def test_import_copies_every_code_file_byte_for_byte(service: GenesisService) -> None:
    """Criterion 1: admitted and closure-excluded members alike reach the specification."""
    code = _full_code()
    service.import_package(_package(service, "pkg", code))
    assert _code_files(_spec_dir(service)) == code


def test_a_build_of_the_imported_specification_carries_what_the_closure_admits(
    service: GenesisService,
) -> None:
    """Criterion 1: the build carries the admitted members and lists the excluded ones."""
    from genesis.execution_manifest import build_package_closure

    code = _full_code()
    service.import_package(_package(service, "pkg", code))
    directory = _spec_dir(service)
    assert _code_files(directory) == code
    admitted = {
        relative
        for relative in build_package_closure(directory).assets
        if relative.startswith("code/")
    }
    assert admitted == set(ADMITTED)

    version = int(service.get_specification(SPEC_ID)["version"])
    service.approve_specification(SPEC_ID, version, "researcher")
    compiled = service.compile_study(None, "builds/imported", specification_id=SPEC_ID)
    build = Path(compiled["path"])

    closure_code = {
        f"code/{path.relative_to(build / 'closure' / 'code').as_posix()}": path.read_bytes()
        for path in (build / "closure" / "code").rglob("*")
        if path.is_file()
    }
    assert closure_code == ADMITTED

    manifest = json.loads((build / "build_manifest.json").read_text())
    listed = {item["path"]: item["reason"] for item in manifest.get("package_files_excluded", [])}
    for relative, (data, reason) in EXCLUDED.items():
        assert listed.get(relative) == reason, (relative, listed)
        assert (directory / relative).read_bytes() == data
        assert not (build / "closure" / relative).exists()


def test_import_runs_no_package_code(service: GenesisService, tmp_path: Path) -> None:
    """Criterion 1 and the firm requirement: import copies bytes and executes nothing."""
    marker = tmp_path / "executed"
    rules = f"open({str(marker)!r}, 'w').write('ran')\ndef decide(state):\n    return state\n"
    code = {"code/rules.py": rules.encode(), "code/declarations.yaml": DECLARATIONS}
    modules_before = set(sys.modules)
    service.import_package(_package(service, "pkg", code))
    assert _code_files(_spec_dir(service)) == code
    assert not marker.exists()
    assert "rules" not in set(sys.modules) - modules_before


# --------------------------------------------- criterion 2: re-import replaces code


@pytest.mark.parametrize(
    "incoming",
    [
        pytest.param({"code/rules.py": RULES}, id="removed-files-and-declarations"),
        pytest.param({}, id="package-without-code"),
        pytest.param(
            {
                "code/rules.py": RULES + b"# changed\n",
                "code/declarations.yaml": DECLARATIONS.replace(b"unchanged", b"as it was"),
                "code/helpers/util.py": UTIL + b"# changed\n",
            },
            id="changed-bytes",
        ),
    ],
)
def test_a_reimport_replaces_code_exactly(
    service: GenesisService, incoming: dict[str, bytes]
) -> None:
    """Criterion 2."""
    _imported_with_code(service)
    service.import_package(_package(service, "second", incoming), into_existing=True)
    directory = _spec_dir(service)
    assert _code_files(directory) == incoming
    if not incoming:
        assert not (directory / "code").exists()


def test_a_reimport_from_the_specifications_own_directory_keeps_code(
    service: GenesisService,
) -> None:
    """Criterion 2: re-importing the specification's own directory leaves code/ as it was."""
    code = _imported_with_code(service)
    directory = _spec_dir(service)
    service.import_package(directory, into_existing=True)
    assert _code_files(directory) == code


# ------------------------------------------- criterion 3: link and integrity refusals


LINK_CASES = ["code-directory", "code-file", "nested-directory"]


def _link_package(
    service: GenesisService, tmp_path: Path, case: str, name: str
) -> tuple[Path, str]:
    """A package with a link under code/; return it and the member the refusal names."""
    outside = tmp_path / f"outside-{name}"
    outside.mkdir()
    (outside / "rules.py").write_bytes(b"SECRET = 'outside the package'\n")
    if case == "code-directory":
        package = _package(service, name)
        _symlink(package / "code", outside)
        return package, "code"
    package = _package(service, name, {"code/declarations.yaml": DECLARATIONS})
    if case == "code-file":
        _symlink(package / "code" / "rules.py", outside / "rules.py")
        return package, "code/rules.py"
    _symlink(package / "code" / "helpers", outside)
    return package, "code/helpers"


@pytest.mark.parametrize("case", LINK_CASES)
def test_a_link_under_code_refuses_a_first_import(
    service: GenesisService, tmp_path: Path, case: str
) -> None:
    """Criterion 3: no specification and no package version are left."""
    package, member = _link_package(service, tmp_path, case, "linked")
    with pytest.raises(ValueError, match=f"IMPORT_LINK: package member '{member}'"):
        service.import_package(package)
    assert not _spec_dir(service).exists()
    assert _state(service)["rows"] == []


@pytest.mark.parametrize("case", LINK_CASES)
def test_a_link_under_code_refuses_a_reimport_and_keeps_the_specification(
    service: GenesisService, tmp_path: Path, case: str
) -> None:
    """Criterion 3: the specification's files, code/ included, and rows are unchanged."""
    _imported_with_code(service)
    before = _state(service)
    package, member = _link_package(service, tmp_path, case, "linked")
    with pytest.raises(ValueError, match=f"IMPORT_LINK: package member '{member}'"):
        service.import_package(package, into_existing=True)
    assert _state(service) == before


def _tampered_package(service: GenesisService, name: str) -> Path:
    package = _package(
        service, name, {"code/rules.py": RULES, "code/declarations.yaml": DECLARATIONS}
    )
    digest = hashlib.sha256(RULES).hexdigest()
    (package / "integrity.json").write_text(json.dumps({"code/rules.py": digest}))
    (package / "code" / "rules.py").write_bytes(RULES + b"# tampered\n")
    return package


def test_a_code_member_failing_integrity_refuses_a_first_import(
    service: GenesisService,
) -> None:
    """Criterion 3 (already refused at the base; pinned here)."""
    with pytest.raises(ValueError, match="IMPORT_INTEGRITY: package member 'code/rules.py'"):
        service.import_package(_tampered_package(service, "tampered"))
    assert not _spec_dir(service).exists()
    assert _state(service)["rows"] == []


def test_a_code_member_failing_integrity_refuses_a_reimport_and_keeps_the_specification(
    service: GenesisService,
) -> None:
    """Criterion 3."""
    _imported_with_code(service)
    before = _state(service)
    with pytest.raises(ValueError, match="IMPORT_INTEGRITY: package member 'code/rules.py'"):
        service.import_package(_tampered_package(service, "tampered"), into_existing=True)
    assert _state(service) == before


# ----------------------------------------------- criterion 4: a failed copy rolls back


def test_a_failure_copying_code_leaves_no_first_import(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 4: the failure is injected at the copy of code/."""
    package = _package(service, "pkg", _full_code())
    refused = _fail_on_code_copy(monkeypatch, package)
    with pytest.raises(OSError, match="injected failure"):
        service.import_package(package)
    assert refused
    assert not _spec_dir(service).exists()
    assert _state(service)["rows"] == []


def test_a_failure_copying_code_restores_a_reimported_specification(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 4: files, code/ included, metadata and rows are restored."""
    _imported_with_code(service)
    before = _state(service)
    package = _package(service, "second", {"code/rules.py": RULES + b"# changed\n"})
    refused = _fail_on_code_copy(monkeypatch, package)
    with pytest.raises(OSError, match="injected failure"):
        service.import_package(package, into_existing=True)
    assert refused
    assert _state(service) == before


# ------------------------------------------- criterion 5: no code/, nothing changes


def test_a_first_import_without_code_is_unchanged(service: GenesisService) -> None:
    """Criterion 5: same files, metadata keys and content hash as at 97ca2f1."""
    service.import_package(_package(service, "pkg"))
    directory = _spec_dir(service)
    assert sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*")) == BASE_FILES
    assert sorted(json.loads((directory / "metadata.json").read_text())) == BASE_METADATA_KEYS
    rows = service.persistence.list_package_versions(SPEC_ID)
    assert [row["content_hash"] for row in rows] == [BASE_CONTENT_HASH]
    assert GenesisService._package_content_hash(directory) == BASE_CONTENT_HASH


def test_a_reimport_without_code_is_unchanged(service: GenesisService) -> None:
    """Criterion 5: same files, metadata keys and content hash as at 97ca2f1."""
    service.import_package(_package(service, "first"))
    service.import_package(_package(service, "second"), into_existing=True)
    directory = _spec_dir(service)
    assert sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*")) == BASE_FILES
    assert sorted(json.loads((directory / "metadata.json").read_text())) == BASE_METADATA_KEYS
    rows = service.persistence.list_package_versions(SPEC_ID)
    assert [row["content_hash"] for row in rows] == [BASE_CONTENT_HASH, BASE_CONTENT_HASH]


# ---------------------------------------------- criterion 6: the Import documentation


def test_the_architecture_import_bullet_names_code() -> None:
    """Criterion 6: the Import bullet says import carries code/ and the closure decides."""
    text = read_private(Path(__file__).parents[1] / "docs" / "GENESIS_Architecture.md")
    bullets = [line for line in text.splitlines() if line.startswith("- **Import:**")]
    assert len(bullets) == 1
    bullet = bullets[0]
    assert "`code/`" in bullet
    assert "IMPORT_LINK" in bullet or "link" in bullet.lower()
    assert "closure" in bullet
