"""Each command's ``--output`` help names where a relative value lands.

Check C of the 2026-11-29 Gemini check: ``genesis backup ws-bad -o
ws-bad/backups/b1.sqlite`` run from the parent folder wrote
``ws-bad/ws-bad/backups/b1.sqlite``. The milestone chose the help over changing
resolution, so each command that reads ``--output`` says whether a relative path
is relative to the workspace (``backup``, ``export``, ``import``, ``run``) or to
the current directory (``compile``, ``validate``), and what the option names.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from genesis.cli import main
from tests.test_cli_commands import workspace  # noqa: F401 - the shared fixture

FIXTURE = Path(__file__).parent / "fixtures" / "specification"
# Python 3.12 prints "--output OUTPUT, -o OUTPUT"; 3.13 and later print
# "--output, -o OUTPUT". Match the long spelling, not either full line.
_OUTPUT_OPTION = re.compile(r"^  --output\b")
_OUTPUT_INVOCATION = re.compile(r"^  --output\b.*?-o\s+\S+\s*")


def _printed(capsys: pytest.CaptureFixture[str], *argv: str) -> Any:
    main(list(argv))
    return json.loads(capsys.readouterr().out)


def _option_help_text(help_output: str) -> str:
    """The ``--output``/``-o`` option's help text, whitespace-normalised.

    argparse wraps a long option line and indents its help to a fixed column, so
    the block is gathered until the next option, a blank line or a new section.
    The option's line differs between the supported Python versions, which is
    why it is found by the long spelling and its invocation stripped by the
    ``-o`` metavar rather than by one exact line.
    """
    lines = help_output.splitlines()
    start = next(i for i, line in enumerate(lines) if _OUTPUT_OPTION.match(line))
    parts = [_OUTPUT_INVOCATION.sub("", lines[start])]
    for line in lines[start + 1 :]:
        if not line.strip() or not line.startswith(" "):
            break
        if re.match(r"  -", line):
            break
        parts.append(line)
    return " ".join(" ".join(parts).split())


def _output_help(capsys: pytest.CaptureFixture[str], command: str) -> str:
    """The help text on the command's ``--output``/``-o`` option."""
    with pytest.raises(SystemExit) as exited:
        main([command, "--help"])
    assert exited.value.code == 0
    return _option_help_text(capsys.readouterr().out)


@pytest.mark.parametrize(
    "option_line",
    [
        "  --output OUTPUT, -o OUTPUT",  # Python 3.12
        "  --output, -o OUTPUT",  # Python 3.13 and later
    ],
)
def test_the_option_help_is_read_on_both_argparse_option_forms(option_line: str) -> None:
    help_output = (
        "usage: genesis backup [-h] [--output OUTPUT] [path]\n"
        "\n"
        "options:\n"
        "  -h, --help           show this help message and exit\n"
        f"{option_line}\n"
        "                       The backup file to write (a relative path is\n"
        "                       relative to the workspace)\n"
    )
    assert _option_help_text(help_output) == (
        "The backup file to write (a relative path is relative to the workspace)"
    )


# -- the base each command states ----------------------------------------------


@pytest.mark.parametrize("command", ["backup", "export", "import", "run"])
def test_workspace_commands_say_a_relative_output_is_relative_to_the_workspace(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "relative to the workspace" in _output_help(capsys, command)


@pytest.mark.parametrize("command", ["compile", "validate"])
def test_current_directory_commands_say_a_relative_output_is_relative_to_it(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    text = _output_help(capsys, command)
    assert "relative to the current directory" in text
    assert "workspace" not in text


# -- what each option names ----------------------------------------------------


@pytest.mark.parametrize(
    ("command", "phrase"),
    [
        ("backup", "backup file"),
        ("export", "bundle directory"),
        ("compile", "build directory to write"),
    ],
)
def test_the_option_names_what_the_command_writes(
    command: str, phrase: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert phrase in _output_help(capsys, command)


def test_import_help_says_it_names_the_package_directory_read_not_written(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _output_help(capsys, "import")
    assert "package directory to import" in text
    assert "read, not written" in text


def test_run_help_says_the_build_is_not_used_for_an_existing_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _output_help(capsys, "run")
    assert "build directory of a run being created" in text
    assert "not used when the run already exists" in text


def test_validate_help_says_the_build_is_removed_and_a_temporary_one_used(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _output_help(capsys, "validate")
    assert "directory the validation build is compiled into" in text
    assert "removed afterwards" in text
    assert "created it" in text
    assert "temporary directory" in text
    assert "keeps" not in text and "retains" not in text


# -- the stated base is the one the code uses ----------------------------------


def test_backup_resolves_a_relative_output_against_the_workspace(
    workspace: Path,  # noqa: F811 - the shared fixture
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ws = workspace
    monkeypatch.chdir(ws.parent)
    relative = f"{ws.name}/backups/b1.sqlite"
    landed = ws / relative

    result = _printed(capsys, "backup", str(ws), "-o", relative)

    assert Path(result["path"]) == landed
    assert landed.is_file() and landed.is_relative_to(ws)
    # The same relative path read from the current directory would be here.
    assert not (ws / "backups" / "b1.sqlite").exists()


def test_compile_resolves_a_relative_output_against_the_current_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    result = _printed(capsys, "compile", str(FIXTURE), "-o", "check")

    landed = elsewhere / "check"
    assert Path(result["path"]).resolve() == landed.resolve()
    assert landed.is_dir()
