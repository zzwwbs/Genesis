"""Command-line entry point for GENESIS."""

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from genesis import __version__
from genesis.errors import NotFoundError

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# A GENESIS domain error is raised as "CODE: message" with an UPPER_SNAKE code.
_DOMAIN_CODE = re.compile(r"[A-Z][A-Z0-9_]*")

# What --output names for each command, and the base its relative path resolves
# against. The base is the command's own code path: backup, export, import and
# run go through GenesisService.resolve_path (the workspace), while compile and
# validate use Path.resolve/Path directly (the current directory). Keeping each
# text beside the command's branch in build_parser would scatter these facts;
# the lookup keeps them in one place without changing any resolution.
_OUTPUT_HELP = {
    "backup": (
        "The backup file to write (a relative path is relative to the workspace "
        "and must stay inside it)"
    ),
    "export": (
        "The bundle directory to write (a relative path is relative to the workspace "
        "and must stay inside it)"
    ),
    "import": (
        "The package directory to import; it is read, not written (a relative path "
        "is relative to the workspace and must stay inside it)"
    ),
    "run": (
        "The build directory of a run being created; not used when the run already "
        "exists (a relative path is relative to the workspace and must stay inside it)"
    ),
    "compile": (
        "The build directory to write; a missing directory is created (a relative path "
        "is relative to the current directory)"
    ),
    "validate": (
        "The directory the validation build is compiled into, removed afterwards if "
        "this command created it; a missing directory is created and the empty parents "
        "it created are removed with it (a relative path is relative to the current "
        "directory; a temporary directory is used when omitted)"
    ),
}


def warn_non_local_binding(host: str) -> bool:
    """Return True and warn when the server is bound to a non-local interface."""
    if host in _LOCAL_HOSTS:
        return False
    if host in {"0.0.0.0", "::"}:
        message = (
            f"WARNING: binding to non-local interface '{host}' (every interface). "
            "The server answers only requests addressed to localhost or 127.0.0.1; "
            "another machine needs "
            "--host <this machine's address>."
        )
    else:
        message = (
            f"WARNING: binding to non-local interface '{host}'. GENESIS is a local-first "
            "research system; confirm this exposure is intended."
        )
    print(message, file=sys.stderr)
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="genesis", description="GENESIS research system")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("version", help="Print the installed GENESIS version")
    serve = subparsers.add_parser("serve", help="Run the local GENESIS API server")
    serve.add_argument("--host", default="127.0.0.1", help="Interface to bind")
    serve.add_argument("--port", default=8000, type=int, help="TCP port to bind")
    serve.add_argument("--workspace", default=".", help="Local GENESIS workspace")
    for name, help_text in {
        "init": "Create a study workspace",
        "validate": "Validate canonical study files",
        "compile": "Compile a canonical study",
        "run": "Create or execute a local run",
        "status": "Show run status",
        "pause": "Pause a run",
        "resume": "Resume a run",
        "cancel": "Cancel a run",
        "trace": "Show run trace",
        "replay": "Replay a run",
        "outcomes": "Evaluate outcomes",
        "export": "Export local data",
        "import": "Import a study package (see import-run for a run bundle)",
        "import-run": "Import a run bundle copied inside the workspace",
        "doctor": "Check local service prerequisites",
        "backup": "Back up the whole local database and its object files",
        "gc": "Report unreferenced object files; remove them with --apply",
        "integrity-check": "Verify a compiled build directory",
        "conformance-check": (
            "Replay a completed run in full and call each declared function again"
        ),
        "drop-unread": "Remove the declarations the compiler refuses from a stored specification",
    }.items():
        description = {
            "backup": ("Copy the whole local database and the object files it references."),
            "export": (
                "Export one run's bundle (--run-id) or an experiment's tables (--experiment)."
            ),
            "integrity-check": "Verify a compiled build directory.",
            "conformance-check": (
                "Run a full replay child of a completed run, call each declared function "
                "again with its recorded invocation, and print the JSON conformance report. "
                "Exits 0 only when the report's status is conforms."
            ),
            "import-run": (
                "Import an exported run bundle copied inside the workspace (API POST /runs/import)."
            ),
        }.get(name)
        command = subparsers.add_parser(name, help=help_text, description=description)
        if name == "integrity-check":
            command.add_argument(
                "path",
                nargs="?",
                default=".",
                metavar="BUILD_DIR",
                help="A compiled build directory: the --output directory of genesis compile",
            )
        else:
            command.add_argument("path", nargs="?", default=".")
        if name not in {"import-run", "conformance-check"}:
            # import-run imports a bundle the caller has already copied in; a
            # destination would be meaningless and would suggest the opposite.
            # conformance-check writes no file of its own, only the check's child.
            # The other commands that accept --output and ignore it keep no help
            # text, so their --help is unchanged.
            command.add_argument("--output", "-o", default=None, help=_OUTPUT_HELP.get(name))
        if name != "backup":
            # A backup copies the whole database; a run id would be ignored, so
            # the parser refuses it rather than letting a caller believe the
            # backup was of one run (plan decision d44).
            run_id_help = {
                "export": "Export one run's bundle",
                "import-run": "Local id for the imported run (default: the bundle's own run id)",
                "conformance-check": (
                    "The completed run to check (the check makes its own replay child)"
                ),
            }.get(name)
            command.add_argument("--run-id", default=None, help=run_id_help)
        if name == "import-run":
            command.add_argument(
                "--bundle",
                default=None,
                metavar="DIR",
                help=(
                    "A run bundle directory inside the workspace; copy it in first "
                    "(a relative path is relative to the workspace)"
                ),
            )
        if name == "import":
            # The service's re-import options: without the flag an existing id is
            # refused, and the flag makes the package its next draft version.
            command.add_argument(
                "--into-existing",
                action="store_true",
                help=(
                    "Import the package as the existing specification's next draft "
                    "version instead of refusing an id that already exists"
                ),
            )
            command.add_argument(
                "--expected-version",
                type=int,
                default=None,
                metavar="N",
                help=(
                    "Refuse the re-import unless the specification is at version N "
                    "(read only with --into-existing)"
                ),
            )
        if name == "replay":
            # Parity with the API: the CLI can reach partial and branch replay,
            # not only whole-trajectory reuse.
            command.add_argument(
                "--mode",
                default="full",
                choices=["full", "artifact", "partial", "branch"],
                help="Replay mode",
            )
            command.add_argument(
                "--boundary", default=None, help="Freeze boundary, e.g. 'phase:3' or 'event:<id>'"
            )
            command.add_argument(
                "--artifact-id",
                action="append",
                default=None,
                dest="artifact_ids",
                help="Recorded artifact to retrieve (artifact mode; repeatable)",
            )
            command.add_argument(
                "--justification", default=None, help="Required rationale for a branch"
            )
            command.add_argument(
                "--override",
                action="append",
                default=None,
                dest="overrides",
                metavar="FACTOR=VALUE",
                help="Branchable factor override (branch mode; repeatable)",
            )
        if name == "drop-unread":
            command.add_argument("--specification", default=None, help="Specification id")
            command.add_argument(
                "--version", default=None, type=int, help="Current version (default: the latest)"
            )
        if name == "gc":
            command.add_argument(
                "--apply", action="store_true", help="Remove the unreferenced object files"
            )
        if name in {"run", "resume"}:
            command.add_argument(
                "--max-concurrency",
                action="append",
                default=None,
                dest="max_concurrency",
                metavar="N|LOCAL_PROFILE=N",
                help=(
                    "Concurrent model calls: N for every profile, or LOCAL_PROFILE=N "
                    "(repeatable; the local profile id endpoint_ref names)"
                ),
            )
        if name == "export":
            command.add_argument(
                "--mode",
                default="exploration",
                choices=["exploration", "reproducibility"],
                help="Bundle capability level",
            )
            command.add_argument(
                "--experiment",
                default=None,
                help="Export every run of this experiment as stacked analysis tables",
            )
            command.add_argument(
                "--analysis-build",
                default=None,
                help="Build whose datasets and outcomes to apply (execution must be identical)",
            )
    return parser


def _max_concurrency(values: list[str] | None) -> int | dict[str, int] | None:
    """Parse ``--max-concurrency`` values; ranges and local profile ids are checked
    by the service before the run is created (CON-003)."""
    if not values:
        return None
    shared: int | None = None
    per_profile: dict[str, int] = {}
    for value in values:
        profile, separator, number = value.rpartition("=")
        # Plain digits only: int() would also accept "4_0" and " 4".
        if not re.fullmatch(r"[0-9]+", number):
            raise SystemExit(f"--max-concurrency expects N or PROFILE=N, got '{value}'")
        limit = int(number)
        if separator:
            if profile in per_profile:
                raise SystemExit(f"--max-concurrency sets '{profile}' more than once")
            per_profile[profile] = limit
        elif shared is not None:
            raise SystemExit("--max-concurrency N may be given only once")
        else:
            shared = limit
    if shared is not None and per_profile:
        raise SystemExit("--max-concurrency takes either N or PROFILE=N entries, not both")
    return shared if shared is not None else per_profile


def _replay(service: Any, run_id: str, args: Any) -> dict[str, Any]:
    """Run one replay, confirming the digest-bound preview where required."""
    from genesis.replay import ReplayMode

    mode = ReplayMode(str(getattr(args, "mode", "full")))
    overrides: dict[str, Any] = {}
    for item in getattr(args, "overrides", None) or []:
        if "=" not in item:
            raise SystemExit(f"replay override must be FACTOR=VALUE: {item}")
        factor, value = item.split("=", 1)
        overrides[factor] = value
    boundary = getattr(args, "boundary", None)
    artifact_ids = tuple(getattr(args, "artifact_ids", None) or ())
    justification = getattr(args, "justification", None)
    preview_token = None
    if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}:
        preview = service.replay_preview(
            run_id,
            mode=mode,
            boundary=boundary,
            overrides=overrides or None,
            justification=justification,
        )
        preview_token = preview["preview_token"]
    return cast(
        "dict[str, Any]",
        service.replay_run(
            run_id,
            mode=mode,
            artifact_ids=artifact_ids,
            boundary=boundary,
            overrides=overrides or None,
            justification=justification,
            preview_token=preview_token,
        ),
    )


def _remove_build(target: Path) -> None:
    """Remove a build directory; a build's integrity files are written read-only."""
    import shutil
    import stat

    def _writable(function: Any, path: str, _exc: Any) -> None:
        os.chmod(path, stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
        function(path)

    shutil.rmtree(target, onexc=_writable)


def _create_output_parents(target: Path) -> list[Path]:
    """Create the output's missing parents, returning them deepest first.

    The compiler makes its temporary build as a sibling of the target, so the
    parent has to exist before it is called. A caller that keeps no build uses
    the returned list to remove only the directories this command created.
    """
    missing: list[Path] = []
    parent = target.parent
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    target.parent.mkdir(parents=True, exist_ok=True)
    return missing


def _remove_created_parents(created: list[Path]) -> None:
    """Remove the directories a command created for its output, deepest first.

    A directory that cannot be removed -- another process put something in it
    after this command made it -- is left in place rather than taken.
    """
    for directory in created:
        try:
            directory.rmdir()
        except OSError:
            return


def _build_warnings(build: Path) -> list[dict[str, Any]]:
    """The warnings the compiler recorded in a build's validation report."""
    report = json.loads((build / "validation_report.json").read_text())
    warnings = report.get("warnings", [])
    return [dict(item) for item in warnings] if isinstance(warnings, list) else []


def _warnings_for(build: Path, workspace: Path | None) -> list[dict[str, Any]]:
    """A build's warnings, plus its workspace's unresolved-profile warnings."""
    warnings = _build_warnings(build)
    if workspace is None:
        return warnings
    from genesis.service import workspace_model_profile_warnings

    warnings.extend(
        workspace_model_profile_warnings(
            workspace,
            json.loads((build / "model_profiles.json").read_text()),
            json.loads((build / "processes.json").read_text()),
        )
    )
    return warnings


def _validate_workspace(source: Path, output: Path | None) -> Path | None:
    """The workspace `validate` reports for, by the same rule as `compile`.

    With an output, it is the common directory of the source and the output;
    without one, of the source and the current directory -- never the temporary
    build directory, which can lie anywhere. The shared directory is a
    workspace only when `.genesis` is there.
    """
    base = output.resolve() if output is not None else Path.cwd().resolve()
    workspace = Path(os.path.commonpath([source, base]))
    return workspace if (workspace / ".genesis").is_dir() else None


def _refusal_message(exc: Exception) -> str | None:
    """Return the one-line refusal text, or None for a fault in GENESIS.

    Mirrors the API's ``_service_error``: a ``NotFoundError`` is a missing
    record, a non-``NotFoundError`` ``KeyError`` is an internal fault even when
    its key looks like a code, and any other message whose first word before a
    colon is an UPPER_SNAKE code is a refusal.
    """
    if isinstance(exc, NotFoundError):
        message = str(exc)
        if len(message) >= 2 and message[0] == message[-1] and message[0] in "\"'":
            # KeyError's str() adds one pair of outer quotes; the message's own
            # quotes are part of it.
            message = message[1:-1]
        code = message.split(":", 1)[0] if ":" in message else ""
        if _DOMAIN_CODE.fullmatch(code):
            return message
        return f"NOT_FOUND: {message}"
    if isinstance(exc, KeyError):
        return None
    message = str(exc)
    code = message.split(":", 1)[0] if ":" in message else ""
    return message if _DOMAIN_CODE.fullmatch(code) else None


def _run_failed_message(service: Any, run_id: str, before: Mapping[str, Any]) -> str | None:
    """Return the ``RUN_FAILED`` line for a run this command just failed.

    The run record is the service's, already written: the CLI reports the latest
    execution's ``process_failed`` reason. A run that was failed before the
    command is not reported again, and a ``run_error`` keeps its traceback.
    """
    if before.get("status") == "failed":
        return None
    try:
        run = service.get_run(run_id)
    except Exception:  # noqa: BLE001 - the original failure is what is raised
        return None
    if run.get("status") != "failed":
        return None
    executions = run.get("executions") or []
    failed_by = (executions[-1].get("failed_by") if executions else None) or {}
    if failed_by.get("kind") != "process_failed":
        return None
    return (
        f"RUN_FAILED: run '{run_id}' failed in process "
        f"{failed_by.get('process_id')!r} at phase {failed_by.get('phase')}: "
        f"{failed_by.get('error')}"
    )


def _exit_refused(message: str) -> None:
    """Print a refusal's one line on stderr and exit 1."""
    print(message, file=sys.stderr)
    raise SystemExit(1)


def main(argv: Sequence[str] | None = None) -> None:
    """Invoke the GENESIS CLI.

    A GENESIS refusal -- the error kinds the API answers with 4xx -- is one
    ``CODE: message`` on stderr and exit status 1, not a traceback. A
    ``SystemExit`` from a command's own argument checks and an interrupted
    command pass through untouched, and anything else is a fault in GENESIS
    that keeps its traceback.
    """
    args = build_parser().parse_args(argv)
    try:
        _dispatch(args)
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as exc:
        message = _refusal_message(exc)
        if message is None:
            raise
        _exit_refused(message)


def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "version":
        print(__version__)
    elif args.command == "serve":
        import uvicorn

        from genesis.app import create_app

        warn_non_local_binding(args.host)
        uvicorn.run(
            create_app(args.workspace, bound_host=args.host), host=args.host, port=args.port
        )
    elif args.command == "init":
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            print(json.dumps(service.initialize()))
        finally:
            service.close()
    elif args.command == "validate":
        import shutil
        import tempfile

        from genesis.compiler import StudyCompiler

        # Validation is compilation without retaining a build artifact. Only a
        # directory this command created is removed: deleting whatever --output
        # named wiped a user's existing directory even when compile refused to
        # write into it.
        source = Path(args.path).resolve()
        output = Path(args.output).resolve() if args.output else None
        workspace = _validate_workspace(source, output)
        scratch = None if output else Path(tempfile.mkdtemp(prefix="genesis-validate-"))
        target = output if output else cast(Path, scratch) / "build"
        created_parents = _create_output_parents(target)
        created = not target.exists()
        try:
            build = StudyCompiler(source).compile(target)
            print(
                json.dumps(
                    {
                        "valid": True,
                        "study_id": build.study_id,
                        "build_hash": build.build_hash,
                        "warnings": _warnings_for(build.path, workspace),
                    }
                )
            )
        finally:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
            elif created and target.exists():
                _remove_build(target)
            _remove_created_parents(created_parents)
    elif args.command == "compile":
        if not args.output:
            raise SystemExit("compile requires --output")
        source, output = Path(args.path).resolve(), Path(args.output).resolve()
        workspace = Path(os.path.commonpath([source, output]))
        if not (workspace / ".genesis").is_dir():
            # The directory the two paths share is a workspace only if one was
            # initialised there. Treating any shared ancestor as one created
            # `.genesis` wherever they happened to meet -- a home directory, or on
            # macOS `/private`, which is not writable -- and testing only for `/`
            # missed every other case. Without a workspace, compile directly.
            from genesis.compiler import StudyCompiler
            from genesis.elicitation import WorkflowRegistry
            from genesis.service import _workflows_root

            # A build's temporary sibling needs the output's parent to exist;
            # create the missing directories before the compiler asks for it.
            _create_output_parents(output)
            build = StudyCompiler(
                source,
                theory_templates=WorkflowRegistry(_workflows_root()).theory_templates(),
            ).compile(output)
            print(
                json.dumps(
                    {
                        "study_id": build.study_id,
                        "build_hash": build.build_hash,
                        "path": str(build.path),
                        "manifest": build.manifest,
                        "warnings": _build_warnings(build.path),
                    }
                )
            )
            return
        from genesis.service import GenesisService

        service = GenesisService(workspace)
        try:
            print(json.dumps(service.compile_study(source, output)))
        finally:
            service.close()
    elif args.command == "integrity-check":
        from genesis.compiler import StudyCompiler

        print(json.dumps({"valid": StudyCompiler.verify_build(args.path)}))
    elif args.command == "doctor":
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            print(json.dumps(service.doctor()))
        finally:
            service.close()
    elif args.command == "gc":
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            print(json.dumps(service.collect_garbage(apply=bool(args.apply))))
        finally:
            service.close()
    elif args.command == "conformance-check":
        if not args.run_id:
            # A check makes a replay child, so a run the caller never named must
            # not gain one. Refuse before the service is opened, as export does.
            raise SystemExit("conformance-check requires --run-id")
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            report = service.check_conformance(args.run_id)
        finally:
            service.close()
        # One JSON line, whatever the status; the exit status is read from the
        # same value, so a caller can rely on 0 meaning conforms.
        print(json.dumps(report))
        if report["status"] != "conforms":
            raise SystemExit(1)
    elif args.command == "drop-unread":
        if not args.specification:
            raise SystemExit("drop-unread requires --specification")
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            version = args.version or service.get_specification(args.specification)["version"]
            result = service.drop_unread_declarations(args.specification, version)
            print(json.dumps({key: result[key] for key in ("version", "status", "removed")}))
        finally:
            service.close()
    elif args.command == "backup":
        if not args.output:
            raise SystemExit("backup requires --output")
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            print(json.dumps(service.backup_database(args.output)))
        finally:
            service.close()
    elif args.command in {
        "run",
        "status",
        "pause",
        "resume",
        "cancel",
        "trace",
        "replay",
        "outcomes",
    }:
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        run_id = args.run_id or "run-1"
        try:
            if args.command == "run":
                # The override is parsed and fully validated -- range and profiles --
                # before the run is created, so a rejected value never leaves a stray
                # run behind under the (default) run id.
                max_concurrency = _max_concurrency(getattr(args, "max_concurrency", None))
                existing: dict[str, Any] | None
                try:
                    existing = service.get_run(run_id)
                except KeyError:
                    existing = None
                payload: dict[str, Any] = dict(existing) if existing else {"id": run_id}
                if existing is None and args.output:
                    payload["build"] = args.output
                try:
                    service.validate_execution_options(payload, max_concurrency=max_concurrency)
                except ValueError as exc:
                    raise SystemExit(str(exc)) from None
                if existing is None:
                    service.create_run(payload)
                before = service.get_run(run_id)
                try:
                    result = service.execute_run(run_id, max_concurrency=max_concurrency)
                except Exception:
                    message = _run_failed_message(service, run_id, before)
                    if message is not None:
                        _exit_refused(message)
                    raise
            elif args.command == "status":
                result = service.read_run(run_id)
            elif args.command == "resume":
                # Executes the run from where it stopped; it used to set the status
                # to running and execute nothing.
                before = service.get_run(run_id)
                try:
                    result = service.resume_run(
                        run_id,
                        max_concurrency=_max_concurrency(getattr(args, "max_concurrency", None)),
                    )
                except Exception:
                    message = _run_failed_message(service, run_id, before)
                    if message is not None:
                        _exit_refused(message)
                    raise
            elif args.command in {"pause", "cancel"}:
                current = service.get_run(run_id)
                target_status = {"pause": "paused", "cancel": "cancelled"}[args.command]
                result = service.transition_run(run_id, target_status, current["version"])
            elif args.command == "trace":
                result = {"run_id": run_id, "events": service.trace_run(run_id)}
            elif args.command == "outcomes":
                result = {"run_id": run_id, "outcomes": service.evaluate_outcomes(run_id)}
            else:
                result = _replay(service, run_id, args)
            print(json.dumps(result))
        finally:
            service.close()
    elif args.command == "export":
        if not args.output:
            raise SystemExit("export requires --output")
        if not args.experiment and not args.run_id:
            # The run id used to fall back to run-1, exporting a run the caller
            # never named -- or failing with NOT_FOUND when no such run existed.
            raise SystemExit("export requires --run-id or --experiment")
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            paths = (
                service.export_experiment(
                    args.experiment, args.output, analysis_build=args.analysis_build
                )
                if args.experiment
                else service.export_run(
                    args.run_id,
                    args.output,
                    mode=str(getattr(args, "mode", "exploration")),
                )
            )
            print(json.dumps({"paths": [str(path) for path in paths], "status": "exported"}))
        finally:
            service.close()
    elif args.command == "import":
        from genesis.service import GenesisService

        if not args.output:
            raise SystemExit("import requires --output")
        service = GenesisService(args.path)
        try:
            result = service.import_package(
                args.output,
                specification_id=args.run_id,
                into_existing=args.into_existing,
                expected_version=args.expected_version,
            )
            print(json.dumps({**result, "status": "imported"}))
        finally:
            service.close()
    elif args.command == "import-run":
        if not args.bundle:
            raise SystemExit("import-run requires --bundle")
        from genesis.service import GenesisService

        service = GenesisService(args.path)
        try:
            print(json.dumps(service.import_run(args.bundle, args.run_id)))
        finally:
            service.close()
    else:
        build_parser().print_help()
