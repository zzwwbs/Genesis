"""Local-first HTTP API backed by the durable GENESIS application service."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import uuid
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, Header, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from genesis import __version__
from genesis.compiler import ValidationIssue
from genesis.errors import NotFoundError
from genesis.evidence import ExportMode
from genesis.replay import ReplayMode
from genesis.service import GenesisService

_ID = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")

_CORRELATION_ID: ContextVar[str | None] = ContextVar("correlation_id", default=None)


def _correlation() -> str | None:
    return _CORRELATION_ID.get()


def _error(code: str, message: str, status: int, **details: Any) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "code": code,
                "message": message,
                "correlation_id": _correlation(),
                **details,
            }
        },
        status_code=status,
    )


_REMEDIATION: dict[str, str] = {
    "NOT_FOUND": "The resource does not exist; list the collection to find valid identifiers.",
    "ALREADY_EXISTS": "Use the existing resource or choose a different identifier.",
    "EXPECTED_VERSION": "Re-fetch the resource and retry with If-Match set to its current version.",
    "RUN_TRANSITION": "Only declared run transitions are allowed; inspect the run status first.",
    "SPECIFICATION_NOT_APPROVED": (
        "Inspect the draft, resolve validation issues, and approve the current version."
    ),
    "SPECIFICATION_INCOMPLETE": "Resolve the listed checklist items before approval.",
    "MODEL_PROFILE_DRIFT": "Re-resolve the runtime model profile against the compiled package.",
    "PROVIDER_CREDENTIAL": "Set the configured environment variable to the provider credential.",
    "INVALID_FIELD": "Remove or rename unsupported fields in the submitted document.",
}


_LOGGER = logging.getLogger("genesis.app")

# A GENESIS domain error is raised as "CODE: message" with an UPPER_SNAKE code.
_DOMAIN_CODE = re.compile(r"[A-Z][A-Z0-9_]*")


def _service_error(exc: Exception) -> JSONResponse:
    _LOGGER.warning("service error: %s", exc)
    if isinstance(exc, KeyError) and not isinstance(exc, NotFoundError):
        # A missing key inside a route is an internal fault, not an absent
        # resource. Reported as 404 it read as "resource not found", with advice
        # to list a collection that was fine, while the real fault was hidden.
        _LOGGER.exception("unhandled service error", exc_info=exc)
        return _error(
            "INTERNAL_ERROR",
            "the request failed inside the service; see the server log",
            500,
            remediation="Retry; if it persists, inspect the server log for the correlation id.",
        )
    if isinstance(exc, NotFoundError):
        message = str(exc).strip(chr(34)).strip(chr(39))
        if message.startswith("ELICITATION_SESSION_EXPIRED"):
            return _error(
                "ELICITATION_SESSION_EXPIRED",
                str(exc).strip(chr(34)).strip(chr(39)),
                404,
                remediation=(
                    "Start a new session from the latest accepted package version; "
                    "unfinished sessions are in-memory only."
                ),
            )
        return _error(
            "NOT_FOUND",
            "resource not found",
            404,
            remediation=_REMEDIATION["NOT_FOUND"],
        )
    message = str(exc)
    code = message.split(":", 1)[0] if ":" in message else ""
    # GENESIS domain errors carry an UPPER_SNAKE code prefix. Anything else is
    # an internal fault, not a client mistake: reporting it as a 422 with the
    # raw exception text both misclassifies the failure and echoes local
    # details (filesystem paths, driver messages) back to the caller.
    if not _DOMAIN_CODE.fullmatch(code):
        _LOGGER.exception("unhandled service error", exc_info=exc)
        return _error(
            "INTERNAL_ERROR",
            "the request failed inside the service; see the server log",
            500,
            remediation="Retry; if it persists, inspect the server log for the correlation id.",
        )
    status = (
        404
        if code == "PROFILE_NOT_FOUND"
        else 409
        if code
        in {
            "ALREADY_EXISTS",
            "EXPECTED_VERSION",
            "RUN_TRANSITION",
            "SPECIFICATION_NOT_APPROVED",
            "PATCH_BASE_STALE",
            "IDEMPOTENCY_CONFLICT",
        }
        else 422
    )
    return _error(
        code,
        message,
        status,
        remediation=_REMEDIATION.get(code, "Inspect the message and correct the request."),
    )


def _id_list_option(name: str, value: Any) -> tuple[str, ...]:
    """A list of ids; a lone string is one id, not one per character.

    tuple("note-x") is ('n', 'o', 't', 'e', '-', 'x'): a replay asked for one
    artifact matched none of them and answered 200 with an empty set.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list | tuple) and all(isinstance(item, str) for item in value):
        return tuple(value)
    raise ValueError(f"VALIDATION_ERROR: {name} must be a list of ids")


def _concurrency_option(value: Any) -> int | dict[str, Any] | None:
    """A model-call concurrency limit: one integer, or a limit per model profile.

    The protocol route read this with ``_integer_option`` alone, so the
    per-profile form ``{profile: N}`` -- which the execute and resume routes,
    the CLI and the service all accept -- was refused for protocol runs. The
    scalar form is still coerced as before; a mapping goes to the service, which
    checks its profiles against the build before any cell is created.
    """
    if isinstance(value, Mapping):
        return dict(value)
    return _integer_option("max_concurrency", value)


_EXPORT_MODES = (ExportMode.EXPLORATION, ExportMode.REPRODUCIBILITY)


def _export_mode(value: Any) -> str:
    """An export mode the service reads; anything else is a client error.

    The raw text was forwarded, so "REPRODUCIBILITY" took the exploration branch
    (the comparison is exact) while the bundle manifest recorded the caller's
    spelling as its export mode -- an exploration bundle labelled as one whose
    build and execution manifest travel with it, which is how a reproducibility
    claim is read.
    """
    if value is None:
        return ExportMode.EXPLORATION
    text = str(value)
    if text not in _EXPORT_MODES:
        raise ValueError(
            f"VALIDATION_ERROR: export mode must be one of {', '.join(_EXPORT_MODES)}, not {text!r}"
        )
    return text


def _integer_option(name: str, value: Any, default: int | None = None) -> int | None:
    """A request integer, refused as a client error rather than failing as a 500.

    ``int()`` on a bad value raised a bare ValueError with no error code, which
    the service error mapper reports as an internal fault with a traceback.
    """
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise ValueError(f"VALIDATION_ERROR: {name} must be an integer, not {value!r}")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"VALIDATION_ERROR: {name} must be an integer, not {value!r}") from exc


def _boolean_option(name: str, value: Any, default: bool = False) -> bool:
    """A request flag that must be a boolean.

    ``bool("false")`` is True, so a client sending the string enabled parallel
    dispatch -- and its spend -- while asking for the opposite.
    """
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"VALIDATION_ERROR: {name} must be true or false, not {value!r}")
    return value


def _replay_mode(value: Any) -> ReplayMode:
    try:
        return ReplayMode(value)
    except ValueError as exc:
        modes = ", ".join(mode.value for mode in ReplayMode)
        raise ValueError(
            f"VALIDATION_ERROR: replay mode must be one of {modes}, not {value!r}"
        ) from exc


def _expected_version(value: str | None) -> int:
    if value is None:
        raise ValueError("VALIDATION_ERROR: If-Match version is required")
    try:
        version = int(value.strip('"'))
    except ValueError as exc:
        raise ValueError("VALIDATION_ERROR: If-Match must contain an integer version") from exc
    if version < 0:
        raise ValueError("VALIDATION_ERROR: If-Match version must be non-negative")
    return version


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
_WILDCARD_HOSTS = {"0.0.0.0", "::"}
_WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
# Sec-Fetch-Site values a browser uses for a request another site made, which it
# protects from being set by a page. "same-site" is another origin on this machine.
_OTHER_SITE_FETCH_SITES = {"cross-site", "same-site"}


def _host_name(host_header: str) -> str:
    """The Host header without its port, lowercased; an IPv6 literal keeps its brackets."""
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[: host.find("]") + 1]
    return host.partition(":")[0]


def create_app(
    workspace: str | Path | None = None,
    *,
    service: GenesisService | None = None,
    bound_host: str | None = None,
) -> FastAPI:
    if service is None:
        root = (
            Path(workspace) if workspace is not None else Path(tempfile.mkdtemp(prefix="genesis-"))
        )
        service = GenesisService(root)
    app = FastAPI(title="GENESIS", version=__version__)
    app.state.service = service
    app.state.idempotency = {}
    # A wildcard bind names no host a request could be addressed to, so only loopback
    # names are accepted for it; reach it by another name by binding that address.
    allowed_hosts = set(_LOOPBACK_HOSTS)
    if bound_host and bound_host not in _WILDCARD_HOSTS:
        allowed_hosts.add(
            f"[{bound_host.strip('[]').lower()}]" if ":" in bound_host else bound_host.lower()
        )

    @app.middleware("http")
    async def local_only_middleware(request: Request, call_next: Any) -> Any:
        host = request.headers.get("host", "")
        if _host_name(host) not in allowed_hosts:
            return _error("FORBIDDEN_HOST", "request is not addressed to this machine", 421)
        if request.method in _WRITE_METHODS:
            origin = request.headers.get("origin")
            if origin is not None:
                if origin != f"{request.url.scheme}://{host}":
                    return _error(
                        "FORBIDDEN_ORIGIN",
                        "write requests must come from this server's own page",
                        403,
                    )
            elif (
                request.headers.get("sec-fetch-site", "").strip().lower() in _OTHER_SITE_FETCH_SITES
            ):
                return _error(
                    "FORBIDDEN_ORIGIN", "write requests must come from this server's own page", 403
                )
        return await call_next(request)

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next: Any) -> Any:
        correlation_id = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex
        token = _CORRELATION_ID.set(correlation_id)
        try:
            response = await call_next(request)
        finally:
            _CORRELATION_ID.reset(token)
        response.headers["X-Correlation-ID"] = correlation_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(
            "VALIDATION_ERROR",
            "request validation failed",
            422,
            details=jsonable_encoder(exc.errors()),
        )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "genesis"}

    @app.get("/system/durability", tags=["system"])
    def workspace_durability() -> dict[str, str]:
        # The serving process's mode, fixed when it opened the workspace. Read
        # from the coordinator rather than the settings file, and without
        # doctor()'s object scan, so a page load stays cheap.
        return {"durability": service.persistence.durability}

    @app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
    def ui() -> str:
        return Path(__file__).with_name("static").joinpath("ui.html").read_text()

    @app.get("/studies")
    def list_studies() -> list[dict[str, Any]]:
        return service.list_studies()

    @app.post("/studies", status_code=201)
    def create_study(
        payload: dict[str, Any], idempotency_key: str | None = Header(None, alias="Idempotency-Key")
    ) -> Any:
        key = f"study:{idempotency_key}" if idempotency_key else None
        payload_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()
        if key:
            try:
                cached = service.persistence.get_idempotency(key, payload_hash)
            except Exception as exc:
                return _service_error(exc)
            if cached is not None:
                return cached
        study_id = payload.get("id")
        if not isinstance(study_id, str) or not _ID.fullmatch(study_id):
            return _error("INVALID_ID", "id must be a stable lowercase identifier", 422)
        try:
            result = service.create_study(payload)
        except Exception as exc:
            return _service_error(exc)
        if key:
            service.persistence.record_idempotency(key, result, payload_hash)
        return result

    @app.get("/studies/{study_id}")
    def get_study(study_id: str) -> Any:
        try:
            return service.get_study(study_id)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/specifications")
    def list_specifications() -> list[dict[str, Any]]:
        return service.list_specifications()

    @app.post("/specifications", status_code=201)
    def create_specification(payload: dict[str, Any]) -> Any:
        try:
            return service.create_specification(payload)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/specifications/{specification_id}")
    def get_specification(specification_id: str) -> Any:
        try:
            return service.get_specification(specification_id)
        except Exception as exc:
            return _service_error(exc)

    @app.put("/specifications/{specification_id}")
    def update_specification(
        specification_id: str, payload: dict[str, Any], request: Request
    ) -> Any:
        try:
            expected = _expected_version(request.headers.get("If-Match"))
            return service.update_specification(specification_id, payload, expected)
        except Exception as exc:
            return _service_error(exc)

    @app.post("/specifications/{specification_id}/inspect")
    def inspect_specification(specification_id: str) -> Any:
        try:
            return service.inspect_specification(specification_id)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/specifications/{specification_id}/checklist")
    def get_checklist(specification_id: str) -> Any:
        try:
            return service.get_checklist(specification_id)
        except Exception as exc:
            return _service_error(exc)

    @app.put("/specifications/{specification_id}/checklist/{item_id}")
    def update_checklist_item(specification_id: str, item_id: str, payload: dict[str, Any]) -> Any:
        try:
            return service.update_checklist_item(
                specification_id,
                item_id,
                status=payload.get("status"),
                evidence=payload.get("evidence"),
                confirmed_by=payload.get("confirmed_by"),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/specifications/{specification_id}/propose-draft")
    def propose_draft(specification_id: str, payload: dict[str, Any] | None = None) -> Any:
        body = payload or {}
        try:
            return service.draft_from_model(
                specification_id,
                instruction=str(body.get("instruction", "")),
                profile_id=body.get("profile_id"),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/specifications/{specification_id}/drafts")
    def accept_draft(specification_id: str, payload: dict[str, Any]) -> Any:
        try:
            return service.accept_draft(
                specification_id,
                dict(payload.get("proposal", {})),
                confirmed_by=str(payload.get("confirmed_by", "researcher")),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/specifications/{specification_id}/approve")
    def approve_specification(
        specification_id: str, payload: dict[str, Any], request: Request
    ) -> Any:
        try:
            expected = _expected_version(request.headers.get("If-Match"))
            return service.approve_specification(
                specification_id, expected, str(payload.get("approved_by", "researcher"))
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/packages", status_code=201)
    def create_package(payload: dict[str, Any]) -> Any:
        # The generated id must satisfy the same contract as a caller's: a hex
        # digest starts with a digit nearly half the time, and create_package
        # refuses that, so anonymous posts failed nondeterministically while the
        # identical shape with a letter-leading digest succeeded. Prefixing keeps
        # the id deterministic for the same payload.
        package_id = payload.get("id") or (
            "pkg-" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        )
        try:
            return service.create_package({**payload, "id": package_id})
        except Exception as exc:
            return _service_error(exc)

    @app.get("/packages")
    def list_packages() -> list[dict[str, Any]]:
        return service.list_packages()

    @app.get("/builds")
    def list_builds() -> Any:
        try:
            return service.list_builds()
        except Exception as exc:
            return _service_error(exc)

    @app.post("/builds/{build_ref:path}/readback")
    def build_readback(build_ref: str, payload: dict[str, Any] | None = None) -> Any:
        """Say what this compiled build actually does, to a reader blind to its intent.

        Advisory and never a gate: it costs a model call, so it is asked for
        rather than run at every compile, and the reading is recorded beside the
        build so an accepted one is part of the evidence.
        """
        options = dict(payload or {})
        try:
            unknown = sorted(set(options) - {"model_profile_id"})
            if unknown:
                raise ValueError(
                    f"INVALID_FIELD: unsupported readback options: {', '.join(unknown)}"
                )
            profile = options.get("model_profile_id")
            if not profile:
                raise ValueError("INVALID_FIELD: readback requires a model_profile_id")
            return service.readback_build(build_ref, model_profile_id=str(profile))
        except Exception as exc:
            return _service_error(exc)

    @app.get("/builds/{build_ref:path}/processes")
    def build_processes(build_ref: str) -> Any:
        try:
            build_path = service.resolve_path(build_ref)
            processes_file = build_path / "processes.json"
            if not processes_file.is_file():
                # A build that is not there is an absent resource, not an
                # internal fault; reading it raised FileNotFoundError, a 500.
                raise NotFoundError(f"build '{build_ref}'")
            processes = json.loads(processes_file.read_text())
            return {
                "build": build_ref,
                "processes": [
                    {
                        "id": process["id"],
                        "phase": process.get("trigger", {}).get("phase", 0),
                        "executor": process.get("executor", {}),
                        "context_policy": process.get("context_policy"),
                        "dependencies": {
                            "after": process.get("dependencies", {}).get("after", []),
                            "delay": process.get("dependencies", {}).get("delay", 0),
                        },
                    }
                    for process in processes
                ],
            }
        except Exception as exc:
            return _service_error(exc)

    @app.post("/exports")
    def export_bundle(payload: dict[str, Any]) -> Any:
        try:
            run_id = str(payload.get("run_id", payload.get("id", "")))
            output = str(payload.get("output", ""))
            mode = _export_mode(payload.get("mode"))
            if not run_id or not output:
                return _error("VALIDATION_ERROR", "run_id and output are required", 422)
            paths = service.export_run(run_id, output, mode=mode)
            return {
                "run_id": run_id,
                "mode": mode,
                "paths": [str(path) for path in paths],
                "status": "exported",
            }
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs/{run_id}/datasets")
    def run_datasets(run_id: str, analysis_build: str | None = None) -> Any:
        """The run's dataset dictionary: what tables exist, their rows and columns."""
        try:
            _tables, dictionary = service.run_datasets(run_id, analysis_build=analysis_build)
            return {"run_id": run_id, "datasets": dictionary}
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs/{run_id}/datasets/{dataset_id}")
    def run_dataset_rows(
        run_id: str,
        dataset_id: str,
        offset: int = 0,
        limit: int = 100,
        analysis_build: str | None = None,
    ) -> Any:
        """One page of a dataset's rows, exactly as the export writes them."""
        try:
            if offset < 0 or not 1 <= limit <= 1000:
                raise ValueError(
                    "VALIDATION_ERROR: offset must be >= 0 and limit between 1 and 1000"
                )
            tables, dictionary = service.run_datasets(run_id, analysis_build=analysis_build)
            if dataset_id not in tables:
                raise NotFoundError(dataset_id)
            rows = tables[dataset_id]
            return {
                "run_id": run_id,
                "dataset": dataset_id,
                "total": len(rows),
                "offset": offset,
                "limit": limit,
                "columns": sorted(dictionary[dataset_id]["columns"]),
                "rows": rows[offset : offset + limit],
            }
        except Exception as exc:
            return _service_error(exc)

    @app.post("/experiments/{experiment_id}/export")
    def export_experiment(experiment_id: str, payload: dict[str, Any]) -> Any:
        try:
            output = str(payload.get("output", ""))
            if not output:
                return _error("VALIDATION_ERROR", "output is required", 422)
            analysis_build = payload.get("analysis_build")
            paths = service.export_experiment(
                experiment_id,
                output,
                analysis_build=str(analysis_build) if analysis_build else None,
            )
            return {
                "experiment_id": experiment_id,
                "paths": [str(path) for path in paths],
                "status": "exported",
            }
        except Exception as exc:
            return _service_error(exc)

    @app.get("/specifications/{specification_id}/versions/{version}/snapshot")
    def package_snapshot(specification_id: str, version: int) -> Any:
        try:
            return service.get_package_snapshot(specification_id, version)
        except Exception as exc:
            # The absence arrives as NotFoundError. Re-raising it as a plain
            # KeyError here turned a missing specification or version into a 500
            # once only NotFoundError meant 404.
            return _service_error(exc)

    @app.post("/imports", status_code=201)
    def import_package(payload: dict[str, Any]) -> Any:
        try:
            source = str(payload.get("source", ""))
            if not source:
                return _error("VALIDATION_ERROR", "source is required", 422)
            # A re-import replaces a specification's content, so the flag is read
            # before the service is called: a mistyped body leaves the workspace
            # untouched, and only an explicit JSON true replaces anything.
            into_existing = _boolean_option("into_existing", payload.get("into_existing"))
            expected_version = _integer_option("expected_version", payload.get("expected_version"))
            return service.import_package(
                source,
                specification_id=payload.get("specification_id"),
                into_existing=into_existing,
                expected_version=expected_version,
            )
        except Exception as exc:
            return _service_error(exc)

    @app.get("/llm/profiles")
    def list_model_profiles() -> Any:
        try:
            return service.list_model_profiles()
        except Exception as exc:
            return _service_error(exc)

    @app.post("/llm/profiles", status_code=201)
    def create_model_profile(payload: dict[str, Any]) -> Any:
        try:
            return service.create_model_profile(payload)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/llm/profiles/{profile_id}")
    def get_model_profile(profile_id: str) -> Any:
        try:
            return service.get_model_profile(profile_id)
        except Exception as exc:
            return _service_error(exc)

    @app.put("/llm/profiles/{profile_id}")
    def update_model_profile(profile_id: str, payload: dict[str, Any], request: Request) -> Any:
        try:
            expected = _expected_version(request.headers.get("If-Match"))
            return service.update_model_profile(profile_id, payload, expected)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/llm/profiles/{profile_id}/status")
    def model_profile_status(profile_id: str) -> Any:
        try:
            return service.model_profile_status(profile_id)
        except Exception as exc:
            return _service_error(exc)

    @app.post("/llm/profiles/{profile_id}/test")
    def test_model_profile(profile_id: str, payload: dict[str, Any] | None = None) -> Any:
        try:
            prompt = str((payload or {}).get("prompt", "Reply with OK."))
            return service.test_model_profile(profile_id, prompt)
        except Exception as exc:
            return _service_error(exc)

    @app.post("/compile")
    def compile_study(payload: dict[str, Any]) -> Any:
        source, output = payload.get("source"), payload.get("output")
        specification_id = payload.get("specification_id")
        if not output or (not source and not specification_id):
            return _error(
                "VALIDATION_ERROR", "source/specification_id and output are required", 422
            )
        try:
            return service.compile_study(source, output, specification_id=specification_id)
        except ValidationIssue as exc:
            return _error("COMPILE_INVALID", str(exc), 422, issues=[i.__dict__ for i in exc.issues])
        except Exception as exc:
            return _service_error(exc)

    @app.post("/runs", status_code=201)
    def create_run(payload: dict[str, Any]) -> Any:
        run_id = payload.get("id") or payload.get("run_id")
        if not isinstance(run_id, str) or not _ID.fullmatch(run_id):
            return _error("INVALID_ID", "id must be a stable lowercase identifier", 422)
        try:
            return service.create_run(payload)
        except Exception as exc:
            return _service_error(exc)

    def transition(run_id: str, target: str, if_match: str | None) -> Any:
        try:
            run = service.get_run(run_id)
            if if_match is None:
                expected = run["version"]
            else:
                try:
                    expected = int(if_match.strip('"'))
                except ValueError:
                    return _error(
                        "VALIDATION_ERROR", "If-Match must contain an integer version", 422
                    )
            return service.transition_run(run_id, target, expected)
        except Exception as exc:
            return _service_error(exc)

    # Each route binds its action in a closure. A default argument would bind it
    # too, but FastAPI publishes every parameter as a query field, so
    # POST /runs/r/pause?_action=cancel cancelled the run.
    def transition_route(target: str) -> Callable[..., Any]:
        async def endpoint(run_id: str, request: Request) -> Any:
            return transition(run_id, target, request.headers.get("If-Match"))

        return endpoint

    for action, target in (("pause", "paused"), ("cancel", "cancelled")):
        app.post(f"/runs/{{run_id}}/{action}")(transition_route(target))

    @app.post("/runs/{run_id}/resume")
    def resume_run(run_id: str, request: Request, payload: dict[str, Any] | None = None) -> Any:
        """Continue a paused or interrupted run from its last committed event.

        Resume used to set the run's status to running and execute nothing, so a
        run 'resumed' from the API sat at running until someone called execute.
        It runs until the run completes, pauses or is cancelled.
        """
        try:
            options = dict(payload or {})
            unknown = sorted(set(options) - {"max_concurrency"})
            if unknown:
                raise ValueError(f"INVALID_FIELD: unsupported resume options: {', '.join(unknown)}")
            if_match = request.headers.get("If-Match")
            if if_match is not None:
                try:
                    expected = int(if_match.strip('"'))
                except ValueError:
                    return _error(
                        "VALIDATION_ERROR", "If-Match must contain an integer version", 422
                    )
                current = service.get_run(run_id)["version"]
                if expected != current:
                    raise ValueError(f"EXPECTED_VERSION: expected {expected}, found {current}")
            return service.resume_run(run_id, max_concurrency=options.get("max_concurrency"))
        except Exception as exc:
            return _service_error(exc)

    @app.get("/experiments")
    def list_experiments() -> Any:
        try:
            return service.persistence.list_experiments()
        except Exception as exc:
            return _service_error(exc)

    @app.get("/experiments/{experiment_id}")
    def get_experiment(experiment_id: str) -> Any:
        try:
            return service.persistence.get_experiment(experiment_id)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs")
    def list_runs() -> list[dict[str, Any]]:
        return service.list_runs()

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> Any:
        try:
            return service.read_run(run_id)
        except Exception as exc:
            return _service_error(exc)

    @app.post("/runs/{run_id}/execute")
    def execute_run(run_id: str, payload: dict[str, Any] | None = None) -> Any:
        try:
            options = dict(payload or {})
            unknown = sorted(set(options) - {"max_concurrency"})
            if unknown:
                raise ValueError(
                    f"INVALID_FIELD: unsupported execute options: {', '.join(unknown)}"
                )
            return service.execute_run(run_id, max_concurrency=options.get("max_concurrency"))
        except Exception as exc:
            return _service_error(exc)

    @app.post("/runs/{run_id}/protocol")
    def execute_protocol(run_id: str, payload: dict[str, Any] | None = None) -> Any:
        """Realise a study: worlds x conditions x replications, all chosen here.

        ``plan: true`` returns the arithmetic without dispatching, so the Run
        view can show what a choice costs before anything is spent on it.
        """
        options = dict(payload or {})
        allowed = {
            "replications",
            "initializations",
            "only_conditions",
            "max_events",
            "plan",
            "parallel",
            "max_workers",
            "max_concurrency",
        }
        try:
            unknown = sorted(set(options) - allowed)
            if unknown:
                raise ValueError(
                    f"INVALID_FIELD: unsupported protocol options: {', '.join(unknown)}"
                )
            replications = options.get("replications")
            max_events = options.get("max_events")
            return service.execute_protocol(
                run_id,
                replications=_integer_option("replications", replications),
                initializations=options.get("initializations"),
                only_conditions=options.get("only_conditions"),
                max_events=_integer_option("max_events", max_events),
                plan_only=_boolean_option("plan", options.get("plan")),
                parallel=_boolean_option("parallel", options.get("parallel")),
                max_workers=cast(
                    int, _integer_option("max_workers", options.get("max_workers"), 4)
                ),
                max_concurrency=_concurrency_option(options.get("max_concurrency")),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs/{run_id}/events")
    def events(run_id: str) -> Any:
        try:
            return service.trace_run(run_id)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs/{run_id}/artifacts")
    def artifacts(run_id: str) -> Any:
        try:
            return service.artifacts_for_run(run_id)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs/{run_id}/traces")
    def list_traces(run_id: str) -> Any:
        try:
            return {"run_id": run_id, "traces": service.list_traces(run_id)}
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs/{run_id}/natural-trace")
    def natural_trace(
        run_id: str,
        trace: str | None = None,
        event: str | None = None,
        actor: str | None = None,
        user: str | None = None,
        phase: int | None = None,
        depth: int | None = None,
        max_steps: int | None = None,
    ) -> Any:
        try:
            return service.natural_trace(
                run_id,
                trace=trace,
                event=event,
                # ``user`` is the former name for an actor-seeded trace.
                actor=actor or user,
                phase=int(phase) if phase is not None else None,
                depth=int(depth) if depth is not None else None,
                max_steps=int(max_steps) if max_steps is not None else None,
            )
        except Exception as exc:
            return _service_error(exc)

    @app.get("/runs/{run_id}/outcomes")
    def outcomes(run_id: str) -> Any:
        try:
            stored = service.get_run(run_id).get("outcomes", [])
            return stored or service.evaluate_outcomes(run_id)
        except Exception as exc:
            return _service_error(exc)

    def append_route(field: str) -> Callable[..., Any]:
        def append_collection(run_id: str, payload: dict[str, Any]) -> Any:
            try:
                return service.append_run_collection(run_id, field, payload)
            except Exception as exc:
                return _service_error(exc)

        return append_collection

    for suffix in ("events", "artifacts", "outcomes"):
        app.post(f"/runs/{{run_id}}/{suffix}", status_code=201)(append_route(suffix))

    @app.post("/runs/import", status_code=201)
    def import_run(payload: dict[str, Any]) -> Any:
        try:
            source = str(payload.get("source", ""))
            if not source:
                return _error("VALIDATION_ERROR", "source is required", 422)
            result = service.import_run(
                source,
                run_id=payload.get("run_id"),
                size_limit_bytes=cast(
                    int,
                    _integer_option(
                        "size_limit_bytes",
                        payload.get("size_limit_bytes") or None,
                        500 * 1024 * 1024,
                    ),
                ),
            )
            return {**result, "status": "imported"}
        except Exception as exc:
            return _service_error(exc)

    @app.post("/runs/{run_id}/replays/preview")
    def replay_preview(run_id: str, payload: dict[str, Any] | None = None) -> Any:
        body = payload or {}
        try:
            return service.replay_preview(
                run_id,
                mode=_replay_mode(body.get("mode", "full")),
                artifact_ids=_id_list_option("artifact_ids", body.get("artifact_ids")),
                boundary=body.get("boundary"),
                overrides=body.get("overrides"),
                justification=body.get("justification"),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/runs/{run_id}/replays")
    def replay(run_id: str, payload: dict[str, Any] | None = None) -> Any:
        body = payload or {}
        try:
            return service.replay_run(
                run_id,
                mode=_replay_mode(body.get("mode", "full")),
                artifact_ids=_id_list_option("artifact_ids", body.get("artifact_ids")),
                boundary=body.get("boundary"),
                overrides=body.get("overrides"),
                justification=body.get("justification"),
                preview_token=body.get("preview_token"),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.get("/providers")
    def providers() -> list[dict[str, Any]]:
        return [
            {
                "id": "deterministic-mock",
                "capabilities": {"structured_output": True, "token_estimation": True},
            },
            {
                "id": "openai-compatible",
                "capabilities": {
                    "structured_output": True,
                    "token_estimation": True,
                    "cancellation": False,
                    "streaming": False,
                },
            },
        ]

    @app.post("/elicitation/sessions", status_code=201)
    def elicitation_sessions(payload: dict[str, Any]) -> Any:
        try:
            return service.start_elicitation(payload or {})
        except Exception as exc:
            return _service_error(exc)

    @app.get("/elicitation/sessions/{session_id}")
    def elicitation_session(session_id: str) -> Any:
        try:
            return service.get_elicitation(session_id)
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/messages")
    def elicitation_messages(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="submit_message",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.submit_elicitation_message(
                    session_id,
                    str(body.get("answer", "")),
                    response_mode=str(body.get("response_mode", "free_form")),
                    suggestion_index=body.get("suggestion_index"),
                ),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/statements")
    def elicitation_statements(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="record_statement",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.record_elicitation_statement(
                    session_id,
                    body.get("statement", ""),
                    recorded_by=body.get("recorded_by", ""),
                    question=None if body.get("question") is None else str(body["question"]),
                ),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/proposals")
    def elicitation_proposals(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="propose",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.propose_elicitation_edit(
                    session_id,
                    body.get("proposal") or {},
                    proposed_by=body.get("proposed_by", ""),
                ),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/mode")
    def elicitation_mode(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="change_mode",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.change_elicitation_mode(
                    session_id,
                    body.get("mode", ""),
                    requested_by=body.get("requested_by", ""),
                    agent_id=body.get("agent_id"),
                ),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.get("/elicitation/sessions")
    def elicitation_saved_sessions() -> Any:
        return {
            "items": [
                {
                    "session_id": s.session_id,
                    "specification_id": s.specification_id,
                    "current_stage": s.current_stage,
                    "status": s.status,
                    "updated_at": s.updated_at,
                }
                for s in service._elicitation_store.list_sessions()
            ]
        }

    @app.post("/elicitation/sessions/{session_id}/draft")
    def elicitation_draft(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="draft",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.draft_elicitation(session_id),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/preview")
    def elicitation_preview(session_id: str) -> Any:
        try:
            return service.preview_elicitation_stage(session_id)
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/edit")
    def elicitation_edit(
        session_id: str,
        payload: dict[str, Any],
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="edit_draft",
                payload=payload,
                expected_version=payload.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.edit_elicitation_draft(
                    session_id, str(payload.get("filename", "")), str(payload.get("content", ""))
                ),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/approve")
    def elicitation_approve(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="approve",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.approve_elicitation_stage(
                    session_id,
                    approved_by=str(body.get("approved_by", "researcher")),
                    acknowledged_findings=[
                        str(item) for item in (body.get("acknowledged_findings") or [])
                    ],
                ),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/revise")
    def elicitation_revise(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="revise",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.revise_elicitation_stage(session_id),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/reopen")
    def elicitation_reopen(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="reopen_stage",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.reopen_elicitation_stage(
                    session_id, str(body.get("stage_id", ""))
                ),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.post("/elicitation/sessions/{session_id}/cancel")
    def elicitation_cancel(
        session_id: str,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        body = payload or {}
        try:
            return service.execute_elicitation_mutation(
                session_id,
                operation="cancel",
                payload=body,
                expected_version=body.get("expected_version"),
                idempotency_key=idempotency_key,
                mutation=lambda: service.cancel_elicitation(session_id),
            )
        except Exception as exc:
            return _service_error(exc)

    @app.get("/elicitation/workflows")
    def elicitation_workflows() -> Any:
        try:
            return service.list_elicitation_workflows()
        except Exception as exc:
            return _service_error(exc)

    @app.get("/elicitation/workflows/{workflow_id}")
    def elicitation_workflow(workflow_id: str, version: str | None = None) -> Any:
        try:
            return service.get_elicitation_workflow(workflow_id, version)
        except Exception as exc:
            return _service_error(exc)

    @app.get("/extensions")
    def extensions() -> Any:
        try:
            return service.list_extensions()
        except Exception as exc:
            return _service_error(exc)

    return app
